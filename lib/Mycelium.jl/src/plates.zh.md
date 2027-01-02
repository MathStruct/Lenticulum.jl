#implementation

> 盘：一个模板在展开图中对 $n$ 个观测复制，带绑定参数、副本记录，以及在一次调用中对每个副本运行同一模板任务的调度。在边际、自由能和梯度上，它与循环运行 $n$ 个图的结果相同（`test/plates.jl`）。消息保持为块后（`blocks.md`，自 2026-11-03），因子分析 E 步的耗时约为手写实现的 9 倍，$N = 1000$ 处此前为 240 倍（`bench/plates.jl`）。

> 来源：本仓库原创（设计：[[Extending Mycelium]] §2）。加权盘：Hoffman, Blei, Wang & Paisley, *Stochastic Variational Inference*, arXiv:1206.7051, 2012。代码：`plates.jl`、`graph.jl`（`parameter_key`、`parameter_keys`、`tied_factors`）、`passing.jl`（`factor_messages`）、`free_energy.jl`（`free_energy_gradient`、`parameter_step`）、`../../../src/constraint.jl`（批量 `factor_messages`）；测试：`../../../test/plates.jl`、Lenticulum `test/plate_weights.jl`、`test/input_data.jl`；基准：`../../../bench/plates.jl`
>
> 文献：[[Bibliography#^hoffman2012stochastic|Hoffman et al. 2012]]
>
> 理论（CT-ML wiki）：[Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

实现：[[L-SPEC-006 Plates]]。

## 参数键与绑定

每个 `FactorNode` 都有一个**参数键**（`params`、`parameter_key(node)`），指定它读取的 `ps` 和 `st` 条目。默认为节点名称，除非 `factor!(...; params = key)` 另行指定，因此没有绑定的图行为与之前完全相同。具有相同键的节点会被绑定：

- `LuxCore.initialparameters(rng, g)` 为每个键设置一个条目（`parameter_keys(g)`），由首个读取该键的节点初始化；
- 每条消息路径、能量路径和梯度路径都读取 `ps[key]` 和 `st[key]`（`step!`、`factor_free_energies`、重放与隐式伴随、采样器）；
- 默认梯度驱动先在 AD 外求每个节点的固定信念（LP-020）或其平均场边际，然后对每个键只调用一次 AD，对绑定节点标量的**和**求导（`_tied_scalar`）。耦合驱动对重放关于整个 `ps` 求导，因此绑定条目无需改动就会在那里求和；
- `parameter_step` 为每个键保存一个优化器状态。

`build` 检查绑定节点具有相同的因子类型和 `freeze`（两者决定哪些坐标处于活动状态），并检查键不是读取另一键的节点名称，否则 `ps[name]` 会产生歧义。绑定节点的其他字段可以不同：`DataFactor` 的副本保存不同数据，`LinearConstraintFactor` 可以保存不同的噪声协方差（其批量消息会检查）。

绑定节点也共享其**状态**条目，且必须无状态：当绑定键具有非空状态时，`factor_free_energies`（以及自由能、`parameter_step` 和每个报告状态的梯度驱动）会抛出异常，因为保留哪个节点的更新取决于求值次序。绑定因子还必须具有相同形状的参数树，因为共享条目由第一个节点初始化；构建时不检查这一点（不匹配通常会在第一次消息计算时以维数错误失败）。

## 盘

`plate!(template, b, name, n)` 在 `PlateBuilder` 上对每个副本调用 `template(p, i)`，添加名为 `name[i]`（`replica_name`）的节点，并把副本未声明的名称解析为外围图的节点，由所有副本共享。因子默认绑定（`factor!(p, ...; tie = false)` 为每个副本设置自己的键 `replica_name(params, i)`）。副本必须按相同顺序声明相同的节点和边，并具有相同的通道、方向、耦合、分离标志和共享节点；检查会逐边比较签名。图保存一个 `Plate` 记录：节点和边标识符分别组成矩阵，每行对应一个模板位置，每列对应一个副本。盘不嵌套。

图是**展开的**。每个副本都是普通的一组节点，因此 Mycelium 的其他部分无需了解盘：推断、自由能、采样和每个梯度驱动都与普通图相同。共享参数使副本成为独立分量；共享变量则耦合它们（`test/plates.jl` 中两者都有）。

## 调度与分组执行

`PlateSchedule` 是组的列表，每组在每个副本中执行同一模板任务（或盘外的一个任务）。`plate_schedule(g, replica_tasks)` 将为副本 1 编写的调度提升到整个盘；`plate_schedule(g)` 为每个分量提供其树调度，并提升副本 1 的调度，这要求副本是独立分量。

一次扫掠得到 `SequentialSchedule(tasks(sched))` 的消息。组内：

- **变量 → 因子**消息只读取因子 → 变量消息；没有成员写入这些消息，因此可以在一个循环中计算，无需 `step!`；
- 绑定信念传播节点（或未绑定且无参数的节点，见下文）的**因子 → 变量**消息在一次 `factor_messages(factors, target, polarity, inputs, priors, ps, st)` 调用中计算，极性只解析一次——要求成员具有相同的可用通道，且目标为**不同**变量。共享目标会在其 `prior` 参数中按顺序看到较早成员的消息，因此这种组逐成员运行，平均场节点也是；
- `factor_messages` 默认依次对每个副本调用 `factor_message`。`LinearConstraintFactor` 覆盖它：当副本共享噪声，且每个副本的输入具有相同的协方差和平坦方向（数据和共享先验）时，度量、其 Cholesky 因子和秩测试只计算一次，每个副本只需一次矩阵向量乘积（`constraint.md`）。

在 `test/plates.jl` 中检查：两次分组扫掠得到的消息在每条边的两个方向上都与顺序调度一致，误差不超过 $10^{-12}$。

## 速度

`bench/plates.jl` 测因子分析的 E 步（$d = 3$、$k = 2$）：一个新存储区和一轮，取五次运行的最小值，后验均值在计时外对照闭式检查：

| $N$ | graph per point, built each time | graph per point, prebuilt | plate, sequential | plate, grouped | by hand |
|---|---|---|---|---|---|
| 100 | 2.80 ms | 1.48 ms | 1.41 ms | 0.24 ms | 0.0014 ms |
| 300 | 8.39 ms | 4.49 ms | 4.31 ms | 0.71 ms | 0.0038 ms |
| 1000 | 28.30 ms | 15.04 ms | 14.22 ms | 2.39 ms | 0.0099 ms |

盘的后验均值与手写 E 步一致到 $8 \cdot 10^{-16}$。分组盘的速度是预建图循环的约 6.3 倍，是逐点建图方式的 12 倍；其耗时是闭式的 170 到 240 倍。基准的第二部分测量大盘：建图和一轮后的标量自由能。

| $N$ | build | free energy, first call | later call |
|---|---|---|---|
| 100 | 0.00 s | 1.311 s | 1.0 ms |
| 1000 | 0.04 s | 0.010 s | 10.3 ms |
| 3000 | 0.05 s | 0.032 s | 33.9 ms |

$N = 100$ 时的第一次调用就是方法编译；后续尺寸会复用编译结果。

### 评审后改了什么（2026-11-02）

对本文件的一次评审（在仓库外进行）对每组计时，找出了剩余开销。以下是修改前在提交 345e03f3 上使用相同模型测量的结果：

- **图的类型随图增长。** `FactorGraph{V,F}` 曾将所有节点名称的元组作为类型参数（已无实际作用，见 `graph.md` §2），`scalar_free_energy` 曾通过一个每个因子对应一个字段的 `NamedTuple`。每个新尺寸都曾触发重新编译：第一次自由能调用在 $N$ = 100、1000、3000 时分别花费 4.1、6.8、14.6 s，后续调用为 13.5、48、311 ms。类型参数已删除，节点列表改为向量而非元组，标量自由能改为对项向量求和（`_factor_terms`）；`factor_free_energies` 仍返回带键的 `GradedEnergy`。
- **建图耗时呈二次增长**：`connect!` 会扫描每条边以查找重复端口（$N = 3000$ 时为 2.2 s）。构建器保存已连接端口的集合。
- **批组重复计算了盘本来只需固定一次的内容。** 在似然组（$N = 1000$ 时总共 7 ms，其中 4.3 ms）中，通过搜索边为每个副本构建输入 `NamedTuple` 花费 3.0 ms，合法性检查花费 1.3 ms，未使用的先验花费 1.2 ms。`plate_schedule` 现在为每个提升的因子 → 变量组保存一个 `_GroupPlan`（每个成员的因子、其按通道组织的边、一种通道布局和方向模式、互不相同的目标，均在构建调度时检查）；扫掠通过这些边读取可用性，只在第一个成员上解析并检查极性，并把先验作为惰性向量传递，仅在读取时求值。`LinearConstraintFactor` 的方法内，逐副本输入列表在通道的编译期元组上构建（过滤推导占了该组一半开销），均值堆叠后进行一次矩阵乘积，精度共享。
- **`GaussianPrior` 曾为每个副本转换协方差。** 现在提供批量方法，在副本共享均值和协方差时只转换一次（`gaussian.md`）。
- **基准也计入了读出开销**（每个副本一次 `Symbol` 和字典查找）；现在只对扫掠计时。

评审中有一项主张错误：它声称 `_step_group!` 构建了 `Vector{Any}` 因子，因此永远无法到达批量 `LinearConstraintFactor` 方法。实际情况是，Julia 的推导式会根据元素确定类型，该向量具有具体类型，因此方法能够正常分发；`test/plates.jl` 现在检查每个计划组分发到哪个方法。

剩余开销分散在变量 → 因子组（每个组各有一个 `excluded_marginal`）、消息提交、输入收集和因子方法中，全部经过未类型化的 `Vector{Any}` 消息存储。要消除约 200 倍的剩余差距，需要批量消息表示：[[L-ADR-0010 Plates get batched message blocks]]，在 `blocks.jl`（`blocks.md`）中实现。上表是修改前的结果；分组盘现在在 $N = 1000$ 时耗时 0.09 ms，自由能耗时 1.1 ms（见 `blocks.md` 中的表）。

## 小批：每盘一个权（L20）

`plate!(template, b, name, B; weight = N//B)` 表示这 $B$ 个副本是来自 $N$ 个点的数据集的一个批。此时标量自由能为

$$F_w = \sum_{\text{nodes outside}} F_a \;+\; w \sum_{i=1}^{B} F_i,\qquad w = N/B,$$

$F_i$ 是副本 $i$ 的因子和变量项。如果每个点以概率 $B/N$ 被包含在一个批中，$F_w$ 对批的期望就是整个数据集的自由能，其参数梯度和 EM 统计的期望也是如此（随机变分推断：Hoffman et al. 2012）。不加权时，盘外的项（例如额外观测或共享参数上的惩罚）的权重会变为应有值的 $N/B$ 倍。

| 读取方 | 有权重时 |
|---|---|
| `scalar_free_energy` | 每个标量化项乘以权重，在块行上和逐节点计算 |
| `free_energy_gradient`、`parameter_step`、全部三个驱动中 | 其梯度；在盘内和盘外都读取的键，每个权重对应一个导数 |
| `moment_statistics`、`em_step`、`fit_em` | 副本统计量乘以权重（`em.md`） |
| `cluster(g, plate, …)`、`as_plate(…; weight)` | 保留权重 |
| 消息、信念、`marginal` | 不缩放 |
| `factor_free_energies`、`variable_corrections` | 每个节点自己的项，不缩放：权重在标量化后应用，而标量化不一定是线性的 |
| `bethe_free_energy`、`SampleBuffer`、分数函数梯度 | 拒绝 |

`show(g)` 会标出加权盘，因此打印的图会显示其自由能是否为估计值。

副本只能共享参数。如果副本共享隐变量，$N-B$ 个缺失点的消息也会缺失，而缩放自由能无法补上它们，因此 `build` 会拒绝加权盘与图其余部分之间的边。本身是因子 `noise_prior` 的参数上的先验每个副本计一次（Lenticulum 的 `noise.md`），加权后共计 $N$ 次，与图中全部 $N$ 个点的情况相同。

权重是 `Rational{Int}`：它乘以 `Float32` 项而不会拓宽类型；权重 1 会被精确识别，并沿用此前的路径。

测试：Lenticulum 的 `test/plate_weights.jl`。在盘外多一个点的随机线性 Gaussian 模型上，每批的缩放自由能都等于闭式；在尺寸为 $B$ 的所有批上，自由能及其梯度（固定信念下使用 ForwardDiff 和 Zygote、重放、隐式伴随）的平均值等于全部 $N$ 个点的结果。

## 调用时的数据（U6）

每个观测有一个 `DataFactor` 时，数据属于图的一部分，新批需要新图和新调度。`InputFactor(channel, i)` 只保存索引，并读取其参数键状态条目的第 `i` 列（或第 `i` 个元素）；在盘上绑定时，所有副本读取同一个条目，`with_data(g, st; data = X)` 会检查尺寸后写入：

```julia
plate!(b, :obs, B; weight = N//B) do p, i
    ...
    factor!(p, :data, InputFactor(:x, i)); connect!(p, :data, :x, :x; direction = Emitting())
end
st = with_data(g, st; data = X)      # X is d × B
```

决定：

- **状态，而不是参数。** 数据是常数：它们不参与求导（读取在 Zygote 下没有切向量），不与参数一起展平，可以是整数或标签，梯度没有与其尺寸对应的条目。
- **绑定因子必须无状态的规则有一个例外。** 该规则存在，是因为保留哪个副本的更新取决于次序。`InputFactor` 从不写入，因此自由能（`_check_tied_state`）、隐式伴随和增量 Gibbs 过程接受只包含数据的状态（`_only_data`）。
- **存储的块是复制品。** 盘中来自数据的消息是一个 `PointBlock`，从 `X` 复制而来，因此调用方重新填充 `X` 不会改变已发送的消息。带记忆的调度按对象同一性比较状态，所以新数据应使用新数组。设备数组会在设备上生成块。

`bench/batch_data.jl` 测因子分析，$d=3$、$k=2$（一个云核，2026-12-25，每批的中位耗时，单位 ms；分组扫掠和自由能；两个自由能逐位相等）：

| $n$ | new graph and schedule | then sweep and free energy | `with_data` | then sweep and free energy |
|---|---|---|---|---|
| 10 | 0.17 | 0.07 | 0.004 | 0.07 |
| 100 | 1.9 | 0.23 | 0.02 | 0.22 |
| 1000 | 39 | 2.2 | 0.18 | 1.8 |

测试：Lenticulum 的 `test/input_data.jl`。在随机模型和一个图中的三批上，消息、自由能和梯度（固定信念、重放、隐式伴随）与用该批构建的图一致，覆盖盘调度和顺序调度、复用的推断缓存，以及随机 EM。

## 它做不到什么

- 批的大小必须与盘一致。`train!` 会在 `first_replicas` 上运行较小的批（见 MyceliumLearning 的 `train.md`）。
- 批量消息仅限 `blocks.md` 所述形式：共享精度的 Gaussian 块、点，以及用于其他内容的逐副本 `VectorBlock`。
- 不支持嵌套盘、在子盘之上再建盘，也不支持共享模板但尺寸不同的盘。
- 批量梯度（每个盘因子行对应一项，见 `blocks.md`）要求该行的消息为块，并要求因子类型具有 `factor_beliefs`；其他行则逐节点在一次 AD 调用中对绑定标量求和。
- 平均场组和共享目标组逐成员运行。
- 绑定因子必须无状态。

## 困难

1. **第一版把第一个副本的因子传给每个副本。** 绑定共享的是参数，而不是因子对象；`DataFactor` 的副本保存不同数据。基准立刻显示了这个问题：盘的自由能相对顺序调度偏离 301 nats。`factor_messages` 现在接受各副本自身因子组成的向量。
2. **组内的独立性不只取决于写入内容。** 一组中的变量 → 因子和因子 → 变量写入从不重叠，但因子的消息还会读取其目标处的 `prior`（排除边际）；目标共享时，其中包含较早成员的消息。因此需要目标不同的条件。
3. **因子分析盘上的 `adjoint = :implicit` 与其他所有驱动都不一致。** 单图在使用默认耦合时也会如此；这已记录为 [[LP-021 The coupled gradient drivers cut diagonal edges at fixed messages]]，并不是盘问题。

## 混合模板（2026-11-03）

`plate_schedule(g)` 对包含平均场节点的分量使用 `_hybrid_tasks`（只有其信念传播聚类必须是树），提升副本 1 的调度，并把调度标记为 `hybrid`，因此 `propagate!` 能在边际上收敛。`test/plates.jl` 将其与同一盘手工提升的调度对照检查。

## 期望传播组（2026-11-03）

`_group_plan` 现在也会为绑定的 `ExpectationPropagationRule()` 节点规划组——前提是目标变量的边按统一顺序形成块行（`_variable_rows`，与 `_cavity_plan` 共享）；计划的 `ep` 字段保存这些行。这种组只在块上运行（`_step_blocks!`：消息块、腔块、`ep_block`），否则逐边通过 `step!` 运行，绝不通过向量化批量的 `factor_messages`——后者会发送未投影的信念传播消息。细节和计时见 `blocks.md`。

## 无参数的未绑定因子（2026-11-15、Feature Backlog I20）

`as_plate` 创建的图会为未绑定因子保留每个副本自己的键，因此其数据因子读取 `dx[1]`、`dx[2]`、…。组和自由能行过去要求使用一个键，因此每条数据消息都经过 `step!`，每个数据能量都经过逐节点循环：在混合盘（$N = 3000$）上，这占 `fit_em` 样本的 27 %。现在，`_group_plan` 和 `_energy_row` 在成员的因子都不可学习时接受使用不同键的成员；计划和行会记录这些键（`_GroupPlan.keys`、`_EnergyRow.keys`，绑定时为 `nothing`）。每次扫掠检查每个键的参数子树和状态是否为空（`_untied_empty`），然后以空树调用一次批量方法；否则，或批调用返回非空状态时，组仍逐边处理，行仍逐节点处理。梯度（`_row_items`）绝不会把未绑定行当作单个键的行。测试：Lenticulum `test/regime_plate.jl`、"untied data factors grouped, and edge by edge when a key is not empty"（计划和行、$-\log p$ 的闭式，以及某个键下带参数子树或状态时的回退——它给出相同的消息和自由能）。

## 另一种块编号的 store（2026-11-15、Feature Backlog P22）

`plate_schedule` 根据 `MessageStore(g)` 的块行（`_block_rows(g)`）一次性构建计划：`_GroupPlan.rows` 和 `_CavityPlan` 保存行号，而不是边。手工从 `EdgeMessages` 构建、行与图相同但编号方式不同的存储区（只能通过内部构造器实现）曾通过旧检查 `_has_rows`——该检查只比较行数——因此计划步骤会读写错误的行：在 $N = 12$ 且两个方向反向编号的回归混合中，$F$ = 2.68，而闭式为 14.54，却没有报错。`sweep!` 现在在每次扫掠中只检查一次两个方向的行编号是否都与图一致（`_graph_layout`：两个方向使用同一向量时只检查一次；否则将每行与盘的边比较一次，不分配内存），否则所有组都不使用计划运行（逐边腔、绑定信念传播组使用 `_step_group!`，其他情况使用 `step!`），从而得到顺序调度的消息。自由能已经按存储区布局查找行（I21）。尚未完成：按存储区自身的编号重新规划；这种存储区只是较慢，结果并不错误。测试：Lenticulum `test/regime_plate.jl`、"PlateSchedule on a store with another block numbering (P22)"：两个方向都反向、只有一个方向反向，以及在新向量中使用图的编号（这会保留计划，并仍在块上扫掠），分别与逐边消息比较到 $10^{-12}$，并与 $-\log p$ 的闭式比较。没有检查时，前三种情形会失败（2.68 对 14.54，或抛出异常）。

## 从名字造盘（2026-11-04）

`as_plate(g, name, n)` 将尚未形成盘的图中名称为 `replica_name(base, i)`（`i = 1:n`）的节点记录为盘：它通过 `plate!` 重放这些节点（因此适用其检查）；当各副本读取同一个键时，因子被绑定，当副本 $i$ 读取 `replica_name(key, i)` 时，因子不绑定；其余节点全部共享，连接两个副本的边会被拒绝。结构编辑（`GraphBuilder(g)`）拒绝盘，因此逐副本编辑后的图可以通过这种方式恢复盘，同时恢复盘调度和批量消息；`cluster(g, plate, name, factors)` 用它保留聚类节点周围的盘（`cluster.md`）。

LP-113 ML-H1。混合 EP 站点循环曾将 Float64 用于矩的临时存储和精度，这会使 BigFloat 和 Float32 站点的类型被窄化，并拒绝 ForwardDiff 切向量。函数屏障现在按提升后的站点类型分配这些缓冲。设备块使用逐列投影，因此主机循环不会索引其数组。类型和导数回归测试是 `test/lp113.jl` 中的 `LP-113 ML-H1`。

## 用在另一个图上的调度（Q55）

计划保存因子，以及调用 `plate_schedule` 时所在图的数据、先验和噪声。直到 2026-12-25，在同一结构的另一个图上扫掠仍会静默使用这些计划，并返回第一个图的答案：为新图中的新数据构建一次后重复使用的调度是错误的。现在调度会记录其图。在另一个图上扫掠会为该图构建计划，并保留最近使用的那个图的计划，因此重复扫掠无需重新规划。两个图只有在完全相同时才算相同，不能仅仅因为外观相似就视为相同。

`with_data` 只改变状态，不改变图；`InputFactor` 只保存索引，因此调用时提供的数据不会受到上述问题影响。测试：Lenticulum 的 `test/schedule_other_graph.jl`（新数据、先验、噪声和绑定，分别与为该图构建的调度和顺序调度比较；主机调度在设备副本上；一次处理八个图）。在几个图之间交替时，每次扫掠都会重新规划，因此应给每个图各自的调度。

## 相同副本的一个对象（Q56）

模板为每个副本构建一个因子，各自带有自己的数组。批量方法使用第一个副本的噪声和先验计算，因此每次扫掠和每次能量计算都要询问所有副本是否属于同一个关系。数组分开时，每次询问都需要逐副本比较，在设备上则每次比较都有一次传输：在 1000 个副本时，这占了一轮扫掠的大部分时间（[[graph_batch]]）。`build` 现在允许盘行的副本在满足下述“相同”条件时共享第一个副本的因子对象，将图复制到设备也会保留这种共享，因此问题可通过 `===` 回答。有差异的副本保留自己的因子，并按此前方式比较。

这里“相同”指类型和位都相同：`0.0` 与 `-0.0` 不同，具有不同导数的对偶数也不同。数组以外的可变对象（包括设备数组）只与自身相同，因此由设备因子构建的盘不会共享因子对象；应先在主机上构建，再复制。`DataFactor` 保持原样，不参与此处的共享。

后果：`g.factors[i].factor` 可能是另一个副本的对象，不要原地修改其数组。测试：Lenticulum 的 `test/shared_relations.jl`（随机先验和噪声，其中一个副本不同，与每个副本单独成图的结果比较，在主机和 JLArrays 上；以及一个副本先验和噪声中的导数）。

## 一轮中从设备的读取（Q26）

根据设备上的数值分支会使主机等待设备。Q56 之后，一次扫掠中这类读取的数量不再取决于副本，剩余读取与组相关。在 JLArrays 上对一批平滑问题计数（$T=4$、$d=3$、34 个组）：此前 365 次读取，现在 125 次。

| what | before | now |
|---|---|---|
| 每条消息的残差 | 每数组一次读取 | 最大值留在设备上、轮末读一次 |
| Gaussian 输入的均值与协方差 | 三次分解：正常吗、均值、协方差 | 一次 |
| 矩阵的对称性 | 两次读取 | 一次 |
| 系数的秩 | 奇异值回设备、再两次读取 | 留在宿主上：一次传输 |
| 两个 Gaussian 块的乘积 | 是否某个精度为零 | 只在非正常消息旁问 |

125 次中有 75 次是 25 个 $3\times3$ 矩阵的 Cholesky 分解主元，每列读取一次。CUDA 的分解无论矩阵大小都读取两次，因此那里的数量应约为 100（未在 CUDA 上计数；时间见 [[graph_batch]]：每轮减少 12 到 23 %）。其余是 25 次对称性测试、14 次秩计算、10 次输入是否为零的测试和残差。带阻尼、相对容差或未批量化消息的扫掠仍会读取每个残差；自由能（此处 247 次读取，此前 298 次）尚未处理。测试：Lenticulum 的 `test/device_transfers.jl` 固定读取次数，并比较主机的消息和残差。
