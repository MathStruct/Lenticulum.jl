#implementation

> 盘：一个模板在一个展开图中对 $n$ 个观测复制、带绑定参数、副本记录、
> 与对每个副本在一次调用中跑同一模板任务的调度。在边际、自由能与梯度上
> 等于 $n$ 个图的循环（`test/plates.jl`）。消息保持为块后
> （`blocks.md`、自 2026-11-03）因子分析 E 步约是手写的 9 倍、
> $N = 1000$ 处从 240 降来（`bench/plates.jl`）。

> 来源：本仓库原创（设计：[[Extending Mycelium]] §2）。加权盘：Hoffman, Blei, Wang & Paisley, *Stochastic Variational Inference*, arXiv:1206.7051, 2012。代码：`plates.jl`、`graph.jl`（`parameter_key`、`parameter_keys`、`tied_factors`）、`passing.jl`（`factor_messages`）、`free_energy.jl`（`free_energy_gradient`、`parameter_step`）、`../../../src/constraint.jl`（批 `factor_messages`）；测试：`../../../test/plates.jl`、Lenticulum `test/plate_weights.jl`、`test/input_data.jl`；基准：`../../../bench/plates.jl`
>
> 文献：[[Bibliography#^hoffman2012stochastic|Hoffman et al. 2012]]
>
> 理论（CT-ML wiki）：[Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

实现：[[L-SPEC-006 Plates]]。

## 参数键与绑定

每个 `FactorNode` 有一个**参数键**（`params`、`parameter_key(node)`）：它
读的 `ps` 与 `st` 的条目。它是节点的名字、除非 `factor!(...; params = key)`
另说、所以无绑定的图行为与之前完全一样。一个键的节点被绑定：

- `LuxCore.initialparameters(rng, g)` 每键一个条目
  （`parameter_keys(g)`）、由读它的第一个节点初始化；
- 每个消息、能量与梯度路径读 `ps[key]` 与 `st[key]`（`step!`、
  `factor_free_energies`、重放与隐式伴随、采样器）；
- 默认梯度驱动在 AD 外求每个节点的固定信念（LP-020）或其平均场边
  际、然后每键一次 AD 调用对绑定节点标量的**和**求导
  （`_tied_scalar`）。耦合驱动对整个 `ps` 求重放的导、所以绑定条目在那
  里无需改动就求和；
- `parameter_step` 每键一个优化器状态。

`build` 检查绑定节点有相同因子类型与相同 `freeze`（两者决定哪些坐标活
动）、且键不是读另一键的节点的名字——那会使 `ps[name]` 歧义。绑定节点
可在其他字段上不同：`DataFactor` 的副本持有不同数据、
`LinearConstraintFactor` 可持有不同噪声协方差（其批消息检查）。

绑定节点也共享其**状态**条目、且必须无状态：一个绑定键有非空状态时
`factor_free_energies`（于是自由能、`parameter_step` 与每个报告状态的梯
度驱动）抛出、因为保留哪个节点的更新会依赖求值次序。绑定因子还必须有同
一形状的参数树、因为共享条目由第一个节点初始化；构造时不检查（不匹配通
常在第一条消息处作为维数错误失败）。

## 盘

`plate!(template, b, name, n)` 在 `PlateBuilder` 上对每个副本调
`template(p, i)`、它添加名为 `name[i]`（`replica_name`）的节点、并把副
本未声明的名字解析为外围图的节点、每个副本共享。因子默认绑定
（`factor!(p, ...; tie = false)` 给每个副本自己的键、
`replica_name(params, i)`）。副本必须以同一次序声明相同节点与边、带相同通
道、方向、耦合、detach 标志与共享节点；检查逐边比较一个签名。图保持一个
`Plate` 记录：节点与边 id 为矩阵、每模板位置一行、每副本一列。盘不嵌
套。

图是**展开的**。每个副本是普通的一组节点、所以 Mycelium 的其他东西不需
要知道盘：推断、自由能、采样与每个梯度驱动都是任何图的。共享参数使副本
是分开的分量；共享变量耦合它们（`test/plates.jl` 两者都有）。

## 调度与分组执行

`PlateSchedule` 是组的列表、每组是每个副本中的同一模板任务（或盘外的一
个任务）。`plate_schedule(g, replica_tasks)` 提升为副本 1 写的调度；
`plate_schedule(g)` 给每个分量其树调度并提升副本 1 的、这需要副本是分开
的分量。

一轮给 `SequentialSchedule(tasks(sched))` 的消息。组内：

- **变量 → 因子**消息只读因子 → 变量消息、没有成员写它们、所以一个循
  环不带 `step!` 计算；
- 绑定信念传播节点（或未绑定且无参数的、下面）的**因子 → 变量**消息在
  `factor_messages(factors, target, polarity, inputs, priors, ps, st)`
  一次调用中计算、极性解析一次——当成员有相同可用通道且目标**不同**变
  量时。共享目标会在顺序次序中在其 `prior` 参数里看到较早成员的消息、
  所以这种组逐成员跑、平均场节点也是；
- `factor_messages` 默认对每个副本依次用 `factor_message`。
  `LinearConstraintFactor` 覆盖它：副本共享其噪声且每副本的输入有相同
  协方差与平坦方向（数据与共享先验）时、度量、其 Cholesky 因子与秩测
  试算一次、每副本花一次矩阵向量乘积（`constraint.md`）。

在 `test/plates.jl` 检查：两个分组轮在每条边、两个方向上给顺序调度的消
息到 $10^{-12}$。

## 速度

`bench/plates.jl`、因子分析的 E 步（$d = 3$、$k = 2$）：一个新 store 与
一轮、五次运行的最小、后验均值在计时外对闭式检查：

| $N$ | graph per point, built each time | graph per point, prebuilt | plate, sequential | plate, grouped | by hand |
|---|---|---|---|---|---|
| 100 | 2.80 ms | 1.48 ms | 1.41 ms | 0.24 ms | 0.0014 ms |
| 300 | 8.39 ms | 4.49 ms | 4.31 ms | 0.71 ms | 0.0038 ms |
| 1000 | 28.30 ms | 15.04 ms | 14.22 ms | 2.39 ms | 0.0099 ms |

盘的后验均值等于手写 E 步到 $8 \cdot 10^{-16}$。分组盘比预建图循环快约
6.3 倍、比每点建图快 12 倍；它比闭式慢 170 到 240 倍。基准的第二部分
计大盘：建图与一轮后的标量自由能。

| $N$ | build | free energy, first call | later call |
|---|---|---|---|
| 100 | 0.00 s | 1.311 s | 1.0 ms |
| 1000 | 0.04 s | 0.010 s | 10.3 ms |
| 3000 | 0.05 s | 0.032 s | 33.9 ms |

$N = 100$ 处第一次调用是方法的编译；后面的尺寸复用它。

### 评审后改了什么（2026-11-02）

本文件的一次评审（仓库外）对每组计时并找到剩下的代价。改动之前、提交
345e03f3 上、同样模型测量：

- **图的类型随图增长。**`FactorGraph{V,F}` 把全部节点名的元组作为类型参
  数（残留、`graph.md` §2）、`scalar_free_energy` 经过每因子一个字段的
  `NamedTuple`。每个新尺寸重编译：第一次自由能调用在 $N$ = 100、1000、
  3000 处花 4.1、6.8、14.6 s、后面调用 13.5、48、311 ms。类型参数没了、
  节点列表是向量而非元组、标量自由能对项的向量求和（`_factor_terms`）；
  `factor_free_energies` 仍返回其键控 `GradedEnergy`。
- **建图是二次的**：`connect!` 对重复端口扫每条边（$N = 3000$ 处
  2.2 s）。builder 保持已连接端口的集合。
- **批组重做了盘固定一次的东西。**似然组（$N = 1000$ 处 7 ms 中的
  4.3 ms）中、搜其边建每个副本的输入 `NamedTuple` 花 3.0 ms、合法性检
  查 1.3 ms、未用先验 1.2 ms。`plate_schedule` 现在为每个提升的因子 →
  变量组存一个 `_GroupPlan`（每成员的因子、其按通道的边、一个通道布局
  与方向模式、不同的目标、调度建立时全部检查）；轮经那些边读可用性、只
  在第一个成员上解析并检查极性、并把先验作为只在被读时求值的惰性向量传
  递。`LinearConstraintFactor` 的方法内、逐副本输入列表在通道的编译期
  元组上建（过滤的推导花了组的一半）、均值堆叠进一个矩阵乘积、精度共
  享。
- **`GaussianPrior` 对每个副本转换其协方差。**它现在有副本共享均值与协
  方差时转换一次的批方法（`gaussian.md`）。
- **基准把读出也计了**（每副本一个 `Symbol` 与字典查找）；现在只计轮。

评审的一个主张是错的：`_step_group!` 建了 `Vector{Any}` 的因子所以从不
到达批 `LinearConstraintFactor` 方法。Julia 的推导取元素的类型、向量是具
体的、方法被分发；`test/plates.jl` 现在检查每个计划的组分发到哪个方法。

剩下的是散开的：变量 → 因子组（各一个 `excluded_marginal`）、提交、输
入收集、与因子方法、全部经过未类型化的 `Vector{Any}` 消息存储。关掉剩下
的约 200 倍因子需要批消息表示：[[L-ADR-0010 Plates get batched message
blocks]]、在 `blocks.jl`（`blocks.md`）实现。上面的表是之前的；分组盘现
在 $N = 1000$ 处花 0.09 ms、自由能 1.1 ms（`blocks.md` 的表）。

## 小批：每盘一个权（L20）

`plate!(template, b, name, B; weight = N//B)` 说这 $B$ 个副本是来自
$N$ 个点的数据集的批。标量自由能于是是

$$F_w = \sum_{\text{nodes outside}} F_a \;+\; w \sum_{i=1}^{B} F_i,\qquad w = N/B,$$

$F_i$ 是副本 $i$ 的因子与变量项。每个点以概率 $B/N$ 在一个批中时、$F_w$
对批的期望是整个数据集的自由能、其参数梯度与 EM 统计的期望也是（随机变
分推断：Hoffman et al. 2012）。没有权、盘外的一项——如进一步的观测或共
享参数上的惩罚——会重 $N/B$ 倍。

| reader | with a weight |
|---|---|
| `scalar_free_energy` | 每个标量化项乘权、块行上与逐节点 |
| `free_energy_gradient`、`parameter_step`、全部三个驱动中 | 其梯度；盘内外都读的键每权一个导数 |
| `moment_statistics`、`em_step`、`fit_em` | 副本的统计乘权（`em.md`） |
| `cluster(g, plate, …)`、`as_plate(…; weight)` | 保留它 |
| 消息、信念、`marginal` | 不缩放 |
| `factor_free_energies`、`variable_corrections` | 每个节点自己的项、不缩放：权在标量化后应用、后者不必线性 |
| `bethe_free_energy`、`SampleBuffer`、分数函数梯度 | 拒绝 |

`show(g)` 命名加权盘、所以打印的图说出其自由能是否是估计。

副本可只共享参数。副本共享隐变量时、$N-B$ 个缺失点的消息也会缺失、缩放
自由能不能补上它们、所以 `build` 拒绝加权盘与图其余部分之间的边。本身是
因子 `noise_prior` 的参数上的先验每副本计一次（Lenticulum 的
`noise.md`）、有权时 $N$ 次、如全部 $N$ 个点在图中那样。

权是 `Rational{Int}`：它乘 `Float32` 项而不加宽、权 1 被精确认出并走之前
的路径。

测试：Lenticulum 的 `test/plate_weights.jl`。在盘外多一个点的随机线性
Gaussian 模型上、每批的缩放自由能等于闭式、尺寸 $B$ 的全部批上自由能与
其梯度（固定信念带 ForwardDiff 与 Zygote、重放、隐式伴随）的平均等于全
部 $N$ 个点的。

## 调用时的数据（U6）

每观测一个 `DataFactor` 时数据是图的一部分、新批需要新图与新调度。
`InputFactor(channel, i)` 只持有其索引并读其参数键的状态条目的列 `i`
（或元素 `i`）；盘上绑定时全部副本读一个条目、
`with_data(g, st; data = X)` 检查尺寸后写它：

```julia
plate!(b, :obs, B; weight = N//B) do p, i
    ...
    factor!(p, :data, InputFactor(:x, i)); connect!(p, :data, :x, :x; direction = Emitting())
end
st = with_data(g, st; data = X)      # X is d × B
```

决定：

- **状态、非参数。**数据是常数：它们不被求导（读在 Zygote 下无切
  向）、不与参数一起展平、可以是整数或标签、梯度没有它们尺寸的条目。
- **绑定因子无状态的规则有一个例外。**它存在是因为保留哪个副本的更新会
  依赖次序。`InputFactor` 从不写、所以自由能（`_check_tied_state`）、
  隐式伴随与增量 Gibbs 通过只持数据的态（`_only_data`）。
- **存储的块是拷贝。**盘的来自数据的消息是一个 `PointBlock`、从 `X` 拷
  贝、所以重填 `X` 的调用方不改变已发送的消息。带内存的调度按同一性比
  较状态、所以新数据应作为新数组来。设备数组给设备上的块。

`bench/batch_data.jl`、因子分析 $d=3$、$k=2$（一个云核、2026-12-25、每批
中位 ms、分组轮与自由能；两个自由能逐位相等）：

| $n$ | new graph and schedule | then sweep and free energy | `with_data` | then sweep and free energy |
|---|---|---|---|---|
| 10 | 0.17 | 0.07 | 0.004 | 0.07 |
| 100 | 1.9 | 0.23 | 0.02 | 0.22 |
| 1000 | 39 | 2.2 | 0.18 | 1.8 |

测试：Lenticulum 的 `test/input_data.jl`。随机模型上、一个图中三批：消
息、自由能与梯度（固定信念、重放、隐式伴随）等于用该批建的图的、带盘与
顺序调度、复用的推断缓存、与随机 EM。

## 它做不到什么

- 批必须有盘的尺寸。`train!` 在 `first_replicas` 上跑更小的
  （MyceliumLearning 的 `train.md`）。
- 批消息只如 `blocks.md` 描述的：共享精度的 Gaussian 块、点、与其余的
  逐副本 `VectorBlock`。
- 无嵌套盘、无盘上的子盘、无共享模板的不同尺寸盘。
- 批梯度（每盘因子行一项、`blocks.md`）需要行的消息为块与有
  `factor_beliefs` 的因子类型；其他行每键一次 AD 调用对逐节点绑定标量求
  和。
- 平均场组与共享目标组逐成员跑。
- 绑定因子必须无状态。

## 困难

1. **第一版把第一个副本的因子传给每个副本。**绑定共享参数、非因子对
   象、`DataFactor` 的副本持有不同数据。基准立刻显示它：盘的自由能对顺
   序调度偏 301 nats。`factor_messages` 现在取副本自己的因子的向量。
2. **组内的独立不只是关于写什么。**组的变量 → 因子与因子 → 变量写从不
   重叠、但因子的消息还读其目标处的 `prior`（排除边际）、目标共享时含
   较早成员的消息。于是有不同目标条件。
3. **因子分析盘上的 `adjoint = :implicit` 与每个其他驱动不一致。**单图
   上也是、带默认耦合：被记录为
   [[LP-021 The coupled gradient drivers cut diagonal edges at fixed
   messages]]、非盘问题。

## 混合模板（2026-11-03）

`plate_schedule(g)` 对带平均场节点的分量用 `_hybrid_tasks`（只有其信念传
播聚类必须是树）、提升副本 1 的、并把调度标 `hybrid`、所以 `propagate!`
在边际上收敛。`test/plates.jl` 对同一盘的手工提升调度检查它。

## 期望传播组（2026-11-03）

`_group_plan` 现在也为绑定 `ExpectationPropagationRule()` 节点计划组——当
目标变量的边以一种次序形成块行（`_variable_rows`、与 `_cavity_plan` 共
享）；计划的 `ep` 字段持有那些行。这种组只在块上跑（`_step_blocks!`：消
息块、腔块、`ep_block`）、否则逐边经 `step!`、从不经向量批的
`factor_messages`——那会发未投影的信念传播消息。细节与计时在
`blocks.md`。

## 无参数的未绑定因子（2026-11-15、Feature Backlog I20）

`as_plate` 造的图对未绑定的因子保留每个副本自己的键、所以其数据因子读
`dx[1]`、`dx[2]`、…。组与自由能行要求一个键、所以每条数据消息经过
`step!`、每个数据能量经过逐节点循环：混合盘（$N = 3000$）上
`fit_em` 样本的 27 %。现在 `_group_plan` 与 `_energy_row` 在成员的因子
都不可学时接受不同键的成员；计划与行记录键（`_GroupPlan.keys`、
`_EnergyRow.keys`、绑定时 `nothing`）。每轮检查每键的参数子树与状态为空
（`_untied_empty`）、然后以空树调批方法一次；否则、或批调用返回非空状态
时、组逐边、行逐节点如前走。梯度（`_row_items`）从不把未绑定行当作一个
键的。测试：Lenticulum `test/regime_plate.jl`、"untied data factors
grouped, and edge by edge when a key is not empty"（计划与行、
$-\log p$ 的闭式、与一键下带参数子树或状态的回退——它给相同消息与自由
能）。

## 另一种块编号的 store（2026-11-15、Feature Backlog P22）

`plate_schedule` 对 `MessageStore(g)` 的块行（`_block_rows(g)`）一次建立
其计划：`_GroupPlan.rows` 与 `_CavityPlan` 持行号、非边。手工从
`EdgeMessages` 建的、行以别的方式编号的 store（只可能经内部构造器）通过
了旧检查 `_has_rows`——它只比较行数——所以计划的步骤读写错的行：
$N = 12$ 且两个方向反编号的回归混合上、$F$ = 2.68 对闭式 14.54、无错
误。现在 `sweep!` 每轮一次检查两个方向按图编号其行（`_graph_layout`：
两个方向同一向量时检查一次；否则每行与盘的边一次比较、无分配）、否则每
组不用其计划跑（逐边腔、绑定信念传播组的 `_step_group!`、否则
`step!`）、它给顺序调度的消息。自由能已按 store 布局找其行（I21）。未
做：为 store 自己的编号重计划；这种 store 慢、不错。测试：Lenticulum
`test/regime_plate.jl`、"PlateSchedule on a store with another block
numbering (P22)"：两个方向反、只一个反、与新向量中的图编号（它保持计划
与块上的轮）、各对逐边消息到 $10^{-12}$ 与 $-\log p$ 的闭式。无检查时
前三个失败（2.68 对 14.54、或异常）。

## 从名字造盘（2026-11-04）

`as_plate(g, name, n)` 把名为 `replica_name(base, i)`、`i = 1:n` 的未成
盘图的节点记录为盘：它经 `plate!` 重放它们（于是其检查适用）、因子在其
副本读一个键时绑定、副本 $i$ 读 `replica_name(key, i)` 时未绑定；其余节
点全部共享、连接两个副本的边被拒绝。结构编辑（`GraphBuilder(g)`）拒绝
盘、所以逐副本编辑过的图这样找回其盘、随之盘调度与批消息；
`cluster(g, plate, name, factors)` 用它把盘保持在聚类节点周围
（`cluster.md`）。

LP-113 ML-H1。混合 EP 位置循环曾用 Float64 做矩暂存与精度、把 BigFloat
与 Float32 位置收窄并拒绝 ForwardDiff 切向。函数屏障现在以提升的位置类
型分配这些缓冲。设备块用逐列投影、所以宿主循环从不索引其数组。类型与导
数回归是 `test/lp113.jl` 中的 `LP-113 ML-H1`。

## 用在另一个图上的调度（Q55）

计划持有因子、随之持有 `plate_schedule` 被调用时那个图的数据、先验与噪
声。直到 2026-12-25、对同一结构的另一个图的轮静默使用它们并返回第一个
图的答案：建一次并为新图中的新数据用的调度是错的。现在调度记录其图。对
另一个图的轮为那个图建计划、并保持最后这种图的计划、所以重复的轮不再计
划。两个图相同当且仅当它们是同一个、不是看起来像。

`with_data` 改状态不改图、`InputFactor` 只持索引、所以调用时给的数据从不
受影响。测试：Lenticulum 的 `test/schedule_other_graph.jl`（对为该图建的
调度与顺序调度的新的数据、先验、噪声与绑定；宿主调度在设备拷贝上；一次
八个图）。几个图间交替在每轮计划；那里给每个图自己的调度。

## 相同副本的一个对象（Q56）

模板每副本建一个因子、各带自己的数组。批方法用第一个副本的噪声与先验计
算、所以它们在每轮与每个能量中问全部副本是否是一个关系。分开的数组时那
是每副本一次比较、设备上每次一个传输：1000 副本处一轮的大半
（[[graph_batch]]）。`build` 现在让盘行的副本在相同时共享第一个的因子
对象、把图拷到设备保持共享、所以问题由 `===` 回答。不同的副本保持自己
的因子、如前比较。

相同指相同类型与相同位：`0.0` 与 `-0.0` 不同、带其他导数的对偶数也是。
数组外的可变对象、设备数组在其中、只与自身相同、所以设备因子建的盘不共
享；在宿主上建并拷贝它。`DataFactor` 不动。

后果：`g.factors[i].factor` 可以是另一个副本的对象。不要原地改其数组。
测试：Lenticulum 的 `test/shared_relations.jl`（带一个不同副本的随机先
验与噪声、对每个副本作为自己的图、宿主与 JLArrays 上；一个副本先验与噪
声中的导数）。

## 一轮中从设备的读取（Q26）

设备数上的分支使宿主等设备。Q56 之后一轮中这种读取的数目不再依赖副
本；剩下的随组走。JLArrays 上对一批平滑问题计数（$T=4$、$d=3$、34 个
组）：365 次读取、现在 125。

| what | before | now |
|---|---|---|
| 每条消息的残差 | 每数组一次读取 | 最大值留在设备上、轮末读一次 |
| Gaussian 输入的均值与协方差 | 三次分解：正常吗、均值、协方差 | 一次 |
| 矩阵的对称性 | 两次读取 | 一次 |
| 系数的秩 | 奇异值回设备、再两次读取 | 留在宿主上：一次传输 |
| 两个 Gaussian 块的乘积 | 是否某个精度为零 | 只在非正常消息旁问 |

125 中的 75 是 25 个 $3\times3$ 矩阵 Cholesky 分解的主元、每列一次读
取。CUDA 的分解无论大小读两次、所以那里数目应约 100（CUDA 上未数；时间
在 [[graph_batch]]：每轮少 12 到 23 %）。其余是 25 次对称测试、14 个
秩、10 次输入是否为零的测试与残差。带阻尼、相对容差、或不批消息的轮仍
读每个残差、自由能（这里 247 次读取、之前 298）没被动过。测试：
Lenticulum 的 `test/device_transfers.jl` 固定数目并比较宿主的消息与残
差。
