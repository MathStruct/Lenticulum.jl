#implementation

> 聚类信念给出的闭式 M 步：`em_step` 从精确信念收集每个聚类因子的矩统计量，并调用因子的 `m_step` 求出最大化参数；`fit_em` 交替执行推断和 M 步，可选用 SQUAREM 加速。当每个待学习因子都位于聚类节点中时，这就是 EM，并且与手写 EM 逐步一致。

> 来源：Varadhan & Roland, *Simple and Globally Convergent Methods for Accelerating the Convergence of Any EM Algorithm*, Scand. J. Statist. 35(2), 2008（SQUAREM，方案 S3）；Delyon, Lavielle & Moulines, *Convergence of a Stochastic Approximation Version of the EM Algorithm*, Ann. Statist. 27(1), 1999（随机 EM）；Cappé & Moulines, *On-Line Expectation–Maximization Algorithm for Latent Data Models*, J. R. Stat. Soc. B 71(3), 2009（其递推）。代码：`em.jl`；Lenticulum 的 `src/m_steps.jl`（约束因子的 `m_step`）；测试：Lenticulum 的 `test/em.jl`、`test/plate_weights.jl`
>
> 文献：[[Bibliography#^varadhan2008squarem|Varadhan & Roland 2008]] · [[Bibliography#^delyon1999saem|Delyon et al. 1999]] · [[Bibliography#^cappe2009online|Cappé & Moulines 2009]]

## 1. 一个 M 步需要什么

在固定信念 $b$ 下，自由能为 $F(b, \theta) = \sum_f \mathbb E_b[-\log f(\theta_f)] - H(b)$，其中与参数有关的部分按参数键分离。对于由 `cluster_form` 定义的因子（残差 $r = \sum_c A_c x_c - C_{:,k}$、噪声 $Q$、权重 $w_k$），$\mathbb E_b[-\log f]$ 只通过其连续通道 $x$（堆叠后）在每个结果 $k$ 上的矩依赖于 $b$：

$$
n_k = \sum_a q_a [k(a) = k], \qquad m_k = \sum_a q_a\, \mathbb E[x \mid a]\, [k(a) = k], \qquad S_k = \sum_a q_a\, \mathbb E[x x^\top \mid a]\, [k(a) = k].
$$

`MomentStats` 保存这些统计量。`_moment_stats` 从 `FrozenClusterBelief` 读取它们：每个指派的均值、该指派所属精度类的协方差（点没有协方差），以及权重 $q_a$。`em_step` 对同一参数键对应的绑定节点和盘子副本求和，然后调用 `m_step(factor, stats, ps, frozen)`，即该因子使 $\mathbb E_b[-\log f]$ 最小的参数，并传入该键的冻结路径（剥去因子键后的聚类节点路径）。没有相应方法的因子保持参数不变。聚类之外的节点在其 `factor_belief` 为 `FrozenClusterBelief` 时也会参与（Lenticulum 的 `RegimeFactor`，一个单因子聚类）。

在精确信念下（每个待学习因子都位于聚类节点中，且推断已收敛），一次 `em_step` 就是一步 EM：自由能等于数据的 $-\log p$，且不会增大。

## 2. `fit_em` 与加速

`fit_em(g, ps, st; schedule)` 反复执行 `sweeps` 次扫掠（E 步），计算自由能并调用 `em_step`，直到 $F$ 的下降量小于 `tol`。返回前还会在最终参数处执行一次 E 步，因此存储和 `Fs[end]` 都对应这些参数。

**当隐变量几乎由参数决定时，EM 很慢。**噪声为 $10^{-3}$ 的开关接入噪声为 0.09 的求和节点时，会将其 $u$ 限制在当前偏移 $b_k$ 上，每次 M 步对 $b$ 的改动都很小。在临时运行中测得（一个数据集、60 个点、两个开关、`test/em.jl` 的模型）：

| switch noise | plain EM | SQUAREM |
|---|---|---|
| $10^{-3}$ | 2306 steps to $\Delta F < 10^{-9}$, contraction 0.990 per step, 18.3 s | 86 cycles, 2.3 s, the same $F$ (70.534082) |
| 0.05 | 57 steps, contraction 0.650, 0.5 s | 7 cycles |

`accelerate = true` 会在可学习子树上运行 SQUAREM 的 S3 循环（θ₁ = M(θ₀)、θ₂ = M(θ₁)、θ′ = θ₀ − 2αr + α²v，α = −‖r‖/‖v‖ ≤ −1，再从 θ′ 执行一步稳定步骤）；如果循环使 $F$ 增大，则回退到 θ₂。`test/em.jl` 检查：在普通 EM 需要超过 1000 步的情形中，它能在少于 200 个循环内到达普通 EM 的不动点。

## 小批量上的随机 EM（L20）

在盘子权重为 $N/B$ 的一个批上（Mycelium 的 `plates.md`），`moment_statistics` 给出当前参数下整个数据集统计量的无偏估计 $\hat s$。仅在这批数据上执行 `em_step` 会针对该批求最大化，因此参数通常会随批次不断变化。`em_step!(running, store, g, ps, st)` 在 `RunningStatistics(; decay = κ)` 中维护平均值

$$
\bar s_t = \bar s_{t-1} + \gamma_t(\hat s_t - \bar s_{t-1}),\qquad \gamma_t = t^{-\kappa},\quad \tfrac12<\kappa\le1,
$$

并针对 $\bar s_t$ 求最大化：这是在线 EM 的递推（Cappé & Moulines 2009；其中观测相互独立，并来自一个数据流），也是 Delyon, Lavielle & Moulines（1999）中的随机逼近，其随机部分来自对隐变量的模拟。该范围内的 $\kappa$ 使 $\sum\gamma_t=\infty$ 和 $\sum\gamma_t^2<\infty$ 成立，这是对步长的通常条件；这里不检查任一定理的其他条件。单步可能使自由能增大，因此没有停止规则，`fit_em` 也不使用这个带运行统计的步骤：调用者需遍历各批次，在当前参数下运行推断，然后执行一步。

在 `test/plate_weights.jl` 中实测：因子分析具有一个隐变量和五个通道，共 60 个点；每批 20 个点，来自 8 种随机划分，$\kappa = 0.7$。到完整数据 EM 不动点的相对距离在 96 步后从 0.88 降至 0.071，在 1440 步后降至 0.014，下降速率约与 $\gamma_t$ 的衰减速率相同；仅对单批执行 `em_step` 时，该距离保持在 0.10 到 0.26 之间。在该不动点处，同一划分下各批的统计量取平均后，所得统计量的最大化参数正是该不动点。

## 3. 在结构搜索上实测

`examples/structure_edits.jl` 配置 `STRUCTURE_FIT=em`（`structure_edits.md`）时，使用带 SQUAREM 的 `fit_em` 代替 300 步 Momentum。从扰动起点拟合生成结构（三个开关、200 个点），在编译后的临时运行中测得：EM 为 1.0 s，而梯度方法为 7.7 s，两者均达到 $F = 504.6574$。每次调用中，E 步（两次扫掠加 $F$）为 0.017 s，`em_step` 为 0.03 s，ForwardDiff 梯度为 0.01 s。`em_step` 分别构建每个副本的信念，而梯度使用盘子的批处理信念。

整个搜索最初改善有限：同日、相同路径和得分下，EM 为 177 s，梯度方法为 192–200 s。拟合当时不是瓶颈：每个新结构的首次拟合要花 11–22 s 编译（每个 `L` 都是新的参数类型，消息循环会针对它特化），过参数化的 `L = 4` 候选需要 130–170 个 SQUAREM 循环才能达到 $\Delta F < 10^{-6}$（30–50 s；其 $F$ 为 504.879，低于梯度拟合所得的值）。逐次拟合计时来自带插桩的临时副本。消息循环不再针对参数树特化（`passing.md` 的 "Compilation per structure"），且示例现在让 EM 在 $\Delta F < 10^{-4}$ 时停止（BIC 的容差为 $10^{-3}$）：搜索使用 EM 时耗时 **58.0 s**，使用梯度步时为 163.8 s，路径和得分相同。

**`examples/structure_clusters.jl`**（`structure_clusters.md`）：基于 `moment_statistics` 的逐因子 M 步非常慢（同样的小噪声开关；1 143 s，且得到更差的结构）；而塌缩 M 步（给定指派后把各 $u$ 积分掉）使搜索耗时降至 181 s，梯度步为 1 121 s，但 EM 搜索走的是另一条路径，并进入生成结构的一个更差局部最优。`fit_em(...; mstep)` 接受调用者提供的这种 M 步。若偏移无约束，库中已经提供：`collapsed_em_step`（[[collapsed_em]]，S3）。

**批处理统计（2026-11-04）。**对于副本共享结构的聚类节点所在的盘行，可以从堆叠信念读取（`FrozenClusterBeliefs`，与批处理自由能所用的相同）：每个因子和结果的 $n_k$、$m_k$ 和 $S_k$ 只需对所有副本的指派做几次矩阵乘积，不再需要为每个副本建立一个信念并循环其指派。不能批处理的行（逐结果形式、输入形状不同的副本）以及盘外节点走逐节点路径；`moment_statistics(...; batched = false)` 可强制走该路径，`test/em.jl` 检查两种路径所得统计量在 $10^{-12}$ 内一致。在 §3 的图上，`em_step` 从 0.03 s 降至 0.003 s，热启动拟合从 1.0 s 降至 0.4 s（300 步梯度为 7.1 s；临时计时）；`structure_edits` 使用 EM 的搜索从 58.0 s 降至 34.9 s，路径和得分相同。

## 4. 它做不到什么

- **聚类外的因子**（单因子聚类除外）没有统计量：因此这里不会用 EM 拟合建立在近似（带环）信念上的待学习因子。
- **仅支持闭式。**没有 `m_step` 的因子保持参数不变；是否将 M 步与其他因子的梯度步混合，由调用者决定（广义 EM）。
- **每个结构分别编译**会主导结构搜索的首次拟合；这是类型化推断代码的性质，而不是 EM 本身的性质（LP-023 的 "类型化执行计划"）。

## 5. 困难

1. **第一个测试多比较了一步。**`fit_em` 在每个 E 步后运行一个 M 步，所以 `iters = steps + 1` 执行了 `steps + 1` 个 M 步，得到的图似乎比手写 EM 超前一步。修正计数后，迭代点在 $10^{-10}$ 内一致。
2. **普通 EM 在开关测试中未收敛**（500 步后，$F$ 仍每次下降 0.002）：原因见 §2 的微小开关噪声，因此引入 SQUAREM。
3. **第一次加速拟合耗时 12 s。**外插曾从扁平向量以视图重建参数（`ReshapedArray`），这产生了一种会让推断重新编译的新参数类型；后来改为实体化为普通数组（首次拟合 1.6 s，之后为 1.0 s）。自 Q37 起已没有扁平向量，外插改为逐叶广播。

## 6. 2026-11-05 的评审（Mistral 经 `vibe`）

对 `em.jl` 与 `src/m_steps.jl` 的只读评审数值检查了统计量、批处理布局和 M 步的最小化参数，确认它们正确。评审报告了三个静默错误，均已确认并修复：

1. 批处理统计遇到副本间不同的已观测离散输入（批处理形状，`cluster.md` 的 "Review of 2026-11-05"）；已测试。
2. `fit_em` 曾把 $F$ 的任何上升都当作收敛（`Fs[end-1] - F < tol`）。现在要求 $|\Delta F| <$ `tol`；精确信念下 $F$ 不会上升，近似信念下上升不代表收敛。
3. 固定结构不同的绑定因子（不同的 `output_coeff`）会把统计量汇总到第一个因子名下。`m_step_signature(factor)` 给出该结构的名称，`em_step` 拒绝合并签名不同的因子；已测试（`test/em.jl`）。

先尝试了 Codex。包括配置的默认模型在内，所有模型都被拒绝，提示使用 ChatGPT 账户时不支持 Codex。

## 用调用点的参数检测 `m_step`（GH-22，2026-11-17）

`_has_m_step(f)` 曾通过 `which(m_step, Tuple{typeof(f), MomentStats, Any, Any})` 查询，因此对参数类型特化的方法（例如 `ps::NamedTuple`）不可见——这些参数取 `Any` 时，`which` 只会找到回退方法——因子也会被静默跳过，而不是使用其 M 步。现在检测会使用该调用的具体参数树和冻结列表查询（`_has_m_step(f, ps, frozen)`），这正是 `m_step` 本身分派所依据的信息。测试：MyceliumLearning 的 `test/m_step_detection.jl`——类型化参数扩展只对自身参数类型被检测到，不对其他类型检测；普通回退方法则不会被检测到。

## 元素类型

P32 让 `MomentStats{T}` 用 `T` 保存质量、均值和二阶矩。`MomentStats(channels, dims, K)` 仍默认使用 Float64；显式的 `MomentStats{T}(channels, dims, K)` 构造器选择存储类型。收集器会提升信念均值和权重的浮点类型，空矩缓冲区和协方差也包含在内。不会缩窄任何数据或参数的类型。`_add!(a, b)` 在能够表示提升后的类型时就地修改并返回 `a`；否则返回提升后的副本。调用者必须保留返回值，`_push_stats!` 现在就是这样。现有的 `::MomentStats` M 步方法接受所有参数化类型。

自由能历史从首个能量的类型出发，必要时按类型提升加宽。SQUAREM 的界使用 `one(nv)`，而非 Float64 常数。`test/element_type.jl` 用可精确表示的 Float64 参考值核对收集到的 Float32 统计量和混合汇总结果；Lenticulum 的 `test/p31_element_type.jl` 用加权回归 oracle 核对实际的 Float32 EM 更新和历史。共享的堆叠聚类信念保持 Float64；Float32 采用逐副本收集。这些改动不会扩展 EM 所支持的微分或设备路径。

此处此前记录的一个限制——即可学习聚类还包含空参数的固定因子时，SQUAREM 的扁平向量会提升为 Float64——已随扁平向量一同消失（Q37）；`test/element_type.jl` 的 P33 测试集检查 Float32 参数和历史。

## 设备数组（Q7）

MomentStats 用抽象数组保存各结果的质量、均值之和与二阶矩之和。Adapt 会移动这三个数组，并保留通道顺序和维度。设备 M 步夹具直接构造这些统计量，并在 Lenticulum 中检查参数更新。

统计量在宿主上累积。`_moment_stats` 先把设备上的冻结聚类信念（`FrozenClusterBelief`、`FrozenClusterBeliefs`）复制到宿主，每个数组传输一次；其循环按指派和类别索引信念，在设备上曾因此使用标量索引（LP-113, ML-H10）。M 步随后在 `ps` 所在设备上返回参数。Lenticulum 的 `test/lp113.jl` 在 JLArrays 聚类盘上将 `moment_statistics`（批处理与逐副本）和 `em_step` 与宿主运行结果对照；未测试 CUDA。

## EM 的问题/缓存形式（Q11c，C9）

`EMProblem(g, ps, st)` 是问题，`EM(schedule; sweeps = 2, accelerate = false, mstep = em_step)` 是算法，`fit_em(g, ps, st; kw...)` 是包装 `solve(EMProblem(g, ps, st), EM(...); iters, tol, store)`。`init` 保存存储（给定 `store` 时使用调用者的存储，即热启动）、`iters`、`tol`、当前参数、只计算一次的可学习键（`lkeys`，而不是每次调用都计算）以及能量历史。加速用的树（`θ0`、`r`、`v`）仍留在每一步的局部变量中，与 `fit_em` 相同：若在 `init` 中定好缓冲区大小，之后用另一尺寸或类型的参数调用 `reinit!` 就会出错（会话对 Q11c 的评审）。历史仍是 `fit_em` 一直使用的增长向量——从 `Union{}[]` 开始，在 `_push_energy!` 中按类型提升加宽，因此返回的 `Fs` 保持其类型（若在 `init` 中预先定型，会在对偶数下改变该类型并破坏逐位相等的要求）；参数保持为不可变的命名树，所以 M 步仍按设计分配新参数。

`step!(cache)` 是 `fit_em` 循环体的一次迭代——先执行 E 步（把自由能推入历史）、检查 `|ΔF| < tol`（上升不代表收敛），再执行 M 步或 SQUAREM 循环——此外，恰在迭代预算耗尽且未收敛时，还执行 `fit_em` 的后置 E 步。因此，在 `iters = k` 的缓存上调用 `step!` k 次，对每个 k 都等于 `fit_em(...; iters = k)`（包括 `iters = 0`），且 `solve!(init(...))` 与 `fit_em(...)` 逐位相等。`solve!` 反复循环 `step!`，直到收敛或耗尽预算，并返回 `(ps, Fs, store)`。`reinit!(cache; ps, st, reset = true)` 总是重置循环状态，仅在 `reset` 为真时重置存储的消息（保留钉住项），以镜像 `fit_em` 的热 `store`。测试：Lenticulum 的 `test/solver_caches.jl`（在 `em.jl` 夹具上与 `fit_em` 逐位对照，带和不带 `accelerate`、`step!` k 次与 `iters = k` 对照、自定义 `mstep`、`iters = 0`，以及无学习因子的图）。

**Codex 对 Q11c 的评审之后（2026-11-27）。**带新参数的 `reinit!` 会重新计算可学习键（缺少其中一个旧键的树曾使 SQUAREM 的展平操作抛出异常）；`reset = true` 也会丢弃存储的 `AndersonSchedule` 记忆；缓存接受任何存储类型，与 `fit_em` 相同（其他类型的存储需要 `sweep!` 和 `scalar_free_energy`，`reset = true` 时还需要 `reset!`）。抛出异常的 `step!` 会使缓存停留在抛出异常时所处的迭代：再次求解前先调用 `reinit!`（旧的 `fit_em` 没有可保留的状态）。测试：`test/em_cache.jl`，对照冻结在 `test/support/fit_em_reference.jl` 中的 Q11c 之前的循环。

## LP-113 修复（Q30b）

- **EM 中由 trait 标记冻结的因子（`ML-H3`）。**`moment_statistics` 与 `_learnable_keys` 检查了节点上的 `islearnable` 和 `freeze === :all`，但未检查 `LenticulumCore.isfrozen`，所以 `isfrozen(f) == true` 且 `freeze = ()` 的因子其参数仍会被更新（且会被 SQUAREM 展平）。`moment_statistics`（批处理与非批处理、独立与聚类情形）和 `_learnable_keys` 现在都会跳过 `isfrozen` 因子。测试：`test/lp113.jl` 的 `LP-113 ML-H3`。
- **SQUAREM 外插守卫与设备数组（`ML-H4`）。**在外插点 `pext` 处，`_em_estep` 有 `_try_estep` 守卫，而 `alg.mstep` 没有，因此 M 步的定义域失败会中止 `fit_em`。`_try_mstep` 现在会捕获 `pext` 处的 `DomainError`、`PosDefException` 和 `SingularException`，并回退到普通 EM 步 `p2`（普通 EM 步中的异常以及其他异常仍会继续传播）。此外，`_dense(::AbstractArray)` 曾调用 `Array(x)`，把设备数组搬到宿主；现在改为 `copy(x)`，使 `_unflatten` 的视图在输入数组所在的后端上实体化（宿主为 `Array`，设备为 `JLArray`/`CuArray`）；Q37 已随扁平向量移除 `_dense`。测试：`test/lp113.jl` 的 `LP-113 ML-H4`。
- **绑定到冻结因子的键（Q30b 评审，Codex）。**绑定节点共享一个参数子树，因此只要任一冻结因子使用某个键，该键就会对所有这些节点固定（`_frozen_keys`），即使另有可学习因子也共享该键。测试：`LP-113 ML-H3: a key shared with a frozen factor is pinned`。

## SQUAREM 逐叶进行，以及拒绝后的存储（Q37）

Q30b 的评审（Codex，探针在 `../Lenticulum.jl-Review-2026-12-06/q30/review-q30b/`）遗留了三个限制，全部源自 SQUAREM 的扁平向量或其回退：

- 展平会把待学习子树提升为同一个元素类型，因此 Float32 叶旁边有 Float64 叶时，返回时会变成 Float64；混合聚类中冻结因子的叶也一样（`-0.0` 变成 `0.0`）。
- 拼接宿主叶和设备叶时会进行标量索引；普通 EM 则可以正常工作。
- 外插被拒绝后（M 步抛出异常，或 `Fnew > F`），存储中仍是被拒绝点的消息，下一次 E 步会从这些消息开始：如果 `sweeps` 太少而无法收敛，下一个 M 步看到的便是被拒绝点的腔（两个一元因子扫掠一次时：腔均值为 1.0，普通 EM 为 -0.5）。

现在外插直接作用在树上：`r = θ₁ − θ₀` 和 `v = (θ₂ − θ₁) − r` 逐叶广播，`‖r‖` 和 `‖v‖` 通过 `hypot` 合并各叶的范数；每个叶的范数按其最大条目缩放，并在其所在设备上归约，每个叶再以转换为自身元素类型的 α 广播外插（Float64 的 α 会把 Float32 叶加宽）。若某叶的 `r` 和 `v` 都为零，即两个 M 步都未改变它，则原样返回。缩放方式和 `v` 的形式来自下文的评审：朴素的平方和会在 Float32 中于 1e-30 下溢、于 1e20 溢出，而扁平向量的 `LinearAlgebra.norm` 不会；在 `floatmax` 处的叶上，`2θ₁` 会溢出。Lenticulum 的 `test/solver_caches.jl` 仍发现在混合回归夹具上，加速 EM 与 Q11c 之前冻结的循环逐位相等；一般而言，最后几位可能不同。

在外插 E 步之前，先复制存储的消息（`_em_snapshot`：复制两个方向的信念向量、迭代标签和块，而不是信念本身；扫掠会替换信念，从不原地修改）；循环回退到 θ₂ 时把它们放回，存储的 `AndersonSchedule` 记忆也同样处理（复制其历史向量；替换其中条目，从不修改条目本身）。下一次 E 步于是从普通 EM 所在的起点开始，并带有相同的 Anderson 历史。该复制每个循环只需两个指针向量，与此相对，重新运行则需要一次 E 步的代价。只有 `MessageStore` 会恢复；其他存储类型（调用者自己的）仍与之前一样保留被拒绝点的消息。

测试：`test/lp113.jl` 的 `LP-113 Q37`（三种情形在改动前均会失败；范数、`floatmax` 处的叶和 Anderson 记忆则在本改动的第一版上均会失败）。

它做不到的（Q37 的评审，Codex，两者都已复现并保留）：
- 若叶是数组视图（`SubArray`），外插返回的会是普通数组，与之前经 `_dense` 处理时相同；外插点是新数组，因此不可能仍是调用者父数组的视图。
- `MessageStore` 以外的存储（带有自身 `sweep!` 的包装）在拒绝后不会恢复：其消息仍是被拒绝点的消息，与 Q37 之前相同。需要恢复的存储类型须自行添加 `_em_snapshot` 和 `_em_restore!` 方法；各调度状态中只恢复 Anderson 的记忆。

每个 E 步都在其扫掠和能量求值中传递当前因子状态。M 步读取该状态。SQUAREM 用单独的副本评估试探点，并在拒绝时恢复已接受的状态。最终状态应从 `cache.st` 读取。

EM 要求每次 E 步至少执行一次扫掠，且迭代预算非负。
