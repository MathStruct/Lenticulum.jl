#implementation

> 由聚类信念得到的闭式 M 步：`em_step` 从精确信念收集每个聚类因子的矩
> 统计并向因子要其最大化为（`m_step`）；`fit_em` 交替推断与 M 步，可选 SQUAREM 加速。每个被学习的因子都在
> 聚类节点中时这就是 EM，且它逐步复现手写的 EM。

> 来源：Varadhan & Roland, *Simple and Globally Convergent Methods for Accelerating the Convergence of Any EM Algorithm*, Scand. J. Statist. 35(2), 2008（SQUAREM，方案 S3）；Delyon, Lavielle & Moulines, *Convergence of a Stochastic Approximation Version of the EM Algorithm*, Ann. Statist. 27(1), 1999（随机 EM）；Cappé & Moulines, *On-Line Expectation–Maximization Algorithm for Latent Data Models*, J. R. Stat. Soc. B 71(3), 2009（其递推）。代码：`em.jl`；Lenticulum 的 `src/m_steps.jl`（约束因子的 `m_step`）；测试：Lenticulum 的 `test/em.jl`、`test/plate_weights.jl`
>
> 文献：[[Bibliography#^varadhan2008squarem|Varadhan & Roland 2008]] · [[Bibliography#^delyon1999saem|Delyon et al. 1999]] · [[Bibliography#^cappe2009online|Cappé & Moulines 2009]]

## 1. 一个 M 步需要什么

固定信念 $b$ 处自由能是 $F(b, \theta) = \sum_f \mathbb E_b[-\log f(\theta_f)] - H(b)$，其依赖参数的部分按参数键分离。对一个由 `cluster_form` 陈述的因子（残差 $r = \sum_c A_c x_c - C_{:,k}$、噪声 $Q$、权重 $w_k$），$\mathbb E_b[-\log f]$ 只经其连续通道 $x$（堆叠）逐结果 $k$ 的矩依赖 $b$：

$$
n_k = \sum_a q_a [k(a) = k], \qquad m_k = \sum_a q_a\, \mathbb E[x \mid a]\, [k(a) = k], \qquad S_k = \sum_a q_a\, \mathbb E[x x^\top \mid a]\, [k(a) = k].
$$

`MomentStats` 持有它们。`_moment_stats` 从 `FrozenClusterBelief` 读它们：逐
指派的均值、该指派精度类的协方差（点没有）、以及权重 $q_a$。`em_step` 对一个参数键的绑定节点与盘子副本求和，然后调用 `m_step(factor, stats, ps, frozen)`——该因子对 $\mathbb E_b[-\log f]$ 的最小化子——带该键的冻结路径（剥去因子键后的聚类节点路径）。没有方法的因子保持其参数。聚类之外的节点在其 `factor_belief` 是 `FrozenClusterBelief` 时参与（Lenticulum 的 `RegimeFactor`，一个单因子聚类）。

带精确信念（每个学习因子都在聚类节点中、推断收敛）时一次 `em_step` 就是一步 EM：自由能是数据的 $-\log p$，且它不增。

## 2. `fit_em` 与加速

`fit_em(g, ps, st; schedule)` 交替 `sweeps` 次扫掠（E 步）、自由能与 `em_step`，直到 $F$ 的下降小于 `tol`。它在返回的参数处以一次 E 步结束，所以存储与 `Fs[end]` 属于它们。

**隐变量几乎被参数决定时 EM 慢。**一个噪声 $10^{-3}$ 的开关喂给噪声 0.09 的求和时，把其 $u$ 钉在当前偏移 $b_k$ 上，每个 M 步只微微移动 $b$。临时运行实测（一个数据集、60 个点、两个开关、`test/em.jl` 的模型）：

| 开关噪声 | 普通 EM | SQUAREM |
|---|---|---|
| $10^{-3}$ | 2306 步到 $\Delta F < 10^{-9}$，每步收缩 0.990，18.3 s | 86 循环，2.3 s，同一 $F$（70.534082） |
| 0.05 | 57 步，收缩 0.650，0.5 s | 7 循环 |

`accelerate = true` 对可学习子树运行 SQUAREM 的 S3 循环（θ₁ = M(θ₀)、θ₂ = M(θ₁)、
θ′ = θ₀ − 2αr + α²v，α = −‖r‖/‖v‖ ≤ −1，再从 θ′ 起一步稳定），循环升高 $F$ 时回退到 θ₂。`test/em.jl` 检查它在普通 EM 要 1000 多步的地方 200 循环内到达普通 EM 的不动点。

## 小批量上的随机 EM（L20）

在一个盘子权重为 $N/B$ 的批上（Mycelium 的 `plates.md`），`moment_statistics` 给出当前参数下数据集统计的无偏估计 $\hat s$。单对它做 `em_step` 是对批最大化，一般参数会随批移动。`em_step!(running, store, g, ps, st)` 在 `RunningStatistics(; decay = κ)` 中保持平均

$$
\bar s_t = \bar s_{t-1} + \gamma_t(\hat s_t - \bar s_{t-1}),\qquad \gamma_t = t^{-\kappa},\quad \tfrac12<\kappa\le1,
$$

并对 $\bar s_t$ 最大化：在线 EM 的递推（Cappé & Moulines 2009，那里是从流上独立观测）、如 Delyon, Lavielle & Moulines（1999）的随机逼近，其随机部分是对隐变量的模拟。该范围的 $\kappa$ 给出 $\sum\gamma_t=\infty$ 与 $\sum\gamma_t^2<\infty$，即对步长的常见条件；两个定理的其余条件此处不检查。一步可以升高自由能，所以没有停止规则，`fit_em` 不用它：调用者循环批、在当前参数处跑推断、走一步。

在 `test/plate_weights.jl` 中实测：一个隐变量五个通道的因子分析，60 个点，来自 8 个随机划分的 20 点批，$\kappa = 0.7$。到全数据 EM 不动点的相对距离 96 步后从 0.88 降到 0.071、1440 步后 0.014，与 $\gamma_t$ 大致同速；单批的 `em_step` 停在 0.10 到 0.26。在该不动点，一个划分的批的统计平均到以其为最大化解的统计。

## 3. 在结构搜索上实测

`examples/structure_edits.jl` 配 `STRUCTURE_FIT=em`（`structure_edits.md`）用带 SQUAREM 的 `fit_em` 替代 300 步 Momentum。生成结构（三个开关、200 个点）从扰动起点的一次拟合，编译后的临时运行实测：1.0 s 对 7.7 s，两者都到 $F = 504.6574$。每次调用：E 步（两次扫掠加 $F$）0.017 s、`em_step` 0.03 s、ForwardDiff 梯度 0.01 s。`em_step` 自己构建每个副本的信念；梯度用盘子的批处理信念。

整个搜索起初改进不多，同日同路径同得分下 177 s 对 192–200 s。拟合在那里不是瓶颈：每个新结构的第一次拟合花 11–22 s 编译（每个 `L` 是新的参数类型，消息循环对它特化），过参数化的 `L = 4` 候选要 130–170 个 SQUAREM 循环到 $\Delta F < 10^{-6}$（30–50 s；其 $F$、504.879，低于梯度拟合的）。逐拟合计时来自带插桩的临时副本。消息循环不再对参数树特化（`passing.md` 的 "Compilation per structure"），且示例让 EM 停在 $\Delta F < 10^{-4}$（BIC 到 $10^{-3}$）：搜索用 EM 用时 **58.0 s**，对梯度步的 163.8 s，路径与得分相同。

**`examples/structure_clusters.jl`**（`structure_clusters.md`）：建立在 `moment_statistics` 上的逐因子 M 步爬行（同样的小噪声开关；1 143 s，更差的结构），而一个塌缩 M 步——给定指派把各 $u$ 积分掉——把搜索带到 181 s，对梯度步的 1 121 s，路径不同、进入生成结构更差的局部最优。`fit_em(...; mstep)` 接受这样的调用者提供的 M 步。偏移无约束处库里有它：`collapsed_em_step`（[[collapsed_em]]，S3）。

**批处理统计（2026-11-04）。**副本共享结构的聚类节点盘子行从其堆叠信念读取（`FrozenClusterBeliefs`，与批处理自由能用的相同）：逐因子逐结果，$n_k$、$m_k$ 与 $S_k$ 是对全部副本指派的几个矩阵乘积，而非每副本一个信念加对其指派的循环。不可批的行（逐结果形式、输入形状不同的副本）与盘子外的节点走逐节点路径；`moment_statistics(...; batched = false)` 强制之，`test/em.jl` 检查两者给出的统计一致到 $10^{-12}$。在 §3 的图上，`em_step` 从 0.03 s 降到 0.003 s，热拟合从 1.0 s 降到 0.4 s（300 步梯度 7.1 s；临时计时）；带 EM 的 `structure_edits` 搜索从 58.0 s 到 34.9 s，路径与得分相同。

## 4. 它做不到什么

- **聚类外的因子**（单因子聚类除外）没有统计：这里 EM 不拟合建立在近似（带环）信念上的学习因子。
- **只有闭式。**没有 `m_step` 的因子保持参数；把 M 步与其余因子的梯度步混合是调用者的事（广义 EM）。
- **逐结构的编译**主导结构搜索的首次拟合；那是类型化推断代码的属性，不是 EM 的（LP-023 的 "typed execution plans"）。

## 5. 困难

1. **第一个测试多比较了一步。**`fit_em` 在每个 E 步后跑一个 M 步，所以 `iters = steps + 1` 执行了 `steps + 1` 个 M 步，图看起来比手写 EM 超前一步。计数修正后迭代点一致到 $10^{-10}$。
2. **普通 EM 在开关测试中不收敛**（500 步，$F$ 仍以 0.002 下降）：§2 的微小开关噪声。故有 SQUAREM。
3. **第一次加速拟合花了 12 s。**外插从扁平向量以视图重建参数（`ReshapedArray`），一个让推断重新编译的新参数类型；那时改为实体化为普通数组（首次拟合 1.6 s，之后 1.0 s）；自 Q37 起没有扁平向量了，外插逐叶广播。

## 6. 2026-11-05 的评审（Mistral 经 `vibe`）

对 `em.jl` 与 `src/m_steps.jl` 的只读评审数值核对了统计、批处理布局与 M 步的最小化子，发现它们正确。它报告了三个静默错误，全部确认并修复：

1. 批处理统计遇副本间不同的被观测离散输入（批处理形状，`cluster.md` 的 "Review of 2026-11-05"）；已测试。
2. `fit_em` 把 $F$ 的任何上升当作收敛（`Fs[end-1] - F < tol`）。现在要求 $|\Delta F| <$ `tol`；带精确信念 $F$ 不升，带近似信念上升不是收敛。
3. 固定结构不同的绑定因子（不同的 `output_coeff`）把统计汇到第一个因子的名下。`m_step_signature(factor)` 为该结构命名，`em_step` 拒绝合并不等的签名；已测试（`test/em.jl`）。

先试了 Codex。包括配置的默认在内，每个模型都被拒绝，理由是"not supported when using Codex with a ChatGPT account"。

## 用调用点的参数检测 `m_step`（GH-22，2026-11-17）

`_has_m_step(f)` 曾问 `which(m_step, Tuple{typeof(f), MomentStats, Any, Any})`，所以对参数类型特化的方法（比如 `ps::NamedTuple`）不可见——这些参数取 `Any` 的 `which` 只找到回退——因子被静默跳过而非使用其 M 步。检测现在用该调用的具体参数树与冻结表查询（`_has_m_step(f, ps, frozen)`），即 `m_step` 自己将分派的依据。测试：MyceliumLearning 的 `test/m_step_detection.jl`——类型化参数扩展对自己的参数类型被检测到、对别的不被，普通回退不被。

## 元素类型

P32 让 `MomentStats{T}` 用 `T` 存质量、均值与二阶矩。`MomentStats(channels, dims, K)` 保留 Float64 默认；显式的 `MomentStats{T}(channels, dims, K)` 构造器选择存储。收集器选取信念均值与权重的浮点提升，含空矩缓冲与协方差。不收窄任何数据或参数。`_add!(a, b)` 在 `a` 能表示提升后的类型时改动并返回 `a`；否则返回提升后的副本。调用者必须保留返回值，`_push_stats!` 现在就是这样。既有的 `::MomentStats` M 步方法接受全部参数化。

自由能历史从首个能量的类型出发，必要时按提升加宽。SQUAREM 的界用 `one(nv)` 而非 Float64 常数。
`test/element_type.jl` 对可精确表示的 Float64 参考核对收集到的 Float32 统计与混合汇总；Lenticulum 的 `test/p31_element_type.jl` 对加权回归 oracle 核对真实的 Float32 EM 更新与历史。
共享的堆叠聚类信念保持 Float64；Float32 走逐副本收集。这些改动不扩展 EM 受支持的微分或设备路径。

此处从前记录的一个限制——可学习聚类同时持有空参数的固定因子时 SQUAREM 的扁平向量加宽到 Float64——随扁平向量消失（Q37）；
`test/element_type.jl` 的 P33 测试集检查 Float32 参数与历史。

## 设备数组（Q7）

MomentStats 为结果质量、均值和与二阶矩和持有抽象数组。Adapt
移动全部三个并保留通道顺序与维度。设备 M 步夹具直接构造这些统计并在 Lenticulum 中检查参数更新。

统计在宿主上累积。`_moment_stats` 先把设备上的冻结聚类信念（`FrozenClusterBelief`、`FrozenClusterBeliefs`）整体拷到宿主，每数组一次传输；其循环按指派与按类索引信念，设备上曾是标量索引（LP-113, ML-H10）。M 步随后在 `ps` 的设备上返回参数。Lenticulum 的 `test/lp113.jl` 在 JLArrays 聚类盘子上对宿主运行核对 `moment_statistics`（批处理与逐副本）与 `em_step`；未测 CUDA。

## EM 的问题/缓存形式（Q11c，C9）

`EMProblem(g, ps, st)` 是问题，`EM(schedule; sweeps = 2, accelerate = false, mstep = em_step)` 是算法，`fit_em(g, ps, st; kw...)` 是包装
`solve(EMProblem(g, ps, st), EM(...); iters, tol, store)`。`init` 持有存储（给定 `store` 时用调用者的——一次热启动）、`iters`、`tol`、当前参数、一次算出的可学习键（`lkeys`，不逐次调用）、以及能量历史。加速的树（`θ0`、`r`、`v`）留在每步的局部，如同 `fit_em`：在 `init` 定尺寸的缓冲在带另一尺寸或类型参数的 `reinit!` 之后会错（会话对 Q11c 的评审）。历史是 `fit_em` 一直用的那个增长向量——从 `Union{}[]` 出发在 `_push_energy!` 中按提升加宽，所以返回的 `Fs` 保持其类型（在 `init` 预先定型会在对偶下改变该类型并破坏逐位规则）；参数保持不可变的命名树，所以 M 步仍按设计分配新参数。

`step!(cache)` 是 `fit_em` 循环体的一次迭代——E 步（自由能推入历史）、`|ΔF| < tol` 检查（上升不是收敛）、然后 M 步或 SQUAREM 循环——加上恰在迭代预算耗尽而未收敛时的 `fit_em` 后置 E 步，所以在 `iters = k` 的缓存上 `step!` k 次对每个 k 等于 `fit_em(...; iters = k)`（含 `iters = 0`），且 `solve!(init(...))` 逐位等于 `fit_em(...)`。`solve!` 循环 `step!` 直到收敛或预算，返回 `(ps, Fs, store)`。
`reinit!(cache; ps, st, reset = true)` 总是重置循环状态，仅在 `reset` 为真时重置存储的消息（保留钉住的），镜像 `fit_em` 的热 `store`。测试：Lenticulum 的 `test/solver_caches.jl`（对 `em.jl` 夹具逐位对 `fit_em`，带与不带 `accelerate`、`step!` k 次对 `iters = k`、自定义 `mstep`、`iters = 0`、无学习因子的图）。

**Codex 对 Q11c 的评审之后（2026-11-27）。**带新参数的 `reinit!` 重算可学习键（少了旧键的树曾让 SQUAREM 的展平抛出）；`reset = true` 也丢弃存储的 `AndersonSchedule` 记忆；缓存接受任何存储类型，如同 `fit_em`（别类型的存储需要 `sweep!` 与 `scalar_free_energy`，`reset = true` 时还需要 `reset!`）。抛出异常的 `step!` 让缓存留在它所在的迭代：再解之前先 `reinit!`（旧的 `fit_em` 没有状态可留）。测试：`test/em_cache.jl`，对照冻结在 `test/support/fit_em_reference.jl` 中的 Q11c 之前的循环。

## LP-113 修复（Q30b）

- **EM 中 trait 冻结的因子（`ML-H3`）。**`moment_statistics` 与 `_learnable_keys` 检查了节点上的 `islearnable` 与 `freeze === :all`，但没检查 `LenticulumCore.isfrozen`，所以 `isfrozen(f) == true` 且 `freeze = ()` 的因子仍被更新参数（且被 SQUAREM 展平）。`moment_statistics`（批与不批、独立与聚类）与 `_learnable_keys` 现在都跳过 `isfrozen` 因子。测试：`test/lp113.jl` 的 `LP-113 ML-H3`。
- **SQUAREM 外插守卫与设备数组（`ML-H4`）。**外插点 `pext` 处，`_em_estep` 有 `_try_estep` 守卫而 `alg.mstep` 没有，所以 M 步的域失败中止 `fit_em`。`_try_mstep` 现在捕获 `pext` 处的 `DomainError`、`PosDefException` 与 `SingularException` 并回退到普通 EM 步 `p2`（普通 EM 步与其余异常仍传播）。另外，`_dense(::AbstractArray)` 曾调用 `Array(x)`，把设备数组搬到宿主；改为 `copy(x)`，使 `_unflatten` 的视图在输入数组自己的后端上实体化（宿主 `Array`、设备 `JLArray`/`CuArray`）；Q37 随扁平向量移除了 `_dense`。测试：`test/lp113.jl` 的 `LP-113 ML-H4`。
- **与冻结因子共享的键（Q30b 评审，Codex）。**绑定的节点共享一个参数子树，所以任何冻结因子使用的键对所有这些节点被钉住（`_frozen_keys`），即便一个可学习因子也共享它。测试：`LP-113 ML-H3: a key shared with a frozen factor is pinned`。

## SQUAREM 逐叶进行，以及拒绝后的存储（Q37）

Q30b 的评审（Codex，探针在 `../Lenticulum.jl-Review-2026-12-06/q30/review-q30b/`）留下三个限制，全部源自 SQUAREM 的扁平向量或其回退：

- 展平把学习子树提升为一个元素类型，所以 Float32 叶旁边是 Float64 叶时回来是 Float64，混合聚类中冻结因子的叶也一样（`-0.0` 变 `0.0`）。
- 拼接宿主叶与设备叶做标量索引；普通 EM 可以。
- 外插被拒后（M 步抛出，或 `Fnew > F`），存储持有被拒点的消息，下一次 E 步从它们开始：`sweeps` 太少不能收敛时，下一个 M 步看到被拒点的腔（两个一元因子一次扫掠：腔均值 1.0，普通 EM 是 -0.5）。

现在外插作用在树上：`r = θ₁ − θ₀` 与 `v = (θ₂ − θ₁) − r` 逐叶广播，`‖r‖` 与 `‖v‖` 由叶范数经 `hypot` 合成，每个叶的范数按其最大条目缩放并在自己的设备上归约，每个叶用转换成自己元素类型的 α 广播外插（Float64 的 α 会加宽 Float32 叶）。`r` 与 `v` 都为零、两个 M 步都没动的叶原样返回。缩放与 `v` 的形式来自评审（下文）：平方的朴素和会在 Float32 中于 1e-30 下溢、1e20 溢出，而扁平向量的 `LinearAlgebra.norm` 不会；`floatmax` 处的叶上 `2θ₁` 溢出。Lenticulum 的 `test/solver_caches.jl` 仍在回归混合夹具上发现加速 EM 与 Q11c 前冻结的循环逐位相等；一般而言最后几位可能不同。

外插 E 步之前，存储的消息被拷贝（`_em_snapshot`：两个方向的信念、迭代标签与块的向量，不含信念本身——扫掠会替换信念、从不当场改动）；循环回退到 θ₂ 时它们被放回，存储的 `AndersonSchedule` 记忆也一样（其历史向量被拷贝；其条目被替换、从不改动）。下一次 E 步于是从普通 EM 的起点开始，带同样的 Anderson 历史。该拷贝每循环花两个指针向量，对的是一次重跑 E 步的代价。只有 `MessageStore` 被恢复；其他存储类型（调用者自己的）与之前一样保留被拒点的消息。

测试：`test/lp113.jl` 的 `LP-113 Q37`（三种情形，改动前各失败；范数、`floatmax` 处的叶与 Anderson 记忆，各在本改动的第一版上失败）。

它做不到的（Q37 的评审，Codex，两者都复现并保留）：
- 是数组视图（`SubArray`）的叶从外插回来是普通数组，与之前经 `_dense` 一样；外插点是新数组，所以它无法保持为调用者父数组的视图。
- `MessageStore` 以外的存储（带自己 `sweep!` 的包装）不在拒绝后恢复：其消息是被拒点的，同 Q37 之前。想要它的存储类型自行加 `_em_snapshot` 与 `_em_restore!` 的方法；各调度状态中只恢复 Anderson 的记忆。

每个 E 步把当前因子状态穿过其扫掠与能量求值穿线。M 步读该状态。SQUAREM 用单独副本评估其试探并在拒绝时恢复被接受的状态。从 `cache.st` 读最终状态。

EM 要求每个 E 步至少一次扫掠与非负的迭代预算。
