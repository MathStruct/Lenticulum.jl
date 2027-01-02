#implementation

> 可选启用的一阶参数伴随，作用于收敛的 BP 消息不动点。稠密参考求解与 GMRES 使用相同的消息方程、切断和不动点检查。

> 来源：从消息不动点方程做的原创推导；代码：
> `graph_adjoint.jl`、`gradient_couplings.jl`、
> `lib/ImplicitSolvers.jl/src/adjoint.jl`；测试：
> `lib/MyceliumLearning.jl/test/graph_adjoint.jl`、`graph_adjoint_devices.jl`。
>
> 理论（CT-ML wiki）：[Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

## 方程与 API（2026-10-28）

```julia
free_energy_gradient(store, g, ps, st; ad=AutoZygote(),
    schedule=flooding_schedule(g), adjoint=:implicit,
    maxsweeps=1000, tol=1e-10, damping=0.0,
    linear_solver=:dense, linear_tol=1e-10, linear_maxiter=1000)
```

`parameter_step` 转发同样的关键字并保留其确定性的三元组返回值。输入存储保持不变。参考推断在前瞻参数下从空消息开始；`nsweeps` 只控制展开驱动器。默认仍是 `adjoint=:unrolled`，未选择启用隐式伴随的全对角调用使用局部固定信念导数（LP-020 之前是固定腔）。

设 $m$ 将每条合法的有向消息拼接起来、$\theta$ 为活跃参数、$L(m,\theta)$ 为标量化后的局部自由能与 Bethe 变量修正之和。映射 $T$ 从同一输入存储计算**全部**候选消息。它使用通常的因子和变量排除，且只在存在旧消息且信念族支持阻尼时对输出的因子消息进行阻尼。所选的参考调度用于求一个根；它不会选择另一个不动点方程。顺序、树、前向/后向、flooding 与残差参考调度均受支持。静态列表必须覆盖每条合法消息。

在可微的根 $m^*=T(m^*,\theta)$ 处，

$$
(I-D_mT)^\top\lambda=\nabla_mL,\qquad
\nabla_\theta L_{\mathrm{total}}=\partial_\theta L+(D_\theta T)^\top\lambda.
$$

实现对 $L(m^*,\theta)+\lambda^\top T(m^*,\theta)$ 求微分，$m^*$ 与 $\lambda$ 保持常数。它绝不对收敛检查或参考迭代求微分。这是所选根分支的局部导数。要求 $I-D_mT$ 可微且可逆。压缩映射足以保证局部可逆和迭代收敛；仅收敛本身不能证明可微性或可逆性。不计算谱半径界，也不提供唯一性保证。

## 边界与表示

支持 Exact 与 Pathwise 耦合；Pathwise 仍要求 Gaussian、Dirac 或无信息消息。对角或分离的附件将其每条合法有向更新行替换为常量参考坐标。于是 $\delta m_{\mathrm{cut}}=0$：穿过这些行的路径从线性方程组中消失。下游列仍可读取固定的边界值。冻结或本质上不可学习的参数坐标会被钉住，但穿过其因子的输入消息导数仍保留。混合方程组对应于切断重放的不动点。被微分的重放收敛时，混合方程组的梯度与该重放的极限梯度一致；仅可逆性不足以保证该极限。该梯度不一定是无切断时收敛原始目标的通常导数。

坐标适配器支持 CPU 上实浮点数的 Gaussian 典范参数（`Vector` 信息向量、稠密 `Matrix` 或由向量支持的 `Diagonal` 精度）、数值标量或 CPU 数组的 Dirac，以及无坐标的 Trivial 消息。稠密精度使用全部矩阵条目；对角精度只使用其对角线。消息族、形状、极性选择与支集必须局部稳定。不提供设备坐标适配器、隐式得分估计器、状态导数、高阶规则或任意外层 AD 规则，也不对图结构求微分。

传入状态与消息更新返回的每个状态都必须递归为空。有状态的因子要么需要含状态的更大不动点方程，要么需要指定的固定状态映射；静默丢弃状态不构成这样的规定。参考差分（`ad=nothing`）、DI 的 ForwardDiff 与 Zygote 是已测试的后端选择。不支持的后端、消息、状态与求解器选择会抛出
`ArgumentError`。

## 验证、代价与困难

参考循环验证收敛，然后在施加导数切断之前检查每个普通的同步 BP 行。这样就不必信任带阻尼或手工组装调度的普通单次扫掠 TreeSchedule 报告。

- `:dense`（默认）构建一个消息 Jacobian，把矩阵 $I-(D_mT)^\top$ 交给 ImplicitSolvers 的稠密 LU 求解器。图级诊断会将奇异方程组或非有限值报告为 `ArgumentError`。
- `:gmres` 调用 ImplicitSolvers 的 `fixed_point_adjoint`，并传入转置的消息 Jacobian：Zygote 使用其免矩阵作用，ForwardDiff 和参考差分使用组装好的矩阵（见下文“使用哪个线性求解器（Q59）”）。它使用重启长度 `min(N, 30)`（$N$ 为消息坐标数），并执行至多 `linear_maxiter` 步 Arnoldi。求解失败时，会在 `ArgumentError` 中报告共享求解器的原因。
- `:krylov` 是为既有调用者保留的 `:gmres` 别名。`test/graph_adjoint.jl` 检查两种拼写的梯度逐位相等。

共享求解器收到 `Tolerance(atol=linear_tol/2, rtol=linear_tol/2)`。对 $s = \lVert\mathrm{rhs}\rVert$ 与 $\tau = \texttt{linear\_tol}$，共享界 $\tau(1+s)/2$ 至多为 $\tau\max(1,s)$。每个返回的解仍要经过图的原始残差检查 `norm(A*λ - rhs) <= linear_tol * max(1,norm(rhs))`，使用转置的 Jacobian 作用。该检查也决定分解成功后，有限值的稠密解是否接受。过紧的有限差分线性求解容差可能因相消而失败。

对 $N$ 个消息坐标，稠密组装存储 $O(N^2)$ 个条目，稠密 LU 的花费为 $O(N^3)$。GMRES 存储 $O(\min(N,30)N)$ 个 Krylov 向量。使用 Zygote 时，它以一次反向传播施加 $v\mapsto v-(D_mT)^\top v$；使用 ForwardDiff 和参考差分时，还会存储 Jacobian 的 $O(N^2)$ 个条目。参考推断和 AD 工作区的开销另计。自 I17 起，一次映射求值和一次穿过它的反向传播（一次 GMRES 乘积、右端项）的开销随图规模线性增长：`_coordinate_store` 一次遍历构建存储，其 `rrule` 将每条消息的余切打包进相应坐标（`Diagonal` 精度按其对角线），`_graph_update` 每个任务把该存储作为局部存储读取一次（`_task_reads`），并读取一次参数（`_subtrees`）。此前它每个任务都拷贝与边规模相同的向量，且 Zygote 的读取操作的余切与存储及 `ps` 一样宽：O(任务 × 边)。测量见 [[gradient_couplings]] 的 "Reverse mode by message versions (I17)"。其微分内存不随参考扫掠数增长。

### 使用哪个线性求解器（Q59，2026-12-31）

ForwardDiff 没有廉价的转置乘积：$(D_mT)^\top v$ 是 $v^\top T$ 的梯度，前向模式以 $\lceil N/12\rceil$ 次映射求值（分块 12）计算它，次数与计算整个 Jacobian 相同。参考差分需要 $2N+1$ 次，也相同。Q59 之前，`:gmres` 每次乘积都付出这一成本。

在树上且无阻尼时，消息 Jacobian 是幂零的（一条消息依赖于它之前的消息；受阻尼的消息还保留其旧值的 `damping` 倍，这一项位于对角线上），所以没有重启时，GMRES 所需迭代数至多等于最长路径的消息数。在链上，该长度、$N$ 和一次求值的成本都随步数增长，因此旧算法的工作量随步数呈三次增长。计数来自 `benchmark/kalman.jl` 的链，并在映射中设计数器：

| steps | $N$ | GMRES iterations | evaluations, `:dense` | `:gmres` before | `:gmres` now |
|---|---|---|---|---|---|
| 1 | 58 | 6 | 11 | 46 | 11 |
| 3 | 150 | 10 | 29 | 172 | 29 |
| 8 | 380 | 20 | 72 | 744 | 72 |
| 16 | 748 | 60 (36 without restarts) | 142 | 4048 | 142 |

（计数包括右端项和最终残差检查，不包括参考扫掠或参数梯度。）

现在，针对 ForwardDiff 和参考差分这两种后端，`_graph_linear_solve` 通过 `_columnwise` 只组装一次 Jacobian，GMRES 改用矩阵相乘。`test/graph_adjoint.jl` 的 "Q59" 断言 `:gmres` 求值映射的次数与 `:dense` 相同，并把梯度与 `:dense`、差分和联合 Gaussian 对照。代价是内存：原来乘积不需要矩阵，现在矩阵有 $N^2$ 个条目。放不下该矩阵的图需要使用 Zygote；用 ForwardDiff 时，每次乘积都会需要 $\lceil N/12\rceil$ 次求值。

`bench/graph_adjoint_solvers.jl`（Julia 1.13.4，单线程，云容器；单位 ms，五次运行的最小值）：

| steps | ForwardDiff `:dense` | ForwardDiff `:gmres` | Zygote `:dense` | Zygote `:gmres` |
|---|---|---|---|---|
| 1 | 4.5 | 3.3 | 43 | 34 |
| 3 | 12 | 11 | 212 | 60 |
| 8 | 51 | 47 | 858 | 174 |
| 16 | 186 | 177 | 3292 | 894 |
| 32 | 854 | 840 | 14885 | 2327 |

此前，在同一容器中用独立计时循环测量，ForwardDiff 配 `:gmres` 在 1、3、8、16 步时分别耗时 7.0、38、383 和 3856 ms，`:dense` 为 2.6、10、55 和 230 ms。

- **ForwardDiff**（及差分）：两种求解器都可以；在求解本身之前成本相同，而这里的求解成本很小。`:dense` 还会把奇异的 $I-D_mT$ 明确报告为奇异。
- **Zygote**：`:gmres`。一次乘积是一次反向传播，而 `:dense` 对每个消息坐标各需要一次反向传播。
- 在这些链上，ForwardDiff 在每个测量规模下都是更快的后端。组装其 Jacobian 随步数二次增长，并在这里占主导。最终，两种求解器的求解复杂度都为三次：LU 为 $O(N^3)$，GMRES 的矩阵乘积每次迭代执行一次，单次复杂度为 $O(N^2)$，而迭代次数随路径增长。只要迭代次数随路径增长，Zygote 配 `:gmres` 就是二次的。两种后端的交叉点未测量。

Jacobian 按消息与右端项的提升类型组装。消息为 Float32 时，ForwardDiff 和差分得到 Float64 右端项（目标的常数）；而 Float32 下以 `ε = 1e-6` 作差分，结果主要由舍入误差构成：`:dense` 在 `ad = nothing` 时因此被拒绝（线性残差 0.01），第一版组装矩阵的 `:gmres` 也如此（第 290 号 PR 的评审）。测试："Q59: Float32 messages with an assembled Jacobian"。使用 Zygote 时，右端项保持 Float32，低于其舍入精度的 `linear_tol`（例如 1e-8）下，求解可能被拒绝。

重启长度仍为 30，未改变。使用 Zygote 时，最长路径超过该长度的链需要付出重启成本（16 步时为 60 次迭代，而不是 36 次）。默认求解器仍为 `:dense`（P40 是维护者的决定）。

最终图残差通过将免矩阵算子作用于返回的伴随向量来计算。GMRES 向量采用伴随 RHS 的类型，包括由 CPU 标量目标常数引起的类型提升。

Gaussian 夹具是相互独立的非归一化一元/二元势，包括一个带相关二维稠密精度矩阵的树 oracle。在树上，Bethe 值和梯度与稠密全局 Gaussian 的 $-\log Z$ 以及收敛的精确重放一致。在有环图上，参考计算在每个参数扰动下都使 BP 重新收敛；测试测量展开梯度是否收敛到该伴随。测试还覆盖切断、冻结、阻尼、参数步、Dirac 与失败路径。设备重放使用对角 Gaussian 夹具并禁用标量索引。设备套件检查全部三个隐式求解器的 CPU 坐标要求，并在设备重放的同时练习其 CPU 路径。运行测量与验证结果见 LP-002 中带日期的批次 C 部分。

## 梯度在何种条件数下有效（Q68，2026-12-31）

由 `test/q68_implicit_gradients.jl`（慢层）测量，对象是三个变量的随机 Gaussian 环，每列三个实例，对照测试中以 256 位算术编写的信念传播。弱一元势把 $D_mT$ 的谱半径推向 1。表中各项是按范数计的整个梯度的最大相对误差，因此某个小分量可能更差。未经人工评审。

| condition of $I - D_mT$ (radius) | 15 (0.68) | 150 (0.88) | 9600 (0.96) | $9.9\cdot10^5$ (0.988) |
|---|---|---|---|---|
| Float64, ForwardDiff or Zygote, `:dense` or `:gmres` | 4e-11 | 6e-11 | 3e-11 | 5e-12 |
| Float64, differences, `linear_tol = 1e-6` | 1e-9 | 3e-10 | 2e-10 | 2e-10 |
| Float32, ForwardDiff or Zygote, `:dense` | 3e-6 | 6e-6 | 3e-6 | not run |
| Float32, ForwardDiff or Zygote, `:gmres` | 1e-4 | 6e-6 | 2e-6 | not run |
| Float32, differences, `:dense` | 3e-6 | 6e-6 | 3e-6 | not run |
| Float32, differences, `:gmres` | 1e-2 | 6e-4 | 4e-3 | not run |

测量使用 Q59 的组装 Jacobian 和 OpenBLAS 的 AVX2 核。Float64 使用 `tol = 1e-10`、`linear_tol = 1e-10`；Float32 使用 `tol = 1e-5`、`linear_tol = 1e-4`（差分为 `1e-2`）。`tol = 1e-13` 时最后一列被拒绝，因为参考推断在 $10^5$ 次扫掠内不收敛。

会作出诊断：`:dense` 下奇异的 $I - D_mT$，以及未收敛的推断。`:gmres` 下，无解的奇异方程组**不能可靠地拒绝**：对于右端项 $r$，大小约为 $|r|/\varepsilon$ 或更大的 $\lambda$ 可以把残差隐藏在舍入误差中。在环 $x = \tanh(wx + b)$ 的叉式分岔点 $w = 1$、$b = 0$ 处，同一调用使用 OpenBLAS 的 AVX-512 核时会被拒绝，使用 AVX2 核时返回 $4\cdot10^{16}$；在 81 种损失缩放中，分别有 35 和 9 种被接受。在那里，被接受的数值至少为 $|r|/(10\varepsilon)$，这一性质有测试覆盖。若把 $\varepsilon\,\|\lambda\|$ 与容差比较，就会拒绝它；驱动器没有这一检查。以下情况不作诊断（`@test_broken`，同一环上）：

- 折叠：一旦 `maxsweeps` 足够大，使逐渐变慢的扫掠能在到达根之前满足 `tol`；
- 不稳定不动点：从恰好位于其上的起点到达。该数值是该分支的导数，而 VariationalDiffusion 的 `implicit_pullback` 默认会拒绝这种情况（L35）；
- 使用 `:gmres` 时，右端项为零的奇异方程组：$\lambda = 0$ 会被接受，梯度为零。

## 固定信念处被完全切断的因子（LP-021，2026-11-02）

耦合驱动器的目标（`_graph_scalar`，为展开重放与隐式伴随的损失所用）曾在每个因子的消息处计算其局部自由能。所有边都为对角或分离的因子有常数消息，因此其参数导数是固定消息下的导数，而 LP-020 表明那不是自由能梯度：默认耦合下三变量树上 `adjoint = :implicit` 的误差为 0.58，且任意位置的一条 `ExactCoupling` 边都会使每个完全切断的因子从默认驱动器的固定信念梯度切换为上述固定消息梯度。`_frozen_beliefs` 现在会在 AD 之外，根据参考消息为这些因子计算 `factor_belief`，`_graph_scalar` 在该信念处微分 `belief_free_energy`。有导数路径的因子和没有 `factor_belief` 的因子保持不变。`test/lp021.jl` 用中心差分检查全对角、单精确边与全精确情形。

## 混合切断：耦合只在重放中（LP-021 选项 3，2026-11-04）

不动点处自由能梯度就是包络梯度，无论耦合如何；耦合只能改变不在其不动点处的计算或另一损失的导数。因此，不带 `schedule` 的 `free_energy_gradient` 对具有对角、精确或路径耦合的图使用包络驱动器（`_deterministic_couplings`；之前非对角边要求重放）。当图是**混合的**（`_mixed_cuts`：一条切断的边与一条被微分的边，两者都承载依赖参数的消息；数据因子的边与观测变量的边不计入）时，`adjoint = :implicit` 在其收敛不动点处返回包络梯度。非混合图保留隐式伴随，且其结果与包络梯度相等（`test/lp021.jl`、`test/graph_adjoint.jl`）。带 `schedule` 的重放仍对重放的扫掠求微分，并在混合图上发出警告：将一条依赖参数的消息固定在被微分的消息旁边，在收敛时相对自由能梯度产生 0.18–0.73 的误差（LP-021 笔记有表）。得分函数耦合与 `StraightThroughFactor` 保持重放语义。

## AD 后端矩阵（Q5）

2026-11-24 用 `lib/MyceliumLearning.jl/test/ad_matrix.jl` 实测。

| 入口 | Zygote | ForwardDiff | Enzyme | Mooncake |
|---|---|---|---|---|
| `free_energy_gradient/unrolled` | pass | pass | broken: refused by us | broken: refused by us |
| `free_energy_gradient/implicit` | pass | pass | broken: refused by us | broken: refused by us |
| `free_energy after infer!` | pass | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `moment_statistics` | broken: mutation/unsupported construct | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |

两个图伴随都以 `ad=nothing` 为参考。对推断后接自由能的直接微分使用调度的参考梯度。EM 行在固定存储处改变隐变量正态分布的均值。

拆分前独立运行的矩阵用时 6m50s。EM 统计行以 `LENTICULUM_SLOW_TESTS=true` 或 `only` 运行。

## LP-113 修复（Q30b）

`_restore_message(x, b::GaussianBelief)` 调用双参数 `GaussianBelief` 构造器，使 `b.improper = true` 未被保留，而是变成 `false`。现在它将 `b.improper` 作为第三个参数传入，并保留坐标向量的元素类型。测试：`test/lp113.jl` 的 `LP-113 ML-H5`。

在参考存储上针对每种耦合模式检查完整的 BP 残差。混合切断随后直接使用包络导数，包括分类信念。
