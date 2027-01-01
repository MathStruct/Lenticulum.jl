#implementation

> 选择开启的一阶参数伴随，作用于收敛的 BP 消息不动点。稠密参考求解与免矩阵 GMRES 共享同一
> 消息方程、切断与不动点检查。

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

`parameter_step` 转发同样的关键字并保留其确定性的三元组返回。输入存储不被触碰。参考推断在前瞻参数处从空消息开始；`nsweeps` 只控制
未展开的驱动器。默认仍是 `adjoint=:unrolled`，不选择开启的全对角调用用局部固定信念导数（LP-020 之前是固定腔）。

设 $m$ 拼接每条合法的有向消息、$\theta$ 为活动参数、$L(m,\theta)$ 为标量化的局部自由能加 Bethe 变量修正。映射 $T$ 从同一输入存储计算**全部**候选消息。它用普通的因子与变量排斥，且只在存在旧消息且信念族支持阻尼时对
发出的因子消息做阻尼。所选的参考调度找一个根；它不选择别的
不动点方程。顺序、树、前向/后向、flooding 与残差参考调度都被接受。静态列表必须覆盖每条合法消息。

在可微的根 $m^\*=T(m^\*,\theta)$ 处，

$$
(I-D_mT)^\top\lambda=\nabla_mL,\qquad
\nabla_\theta L_{\mathrm{total}}=\partial_\theta L+(D_\theta T)^\top\lambda.
$$

实现微分 $L(m^\*,\theta)+\lambda^\top T(m^\*,\theta)$，$m^\*$ 与 $\lambda$ 保持常数。它从不对收敛
检验或参考迭代求微分。这是所选根分支的局部导数。要求 $I-D_mT$ 可微且可逆。压缩映射对局部可逆与迭代收敛足够；
收敛本身不证明可微或可逆。不计算谱半径界或唯一性保证。

## 边界与表示

支持 Exact 与 Pathwise 耦合；Pathwise 仍要求高斯、Dirac 或无信息消息。对角/被 detach 的附件把其每个
合法有向更新行替换为它们的常量参考坐标。于是 $\delta m_{\mathrm{cut}}=0$：穿过这些行的路径从线性
方程组中消失。下游的列仍能读固定的边界值。冻结或内在不可学习的参数坐标被钉住，穿过其因子的输入消息导数保留。混合方程组是切断
重放的不动点对应物。被微分的重放收敛时它与它的极限梯度一致；仅可逆性不保证该极限。它不必是无切断时收敛原始
目标的普通导数。

坐标适配器支持 CPU 实浮点的高斯典范参数（`Vector` 信息向量、稠密 `Matrix` 或向量支撑的 `Diagonal` 精度）、
数值标量/CPU 数组的 Dirac，以及无坐标的 Trivial 消息。稠密
精度用全部矩阵条目；对角精度只用其对角。消息族、形状、极性选择与支集必须局部稳定。没有设备坐标适配器、隐式得分估计器、状态导数、
高阶规则、任意外层 AD 规则，或对图结构的微分。

传入状态与消息更新返回的每个状态都必须递归为空。有状态的
因子要么需要含状态的更大不动点方程、要么需要指定的固定状态映射；静默丢弃状态不是这样的规定。参考差分（`ad=nothing`）、DI 的 ForwardDiff 与 Zygote 是测试过的后端选择。不受支持的后端、消息、状态与求解器选择抛出
`ArgumentError`。

## 验证、代价与困难

参考循环验证收敛，然后在施加导数切断之前检查每个普通的同步 BP 行。这避免了对带阻尼或手工组装的
调度信任普通的一次扫掠 TreeSchedule 报告。

- `:dense`（默认）构建一个消息 Jacobian，把矩阵 $I-(D_mT)^\top$ 交给 ImplicitSolvers 的稠密 LU 求解器。图级别的诊断把奇异方程组或非有限值报告为 `ArgumentError`。
- `:gmres` 调用 ImplicitSolvers 的免矩阵 `fixed_point_adjoint`，配转置的消息 Jacobian 作用。它用重启长度 `min(N, 30)`（$N$ 为消息坐标数）与至多 `linear_maxiter` 步 Arnoldi。失败的求解把共享求解器的原因报告在 `ArgumentError` 中。
- `:krylov` 是为既有调用者保留的 `:gmres` 别名。`test/graph_adjoint.jl` 检查两种拼写的梯度逐位相等。

共享求解器收到 `Tolerance(atol=linear_tol/2, rtol=linear_tol/2)`。对 $s = \lVert\mathrm{rhs}\rVert$ 与 $\tau = \texttt{linear\_tol}$，共享界 $\\tau(1+s)/2$ 至多为 $\\tau\max(1,s)$。每个返回的解仍要经过图的原
残差检查 `norm(A*λ - rhs) <= linear_tol * max(1,norm(rhs))`，用转置的 Jacobian 作用。该检查也管
分解成功后有限稠密解的接受。过紧的有限差分线性
容差可能因相消而失败。

对 $N$ 个消息坐标，稠密组装存 $O(N^2)$ 个条目、稠密 LU 花费 $O(N^3)$。GMRES 存 $O(\min(N,30)N)$ 个 Krylov 向量并以
后端梯度施加 $v\mapsto v-(D_mT)^\top v$；ForwardDiff 用前向种子得到该
梯度，所以选它并不给出反向模式的代价。参考推断与 AD 工作区另计。一次映射求值与一次穿过它的反向传播（一次 GMRES 乘积、右端项）自 I17 起对图是线性的：`_coordinate_store` 一趟构建存储，其 `rrule` 把每条消息的余切打进其坐标（`Diagonal` 精度按其对角），`_graph_update` 每任务一次读该存储作为局部存储（`_task_reads`）并一次读参数（`_subtrees`）。之前它每任务拷贝边大小的向量，且 Zygote 的读取余切与存储和 `ps` 一样宽：O(任务 × 边)。测量见 [[gradient_couplings]] 的 "Reverse mode by message versions (I17)"。其微分内存不随参考扫掠数增长。

最终的图残差用免矩阵的算子作用施加在返回的伴随向量上。GMRES 向量跟随伴随 RHS 的类型，含 CPU 标量目标常数的提升。

高斯夹具是独立的非归一化一元/二元势，含一个相关的二维稠密精度树 oracle。树上，Bethe 值与梯度对稠密的全局高斯 $-\log Z$ 与收敛的精确重放一致。环上，参考在每个参数
扰动处重新收敛 BP；测试测量未展开梯度向该伴随的收敛。测试还覆盖切断、冻结、阻尼、参数步、Dirac 与失败路径。设备重放用对角高斯夹具、禁用标量索引。设备套件对全部三个隐式求解器检查 CPU 坐标要求，并在设备重放旁练习其 CPU 路径。运行测量与验证结果见 LP-002 的批次 C 一节。

## 固定信念处被完全切断的因子（LP-021，2026-11-02）

耦合驱动器的目标（`_graph_scalar`，为未展开重放与隐式伴随的损失所用）曾在每个因子的消息处求值其局部自由能。一个全部边为对角或被
detach 的因子有常数消息，所以其参数导数是固定消息的那个，而 LP-020 表明那不是自由能梯度：默认耦合下三变量树上 `adjoint = :implicit` 偏 0.58，且任何地方的一条 `ExactCoupling` 边会把每个被完全切断的因子从默认驱动器的固定信念梯度切换到这个。`_frozen_beliefs` 现在在 AD 之外于参考消息处为那些因子求值 `factor_belief`，`_graph_scalar` 在该信念处微分 `belief_free_energy`。有导数
路径的因子、没有 `factor_belief` 的因子不变。`test/lp021.jl` 对中心差分检查全对角、单精确边与全精确情形。

## 混合切断：耦合只在重放中（LP-021 选项 3，2026-11-04）

不动点处自由能梯度就是包络的那个，无论耦合如何；耦合只能改变不在其不动点处的计算或另一个损失的导数。所以不带 `schedule` 的 `free_energy_gradient` 对带对角、精确或路径耦合的图用包络驱动器（`_deterministic_couplings`；之前非对角边要求重放），且图是**混合的**时（`_mixed_cuts`：一条切断的边与一条被微分的边，两者都承载依赖参数的消息；数据因子的边与被观测变量的边不算数）`adjoint = :implicit` 在其收敛不动点处返回包络梯度。非混合的图保留隐式伴随；那里它与包络梯度相等（`test/lp021.jl`、`test/graph_adjoint.jl`）。带 `schedule` 的重放仍微分被重放的扫掠，并在混合图上警告：在被微分的消息旁边保持一条依赖参数的消息固定，在收敛处对自由能梯度给出 0.18–0.73 的误差（LP-021 笔记有表）。Score-function 耦合与 `StraightThroughFactor` 保持重放语义。

## AD 后端矩阵（Q5）

2026-11-24 用 `lib/MyceliumLearning.jl/test/ad_matrix.jl` 实测。

| 入口 | Zygote | ForwardDiff | Enzyme | Mooncake |
|---|---|---|---|---|
| `free_energy_gradient/unrolled` | pass | pass | broken: refused by us | broken: refused by us |
| `free_energy_gradient/implicit` | pass | pass | broken: refused by us | broken: refused by us |
| `free_energy after infer!` | pass | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `moment_statistics` | broken: mutation/unsupported construct | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |

两个图伴随都以 `ad=nothing` 为参考。对推断后接自由能的直接微分用调度的参考梯度。EM 行在固定存储处变动隐正态的均值。

拆分前独立矩阵用时 6m50s。EM 统计行以 `LENTICULUM_SLOW_TESTS=true` 或 `only` 运行。

## LP-113 修复（Q30b）

`_restore_message(x, b::GaussianBelief)` 调用双参数的 `GaussianBelief` 构造器，
把 `b.improper = true` 丢成 `false`。现在它把 `b.improper` 作为第三参数传入并保留坐标向量的元素类型。测试：`test/lp113.jl` 的 `LP-113 ML-H5`。

对每个耦合模式在参考存储上检查完整的 BP 残差。混合切断随后直接用包络导数，包括分类信念。
