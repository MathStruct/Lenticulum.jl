#algorithm #implementation

> Picard、good Broyden 的逆形式与有限内存逆 Broyden 用非就地或就地的残差求值求根，缓存跨求解复用（Q11b，[[Solver Caches]]）。
>
> 来源：[[Shared Solver Layer]]，D5；代码：`lib/ImplicitSolvers.jl/src/roots.jl`、`lib/ImplicitLayers.jl/src/solve.jl`；测试：`lib/ImplicitSolvers.jl/test/roots.jl`、`lib/ImplicitSolvers.jl/test/root_caches.jl`、`lib/ImplicitSolvers.jl/test/device.jl`
>
> 理论（CT-ML wiki）：—

Picard 减去阻尼残差。Broyden 把近似逆 Jacobian $H$ 施加到残差上，并更新 $H$ 使它把观测到的残差变化 $y$ 映到步 $s$。秩一更新是

$$
H \gets H + \frac{(s-Hy)s^\top H}{s^\top Hy}.
$$

实现在把分母对照 $\sqrt{\epsilon}$ 检验之前，先把 $s$ 与 $Hy$ 的原始范数除掉。归一化检验避免了使用绝对阈值，而该阈值会在残差较小时丢弃有效割线。稠密 Broyden 保留后端矩阵。有限 Broyden 保留最近几对表示加性秩一项的向量，调用者也可选择保留它们。交换两份历史即施加所存逆的转置。

这些求解器既无线搜索，也对任意初值无收敛保证。有限差分是单独的诊断。ForwardDiff
对执行的步求微分。在精确的原始热启动处，求解在第零步返回并保留输入切量，即便隐式导数不同。$F(u,p)=u-p$ 的测试记录了这一限制。

## 根缓存（Q11b）

`init(RootEquation(F, u0), alg)` 固定工作元素类型并分配全部缓冲区；`solve!(cache)` 在其中、从缓存的 `u0` 运行求解，返回其中一个缓冲区，下一次 `solve!` 会覆写它；`reinit!(cache; F, u0)` 替换残差（同一具体类型）或起点（同长度同元素类型）。`solve_root`
即 `solve!(init(...))`，且在宿主的 `Float64`、`ComplexF64` 与 `Float32` 数组上，其结果与报告与旧代码逐位相同，冻结在
`lib/ImplicitSolvers.jl/test/support/reference_solvers.jl` 中。

迭代取 `float(eltype(u0))` 与残差元素类型提升后的类型，残差保留 `F` 返回的类型，因此停机界仍按残差的精度确定。起点与零步后的结果保持在 `float(eltype(u0))`，除非在 `init` 给出显式 `eltype`，此时取该类型：`InPlace`
残差的第一次回调于是看到其输出缓冲区与迭代点都在其中（LP-114
IS-M4；之前起点保持 `float(eltype(u0))`，第一次回调看到不匹配的缓冲区类型）。第一步以该类型加到起点上：当残差捕获对偶参数而 `u0` 是 `Float64` 时，这保留了旧代码各偏导数的带符号零（Codex 对 Q11b 的评审在第一版中发现了这两处差异）。对于非就地的 `F`，类型通过在 `init` 时求值一次来确定；该求值会被保留，并用作第一次 `solve!` 的初始求值，所以 `report.nfe` 仍计数 `F` 的每次调用。非就地的 `F` 收到迭代点的一个副本，所以可以照旧保留其参数；`InPlace(F!)` 残差收到缓存的缓冲区且不得保留它们。比缓存更宽类型的后续残差抛出 `ArgumentError`；`init` 时的 `eltype` 设定迭代与残差的类型。系数（`damping`、`init_scale`）在 `init` 时检查，因此即使起点已经是根，无穷系数也会抛出异常（引入缓存之前，只有实际执行步骤后才会抛出）。

Picard 保留迭代点、试探点、两个残差与步。Broyden 加上每次求解重置为
`scale * I` 的 `n × n` 逆与六个更新向量。有限
Broyden 把其对保存在每侧 `min(memory, maxiters)` 个预分配向量构成的环中（每步至多加一对，所以更小的预算不会丢对），按最旧先读，即旧代码求和它们的顺序。`broyden_history(cache)`
把保留的对拷贝为 `(; a, b, scale)`，正是 `solve_root(...; history)`
存储的东西。对一个什么都不分配的 `InPlace` 残差，三个求解器各自预热后的
`solve!` 分配 0 字节（宿主 `Float64`，$n = 200$；`lib/ImplicitSolvers.jl/test/root_caches.jl`）。由于缓存会改动其缓冲区，Zygote 不再能够穿过 Picard 求微分（`linsolve.md` 的
AD 矩阵）；ForwardDiff 与 Mooncake 仍可以。

## 为什么不用 NonlinearSolve.jl（Q17）

2026-12-27 用 `bench/ecosystem/roots.jl` 实测（NonlinearSolve 4.34，Julia 1.13.4，单线程，繁忙的 4 核云主机：时间只看比值）：平衡 $z=\tanh(Wz+b)$、$\lVert W\rVert=\gamma$、从 $z=0$ 出发，残差至多 $10^{-9}$，每行 20 个随机系统（$n=1000$ 时 3 个），在准备好的缓存上带就地残差重复求解。求值数与时间是对已解系统的中位数，所以计数不同的行不在同一批系统上。

| $n$, $\gamma$ | 我们：解出数, 求值数, 时间 | NonlinearSolve, 起始逆 $I$（`alpha = 1`） | NonlinearSolve, 默认 |
|---|---|---|---|
| Broyden, 10, 3 | 20, 24, 14 µs | 20, 23, 14 µs | 20, 29, 17 µs |
| Broyden, 100, 0.9 | 20, 23, 0.25 ms | 20, 22, 0.45 ms | 20, 72, 0.84 ms |
| Broyden, 100, 3 | 20, 74, 0.84 ms | 20, 73, 0.86 ms | 16, 254, 2.4 ms |
| limited (20), 100, 0.9 | 20, 23, 0.084 ms | 20, 22, 0.074 ms | 0 |
| limited (20), 10, 3 | 13, 23, 19 µs | 5, 64, 47 µs | 0 |
| limited (20), 100, 3 | 1, 84 | 1, 83 | 0 |

**算法是同一个。**从同一起始逆出发，求值次数只相差几次；除小规模有限内存情形外，两者的可解系统范围一致。NonlinearSolve 的默认设置会把起始逆按 $\lVert F(u_0)\rVert$ 缩放，在这里效果更差：对于平衡 $u-T(u)$，恒等是自然选择。在 $n=1000$ 时其稠密 Broyden 每次重置后求逆一个矩阵（0.5 s，对我们整个求解是 0.04 s）；后续各步代价相同。

**我们保留自己的实现，原因是：**
- *加载时间*（手工测的，不是脚本）。`using NonlinearSolve` 用 2.6 s 并带来约五十个包；`using ImplicitSolvers` 0.03 到 0.08 s。整个库都硬依赖这些求解器。
- *外围所需的功能*：[[Shared Solver Layer]] 的相对界（D2）、交给伴随的 Broyden 对（`BroydenIFT`）、有限内存的零分配（NonlinearSolve 每次求解分配 4 到 10 kB）。

**它们有而我们没有的功能**：带稀疏或自动 Jacobian 的 Newton 法、线搜索及其他拟 Newton 更新。在 $\gamma=3$ 时 Newton 解出 20 个系统中的 19 或 20 个，有限内存方法则失败了；在 $n=100$ 时，它的耗时是 Broyden 的九倍。对于 Broyden 求解失败的 DEQ，Newton 法适用，届时可将其做成可选扩展。两者都接受 JLArrays、ForwardDiff 对偶与 Broyden 的 `BigFloat`；其 Newton 拒绝 JLArray。
