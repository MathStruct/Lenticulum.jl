#implementation

> 一个中心有限差分格式在主机向量上构建稠密的参考 Jacobian。
>
> 来源：[[Shared Solver Layer]]，D7；代码：`lib/ImplicitSolvers.jl/src/fd.jl`；测试：`lib/ImplicitSolvers.jl/test/adjoint_fd.jl`
>
> 理论（CT-ML wiki）：—

二阶中心格式平衡 $h^2$ 阶的截断误差与 $epsilon/h$ 阶的舍入项。这给出默认的相对步长系数 $epsilon^{1/3}$，并按各坐标以 $max(1,|u_j|)$ 缩放。分母使用舍入后两个探测点的实际间距。若显式步长经舍入后使两个探测点无法区分，则抛出错误。

该格式每个坐标需要两次函数求值，并支持矩形 Jacobian。输入为空时，会对输出求值一次以确定行数。坐标必须为实数：复数没有可用于步长的大小顺序，所以复数输入会抛出 `ArgumentError`，而不是在复数上调用 `isless`（LP-114 IS-L2）。它是诊断与小系统的参考。求根和无矩阵伴随路径都不需要稠密的有限差分 Jacobian。

## 为什么不用 FiniteDiff.jl 或 FiniteDifferences.jl（Q17）

`bench/ecosystem/krylov.jl` 第 3 部分（2026-12-27），$f(u)=\tanh(Wu)\odot u$，100 维，相对 `BigFloat` 的误差：

| | 求值数 | 误差, `Float64` | 误差, `Float32` | 误差, `Float32`, $u\approx10^3$ | 对偶 | JLArray |
|---|---|---|---|---|---|---|
| `fd_jacobian` | 200 | $8\cdot10^{-11}$ | $5\cdot10^{-5}$ | $2\cdot10^{-4}$ | yes | no |
| FiniteDiff, central | 201 | $8\cdot10^{-11}$ | $5\cdot10^{-5}$ | $2\cdot10^{-4}$ | yes | yes |
| FiniteDifferences, `central_fdm(5, 1)` | 1200 | $3\cdot10^{-13}$ | $4\cdot10^{-6}$ | $4\cdot10^{-3}$ | no | no |

FiniteDiff.jl 使用同样的格式和步长。本实现只有三十行，供测试和诊断在主机上使用，从而少引入一个依赖；它会确保两个探测点在舍入后仍不同。FiniteDifferences.jl 采用更高阶的自适应步长，是各包梯度测试使用的参考：在通常大小的参数下更精确，求值次数为此格式的六倍，但在 $u\approx10^3$ 的 `Float32` 下并非更精确。表的最后两列来自三维情形下的 $u\mapsto u^2$。若在设备上运行，则应选择 FiniteDiff.jl。
