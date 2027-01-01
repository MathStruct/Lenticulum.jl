#implementation

> 一个中心有限差分模板在宿主向量上构建稠密的参考 Jacobian。
>
> 来源：[[Shared Solver Layer]]，D7；代码：`lib/ImplicitSolvers.jl/src/fd.jl`；测试：`lib/ImplicitSolvers.jl/test/adjoint_fd.jl`
>
> 理论（CT-ML wiki）：—

二阶中心模板平衡 $h^2$ 阶的截断误差与
$epsilon/h$ 阶的舍入项。这给出默认的相对乘子
$epsilon^{1/3}$，按坐标以 $max(1,|u_j|)$ 缩放。分母用探测舍入后
的实际间距。显式步长若舍入后探测不可区分则报错。

模板每坐标用两次求值并支持矩形 Jacobian。输入为空时它求值一次输出以确定行数。坐标必须是实的：步长没有复数阶，所以
复输入抛出 `ArgumentError` 而非对复数做 `isless`（LP-114 IS-L2）。它是诊断与小系统的参考。求根与
免矩阵伴随路径不需要稠密的有限差分 Jacobian。

## 为什么不用 FiniteDiff.jl 或 FiniteDifferences.jl（Q17）

`bench/ecosystem/krylov.jl` 第 3 部分（2026-12-27），$f(u)=\tanh(Wu)\odot u$，100 维，相对 `BigFloat` 的误差：

| | 求值数 | 误差, `Float64` | 误差, `Float32` | 误差, `Float32`, $u\approx10^3$ | 对偶 | JLArray |
|---|---|---|---|---|---|---|
| `fd_jacobian` | 200 | $8\cdot10^{-11}$ | $5\cdot10^{-5}$ | $2\cdot10^{-4}$ | yes | no |
| FiniteDiff, central | 201 | $8\cdot10^{-11}$ | $5\cdot10^{-5}$ | $2\cdot10^{-4}$ | yes | yes |
| FiniteDifferences, `central_fdm(5, 1)` | 1200 | $3\cdot10^{-13}$ | $4\cdot10^{-6}$ | $4\cdot10^{-3}$ | no | no |

FiniteDiff.jl 是同样的模板、同样的步长。我们的是三十行，供测试与诊断在宿主上使用，省一个依赖；它检查两个探测在舍入后不同。FiniteDifferences.jl 用更高阶的自适应步长，是各包梯度测试所用的参考：在普通大小的参数上更准，按此模板是六倍的求值，但在 $u\approx10^3$ 的 `Float32` 上不行。表的最后两列来自三维的 $u\mapsto u^2$。
设备上 FiniteDiff.jl 会是选择。
