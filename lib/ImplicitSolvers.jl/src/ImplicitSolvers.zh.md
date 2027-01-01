#implementation

> ImplicitSolvers 收集基于残差的求根与线性求解器，配统一的
> 停机判据、伴随接口与参考 Jacobian 模板。
>
> 来源：[[Shared Solver Layer]]；代码：`lib/ImplicitSolvers.jl/src/ImplicitSolvers.jl`；测试：`lib/ImplicitSolvers.jl/test/runtests.jl`
>
> 理论（CT-ML wiki）：—

该模块加载 LinearAlgebra 并导出求解器设置、求解入口、
报告与有限差分。线性求解器是 DenseSolve、GMRES 与
Hermitian 方程组的 MINRES。`KrylovJL` 通过可选的 Krylov.jl 扩展添加
GMRES、MINRES 与 CG。ForwardDiff 是可选的。其扩展为决策
解包对偶数，而求解器的步进使用原始值。
[`solve_columns`](descent.md) 用
`NewtonDescent` 与 `TrustRegion` 在独立列上运行 Newton 下降或信赖域方法。
隐式微分从给定的 Jacobian 作用出发。调用者拥有把残差对参数求微分的规则。

`LinearSystem(A, b)` 给线性求解器一个共享的缓存接口。该模块
扩展 CommonSolve 的 `init`、`solve!` 与 `solve` 而不重新导出它们（`vault/Design/Solver Caches.md` 的 C1），并定义 `reinit!` 用于替换数据，同样不导出，因为
Mycelium 导出自己的；`DenseSolve` 也是如此，因为 VariationalDiffusion 导出自己的（Q34）。一次性的线性与伴随入口会新建
缓存。[线性求解器实现](linsolve.md)

LP-113 在稠密求解器改为复 Cholesky 的 Hermitian 包装后移除了未用的 `ishermitian`
导入。`LP-113 IS-H3` 练习了复与实两种分解。
