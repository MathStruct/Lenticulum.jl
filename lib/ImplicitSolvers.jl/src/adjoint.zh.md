#implementation

> 隐函数伴随使用与前向线性方程组相同的求解器与容差。
>
> 来源：[[Shared Solver Layer]]，D6；代码：`lib/ImplicitSolvers.jl/src/adjoint.jl`；测试：`lib/ImplicitSolvers.jl/test/adjoint_fd.jl`
>
> 理论（CT-ML wiki）：—

对残差 Jacobian $J$，伴随求解 $J^*\lambda=g$。若
不动点映射的 Jacobian 为 $J$，其残差 Jacobian 是 $I-J$，求解时使用
$(I-J^*)\lambda=g$。`FixedPointOperator(vjp)` 从输入中减去给定的伴随作用，而不为 GMRES 或 MINRES 构造矩阵。
DenseSolve 可以通过基向量探测显式构造该作用。
MINRES 要求被求解的算子——$J^*$ 或 $I-J^*$——是 Hermitian 的。

GMRES 的预条件子作用于被求解的方程组，$J^*$ 或 $I-J^*$。两者都用同样的真实残差规则。复数伴随的检查在
`lib/ImplicitSolvers.jl/test/adjoint_fd.jl` 中。

调用者提供伴随作用，并构造参数的余切向量。奇异伴随方程组可能导致求解停滞或耗尽预算。
