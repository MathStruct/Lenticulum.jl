#implementation

> SolverReport 记录返回点处的原始残差与所做的工作量。
>
> 来源：[[Shared Solver Layer]]，D3；代码：`lib/ImplicitSolvers.jl/src/report.jl`；测试：`lib/ImplicitSolvers.jl/test/tolerance_report.jl`、`lib/ImplicitSolvers.jl/test/linsolve.jl`、`lib/ImplicitSolvers.jl/test/roots.jl`
>
> 理论（CT-ML wiki）：—

一个求解器可能收敛、用尽迭代预算、遇到非有限值或停滞。四种结果都会附带报告。调用者决定如何使用未收敛的迭代点。构造器会应用 `primal`，即使调用者直接构造报告也不例外。

对求根，迭代数按步计，`nfe` 计入初始残差与随后的每次求值。对 GMRES，迭代数计 Arnoldi 步数，`nfe` 还包括真实残差检查。一次成功的稠密分解加求解计为一次迭代。对稠密可调用对象，每次基向量探测都计入
`nfe`。相对界随问题缩放，因此仅凭记录的范数不能估计病态方程组解的误差。
