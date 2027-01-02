#implementation

> 求解仅当残差有限，且其范数不超过绝对容差底值与相对容差之和时才接受该残差。两项都采用原始残差的精度。
>
> 来源：[[Shared Solver Layer]]，D2–D3；代码：`lib/ImplicitSolvers.jl/src/tolerance.jl`、`lib/ImplicitSolvers.jl/ext/ImplicitSolversForwardDiffExt.jl`；测试：`lib/ImplicitSolvers.jl/test/tolerance_report.jl`
>
> 理论（CT-ML wiki）：—

设残差范数为 $r$、尺度为 $s$，则界为 $\mathrm{atol}+\mathrm{rtol}\,s$。两个默认值相互独立，分别取 $10^{-9}$ 与 $30\epsilon$ 中的较大值。求根时，尺度是当前迭代点的范数；对于线性方程组，则是右端项的范数。这些是全局欧几里得准则。消息传递另有按组划分的尺度。

对偶数比较在值相同时，可以参考其偏导分量。ForwardDiff 扩展会递归剥离这些偏导分量，求解器则对原始条目计算用于报告的范数。这也覆盖残差精确为零而切向分量非零或非有限的情形。范数采用数组后端所提供的 LinearAlgebra 实现。

复数按实部和虚部分别解包（`primal(z::Complex)`）。在此处理之前，ForwardDiff 下求解复数系统的 GMRES（复数方程组是随 W5 引入的）仍保留 `Dual` 尺度，并在 `_bound` 中抛出异常（W5 的 Gemini 评审，[[LP-082 Findings of the reviews of P14 W5|LP-082]]；测试 `lib/ImplicitSolvers.jl/test/linsolve.jl` 中的 "GMRES on complex dual numbers"）。

`Tolerance` 拒绝原始值为负数或 NaN 的 `atol` 或 `rtol`。这样的界永远无法满足，连零残差也不行，因此 GMRES 会在已经精确求解后继续运行，并报告 `:nonfinite`（GLM 对 W1 的评审，发现 1，[[LP-078 Findings of the reviews of the Mycelium coverage tests and the Anderson and block AD fixes|LP-078]]）。会在残差类型中舍入为 `Inf` 的界（`Float32` 问题的 `1e300`）不会被拒绝。
