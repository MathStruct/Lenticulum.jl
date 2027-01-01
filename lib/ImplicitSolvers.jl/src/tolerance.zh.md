#implementation

> 一次求解接受一个有限残差，当它在绝对地板加相对余量之内。两项都用原始残差的精度。
>
> 来源：[[Shared Solver Layer]]，D2–D3；代码：`lib/ImplicitSolvers.jl/src/tolerance.jl`、`lib/ImplicitSolvers.jl/ext/ImplicitSolversForwardDiffExt.jl`；测试：`lib/ImplicitSolvers.jl/test/tolerance_report.jl`
>
> 理论（CT-ML wiki）：—

以残差范数 $r$ 与尺度 $s$，界为 $\\mathrm{atol}+\\mathrm{rtol}\,s$。
两个默认值相互独立，各为 $10^{-9}$ 与 $30\\epsilon$ 中较大者。
尺度对求根是当前迭代点的范数，对线性方程组是右端项范数。这些是全局的欧几里得判据。消息传递有它自己的逐组尺度。

对偶比较在值并列时可以参考其 partial。ForwardDiff
扩展递归剥离 partial，求解器对原始条目取报告范数。这也覆盖残差精确为零而切量非零或非有限的情形。范数用数组后端的 LinearAlgebra 实现。

复数逐部分解开（`primal(z::Complex)`）。在此之前，ForwardDiff 下的复 GMRES（复方程组随 W5 而来）保留 `Dual` 尺度并在 `_bound` 中抛出异常（W5 的 Gemini 评审，
[[LP-082 Findings of the reviews of P14 W5|LP-082]]；测试 `lib/ImplicitSolvers.jl/test/linsolve.jl` 中的 "GMRES on complex dual numbers"）。

`Tolerance` 拒绝负值或 NaN 的 `atol` 或 `rtol`（按其原始值）。这样的界永远无法满足，连零残差也不行，于是 GMRES 会越过精确解继续跑并报告 `:nonfinite`
（GLM 对 W1 的评审，发现 1，[[LP-078 Findings of the reviews of the Mycelium coverage tests and the Anderson and block AD fixes|LP-078]]）。
在残差类型中舍入为 `Inf` 的界（`Float32` 问题的 `1e300`）不被拒绝。
