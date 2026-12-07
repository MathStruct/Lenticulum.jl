#implementation

> ImplicitSolvers collects residual-based root and linear solvers with a common
> stopping criterion, an adjoint interface, and a reference Jacobian stencil.
>
> Sources: [[Shared Solver Layer]]; code: `lib/ImplicitSolvers.jl/src/ImplicitSolvers.jl`; tests: `lib/ImplicitSolvers.jl/test/runtests.jl`
>
> Theory (CT-ML wiki): —

The module loads LinearAlgebra and exports the solver settings, solve entry points,
reports, and finite differences. The linear solvers are DenseSolve, GMRES and
MINRES for Hermitian systems. `KrylovJL` adds GMRES, MINRES and CG through the
optional Krylov.jl extension. ForwardDiff is optional. Its extension unwraps
dual numbers for decisions while the solver steps work with the original values.
[`solve_columns`](descent.md) runs Newton descent or a trust-region method with
`NewtonDescent` and `TrustRegion` on independent columns.
Implicit differentiation starts from a supplied Jacobian action. The caller owns
the rules that differentiate the residual with respect to parameters.

`LinearSystem(A, b)` gives the linear solvers a shared cache interface. The module
extends CommonSolve's `init`, `solve!` and `solve` without re-exporting them (C1 of
`vault/Design/Solver Caches.md`), and defines `reinit!` for replacing data, also unexported, since
Mycelium exports its own; so is `DenseSolve`, since VariationalDiffusion exports its own (Q34). The one-shot linear and adjoint entry points create a fresh
cache. [Linear solver implementation](linsolve.md)

LP-113 removes the unused `ishermitian` import after the dense solver switched to a Hermitian
wrapper for complex Cholesky. `LP-113 IS-H3` exercises both complex and real factorizations.
