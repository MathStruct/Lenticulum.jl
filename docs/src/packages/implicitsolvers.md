# ImplicitSolvers

ImplicitSolvers provides linear solves, root finding and the linear
systems used by implicit-function adjoints. Solves return a solution and a
`SolverReport`. Its residual is the primal Euclidean norm at the returned iterate.

```julia
using ImplicitSolvers

u, report = solve_root(u -> u .- cos.(u), [0.5], Picard(damping=0.5))
A = [2.0 1.0; 0.0 3.0]
x, report = linsolve(v -> A * v, [1.0, 2.0], GMRES())
```

Use a cache for repeated solves of the same size and element type.

```julia
using CommonSolve: init, solve!   # not re-exported by ImplicitSolvers
using ImplicitSolvers: reinit!    # not exported: Mycelium exports its own
cache = init(LinearSystem(A, [1.0, 2.0]), GMRES())
x, report = solve!(cache)
saved = copy(x)
reinit!(cache; b=[2.0, 1.0])
x, report = solve!(cache)
```

Each `solve!` overwrites the same solution buffer and starts from the configured
`u0` or zero. `solve(LinearSystem(A, b), alg)` returns the solution of a fresh
cache. Use `InPlace(f!)` for an action that writes into its first argument,
`Ldiv(P)` for a preconditioner that solves with `P`, and
`FixedPointOperator(vjp)` for the action of `I - J'`. The `eltype` keyword
sets the workspace precision.

`Tolerance(; atol, rtol)` uses the iterate norm for roots and the right-hand-side
norm for linear systems. `DenseSolve` uses a host factorization, including for
device inputs. GMRES keeps the vector operations on the input array backend and
uses host storage for the small Krylov least-squares problem. It supports real and
complex systems. Pass approximate inverse actions as `left=v -> M*v` and
`right=v -> N*v`. The same keywords on `adjoint_solve` and `fixed_point_adjoint`
precondition the system those helpers solve. After each cycle GMRES checks
`norm(b - A*x)` using the original operator and reports that residual.
`MINRES(; maxiters = 200)` uses short recurrences for Hermitian systems, including
real symmetric indefinite systems. It also checks the true residual.

Load `Krylov` to use [`KrylovJL`](@ref) with `:gmres`, `:minres`, or `:cg`.
The backend accepts preconditioners as approximate inverse actions or matrices.
With `ldiv=true`, it accepts objects that apply a preconditioner through `ldiv!`.
MINRES and CG take a Hermitian positive definite left preconditioner.
The report uses the true primal residual for all three methods. Krylov.jl 0.10
requires floating-point Krylov workspaces. The extension strips ForwardDiff duals
for the backend solve and computes their tangent corrections separately.

[`solve_columns`](@ref) solves independent root equations with
[`NewtonDescent`](@ref) or [`TrustRegion`](@ref). The caller supplies the residual
and the scale for each column, along with the Newton system or the trust-region
merit, model and stability test. It returns one `SolverReport` and one stability
flag per column.

ForwardDiff can differentiate the steps a solver takes. At a primal root supplied
as the initial guess, a zero-step solve returns the initial guess's tangent.
Use the adjoint helpers to compute sensitivities of the implicit equation with
the caller's Jacobian products and parameter derivatives.

## API

```@index
Modules = [ImplicitSolvers]
```

```@autodocs
Modules = [ImplicitSolvers]
```
