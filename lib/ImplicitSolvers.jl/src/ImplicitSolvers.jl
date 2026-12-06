module ImplicitSolvers

using LinearAlgebra: LinearAlgebra, Cholesky, LU, Symmetric, UniformScaling, UpperTriangular, cholesky!, dot,
    eigen, ishermitian, issuccess, ldiv!, lu!, mul!, norm
import CommonSolve: init, solve!, solve

export Tolerance, primal, SolverReport
# CommonSolve's `init`, `solve!` and `solve` are extended but not re-exported: user code defines
# its own `solve` (`vault/Design/Solver Caches.md`, C1). Call them as `using CommonSolve: init, solve!`.
# `reinit!` and `DenseSolve` are not exported either: Mycelium exports its own `reinit!` (inference and EM
# caches) and VariationalDiffusion its own `DenseSolve` (a strategy of its implicit solver), and a name
# exported by two loaded packages is usable by neither (LP-113, INF-H3; Q34). Write
# `ImplicitSolvers.reinit!` and `ImplicitSolvers.DenseSolve`, or import them.
export LinearSystem, InPlace, Ldiv, FixedPointOperator
export linsolve, GMRES, MINRES, KrylovJL
export solve_root, RootEquation, Picard, Broyden, LimitedBroyden
export solve_columns, ColumnRoots, NewtonDescent, TrustRegion
export adjoint_solve, fixed_point_adjoint, fd_jacobian

include("tolerance.jl")
include("report.jl")
include("linsolve.jl")
include("roots.jl")
include("descent.jl")
include("adjoint.jl")
include("fd.jl")

end
