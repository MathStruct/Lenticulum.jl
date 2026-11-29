module ImplicitSolvers

using LinearAlgebra: LinearAlgebra, Cholesky, LU, Symmetric, UniformScaling, UpperTriangular, cholesky!, dot,
    eigen, ishermitian, issuccess, ldiv!, lu!, mul!, norm
import CommonSolve: init, solve!, solve

export Tolerance, primal, SolverReport
# CommonSolve's `init`, `solve!` and `solve` are extended but not re-exported: user code defines
# its own `solve` (`vault/Design/Solver Caches.md`, C1). Call them as `using CommonSolve: init, solve!`.
export LinearSystem, reinit!, InPlace, Ldiv, FixedPointOperator
export linsolve, DenseSolve, GMRES, MINRES, KrylovJL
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
