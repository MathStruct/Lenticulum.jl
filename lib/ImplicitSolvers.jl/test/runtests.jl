using ImplicitSolvers, LinearAlgebra, Test, Random
using ImplicitSolvers: init, solve!, solve   # CommonSolve's verbs, not re-exported (C1)
using ImplicitSolvers: DenseSolve, reinit!   # not exported (Q34)
using ForwardDiff, JLArrays
include(joinpath(@__DIR__, "..", "..", "LenticulumCore.jl", "test", "support", "strict_jlarrays.jl"))  # JLArrays refuses host arrays in kernels, as CUDA does (Q21)

@testset verbose=true "ImplicitSolvers" begin
    include("tolerance_report.jl")
    include("linsolve.jl")
    include("krylov_oracle.jl")
    include("linear_caches.jl")
    include("roots.jl")
    include("descent.jl")
    include("root_caches.jl")
    include("adjoint_fd.jl")
    include("device.jl")
    include("krylovjl.jl")
    include("ad_matrix.jl")
    include("lp113.jl")
    include("lp114.jl")
    include("lp125.jl")
    include("aqua.jl")
    include("jet.jl")
    include("explicit_imports.jl")   # ExplicitImports beside Aqua (Q3)
end
