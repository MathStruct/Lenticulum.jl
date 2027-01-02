using MyceliumLearning
using Mycelium
using LenticulumCore
using LenticulumCore: DiracBelief, TrivialBelief, Observed, Unobserved, Latent, Polarity
using Test
include(joinpath(@__DIR__, "..", "..", "LenticulumCore.jl", "test", "support", "strict_jlarrays.jl"))  # JLArrays refuses host arrays in kernels, as CUDA does (Q21)

include("conformance.jl")
include("gradient_couplings.jl")
include("graph_adjoint.jl")
include("q68_implicit_gradients.jl")   # its sweep is in the slow tier
include("m_step_detection.jl")
include("element_type.jl")

# Device (JLArrays) coverage is slow; it runs with LENTICULUM_DEVICE_TESTS=true.
if get(ENV, "LENTICULUM_DEVICE_TESTS", "false") == "true"
    include("graph_adjoint_devices.jl")
else
    @info "Skipping device tests; set LENTICULUM_DEVICE_TESTS=true to run them."
end

include("frozen_gradient.jl")
include("gradient_semantics.jl")   # L5
include("sample_gradient.jl")
include("em_cache.jl")          # Q11c review regression tests

include("ad_matrix.jl")
include("thread_safety.jl")
include("lp113.jl")
include("lp114.jl")
include("energy_discrepancy.jl")   # L13
include("energy_level.jl")         # L14
include("aqua.jl")
include("jet.jl")
include("explicit_imports.jl")   # ExplicitImports beside Aqua (Q3)
