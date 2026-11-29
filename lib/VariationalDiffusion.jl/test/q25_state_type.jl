# Q25 / LP-109: `implicit_infer` keeps its state in a `Ref` (no boxed closure variable). A relation whose
# state changes type between calls must get its last state back unchanged, as with the box before:
# a `Ref` of the first state's type would convert the cache to Float64 or throw an InexactError.
module Q25StateType

using Test, VariationalDiffusion, LinearAlgebra
import VariationalDiffusion as VD

struct CacheFlip <: VD.AbstractImplicitRelation end        # every call returns a Float32 cache
VD.prior_field(::CacheFlip, z, ps, st) = (collect(z) .- 1.0, (cache = Float32[1.0, 2.0], n = st.n + 1))
VD.prior_jacobian(::CacheFlip, z, ps, st; coords = :) = Matrix{Float64}(I, length(z), length(z))

struct CountHalf <: VD.AbstractImplicitRelation end        # an Int counter becomes a Float64
VD.prior_field(::CountHalf, z, ps, st) = (collect(z) .- 1.0, (c = st.c + 0.5,))
VD.prior_jacobian(::CountHalf, z, ps, st; coords = :) = Matrix{Float64}(I, length(z), length(z))

@testset "Q25: a state that changes type in implicit_infer" begin
    z₀, ρ = [0.0, 0.0], [1.0, 1.0]
    sol, st = implicit_infer(CacheFlip(), z₀, ρ, (), (cache = Float64[], n = 0); method = :newton, tol = 1e-10)
    @test sol.converged && sol.z ≈ [0.5, 0.5]
    @test st.cache isa Vector{Float32} && st.n == 2
    sol, st = implicit_infer(CountHalf(), z₀, ρ, (), (c = 0,); method = :newton, tol = 1e-10)
    @test sol.converged && st.c === 1.0
    # a state of fixed type keeps the typed cell (the inferred path)
    @test VD._state_cell(CacheFlip(), z₀, z₀, ρ, (), (cache = Float32[], n = 0)) isa Base.RefValue{@NamedTuple{cache::Vector{Float32}, n::Int}}
    @test VD._state_cell(CacheFlip(), z₀, z₀, ρ, (), (cache = Float64[], n = 0)) isa Base.RefValue{Any}
end

end
