using ForwardDiff: ForwardDiff
using Zygote: Zygote

struct LP113Ratio <: LuxCore.AbstractLuxLayer end
(::LP113Ratio)(x, ps, st) = (only(ps.θ) * only(x) * st.k, (k = st.k + 1,))

@testset "LP-113 AdversarialFactors" begin
    @testset "LP-113 ADV-H1" begin
        f, st = RatioFactor(LP113Ratio(), 1), (k = 1,)
        # A state-dependent multiplier exercises the particle order.
        b = SampleBelief([[0.1], [0.25], [-0.1]], [0.2, 0.5, 0.3])
        θ = [1.0]
        energy(θ) = first(Mycelium.local_free_energy(f, (x = b,), (; θ), st))
        weights(θ) = first(reweight(f, b, (; θ), st)).weights
        h = 1e-6
        eprime = (energy(θ .+ h) - energy(θ .- h)) / (2h)
        wprime = (weights(θ .+ h) - weights(θ .- h)) / (2h)
        @test eprime ≈ -0.386 atol = 0.001
        @test only(ForwardDiff.gradient(energy, θ)) ≈ eprime atol = 1e-8
        @test only(only(Zygote.gradient(energy, θ))) ≈ eprime atol = 1e-8
        @test vec(ForwardDiff.jacobian(weights, θ)) ≈ wprime atol = 1e-8
        @test vec(only(Zygote.jacobian(weights, θ))) ≈ wprime atol = 1e-8
        @test last(reweight(f, b, (; θ), st)) == (k = 4,)
        @test last(Mycelium.local_free_energy(f, (x = b,), (; θ), st)) == (k = 4,)
        bt = SampleBelief(Tuple(b.samples), b.weights)
        @test first(reweight(f, bt, (; θ), st)).weights ≈ weights(θ)
        @test first(Mycelium.local_free_energy(f, (x = bt,), (; θ), st)) ≈ energy(θ)
        bf = SampleBelief([Float32[0.1], Float32[0.5]])
        @test eltype(first(reweight(f, bf, (θ = Float32[1],), st)).weights) === Float32
        @test first(Mycelium.local_free_energy(f, (x = bf,), (θ = Float32[1],), st)) isa Float32
    end

    @testset "LP-113 ADV-H2" begin
        f = NoiseSource(:z, 2; nsamples = 4)
        energy(msgs) = first(Mycelium.local_free_energy(f, msgs, (;), (;)))
        @test energy((;)) ≈ -(1 + log(2π))
        @test energy((z = nothing,)) == energy((;))
        @test energy((z = TrivialBelief(),)) == energy((;))
    end
end
