using ForwardDiff: ForwardDiff
using JLArrays: JLArrays

@testset "LP-113 LC-H1" begin
    err = ArgumentError("an improper Gaussian has an information vector outside the range of its precision; it is not a limit of Gaussians")
    @test_throws err extended(GaussianBelief(Float32[1, 2], zeros(Float32, 2, 2)))
    @test_throws err extended(GaussianBelief(Float32[1, 2], Float32[1 0; 0 0]))
    @test isuninformative(extended(GaussianBelief(zeros(Float32, 2), zeros(Float32, 2, 2))))
    @test_throws ArgumentError ForwardDiff.derivative(0f0) do x
        sum(extended(GaussianBelief([x, 0f0], zeros(Float32, 2, 2))).μ)
    end
end

@testset "LP-113 LC-H2" begin
    x = Float32[0.3, 0.7]
    Σ = Float32[1 0; 0 1]
    fixtures = (
        "categorical" => (p -> probabilities(stop_gradient(CategoricalBelief(p)))[1]),
        "extended Gaussian" => (p -> sum(belief_mean(stop_gradient(ExtendedGaussian(p, Σ))))),
        "mixture weights" => (p -> mixture_weights(stop_gradient(MixtureBelief([DiracBelief(1f0), DiracBelief(2f0)], p)))[1]),
        "mixture components" => (p -> sum(b.value for b in stop_gradient(MixtureBelief(DiracBelief.(p))).components)),
        "sample weights" => (p -> only(belief_mean(stop_gradient(SampleBelief(Float32[1 2], p))))),
        "samples" => (p -> only(belief_mean(stop_gradient(SampleBelief(reshape(p, 1, :)))))),
        "heterogeneous sample storage" => (p -> sum(first, stop_gradient(SampleBelief(Any[p, x])).samples)),
        "graded energy" => (p -> sum(stop_gradient(GradedEnergy((a = p,)))[:a])),
        "complex dual" => (p -> sum(reim(stop_gradient(complex(p...))))),
        "complex dual array" => (p -> sum(imag, stop_gradient(complex.(p, p)))),
        "nested dual" => (p -> ForwardDiff.derivative(q -> stop_gradient(p[1] * q) * q, 2f0)),
        "nested dual array" => (p -> ForwardDiff.derivative(q -> sum(stop_gradient(p .* q)) * q, 2f0)),
        "Gaussian control" => (p -> sum(belief_mean(stop_gradient(Gaussian(p, Σ))))),
    )
    for (name, f) in fixtures
        @testset "$name" begin
            @test ForwardDiff.gradient(f, x) == zero(x)
        end
    end
    @test_throws ArgumentError ForwardDiff.derivative(1f0) do a
        ForwardDiff.derivative(b -> support_entropy(ExtendedGaussian(x, Diagonal([a * b, 1f0]))), 1f0)
    end
end

# As in device_arrays.jl, use JLArrays by default and the supplied device in gpu/runtests.jl.
@testset "LP-113 LC-H3" begin
    JLArrays.allowscalar(false)
    device = isdefined(Main, :LENTICULUM_DEVICE_ARRAY) ? Main.LENTICULUM_DEVICE_ARRAY : JLArrays.JLArray
    @test scalarise(IdentityScalarisation(), device(Float32[3])) === 3f0
    @test startswith(repr(Gaussian(device(Float32[1, 2]), Diagonal(device(Float32[2, 3])))), "GaussianBelief(")
    @testset "diagonal covariance" begin
        μ, σ = Float32[1, 2], Float32[1, 2]
        b = ExtendedGaussian(device(μ), Diagonal(device(σ)))
        @test b.μ isa device && b.Σ isa device && b.D isa device
        @test eltype(b.Σ) === Float32
        @test Array(b.μ) ≈ μ
        @test Array(b.Σ) ≈ Diagonal(σ)
    end
    @testset "diagonal logpartition" begin
        for (η, λ) in (([1.0, 2.0], [2, 3]), (Float32[1, 2], Float32[2, 3]))
            expected = logpartition(GaussianBelief(η, Diagonal(λ)))
            actual = logpartition(GaussianBelief(device(η), Diagonal(device(λ))))
            @test typeof(actual) === typeof(expected)
            @test actual ≈ expected
        end
    end
end
