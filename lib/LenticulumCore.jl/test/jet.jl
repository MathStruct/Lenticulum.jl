module LenticulumCoreJET

using Test, JET, LenticulumCore
import BayesBase, Distributions, ExponentialFamily
using LenticulumCore: Channel, _mean_cov, _conjoin, _independent_join
using LinearAlgebra: Diagonal, I
using Random: Xoshiro

const OWN = (LenticulumCore, Base.get_extension(LenticulumCore, :LenticulumCoreExponentialFamilyExt))
include(joinpath(@__DIR__, "support", "parameter_residual.jl"))

struct PointLens <: LenticulumCore.AbstractBayesianLens end
LenticulumCore.invert(::PointLens, prior, inputs, ps, st) = (DiracBelief(inputs), st)
LenticulumCore.invert_is_extrinsic(::PointLens) = true
LenticulumCore.channels(::ParameterResidual) = (Channel(:x, 2), Channel(:y, 2))
LenticulumCore.supports_polarity(::ParameterResidual, p::Polarity) =
    p[:x] isa Observed && p[:y] isa Unobserved

# The residual and parameter tree used by the core parameter-AD tests.
@testset "Q3 JET: LenticulumCore" begin
    for T in (Float64, Float32)
        x, y = T[1, 2], T[0, 1]
        C = T[2 0.5; 0.5 3]
        other = T[2 0; 0 1]
        b = GaussianBelief(x, C)
        g = Gaussian(y, other)
        e = extended(b)
        hard = DiracBelief(y)
        weights = T[1, 3]
        points = hcat(x, y)
        samples = SampleBelief(points, weights)
        cat = CategoricalBelief(weights; labels=[:a, :b])
        mixture = MixtureBelief([b, g], weights)
        flat = ExtendedGaussian(x, Matrix(Diagonal(T[1, 0])), reshape(T[0, 1], 2, 1))
        @test_opt target_modules = OWN GaussianBelief(x, C)
        @test_opt target_modules = OWN Gaussian(y, other)
        distribution = as_distribution(g)
        @test_opt target_modules = OWN as_distribution(g)
        @test_opt target_modules = OWN as_belief(distribution)
        @test_opt target_modules = OWN _mean_cov(b)
        @test_opt target_modules = OWN belief_mean(b)
        @test_opt target_modules = OWN belief_cov(b)
        @test_opt target_modules = OWN isproper(b)
        @test_opt target_modules = OWN logpartition(b)
        @test_opt target_modules = OWN uninformative(T, 2)
        @test_opt target_modules = OWN isuninformative(b)
        @test_opt target_modules = OWN dimension(b)
        @test_opt target_modules = OWN DiracBelief(y)
        @test_opt target_modules = OWN isexact(hard)
        @test_opt target_modules = OWN SampleBelief(points, weights)
        @test_opt target_modules = OWN belief_mean(samples)
        @test_opt target_modules = OWN belief_cov(samples)
        @test_opt target_modules = OWN CategoricalBelief(weights; labels=[:a, :b])
        @test_opt target_modules = OWN probabilities(cat)
        @test_opt target_modules = OWN bernoulli(T(0.4))
        @test_opt target_modules = OWN MixtureBelief([b, g], weights)
        @test_opt target_modules = OWN mixture_weights(mixture)
        @test_opt target_modules = OWN LogPotentialBelief(sum)
        @test_opt target_modules = OWN isproper(LogPotentialBelief(sum))
        @test_opt target_modules = OWN isuninformative(TrivialBelief())
        @test_opt target_modules = OWN extended(b)
        @test_opt target_modules = OWN extended(hard)
        @test_opt target_modules = OWN ExtendedGaussian(x, Matrix(Diagonal(T[1, 0])), reshape(T[0, 1], 2, 1))
        @test_opt target_modules = OWN belief_mean(e)
        @test_opt target_modules = OWN belief_cov(e)
        @test_opt target_modules = OWN hard_directions(flat)
        @test_opt target_modules = OWN flat_directions(flat)
        @test_opt target_modules = OWN support_entropy(flat)
        @test_opt target_modules = OWN _conjoin(e, flat)
        @test_opt target_modules = OWN _independent_join((e, flat))
        @test_opt target_modules = OWN pushforward(flat, Matrix{T}(I, 2, 2), y, other)
        @test_opt target_modules = OWN preimage(e, C, y)
        @test_opt target_modules = OWN marginalise(flat, [1])
        @test_opt target_modules = OWN GaussianBelief(e)

        f = ParameterResidual()
        ps = (block=(A=C,), b=y, c=(T(0.4),))
        st = (calls=0,)
        s = SquaredNorm(C)
        E = GradedEnergy((left=x, right=T(2)))
        es = oplus(EuclideanEnergySpace(2), ScalarEnergySpace())
        gs = oplus(s, IdentityScalarisation())
        samples_x = [x, y]
        @test_opt target_modules = OWN SquaredNorm(C)
        @test_opt target_modules = OWN scalarise(gs, E)
        @test_opt target_modules = OWN islinear(gs)
        @test_opt target_modules = OWN dimension(es)
        @test_opt target_modules = OWN oplus(s, IdentityScalarisation())
        @test_opt target_modules = OWN oplus(EuclideanEnergySpace(2), ScalarEnergySpace())
        @test_opt target_modules = OWN jensen_gap(s, samples_x)
        @test_opt target_modules = OWN chain_rule_defect(s, samples_x)
        @test_opt target_modules = OWN compose_energy(x, T(2))
        @test_opt target_modules = OWN compose_entropy(weights, T(2))
        @test_opt target_modules = OWN compose_free_energy(samples_x, T(2))
        @test_opt target_modules = OWN energy(f, x, nothing, y, ps, st)
        @test_opt target_modules = OWN scalar_energy(f, x, nothing, y, ps, st)
        @test_opt target_modules = OWN energy_jacobian(f, x, nothing, y, ps, st)
        @test_opt target_modules = OWN gauss_newton_metric(f, x, nothing, y, ps, st)
        @test_opt target_modules = OWN energy_gradient(f, x, nothing, y, ps, st)
        @test_opt target_modules = OWN free_energy_gradient(f, x, y, ps, st)
        @test_opt target_modules = OWN parameter_gradient(p -> sum(p.b), ps)
        @test_opt target_modules = OWN localise(s, f, x, nothing, y, ps, st)
        @test_opt target_modules = OWN localise(SampsonNorm(), f, x, nothing, y, ps, st)
        @test_opt target_modules = OWN sampson_damping(f, x, nothing, y, ps, st)
        @test_opt target_modules = OWN energyspace(f)
        @test_opt target_modules = OWN scalarisation(f)
        @test_opt target_modules = OWN pointwise_energyspace(f)
        @test_opt target_modules = OWN pointwise_scalarisation(f)
        @test_call target_modules = OWN free_energy(f, x, y, ps, st)
        @test_call target_modules = OWN scalar_free_energy(f, x, y, ps, st)
        @test_opt target_modules = OWN stop_gradient(x)
        @test_opt target_modules = OWN straight_through(round, identity, T(0.4))
        for coupling in (DiagonalCoupling(), PathwiseCoupling(), ScoreFunctionCoupling(), ExactCoupling())
            @test_opt target_modules = OWN compose(f, f; coupling)
        end
        @test_opt target_modules = OWN setup(Xoshiro(36), TensorFactor((a=f, b=f)))
        @test_opt target_modules = OWN isfrozen(f)
        @test_opt target_modules = OWN islearnable(f)

        pol = Polarity(; x=Observed(), y=Unobserved(), a=Latent())
        channel = Channel(:x, 2)
        @test_opt target_modules = OWN channels(f)
        @test_opt target_modules = OWN channelname(channel)
        @test_opt target_modules = OWN channelspace(channel)
        @test_opt target_modules = OWN default_precision(Observed())
        @test_opt target_modules = OWN channel_precision(pol, :x)
        @test_opt target_modules = OWN select(pol, Observed)
        @test_opt target_modules = OWN observed_channels(pol)
        @test_opt target_modules = OWN unobserved_channels(pol)
        @test_opt target_modules = OWN latent_channels(pol)
        @test_opt target_modules = OWN ispartition(pol)
        @test_opt target_modules = OWN supports_polarity(f, pol)
        @test_opt target_modules = OWN supported_polarities(f)
        @test_opt target_modules = OWN hasnopolarity(f)
        @test_opt target_modules = OWN isunidirectional(f)
        @test_call target_modules = OWN polarities(f)
        lens = PointLens()
        @test_opt target_modules = OWN invert(lens, b, x, (;), (;))
        @test_opt target_modules = OWN likelihood_message(lens, b, x, (;), (;))
        @test_opt target_modules = OWN invert_is_extrinsic(lens)
        @test_opt target_modules = OWN compose(lens, lens)
    end
end

# Q63: the check queries are type-stable on a vector of checks, and so are the reports' (Mycelium,
# VariationalDiffusion), whose `property_checks` return a concrete `Vector{PropertyCheck}`.
@testset "Q63 JET: property checks" begin
    cs = [PropertyCheck(:a, :verified), PropertyCheck(:b, :unknown; tolerance = (atol = 1e-8, rtol = 1e-6))]
    @test_opt target_modules = OWN PropertyCheck(:a, :verified, :m, 1e-3, :e, "", "")
    @test_opt target_modules = OWN PropertyCheck(:a, :verified; tolerance = 1e-3)
    @test_opt target_modules = OWN PropertyCheck(:a, :verified; tolerance = (atol = 1e-8, rtol = 1e-6))
    @test_opt target_modules = OWN property_checks(cs)
    @test_opt target_modules = OWN property_check(cs, :a)
    @test_opt target_modules = OWN property_status(cs, :a)
    @test_opt target_modules = OWN properties_with_status(cs, :verified)
    @test_opt target_modules = OWN has_violations(cs)
    @test_opt target_modules = OWN all_verified(cs)
    @test_opt target_modules = OWN all_verified(cs, (:a, :b))
    @test_opt target_modules = OWN all_verified(cs, [:a, :b])
    @test_opt target_modules = OWN all_verified(cs, :a; allow_inapplicable = true)
    @test_opt target_modules = OWN (cs[1] == cs[2])
    @test_opt target_modules = OWN hash(cs[2], UInt(0))
end

end
