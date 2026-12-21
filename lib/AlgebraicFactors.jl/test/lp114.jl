# LP-114 (Q44): the AlgebraicFactors findings of the Neon review (AF-*). One testset
# per finding; every reference is independent of the implementation (closed forms,
# the evidence's analytic values, enumeration, or a different arithmetic).
using Zygote: Zygote
using ForwardDiff: ForwardDiff
using JLArrays: JLArrays, JLArray
using Adapt: adapt

# AF-M7-dirac: count `_polynomial_site` calls with a more specific method that
# delegates to the original through `invoke`. Values are unchanged; only the
# counter moves. The counter is also read by no other testset.
const lp114_site_calls = Ref(0)
function AlgebraicFactors._polynomial_site(f::AlgebraicFactors.PolynomialFactor, target, inputs, x0, ps)
    lp114_site_calls[] += 1
    return invoke(AlgebraicFactors._polynomial_site, Tuple{Any,Any,Any,Any,Any},
                  f, target, inputs, x0, ps)
end

@testset "LP-114 (Q44): AF-M3 factors and beliefs must match" begin
    t = ToricFactor((:x, :y), (2, 2), Matrix{Int}(I, 4, 4))
    θ = zeros(4)
    b = Mycelium.factor_belief(t, (;), (η = θ,), (;))
    @test_throws DimensionMismatch Mycelium.belief_free_energies([t, t], [b], (η = θ,), (;))
    @test_throws DimensionMismatch Mycelium.belief_free_energies([t], [b, b], (η = θ,), (;))
    both = first(Mycelium.belief_free_energies([t, t], [b, b], (η = θ,), (;)))
    @test length(both) == 2
    @test both[1] == both[2]
end

@testset "LP-114 (Q44): AF-M7-improper names the target prior" begin
    pf = PolynomialFactor((x = 1, y = 1), ExponentTable(2, 1), 1)
    p = Polarity((x = Unobserved(), y = Observed()))
    Θ = Float32[0 1 -1]
    prior = GaussianBelief(Float32[1], zeros(Float32, 1, 1), true)
    err = try
        first(factor_message(pf, :x, p, (y = DiracBelief(1f0),), prior, (Θ = Θ,), (;)))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("target prior", String(err.msg))
    @test occursin("expansion point", String(err.msg))
    @test !occursin("observed Gaussian", String(err.msg))
    # an uninformative improper cavity still expands at zero
    flat = first(factor_message(pf, :x, p, (y = DiracBelief(1f0),),
                                GaussianBelief(zeros(Float32, 1), zeros(Float32, 1, 1), true),
                                (Θ = Θ,), (;)))
    @test flat isa GaussianBelief
    @test belief_mean(flat) ≈ [1f0]
    @test belief_cov(flat) ≈ reshape([2f0], 1, 1)
end

@testset "LP-114 (Q44): AF-M7-dirac returns the first site at once" begin
    mk3 = PolynomialFactor((x = 1, y = 1), ExponentTable(2, 1), 1; iterations = 3)
    mk1 = PolynomialFactor((x = 1, y = 1), ExponentTable(2, 1), 1; iterations = 1)
    p = Polarity((x = Unobserved(), y = Observed()))
    ps = (Θ = Float32[0 1 -1],)
    inputs = (y = DiracBelief(1f0),)
    one, _ = factor_message(mk1, :x, p, inputs, DiracBelief(1f0), ps, (;))
    lp114_site_calls[] = 0
    three, _ = factor_message(mk3, :x, p, inputs, DiracBelief(1f0), ps, (;))
    @test three.η == one.η && three.Λ == one.Λ && three.improper == one.improper
    @test lp114_site_calls[] == 1
    # a proper Gaussian cavity still relinearises at each posterior mode
    lp114_site_calls[] = 0
    factor_message(mk3, :x, p, inputs, Gaussian(Float32[0.5], Float32[0.7;;]), ps, (;))
    @test lp114_site_calls[] == 3
end

@testset "LP-114 (Q44): AF-M1 mixed host/device polynomial moments" begin
    pf = PolynomialFactor((x = 1, y = 1), ExponentTable(2, 1), 1)
    p = Polarity((x = Unobserved(), y = Observed()))
    Θ = Float32[0 1 -1]
    # Independent affine reference for x - y = 0 with y = 1: mean 1, variance 2.
    host, _ = factor_message(pf, :x, p, (y = DiracBelief(1f0),), nothing, (Θ = Θ,), (;))
    @test host isa GaussianBelief
    @test belief_mean(host) ≈ [1f0]
    @test belief_cov(host) ≈ reshape([2f0], 1, 1)
    JLArrays.allowscalar(false)
    # a host scalar observation against device coefficients
    fd = adapt(JLArray, pf)
    dev, _ = factor_message(fd, :x, p, (y = DiracBelief(1f0),), nothing, (Θ = JLArray(Θ),), (;))
    @test dev isa GaussianBelief
    @test dev.η isa JLArray && dev.Λ isa JLArray
    @test Array(dev.η) ≈ [0.5f0] atol = 1f-6
    @test Array(dev.Λ) ≈ reshape([0.5f0], 1, 1) atol = 1f-6
    @test Array(dev.η) / Array(dev.Λ)[1] ≈ [1f0]
    # both sides on the device
    dev2, _ = factor_message(fd, :x, p, (y = DiracBelief(JLArray(Float32[1])),), nothing,
                             (Θ = JLArray(Θ),), (;))
    @test Array(dev2.η) ≈ [0.5f0] atol = 1f-6
    @test Array(dev2.Λ) ≈ reshape([0.5f0], 1, 1) atol = 1f-6
end

@testset "LP-114 (Q44): AF-M4 entropy bounds stay typed and device-safe" begin
    for dev in (identity, JLArray)
        dev === JLArray && JLArrays.allowscalar(false)
        g = Gaussian(Float32[0], Float32[1;;])
        m = MixtureBelief([g, g], Float32[0.5, 0.5])
        logm = MixtureBelief(Val(:log), m.components, dev(m.logw))
        b = branch_entropy_bounds(logm)
        # two identical standard-normal Float32 components
        lower = 0.5f0 * (1f0 + log(2f0 * Float32(π)))
        @test b.label_entropy ≈ log(2f0) atol = 1f-6
        @test b.lower ≈ lower atol = 1f-6
        @test b.upper ≈ lower + log(2f0) atol = 1f-6
        if dev === identity
            @test b.label_entropy isa Float32
            @test b.lower isa Float32
            @test b.upper isa Float32
        end
        # zero mass contributes zero, elementwise: weights [0, 1]
        z = MixtureBelief(Val(:log), [g, g], dev(Float32[-Inf, 0.0f0]))
        bz = branch_entropy_bounds(z)
        @test bz.label_entropy ≈ 0 atol = 1f-6
        @test bz.lower ≈ lower atol = 1f-6
        @test bz.upper ≈ lower atol = 1f-6
    end
end

@testset "LP-114 (Q44): AF-M5-device host round trip" begin
    JLArrays.allowscalar(false)
    f = PolynomialFactor((x = 1,), ExponentTable(1, 1), 1; branches = HomotopyBranches())
    ps = (Θ = JLArray(reshape([-1.0, 1.0], 1, 2)),)
    # x - 1 has one regular real root, at 1
    d = polynomial_branches(f, :x, (;), nothing, ps)
    @test length(d.weights) == 1
    r = only(d.roots)
    @test r.real && !r.singular
    @test Array(r.root) ≈ [1.0] atol = 1e-12
    @test r.site isa GaussianBelief
    @test r.site.η isa JLArray && r.site.Λ isa JLArray
    @test Array(r.site.η) ≈ [1.0] atol = 1e-12
    @test Array(r.site.Λ) ≈ reshape([1.0], 1, 1) atol = 1e-12
    @test d.likelihood isa MixtureBelief
    c = d.likelihood.components[1]
    @test c.η isa JLArray && c.Λ isa JLArray
    msg, _ = factor_message(f, :x, only(supported_polarities(f)), (;), nothing, ps, (;))
    @test msg isa MixtureBelief
    @test msg.components[1].η isa JLArray
    @test Array(msg.components[1].η) ≈ [1.0] atol = 1e-12
end

@testset "LP-114 (Q44): AF-M5-conditioning excludes improper branch components" begin
    J = [1. 1.; 1. 1+8e-8]
    @test cond(J) ≈ 5e7 rtol = 1e-5
    f = PolynomialFactor((x = 2, y = 2), ExponentTable(4, 1), 2; branches = HomotopyBranches())
    θ = hcat(-J*ones(2), J, [1. 100.; 1. -100.])
    d = polynomial_branches(f, :x, (y = DiracBelief(zeros(2)),), nothing, (Θ = θ,))
    # the affine root is exactly [1, 1], but its site precision is unusable
    @test length(d.roots) == 1
    r = only(d.roots)
    @test r.real
    @test r.singular          # excluded exactly as a singular branch is
    @test r.weight == 0
    @test r.site === nothing && r.component === nothing
    @test isempty(d.weights)
    @test d.likelihood === nothing && d.posterior === nothing
    # every branch failed: the current "no regular root" behaviour applies
    p = only(filter(pp -> only(unobserved_channels(pp)) === :x, supported_polarities(f)))
    @test_throws r"no regular real root" factor_message(f, :x, p, (y = DiracBelief(zeros(2)),),
                                                        nothing, (Θ = θ,), (;))
end

@testset "LP-114 (Q44): AF-L1-plucker-device one-entry extraction" begin
    JLArrays.allowscalar(false)
    f = PluckerFactor(2)
    z = DiracBelief(JLArray(Float16[1, 0]))
    w = Gaussian(JLArray(Float16[0, 0]), JLArray(Float16[1 0; 0 1]))
    out, _ = LenticulumCore.pushforward(f, (z, w), (;), (;))
    @test out isa GaussianBelief
    @test eltype(out.η) == Float16
    # p = w₂, so the output variance is T₂₂ = Float16(1)
    @test Array(out.Λ) ≈ reshape([1.0], 1, 1) atol = 1e-3
    @test Array(out.η) ≈ [0.0] atol = 1e-3
end

@testset "LP-114 (Q44): AF-M6 weight tolerance from the promoted element type" begin
    f = PluckerFactor(2)
    a = SampleBelief([[1f0, 0f0], [2f0, 0f0]], Float32[0.1, 0.3])
    b = SampleBelief([[0f0, 1f0], [0f0, 2f0]], Float32[1, 3])
    out, _ = LenticulumCore.pushforward(f, (a, b), (;), (;))
    @test out isa SampleBelief
    @test out.weights === a.weights
    @test [Float32.(s) for s in out.samples] == [reshape([1f0], 1), reshape([4f0], 1)]
    # Float64 proportions differing by 1e-10 relative are still refused
    d = SampleBelief([[1.0, 0.0], [2.0, 0.0]], [1.0, 3.0])
    e = SampleBelief([[0.0, 1.0], [0.0, 2.0]], [1.0 * (1 + 1e-10), 3.0])
    @test_throws ArgumentError LenticulumCore.pushforward(f, (d, e), (;), (;))
    # equal Float64 weights still match
    ok, _ = LenticulumCore.pushforward(f, (d, SampleBelief([[0.0, 1.0], [0.0, 2.0]], [1.0, 3.0])), (;), (;))
    @test ok isa SampleBelief
end

@testset "LP-114 (Q44): AF-M2-zygote nonmutating log marginals" begin
    t = ToricFactor((:x, :y), (2, 2), Matrix{Int}(I, 4, 4))
    tp = Polarity((x = Unobserved(), y = Latent()))
    θ = zeros(4)
    logprob(v) = first(factor_message(t, :x, tp, (;), nothing, (η = v,), (;))).logp[1]
    ref = [0.25, -0.25, 0.25, -0.25]   # analytic: logp[1] = lse(η₁,η₃) - lse(η)
    @test ForwardDiff.gradient(logprob, θ) ≈ ref atol = 1e-12
    gz = Zygote.gradient(logprob, θ)[1]
    @test gz ≈ ref atol = 1e-12
    @test gz ≈ ForwardDiff.gradient(logprob, θ) atol = 1e-12
end

@testset "LP-114 (Q44): AF-L1-big entropy constant in the working type" begin
    z = DiracBelief(BigFloat[1, 0])
    w = Gaussian(BigFloat[0, 0], Matrix{BigFloat}(I, 2, 2))
    h = first(LenticulumCore.entropy(PluckerFactor(2), nothing, (z = z, w = w), (;), (;)))
    # p = w₂ has variance T₂₂ = 1, so H = (1 + log(2π))/2 + log(1)/2 exactly
    @test h isa BigFloat
    @test h == (1 + log(2big(π))) / 2
end

@testset "LP-114 (Q44): AF-L1-sampson uniform metrics in the data type" begin
    data = AlgebraicFactors._sampson_data(ExponentTable(2, 1), Float32[1 2; 3 4], I, 0f0)
    @test length(data) == 2
    @test all(x -> x isa Tuple{Vector{Float32}, Matrix{Float32}}, data)
    # an explicitly wider scaling still widens, as promotion does
    wide = AlgebraicFactors._sampson_data(ExponentTable(2, 1), Float32[1 2; 3 4], 2.0I, 0.0)
    @test all(x -> x isa Tuple{Vector{Float32}, Matrix{Float64}}, wide)
end

@testset "LP-114 (Q44): AF-L1-residual-type typed empty residuals" begin
    @test isempty(plucker_residuals(2, [1.0]))
    @test eltype(plucker_residuals(2, [1.0])) == Float64
    @test eltype(plucker_residuals(3, zeros(Float32, 3))) == Float32
    @test eltype(plucker_residuals(2, Int16[3])) == Int64   # Int coefficients widen Int8/Int16
    @test plucker_residuals(4, [2, 3, 5, 7, 11, 13]) == [2*13 - 3*11 + 5*7]
end

@testset "LP-114 (Q44): AF-L1-grassmann refuses Bool dimensions" begin
    @test_throws ArgumentError Grassmann(true, 2)
    @test_throws ArgumentError Grassmann(1, true)
    @test Grassmann(1, 2) isa Grassmann
    err = try
        Grassmann(true, 2)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("k must be an integer dimension", String(err.msg))
end

@testset "LP-114 (Q44): AF-L1-lognormalise refuses invalid log weights" begin
    for x in (NaN, Inf)
        @test_throws ArgumentError AlgebraicFactors._lognormalise([0.0, x])
    end
    err = try
        AlgebraicFactors._lognormalise([0.0, NaN])
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("log weights are invalid", String(err.msg))
    # all -Inf keeps its meaning: impossible evidence
    alle = try
        AlgebraicFactors._lognormalise([-Inf, -Inf])
        nothing
    catch e
        e
    end
    @test alle isa ArgumentError
    @test occursin("zero weight on every joint state", String(alle.msg))
    # finite weights, and some (not all) -Inf, are unchanged
    @test AlgebraicFactors._lognormalise([0.0, -Inf]) ≈ [0.0, -Inf]
    @test AlgebraicFactors._lognormalise([1.0, 2.0]) ≈
          [1.0, 2.0] .- log(exp(1.0) + exp(2.0))
end

# Findings of the reviews of Q44 (Codex C-, Gemini G-; LP-114 §"Q44").
@testset "LP-114 (Q44 review): C1/G2 device factor, C10 paths on the device" begin
    JLArrays.allowscalar(false)
    f = PolynomialFactor((x = 1, y = 1), ExponentTable(2, 2), 1; Σ = [0.1 0.0; 0.0 0.1],
                         branches = HomotopyBranches())
    θ = reshape([-1.0, 0, 0, 1, 0, 1], 1, :)
    p = Gaussian([0.2], [0.4;;])
    host = polynomial_branches(f, :x, (y = DiracBelief([0.6]),), p, (Θ = θ,);
                               method = HomotopyBranches(certify = false))
    for fd in (adapt(JLArray, f), f)
        d = polynomial_branches(fd, :x, (y = DiracBelief(JLArray([0.6])),), adapt(JLArray, p),
                                (Θ = JLArray(θ),); method = HomotopyBranches(certify = false))
        @test Array(d.weights) ≈ host.weights
        @test all(r -> r.root isa JLArray, d.roots)
        @test all(q -> q.root isa JLArray, d.paths)          # C10: paths were left on the host
    end
end

@testset "LP-114 (Q44 review): G3 host Σ with device coefficients" begin
    JLArrays.allowscalar(false)
    f = PolynomialFactor((x = 1, y = 1), ExponentTable(2, 1), 1)
    pol = Polarity((x = Unobserved(), y = Observed()))
    h, _ = factor_message(f, :x, pol, (y = DiracBelief(1.0),), nothing, (Θ = [0.0 1.0 -1.0],), (;))
    d, _ = factor_message(f, :x, pol, (y = DiracBelief(1.0),), nothing, (Θ = JLArray([0.0 1.0 -1.0]),), (;))
    @test d.η isa JLArray
    @test Array(d.η) ≈ h.η && Array(d.Λ) ≈ h.Λ
end

@testset "Q48(a) wrapped device branch entropy" begin
    JLArrays.allowscalar(false)
    for T in (Float32, Float64)
        μ = T[0, 0]
        M = T[4 0 2; 0 1 0; 2 0 5]
        d = T[4, 5]
        host = [Gaussian(μ, Diagonal(d)), GaussianBelief(μ, M[1:2:3, 1:2:3])]
        device = [Gaussian(JLArray(μ), Diagonal(JLArray(d))),
                  GaussianBelief(JLArray(μ), view(JLArray(M), 1:2:3, 1:2:3))]
        weights = T[0.4, 0.6]
        ref = branch_entropy_bounds(MixtureBelief(host, weights))
        got = branch_entropy_bounds(MixtureBelief(device, weights))
        for key in keys(ref)
            @test getproperty(got, key) ≈ getproperty(ref, key)
        end
    end
end
