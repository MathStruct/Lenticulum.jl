# Regression tests of the medium and low findings of the Gemini Neon review (LP-114, Q39–Q44). Each
# testset follows the finding's probe (`../Lenticulum.jl-Review-2026-12-06/q35/`) and failed before its fix.
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random, JLArrays
using LenticulumCore: DiracBelief, CategoricalBelief

_lp114_parts(e) = collect(Float64, values(e.parts))
_lp114_invertible(rng, m) = (C = randn(rng, m, m); C + 3I)

@testset "LP-114 (Q39): tied replicas with different fixed output coefficients (LT-M10)" begin
    # A plate template may set `output_coeff` per replica while the parameters are shared
    # (`plate!` calls it once per replica). The batch methods must give each replica its own
    # message, belief and energy: the oracle is the single-replica method, replica by replica.
    rng = Xoshiro(114)
    nomsg = [nothing, nothing, nothing]
    @testset "LinearConstraintFactor, trial $trial" for trial in 1:5
        dx, m, n = rand(rng, 1:3), rand(rng, 1:3), 3
        coeffs = [_lp114_invertible(rng, m) for _ in 1:n]
        coeffs[2] = coeffs[1]                       # two replicas alike, one different
        noise = 0.1 + rand(rng)
        fs = [LinearConstraintFactor((x = dx, y = m), m; noise, output = :y, output_coeff = C) for C in coeffs]
        ps = (A = (x = randn(rng, m, dx),), c = randn(rng, m))
        X = randn(rng, dx, n)
        Y = randn(rng, m, n)
        st = (;)

        # to the output from points of x: the vector method (shared kernel and fallback) and blocks
        pts = [(x = DiracBelief(X[:, i]),) for i in 1:n]
        ref = [Lenticulum.belief_mean(first(factor_message(f, :y, nothing, p, nothing, ps, st))) for (f, p) in zip(fs, pts)]
        @test ref[1] ≉ ref[3]
        batch = first(Mycelium.factor_messages(fs, :y, nothing, pts, nomsg, ps, st))
        @test map(Lenticulum.belief_mean, batch) ≈ ref
        refcov = [belief_cov(first(factor_message(f, :y, nothing, p, nothing, ps, st))) for (f, p) in zip(fs, pts)]
        @test map(belief_cov, batch) ≈ refcov
        block = first(Mycelium.factor_messages(fs, :y, nothing, (x = Mycelium.PointBlock(X),), nomsg, ps, st))
        @test [Lenticulum.belief_mean(Mycelium.replica(block, i)) for i in 1:n] ≈ ref

        # replicas of different noise: the per-replica fallback, each with its own coefficient
        gs = [LinearConstraintFactor((x = dx, y = m), m; noise = noise * i, output = :y, output_coeff = C)
              for (i, C) in enumerate(coeffs)]
        refg = [Lenticulum.belief_mean(first(factor_message(g, :y, nothing, p, nothing, ps, st))) for (g, p) in zip(gs, pts)]
        @test map(Lenticulum.belief_mean, first(Mycelium.factor_messages(gs, :y, nothing, pts, nomsg, ps, st))) ≈ refg

        # to x from points of the output
        if dx <= m                                  # x determined by y (a proper message)
            ypts = [(y = DiracBelief(Y[:, i]),) for i in 1:n]
            refx = [Lenticulum.belief_mean(first(factor_message(f, :x, nothing, p, nothing, ps, st))) for (f, p) in zip(fs, ypts)]
            bx = first(Mycelium.factor_messages(fs, :x, nothing, (y = Mycelium.PointBlock(Y),), nomsg, ps, st))
            @test [Lenticulum.belief_mean(Mycelium.replica(bx, i)) for i in 1:n] ≈ refx
        end

        # the frozen factor beliefs and the free energies at blocks
        msgs = (x = Mycelium.PointBlock(X),)
        B = Mycelium.factor_beliefs(fs, msgs, ps, st)
        refb = [Mycelium.factor_belief(f, p, ps, st) for (f, p) in zip(fs, pts)]
        @test !(B isa Lenticulum.FrozenGaussianBeliefs)   # replica by replica: the coefficients differ
        @test [b.m for b in B] ≈ [b.m for b in refb]
        # replicas of one coefficient still share the batched beliefs
        same = fs[1:2]
        Bs = Mycelium.factor_beliefs(same, (x = Mycelium.PointBlock(X[:, 1:2]),), ps, st)
        @test Bs isa Lenticulum.FrozenGaussianBeliefs
        @test [Bs.M[:, i] for i in 1:2] ≈ [b.m for b in refb[1:2]]
        @test Bs.Σ ≈ refb[1].Σ
        # frozen beliefs of one relation are not evaluated with another (review of Q39, finding 3)
        @test_throws ArgumentError Mycelium.belief_free_energies([fs[1], fs[3]], Bs, ps, st)
        E = first(Mycelium.local_free_energies(fs, msgs, ps, st))
        refE = [first(local_free_energy(f, p, ps, st)) for (f, p) in zip(fs, pts)]
        @test map(_lp114_parts, E) ≈ map(_lp114_parts, refE)
    end

    @testset "SwitchingConstraintFactor, trial $trial" for trial in 1:5
        m, K, n = rand(rng, 1:2), rand(rng, 2:3), 3
        coeffs = [_lp114_invertible(rng, m) for _ in 1:n]
        coeffs[2] = coeffs[1]
        fs = [SwitchingConstraintFactor((x = m,), K, m; noise = 0.5, output = :x, output_coeff = C) for C in coeffs]
        ps = (A = (;), b = randn(rng, m, K), logw = randn(rng, K))
        X = randn(rng, m, n)
        st = (;)
        pts = [(x = DiracBelief(X[:, i]),) for i in 1:n]
        msgs = (x = Mycelium.PointBlock(X),)
        switch = first(fs).switch

        # to the outcome
        ref = [first(factor_message(f, switch, nothing, p, nothing, ps, st)).logp for (f, p) in zip(fs, pts)]
        @test ref[1] ≉ ref[3]
        block = first(Mycelium.factor_messages(fs, switch, nothing, msgs, nomsg, ps, st))
        @test [block.logp[:, i] for i in 1:n] ≈ ref

        # to the continuous channel: the mixture kernel (`_switch_mixture_block`), the outcome given
        LP = reduce(hcat, [log.(normalize(rand(rng, K) .+ 0.1, 1)) for _ in 1:n])
        mix = first(Mycelium.factor_messages(fs, :x, nothing, (; switch => Mycelium.CategoricalBlock(LP)), nomsg, ps, st))
        for (i, f) in enumerate(fs)
            r = first(factor_message(f, :x, nothing, (; switch => CategoricalBelief(exp.(LP[:, i]))), nothing, ps, st))
            b = Mycelium.replica(mix, i)
            @test b.logw ≈ r.logw
            @test map(Lenticulum.belief_mean, b.components) ≈ map(Lenticulum.belief_mean, r.components)
            @test map(belief_cov, b.components) ≈ map(belief_cov, r.components)
        end

        # the frozen factor beliefs and the free energies at blocks
        E = first(Mycelium.local_free_energies(fs, msgs, ps, st))
        refE = [first(local_free_energy(f, p, ps, st)) for (f, p) in zip(fs, pts)]
        @test map(_lp114_parts, E) ≈ map(_lp114_parts, refE)
    end

    @testset "the guard compares types first (review of Q39, findings 1 and 2)" begin
        # equal values of two element types are two relations: each replica keeps its own rounding
        f64 = LinearConstraintFactor((x = 1, y = 1), 1; noise = 0.1, output = :y, output_coeff = 3.0I)
        f32 = LinearConstraintFactor((x = 1, y = 1), 1; noise = 0.1, output = :y, output_coeff = 3f0I)
        @test !Lenticulum._same_relations([f64, f32])
        @test Lenticulum._same_relations([f64, LinearConstraintFactor((x = 1, y = 1), 1; noise = 0.1, output = :y, output_coeff = 3.0I)])
        # a host and a device coefficient are told apart without indexing the device one
        JLArrays.allowscalar(false)
        host = SwitchingConstraintFactor((y = 1,), 2, 1; noise = 1f0, output = :y, output_coeff = I)
        dev = SwitchingConstraintFactor((y = 1,), 2, 1; noise = 1f0, output = :y, output_coeff = JLArray(reshape(Float32[2], 1, 1)))
        @test !Lenticulum._same_switching([host, dev])
        dev2 = SwitchingConstraintFactor((y = 1,), 2, 1; noise = 1f0, output = :y, output_coeff = JLArray(reshape(Float32[2], 1, 1)))
        @test Lenticulum._same_switching([dev, dev2])
    end
end

using ForwardDiff: ForwardDiff

# Reflect to the lower tail before subtracting CDFs so the BigFloat oracle does
# not subtract rounded ones even at thousands of standard deviations.
function _lp114_normal_interval(μ, σ, lo, hi)
    a, b = (BigFloat(hi) - μ) / σ, (BigFloat(lo) - μ) / σ
    cdf(x) = Lenticulum.SpecialFunctions.erfc(-x / sqrt(big(2.0))) / 2
    tail(x) = cdf(-x)
    φ(x) = exp(-x^2 / 2) / sqrt(2big(π))
    xφ(x) = isfinite(x) ? x * φ(x) : zero(x)
    Z = b >= 0 ? tail(b) - tail(a) : cdf(a) - cdf(b)
    g = (φ(b) - φ(a)) / Z
    h = (xφ(b) - xφ(a)) / Z - g^2
    lZ = isinf(b) && a > 0 ? log1p(-tail(a)) :
         isinf(a) && b < 0 ? log1p(-cdf(b)) : log(Z)
    return lZ, g, h
end

@testset "LP-114 (Q42): LT-M2 ordinal tails and tilted moments" begin
    setprecision(256) do
        for T in (Float32, Float64)
            tol = T === Float32 ? 1e-4 : 1e-9
            for x in T.((0, 1, 1.99, 2.01, 3.49, 3.51, 4.49, 4.51, 4.9, 5.1, 10, 30, 100, 1e3, 5e3)), sign in (-1, 1),
                (cuts, k, lo, hi) in ((T[0], 1, -Inf, 0), (T[0], 2, 0, Inf),
                                      (T[0, 1], 2, 0, 1), (T[0, 1/1024], 2, 0, 1/1024))
                z = sign*x
                lik = OrdinalProbitLikelihood(cuts)
                ell, g, H = Lenticulum.loglikelihood_derivatives(lik, [k], [z])
                ref = _lp114_normal_interval(BigFloat(z), big(1.0), lo, hi)
                for (value, expected) in zip((ell, only(g), only(H)), ref)
                    @test value isa T
                    @test isapprox(value, T(expected); rtol = tol, atol = eps(zero(T)))
                end
                @test Lenticulum.loglikelihood(lik, [k], [z]) ≈ ell rtol=tol atol=eps(zero(T))
                for scale in (one(T), T(0.001))
                    tilted = Lenticulum._Tilted([z], ones(T, 1, 1), [one(T)])
                    lik_ep = OrdinalProbitLikelihood(cuts; scale)
                    m, S, lZ = Lenticulum._ordinal_moments(lik_ep, tilted, [k])
                    τ = sqrt(1 + BigFloat(scale)^2)
                    lref, gref, href = _lp114_normal_interval(BigFloat(z), τ, lo, hi)
                    @test isapprox(lZ, T(lref); rtol = tol, atol = eps(zero(T)))
                    @test isapprox(only(m), T(gref/τ); rtol = tol, atol = eps(zero(T)))
                    @test only(S) isa T
                    @test 0 < only(S) <= 1
                    @test only(S) ≈ T((BigFloat(scale)^2 + (1+href))/τ^2) rtol=tol
                end
            end
        end
        # In a very wide finite tail the remote endpoint has negligible mass,
        # even when the squared separation of the two tail means overflows.
        for (T, width, tol) in ((Float32, 1f30, 1e-4), (Float64, 1e200, 1e-9))
            z, scale = T(-5000), T(0.001)
            lik = OrdinalProbitLikelihood(T[0, width]; scale)
            tilted = Lenticulum._Tilted([z], ones(T, 1, 1), [one(T)])
            _, S, _ = Lenticulum._ordinal_moments(lik, tilted, [2])
            τ = sqrt(1 + BigFloat(scale)^2)
            _, _, h = _lp114_normal_interval(BigFloat(z), τ, 0, width)
            @test only(S) ≈ T((BigFloat(scale)^2 + (1+h))/τ^2) rtol=tol
        end
        # Each parameter can carry a tangent on its own or together.
        for (dz, ds, dlo, dhi) in ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 1), (1, 1, 1, 1))
            x = 30.0
            gradient_at(t) = only(Lenticulum.loglikelihood_derivatives(
                OrdinalProbitLikelihood(dlo == 0 ? [0.0, 1.0] : [t/4, 1+t/2];
                                        scale = ds == 0 ? 1.0 : 1+t/10),
                [2], [dz == 0 ? x : x+t])[2])
            ref_at(t) = begin
                σ = 1+ds*t/10
                _lp114_normal_interval(big(x)+dz*t, σ, dlo*t/4, 1+dhi*t/2)[2] / σ
            end
            h = big"1e-25"
            @test ForwardDiff.derivative(gradient_at, 0.0) ≈ Float64((ref_at(h)-ref_at(-h))/(2h)) rtol=1e-9
        end
    end
end

@testset "LP-114 (Q42): LT-M2 tangents on every branch" begin
    # local quadrature, central (straddling and one-sided), both tails, both half-infinite categories
    setprecision(256) do
        for (cuts, k, x) in (([0.0, 1.0], 2, 0.5), ([0.0, 4.0], 2, 2.0), ([0.0, 4.0], 2, -2.0), ([0.0, 4.0], 2, 6.0),
                             ([0.0, 4.0], 2, -9.0), ([0.0, 4.0], 2, 13.0), ([0.0], 1, 8.0), ([0.0], 1, -1.0),
                             ([0.0], 2, -8.0), ([0.0], 2, 1.0))
            gradient_at(t) = only(Lenticulum.loglikelihood_derivatives(
                OrdinalProbitLikelihood(cuts .+ t/4; scale = 1+t/10), [k], [x+t])[2])
            ref_at(t) = begin
                lo = k == 1 ? big(-Inf) : cuts[k-1] + t/4
                hi = k > length(cuts) ? big(Inf) : cuts[k] + t/4
                _lp114_normal_interval(big(x)+t, 1+t/10, lo, hi)[2] / (1+t/10)
            end
            h = big"1e-25"
            @test ForwardDiff.derivative(gradient_at, 0.0) ≈ Float64((ref_at(h)-ref_at(-h))/(2h)) rtol=1e-8
        end
    end
end

@testset "LP-114 (Q42): LT-M2 an endpoint that overflows is infinitely far" begin
    # The standardised far endpoint (or the width) overflows; the derivatives are the half-infinite category's.
    for (cuts, scale, k, half, kh, z) in (([0.0, 1e200], 1e-120, 2, [0.0], 2, 0.0), ([-1e200, 0.0], 1e-120, 2, [0.0], 1, 0.0),
                                          (Float32[0, 1f30], 1f-10, 2, Float32[0], 2, 0f0),
                                          (Float32[-1f38, 3f38], 1f0, 2, Float32[-1f38], 2, -1f38),
                                          (Float32[-3f38, 1f38], 1f0, 2, Float32[1f38], 1, 1f38))
        got = Lenticulum.loglikelihood_derivatives(OrdinalProbitLikelihood(cuts; scale), [k], [z])
        ref = Lenticulum.loglikelihood_derivatives(OrdinalProbitLikelihood(half; scale), [kh], [z])
        @test all(isfinite, got[1]) && all(isfinite, got[2])
        @test !isnan(only(got[3]))
        @test got[1] ≈ ref[1] && got[2] ≈ ref[2] && only(got[3]) ≈ only(ref[3])
        @test got[1] ≈ -log(2) rtol=1e-6                 # z sits on the finite endpoint
    end
end

@testset "LP-114 (Q42): LT-M1a iterated nonlinear messages without a cavity" begin
    f = NonlinearFactor(identity, 1 => 1; x0 = [0.0], jacobian = x -> ones(1, 1),
                        method = Linearization(iterations = 2))
    inputs = (y = DiracBelief([1.0]),)
    polarity = LenticulumCore.Polarity(x = Unobserved(), y = Observed())
    lens, _ = LenticulumCore.assemble(f, polarity, (;), (;))
    @testset "graph message" begin
        site, _ = Mycelium.factor_message(f, :x, nothing, inputs, nothing, (;), (;))
        @test belief_mean(site) ≈ [1.0]
        @test belief_cov(site) ≈ fill(0.1, 1, 1)
    end
    @testset "the second iteration linearises at the first site" begin
        # y = x² = 1 from x₀ = 1/2: the first site has mean 5/4, so the second has slope 5/2
        g = NonlinearFactor(x -> x .^ 2, 1 => 1; x0 = [0.5], jacobian = x -> fill(2x[1], 1, 1),
                            method = Linearization(iterations = 2))
        site, _ = Mycelium.factor_message(g, :x, nothing, inputs, nothing, (;), (;))
        @test belief_mean(site) ≈ [1.025]
        @test belief_cov(site) ≈ fill(0.1/2.5^2, 1, 1)
    end
    @testset "inversion" begin
        post, _ = LenticulumCore.invert(lens, nothing, inputs, (;), (;))
        @test belief_mean(post) ≈ [1.0]
        @test belief_cov(post) ≈ fill(0.1, 1, 1)
    end
end

@testset "LP-114 (Q42): LT-M1b iterated nonlinear messages with a flat posterior" begin
    f = NonlinearFactor(x -> [x[1]], 2 => 1; x0 = zeros(2), jacobian = x -> [1.0 0.0],
                        method = Linearization(iterations = 2))
    site, _ = Mycelium.factor_message(f, :x, nothing, (y = DiracBelief([1.0]),),
                                      LenticulumCore.TrivialBelief(), (;), (;))
    m, S, N = Lenticulum._split_moments(site, 2)
    @test m ≈ [1.0, 0.0]
    @test S ≈ [0.1 0; 0 0]
    @test N*N' ≈ [0.0 0; 0 1]
end

struct LP114Quartic <: Lenticulum.AbstractLikelihood end
function Lenticulum.loglikelihood_derivatives(::LP114Quartic, y, z)
    x = only(z)
    c = 1e34
    return x-c*x^4, [1-4c*x^3], fill(-12c*x^2, 1, 1)
end

@testset "LP-114 (Q42): LT-M3a rejected step at the line-search floor" begin
    t = Lenticulum._Tilted([0.0], ones(1, 1), [1.0])
    z, φ, C = Lenticulum._tilted_mode((lik = LP114Quartic(),), t, 0, 1, 1e-10)
    @test only(z) == 0
    @test φ ≈ -log(2π)/2
    @test only(C) == 1
end

struct LP114CountedPoisson <: Lenticulum.AbstractLikelihood
    calls::Base.RefValue{Int}
end
function Lenticulum.loglikelihood_derivatives(lik::LP114CountedPoisson, y, z)
    lik.calls[] += 1
    return Lenticulum.loglikelihood_derivatives(PoissonLikelihood(), y, z)
end

@testset "LP-114 (Q42): LT-M3b Float32 Newton stagnation" begin
    t = Lenticulum._Tilted([-3f0], ones(Float32, 1, 1), [0.1f0])
    lik = LP114CountedPoisson(Ref(0))
    z, _, C = Lenticulum._tilted_mode((; lik), t, [0f0], 100, 1e-10)
    # Strictly decreasing analytic score, with a unique root.
    lo, hi = -1.0, 0.0
    for _ in 1:56
        m = (lo + hi)/2
        if -exp(-3 + m) - m/Float64(0.1f0) > 0
            lo = m
        else
            hi = m
        end
    end
    root = (lo + hi)/2
    @test only(z) ≈ root rtol=2eps(Float32)
    @test only(C) ≈ exp(-3 + root) + inv(Float64(0.1f0)) rtol=2eps(Float32)
    @test lik.calls[] < 16
end

struct LP114Quadratic <: Lenticulum.AbstractLikelihood end
Lenticulum.loglikelihood(::LP114Quadratic, y, z) = one(eltype(z)) - sum(abs2, z)/2
Lenticulum.loglikelihood(::LP114Quadratic, y::AbstractVector, z) = only(y) - sum(abs2, z)/2

struct LP114MixedLikelihood <: Lenticulum.AbstractLikelihood end
function Lenticulum.loglikelihood(::LP114MixedLikelihood, y, z)
    x, u, v = z
    return x^2*u + 3x*v - u*v^2 + v^3
end

@testset "LP-114 (Q42): LT-M4a working-type finite differences" begin
    for x in (0.5f0, 0.002f0)
        ℓ, g, H = Lenticulum.loglikelihood_derivatives(LP114Quadratic(), 0, [x])
        @test ℓ ≈ 1-x^2/2
        @test only(g) ≈ -x atol=2f-5
        @test only(H) ≈ -1 atol=2f-2
        @test all(==(Float32), (typeof(ℓ), eltype(g), eltype(H)))
    end
    for T in (Float32, Float64)
        x, u, v = z = T[0.5, 0.25, -0.5]
        ℓ, g, H = Lenticulum.loglikelihood_derivatives(LP114MixedLikelihood(), 0, z)
        @test ℓ == x^2*u + 3x*v - u*v^2 + v^3
        @test g ≈ [2x*u+3v, x^2-v^2, 3x-2u*v+3v^2] atol=(T === Float32 ? 3e-4 : 5e-9)
        @test H ≈ [2u 2x 3; 2x 0 -2v; 3 -2v -2u+6v] atol=(T === Float32 ? 2e-2 : 2e-7)
        @test issymmetric(H)
    end
    hessian_at(x) = Lenticulum.loglikelihood_derivatives(LP114MixedLikelihood(), 0, [x, 0.25, -0.5])[3][1, 2]
    @test ForwardDiff.derivative(hessian_at, 0.5) ≈ 2 rtol=2e-7
end

@testset "LP-114 (Q42): LT-M4b device finite differences" begin
    JLArrays.allowscalar(false)
    ℓ, g, H = Lenticulum.loglikelihood_derivatives(LP114Quadratic(), JLArrays.JLArray([1f0]), JLArrays.JLArray([0.5f0]))
    @test g isa JLArrays.JLArray{Float32}
    @test H isa JLArrays.JLArray{Float32}
    @test ℓ == 0.875f0
    @test Array(g) ≈ [-0.5f0] atol=2f-5
    @test Array(H) ≈ fill(-1f0, 1, 1) atol=2f-2
end

@testset "LP-114 (Q42): LT-M8b projected precision rejects negative directions" begin
    function projected(λ)
        b = Lenticulum.GaussianBelief([0.0, 2.0], [λ 0; 0 2], true)
        return Lenticulum._projected_moments(b, [0.0 1.0], :A)
    end
    @test_throws ArgumentError("the belief on :A has indefinite precision") projected(-1.0)
    m, S = projected(-eps(Float64)/4)
    @test m ≈ [1.0]
    @test S ≈ fill(0.5, 1, 1)
end

@testset "LP-114 (Q42): LT-M13 singleton switch overlap" begin
    builder = Mycelium.GraphBuilder()
    for name in (:u, :k, :y)
        Mycelium.variable!(builder, name, 1)
    end
    sw = SwitchingConstraintFactor((u = 1,), 1, 1; output = :u)
    sumf = LinearConstraintFactor((u = 1, y = 1), 1; output = :y)
    Mycelium.factor!(builder, :sw, sw)
    Mycelium.factor!(builder, :sum, sumf)
    for (f, ch) in ((:sw, :u), (:sw, :k), (:sum, :u), (:sum, :y))
        Mycelium.connect!(builder, f, ch, ch)
    end
    g = Mycelium.build(builder)
    ps = (sw = (b = ones(1, 1), logw = [0.0], A = (;)),
          sum = (A = (u = ones(1, 1),), b = [0.0]))
    @test switch_overlaps(g, ps, :sum, [:sw]) == ones(1, 1)
end

@testset "LP-114 (Q42): LT-L3 Gaussian normalisers without covariance scaling" begin
    q = floatmax(Float64)/4
    expected = Float64((log(BigFloat(q)) + log(2big(π)))/2)
    point = DiracBelief([0.0])
    blocks = (x = Mycelium.PointBlock(zeros(1, 2)), y = Mycelium.PointBlock(zeros(1, 2)))
    a = ones(1, 1)
    g = GaussianFactor(1 => 1; noise = q)
    lin = LinearConstraintFactor((x = 1, y = 1), 1; noise = q)
    hard = HardConstraintFactor((x = 1, y = 1), 1; noise = q)
    for (f, msgs, ps) in ((GaussianPrior(:x, [0.0], fill(q, 1, 1)), (x = point,), (;)),
                          (g, (x = point, y = point), (A = a, b = [0.0])),
                          (lin, (x = point, y = point), (A = (x = a, y = -a), c = [0.0])),
                          (hard, (x = point, y = point), (A = (x = a, y = -a), c = [0.0])))
        @testset "$(nameof(typeof(f)))" begin
            E = first(Mycelium.local_free_energy(f, msgs, ps, (;)))
            @test E[:complexity] ≈ expected rtol=2eps(Float64)
            if f isa Union{GaussianPrior,LinearConstraintFactor}
                b = Mycelium.factor_belief(f, msgs, ps, (;))
                @test first(Mycelium.belief_free_energy(f, b, ps, (;)))[:complexity] ≈ expected rtol=2eps(Float64)
                inputs = f isa GaussianPrior ? (x = blocks.x,) : blocks
                bs = Mycelium.factor_beliefs([f, f], inputs, ps, (;))
                Es = first(Mycelium.belief_free_energies([f, f], bs, ps, (;)))
                @test [e[:complexity] for e in Es] ≈ fill(expected, 2) rtol=2eps(Float64)
            end
        end
    end
end

@testset "LP-114 (Q42): LT-L4 asymmetric M-step blocks" begin
    JLArrays.allowscalar(false)
    W = [7.0 8.0 2.0]
    learn = [true, true, false]
    for (S, expected) in (([2.0 1 1; 0 3 1; 2 4 1], [-0.8 -2.4 2.0]),
                          ([1.0 1 1; 0 1 1; 2 2 1], [-2.5 -1.5 2.0]))
        # In the singular case the solution is [-2,-2] in the supported
        # direction plus the old [-0.5,0.5] in the null direction.
        @test Lenticulum._solve_blocks!(copy(W), S, learn, :x) ≈ expected
        fitted = Lenticulum._solve_blocks!(JLArrays.JLArray(W), JLArrays.JLArray(S), learn, :x)
        @test fitted isa JLArrays.JLArray
        @test Array(fitted) ≈ expected
    end
end

@testset "LP-114 (Q42): LT-L5 symmetric differentiated flat precision" begin
    dual = ForwardDiff.Dual
    partial(x) = ForwardDiff.partials(x, 1)
    basis = [1.0 0; 0 0]
    skew = [0.0 1; -1 0]
    symmetric = [0.0 1; 1 0]
    η = dual.(zeros(2), 0.0)
    for (primal, tangent, derivative) in ((basis, skew, zeros(2, 2)),
                                           (basis, symmetric, symmetric),
                                           (basis + skew, skew, zeros(2, 2)))
        @testset "value skew = $(primal != basis), tangent symmetric = $(issymmetric(tangent))" begin
            _, S, N = Lenticulum._moving_flat_split(η, dual.(primal, tangent))
            @test ForwardDiff.value.(S) ≈ basis
            @test partial.(S) ≈ derivative
            @test partial.(N*N') ≈ -derivative
        end
    end
end

using Zygote: Zygote

@testset "LP-114 (Q42): LT-M6a device packed precision pullback" begin
    JLArrays.allowscalar(false)
    j = JLArrays.JLArray
    Q = j(Matrix{Float64}(I, 2, 2))
    cfg = Lenticulum.NoiseLearning(false, Lenticulum.WishartPrecisionPrior(4, Matrix{Float64}(I, 2, 2)), 1e-6)
    precision(d, l) = first(Lenticulum._noise_metrics(cfg, Q, (noise = (log_diagonal = d, lower = l),)))
    for (place_d, place_l) in ((j, j), (j, identity), (identity, j))
        d, lower = place_d(zeros(2)), place_l([0.25])
        result, pullback = Zygote.pullback(precision, d, lower)
        @test result isa j
        @test Array(result) ≈ [1.0 0.25; 0.25 1.0625]
        ∂d, ∂lower = pullback(j(ones(2, 2)))
        @test ∂d isa typeof(d)
        @test ∂lower isa typeof(lower)
        @test Array(∂d) ≈ [2.5, 2.0]
        @test Array(∂lower) ≈ [2.5]
    end
end

@testset "LP-114 (Q42): LT-M6b device log-normal prior constants" begin
    JLArrays.allowscalar(false)
    p = Lenticulum.LogNormalVariancePrior([0.2, 0.3], [1.0, 1.0])
    P = Diagonal(JLArrays.JLArray([2.0, 3.0]))
    v = -log.([2.0, 3.0])
    expected = sum(v + (v - [0.2, 0.3]).^2/2) + log(2π)
    @test Lenticulum._noise_penalty(p, P, 0.0) ≈ expected
end

@testset "LP-114 (Q42): LT-M6c device clipping pullback" begin
    JLArrays.allowscalar(false)
    j = JLArrays.JLArray
    ext = Base.get_extension(Lenticulum, :LenticulumChainRulesCoreExt)
    P = j([2.0 0; 0 0.5])
    result, pullback = ext.ChainRulesCore.rrule(Lenticulum._clip_precision, P, 1.0)
    @test result isa j
    @test Array(result) ≈ [1.0 0; 0 0.5]
    seed = j(ones(2, 2))
    tangent = pullback(seed)[2]
    @test tangent isa j
    @test Array(tangent) ≈ [0.0 2/3; 0 1]
    below, unclipped = ext.ChainRulesCore.rrule(Lenticulum._clip_precision, P, 3.0)   # nothing is clipped
    @test below === P
    @test unclipped(seed)[2] isa j && Array(unclipped(seed)[2]) == ones(2, 2)
end

@testset "LP-114 (Q42): LT-M6d device dual clipping and flat split" begin
    JLArrays.allowscalar(false)
    j = JLArrays.JLArray
    dual = ForwardDiff.Dual
    partial(x) = ForwardDiff.partials(x, 1)
    @testset "clipping" begin
        P = j(dual.([2.0 0; 0 0.5], [1.0 0; 0 1]))
        clipped = Lenticulum._clip_precision(P, 1.0)
        @test clipped isa j
        @test ForwardDiff.value.(Array(clipped)) ≈ [1.0 0; 0 0.5]
        @test partial.(Array(clipped)) ≈ [0.0 0; 0 1]
    end
    @testset "flat split" begin
        η = j(dual.([0.0, 0.0], 0.0))
        Λ = j(dual.([1.0 0; 0 0], [1.0 0; 0 0]))
        m, S, N = Lenticulum._moving_flat_split(η, Λ)
        @test all(x -> x isa j, (m, S, N))
        @test ForwardDiff.value.(Array(S)) ≈ [1.0 0; 0 0]
        @test partial.(Array(S)) ≈ [-1.0 0; 0 0]
        @test partial.(Array(N)) ≈ zeros(2, 1)
    end
end

@testset "LP-114 (Q42): LT-M7a device sample moments" begin
    JLArrays.allowscalar(false)
    j = JLArrays.JLArray
    X = [-1.0 1 0; 0 0 2]
    for (samples, weights) in ((j(X), nothing), (X, j(ones(3))))
        @testset "device samples = $(samples isa j)" begin
            b = moment_match(LenticulumCore.SampleBelief(samples, weights))
            @test b.Λ isa j
            @test Array(belief_mean(b)) ≈ [0, 2/3]
            @test Array(belief_cov(b)) ≈ [2/3 0; 0 8/9]
        end
    end
end

@testset "LP-114 (Q42): LT-M7b device mixture moments" begin
    JLArrays.allowscalar(false)
    j = JLArrays.JLArray
    a, b = Gaussian([-1.0], ones(1, 1)), Gaussian(j([1.0]), j(ones(1, 1)))
    for components in ([a, b], [LenticulumCore.extended(a), LenticulumCore.extended(b)])
        @testset "$(eltype(components))" begin
            q = moment_match(LenticulumCore.MixtureBelief(components))
            @test belief_mean(q) isa j
            @test belief_cov(q) isa j
            @test Array(belief_mean(q)) ≈ [0.0]
            @test Array(belief_cov(q)) ≈ fill(2.0, 1, 1)
        end
    end
end

@testset "LP-114 (Q42): LT-M8a exposed energy working type and placement" begin
    JLArrays.allowscalar(false)
    f = GaussianFactor(1 => 1)
    ps = (A = fill(2f0, 1, 1), b = [1f0])
    for place in (identity, JLArrays.JLArray)
        @testset "placement $place" begin
            points = (x = DiracBelief(place([1f0])), y = DiracBelief(place([4f0])))
            e = first(Mycelium.parameter_free_energy(f, points, ps, (;)))
            @test e[:fit] isa Float32
            @test e[:complexity] isa Float32
            @test e[:fit] ≈ 5f0
            @test e[:complexity] ≈ log(2π*0.1)/2
            uncertain = merge(points, (b = Gaussian([1f0], fill(0.2f0, 1, 1)),))
            e = first(Mycelium.parameter_free_energy(f, uncertain, (A = ps.A,), (;)))
            @test e[:fit] isa Float32
            @test e[:fit] ≈ 8/9
            @test e[:negentropy] ≈ -log(2π*exp(1)/15)/2
        end
    end
end

@testset "LP-114 (Q42): LT-M8c device projected moments" begin
    JLArrays.allowscalar(false)
    j = JLArrays.JLArray
    for (place_bel, place_C) in ((j, identity), (identity, j), (j, j))
        @testset "belief $place_bel and coefficient $place_C" begin
            b = Lenticulum.GaussianBelief(place_bel([0.0, 2.0]), place_bel([0.0 0; 0 2]), true)
            m, S = Lenticulum._projected_moments(b, place_C([0.0 1.0]), :b)
            @test m isa j
            @test S isa j
            @test Array(m) ≈ [1.0]
            @test Array(S) ≈ fill(0.5, 1, 1)
        end
    end
end

@testset "LP-114 (Q42): LT-M9a Float32 hard Gaussian prior energy" begin
    f = GaussianPrior(:x, [0.0, 0.0], Matrix(2.0I, 2, 2))
    b = LenticulumCore.ExtendedGaussian(Float32[1, 0], Float32[0 0; 0 1])
    e = first(Mycelium.local_free_energy(f, (x = b,), (;), (;)))
    @test all(v -> v isa Float32, values(e.parts))
    @test e[:fit] ≈ 5/12
    @test e[:complexity] ≈ log(4π)
    @test e[:negentropy] ≈ -log(2π*exp(1)*2/3)/2
end

@testset "LP-114 (Q42): LT-M9b Gaussian gradient messages with mixed placement" begin
    JLArrays.allowscalar(false)
    j = JLArrays.JLArray
    f = GaussianFactor(2 => 2)
    for (place_msg, place_par) in ((j, identity), (identity, j)), target in (:y, :x)
        @testset "target $target, beliefs $place_msg" begin
            ps = (A = place_par(Matrix{Float32}(I, 2, 2)), b = place_par(Float32[1, 1]))
            in_channel = target === :y ? :x : :y
            input = NamedTuple{(in_channel,)}((DiracBelief(place_msg(Float32[1, 2])),))
            msg, _ = MyceliumLearning._gradient_message(nothing, f, target, nothing, input, nothing, ps, (;))
            @test msg.η isa j
            @test msg.Λ isa j
            @test Array(belief_mean(msg)) ≈ (target === :y ? Float32[2, 3] : Float32[0, 1])
            @test Array(belief_cov(msg)) ≈ Matrix(0.1f0I, 2, 2)
        end
    end
end

@testset "LP-114 (Q42): LT-M9c frozen Gaussian points and hard beliefs with mixed placement" begin
    JLArrays.allowscalar(false)
    j = JLArrays.JLArray
    f = GaussianFactor(2 => 2)
    for x in (DiracBelief(Float32[1, 2]),
              LenticulumCore.ExtendedGaussian(Float32[1, 2], zeros(Float32, 2, 2)))
        @testset "$(nameof(typeof(x)))" begin
            ps = (A = j(Matrix{Float32}(I, 2, 2)), b = j(zeros(Float32, 2)))
            msgs = (; x, y = DiracBelief(j(Float32[3, 4])))
            frozen = Mycelium.factor_belief(f, msgs, ps, (;))
            @test isempty(frozen.free)
            @test size(frozen.Σ) == (0, 0)
            @test all(x -> x isa j, values(Dict(frozen.points)))
            @test Array(Dict(frozen.points)[:x]) == Float32[1, 2]
            @test Array(Dict(frozen.points)[:y]) == Float32[3, 4]
        end
    end
end

@testset "LP-114 (Q42): LT-M11a mixed placement and flat input in linear blocks" begin
    JLArrays.allowscalar(false)
    j = JLArrays.JLArray
    f = LinearConstraintFactor((x = 1, a = 1, y = 1), 2; noise = 0.1)
    for (place_params, place_points) in ((j, j), (identity, j), (j, identity))
        @testset "coefficients $place_params, points $place_points" begin
            ps = (A = (x = place_params([1.0; 0.0;;]), a = place_params([0.0; 1.0;;]),
                       y = place_params([0.0; 1.0;;])), c = place_params(zeros(2)))
            msgs = (x = Mycelium.TrivialBlock(2), a = Mycelium.PointBlock(place_points([2.0 3.0])))
            b = first(Mycelium.factor_messages([f, f], :y, nothing, msgs, fill(nothing, 2), ps, (;)))
            @test b.η isa j
            for i in 1:2
                msg = Mycelium.replica(b, i)
                @test Array(belief_mean(msg)) ≈ [-1.0-i]
                @test Array(belief_cov(msg)) ≈ fill(0.1, 1, 1)
            end
        end
    end
end

@testset "LP-114 (Q42): LT-M11b mixed placement in hard constraint blocks" begin
    JLArrays.allowscalar(false)
    j = JLArrays.JLArray
    f = HardConstraintFactor((x = 1, a = 1, y = 1), 2)
    ps = (A = (x = [1.0; 0.0;;], a = [0.0; 1.0;;], y = [0.0; 1.0;;]), c = zeros(2))
    msgs = (x = Mycelium.TrivialBlock(2), a = Mycelium.PointBlock(j([2.0 3.0])))
    b = first(Mycelium.factor_messages([f, f], :y, nothing, msgs, fill(nothing, 2), ps, (;)))
    for i in 1:2
        replica = Mycelium.replica(b, i)
        μ, S = belief_mean(replica), belief_cov(replica)
        @test μ isa j
        @test Array(μ) ≈ [-1.0-i]
        @test Array(S) == zeros(1, 1)
    end
end

@testset "LP-114 (Q42): LT-M11e scale-shift messages with mixed placement" begin
    JLArrays.allowscalar(false)
    j = JLArrays.JLArray
    f = ScaleShiftFactor(:x, :z, 2)
    for (place_params, place_point) in ((identity, j), (j, identity))
        @testset "parameters $place_params" begin
            ps = (b = place_params(Float32[1, 1]), logs = place_params(Float32[0, 0]))
            inp = (z = DiracBelief(place_point(Float32[2, 3])),)
            belief = first(Mycelium.factor_message(f, :x, nothing, inp, nothing, ps, (;)))
            @test belief_mean(belief) isa j{Float32}
            @test Array(belief_mean(belief)) == Float32[3, 4]
            @test Array(belief_cov(belief)) == zeros(Float32, 2, 2)
        end
    end
end

@testset "LP-114 (Q42): LT-M11f typed scale-shift hard covariance stays on device" begin
    JLArrays.allowscalar(false)
    j = JLArrays.JLArray
    f = JLArrays.Adapt.adapt(j, ScaleShiftFactor(:x, :z, 2))
    hard = Lenticulum._scale_shift_hard(f, Float32)
    @test hard.Q isa j{Float32}
    @test Array(hard.Q) == zeros(Float32, 2, 2)
end

@testset "LP-114 (Q42): LT-M11g nonlinear likelihood with device observation" begin
    JLArrays.allowscalar(false)
    j = JLArrays.JLArray
    f = NonlinearFactor(identity, 2 => 2; x0 = zeros(2), jacobian = x -> Matrix{Float64}(I, 2, 2))
    input = (y = DiracBelief(j([2.0, 3.0])),)
    msg = first(Mycelium.factor_message(f, :x, nothing, input, nothing, (;), (;)))
    @test msg.η isa j
    @test Array(belief_mean(msg)) ≈ [2.0, 3.0]
    @test Array(belief_cov(msg)) ≈ Matrix(0.1I, 2, 2)
end

@testset "LP-114 (Q42): LT-M11h Gaussian composition with device input" begin
    JLArrays.allowscalar(false)
    j = JLArrays.JLArray
    f = LenticulumCore.compose(GaussianFactor(2 => 2; channels = (:x, :h)),
                               GaussianFactor(2 => 2; channels = (:h, :y)))
    p = (A = Matrix{Float32}(I, 2, 2), b = zeros(Float32, 2))
    ps = (first = p, second = p)
    x = DiracBelief(j(Float32[2, 3]))
    for (name, predictive) in ((:gradient, () -> first(MyceliumLearning._gradient_message(
                                   nothing, f, :y, nothing, (; x), nothing, ps, (;)))),
                               (:pushforward, () -> first(LenticulumCore.pushforward(f, x, ps, (;)))))
        @testset "$name" begin
            msg = predictive()
            @test msg.η isa j{Float32}
            @test Array(belief_mean(msg)) ≈ Float32[2, 3]
            @test Array(belief_cov(msg)) ≈ Matrix(0.2f0I, 2, 2)
        end
    end
end

@testset "LP-114 (Q42): LT-M11i switching block with mixed placement" begin
    JLArrays.allowscalar(false)
    j = JLArrays.JLArray
    f = SwitchingConstraintFactor((x = 1, a = 1), 2, 2; noise = 0.1)
    ps = (A = (x = [1.0; 0.0;;], a = [0.0; 1.0;;]), b = [0.0 0; 0 2], logw = zeros(2))
    msgs = (x = Mycelium.TrivialBlock(2), a = Mycelium.PointBlock(j([2.0 3.0])))
    b = first(Mycelium.factor_messages([f, f], :k, nothing, msgs, fill(nothing, 2), ps, (;)))
    @test b.logp isa j
    scores = Array(b.logp)
    @test vec(scores[1, :] - scores[2, :]) ≈ [-20.0, -40.0]
    @test vec(sum(exp.(scores); dims = 1)) ≈ ones(2)
end

@testset "LP-114 (Q42): LT-M12 noise M-step floor uses the working type" begin
    JLArrays.allowscalar(false)
    for place in (identity, JLArrays.JLArray), mode in (:diagonal, true)
        @testset "placement $place, noise mode $mode" begin
            f = GaussianFactor(2 => 2; learn_noise = mode, eigenvalue_floor = 1e-6)
            Q = place(Float32[2e-7 0; 0 3])
            p = Lenticulum._noise_from_cov(f.noise_learning, Q).noise
            @test all(v -> eltype(v) == Float32, values(p))
            if mode === :diagonal
                @test Array(p.log_precision) ≈ -log.(Float32[1e-6, 3])
            else
                @test Array(p.log_diagonal) ≈ -log.(Float32[1e-6, 3])/2
                @test Array(p.lower) ≈ [0f0]
            end
        end
    end
    f = GaussianFactor(1 => 1; learn_noise = :diagonal, eigenvalue_floor = 1e-6)
    d = ForwardDiff.derivative(2f0) do x
        only(Lenticulum._noise_from_cov(f.noise_learning, fill(x, 1, 1)).noise.log_precision)
    end
    @test d === -0.5f0
end

@testset "LP-114 (Q42): LT-M16a typed RegimeFactor initializers" begin
    f = RegimeFactor((x = 2,), 2, 2; noise = 0.1f0, learn_noise = true)
    p = LuxCore.initialparameters(Xoshiro(1), f)
    @test all(v -> eltype(v) == Float32, (p.A.x, p.b, p.logw, p.L))
    custom = RegimeFactor((x = 2,), 2, 2; noise = 0.1f0,
                          init_coeff = (_, m, n) -> fill(1.5, m, n),
                          init_offsets = (_, m, k) -> fill(2.5, m, k))
    q = LuxCore.initialparameters(Xoshiro(1), custom)
    @test q.A.x isa Array{Float64,3}
    @test q.A.x == fill(1.5, 2, 2, 2)
    @test q.b isa Matrix{Float64}
    @test q.b == fill(2.5, 2, 2)
end

@testset "LP-114 (Q42): LT-M16b device RegimeFactor noise initialization" begin
    JLArrays.allowscalar(false)
    Q = Float32[0.3 0.1; 0.1 0.4]
    f = RegimeFactor((x = 2,), 2, 2; noise = JLArrays.JLArray(Q), learn_noise = true)
    p = LuxCore.initialparameters(Xoshiro(1), f)
    @test f.Q isa JLArrays.JLArray{Float32,3}
    @test all(v -> v isa Array{Float32}, (p.A.x, p.b, p.logw, p.L))
    for k in 1:2
        L = p.L[:, :, k]
        C = tril(L, -1) + Diagonal(exp.(diag(L)))
        @test C*C' ≈ Q
    end
end

@testset "LP-114 (Q42): LT-M14 all-flat mixtures convert to a flat extended belief" begin
    JLArrays.allowscalar(false)
    j = JLArrays.JLArray
    for place in (identity, j)
        a = Lenticulum.GaussianBelief(place(zeros(Float32, 2)), place(zeros(Float32, 2, 2)))
        flat = LenticulumCore.ExtendedGaussian(place(zeros(Float32, 2)), place(zeros(Float32, 2, 2)),
                                               place(Matrix{Float32}(I, 2, 2)))
        for b in (a, flat)
            @testset "placement $place, component $(nameof(typeof(b)))" begin
                mixture = LenticulumCore.MixtureBelief([b, b])
                result = Lenticulum._as_extended(mixture, 2, Float32)
                @test result isa LenticulumCore.ExtendedGaussian
                @test result.μ isa typeof(place(zeros(Float32, 2)))
                @test Array(result.D*result.D') ≈ Matrix{Float32}(I, 2, 2)
                @test_throws ArgumentError belief_mean(result)
            end
        end
    end
end

@testset "LP-114 (Q42): LT-M15 split type selection reads belief storage" begin
    f = SplitFactor(:z, (x = 1:2, y = 1:2))
    b = Lenticulum.GaussianBelief(Float32[1, 0], Float32[0 0; 0 1], true)
    # This linear site has no extended moments. Its storage still determines the
    # scalar type. The actual conversion will continue to reject the site.
    get_b(n) = n === :x ? b : (n === :y ? DiracBelief([1, 2]) : nothing)
    @test Lenticulum._split_eltype(f, get_b, :y) === Float32
    @test Lenticulum._split_eltype(f, get_b, :x) === Float64
    @test Lenticulum._split_eltype(f, get_b, nothing) === Float64
    @test Lenticulum._split_eltype(f, _ -> nothing, nothing) === Float64
    @test_throws ArgumentError Lenticulum._as_extended(b, 2, Float32)
end

@testset "LP-114 (Q42): LT-M17a Unscented validates alpha at construction" begin
    for α in (0.0, -0.0, Inf, -Inf, NaN)
        @test_throws ArgumentError Unscented(; α)
    end
    @test Unscented(α = -1).α == -1
end

@testset "LP-114 (Q42): LT-M17b Unscented sigma-point spread" begin
    for κ in (-1.0, -2.0)
        @test_throws r"n = 1.*κ = " NonlinearFactor(identity, 1 => 1; method = Unscented(; κ))
    end
    for α in (2.0^-14, -2.0^-14, -1.0)
        @testset "alpha $α" begin
            f = NonlinearFactor(identity, 1 => 1; method = Unscented(; α))
            A, b, Ω = Lenticulum.linearize(f, [0f0], ones(Float32, 1, 1))
            @test A ≈ ones(Float32, 1, 1)
            @test b ≈ [0f0] atol=eps(Float32)
            @test Ω ≈ zeros(Float32, 1, 1) atol=eps(Float32)
        end
    end
end

@testset "LP-114 (Q42): LT-L2 fixed GaussianPrior checks covariance dimensions" begin
    μ = Float32[0, 0]
    for mode in (false, true)
        @test_throws DimensionMismatch GaussianPrior(:x, μ, ones(Float32, 1, 1); learn_noise = mode)
    end
    p = GaussianPrior(:x, μ, Diagonal(Float32[2, 3]))
    msg, _ = Mycelium.factor_message(p, :x, nothing, (;), nothing, (;), (;))
    @test belief_mean(msg) == μ
    @test belief_cov(msg) ≈ Float32[2 0; 0 3]
    scalar = GaussianPrior(:x, 0f0, 2f0)
    msg, _ = Mycelium.factor_message(scalar, :x, nothing, (;), nothing, (;), (;))
    @test belief_cov(msg) ≈ fill(2f0, 1, 1)
end

@testset "LP-114 (Q42): LT-L1b rank memo uses isequal" begin
    A = [NaN 1.0] # wide, so the structural rank test does not send NaN to the SVD
    @test Lenticulum._rank_deficient(A)
    id = objectid(A)
    snap = Lenticulum._RANK_MEMO[id][2]
    @test Lenticulum._rank_deficient(A)
    @test Lenticulum._RANK_MEMO[id][2] === snap
    A[2] = 2.0
    @test Lenticulum._rank_deficient(A)
    @test Lenticulum._RANK_MEMO[id][2] !== snap
end

@testset "LP-114 (Q42): LT-L1c nonlinear backward site leaves fresh Jacobians out of the memo" begin
    captured = Ref{Matrix{Float64}}()
    function jacobian(x)
        captured[] = ones(1, 1)
        return captured[]
    end
    f = NonlinearFactor(identity, 1 => 1; jacobian, x0 = [0.0])
    msg = first(Mycelium.factor_message(f, :x, nothing, (y = DiracBelief([2.0]),), nothing, (;), (;)))
    @test belief_mean(msg) ≈ [2.0]
    @test belief_cov(msg) ≈ fill(0.1, 1, 1)
    A = captured[]
    entry = get(Lenticulum._RANK_MEMO, objectid(A), nothing)
    @test entry === nothing || entry[1].value !== A
end

struct LP114CountedCoefficients{P}
    params::P
    reads::Base.RefValue{Int}
end
function Base.getproperty(p::LP114CountedCoefficients, name::Symbol)
    name === :A && (getfield(p, :reads)[] += 1)
    return getproperty(getfield(p, :params), name)
end

@testset "LP-114 (Q42): LT-L7 one coefficient merge per residual" begin
    x, y = [2.0], [3.0]
    A = (x = fill(2.0, 1, 1),)
    reads = Ref(0)
    linear = LinearConstraintFactor((x = 1, y = 1), 1; output = :y)
    linear_ps = LP114CountedCoefficients((; A, c = [1.0]), reads)
    @test Lenticulum.residual(linear, (; x, y), linear_ps) == [6.0]
    @test reads[] == 1
    reads[] = 0
    switching = SwitchingConstraintFactor((x = 1, y = 1), 2, 1; output = :y)
    switching_ps = LP114CountedCoefficients((; A, b = [0.0 1.0]), reads)
    @test Lenticulum.residual(switching, (; x, y, k = [2.0]), switching_ps) == [6.0]
    @test reads[] == 1
end

using ForwardDiff: ForwardDiff

function _q47_compare(actual, expected)
    @test typeof(actual) === typeof(expected)
    typeof(actual) === typeof(expected) || return
    for name in fieldnames(typeof(expected))
        a, b = getfield(actual, name), getfield(expected, name)
        if name === :components
            @test length(a) == length(b)
            foreach(_q47_compare, a, b)
        elseif b isa AbstractArray
            if name === :D
                @test Array(a * a') ≈ Array(b * b')
            else
                @test Array(a) ≈ Array(b)
                if eltype(b) <: ForwardDiff.Dual
                    @test map(x -> first(ForwardDiff.partials(x)), a) ≈
                          map(x -> first(ForwardDiff.partials(x)), b)
                end
            end
        else
            @test a == b
        end
    end
end

function _q47_oracle(fs, target, inputs, ps)
    priors = fill(nothing, length(fs))
    out, _ = factor_messages(fs, target, nothing, inputs, priors, ps, (;))
    for i in eachindex(fs)
        col = map(b -> b === nothing ? nothing : Mycelium.replica(b, i), inputs)
        ref, _ = factor_message(fs[i], target, nothing, col, priors[i], ps, (;))
        _q47_compare(Mycelium.replica(out, i), ref)
    end
end

@testset "LP-114 (Q47): linear constraint blocks and absent channels" begin
    rng = Xoshiro(47)
    JLArrays.allowscalar(false)
    @testset "rank-deficient $T $place, $(m)×$d" for T in (Float32, Float64),
            place in (identity, JLArrays.JLArray), (m, d) in ((2, 3), (3, 3), (4, 3))
        # Two independent residual directions and a dependent target column.
        W = randn(rng, T, m, 2)
        X = hcat(W, W[:, 1] + W[:, 2])
        Y = randn(rng, T, m, 1)
        f = LinearConstraintFactor((x = d, y = 1), m; noise = place(Matrix{T}(I, m, m)))
        fs = fill(f, 3)
        c = randn(rng, T, m)
        ps = (A = (x = place(X), y = place(Y)), c = place(c))
        η = randn(rng, T, 1, 3)
        for y in (PointBlock(place(η)), GaussianBlock(place(η), place(fill(T(2), 1, 1)), falses(3)),
                  GaussianBlock(place(η), [place(fill(T(i), 1, 1)) for i in 1:3], falses(3)),
                  TrivialBlock(3), nothing)
            _q47_oracle(fs, :x, (; y), ps)
        end
        if place === identity
            dual = (A = (x = ForwardDiff.Dual.(X, X), y = Y), c = c)
            for y in (PointBlock(η), GaussianBlock(η, [fill(T(i), 1, 1) for i in 1:3], falses(3)), nothing)
                _q47_oracle(fs, :x, (; y), dual)
            end
        end
    end

    @testset "explicit nothing through fallback and shared paths" begin
        m = 2
        A = (x = reshape([1.0, 0.0], m, 1), y = reshape([0.0, 1.0], m, 1))
        ps = (; A, c = randn(rng, m))
        dims = (x = 1, y = 1)
        linear = [LinearConstraintFactor(dims, m; noise = Float64(i)) for i in 1:2]
        hard = [HardConstraintFactor(dims, m; noise = Float64(i)) for i in 1:2]
        switch = [SwitchingConstraintFactor(dims, 2, m; noise = Float64(i)) for i in 1:2]
        params = (; A, b = randn(rng, m, 2), logw = randn(rng, 2))
        points = PointBlock(randn(rng, 1, 2))
        vector = Mycelium.VectorBlock(Any[Mycelium.replica(points, i) for i in 1:2])
        @testset "linear $inputs" for inputs in ((; y = nothing), (;), (; y = TrivialBlock(2)))
            _q47_oracle(linear, :x, inputs, ps)
        end
        @testset "hard $inputs" for inputs in ((; y = nothing), (;), (; y = TrivialBlock(2)))
            _q47_oracle(hard, :x, inputs, ps)
            _q47_oracle(fill(first(hard), 2), :x, inputs, ps)
        end
        @testset "switching $target $tied" for target in (:x, first(switch).switch), tied in (false, true)
            fs = tied ? fill(first(switch), 2) : switch
            for y in (points, vector), absent in (nothing, TrivialBlock(2))
                inputs = target === :x ? (; y, first(switch).switch => absent) : (; x = absent, y)
                _q47_oracle(fs, target, inputs, params)
                absent_key = target === :x ? first(switch).switch : :x
                _q47_oracle(fs, target, Base.structdiff(inputs, NamedTuple{(absent_key,)}((absent,))), params)
            end
        end
    end

    @testset "Zygote through shared rank-deficient linear blocks (review of Q47, finding 1)" begin
        f = LinearConstraintFactor((x = 3, y = 1), 2; noise = 1.0)
        fs = fill(f, 3)
        X = [1.0 0.0 1.0; 0.0 1.0 1.0]
        Y = reshape([0.5, -0.3], 2, 1)
        c0 = [0.2, -0.4]
        η = randn(rng, 1, 3)
        priors = fill(nothing, 3)
        for y in (PointBlock(η), GaussianBlock(η, fill(2.0, 1, 1), falses(3)),
                  TrivialBlock(3), nothing)
            loss_c(c) = begin
                out, _ = factor_messages(fs, :x, nothing, (; y), priors, (A = (x = X, y = Y), c = c), (;))
                sum(i -> sum(abs2, Mycelium.replica(out, i).μ), 1:3)
            end
            gc = only(Zygote.gradient(loss_c, c0))
            fd_c = [(e = zeros(2); e[j] = 1e-6; (loss_c(c0 .+ e) - loss_c(c0 .- e)) / 2e-6) for j in 1:2]
            @test gc ≈ fd_c rtol = 1e-5
            loss_scale(s) = begin
                out, _ = factor_messages(fs, :x, nothing, (; y), priors, (A = (x = s .* X, y = Y), c = c0), (;))
                sum(i -> sum(abs2, Mycelium.replica(out, i).μ), 1:3)
            end
            gs = only(Zygote.gradient(loss_scale, 1.0))
            fd_s = (loss_scale(1.0 + 1e-6) - loss_scale(1.0 - 1e-6)) / 2e-6
            @test gs ≈ fd_s rtol = 1e-5
        end
    end
end
