# LP-130: Gaussian trees with nearly noiseless relations. The marginals against a 512-bit joint solve, in
# Float64 and Float32, over a range of noise; what the report claims against what is true; and the free
# energy of a prior that hears a mixture.
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random
import ForwardDiff, Zygote
using LenticulumCore: ExtendedGaussian, MixtureBelief
using Mycelium: _ROUNDING_TOL, _rounding_parts, PriorFactor

include(joinpath(@__DIR__, "support", "noiseless_trees.jl"))

@testset "LP-130: nearly noiseless Gaussian trees" begin
    @testset "the example of the benchmark" begin
        t = noiseless_tree(Float64, [2, 2]); v = 1e-12
        move!(t, 1, 2, [1.0 1.0; 0.0 1.0], zeros(2), v)
        sense!(t, 1, [1.0 0.0], [0.3], v); sense!(t, 2, [1.0 0.0], [0.9], v)
        m, rep, = @test_logs min_level = Base.CoreLogging.Warn tree_run(finish(t)...)
        @test rep.exact
        @test all(<(1e-3), errors(m, reference(t)))      # the mean was 4 standard deviations off
    end

    @testset "chains, $T, noise $v" for (T, vs) in ((Float64, (1e-2, 1e-6, 1e-10, 1e-12)), (Float32, (1e-1, 1e-2, 1e-4))), v in vs
        for seed in 1:3
            t = motion_chain(T, Xoshiro(seed), 20, v)
            m, rep, = @test_logs min_level = Base.CoreLogging.Warn tree_run(finish(t)...)      # and no warning
            @test rep.exact && all_verified(rep)
            @test all(<(1e-2), errors(m, reference(t)))  # at 1e-12 up to 3 before
        end
    end

    # What the report calls exact is right. The controls: easy trees are called exact, and among the hard
    # ones are beliefs that are far off, so a report that always said exact would fail here.
    @testset "random trees, $T, $kind" for T in (Float64, Float32), kind in (:sensors, :few_sensors, :mixed)
        easy, hard = T === Float64 ? ((1e-2, 1e-6, 1e-9), (1e-12, 1e-14, 1e-16)) : ((1e-1, 1e-2), (1e-5, 1e-6, 1e-7))
        kind === :mixed && ((easy, hard) = T === Float64 ? ((-4, -8), (-12, -15)) : ((-1,), (-4, -7)))
        claimed, ran, worst, off = 0, 0, 0.0, 0.0
        for v in (easy..., hard...), seed in 1:20
            rng = Xoshiro(seed)
            o = outcome(kind === :mixed ? mixed_tree(T, rng, 8, v) : random_tree(T, rng, 8, v; sensors = kind === :sensors ? 1.0 : 0.3))
            o === nothing && (@test v in hard || kind === :mixed; continue)
            exact, e, rep = o
            v in easy && (claimed += exact; ran += 1)
            exact ? (worst = max(worst, e)) : (off = max(off, e))
            exact || @test property_status(rep, :exact_marginals) === :unknown && occursin("rounding", rep.reason) &&
                property_check(rep, :exact_marginals).method === :rounding_estimate && rep.converged
        end
        @test worst < _ROUNDING_TOL
        # Mixed scales leave Float32 little room: coefficients of 100 beside 0.01 square to 1e8
        @test claimed >= (kind !== :mixed ? 0.9 : T === Float64 ? 0.85 : 0.3) * ran
        kind === :sensors || @test off > 0.1
    end

    @testset "large values and small noise: a mean that its number type cannot hold" begin
        for (y, exact) in ((1.0f0, true), (1.0f4, false))
            t = noiseless_tree(Float32, [1]; prior = 1e8); sense!(t, 1, ones(Float32, 1, 1), [y], 1e-6)
            rep = exact ? tree_run(finish(t)...)[2] : (@test_logs (:warn, r"rounding may have moved") tree_run(finish(t)...))[2]
            @test rep.exact == exact
        end
        # once per graph
        t = noiseless_tree(Float32, [1]; prior = 1e8); sense!(t, 1, ones(Float32, 1, 1), [1.0f4], 1e-6)
        g, ps = finish(t)
        @test_logs (:warn, r"rounding") (tree_run(g, ps); tree_run(g, ps))
    end

    @testset "a marginal that is flat by structure is no rounding" begin
        t = noiseless_tree(Float64, [2, 2, 2]; prior = nothing)
        for i in 2:3; move!(t, i - 1, i, Matrix(1.0I, 2, 2), zeros(2), 0.1); sense!(t, i, [1.0 2.0], [0.4], 0.1); end
        m, rep, = @test_logs min_level = Base.CoreLogging.Warn tree_run(finish(t)...)
        @test m.x3 isa ExtendedGaussian && size(m.x3.D, 2) == 1 && rep.exact
    end

    @testset "the parallel chain: exact where it is, and digits it lost take that back" begin
        for (T, vs) in ((Float64, (1e-2, 1e-8, 1e-12, 1e-15)), (Float32, (1e-1, 1e-3, 1e-5, 1e-6))), (i, v) in enumerate(vs), seed in 1:3
            exact, e, = outcome(motion_chain(T, Xoshiro(seed), 20, v), chain_schedule)
            @test !exact || e < _ROUNDING_TOL
            i <= 2 && @test exact
        end
        # one sensor and 19 steps: the chain sees the loss itself
        for (T, v) in ((Float64, 1e-12), (Float32, 1e-4))
            t = noiseless_tree(T, fill(2, 20)); for k in 2:20; move!(t, k - 1, k, T[1 1; 0 1], zeros(T, 2), v); end
            sense!(t, 1, T[1 0], T[0.3], v)
            exact, e, rep = outcome(t, chain_schedule)
            @test !exact && e > _ROUNDING_TOL && occursin("parallel chain lost digits", rep.reason)
        end
    end

    @testset "under ForwardDiff the report is that of the values" begin
        g, ps = finish(motion_chain(Float64, Xoshiro(1), 4, 1e-2)); seen = Ref{Any}()
        function f(y)
            m, rep, = tree_run(g, merge(ps, (s2 = (A = ps.s2.A, c = y),)))
            seen[] = rep
            return belief_mean(m.x3)[1]
        end
        d = ForwardDiff.gradient(f, [0.3])[1]
        @test seen[].exact
        @test d ≈ (f([0.3 + 1e-4]) - f([0.3 - 1e-4])) / 2e-4 rtol = 1e-6
    end

    # The review of pull request 312, finding 1: two relations nearly blind to the same direction. The product
    # keeps a precision of θ² there, loses it below θ ≈ √eps and comes out flat; that was reported as exact.
    @testset "relations nearly blind to the same direction, $T" for (T, fine, lost) in
            ((Float64, (1e-4, 1e-6), (1e-7, 1e-8, 1e-12, 40eps())), (Float32, (1e-2,), (1e-3, 1e-4, 40eps(Float32))))
        function nearly_blind(c)
            t = noiseless_tree(T, [2, 1]; prior = nothing)
            sense!(t, 1, T[1 0], T[0], 1.0); move!(t, 1, 2, T[1 c], T[0], 0.5); sense!(t, 2, ones(T, 1, 1), T[1], 0.5)
            return t
        end
        for c in fine; exact, e, = outcome(nearly_blind(c)); @test exact && e < 1e-3; end
        for c in lost; exact, e, rep = outcome(nearly_blind(c)); @test !exact && e == Inf && occursin("rounding", rep.reason); end
        # a known limit: an angle below the rounding of the messages themselves cannot be told from none
        @test_broken !outcome(nearly_blind(eps(T)))[1]

        claimed = missed = 0; worst = 0.0
        for decades in (T === Float64 ? (2, 6, 9, 12) : (1, 3, 5)), seed in 1:25
            o = outcome(blind_tree(T, Xoshiro(seed), 5; decades)); o === nothing && continue
            o[1] ? (claimed += 1; worst = max(worst, o[2])) : (missed += o[2] > 0.01)
        end
        @test worst < _ROUNDING_TOL && missed > 0 && claimed >= 20
        # the control: the direction that no relation sees is flat in truth, and that is exact
        flat = [(tree_run(finish(blind_tree(T, Xoshiro(seed), 5; decades = 0))...)[1:2]) for seed in 1:25]
        @test all(((m, _),) -> all(b -> b isa ExtendedGaussian && size(b.D, 2) == 1, values(m)), flat)
        @test count(((_, rep),) -> rep.exact, flat) >= (T === Float64 ? 25 : 20)
    end

    # Exact relations beside Gaussian ones: messages with hard directions were not read before the review.
    @testset "trees with exact relations, $T" for (T, vs) in ((Float64, (1.0, 1e-4, 1e-8)), (Float32, (1.0, 1e-5)))
        for v in vs
            os = filter(!isnothing, [outcome(hard_tree(T, Xoshiro(seed), 6, v)) for seed in 1:25])
            @test all(o -> !o[1] || o[2] < _ROUNDING_TOL, os)
            v == 1e-5 ? (@test any(o -> !o[1] && o[2] > 0.01, os)) : (@test count(first, os) >= 24)
        end
    end
    # Sparse coefficients leave coordinates uncoupled, which a covariance is split by (Q71): what rounding leaves there must
    # not become a variance, and a small variance there must not become an exact direction.
    @testset "exact directions with sparse coefficients, $T" for (T, los) in ((Float64, (-2, -12)), (Float32, (-1, -3)))
        found = [(size(b isa ExtendedGaussian ? hard_directions(b) : zeros(0, 0), 2), size(exact_directions(C)[1], 2))
                 for lo in los for seed in 1:25 for t in (sparse_tree(T, Xoshiro(seed), 6, lo),)
                 for (b, (_, C)) in zip(values(Base.CoreLogging.with_logger(() -> tree_run(finish(t)...)[1], Base.CoreLogging.NullLogger())), reference(t))]
        @test all(((h, H),) -> h == H, found) && any(((h, H),) -> H > 0, found)
    end
    @testset "a known limit: a variance cut to zero inside a message" begin
        # 1.3e-6 of the largest variance, below the rank tolerance of Float32: the exact relation sends it on as zero
        @test_broken !outcome(hard_tree(Float32, Xoshiro(166), 6, 1e-5))[1]
    end

    # Finding 2: under ForwardDiff the messages of a relation are improper `GaussianBelief`s, which were skipped.
    @testset "ForwardDiff gives the verdict of the plain run, $T, y = $y" for (T, y, exact) in
            ((Float32, 1.0f0, true), (Float32, 1.0f8, false), (Float64, 1.0, true), (Float64, 1e17, false))
        t = noiseless_tree(T, [2]); sense!(t, 1, T[1 0], [y], 2.0); g, ps = finish(t)
        verdict(c) = Base.CoreLogging.with_logger(() -> tree_run(g, merge(ps, (s1 = (A = ps.s1.A, c = c),)))[1:2], Base.CoreLogging.NullLogger())
        @test verdict([y])[2].exact == exact
        seen = Ref(!exact)
        ForwardDiff.gradient(c -> ((m, rep) = verdict(c); seen[] = rep.exact; belief_mean(m.x1)[1]), [y])
        @test seen[] == exact
    end

    @testset "mixtures, wide number types, and messages that are not read" begin
        scalar(m, v) = GaussianBelief([m / v], fill(1 / v, 1, 1))
        function priors(d, beliefs...)
            b = GraphBuilder(); variable!(b, :x, d)
            for (i, p) in enumerate(beliefs); factor!(b, Symbol(:p, i), PriorFactor(:x, p, _ -> 0.0)); connect!(b, Symbol(:p, i), :x, :x); end
            g = build(b); ps = NamedTuple(Symbol(:p, i) => (;) for i in eachindex(beliefs))
            return Base.CoreLogging.with_logger(() -> tree_run(g, ps)[2], Base.CoreLogging.NullLogger())
        end
        mix(k, m, v) = MixtureBelief([scalar(m + i, v) for i in 1:k], fill(1.0, k))
        @test priors(1, mix(2, 0.0, 1.0), mix(3, 0.0, 2.0)).exact
        rep = priors(1, mix(2, 1e9, 1e-12), mix(3, 1e9, 2e-12))      # means of 1e15 standard deviations
        @test !rep.exact && occursin("rounding may have moved", rep.reason)
        rep = priors(1, mix(40, 1e9, 1e-12), mix(40, 1e9, 2e-12))    # too many products: not estimated, so not exact
        @test !rep.exact && occursin("not estimated", rep.reason) && property_status(rep, :exact_marginals) === :unknown
        # 2^-60 of a precision is left after elimination: nothing in Float64, plenty in BigFloat
        near(T) = GaussianBelief(T[1, 1], T[1 1; 1 1] + T[0 0; 0 1] * T(2)^-60)
        @test priors(2, near(BigFloat)).exact
        # beside an observed point, where the estimate has no SVD to call: it must not stop the run
        for T in (Float64, BigFloat), at in ([1.0, 2.0], BigFloat[1, 2])
            b = GraphBuilder(); variable!(b, :v, 2)
            factor!(b, :p, GaussianPrior(:v, T[1, 2], Matrix{T}(I, 2, 2))); connect!(b, :p, :v, :v)
            factor!(b, :d, DataFactor(:v, at)); connect!(b, :d, :v, :v)
            @test tree_run(build(b), (p = (;), d = (;)))[2].exact
        end
        # nor may any other failure inside it
        # (an improper Gaussian is split by an eigendecomposition, which BigFloat does not have)
        store = (g = finish(noiseless_tree(Float64, [2]))[1]; s = Mycelium.MessageStore(g);
                 s.to_variable.beliefs[1] = GaussianBelief(BigFloat[1, 0], BigFloat[1 0; 0 0], true); (s, g))
        @test Mycelium._rounding(store...)[4] == 1
        @test _rounding_parts(SampleBelief([[0.0], [1.0]]), Float64) === missing
        @test _rounding_parts(CategoricalBelief([0.3, 0.7]), Float64) === nothing
    end
end

@testset "LP-130: products and messages of ill-conditioned Gaussians" begin
    @testset "extended × Gaussian, $T" for T in (Float64, Float32)
        rng = Xoshiro(7); tight = T === Float64 ? 1e12 : 1e4; worst = 0.0
        for _ in 1:50
            n = rand(rng, 2:4); H = T.(randn(rng, 1, n)); y = T(randn(rng)); M = T.(randn(rng, n, n)); Λ = M * M' + I; η = T.(randn(rng, n))
            site = LenticulumCore.extended(GaussianBelief(vec(T(tight) .* H' .* y), Matrix(T(tight) .* (H' * H)), true))
            for p in (Mycelium.combine(site, GaussianBelief(η, Λ)), Mycelium.combine(GaussianBelief(η, Λ), site))
                m = setprecision(() -> cholesky(Symmetric(big(T(tight)) .* big.(H)' * big.(H) + big.(Λ))) \ (vec(big(T(tight)) .* big.(H)' .* big(y)) + big.(η)), BigFloat, 256)
                worst = max(worst, Float64(abs(only(H * (belief_mean(p) - m))) * sqrt(tight)))   # along the tight direction, in its standard deviations
            end
        end
        @test worst < (T === Float64 ? 1e-7 : 1e-2)      # with Σ * η as the mean: 300 and 0.26
    end

    @testset "replicas that share an ill-conditioned flat precision" begin
        # noise 1e-12 and 1 on two rows of a relation in three unknowns: precisions 1e12 and 1 beside a flat direction
        rng = Xoshiro(2); H = randn(rng, 2, 3); f = LinearConstraintFactor((x = 3, y = 2), 2; noise = [1e-12, 1.0])
        ps = (A = (x = H, y = -Matrix(1.0I, 2, 2)), c = zeros(2)); X = randn(rng, 3, 6); Y = H * X
        inputs = [(y = DiracBelief(Y[:, i]),) for i in 1:6]
        many, _ = Mycelium.factor_messages(fill(f, 6), :x, nothing, inputs, fill(nothing, 6), ps, (;))
        for (i, b) in enumerate(many)
            one, _ = Mycelium.factor_message(f, :x, nothing, inputs[i], nothing, ps, (;))
            for m in (b, one)
                @test abs((H * m.μ - Y[:, i])[1]) < 1e-9          # 1e-3 standard deviations of the tight row
                @test abs((H * m.μ - Y[:, i])[2]) < 1e-2
            end
        end
    end
end

@testset "LP-130: a prior or a Gaussian factor that hears a mixture has no free energy, and says so" begin
    regime = RegimeFactor((x = 1,), 2, 1; noise = 1.0)
    b = GraphBuilder(); variable!(b, :x, 1); variable!(b, :k, 2)
    factor!(b, :prior, GaussianPrior(:x, [0.0], fill(1.0, 1, 1))); connect!(b, :prior, :x, :x)
    factor!(b, :sw, regime); connect!(b, :sw, :x, :x); connect!(b, :sw, :k, :k)
    g = build(b); ps = (prior = (;), sw = (A = (x = ones(1, 1, 2),), b = [-1.0 1.0], logw = zeros(2))); st = map(_ -> (;), ps)
    s = infer!(g, tree_schedule(g), ps, st)[4]
    err = try scalar_free_energy(s, g, ps, st); nothing catch e; e end
    @test err isa ArgumentError && occursin("mixture", err.msg) && occursin("cluster", err.msg)
    # the remedy that the message names: evidence ½ N(1; 0, 2) + ½ N(-1; 0, 2)
    gc = cluster(g, :all, [:prior, :sw]); pc = cluster_parameters(gc, :all, ps); sc = map(_ -> (;), pc)
    c = infer!(gc, tree_schedule(gc), pc, sc)[4]
    @test isfinite(first(scalar_free_energy(c, gc, pc, sc)))

    mix = MixtureBelief([GaussianBelief([1.0], fill(1.0, 1, 1)), GaussianBelief([-1.0], fill(2.0, 1, 1))], [0.4, 0.6])
    ext = MixtureBelief([LenticulumCore.extended(c) for c in mix.components], [0.4, 0.6])
    for m in (mix, ext), learned in (false, true)
        p = GaussianPrior(:x, [0.0], fill(1.0, 1, 1); learn_noise = learned)
        @test_throws ArgumentError Mycelium.local_free_energy(p, (x = m,), learned ? Lenticulum.LuxCore.initialparameters(Xoshiro(1), p) : (;), (;))
        f = GaussianFactor(1 => 1; noise = 0.5)
        @test_throws ArgumentError Mycelium.local_free_energy(f, (x = m, y = DiracBelief([0.2])), (A = ones(1, 1), b = [0.0]), (;))
    end
    @test isfinite(sum(values(Mycelium.local_free_energy(GaussianPrior(:x, [0.0], fill(1.0, 1, 1)), (x = mix.components[1],), (;), (;))[1].parts)))
end

@testset "LP-130: the log evidence with small noise" begin
    # Found by the benchmark of pull request 325. Sensor noise 1e-6 in Float32: the evidence was 0.09 off, one step was refused.
    # Motion noise 1e-6: the evidence was 0.06 off per step while the beliefs were right and called exact.
    @testset "chains in $T, motion noise $q, sensor noise $r" for (T, small, tol) in ((Float32, 1e-6, 2e-3), (Float64, 1e-12, 2e-3)), (q, r) in ((1, 1), (small, 1), (1, small)), N in (2, 10)
        for seed in 1:3
            t = sensor_chain(T, Xoshiro(seed), N, q, r)
            exact, e, scale = evidence_outcome(t)
            @test e < tol * scale
            r == 1 && @test exact                                              # the control: right, and said so
            m = Base.CoreLogging.with_logger(() -> tree_run(finish(t)...)[1], Base.CoreLogging.NullLogger())
            @test maximum(errors([m[Symbol(:x, k)] for k in 1:N], reference(t))) < 0.02
        end
    end

    # What is called exact has the right evidence too. 12 of 1,300 such trees had not.
    @testset "random trees, $T" for (T, los) in ((Float32, (-1, -3, -6)), (Float64, (-6, -12)))
        for make in (mixed_tree, (T, rng, n, lo) -> random_tree(T, rng, n, 10.0^lo; sensors = 0.5))
            o = [evidence_outcome(make(T, Xoshiro(seed), 6, lo)) for lo in los for seed in 501:540]
            claimed = filter(x -> x !== nothing && x[1], o)
            @test length(claimed) > length(o) ÷ 4
            @test all(((_, e, scale),) -> e < 0.01scale, claimed)
        end
    end

    # The two forms of a factor belief's statistics against the joint precision in BigFloat, and their derivatives.
    joint(G, c, parts, Q) = (Λ = G' * inv(Q) * G + cat(map(last, parts)...; dims = (1, 2)); η = G' * inv(Q) * c + reduce(vcat, map(first, parts));
                             (G * (Λ \ η) - c, G * inv(Λ) * G', (length(η) * (1 + log(2big(π))) - logdet(Λ)) / 2))
    @testset "the eliminated channel, $T, noise $q" for T in (Float64, Float32), q in (1.0, 1e-3, 1e-6), sign in (1, -1), at in 1:3
        rng = Xoshiro(7); blocks = [randn(rng, 2, 2), randn(rng, 2, 3), randn(rng, 2, 1)]; insert!(blocks, at, sign * Matrix(1.0I, 2, 2))
        parts = Any[(T.(randn(rng, size(B, 2))), (M = randn(rng, size(B, 2), size(B, 2)); T.(M * M' + 0.1I))) for B in blocks]
        G, c, Q = T.(reduce(hcat, blocks)), T.(randn(rng, 2)), Matrix(T(q) * I, 2, 2)
        @test Lenticulum._unit_block(G, parts)[3] == sign
        got = Lenticulum._reduced_residual_statistics(G, c, parts, Q)
        ref = joint(big.(G), big.(c), [map(x -> big.(x), p) for p in parts], big.(Q))
        @test all(norm(a .- b) <= 1e3 * eps(T) * norm(b) for (a, b) in zip(got, ref))
        q == 1 && T === Float64 || continue
        f(v) = (r = Lenticulum._reduced_residual_statistics(reshape(v, 2, :), c, parts, Q); sum(abs2, r[1]) + sum(abs2, r[2]) + r[3])
        F(v) = (r = joint(reshape(v, 2, :), c, parts, Q); sum(abs2, r[1]) + sum(abs2, r[2]) + r[3])
        v = vec(G); h = big"1e-20"; unit(k) = h * (eachindex(v) .== k)
        d = [Float64((F(big.(v) + unit(k)) - F(big.(v) - unit(k))) / 2h) for k in eachindex(v)]     # the unit block carries a derivative too
        @test ForwardDiff.gradient(f, v) ≈ d rtol = 1e-10
        @test Zygote.gradient(f, v)[1] ≈ d rtol = 1e-10
        u = randn(rng, length(v)); h2 = big"1e-15"
        second = ForwardDiff.derivative(a -> ForwardDiff.derivative(b -> f(v + b * u), a), 0.0)
        @test second ≈ Float64((F(big.(v) + h2 * u) - 2F(big.(v)) + F(big.(v) - h2 * u)) / h2^2) rtol = 1e-8
    end

    @testset "a proper Gaussian times a partly flat one is flat nowhere, $T" for T in (Float32, Float64)
        big_ = T === Float32 ? 1e7 : 1e16
        prior = GaussianBelief(T[1, 2], T[1 0.3; 0.3 1]); sensor = LenticulumCore.extended(GaussianBelief(T[big_, 0], T[big_ 0; 0 0], true))
        for b in (Mycelium.combine(prior, sensor), Mycelium.combine(sensor, prior))
            @test b isa GaussianBelief && isproper(b)
            Λ = big.(prior.Λ) + big.(T[big_ 0; 0 0]); m = Λ \ big.(T[1 + big_, 2])
            @test belief_mean(b) ≈ m rtol = 10eps(T)
            @test belief_cov(b)[2, 2] ≈ inv(Λ)[2, 2] rtol = 10eps(T)
            # a plate gives the messages of its replicas one by one, also for such an input, into a small and a large noise
            for q in (1.0, 1e-6)
                f = LinearConstraintFactor((x = 2, y = 2), 2; noise = T(q)); ps = (A = (x = -T[1 1; 0 1], y = Matrix{T}(I, 2, 2)), c = zeros(T, 2))
                one, _ = Mycelium.factor_message(f, :y, nothing, (x = b,), nothing, ps, (;))
                many, _ = Mycelium.factor_messages([f, f], :y, nothing, [(x = b,), (x = b,)], [nothing, nothing], ps, (;))
                @test all(x -> typeof(x) === typeof(one) && Mycelium.belief_distance(x, one) == 0, many)
                for Λs in (b.Λ, [b.Λ, b.Λ])
                    block, _ = Mycelium.factor_messages([f, f], :y, nothing, (x = Mycelium.GaussianBlock(hcat(b.η, b.η), Λs, falses(2)),), [nothing, nothing], ps, (;))
                    @test all(i -> Mycelium.belief_distance(Mycelium.replica(block, i), one) == 0, 1:2)
                end
            end
        end
        # the control: a weak direction across the coordinates is rounding, and stays flat
        u = T[3, 4] / 5; across = LenticulumCore.extended(GaussianBelief(T(big_) * u, T(big_) * u * u', true))
        @test Mycelium.combine(prior, across) isa ExtendedGaussian
    end
end
