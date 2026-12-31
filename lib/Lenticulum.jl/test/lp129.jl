# LP-129: Gaussian trees with nearly noiseless relations. The marginals against a 512-bit joint solve, in
# Float64 and Float32, over a range of noise; what the report claims against what is true; and the free
# energy of a prior that hears a mixture.
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random
import ForwardDiff
using LenticulumCore: ExtendedGaussian, MixtureBelief
using Mycelium: _rounding, _rounding_clear, _ROUNDING_TOL

include(joinpath(@__DIR__, "support", "noiseless_trees.jl"))

@testset "LP-129: nearly noiseless Gaussian trees" begin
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
end

@testset "LP-129: products and messages of ill-conditioned Gaussians" begin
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

@testset "LP-129: a prior or a Gaussian factor that hears a mixture has no free energy, and says so" begin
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
