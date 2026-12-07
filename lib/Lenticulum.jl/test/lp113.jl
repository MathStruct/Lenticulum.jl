# Regression tests of the Lenticulum findings of the Gemini Neon review (LP-113, Q31). Each testset
# is the subagent's probe (`../Lenticulum.jl-Review-2026-12-06/probes/C/`) turned into a test; each
# failed before its fix.
using Test, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, LuxCore, Random
using ForwardDiff, Adapt, JLArrays
using LenticulumCore: ExtendedGaussian, DiracBelief, TrivialBelief, CategoricalBelief

_lp113_polarity(f, target, observed) =
    only(p for p in supported_polarities(f) if Set(observed_channels(p)) == Set(observed) && target in unobserved_channels(p))

@testset "LP-113 (Q31): Lenticulum factors" begin
    @testset "LT-H4: _split_marginal keeps the derivative when the marginal has a flat direction" begin
        eg(t) = ExtendedGaussian([1.0, 0.0, 0.0], [1.0+t 0 0; 0 1 0; 0 0 0], [0.0; 0.0; 1.0;;])
        @test ForwardDiff.derivative(t -> Lenticulum._split_marginal(eg(t), [1, 3]).Σ[1, 1], 0.0) == 1.0
        @test ForwardDiff.derivative(t -> Lenticulum._split_marginal(eg(t), [1, 2, 3]).Σ[1, 1], 0.0) ≈ 1.0
        @test Lenticulum._split_marginal(eg(0.0), [1, 3]).Σ ≈ LenticulumCore.marginalise(eg(0.0), [1, 3]).Σ
    end

    @testset "LT-H5: _normalised_logw stays finite at large total weight" begin
        for (T, big) in ((Float32, 1f8), (Float64, 1e18))
            n = T[0, 1, 1] .* big
            w = Lenticulum._normalised_logw(n)
            @test eltype(w) === T
            @test all(isfinite, w)
            @test w[2:3] ≈ T[log(0.5), log(0.5)]
            @test w[1] ≈ log(floatmin(T)) - log(sum(n))
        end
        @test Lenticulum._normalised_logw([1.0, 3.0]) ≈ log.([0.25, 0.75])
        # the weights near 1 keep their precision (review of Q31: a difference of logs gave 0)
        w = Lenticulum._normalised_logw(Float32[0, 1f8, 100])
        @test w[2] < 0 && isapprox(w[2], log(1e8 / (1e8 + 100)); rtol = 0.1)    # within the quotient's rounding
        w = Lenticulum._normalised_logw([0, 1e16, 10])
        @test w[2] < 0 && isapprox(w[2], -10 / (1e16 + 10); rtol = 0.01)
    end

    @testset "LT-H6: RegimeFactor.parameterlength counts the stored noise factors" begin
        for m in 1:3, learn in (false, true)
            f = RegimeFactor((y = m, x = 2), 2, m; noise = 0.7, output = :y, learn_noise = learn)
            ps = LuxCore.initialparameters(Xoshiro(1), f)
            @test LuxCore.parameterlength(f) == LuxCore.parameterlength(ps)
        end
    end

    @testset "LT-H10: _error_scales with subnormal bounds" begin
        for (T, small) in ((Float32, 1f-40), (Float32, 1f-45), (Float64, 1e-310), (Float64, 1e-320))
            B = T[small 0; 0 0]
            r, c = Lenticulum._error_scales(B)
            @test all(isfinite, r) && all(isfinite, c)
            @test all(>(0), r) && all(>(0), c)
            @test all(B .<= r * c')
        end
        # a bound just above a power of two (review of Q31: log2 rounded it down)
        B = [1.0 nextfloat(0.0); nextfloat(2.0^-10) 0.0]
        r, c = Lenticulum._error_scales(B)
        @test all(B .<= r * c') && all(x -> ispow2(x), r) && all(x -> ispow2(x), c)
        r, c = Lenticulum._error_scales([1.0 0.0; 0.0 2.0])     # a normal case is unchanged
        @test (r, c) == ([1.0, 1.0], [1.0, 2.0])
    end

    @testset "LT-H2: EP's quadrature calls loglikelihood once per node" begin
        cnt = Ref(0)
        # a likelihood with the default finite-difference derivatives, counting its calls
        @eval struct LP113CountLik <: Lenticulum.AbstractLikelihood
            cnt::Base.RefValue{Int}
        end
        @eval Lenticulum.npredictors(::LP113CountLik) = 3
        @eval Lenticulum.obsdim(::LP113CountLik) = 1
        @eval Lenticulum.loglikelihood(l::LP113CountLik, y, z) = (l.cnt[] += 1; -sum(abs2, z .- y) / 2 - sum(z .^ 4) / 10)
        ep = ExpectationPropagation(order = 4)
        f = LikelihoodFactor(LP113CountLik(cnt), 3; method = ep)
        t = Lenticulum._tilted(f, [0.1, 0.2, 0.3], Matrix(0.5I, 3, 3))
        cnt[] = 0; Lenticulum._tilted_mode(f, t, [0.5], ep.iterations, ep.tol); newton = cnt[]
        cnt[] = 0; Lenticulum._approximate(ep, f, t, [0.5])
        @test cnt[] == newton + ep.order^3
        for ζ in ([0.0, 0.0, 0.0], [0.3, -0.2, 0.1])
            @test Lenticulum._tilted_logdensity(f, t, [0.5], ζ) ≈ Lenticulum._tilted_derivatives(f, t, [0.5], ζ)[1]
        end
        g = LikelihoodFactor(PoissonLikelihood(2), 2)
        tg = Lenticulum._tilted(g, [0.3, 0.1], [1.0 0.2; 0.2 0.5])
        @test Lenticulum._tilted_logdensity(g, tg, [2, 1], [0.1, -0.4]) ≈ Lenticulum._tilted_derivatives(g, tg, [2, 1], [0.1, -0.4])[1]
    end

    @testset "LT-H7: LikelihoodFactor with extended-Gaussian inputs" begin
        f = LikelihoodFactor(PoissonLikelihood(2), 2)
        p = _lp113_polarity(f, :x, (:y,))
        y = (; y = DiracBelief([2, 1]))
        # a partly flat cavity counts as none, as an improper GaussianBelief does
        cav = ExtendedGaussian([0.3, 0.1], [1.0 0; 0 0.0], [0.0; 1.0;;])
        none, _ = Mycelium.factor_message(f, :x, p, y, nothing, (;), (;))
        withcav, _ = Mycelium.factor_message(f, :x, p, y, cav, (;), (;))
        @test typeof(withcav) == typeof(none)
        @test withcav isa TrivialBelief || (belief_mean(withcav) ≈ belief_mean(none) && belief_cov(withcav) ≈ belief_cov(none))
        # a proper extended Gaussian input gives the free energy of the same Gaussian
        μ, Σ = [0.3, 0.1], [1.0 0.2; 0.2 1.0]
        Fe, _ = Mycelium.local_free_energy(f, (; x = ExtendedGaussian(μ, Σ, zeros(2, 0)), y = DiracBelief([2, 1])), (;), (;))
        Fg, _ = Mycelium.local_free_energy(f, (; x = Gaussian(μ, Σ), y = DiracBelief([2, 1])), (;), (;))
        @test keys(Fe.parts) == keys(Fg.parts)
        @test all(isapprox.(values(Fe.parts), values(Fg.parts)))
        # one with a hard direction is still refused
        @test_throws ArgumentError Mycelium.local_free_energy(f, (; x = ExtendedGaussian(μ, [1.0 0; 0 0.0], zeros(2, 0)), y = DiracBelief([2, 1])), (;), (;))
    end

    @testset "LT-H8: switch_statistics refuses a flat factor belief" begin
        # G is m × (d + 1) with m < d + 1 and no information on x or y: Λ is rank-deficient. These
        # seeds are the probe's cases where rounding left Λ's pivots positive and an entropy of ~40
        # was returned.
        for seed in (12, 45, 58)
            rng = Xoshiro(seed)
            d = rand(rng, 2:4); m = rand(rng, 1:d-1)
            f = SwitchingConstraintFactor((x = d, y = 1), 2, m; noise = 0.4)
            ps, _ = LuxCore.setup(rng, f)
            msgs = (x = TrivialBelief(), y = TrivialBelief(), k = CategoricalBelief([0.5, 0.5]))
            @test_throws ArgumentError switch_statistics(f, msgs, ps)
            # the frozen belief for EM (`_affine_gaussian_belief`) makes the same check
            @test_throws ArgumentError Mycelium.factor_belief(f, msgs, ps, (;))
        end
        # a proper one still passes
        f = SwitchingConstraintFactor((x = 1, y = 1), 2, 1; noise = 0.2)
        ps, _ = LuxCore.setup(Xoshiro(1), f)
        q, _, _, Hx = switch_statistics(f, (x = Gaussian(0.1, 1.0), y = TrivialBelief(), k = CategoricalBelief([0.5, 0.5])), ps)
        @test sum(q) ≈ 1 && isfinite(Hx)
    end

    @testset "LT-H9: the shared plate path returns factor_message's type" begin
        f = LinearConstraintFactor((x = 2, y = 1), 1; noise = 0.4)    # x from one observation: improper
        ps, _ = LuxCore.setup(Xoshiro(1), f)
        p = _lp113_polarity(f, :x, (:y,))
        ins = [(y = Gaussian(0.5, 0.8),), (y = Gaussian(0.7, 0.8),), (y = Gaussian(-0.2, 0.8),)]
        single = [first(Mycelium.factor_message(f, :x, p, i, nothing, ps, (;))) for i in ins]
        many, _ = Mycelium.factor_messages([f, f, f], :x, p, ins, [nothing, nothing, nothing], ps, (;))
        @test map(typeof, many) == map(typeof, single)
        for (a, b) in zip(single, many)
            @test a.μ ≈ b.μ atol = 1e-12
            @test a.Σ ≈ b.Σ atol = 1e-12
            @test abs.(a.D' * b.D) ≈ I(size(a.D, 2))
        end
        # replicas that succeed one by one succeed in a plate (review of Q31: the stacked product
        # rounded an information vector out of the range check)
        h = LinearConstraintFactor((x = 2, y = 1), 2; noise = [2.0 1; 1 3])
        psh = merge(LuxCore.setup(Xoshiro(1), h)[1], (A = (x = [1.0 3; 1 3], y = zeros(2, 1)), c = [-1.0, 2.0]))
        ph = _lp113_polarity(h, :x, (:y,))
        insh = [(y = Gaussian(0.0, 1.0),), (y = Gaussian(0.0, 1.0),)]
        single = [first(Mycelium.factor_message(h, :x, ph, i, nothing, psh, (;))) for i in insh]
        many, _ = Mycelium.factor_messages([h, h], :x, ph, insh, [nothing, nothing], psh, (;))
        @test map(typeof, many) == map(typeof, single)
        @test all(isapprox(a.μ, b.μ; atol = 1e-12) && a.Σ ≈ b.Σ for (a, b) in zip(single, many))
        # a proper target is unchanged
        g = LinearConstraintFactor((x = 1, y = 1), 1; noise = 0.4)
        psg, _ = LuxCore.setup(Xoshiro(1), g)
        pg = _lp113_polarity(g, :x, (:y,))
        many, _ = Mycelium.factor_messages([g, g], :x, pg, ins[1:2], [nothing, nothing], psg, (;))
        @test all(b -> b isa GaussianBelief && LenticulumCore.isproper(b), many)
    end

    @testset "LT-H11: cluster_form of GaussianPrior and GaussianFactor on a device" begin
        JLArrays.allowscalar(false)
        dev(x) = adapt(JLArray, x)
        for f in (GaussianPrior(:x, [0.1, 0.2], [1 0.1; 0.1 1.0]),
                  GaussianFactor(2 => 2; noise = [1 0.1; 0.1 1.0]))
            ps, _ = LuxCore.setup(Xoshiro(1), f)
            host = Mycelium.cluster_form(f, ps)
            cf = Mycelium.cluster_form(dev(f), dev(ps))
            @test cf.Q isa JLArray
            @test all(A -> A isa JLArray, values(cf.A))
            @test cf.C isa JLArray
            @test Array(cf.Q) ≈ host.Q && Array(cf.C) ≈ host.C
            @test all(Array(a) ≈ b for (a, b) in zip(values(cf.A), values(host.A)))
            # host Float32 stays Float32
            f32 = f isa GaussianPrior ? GaussianPrior(:x, Float32[0.1, 0.2], Float32[1 0.1; 0.1 1]) :
                  GaussianFactor(2 => 2; noise = Float32[1 0.1; 0.1 1])
            ps32 = f isa GaussianPrior ? (;) : map(x -> Float32.(x), LuxCore.setup(Xoshiro(1), f32)[1])
            c32 = Mycelium.cluster_form(f32, ps32)
            @test eltype(c32.Q) === Float32 && eltype(c32.C) === Float32
            @test all(A -> eltype(A) === Float32, values(c32.A))
        end
    end

    # A switching factor with a channel no message informs: its frozen belief put host zeros beside
    # device blocks (`_affine_gaussian_belief`, found while probing ML-H10); and the moment
    # statistics of a cluster node scalar-indexed a device belief (ML-H10). Oracle: the host run.
    @testset "ML-H10: EM statistics of a switching factor and a cluster node on a device" begin
        JLArrays.allowscalar(false)
        sched(g) = SequentialSchedule(all_tasks(g))
        b = GraphBuilder()
        variable!(b, :x, 1); variable!(b, :y, 1); variable!(b, :k, 2)
        factor!(b, :switch, SwitchingConstraintFactor((x = 1, y = 1), 2, 1; noise = 0.4))
        factor!(b, :data, DataFactor(:x, [0.8]))
        connect!(b, :switch, :x, :x); connect!(b, :switch, :y, :y); connect!(b, :switch, :k, :k)
        connect!(b, :data, :x, :x; direction = Emitting())
        g = build(b)
        ps = (switch = (A = (x = fill(-0.9, 1, 1), y = ones(1, 1)), b = [-0.3 0.5], logw = [0.2, -0.5]),)
        s = infer!(g, sched(g), ps, (;))[4]
        dg, dp = adapt(JLArray, (g, ps))
        ds = infer!(dg, sched(dg), dp, (;))[4]
        h, d = moment_statistics(s, g, ps, (;)), moment_statistics(ds, dg, dp, (;))
        @test keys(h) == keys(d)
        for k in keys(h)
            @test Array(d[k][2].n) ≈ h[k][2].n && Array(d[k][2].m) ≈ h[k][2].m && Array(d[k][2].S) ≈ h[k][2].S
        end

        b = GraphBuilder()
        plate!(b, :replicas, 3) do p, i
            variable!(p, :x, 1); variable!(p, :y, 1); variable!(p, :k, 2)
            factor!(p, :data, DataFactor(:x, [0.4i]); tie = false)
            connect!(p, :data, :x, :x; direction = Emitting())
            factor!(p, :ydata, DataFactor(:y, [0.1 - 0.3i]); tie = false)
            connect!(p, :ydata, :y, :y; direction = Emitting())
            factor!(p, :transition, SwitchingConstraintFactor((x = 1, y = 1), 2, 1; noise = 0.4, output = :y))
            connect!(p, :transition, :k, :k); connect!(p, :transition, :x, :x); connect!(p, :transition, :y, :y)
        end
        cg = cluster(build(b), :replicas, :cluster, [:transition])
        ps = cluster_parameters(cg, (transition = (A = (x = [-0.9;;],), b = [-0.3 0.5], logw = [0.2, -0.5]),))
        s = MessageStore(cg)
        for _ in 1:3; sweep!(s, cg, plate_schedule(cg), ps, (;)); end
        dg, dp = adapt(JLArray, (cg, ps))
        ds = MessageStore(dg)
        for _ in 1:3; sweep!(ds, dg, plate_schedule(dg), dp, (;)); end
        for batched in (true, false)
            h, d = moment_statistics(s, cg, ps, (;); batched), moment_statistics(ds, dg, dp, (;); batched)
            st, dst = h[(:cluster, :transition)][2], d[(:cluster, :transition)][2]
            @test dst.n ≈ st.n && dst.m ≈ st.m && dst.S ≈ st.S
        end
        hp, dpn = em_step(s, cg, ps, (;)), em_step(ds, dg, dp, (;))
        @test dpn.cluster.transition.b isa JLArray
        @test Array(dpn.cluster.transition.b) ≈ hp.cluster.transition.b
        @test Array(dpn.cluster.transition.logw) ≈ hp.cluster.transition.logw
    end
    @testset "Q29 (LC-H2 follow-up): _improper_split_dual refuses a nested-dual precision" begin
        # stop_gradient now strips every dual layer, so the float check alone let a nested-dual
        # precision with zero partials through; P25's flat path is first-order only.
        D1 = ForwardDiff.Dual{Nothing}
        nested(x) = ForwardDiff.Dual{Nothing}(D1(x, (0f0,)), (D1(0f0, (0f0,)),))
        Λ = nested.(Float32[2 0; 0 0])
        b = GaussianBelief(nested.(Float32[1, 0]), Λ, true)
        @test_throws ArgumentError Lenticulum._improper_split_dual(b)
        # first-order duals keep working
        b1 = GaussianBelief([D1(1f0, (1f0,)), D1(0f0, (0f0,))], D1.(Float32[2 0; 0 0], Ref((0f0,))), true)
        μ, Σ, N = Lenticulum._improper_split_dual(b1)
        @test ForwardDiff.value(μ[1]) ≈ 0.5f0
    end
end
