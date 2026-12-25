# F33: `ImplicitProx(…; evidence = :belief)`. A channel without a belief is free, a Gaussian belief counts
# with its own precision, and several answers are returned as a mixture.
# U(z) = 5(|z|² - 1)² + tilt·xy as an energy network, whose input is αz
struct CircleEnergy <: LuxCore.AbstractLuxLayer
    α::Float64
    tilt::Float64
end
LuxCore.initialparameters(::AbstractRNG, ::CircleEnergy) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::CircleEnergy) = NamedTuple()
(l::CircleEnergy)((x, _), ps, st) = (5 * (sum(abs2, x) / l.α^2 - 1)^2 + l.tilt * x[1] * x[2] / l.α^2, st)

@testset "F33: evidence from the beliefs" begin
    O, U, L = Observed(), Unobserved(), Latent()
    one_node(t, n) = FieldNodes([t], zeros(n, 1), [1.0])
    names = (:a, :b, :c, :d)

    @testset "random Gaussian relations in a graph against the dense joint ($message)" for message in (:gaussian, :mixture, :point)
        rng = Xoshiro(33)
        for trial in 1:12
            dims = rand(rng, 1:2, 4)
            n = sum(dims)
            A = randn(rng, n, n)
            Σ = A * A' ./ n + 0.3I
            t, λ = 0.3, 2.0
            pred = NoisePredictor(AnalyticEps(SCHED, Σ), SCHED)
            f = DiffusionFactor(NamedTuple{names}(Tuple(dims)), pred;
                                prox = ImplicitProx(one_node(t, n); λ, message, tol = 1e-12, evidence = :belief))
            # the relation's exact precision, then each channel's evidence: none, a Gaussian, or data
            J = λ * sigma(SCHED, t)^2 * inv(Symmetric(alpha(SCHED, t)^2 * Σ + sigma(SCHED, t)^2 * I))
            rs = VariationalDiffusion.blockranges(f)
            kinds = trial <= 4 ? fill(trial == 1 ? 0 : 1, 4) : rand(rng, 0:2, 4)
            all(==(2), kinds) && (kinds[1] = 0)
            Λ, η, clamped, value = Matrix(J), zeros(n), falses(n), zeros(n)
            b = GraphBuilder()
            foreach((v, d) -> variable!(b, v, d), names, dims)
            factor!(b, :relation, f)
            # a point sent to a variable that is data would contradict it
            foreach((v, kind) -> kind == 2 ? connect!(b, :relation, v, v; direction = Absorbing()) :
                                             connect!(b, :relation, v, v), names, kinds)
            for (v, d, kind) in zip(names, dims, kinds)
                kind == 0 && continue
                μ, w, r = randn(rng, d), 0.2 .+ 3 .* rand(rng, d), rs[v]
                e = Symbol(:evidence_, v)
                factor!(b, e, kind == 1 ? PriorFactor(v, Gaussian(μ, Matrix(Diagonal(1 ./ w))), _ -> 0) : DataFactor(v, μ))
                kind == 1 ? connect!(b, e, v, v) : connect!(b, e, v, v; direction = Emitting())
                if kind == 1
                    Λ[r, r] += Diagonal(w); η[r] += w .* μ
                else
                    clamped[r] .= true; value[r] .= μ
                end
            end
            g = build(b)
            ps, st = LuxCore.setup(Xoshiro(0), g)
            q, = infer!(g, tree_schedule(g), ps, st)
            free = .!clamped
            Σp = inv(Symmetric(Λ[free, free]))
            z = copy(value)
            z[free] = Σp * (η[free] - Λ[free, clamped] * value[clamped])
            for (v, kind) in zip(names, kinds)
                kind == 2 && continue                                   # the variable is data
                message === :point && kind == 1 && continue             # a point dominates the prior beside it
                r, s = rs[v], cumsum(free)[rs[v]]
                if message === :point
                    @test q[v].value ≈ z[r] atol = 1e-8
                else
                    p = q[v] isa MixtureBelief ? only(q[v].components) : q[v]
                    @test belief_mean(p) ≈ z[r] atol = 1e-8
                    @test belief_cov(p) ≈ Σp[s, s] rtol = 1e-8
                end
            end
        end
    end

    @testset "random relations with several branches against the exact mixture" begin
        rng = Xoshiro(34)
        several = 0
        for trial in 1:12
            # The energy at one node is λσ²/α² (-log p_t(αz)); this λ makes the factor 1, so exp(-U) is a mixture of Gaussians
            # around μ with variance v. Channel a is Gaussian evidence, b is free, c is the target.
            t, s = 0.05, 0.05
            α, σ = alpha(SCHED, t), sigma(SCHED, t)
            K = 3
            μ = vcat(0.3 .* randn(rng, 1, K), randn(rng, 1, K), reshape([-2.0, 0.0, 2.0] .+ 0.3 .* randn(rng, K), 1, K))
            pred = NoisePredictor(GaussianMixtureEps(SCHED, μ; s), SCHED)
            f = DiffusionFactor((a = 1, b = 1, c = 1), pred;
                prox = ImplicitProx(one_node(t, 3); λ = α^2 / σ^2, message = :mixture, tol = 1e-11, evidence = :belief,
                                    nstarts = 60, spread = 2.0))
            v = s^2 + σ^2 / α^2
            w, m = 4 + 4rand(rng), 0.3randn(rng)
            ps, st = LuxCore.setup(Xoshiro(0), f)
            p = Polarity((a = O, b = L, c = U))
            msg, = Mycelium.factor_message(f, :c, p, (a = Gaussian([m], [1 / w;;]),), TrivialBelief(), ps, st)
            overlap = exp.(-(μ[1, :] .- m) .^ 2 ./ (2(v + 1 / w)))
            exact = overlap ./ sum(overlap)
            comps = msg.components
            order = sortperm([belief_mean(c)[1] for c in comps])
            @test length(comps) == K
            @test [belief_mean(comps[k])[1] for k in order] ≈ sort(μ[3, :]) atol = 1e-6
            @test mixture_weights(msg)[order] ≈ exact[sortperm(μ[3, :])] rtol = 1e-5
            @test all(c -> isapprox(belief_cov(c)[1], v; rtol = 1e-5), comps)
            several += count(>(0.05), exact) > 1
        end
        @test several >= 6
    end

    @testset "sensor on a circle, inserted and deleted" begin
        # the relation is flat along the circle, and the sensor's intersections are (0.5, ±√0.75) exactly
        t = 0.05
        pred = NoisePredictor(EnergyNetwork(CircleEnergy(alpha(SCHED, t), 0.0)), SCHED; ad = AutoForwardDiff())
        nodes = one_node(t, 2)
        function circle(evidence, sensor)
            b = GraphBuilder()
            foreach(v -> variable!(b, v, 1), (:x, :y))
            factor!(b, :circle, DiffusionFactor((x = 1, y = 1), pred; prox = ImplicitProx(nodes; message = :mixture, evidence, λ = (alpha(SCHED, t) / sigma(SCHED, t))^2)))
            foreach(v -> connect!(b, :circle, v, v), (:x, :y))
            factor!(b, :sensor, PriorFactor(:x, sensor, _ -> 0))
            connect!(b, :sensor, :x, :x)
            return build(b)
        end
        solve(g) = first(infer!(g, tree_schedule(g), LuxCore.setup(Xoshiro(0), g)...))
        g = circle(:belief, Gaussian([0.5], [0.01;;]))
        q = solve(g)
        y = sort([belief_mean(c)[1] for c in q[:y].components])
        @test length(y) == 2
        @test y ≈ [-sqrt(0.75), sqrt(0.75)] atol = 1e-6
        @test mixture_weights(q[:y]) ≈ [0.5, 0.5] atol = 1e-6
        # without the sensor every point of the circle is an answer, which is no mixture
        @test_throws ArgumentError solve(build(remove_factor!(GraphBuilder(g), :sensor)))
    end

    @testset "improper components: the message has the moments of the mixture" begin
        # on a tilted circle the two answers for x differ, and x is held by its own evidence only
        t = 0.05
        pred = NoisePredictor(EnergyNetwork(CircleEnergy(alpha(SCHED, t), 0.5)), SCHED; ad = AutoForwardDiff())
        f = DiffusionFactor((x = 1, y = 1), pred; prox = ImplicitProx(one_node(t, 2); message = :mixture,
            evidence = :belief, λ = (alpha(SCHED, t) / sigma(SCHED, t))^2))
        ps, st = LuxCore.setup(Xoshiro(0), f)
        p = Polarity((x = U, y = L))
        sensor = Gaussian([0.3], [0.1;;])
        post, = LenticulumCore.invert(first(LenticulumCore.assemble(f, p, ps, st)), sensor, (;), ps, st)
        msg, = Mycelium.factor_message(f, :x, p, (;), sensor, ps, st)
        w, m, v = mixture_weights(post), [belief_mean(c)[1] for c in post.components], [belief_cov(c)[1] for c in post.components]
        @test length(m) == 2 && abs(m[1] - m[2]) > 0.05
        @test msg isa GaussianBelief
        both = combine(sensor, msg)
        @test belief_mean(both)[1] ≈ sum(w .* m) rtol = 1e-8
        @test belief_cov(both)[1] ≈ sum(w .* (v .+ m .^ 2)) - sum(w .* m)^2 rtol = 1e-8
    end

    @testset "what the solver cannot use as evidence throws" begin
        pred = NoisePredictor(AnalyticEps(SCHED, Matrix(1.0I, 3, 3)), SCHED)
        make(message) = DiffusionFactor((x = 2, y = 1), pred;
            prox = ImplicitProx(one_node(0.3, 3); λ = 2.0, message, evidence = :belief))
        f = make(:gaussian)
        ps, st = LuxCore.setup(Xoshiro(0), f)
        p = Polarity((x = O, y = U))
        correlated = Gaussian(zeros(2), [1.0 0.5; 0.5 1.0])
        message(f, inputs, π = TrivialBelief()) = first(Mycelium.factor_message(f, :y, p, inputs, π, ps, st))
        @test_throws "correlated" message(f, (x = correlated,))
        @test_throws "message = :mixture" message(f, (x = MixtureBelief([Gaussian(zeros(2), Matrix(1.0I, 2, 2))]),))
        @test_throws ArgumentError ImplicitProx(one_node(0.3, 3); evidence = :other)
        # on the target the correlation is divided out again, but a posterior would need it
        px = Polarity((x = U, y = O))
        inputs = (y = DiracBelief([0.4]),)
        a = first(Mycelium.factor_message(f, :x, px, inputs, correlated, ps, st))
        b = first(Mycelium.factor_message(f, :x, px, inputs, TrivialBelief(), ps, st))
        @test a.Λ ≈ b.Λ rtol = 1e-8
        @test a.η ≈ b.η atol = 1e-8
        lens, = LenticulumCore.assemble(f, px, ps, st)
        @test_throws "correlated" LenticulumCore.invert(lens, correlated, inputs, ps, st)
        # a point with nothing to hold it: a maximum between two branches is refused
        two = DiffusionFactor((x = 1, y = 1), NoisePredictor(GaussianMixtureEps(SCHED, [0.0 0.0; -1.0 1.0]; s = 0.2), SCHED);
                              prox = ImplicitProx(one_node(0.05, 2); evidence = :belief))
        ps2, st2 = LuxCore.setup(Xoshiro(0), two)
        @test_throws "stable" Mycelium.factor_message(two, :y, p, (x = DiracBelief([0.0]),), TrivialBelief(), ps2, st2)
        z, = Mycelium.factor_message(two, :y, p, (x = DiracBelief([0.0]),), DiracBelief([0.5]), ps2, st2)
        @test z.value ≈ [1.0] atol = 1e-6                              # the prior's point is the start only
    end

    @testset "Gaussian evidence that is flat in some direction" begin
        root(Λ) = VariationalDiffusion._root_precision(GaussianBelief(zeros(eltype(Λ), size(Λ, 1)), Λ), axes(Λ, 1), :x, false)
        @test root([4.0 0.0; 0.0 0.0]) == [2, 0]
        @test root(zeros(2, 2)) == [0, 0]
        for T in (Float32, Float64)                                    # rounding of a rotation and back
            c, s = cosd(T(30)), sind(T(30))
            Q = [c -s; s c]
            Λ = Q' * (Q * Diagonal(T[2, 3]) * Q') * Q
            @test root(Λ) ≈ sqrt.(T[2, 3])
            @test eltype(root(Λ)) == T
            @test_throws "correlated" root(T[2 1e-3; 1e-3 3])
        end
        @test_throws "correlated" root([4.0 1e-3; 1e-3 0.0])

        # random relations in a graph, against the dense joint: x is evidence of precision (w, 0) or (0, 0)
        rng = Xoshiro(36)
        for observed in (true, false), w in (0.0, 0.7, 5.0), T in (Float32, Float64)
            A = randn(rng, 3, 3)
            Σ = A * A' ./ 3 + 0.3I
            t, λ, m = 0.3, 2.0, randn(rng)
            δ = T == Float32 ? 1e-4 : 1e-8                          # the solver works in the evidence's type
            f = DiffusionFactor((x = 2, y = 1), NoisePredictor(AnalyticEps(SCHED, Σ), SCHED);
                                prox = ImplicitProx(one_node(t, 3); λ, message = :gaussian, tol = T == Float32 ? 1e-5 : 1e-12, evidence = :belief))
            J = λ * sigma(SCHED, t)^2 * inv(Symmetric(alpha(SCHED, t)^2 * Σ + sigma(SCHED, t)^2 * I))
            flat = GaussianBelief(T[w * m, 0], T[w 0; 0 0])
            w32, η32 = Float64(flat.Λ[1, 1]), Float64(flat.η[1])
            post = inv(Symmetric(J + Diagonal([w32, 0, 0])))
            z = post * [η32, 0, 0]
            if observed
                b = GraphBuilder()
                foreach((v, d) -> variable!(b, v, d), (:x, :y), (2, 1))
                factor!(b, :relation, f)
                factor!(b, :sensor, PriorFactor(:x, flat, _ -> 0))
                foreach(v -> connect!(b, :relation, v, v), (:x, :y))
                connect!(b, :sensor, :x, :x)
                g = build(b)
                q, = infer!(g, tree_schedule(g), LuxCore.setup(Xoshiro(0), g)...)
                @test belief_mean(q[:y]) ≈ z[3:3] atol = δ
                @test belief_cov(q[:y]) ≈ post[3:3, 3:3] rtol = δ
                @test belief_mean(q[:x]) ≈ z[1:2] atol = δ
                @test belief_cov(q[:x]) ≈ post[1:2, 1:2] rtol = δ
            else                                                       # as the target's own evidence
                ps, st = LuxCore.setup(Xoshiro(0), f)
                p = Polarity((x = U, y = L))
                lens, = LenticulumCore.assemble(f, p, ps, st)
                own, = LenticulumCore.invert(lens, flat, (;), ps, st)
                @test belief_mean(own) ≈ z[1:2] atol = δ
                @test belief_cov(own) ≈ post[1:2, 1:2] rtol = δ
                g = implicit_factor_pullback(f, p, (;), flat, (x = [1.0, 0.0],), ps, st)
                @test g.prior ≈ [w32 * post[1, 1], 0] atol = δ                 # dz/d(anchor) = ΣD
            end
        end
        f = DiffusionFactor((x = 2, y = 1), NoisePredictor(AnalyticEps(SCHED, Matrix(1.0I, 3, 3)), SCHED);
                            prox = ImplicitProx(one_node(0.3, 3); λ = 2.0, message = :gaussian, evidence = :belief))
        ps, st = LuxCore.setup(Xoshiro(0), f)
        message(b) = Mycelium.factor_message(f, :y, Polarity((x = O, y = U)), (x = b,), TrivialBelief(), ps, st)
        @test_throws "negative" message(GaussianBelief([1.0, 0.0], [4.0 0.0; 0.0 -1.0]))
        @test_throws "linear" message(GaussianBelief([1.0, 1.0], [4.0 0.0; 0.0 0.0]))
    end

    @testset "the pullback uses the beliefs' precisions" begin
        pred = NoisePredictor(AnalyticEps(SCHED, [1.0 0.6; 0.6 1.0]), SCHED)
        f = DiffusionFactor((x = 1, y = 1), pred; prox = ImplicitProx(one_node(0.3, 2); λ = 2.0, tol = 1e-13, evidence = :belief))
        ps, st = LuxCore.setup(Xoshiro(0), f)
        p = Polarity((x = O, y = U))
        y(m, r) = first(implicit_solution(f, p, (x = Gaussian([m], [1 / r^2;;]),), TrivialBelief(), ps, st)).z[2]
        g = implicit_factor_pullback(f, p, (x = Gaussian([0.7], [1 / 1.3^2;;]),), TrivialBelief(), (y = [1.0],), ps, st)
        h = 1e-5
        @test only(g.inputs.x) ≈ (y(0.7 + h, 1.3) - y(0.7 - h, 1.3)) / 2h rtol = 1e-6
        @test g.precisions.x ≈ (y(0.7, 1.3 + h) - y(0.7, 1.3 - h)) / 2h rtol = 1e-6
        @test g.precisions.y == 0
    end
end
