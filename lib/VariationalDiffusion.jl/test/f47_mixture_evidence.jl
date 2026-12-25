# F47: a mixture as evidence for a `DiffusionFactor`. The answers to all of its components form one mixture, weighted by
# their evidence.
# the energy ½x'S⁻¹x as a network
struct GaussianEnergy <: LuxCore.AbstractLuxLayer
    S::Matrix{Float64}
end
LuxCore.initialparameters(::AbstractRNG, ::GaussianEnergy) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::GaussianEnergy) = NamedTuple()
(l::GaussianEnergy)((x, _), ps, st) = (dot(vec(x), l.S \ vec(x)) / 2, st)

@testset "F47: a mixture as evidence" begin
    O, U, L = Observed(), Unobserved(), Latent()
    one_node(t, n) = FieldNodes([t], zeros(n, 1), [1.0])
    normal_logpdf(x, m, S) = -(logdet(S) + dot(x - m, S \ (x - m)) + length(x) * log(2π)) / 2
    diagonal(m, w) = Gaussian(m, Matrix(Diagonal(1 ./ w)))
    # the density of a mixture of Gaussians at a point
    density(b::MixtureBelief, x) = sum(w * exp(normal_logpdf(x, belief_mean(c), belief_cov(c))) for (w, c) in zip(mixture_weights(b), b.components))

    @testset "random Gaussian relations against the exact mixture" begin
        rng = Xoshiro(471)
        for trial in 1:12
            A = randn(rng, 5, 5)
            Σ = A * A' ./ 5 + 0.3I
            t, λ = 0.3, 2.0
            α, σ = alpha(SCHED, t), sigma(SCHED, t)
            f = DiffusionFactor((a = 2, b = 1, c = 2), NoisePredictor(EnergyNetwork(GaussianEnergy(α^2 * Σ + σ^2 * I)), SCHED; ad = AutoForwardDiff());
                                prox = ImplicitProx(one_node(t, 5); λ, message = :mixture, tol = 1e-12, evidence = :belief, nstarts = 2))
            J = λ * σ^2 * inv(Symmetric(α^2 * Σ + σ^2 * I))
            ps, st = LuxCore.setup(Xoshiro(0), f)
            # mixtures on a (two or three components) and b (Gaussians and points), a mixture on the target for `invert`
            comp(d) = (randn(rng, d), 0.2 .+ 3 .* rand(rng, d))
            as, bs, cs = [comp(2) for _ in 1:rand(rng, 2:3)], [comp(1) for _ in 1:2], [comp(2) for _ in 1:2]
            points = trial > 6                                         # then the first component of b is a point
            wa, wb, wc = (w -> w ./ sum(w)).((rand(rng, length(as)), rand(rng, 2), rand(rng, 2)))
            bb = [points && k == 1 ? DiracBelief(m) : diagonal(m, w) for (k, (m, w)) in enumerate(bs)]
            inputs = (a = MixtureBelief([diagonal(m, w) for (m, w) in as], wa), b = MixtureBelief(Vector{LenticulumCore.AbstractBelief}(bb), wb))
            own = MixtureBelief([diagonal(m, w) for (m, w) in cs], wc)
            p = Polarity((a = O, b = O, c = U))
            # exact: the relation N(0, J⁻¹) seen at (a, b[, c]) with the errors of the evidence
            S = inv(Symmetric(J))
            function exact(own)
                comps, logw = Any[], Float64[]
                for (i, (ma, va)) in enumerate(as), (j, (mb, vb)) in enumerate(bs), (k, (mc, vc)) in enumerate(own ? cs : [([], [])])
                    y = Float64[ma; mb; mc]
                    H = Matrix(1.0I, 5, 5)[1:length(y), :]
                    R = Diagonal(Float64[1 ./ va; points && j == 1 ? 0.0 : 1 / vb[1]; 1 ./ vc])
                    T = Symmetric(H * S * H' + R)
                    G = S * H' / T
                    push!(comps, Gaussian((G * y)[4:5], Matrix(Symmetric((S - G * H * S)[4:5, 4:5]))))
                    push!(logw, log(wa[i]) + log(wb[j]) + (own ? log(wc[k]) : 0.0) + normal_logpdf(y, zeros(length(y)), T))
                end
                return MixtureBelief([c for c in comps], exp.(logw .- maximum(logw)))
            end
            msg, = Mycelium.factor_message(f, :c, p, inputs, TrivialBelief(), ps, st)
            lens, = LenticulumCore.assemble(f, p, ps, st)
            post, = LenticulumCore.invert(lens, own, inputs, ps, st)
            @test length(msg.components) == 2length(as) && length(post.components) == 4length(as)
            for _ in 1:5
                x = randn(rng, 2)
                @test density(msg, x) ≈ density(exact(false), x) rtol = 1e-8
                @test density(post, x) ≈ density(exact(true), x) rtol = 1e-8
            end
            # a message leaves the target's own mixture out, and divides its own Gaussian out
            alone, = Mycelium.factor_message(f, :c, p, inputs, own, ps, st)
            @test density(alone, [0.1, 0.2]) ≈ density(msg, [0.1, 0.2]) rtol = 1e-10
            held, = Mycelium.factor_message(f, :c, p, inputs, diagonal(cs[1]...), ps, st)
            @test sum(mixture_weights(held)) ≈ 1
            @test density(held, [0.1, 0.2]) ≈ density(msg, [0.1, 0.2]) rtol = 1e-7
        end
    end

    @testset "two relations in a row: branches of the first are the evidence of the second" begin
        t, s = 0.05, 0.05
        α, σ = alpha(SCHED, t), sigma(SCHED, t)
        v = s^2 + σ^2 / α^2
        rng = Xoshiro(472)
        relation(μ, names) = DiffusionFactor(NamedTuple{names}((1, 1)), NoisePredictor(GaussianMixtureEps(SCHED, μ; s), SCHED);
            prox = ImplicitProx(one_node(t, 2); λ = α^2 / σ^2, message = :mixture, tol = 1e-11, evidence = :belief, nstarts = 40, spread = 2.0))
        for trial in 1:4
            # x near 0 goes with y near ±1, and y near ±1 with several z, all with random offsets
            μ₁ = vcat(0.2 .* randn(rng, 1, 2), [-1.0 1.0] .+ 0.05 .* randn(rng, 1, 2))
            μ₂ = vcat([-1.0 1.0 1.0] .+ 0.2 .* randn(rng, 1, 3), [-2.0 0.0 2.0] .+ 0.2 .* randn(rng, 1, 3))
            m, w = 0.2randn(rng), 8.0
            b = GraphBuilder()
            foreach(n -> variable!(b, n, 1), (:x, :y, :z))
            factor!(b, :sensor, PriorFactor(:x, diagonal([m], [w]), _ -> 0)); connect!(b, :sensor, :x, :x)
            factor!(b, :first, relation(μ₁, (:x, :y))); foreach(n -> connect!(b, :first, n, n), (:x, :y))
            factor!(b, :second, relation(μ₂, (:y, :z))); foreach(n -> connect!(b, :second, n, n), (:y, :z))
            g = build(b)
            ps, st = LuxCore.setup(Xoshiro(0), g)
            q, = infer!(g, tree_schedule(g), ps, st)
            n(x, μ, V) = exp(-(x - μ)^2 / 2V) / sqrt(V)
            weight = [n(m, μ₁[1, i], v + 1 / w) * n(μ₁[2, i], μ₂[1, j], 2v) for i in 1:2, j in 1:3]
            exact = vec(sum(weight; dims = 1)) ./ sum(weight)
            means = [belief_mean(c)[1] for c in q[:z].components]
            near = [argmin(abs.(μ₂[2, :] .- z)) for z in means]
            @test [sum(mixture_weights(q[:z])[near .== j]) for j in 1:3] ≈ exact rtol = 1e-4 atol = 1e-6
            heavy = mixture_weights(q[:z]) .> 1e-3
            @test all(abs.(means .- μ₂[2, near])[heavy] .< 1e-4)
            # and back: the first relation gets a mixture on y from the second one
            Λ = w + 1 / v
            back = vec(sum(weight; dims = 2)) ./ sum(weight)
            wx, mx = mixture_weights(q[:x]), [belief_mean(c)[1] for c in q[:x].components]
            @test sum(wx .* mx) ≈ sum(back .* (w * m .+ μ₁[1, :] ./ v) ./ Λ) atol = 1e-4
        end
    end

    @testset "what has no answer throws, and nothing is clamped at 0 in silence" begin
        pred = NoisePredictor(GaussianMixtureEps(SCHED, [0.0 0.0; -1.0 1.0]; s = 0.3), SCHED)
        two = MixtureBelief([diagonal([-1.0], [4.0]), diagonal([1.0], [4.0])])
        p = Polarity((x = O, y = U))
        function message(evidence, message, b; pred = pred)
            f = DiffusionFactor((x = 1, y = 1), pred; prox = ImplicitProx(one_node(0.05, 2); evidence, message))
            return Mycelium.factor_message(f, :y, p, (x = b,), TrivialBelief(), LuxCore.setup(Xoshiro(0), f)...)
        end
        for kind in (:point, :gaussian, :mixture)
            @test_throws "no mean" message(:polarity, kind, two)
        end
        @test_throws "no mean" message(:polarity, :point, SampleBelief([[0.1], [0.3]]))
        @test_throws "message = :mixture" message(:belief, :gaussian, two)
        @test_throws "needs a predictor with an energy" message(:belief, :mixture, two; pred = NoisePredictor(AnalyticEps(SCHED, Matrix(1.0I, 2, 2)), SCHED))
        @test_throws "improper" message(:belief, :mixture, MixtureBelief([GaussianBelief([0.0], [0.0;;]), GaussianBelief([1.0], [1.0;;])]))
        @test_throws "only Gaussians" message(:belief, :mixture, MixtureBelief([two, two]))
        # a component without weight costs nothing, and one component is the plain query
        one, = message(:belief, :mixture, MixtureBelief([diagonal([0.3], [4.0]), GaussianBelief([0.0], [0.0;;])], [1.0, 0.0]))
        plain, = message(:belief, :mixture, diagonal([0.3], [4.0]))
        @test length(one.components) == length(plain.components)
        @test density(one, [0.9]) ≈ density(plain, [0.9]) rtol = 1e-10
        red = DiffusionFactor((x = 1, y = 1), pred)
        @test_throws "no mean" Mycelium.factor_message(red, :y, p, (x = two,), TrivialBelief(), LuxCore.setup(Xoshiro(0), red)...)
    end
end
