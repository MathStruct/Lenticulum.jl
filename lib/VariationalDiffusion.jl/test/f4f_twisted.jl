# F4f, F55: samples under soft evidence (the twisted diffusion sampler), against the exact posterior of Gaussian mixtures.
@testset "F4f: samples under soft evidence" begin
    # the posterior of Σ wₖ N(μₖ, s² I) times exp(-½ Σ ρᵢ²(xᵢ - yᵢ)²), component by component
    function posterior(w, μ, s, y, ρ)
        V = 1 ./ (1 / s^2 .+ ρ .^ 2)
        l = [log(w[k]) - sum(ρ .^ 2 .* (y .- μ[:, k]) .^ 2 ./ (1 .+ ρ .^ 2 .* s^2)) / 2 for k in eachindex(w)]
        p = exp.(l .- maximum(l))
        return (p ./ sum(p), V .* (μ ./ s^2 .+ ρ .^ 2 .* y), V)
    end
    nearest_(μ, Z) = [argmin(vec(sum(abs2, μ .- z; dims = 1))) for z in eachcol(Z)]
    nodes(d) = FieldNodes([0.01], zeros(d, 1), [1.0])

    @testset "random mixtures, d = $d, trial $trial" for d in (1, 2, 4), trial in 1:3
        rng = Xoshiro(100d + trial)
        K, s = 4, 0.15
        μ = randn(rng, d, K)
        d == 1 && (μ = [-1.5 -0.5 0.6 1.6] .+ 0.2 .* randn(rng, 1, K))
        w = normalize(0.3 .+ rand(rng, K), 1)
        mix = GaussianMixtureEps(SCHED, μ; s, weights = w)
        m = ImplicitDiffusion(NoisePredictor(mix, SCHED), nodes(d))
        ps, st = LuxCore.setup(Xoshiro(0), mix)
        # evidence of random strength, some coordinates without any
        ρ = [i > 1 && rand(rng) < 0.3 ? 0.0 : exp(2rand(rng) - 0.5) for i in 1:d]
        y = 0.8 .* randn(rng, d)
        p, c, V = posterior(w, μ, s, y, ρ)
        n = 4000
        Z, _ = implicit_sample(m, y, ρ, ps, st; n, twisted = true, rng = Xoshiro(trial))
        @test size(Z) == (d, n)
        near = nearest_(c, Z)
        # a component's draws can be nearer to another one, so the exact shares are counted on exact draws too
        exact = reduce(hcat, [c[:, searchsortedfirst(cumsum(p), min(rand(rng), sum(p) - 1e-12))] .+ sqrt.(V) .* randn(rng, d) for _ in 1:n])
        near2 = nearest_(c, exact)
        share(a) = [mean(==(k), a) for k in 1:K]
        @test sum(abs, share(near) .- share(near2)) / 2 < 0.06
        @test vec(mean(Z; dims = 2)) ≈ c * p atol = 0.08
        C = sum(p[k] .* (Diagonal(V) .+ (c[:, k] .- c * p) * (c[:, k] .- c * p)') for k in 1:K)
        @test cov(Z') ≈ C atol = 0.08 * (1 + norm(C))
    end

    @testset "against the model's own reverse process, reweighted, in few steps" begin
        # with 8 steps the reverse process is not the mixture any more; the twisted draws must follow it all the same
        mix = GaussianMixtureEps(SCHED, [-1.0 0.2 1.2]; s = 0.2, weights = [0.5, 0.2, 0.3])
        m = ImplicitDiffusion(NoisePredictor(mix, SCHED), nodes(1))
        ps, st = LuxCore.setup(Xoshiro(0), mix)
        for (y, ρ) in ((0.5, 1.5), (-0.4, 3.0))
            P, _ = implicit_sample(m, [0.0], [0.0], ps, st; n = 100_000, steps = 8, rng = Xoshiro(1))
            w = exp.(-ρ^2 .* (vec(P) .- y) .^ 2 ./ 2)
            Z, _ = implicit_sample(m, [y], [ρ], ps, st; n = 20_000, steps = 8, twisted = true, rng = Xoshiro(2))
            for a in (-0.8, -0.3, 0.2, 0.7, 1.2)
                @test mean(<(a), Z) ≈ sum(w[vec(P) .< a]) / sum(w) atol = 0.02
            end
        end
    end

    @testset "a network, batched or not, and Float32" begin
        mix = GaussianMixtureEps(SCHED, [-1.0 1.0; 0.0 0.5]; s = 0.2)
        ps, st = LuxCore.setup(Xoshiro(0), mix)
        exact = ImplicitDiffusion(NoisePredictor(mix, SCHED), nodes(2))
        # a trained network is not needed for consistency of the derivative paths: an energy network against the same without `batched`
        net = EnergyNetwork(Lux.Chain(Lux.Dense(2 => 8, tanh), Lux.Dense(8 => 1)))
        pred = NoisePredictor(net, SCHED; input = (x, t) -> x, ad = AutoForwardDiff())
        θ, sθ = LuxCore.setup(Xoshiro(1), pred)
        θ = Lux.f64(θ)
        a, _ = implicit_sample(ImplicitDiffusion(pred, nodes(2)), [0.3, 0.0], [2.0, 0.0], θ, sθ; n = 5, steps = 6, twisted = true, rng = Xoshiro(3))
        b, _ = implicit_sample(ImplicitDiffusion(pred, nodes(2); batched = true), [0.3, 0.0], [2.0, 0.0], θ, sθ; n = 5, steps = 6, twisted = true, rng = Xoshiro(3))
        @test a ≈ b
        s32 = VPSDE(βmin = 0.1f0, βmax = 20f0)
        mix32 = GaussianMixtureEps(s32, Float32[-1 1; 0 0.5]; s = 0.2f0)
        p32, t32 = LuxCore.setup(Xoshiro(0), mix32)
        m32 = ImplicitDiffusion(NoisePredictor(mix32, s32), FieldNodes([0.01f0], zeros(Float32, 2, 1), [1f0]))
        Z, _ = implicit_sample(m32, Float32[0.3, 0], Float32[2, 0], p32, t32; n = 2000, twisted = true, rng = Xoshiro(4))
        @test eltype(Z) == Float32
        W, _ = implicit_sample(exact, [0.3, 0], [2.0, 0], ps, st; n = 2000, twisted = true, rng = Xoshiro(5))
        @test vec(mean(Z; dims = 2)) ≈ vec(mean(W; dims = 2)) atol = 0.1
    end

    @testset "hard clamps, d = $d, trial $trial" for d in (2, 4), trial in 1:4
        rng = Xoshiro(200d + trial)
        K, s = 4, 0.15
        μ = randn(rng, d, K)
        μ[1, 2] = μ[1, 1] + 0.2                        # two components share the clamp
        w = normalize(0.3 .+ rand(rng, K), 1)
        mix = GaussianMixtureEps(SCHED, μ; s, weights = w)
        m = ImplicitDiffusion(NoisePredictor(mix, SCHED), nodes(d); batched = iseven(trial))
        ps, st = LuxCore.setup(Xoshiro(0), mix)
        # the first coordinate clamped where the data are, one more with soft evidence when trial > 2; a clamp far outside
        # the data needs many more chains (`sampler.md` §6)
        ρ = [Inf; [i == 2 && trial > 2 ? 1.5 : 0.0 for i in 2:d]]
        y = [μ[1, 1] + s * randn(rng); 0.5 .* randn(rng, d - 1)]
        # exact: the clamp is the limit of a very sharp Gaussian, which leaves N(μ₁ₖ; y₁, s²) in the weights
        l = [log(w[k]) - (y[1] - μ[1, k])^2 / (2s^2) - sum(ρ[2:end] .^ 2 .* (y[2:end] .- μ[2:end, k]) .^ 2 ./ (1 .+ ρ[2:end] .^ 2 .* s^2)) / 2 for k in 1:K]
        p = exp.(l .- maximum(l)); p ./= sum(p)
        V = 1 ./ (1 / s^2 .+ ρ[2:end] .^ 2)
        c = V .* (μ[2:end, :] ./ s^2 .+ ρ[2:end] .^ 2 .* y[2:end])
        Z, _ = implicit_sample(m, y, ρ, ps, st; n = 4000, steps = 200, twisted = true, rng = Xoshiro(trial))
        @test all(==(y[1]), Z[1, :])
        C = Diagonal(V) + sum(p[k] .* (c[:, k] .- c * p) * (c[:, k] .- c * p)' for k in 1:K)
        @test vec(mean(Z[2:end, :]; dims = 2)) ≈ c * p atol = 0.1
        @test cov(Z[2:end, :]') ≈ C atol = 0.1 * (1 + norm(C))
    end

    @testset "what is refused" begin
        mix = GaussianMixtureEps(SCHED, [-1.0 1.0]; s = 0.2)
        m = ImplicitDiffusion(NoisePredictor(mix, SCHED), nodes(1))
        ps, st = LuxCore.setup(Xoshiro(0), mix)
        @test_throws "twisted = true" implicit_sample(m, [0.3], [1.0], ps, st)
        @test_throws "does not combine" implicit_sample(m, [0.3], [1.0], ps, st; twisted = true, resample = 1)
        @test_throws "not a product" implicit_sample(ProductRelation(m, m), [0.3], [1.0], (ps, ps), (st, st); twisted = true)
    end
end
