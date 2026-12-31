# Q58: precise evidence in Float32 with the default tolerance, against closed forms in Float64 (`implicit.md` §10).
@testset "Q58: precise evidence in Float32" begin
    ε = eps(Float32)
    t = 0.1f0
    schedule(T) = VPSDE(βmin = T(0.1f0), βmax = T(20))
    # One Gaussian component: the field is κ(z - μ), with κ from the Float64 schedule, so the root is a weighted mean.
    function gaussian_relation(μ; λ = 2.0f0, s = 0.2f0)
        n = length(μ)
        pred = NoisePredictor(GaussianMixtureEps(schedule(Float32), reshape(μ, n, 1); s), schedule(Float32))
        m = ImplicitDiffusion(pred, FieldNodes([t], zeros(Float32, n, 1), [1.0f0]); λ)
        S, τ = schedule(Float64), Float64(t)
        κ = Float64(λ) * sigma(S, τ)^2 / (alpha(S, τ)^2 * Float64(s)^2 + sigma(S, τ)^2)
        return (m, (μ = reshape(μ, n, 1),), NamedTuple(), κ)
    end
    root(κ, μ, z₀, ρ) = (w = Float64.(ρ) .^ 2; (κ .* Float64.(μ) .+ w .* Float64.(z₀)) ./ (κ .+ w))
    bound(z) = 30ε * (1 + norm(z))
    residual_at(m, z, z₀, ρ, ps, st) = norm(first(implicit_residual(m, z, z₀, ρ, ps, st))[.!isinf.(ρ)])
    # the first coordinate to the last digits, the others to the tolerance over a curvature of order 1
    function check(sol, exact, z₀)
        @test sol.converged && sol.stable && eltype(sol.z) == Float32
        @test abs(sol.z[1] - exact[1]) <= 4ε * max(abs(exact[1]), abs(z₀[1]))
        @test sol.z ≈ exact atol = 3e-5
    end

    @testset "a Gaussian prior, independent coordinates, $method" for method in (:trust_region, :newton)
        rng = Xoshiro(58)
        above, refused = 0, 0
        for w in (300, 1e4, 1e6), _ in 1:4
            # precise, free, weak evidence, hard clamp
            μ, z₀ = Float32.(randn(rng, 4)), Float32[0.5 + rand(rng), randn(rng), randn(rng), 0.3]
            ρ = Float32[sqrt(w), 0, 0.7, Inf]
            m, ps, st, κ = gaussian_relation(μ)
            exact = root(κ, μ, z₀, ρ); exact[4] = z₀[4]
            sol, _ = implicit_infer(m, z₀, ρ, ps, st; method)
            check(sol, exact, z₀)
            @test sol.residual == residual_at(m, sol.z, z₀, ρ, ps, st)       # reported in full, though it did not decide
            above += sol.residual > bound(sol.z)
            # an explicit tolerance is met by the whole residual, also when it is the default's value
            tol = default_tolerance(m, z₀, ps)
            strict, _ = implicit_infer(m, z₀, ρ, ps, st; method, tol)
            @test !strict.converged || strict.residual <= 1.0001 * bound(strict.z)
            refused += !strict.converged
            @test first(implicit_infer(m, z₀, ρ, ps, st; method, tol, evidence_ulps = 2)).converged
        end
        @test above > 0 && refused > 0                                       # the case of the problem did occur
    end

    @testset "a correlated linear field, without an energy" begin
        rng = Xoshiro(59)
        for w in (300, 1e4, 1e6), _ in 1:4
            B = randn(rng, 3, 3)
            A = Float32.(B * B' ./ 4 + I)
            A = (A + A') / 2
            z₀, ρ = Float32[0.5 + rand(rng), randn(rng), randn(rng)], Float32[sqrt(w), 0, 0.7]
            W = Diagonal(Float64.(ρ) .^ 2)
            sol, _ = implicit_infer(RidgeTestField(A), z₀, ρ, (;), (;))
            check(sol, (Float64.(A) + W) \ (W * Float64.(z₀)), z₀)
        end
    end

    @testset "an error on another coordinate is refused, then solved, $method" for method in (:trust_region, :newton)
        w = 1.0f6
        # the second relation holds its free coordinate weakly
        for (λ, δ) in ((2.0f0, 1.0f-4), (0.02f0, 1.0f-2))
            μ, z₀, ρ = Float32[0.2, -0.6], Float32[0.7, 0.4], Float32[sqrt(w), 0]
            m, ps, st, κ = gaussian_relation(μ; λ)
            solve(z; kw...) = first(implicit_infer(m, z₀, ρ, ps, st; z_init = z, method, kw...))
            sol = solve(z₀)
            @test sol.converged && solve(sol.z; maxiters = 0).converged
            wrong = sol.z .+ Float32[0, δ]
            bad = solve(wrong; maxiters = 0)
            @test !bad.converged && bad.z == wrong
            @test bad.residual < 2ε * w * norm(wrong)                        # one norm with the same allowance would have taken it
            again = solve(wrong)
            @test again.converged
            @test abs(again.z[2] - μ[2]) <= 2 * bound(again.z) / κ           # a free coordinate goes to the prior's mean
            # nor may the precise coordinate itself be off by more than its rounding
            off = sol.z .* Float32[1 + 10ε, 1]
            @test !solve(off; maxiters = 0).converged
        end
    end

    @testset "many queries, $method" for method in (:trust_region, :newton)
        rng = Xoshiro(60)
        μ, ρ = Float32[0.2, -0.6], Float32[1000, 0.7]
        m, ps, st, κ = gaussian_relation(μ)
        Z₀ = Float32.(vcat(0.5 .+ rand(rng, 1, 6), randn(rng, 1, 6)))
        sols, _ = implicit_infer_many(m, Z₀, ρ, ps, st; method)
        foreach((sol, z₀) -> check(sol, root(κ, μ, z₀, ρ), z₀), sols, eachcol(Z₀))
        Z = reduce(hcat, [s.z for s in sols])
        @test all(s -> s.converged, first(implicit_infer_many(m, Z₀, ρ, ps, st; Z_init = Z, method, maxiters = 0)))
        Z[2, 3] += 1.0f-3
        flags = [s.converged for s in first(implicit_infer_many(m, Z₀, ρ, ps, st; Z_init = Z, method, maxiters = 0))]
        @test flags == [true, true, false, true, true, true]
        tol = default_tolerance(m, Z₀, ps)
        @test !all(s -> s.converged, first(implicit_infer_many(m, Z₀, ρ, ps, st; method, tol)))
    end

    @testset "a sharp sensor of a DiffusionFactor" begin
        μ = Float32[0.2; -0.6;;]
        pred = NoisePredictor(GaussianMixtureEps(schedule(Float32), μ; s = 0.2f0), schedule(Float32))
        nodes = FieldNodes([t], zeros(Float32, 2, 1), [1.0f0])
        p = Polarity((x = Observed(), y = Unobserved()))
        inputs = (x = Gaussian([0.7f0], fill(1.0f-6, 1, 1)),)                # precision 1e6
        target = Gaussian([0.4f0], fill(0.5f0, 1, 1))
        for kind in (:gaussian, :mixture)
            f = DiffusionFactor((x = 1, y = 1), pred; prox = ImplicitProx(nodes; message = kind, evidence = :belief))
            ps, st = LuxCore.setup(Xoshiro(0), f)
            msg, _ = Mycelium.factor_message(f, :y, p, inputs, target, ps, st)
            b = msg isa MixtureBelief ? only(msg.components) : msg
            @test belief_mean(b)[1] ≈ -0.6 atol = 1e-4                       # x and y are independent, the target's evidence is divided out
        end
        # a tolerance given to the factor stays strict
        solution(; kw...) = (f = DiffusionFactor((x = 1, y = 1), pred; prox = ImplicitProx(nodes; evidence = :belief, kw...));
                             first(implicit_solution(f, p, inputs, target, LuxCore.setup(Xoshiro(0), f)...)))
        @test solution().converged
        @test !solution(tol = 30eps(Float32)).converged
    end

    @testset "the allowance" begin
        beyond = VariationalDiffusion._beyond_rounding
        @test beyond(-0.5f0, 1.0f0, 2.0f0, 0.0f0, 2ε) === 0.5f0              # none without evidence
        @test beyond(2ε, 1.0f0, 1.0f0, 1.0f0, 2ε) === 0.0f0
        @test beyond(1.0f0, 1.0f0, 1.0f0, 100.0f0, 0.0f0) === 1.0f0
        @test isnan(beyond(NaN32, 1.0f0, 1.0f0, 1.0f0, 2ε)) && beyond(Inf32, 1.0f0, 1.0f0, 1.0f0, 2ε) == Inf32
        m, ps, st, _ = gaussian_relation(Float32[0, 0])
        for bad in (-1, Inf, NaN)
            @test_throws ArgumentError implicit_infer(m, zeros(Float32, 2), ones(Float32, 2), ps, st; evidence_ulps = bad)
        end
    end
end
