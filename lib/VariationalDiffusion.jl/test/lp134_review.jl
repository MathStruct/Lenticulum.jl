# The findings of the review L-001 on orbits, evidence and the twisted sampler (LP-134); those on the tests of F56 are in f56_twisted_products.jl.
@testset "LP-134, 1: precise evidence on a Gaussian, $T" for T in (Float64, Float32)
    VD = VariationalDiffusion
    for ρ in T[100, 1e3, 1e4, 1e8]
        b, = VD._times_evidence(Gaussian(T[0], T[1;;]), [1], T[0], [ρ], [1])
        @test only(belief_cov(b)) * (1 + ρ^2) ≈ 1
    end
    # oracle: the joint precision in BigFloat
    for seed in 1:60
        rng = Xoshiro(1340 + seed)
        n = rand(rng, 1:5)
        A = randn(rng, T, n, n)
        b = Gaussian(randn(rng, T, n), A * A' + I / 2)
        s, pos = randperm(rng, n)[1:rand(rng, 1:n)], randperm(rng, n)[1:rand(rng, 1:n)]
        ρ, z = T.(exp10.(rand(rng, length(s)) .* (T === Float32 ? 8 : 10) .- 2)), randn(rng, T, length(s))
        Λ, E = big.(b.Λ), zeros(BigFloat, n, n)
        E[s, s] = Diagonal(big.(ρ) .^ 2)
        C, μ = inv(Λ + E), Λ \ big.(b.η)
        move = C[:, s] * (big.(ρ) .^ 2 .* (z .- μ[s]))
        # -log of the integral of N(μ, Λ⁻¹) exp(-½|ρ(x - z)ₛ|²)
        mass = (logdet(Λ) - logdet(Λ + E) - dot(z .- μ[s], ρ .^ 2 .* (z .- μ[s] .- move[s]))) / 2
        post, logmass, pull, shift = VD._times_evidence(b, s, z, ρ, pos)
        tol = T === Float32 ? 2e-3 : 1e-9
        @test belief_cov(post) ≈ C[pos, pos] rtol = tol
        @test diag(belief_cov(post)) ./ diag(C)[pos] ≈ ones(length(pos)) rtol = tol      # each variance, also beside a much larger one
        @test belief_mean(post) ≈ (μ .+ move)[pos] atol = tol * (1 + norm(μ .+ move))
        @test shift ≈ move[s] atol = tol * (1 + norm(z) + norm(μ))
        @test logmass ≈ mass rtol = tol atol = tol
        @test pull ≈ dot(move, Λ * move) / 2 atol = tol * (1 + abs(mass))
    end
end

@testset "LP-134, 2, 4 and 5: the types of evidence and generators" begin
    VD = VariationalDiffusion
    turn(T) = T[0 -1; 1 0]
    function ask(T, z₀, ρ, generator; coords = 1:2, pick = T[1, 0])
        s, t = VPSDE(βmin = T(0.1), βmax = T(20)), T(0.05)
        a, b = alpha(s, t), sigma(s, t)
        m = ImplicitDiffusion(NoisePredictor(EnergyNetwork(FunctionEnergy(a, z -> 10 * (sum(abs2, z) - 1)^2)), s; ad = AutoForwardDiff()), FieldNodes(T[t], zeros(T, 2, 1), T[1]); λ = (a / b)^2)
        return first(implicit_mixture(m, z₀, ρ, NamedTuple(), NamedTuple(); coords, generators = (generator,), nstarts = 0))
    end
    moments(mix) = (w = mixture_weights(mix); μ = sum(w .* belief_mean.(mix.components)); (μ, sum(w .* [belief_cov(c) .+ (belief_mean(c) .- μ) * (belief_mean(c) .- μ)' for c in mix.components])))
    exact = moments(ask(Float64, [1.0, 0], zeros(2), turn(Float64)))
    @testset "a ring in Float32 with $(eltype(z₀)) at $(eltype(ρ))" for (z₀, ρ) in ((Float32[1, 0], zeros(2)), (Float32[1, 0], zeros(Int, 2)), ([1, 0], [0, 0]))
        for coords in (1:1, 1:2), G in (turn(Float32), turn(Float64), turn(Int))
            G isa Matrix{Float32} || coords == 1:1 || continue
            μ, C = moments(ask(Float32, z₀, ρ, G; coords))
            @test μ ≈ exact[1][coords] atol = 1e-4
            @test C ≈ exact[2][coords, coords] rtol = 1e-3
        end
    end
    @testset "integer evidence" begin
        A = [0.0 -1 0; 1 0 0; 0 0 0]
        for (D, z₀) in (([0, 0, 0], [0, 0, 0]), ([4, 4, 1], [0, 0, 2]), ([4, 1, 0], [0, 0, 0]), ([1, 1, 0], [1, 0, 0]))
            @test VD._evidence_defect(A, D, z₀, VD._support(A)) == VD._evidence_defect(A, float.(D), float.(z₀), VD._support(A))
        end
    end
    @testset "BigFloat is refused" begin
        @test_throws "GenericLinearAlgebra" ask(Float64, big.([1.0, 0]), zeros(2), turn(Float64))
        @test_throws "GenericLinearAlgebra" ask(Float64, [1.0, 0], big.(zeros(2)), turn(Float64))
        @test_throws "GenericLinearAlgebra" VD._split_generators([turn(BigFloat)], zeros(2), zeros(2))
    end
end

@testset "LP-134, 3: the average over the kept rotations in any basis, $T" for T in (Float64, Float32)
    VD = VariationalDiffusion
    skew(n, i, j) = (A = zeros(T, n, n); A[i, j] = -1; A[j, i] = 1; A)
    so(n) = [skew(n, i, j) for j in 2:n for i in 1:(j - 1)]
    mixed(As, C) = [sum(C[i, j] .* As[i] for i in eachindex(As)) for j in axes(C, 2)]
    # a random basis whose vectors are nearly parallel: one of them plus e times the others
    near(rng, k, e) = (v = normalize(randn(rng, T, k)); v .+ T(e) .* randn(rng, T, k, k))
    L, S = so(3), T[4 1 0.5; 1 3 0.25; 0.5 0.25 2]
    for e in (0.1, 0.03, 0.01)
        @test VD._average_over_kept([L[1], L[1] + T(e) * L[2], L[1] + T(e) * L[3]], zeros(T, 3), S, VD._orbit_tol(T[1])) ≈ 3I rtol = 1e-3
    end
    # all rotations keep the origin: the exact average is tr(S)/n
    for n in 3:5, e in (1, 0.1, 0.03), seed in 1:5
        rng = Xoshiro(seed)
        A = randn(rng, T, n, n)
        S = A * A' + I
        @test VD._average_over_kept(mixed(so(n), near(rng, n * (n - 1) ÷ 2, e)), zeros(T, n), S, VD._orbit_tol(T[1])) ≈ tr(S) / n * I rtol = 2e-3
    end
    # two bodies' points that turn together: one point at the centre, or both on an axis that one rotation keeps
    both = [cat(l, l; dims = (1, 2)) for l in L]
    for x in (zeros(T, 6), T[0, 0, 1, 0, 0, -2]), e in (1, 0.1, 0.03), seed in 1:3
        rng = Xoshiro(seed)
        A = randn(rng, T, 6, 6)
        S = A * A' + I
        want = VD._average_over_kept(both, x, S, VD._orbit_tol(T[1]))
        keeps = iszero(x) ? both : [both[1]]                               # L[1] turns the first two axes
        @test all(l -> norm(l * want - want * l) <= 1e-3 * norm(S), keeps)
        @test VD._average_over_kept(mixed(both, near(rng, 3, e)), x, S, VD._orbit_tol(T[1])) ≈ want rtol = 2e-3
    end
    # an average that is not finished is no result
    @test_throws "has not converged" VD._average_over_kept(L, zeros(T, 3), S, VD._orbit_tol(T[1]); rounds = 1)
end

@testset "LP-134, 11: weights in BigFloat" begin
    VD = VariationalDiffusion
    function relation(T)
        s = VPSDE(βmin = T(0.1), βmax = T(20))
        mix = GaussianMixtureEps(s, zeros(T, 1, 1); s = T(0.5))
        return ImplicitDiffusion(NoisePredictor(mix, s), FieldNodes(T[0.01], zeros(T, 1, 1), T[1])), LuxCore.setup(Xoshiro(0), mix)...
    end
    (r, ps, st), w = relation(BigFloat), [big(1) / 3, big(1) / 7]
    flat = ProductRelation(r, r; weights = w)
    @test VD._start_precision(flat, 1, BigFloat) == [w[1] + w[2]]
    @test VD._start_precision(ProductRelation(flat, r; weights = w), 1, BigFloat) ≈ [w[1] * (w[1] + w[2]) + w[2]] rtol = 1e-70
    @test eltype(VD._start_precision(flat, 1, Float32)) == Float64
    Z, = implicit_sample(flat, big.([0.0]), big.([1.0]), (ps, ps), (st, st); n = 2, steps = 30, twisted = true, rng = Xoshiro(1))
    @test eltype(Z) == BigFloat && all(isfinite, Z)
end

@testset "LP-134, 12: draws without a width, $T" for T in (Float64, Float32)
    # variances 3/5 and 3 with the weights 2 and -1, where α² = σ² = ½: the slopes of the noise predictions, 5/8 and 1/4, add up to the start precision 1
    VD = VariationalDiffusion
    s = VPSDE(βmin = T(0.1), βmax = T(20))
    t = argmin(t -> abs(alpha(s, t)^2 - T(0.5)), range(T(0.1), T(0.6); length = 2001))
    relation(v) = (mix = GaussianMixtureEps(s, zeros(T, 1, 1); s = sqrt(T(v))); (ImplicitDiffusion(NoisePredictor(mix, s), FieldNodes(T[0.01], zeros(T, 1, 1), T[1])), LuxCore.setup(Xoshiro(0), mix)...))
    p, q = relation(0.6), relation(3)
    m, ps, st = ProductRelation(p[1], q[1]; weights = [2, -1]), (p[2], q[2]), (p[3], q[3])
    X = randn(Xoshiro(1), T, 1, 100)
    check(D; origin = 1:100, Z = zeros(T, 1, 100)) = VD._check_end(m, Z, X, origin, t, T[D], T[1], alpha(s, t), sigma(s, t), ps, st, Xoshiro(2), nothing)
    @test_throws "no width" check(0)
    # evidence so precise that its width is lost in rounding, and copies of one chain, are no such case
    @test check(T === Float32 ? 1e18 : 1e30; Z = ones(T, 1, 100)) === nothing
    @test (@test_logs (:warn,) check(0; origin = ones(Int, 100))) === nothing
end
