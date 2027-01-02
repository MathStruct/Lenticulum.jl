# Q69: the singularity test of the dense pullback does not depend on the spread of the precisions, and still refuses folds.
struct Q69Stub{M<:AbstractMatrix} <: VariationalDiffusion.AbstractImplicitRelation
    P::M
end
VariationalDiffusion.prior_jacobian(m::Q69Stub, z, ps, st; coords = Colon()) = m.P[coords, coords]
q69_solve(P, ρ, b) = VariationalDiffusion._adjoint_solve(DenseSolve(), Q69Stub(P), zero(ρ), ρ, b, (;), (;); allow_unstable = true)

@testset "Q69: the fold test and the scale of the coordinates" begin
    @testset "one Gaussian, ρ² = ($w, 0.49), $T" for T in (Float32, Float64), w in (1e2, 1e4, 1e5, 1e6, 1e8)
        sched = VPSDE(βmin = T(0.1f0), βmax = T(20))
        μ, z₀, ρ, t = T[0.3, -0.4], T[0.7, 0.2], T[sqrt(w), 0.7], T(0.1f0)
        m = ImplicitDiffusion(NoisePredictor(GaussianMixtureEps(sched, reshape(μ, 2, 1); s = T(0.2f0)), sched), FieldNodes([t], zeros(T, 2, 1), T[1]); λ = T(2))
        ps = (μ = reshape(μ, 2, 1),)
        sol, _ = implicit_infer(m, z₀, ρ, ps, (;))
        @test sol.converged && sol.stable
        # the relation is k (z - c), so ∂z/∂z₀ = ρ² / (ρ² + k) in each coordinate
        k = VariationalDiffusion.prior_jacobian(m, sol.z, ps, (;))[1, 1]
        @test implicit_pullback(m, sol, z₀, ρ, T[1, 1], ps, (;)).z₀ ≈ ρ .^ 2 ./ (ρ .^ 2 .+ k) rtol = 100 * eps(T)
        r, _ = query_report(m, z₀, ρ, ps, (;); nstarts = 1)
        @test !(:ill_conditioned in r.flags) && r.conditioning.scaled < 100
    end

    @testset "random Jacobians, spread 10^$decades, $T, d = $d" for T in (Float32, Float64), d in (1, 2, 5), decades in (0, 4, 8)
        rng = Xoshiro(100d + decades)
        for _ in 1:20
            A = randn(rng, d, d)
            P = A * A' ./ d + I
            ρ = 10 .^ (decades / 2 .* rand(rng, d))
            d > 1 && (ρ[1] = 10^(decades / 2); ρ[2] = 1)
            b = randn(rng, d)
            # regular: accepted and right, compared with the same numbers in BigFloat, in each coordinate
            PT, ρT, bT = T.(P), T.(ρ), T.(b)
            exact = (big.(PT) + Diagonal(big.(ρT) .^ 2))' \ big.(bT)
            s = sqrt.(ρT .^ 2 .+ opnorm(PT, 1))
            @test norm(s .* (q69_solve(PT, ρT, bT) .- exact)) <= 1000 * eps(T) * norm(s .* exact)
            # a fold: P is shifted along one direction v until J v = 0, up to rounding. v weighs the coordinates as their precisions allow, so P stays of moderate size
            J = Symmetric(P + Diagonal(ρ .^ 2))
            u = randn(rng, d) ./ ρ .^ 2
            v = u ./ sqrt(dot(u, J, u))
            fold = Matrix(J) - (J * v) * (J * v)'
            Pf = fold - Diagonal(ρ .^ 2)
            @test norm(fold * v) <= 1e-6 * norm(J * v)
            @test_throws "singular or nearly so" q69_solve(T.(Pf), ρT, bT)
        end
    end

    # a fold in one coordinate beside others that are known very precisely, or not at all
    for T in (Float32, Float64), w in T[0, 1, 1e4, 1e8], δ in T[0, 2, -2]
        near = -(one(T) + δ * eps(T))                                   # ρ₁² = 1 cancels it
        @test_throws "singular or nearly so" q69_solve(T[near 0; 0 1], T[1, sqrt(w)], T[1, 1])
        @test_throws "singular or nearly so" q69_solve(fill(near, 1, 1), T[1], T[1])
    end
    # A coordinate without evidence and with a curvature far below that of the others counts as a fold: P is not known better than that
    @test_throws "singular or nearly so" q69_solve(Float32[1 0; 0 1f-6], zeros(Float32, 2), ones(Float32, 2))
    # ρ in Float32 beside a Jacobian in Float64 is known to Float32 only: 0.1f0^2 misses the square that P cancels (review of Q69)
    r = 0.1f0
    @test_throws "singular or nearly so" q69_solve([-Float64(r)^2 0; 0 1], [r, 1f4], [1.0, 1.0])
    @test q69_solve([1.0 0.5; 0.5 2.0], [r, 1f4], [1.0, 1.0]) ≈ [1.0 + r^2 0.5; 0.5 2.0 + 1f4^2] \ [1.0, 1.0]
    # the same in a vector of mixed types, where only the square of the first entry was rounded in Float32
    @test_throws "singular or nearly so" q69_solve([-Float64(r)^2 0; 0 1], Real[r, 1e4], [1.0, 1.0])
    @test q69_solve([1.0 0.5; 0.5 2.0], Real[r, 1e4], [1.0, 1.0]) ≈ [1.0 + r^2 0.5; 0.5 2.0 + 1e8] \ [1.0, 1.0]
    # no underflow on the way to an adjoint of ordinary size
    @test q69_solve(Float32[1f-30 1f-30; 0 1f-30], Float32[1f18, 0], Float32[1f36, 0]) ≈ [1, -1]
    # no overflow near the largest Float32
    @test q69_solve(fill(1f0, 1, 1), [1.5f19], [1.5f19^2]) ≈ [1]
    # the same at the edge of the range, where log2 of a scale rounds up to the next integer, and for a right-hand side near the largest number (reviews of Q69)
    for T in (Float32, Float64)
        ρ = prevfloat(sqrt(floatmax(T)))
        @test q69_solve(fill(one(T), 1, 1), [ρ], [ρ^2]) ≈ [1]
        @test q69_solve(fill(T(0.875), 1, 1), T[0], [T(0.75) * floatmax(T)]) ≈ [T(0.75) * floatmax(T) / T(0.875)]
        @test q69_solve(T[0.875 0; 0 2], T[0, 0], T[0, 0]) == [0, 0]
    end
    # a small entry of the right-hand side beside a large one is kept
    p = 2f0^(-104)
    @test q69_solve(Float32[p 0; 0 p], zeros(Float32, 2), Float32[1, p]) == Float32[1/p, 1]
    # the measure itself is not rounded: cond₁ = 70000 without evidence is accepted as before
    @test VariationalDiffusion._scaled_condition(Float32[2.1 0; 0 3f-5], VariationalDiffusion._term_scales(Float32, Float32[2.1 0; 0 3f-5], zeros(Float32, 2))) ≈ 70000 rtol = 1e-3
    # Known limit, not of this test but of LU: on Wilkinson's growth matrix the accepted solve is wrong, with and without a stiff coordinate
    W = Matrix{Float32}(I, 40, 40) - tril(ones(Float32, 40, 40), -1); W[:, end] .= 1
    @test_broken q69_solve(Matrix(W'), zeros(Float32, 40), W * ones(Float32, 40)) ≈ ones(Float32, 40)
    # a generator that fixes the answer lifts nothing, so the spread does not count there either
    λ = VariationalDiffusion._adjoint_solve(DenseSolve(), Q69Stub(Matrix(1f0I, 3, 3)), zeros(Float32, 3), Float32[1000, 0, 0], ones(Float32, 3), (;), (;), zeros(Float32, 3, 0))
    @test λ ≈ Float32[1 / (1 + 1f6), 1, 1]
    # Known limit: an adjoint below the smallest Float32 becomes zero, and with it the gradient ρ² λ = 1f-10
    @test_broken 1f18^2 * q69_solve(Float32[1 1; 0 1], Float32[1f18, 0], Float32[1f-10, 0])[1] ≈ 1f-10
    # Known limit: cancellation inside P itself leaves no trace in a single coordinate without evidence
    tiny = try q69_solve(fill(1f-12, 1, 1), zeros(Float32, 1), ones(Float32, 1)); "accepted" catch e; e isa ArgumentError ? "refused" : rethrow() end
    @test_broken tiny == "refused"
end
