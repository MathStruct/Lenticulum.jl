# LP-125, R1 (IS-H2): the exact trust-region step on indefinite problems.
using ImplicitSolvers, LinearAlgebra, Random, Test

# A problem whose minimiser is known: for any p with ‖p‖ = Δ and any shift with H + λI ⪰ 0, g = -(H + λI)p makes p a global minimiser on the ball
# (Moré and Sorensen). Built in BigFloat and rounded to T; at s = 0 it is the hard case, since g then has no part along the lowest eigenvector.
function tr_problem(rng, T, n; hard, definite = false)
    size_ = big(10.0)^(rand(rng) * 11 - 3)
    λ = sort!(size_ .* (2 .* big.(rand(rng, n)) .- 1)); λ[1] = definite ? abs(λ[1]) : -abs(λ[1]) - size_ / 10; sort!(λ)
    Q = Matrix(qr(big.(randn(rng, n, n))).Q)
    c = big.(randn(rng, n)); Δ = big(10.0)^(rand(rng) * 6 - 3); c .*= Δ / norm(c)
    s = hard ? big(0.0) : size_ * big(10.0)^(-8rand(rng))
    shift = definite ? s : s - λ[1]
    H = Q * Diagonal(λ) * Q'; H = (H + H') / 2
    p = Q * c; g = -(Q * ((λ .+ shift) .* c))
    return T.(g), Symmetric(T.(H)), T(Δ), dot(g, p) + dot(p, H * p) / 2, Float64(norm(g) * Δ + size_ * Δ^2)
end
big_model(g, H, p) = (P = big.(p); dot(big.(g), P) + dot(P, big.(Matrix(H)) * P) / 2)

@testset "LP-125 R1: the exact trust-region step" begin
    g, H = Float32[-2f8, 0], Float32[-1f8 0; 0 2f8]
    @test ImplicitSolvers._exact_tr_step(g, Symmetric(H), 1f0) ≈ [1, 0]
    for T in (Float32, Float64), (hard, definite) in ((false, false), (true, false), (false, true))
        rng = Xoshiro(125); worst = 0.0; long = 0.0
        for _ in 1:300
            g, H, Δ, best, scale = tr_problem(rng, T, rand(rng, 1:6); hard, definite)
            p = ImplicitSolvers._exact_tr_step(g, H, Δ); @assert eltype(p) === T
            worst = max(worst, Float64(big_model(g, H, p) - best) / scale); long = max(long, Float64(norm(big.(p)) / big(Δ)) - 1)
        end
        @test worst < 50eps(T)                                          # as good as rounding g and H allows
        @test long < 50eps(T)
    end
    # g with a tiny part along the lowest eigenvector, down to the smallest numbers: next to the hard case
    for T in (Float32, Float64), t in (1e-3, 1e-7, 1e-20, 1e-37)
        p = ImplicitSolvers._exact_tr_step(T[t, 1], Symmetric(T[-1 0; 0 3]), T(2))
        @test p ≈ [-sqrt(4 - 1 / 16), -1 / 4] rtol = max(2t, 10eps(T))
    end
    # a singular Hessian: inside the ball the minimiser of least norm
    @test ImplicitSolvers._exact_tr_step([0.0, 1.0], Symmetric([0.0 0; 0 2]), 1.0) ≈ [0, -0.5]
end
