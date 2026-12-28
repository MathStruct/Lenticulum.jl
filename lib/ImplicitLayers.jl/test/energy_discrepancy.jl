# Energy discrepancy (L13) for a DEQ with its state observed, where the residual energy alone prefers a cell that is the
# identity (LP-022, `lp022.jl`). Oracle: for the linear cell g = Wz + Ux + b, e^{-½((1−W)z − Ux − b)²} is, given x,
# the density of N((Ux + b)/(1−W), (1−W)^-2), so the fit is least squares together with its noise.
using ImplicitLayers, LenticulumCore, MyceliumLearning, LuxCore, LinearAlgebra, Random, Test
using ADTypes, DifferentiationInterface, ForwardDiff, Zygote

struct EDCell <: LuxCore.AbstractLuxLayer end
LuxCore.initialparameters(::AbstractRNG, ::EDCell) = (W = zeros(1, 1), U = zeros(1, 1), b = zeros(1))
LuxCore.initialstates(::AbstractRNG, ::EDCell) = NamedTuple()
(::EDCell)(inp, ps, st) = (ps.W * inp[1] .+ ps.U * inp[2] .+ ps.b, st)

@testset "L13: a DEQ with its state observed, by energy discrepancy" begin
    f = DEQFactor(EDCell(), (x = 1, z = 1))
    tree(θ) = (W = fill(θ[1], 1, 1), U = fill(θ[2], 1, 1), b = [θ[3]])
    rng = Xoshiro(22)
    for (slope, offset, σ) in ((2.0, 0.3, 0.5), (-1.0, 0.7, 1.6))
        N, M = 400, 8
        x = randn(rng, N)
        points = [(x = [v], z = [slope * v + offset + σ * randn(rng)]) for v in x]
        P = perturbed_points(rng, points, (z = GaussianPerturbation(1.5σ),); M)          # x is kept: the law of z given x
        loss(θ) = energy_discrepancy(f, points, P, tree(θ), (;))
        θ = zeros(3)
        for _ in 1:40
            g, H = ForwardDiff.gradient(loss, θ), ForwardDiff.hessian(loss, θ)
            H = Symmetric(H); shift = max(0, 1e-3 - eigmin(H))                             # not convex in W
            δ, t = (H + shift * I) \ g, 1.0
            while t > 1e-8 && loss(θ .- t .* δ) > loss(θ); t /= 2; end
            θ = θ .- t .* δ
            norm(g) < 1e-9 && break
        end
        @test norm(ForwardDiff.gradient(loss, θ)) < 1e-7
        a = 1 - θ[1]                                                                       # W and 2 − W give one density up to signs
        @test abs(1 / a) ≈ σ rtol = 0.2
        @test θ[2] / a ≈ slope atol = 5 * σ / sqrt(N) * 1.5
        @test θ[3] / a ≈ offset atol = 5 * σ / sqrt(N) * 1.5
        # the collapse does not win any more: the identity cell has loss log((1 + M)/M), above the fit's
        @test loss([1.0, 0.0, 0.0]) ≈ log((1 + M) / M)
        @test loss(θ) < loss([1.0, 0.0, 0.0]) - 0.05
        few = p -> energy_discrepancy(f, points[1:10], P[:, 1:10], p, (;))
        reference = parameter_gradient(few, tree(θ .+ 0.1))
        for ad in (AutoForwardDiff(), AutoZygote())
            g = parameter_gradient(few, tree(θ .+ 0.1); ad)
            @test all(isapprox(g[k], reference[k]; rtol = 1e-5, atol = 1e-8) for k in keys(g))
        end
    end
end
