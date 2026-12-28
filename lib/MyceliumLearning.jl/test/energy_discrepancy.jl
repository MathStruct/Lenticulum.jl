# Energy discrepancy (L13). Oracles: a Gaussian's energy on random instances, with tolerances from the sampling error;
# the closed form of the discrepancy of a Gaussian; sums over all configurations of a finite law, where nothing is sampled.
module EnergyDiscrepancyTests
using Test, Random, LinearAlgebra
using MyceliumLearning, Mycelium, LenticulumCore
using ADTypes, DifferentiationInterface, ForwardDiff, Zygote, JLArrays
const LC = LenticulumCore

# A user's energy, with no normaliser and no term that could be one: E(x) = ½ xᵀΛx − hᵀx.
struct QuadraticEnergy <: AbstractLenticulumFactor
    d::Int
end
LC.channels(f::QuadraticEnergy) = (LC.Channel(:x, f.d),)
LC.islearnable(::QuadraticEnergy) = true
Mycelium.learns_unnormalised(::QuadraticEnergy) = true
Mycelium.local_free_energy(::QuadraticEnergy, msgs, ps, st) =
    (x = msgs.x.value; (dot(x, ps.Λ, x) / 2 - dot(ps.h, x), st))

# The same energy, linear in θ = (upper triangle of Λ, h): e = Φθ, one row per point.
pairs_(d) = [(i, j) for j in 1:d for i in 1:j]
features(X) = (d = size(X, 1); hcat((X[i, :] .* X[j, :] .* (i == j ? 0.5 : 1.0) for (i, j) in pairs_(d))..., (-X[i, :] for i in 1:d)...))
flat(Λ, h) = vcat([Λ[i, j] for (i, j) in pairs_(length(h))], h)
matrix(points) = reduce(hcat, [p.x for p in points])

function random_gaussian(rng, d)
    U = Matrix(qr(randn(rng, d, d)).Q)
    Σ = Symmetric(U * Diagonal(exp.(1.2 .* rand(rng, d) .- 0.6)) * U')
    return randn(rng, d), Σ
end

# Newton's method on the loss, which is convex in θ, and the standard errors of its minimiser (the sandwich formula).
function fit_linear(Φ, Ψ, M; w = 1, iters = 30)
    N = size(Φ, 1)
    loss(θ) = energy_discrepancy(Φ * θ, reshape(Ψ * θ, M, N); w)
    θ = zeros(size(Φ, 2))
    H = zeros(length(θ), length(θ))
    for _ in 1:iters
        g, H = ForwardDiff.gradient(loss, θ), ForwardDiff.hessian(loss, θ)
        δ = H \ g
        t = 1.0
        while t > 1e-6 && !(loss(θ .- t .* δ) <= loss(θ)); t /= 2; end
        θ = θ .- t .* δ
        norm(t .* δ) < 1e-10 && break
    end
    # one data point's gradient: Σ_j p_j (φ_i − ψ_ji), p the softmax over its points and itself
    G = reduce(hcat, map(1:N) do i
        Δ = Φ[i, :]' .- Ψ[((i - 1) * M + 1):(i * M), :]
        a = Δ * θ
        m = max(maximum(a), 0)
        p = exp.(a .- m) ./ (w * exp(-m) + sum(exp, a .- m))
        Δ' * p
    end)
    S = G * G' ./ N
    return (; θ, gradient = vec(sum(G; dims = 2)) ./ N, cov = Symmetric(H \ S / H) ./ N)
end

@testset "L13: a Gaussian's energy on random instances" begin
    rng = Xoshiro(13)
    zs = Float64[]
    for (d, M, kernel) in ((1, 1, GaussianPerturbation(1.0)), (1, 8, GaussianPerturbation(0.3, 3.0)), (2, 2, GaussianPerturbation(1.0)),
                           (2, 16, GaussianPerturbation(0.5, 2.0)), (3, 4, GaussianPerturbation(0.8)), (3, 16, GaussianPerturbation(0.3, 2.0)))
        μ, Σ = random_gaussian(rng, d)
        Λ = inv(Σ)
        L = cholesky(Σ).L
        points = [(x = μ .+ L * randn(rng, d),) for _ in 1:3000]
        perturbed = perturbed_points(rng, points, (x = kernel,); M)
        fit = fit_linear(features(matrix(points)), features(matrix(vec(perturbed))), M)
        @test norm(fit.gradient) < 1e-8                                       # the minimiser, by an independent formula
        z = (fit.θ .- flat(Λ, Λ * μ)) ./ sqrt.(diag(fit.cov))
        append!(zs, z)
        @test maximum(abs, z) < 4.5                                           # in units of its own standard error
        @test maximum(sqrt.(diag(fit.cov))) < 0.4 * (1 + opnorm(Matrix(Λ)))     # which is small enough to mean something
        # the factor form is the same loss
        S = Symmetric(randn(rng, d, d)); h = randn(rng, d)
        few, those = points[1:20], perturbed[:, 1:20]
        θ = flat(S, h)
        @test energy_discrepancy(QuadraticEnergy(d), few, those, (Λ = Matrix(S), h = h), (;)) ≈
              energy_discrepancy(features(matrix(few)) * θ, reshape(features(matrix(vec(those))) * θ, M, 20)) rtol = 1e-12
    end
    @test 0.5 < sum(abs2, zs) / length(zs) < 1.8                                # the errors are as large as they should be
end

@testset "L13: the value, its closed form and its bias" begin
    # E(x) = ½λ(x − m)² has the contrastive potential ½log(1 + λσ²) + ½λ(y − m)²/(1 + λσ²).
    λ, m, σ, N = 1.7, 0.4, 0.8, 40_000
    rng = Xoshiro(7)
    points = [(x = 0.2 + 0.9randn(rng),) for _ in 1:N]
    exact = λ / 2 * (0.9^2 + (0.2 - m)^2) - log(1 + λ * σ^2) / 2 - λ / 2 * (0.9^2 + σ^2 + (0.2 - m)^2) / (1 + λ * σ^2)
    function value(M; w)
        P = perturbed_points(rng, points, (x = GaussianPerturbation(σ),); M)
        energy(p) = λ / 2 * (p.x - m)^2
        return energy_discrepancy(energy.(points), energy.(P); w)
    end
    bias = [value(M; w = 0) - exact for M in (4, 16, 64)]
    @test bias[1] < bias[2] < 0                                                # Jensen's inequality: too low
    @test 2.5 < bias[1] / bias[2] < 6.5                                        # and by O(1/M)
    @test abs(bias[3]) < 0.03
    @test value(4; w = 1) - exact > 0.02 > abs(value(256; w = 1) - exact)       # w = 1: too high here, and also O(1/M)
end

# All of a finite law by summation: K states, states x'_j drawn uniformly, so p(x)·K^-M is the weight of a configuration.
# Rational p = n/Σn is written as repeated data points, and all K^M tuples of perturbed points follow each.
function all_configurations(n, M)
    tuples = vec(collect(Iterators.product(ntuple(_ -> eachindex(n), M)...)))
    data = [x for x in eachindex(n) for _ in 1:n[x]]
    return repeat(data; inner = length(tuples)), reduce(hcat, [collect(t) for _ in data for t in tuples])
end
@testset "L13: w = 1 has the right minimiser for every M, other w do not" begin
    n = [1, 2, 4, 3]
    truth = -log.(n ./ sum(n))
    for M in (1, 2, 3)
        x, X = all_configurations(n, M)
        slope(E; w) = ForwardDiff.gradient(E -> energy_discrepancy(E[x], E[X]; w), E)
        @test norm(slope(truth; w = 1)) < 1e-14
        @test norm(slope(truth .+ 3; w = 1)) < 1e-14                            # the constant is free
        H = ForwardDiff.hessian(E -> energy_discrepancy(E[x], E[X]), truth)
        @test eigvals(Symmetric(H))[2] > 1e-3                                   # and nothing else is
        # the direction of the bias: −slope points to flatter energies for w > 1, to steeper ones for w < 1
        centred = truth .- sum(truth) / 4
        @test dot(slope(truth; w = 4), centred) > 1e-3
        @test dot(slope(truth; w = 0.25), centred) < -1e-3
    end
    # w = 0 and one point: the loss is linear in E, so it has no minimum
    x, X = all_configurations(n, 1)
    @test energy_discrepancy(100truth[x], 100truth[X]; w = 0) ≈ 100energy_discrepancy(truth[x], truth[X]; w = 0) < 0
end

@testset "L13: gradients" begin
    rng = Xoshiro(3)
    f = QuadraticEnergy(2)
    points = [(x = randn(rng, 2),) for _ in 1:12]
    perturbed = perturbed_points(rng, points, (x = GaussianPerturbation(0.7),); M = 5)
    ps = (Λ = [1.3 0.2; 0.2 0.8], h = [0.3, -0.5])
    for w in (0, 1, 2)
        loss(p) = energy_discrepancy(f, points, perturbed, p, (;); w)
        reference = parameter_gradient(loss, ps)                              # central differences
        for ad in (AutoForwardDiff(), AutoZygote())
            g = parameter_gradient(loss, ps; ad)
            @test g.Λ ≈ reference.Λ rtol = 1e-6
            @test g.h ≈ reference.h rtol = 1e-6
        end
    end
end

@testset "L13: numbers, types and refusals" begin
    e, E = [0.0, 1.0], [0.5 2.0; 1.5 -1.0; 0.0 1.0]
    @test energy_discrepancy(e, E) ≈ sum(log((1 + sum(exp(e[i] - E[j, i]) for j in 1:3)) / 3) for i in 1:2) / 2
    @test energy_discrepancy(e, E; w = 0) ≈ sum(log(sum(exp(e[i] - E[j, i]) for j in 1:3) / 3) for i in 1:2) / 2
    # energies far apart neither overflow nor vanish
    @test energy_discrepancy([1e4], fill(0.0, 2, 1)) ≈ 1e4
    @test energy_discrepancy([0.0], fill(1e4, 2, 1)) ≈ -log(2)
    @test energy_discrepancy([0.0], fill(1e4, 2, 1); w = 0) ≈ -1e4
    # a point outside the support counts as no point, also in the derivative
    @test energy_discrepancy([0.0], reshape([Inf, 0.0], 2, 1)) ≈ 0 atol = 1e-15
    for grad in (ForwardDiff.gradient, (g, v) -> only(Zygote.gradient(g, v)))
        @test grad(v -> energy_discrepancy(v, reshape([Inf, 0.0], 2, 1)), [0.0]) ≈ [0.5]
    end
    @test_throws ArgumentError energy_discrepancy([0.0], fill(Inf, 2, 1); w = 0)
    @test_throws ArgumentError energy_discrepancy([Inf], zeros(2, 1))
    @test_throws ArgumentError energy_discrepancy([0.0], fill(NaN, 2, 1))
    @test_throws ArgumentError energy_discrepancy([0.0], zeros(2, 1); w = -1)
    @test_throws DimensionMismatch energy_discrepancy([0.0], zeros(2, 3))
    @test_throws ArgumentError energy_discrepancy(Float64[], zeros(2, 0))

    # energies on a device: the same value and gradient, without scalar indexing
    JLArrays.allowscalar(false)
    @test energy_discrepancy(jl(e), jl(E)) ≈ energy_discrepancy(e, E)
    ge, gE = Zygote.gradient(energy_discrepancy, jl(e), jl(E))
    @test gE isa JLArray && Array(ge) ≈ first(Zygote.gradient(energy_discrepancy, e, E)) &&
          Array(gE) ≈ last(Zygote.gradient(energy_discrepancy, e, E))

    Ex = copy(E); Ex[2, 1] = Inf
    @test energy_discrepancy(jl(e), jl(Ex)) ≈ energy_discrepancy(e, Ex)
    @test Array(last(Zygote.gradient(energy_discrepancy, jl(e), jl(Ex)))) ≈ last(Zygote.gradient(energy_discrepancy, e, Ex))

    @test @inferred(energy_discrepancy(Float32.(e), Float32.(E))) isa Float32
    @test @inferred(energy_discrepancy([1, 2], [0 1; 2 3])) isa Float64
    rng = Xoshiro(1)
    points = [(x = Float32[i, 0], k = :a) for i in 1:3]
    P = perturbed_points(rng, points, (x = GaussianPerturbation(0.1, 1.0), k = LabelPerturbation([:a, :b])); M = 4)
    @test size(P) == (4, 3) && eltype(P) == eltype(points)
    fixed = perturbed_points(rng, points, (x = GaussianPerturbation(0.5),); M = 4)
    @test all(p.k === :a for p in fixed) && allunique(p.x for p in fixed)
    # half of the labels are kept in expectation of each step: (1 + (1 − ε)²)/2 with two labels
    same = perturbed_points(rng, fill((k = :a,), 20_000), (k = LabelPerturbation([:a, :b]; probability = 0.5),); M = 1)
    @test count(p -> p.k === :a, same) / 20_000 ≈ (1 + 0.25) / 2 atol = 0.015
    # two steps of width σ from the data point
    wide = perturbed_points(rng, fill((x = 0.0,), 20_000), (x = GaussianPerturbation(0.5),); M = 1)
    @test sum(p -> p.x^2, wide) / 20_000 ≈ 0.5 atol = 0.025

    @test_throws ArgumentError perturbed_points(rng, points, (;))
    @test_throws ArgumentError perturbed_points(rng, points, (y = GaussianPerturbation(1.0),))
    @test_throws ArgumentError perturbed_points(rng, points, (k = GaussianPerturbation(1.0),))
    @test_throws ArgumentError perturbed_points(rng, points, (k = LabelPerturbation([:b, :c]),))
    @test_throws ArgumentError perturbed_points(rng, points, (x = GaussianPerturbation(1.0),); M = 0)
    @test_throws ArgumentError GaussianPerturbation(0.0)
    @test_throws ArgumentError GaussianPerturbation(2.0, 1.0)
    @test_throws ArgumentError LabelPerturbation([1, 1])
    @test_throws ArgumentError LabelPerturbation([1, 2]; probability = 0)
    @test_throws ArgumentError energy_discrepancy(QuadraticEnergy(2), points, P, (Λ = ones(2, 2), h = ones(2)), (;))
end

# Review L-005, finding 1: the energy of an excluded point may depend on what is differentiated.
@testset "L13: the derivative at an excluded point" begin
    excluded = reshape([Inf, 0.0], 2, 1)
    for grad in (ForwardDiff.gradient, (g, v) -> only(Zygote.gradient(g, v)))
        @test grad(v -> energy_discrepancy([0.0], v), excluded) ≈ [0.0; -0.5;;]
        # the slopes are those of the loss without the excluded point; its value differs by log 2, from the 1/M
        @test grad(θ -> energy_discrepancy([θ[1]], reshape([Inf + θ[1], θ[2]^2], 2, 1)), [0.3, 0.7]) ≈
              grad(θ -> energy_discrepancy([θ[1]], reshape([θ[2]^2], 1, 1)), [0.3, 0.7])
    end
    dual(v, d) = ForwardDiff.Dual(v, d)
    for slope in (1.0, -1.0, Inf, -Inf)                                         # no 0 · Inf = NaN either
        loss = energy_discrepancy([dual(0.0, 1.0)], reshape([dual(Inf, slope), dual(0.0, 2.0)], 2, 1))
        @test ForwardDiff.value(loss) ≈ 0 atol = 1e-15
        @test only(ForwardDiff.partials(loss)) ≈ -0.5
    end
    @test_throws ArgumentError energy_discrepancy([0.0], reshape([dual(-Inf, 1.0), dual(0.0, 1.0)], 2, 1))
end

# Review L-005, finding 2.
@testset "L13: energies and w at the ends of the number type" begin
    far(e, E; w = 1) = energy_discrepancy(Float32[e], fill(Float32(E), 1, 1); w)
    @test_throws "overflows" far(2f38, -2f38)                                    # the value itself is no Float32
    @test far(-2f38, 2f38) === 0.0f0
    @test_throws "overflows" far(-2f38, 2f38; w = 0)
    @test_throws "with w = 0" far(0, Inf; w = 0)
    @test far(0, Inf; w = 1e-50) ≈ log(1e-50)                                   # 1e-50 and 1e50 are no Float32, their logarithms are
    @test far(0, Inf; w = 1e50) ≈ log(1e50)
    @test energy_discrepancy(Float32[2f38, 2f38], zeros(Float32, 1, 2)) ≈ 2f38   # the sum overflows, the mean does not
    @test energy_discrepancy([1, 2], [0 1; 2 3]) ≈ energy_discrepancy([1.0, 2.0], [0.0 1.0; 2.0 3.0])
end

# The known limit. Two narrow modes at ±4 with weights 0.9 and 0.1, and one parameter, the log odds. Steps far shorter than
# the distance never compare the modes, so the loss does not see their weights, as score matching does not.
mode_loss(rng, points, kernel) = let P = perturbed_points(rng, points, (x = kernel,); M = 16)
    logcosh_(a, b) = max(a, b) + log1p(exp(-abs(a - b)))
    energy(x, a) = -logcosh_(a - (x - 4)^2 / (2 * 0.3^2), -(x + 4)^2 / (2 * 0.3^2))
    a -> energy_discrepancy([energy(p.x, a) for p in points], [energy(p.x, a) for p in P])
end
function newton_logodds(loss)
    a = 0.0
    for _ in 1:50
        g, H = ForwardDiff.derivative(loss, a), ForwardDiff.derivative(b -> ForwardDiff.derivative(loss, b), a)
        H > 1e-12 || return a                                                  # flat: the loss does not know
        a -= clamp(g / H, -1, 1)
    end
    return a
end
@testset "L13: weights of modes that lie apart" begin
    rng = Xoshiro(5)
    points = [(x = (rand(rng) < 0.9 ? 4.0 : -4.0) + 0.3randn(rng),) for _ in 1:4000]
    truth = log(9)
    wide = newton_logodds(mode_loss(rng, points, GaussianPerturbation(0.2, 6.0)))
    @test wide ≈ truth atol = 0.35
    narrow = mode_loss(rng, points, GaussianPerturbation(0.2))
    @test abs(ForwardDiff.derivative(narrow, 0.0)) < 1e-12                      # no slope, though 0 is wrong
    @test_broken newton_logodds(narrow) ≈ truth atol = 0.35
end
end
