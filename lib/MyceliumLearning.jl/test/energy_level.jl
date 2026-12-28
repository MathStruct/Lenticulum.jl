# The absolute level of an energy (L14). Oracles: `logpartition` of random Gaussians and of the components of random mixtures;
# Bennett's formula for the error, by quadrature. Tolerances are the reported standard errors, whose own size is tested by repetition.
module EnergyLevelTests
using Test, Random, LinearAlgebra
using MyceliumLearning, Mycelium, LenticulumCore
using JLArrays
const LC = LenticulumCore

logsumexp(v) = (m = maximum(v); m + log(sum(exp, v .- m)))
energy(b::GaussianBelief, z) = dot(z, b.Λ, z) / 2 - dot(b.η, z)                    # without its constant
draw(rng, b::GaussianBelief) = (C = cholesky(Symmetric(Matrix(b.Λ))); C \ b.η .+ C.U \ randn(rng, length(b.η)))

function random_gaussian(rng, d; spread = 1.0, scale = 1.0)
    U = Matrix(qr(randn(rng, d, d)).Q)
    Λ = Matrix(Symmetric(U * Diagonal(exp.(1.2 .* rand(rng, d) .- 0.6) ./ scale^2) * U'))
    return GaussianBelief(Λ * (spread .* randn(rng, d)), Λ)
end

# a mixture given by unnormalised components: E = −log Σ_k exp(a_k − E_k), so log Z = log Σ_k exp(a_k + logpartition_k)
struct Mixture{B}
    a::Vector{Float64}
    parts::Vector{B}
end
energy(m::Mixture, z) = -logsumexp([a - energy(b, z) for (a, b) in zip(m.a, m.parts)])
level(b::GaussianBelief) = logpartition(b)
level(m::Mixture) = logsumexp(m.a .+ logpartition.(m.parts))
function draw(rng, m::Mixture)
    p = cumsum(exp.(m.a .+ logpartition.(m.parts) .- level(m)))
    return draw(rng, m.parts[something(findfirst(>=(rand(rng)), p), length(p))])
end
random_mixture(rng, d, K) = Mixture(2 .* randn(rng, K), [random_gaussian(rng, d; spread = 2.0) for _ in 1:K])

# log Z of the law `p` with an arbitrary constant added to its energy, against the law `q`
function estimate(rng, p, q, N₁, N₀; shift = 0.0, known = level(q))
    x, y = [draw(rng, p) for _ in 1:N₁], [draw(rng, q) for _ in 1:N₀]
    return energy_level(energy.(Ref(p), x) .+ shift, energy.(Ref(q), x) .+ known, energy.(Ref(p), y) .+ shift, energy.(Ref(q), y) .+ known)
end

@testset "L14: random Gaussians and mixtures against logpartition" begin
    rng = Xoshiro(14)
    zs, checks = Float64[], Float64[]
    for i in 1:60
        d = rand(rng, 1:4)
        p = isodd(i) ? random_gaussian(rng, d) : random_mixture(rng, d, rand(rng, 2:4))
        q = random_gaussian(rng, d; scale = 2.5, spread = 0.3)
        shift = 10randn(rng)                                                       # the unknown constant of a learned energy
        r = estimate(rng, p, q, rand(rng, (1000, 3000)), rand(rng, (1000, 3000)); shift)
        push!(zs, (r.logZ - (level(p) - shift)) / r.stderror)
        push!(checks, r.mismatch)
        @test 0 < r.overlap < 1
        @test r.stderror < 0.25                                                    # small enough to mean something
    end
    @test maximum(abs, zs) < 4.5
    @test 0.6 < sum(abs2, zs) / length(zs) < 1.5
    @test maximum(abs, checks) < 4.5                                               # and no false alarm
end

@testset "L14: the standard error is right" begin
    # coverage over repeated runs, for equal and unequal samples, and for one close to the refusal
    rng = Xoshiro(41)
    p, near, far = Mixture([0.0, 1.0], [GaussianBelief([-3.0], [2.0;;]), GaussianBelief([1.0], [1.0;;])]),
                   GaussianBelief([0.0], [0.25;;]), GaussianBelief([4.5], [1.0;;])
    for (q, N₁, N₀) in ((near, 400, 400), (near, 200, 2000), (near, 2000, 200), (far, 600, 600))
        runs = [estimate(rng, p, q, N₁, N₀) for _ in 1:1000]
        z = [(r.logZ - level(p)) / r.stderror for r in runs]
        @test count(<(1), abs.(z)) / 1000 ≈ 0.683 atol = 0.06                       # four standard errors of the frequency
        @test count(<(2), abs.(z)) / 1000 ≈ 0.954 atol = 0.03
        # the exact asymptotic error: (1 − O)/(n s₁ s₀ O) with the overlap O = ∫ pq/(s₁p + s₀q)
        n, s₁ = N₁ + N₀, N₁ / (N₁ + N₀)
        O = sum(-20:0.01:20) do t
            a, b = exp(-energy(p, [t]) - level(p)), exp(-energy(q, [t]) - level(q))
            a * b / (s₁ * a + (1 - s₁) * b + floatmin()) * 0.01
        end
        @test sum(r.overlap for r in runs) / 1000 ≈ O rtol = 0.03
        @test sqrt(sum(r.stderror^2 for r in runs) / 1000) ≈ sqrt((1 - O) / (n * s₁ * (1 - s₁) * O)) rtol = 0.12
    end
end

@testset "L14: a reference that misses a mode" begin
    # The reference never reaches the mode at 8, which has 30 % of the mass. An average of e^{−E}/q over the reference's points
    # misses that mass without a sign of it; the contrast needs overlap somewhere, not everywhere.
    rng = Xoshiro(8)
    p = Mixture([log(0.7), log(0.3) - 32], [GaussianBelief([0.0], [1.0;;]), GaussianBelief([8.0], [1.0;;])])
    q = GaussianBelief([0.0], [1 / 1.5^2;;])
    r = estimate(rng, p, q, 3000, 3000)
    @test abs(r.logZ - level(p)) < 4 * r.stderror < 0.1
    y = [draw(rng, q) for _ in 1:3000]
    onesided = logsumexp([energy(q, v) + level(q) - energy(p, v) for v in y]) - log(3000)
    @test onesided - level(p) < -0.2
end

@testset "L14: little overlap is refused, a chain of laws is not" begin
    rng = Xoshiro(5)
    unit, distant = GaussianBelief([0.0], [1.0;;]), GaussianBelief([12.0], [1.0;;])
    @test_throws "overlap too little" estimate(rng, distant, unit, 2000, 2000)
    @test_throws "overlap too little" energy_level(zeros(5), zeros(5), zeros(5), zeros(5))    # too few points to tell
    @test_throws "overlap too little" energy_level(zeros(50), fill(Inf, 50), fill(Inf, 50), zeros(50))
    # At the edge the refusal goes by chance. What is not refused has an honest error, not one that hides the failures.
    kept = Float64[]
    for _ in 1:2000
        r = try estimate(rng, GaussianBelief([3.2], [1.0;;]), unit, 150, 150) catch e; e isa ArgumentError ? nothing : rethrow() end
        r === nothing || push!(kept, (r.logZ - 3.2^2 / 2 - log(2π) / 2) / r.stderror)
    end
    @test 50 < length(kept) < 1950
    @test count(<(2), abs.(kept)) / length(kept) > 0.9

    # The noise levels of a diffusion: at level s the mixture's points are √(1−s) z + √s noise, again a mixture, known up to a
    # constant of its own. The last level is the reference. Every constant comes out, though data and noise do not overlap.
    for d in (1, 3)
        centres, w = [fill(6.0, d), fill(-6.0, d)], [0.8, 0.2]
        function noised(s)                                                           # the shares w, up to one constant
            v = (1 - s) * 0.01 + s
            parts = [GaussianBelief(sqrt(1 - s) .* m ./ v, Matrix(I / v, d, d)) for m in centres]
            return Mixture(randn(rng) .+ log.(w) .- logpartition.(parts), parts)
        end
        levels = noised.(sin.(range(0, π / 2; length = 14)[1:13]) .^ 2)
        noise = GaussianBelief(zeros(d), Matrix(1.0I, d, d))
        @test_throws "overlap too little" estimate(rng, levels[1], noise, 4000, 4000)
        logZ, variance, below, known = 0.0, 0.0, noise, level(noise)
        for law in reverse(levels)
            r = estimate(rng, law, below, 4000, 4000; known)
            logZ, variance = logZ + r.logZ, variance + r.stderror^2
            @test abs(logZ - level(law)) < 4.5 * sqrt(variance) < 0.5
            below, known = law, 0.0                                                  # from here on the reference is unnormalised too
        end
    end
end

@testset "L14: points that are not the energy's" begin
    rng = Xoshiro(6)
    q = GaussianBelief([0.0], [0.25;;])
    x, y = [randn(rng) for _ in 1:4000], [2randn(rng) for _ in 1:4000]
    contrast(λ) = energy_level(λ .* x .^ 2 ./ 2, x .^ 2 ./ 8 .+ level(q), λ .* y .^ 2 ./ 2, y .^ 2 ./ 8 .+ level(q))
    @test_logs contrast(1.0)
    r = @test_logs (:warn, r"do not look like draws") contrast(1.5)
    @test abs(r.logZ - log(2π / 1.5) / 2) > 4 * r.stderror                            # the error it warns of
    # A reference that is the energy itself: every point is worth the same, and nothing is left to test.
    same = energy_level(x .^ 2 ./ 2, x .^ 2 ./ 2 .+ 3, y .^ 2 ./ 2, y .^ 2 ./ 2 .+ 3)
    @test same.logZ ≈ 3 && same.stderror < 1e-6 && same.overlap ≈ 1 && abs(same.mismatch) < 1e-3
end

# The known limit: a mode of the energy that neither the points nor the reference reach. No statistic of these points shows it.
@testset "L14: a mode that no point shows" begin
    rng = Xoshiro(202)
    x, y = randn(rng, 2000), 1.5 .* randn(rng, 2000)
    E(v) = -logsumexp([-v^2 / 2, -(v - 20)^2 / 2])
    R(v) = (v / 1.5)^2 / 2 + log(1.5) + log(2π) / 2
    r = energy_level(E.(x), R.(x), E.(y), R.(y))
    @test r.overlap > 0.9 && r.stderror < 0.01                                     # it looks like a good estimate
    @test r.logZ ≈ log(2π) / 2 atol = 4 * r.stderror                              # of the one mode
    @test_broken abs(r.logZ - log(2) - log(2π) / 2) < 5 * r.stderror || abs(r.mismatch) > 5
end

@testset "L14: large constants and rounding" begin
    rng = Xoshiro(404)
    x, y = randn(rng, 2000), 1.5 .* randn(rng, 2000)
    R(v) = (v / 1.5)^2 / 2 + log(1.5) + log(2π) / 2
    at(T, shift) = energy_level(T.(x .^ 2 ./ 2 .+ shift), T.(R.(x)), T.(y .^ 2 ./ 2 .+ shift), T.(R.(y)))
    plain = at(Float64, 0)
    for (T, shift) in ((Float32, 1e4), (Float32, -1e4), (Float64, 1e10), (Float64, -1e10))
        r = at(T, shift)
        @test r.logZ ≈ plain.logZ - shift atol = 2eps(T(shift)) + 1e-3
        @test r.stderror ≈ plain.stderror rtol = 1e-2
    end
    # Here the shape of the energy is lost in the rounding, and with it any estimate, whatever the overlap.
    for shift in (1e7, -1e7, 2e38, -2e38)
        @test_throws "too large for Float32" at(Float32, shift)
    end
    # a midpoint that overflows: (lo + hi)/2 = Inf would end the bisection at once
    a = Float32[2.0f38, 2.5f38, 3.0f38, 3.2f38]
    level = MyceliumLearning._contrast(a, a)
    @test isfinite(level.logZ) && level.confused > 0
end

struct QuadraticEnergy <: AbstractLenticulumFactor end
LC.channels(::QuadraticEnergy) = (LC.Channel(:x, 2),)
LC.islearnable(::QuadraticEnergy) = true
Mycelium.learns_unnormalised(::QuadraticEnergy) = true
Mycelium.local_free_energy(::QuadraticEnergy, msgs, ps, st) = (x = msgs.x.value; (dot(x, ps.Λ, x) / 2 - dot(ps.h, x), st))

@testset "L14: a factor, types, devices and refusals" begin
    rng = Xoshiro(9)
    p, q = random_gaussian(rng, 2), GaussianBelief(zeros(2), Matrix(0.3I, 2, 2))
    ps = (Λ = Matrix(p.Λ), h = Vector(p.η))
    points, draws = [(x = draw(rng, p),) for _ in 1:1000], [(x = draw(rng, q),) for _ in 1:1500]
    reference(z) = energy(q, z.x) + level(q)
    r = energy_level(QuadraticEnergy(), reference, points, draws, ps, (;))
    @test abs(r.logZ - level(p)) < 4 * r.stderror
    @test_throws ArgumentError energy_level(QuadraticEnergy(), reference, [(y = zeros(2),)], draws, ps, (;))

    a = ([energy(p, z.x) for z in points], reference.(points), [energy(p, z.x) for z in draws], reference.(draws))
    @test energy_level(a...) == r
    single = @inferred energy_level(map(v -> Float32.(v), a)...)
    @test single.logZ isa Float32 && single.stderror isa Float32
    @test single.logZ ≈ r.logZ atol = 1e-3
    JLArrays.allowscalar(false)
    @test all(isapprox.(values(energy_level(map(jl, a)...)), values(r); rtol = 1e-8))

    # an energy with a bounded support, and a reference with one inside it: the points outside count as certain
    x, y = rand(rng, 2000), 2 .* rand(rng, 2000)
    box = energy_level(zeros(2000), fill(log(2), 2000), [v <= 1 ? 0.0 : Inf for v in y], fill(log(2), 2000))
    @test abs(box.logZ) < 4 * box.stderror < 0.2
    box = energy_level(zeros(2000), [v <= 1 ? 0.0 : Inf for v in y], zeros(2000), zeros(2000))
    @test abs(box.logZ - log(2)) < 4 * box.stderror < 0.2

    e = zeros(100)
    @test_throws DimensionMismatch energy_level(e, e, e, zeros(3))
    @test_throws ArgumentError energy_level(Float64[], Float64[], e, e)
    @test_throws ArgumentError energy_level(e, e, Float64[], Float64[])
    @test_throws ArgumentError energy_level(fill(Inf, 100), e, e, e)
    @test_throws ArgumentError energy_level(e, e, e, fill(Inf, 100))
    @test_throws ArgumentError energy_level(e, e, fill(NaN, 100), e)
    @test_throws ArgumentError energy_level(e, fill(-Inf, 100), e, e)
end
end
