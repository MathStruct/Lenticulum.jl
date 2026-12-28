# F60: a likelihood given as a function, in the twisted sampler. Four oracles:
#   - a Gaussian likelihood as a function takes the same draws, digit for digit, as the same soft evidence through ρ (`sampler.md` §6);
#   - in one dimension the law of the sampler's own reverse process is computed on a grid, for few steps, so that nothing but Monte Carlo error is left;
#   - quadrature of the clean law in two dimensions;
#   - for a product also the weighted draws of the sampler without a likelihood, which has the same discretisation.
#
# Tolerances. Every estimate is the mean of `RUNS` independent runs, and its standard error comes from their scatter. The bound is 6 of them: for 15 degrees of
# freedom a t-statistic exceeds that with probability 2.4e-5, so with about 110 comparisons once in 370 choices of the seeds. Where the clean law is the oracle, the time
# steps leave an error besides: `product.md` §5 has measured variances up to 11 % too large, which moves the CDF of a Gaussian by at most 0.11/2 max|xφ(x)| = 0.0133.
# hides the type of the function, so that the sampler is compiled once and not for every likelihood here (measured: 90 s instead of 118 s)
struct AnyLikelihood
    f::Any
end
(l::AnyLikelihood)(Z, v) = l.f(Z, v)

@testset "F60: a likelihood given as a function" begin
    RUNS, STEP_ERROR = 16, 0.0133
    function near(estimates, exact; extra = 0.0)
        se = std(estimates) / sqrt(length(estimates))
        abs(mean(estimates) - exact) <= 6se + extra || @error("off", estimate = mean(estimates), exact, se)
        return abs(mean(estimates) - exact) <= 6se + extra
    end
    # f(1), …, f(RUNS) at the same time
    function runs(f)
        out = Vector{Matrix{Float64}}(undef, RUNS)
        Threads.@threads for k in 1:RUNS
            out[k] = f(k)
        end
        return out
    end
    nodes(d, T = Float64) = FieldNodes(T[0.01], zeros(T, d, 1), T[1])
    function relation(μ, width, w = fill(1 / size(μ, 2), size(μ, 2)); batched = true, T = Float64)
        s = VPSDE(βmin = T(0.1), βmax = T(20))
        mix = GaussianMixtureEps(s, T.(μ); s = T(width), weights = T.(w))
        return (ImplicitDiffusion(NoisePredictor(mix, s), nodes(size(μ, 1), T); batched), LuxCore.setup(Xoshiro(0), mix)...)
    end
    product(pairs, d; weights = ones(length(pairs))) =
        (ProductRelation((r[1] => c for (r, c) in pairs)...; weights, dim = d), Tuple(r[2] for (r, _) in pairs), Tuple(r[3] for (r, _) in pairs))
    shares(rng, k) = normalize(0.3 .+ rand(rng, k), 1)
    # log N(z; y, 1/ρ²) widened by v, as `_twist` does for soft evidence
    gaussian(y, ρ) = (Z, v) -> (W = 1 ./ (1 ./ ρ .^ 2 .+ v); (vec(sum(W .* (Z .- y) .^ 2; dims = 1)) ./ (-2), W .* (y .- Z)))
    logsumexp2(a, b) = max(a, b) + log1p(exp(-abs(a - b)))

    # Non-Gaussian likelihoods of one variable: `log g`, and what the sampler is given. The guesses are deliberately poor in some of them.
    rounded(z) = -abs2(z^2 - 0.8) / 0.18                                            # a measurement of z²: two modes
    student(z) = -2log1p((z - 0.4)^2 / 0.09)                                        # heavy tails
    twopeaks(z) = logsumexp2(log(0.3) - (z + 0.9)^2 / 0.08, log(0.7) - (z - 0.5)^2 / 0.18)
    positive(z) = z > 0 ? 0.0 : -Inf                                                # a hard constraint
    slope(f, z) = (f(z + 1e-5) - f(z - 1e-5)) / 2e-5
    LIKELIHOODS = (
        ("z², tempered by v", rounded, (Z, v) -> (λ = 1 / (1 + 5v); (λ .* vec(rounded.(Z)), λ .* slope.(rounded, Z)))),
        ("Student, v ignored", student, (Z, v) -> (vec(student.(Z)), slope.(student, Z))),
        ("two peaks, no gradient", twopeaks, (Z, v) -> vec(twopeaks.(Z)) ./ (1 + 5v)),
        ("two peaks, a wrong gradient", twopeaks, (Z, v) -> (vec(twopeaks.(Z)) ./ (1 + 5v), 0.5 .* sin.(3 .* Z))),
        ("a guess for another likelihood", student, (Z, v) -> v > 0 ? (vec(-(Z .+ 0.2) .^ 2 ./ (1 + v)), -2 .* (Z .+ 0.2) ./ (1 + v)) : (vec(student.(Z)), fill(NaN, size(Z)))),
        ("a constraint", positive, (Z, v) -> v > 0 ? (S = Z ./ sqrt(v); (vec(-log1p.(exp.(-S))), 1 ./ ((1 .+ exp.(S)) .* sqrt(v)))) : (vec(positive.(Z)), zero(Z))),
    )

    @testset "a Gaussian as a function is the soft evidence, $kind, d = $d, seed $seed" for kind in (:single, :product), d in (1, 3), seed in 1:3
        rng = Xoshiro(6000 + 10d + seed)
        a = relation(randn(rng, d, 3), 0.3, shares(rng, 3); batched = isodd(seed))
        m, ps, st = kind === :single ? a : product([a => 1:d, relation(randn(rng, d, 2), 0.5) => 1:d, relation(randn(rng, 1, 1), 0.6) => 1:1], d; weights = [1, 0.7, 0.5])
        y, ρ = randn(rng, d), exp.(2 .* rand(rng, d) .- 0.5)
        clamp_ = [i == 2 ? Inf : 0.0 for i in 1:d]                                  # a hard clamp stays with ρ in both
        soft = [i == 2 ? 0.0 : ρ[i] for i in 1:d]
        draw(r; kw...) = first(implicit_sample(m, y, r, ps, st; n = 200, steps = 60, twisted = true, rng = Xoshiro(seed), kw...))
        reference = draw(max.(soft, clamp_))
        @test draw(clamp_; likelihood = AnyLikelihood(gaussian(y, soft))) ≈ reference rtol = 1e-8
        @test draw(clamp_; likelihood = AnyLikelihood((Z, v) -> (zeros(size(Z, 2)), zero(Z)))) ≈ draw(clamp_) rtol = 1e-8
        @test draw(max.(soft, clamp_); likelihood = AnyLikelihood((Z, v) -> fill(3.0, size(Z, 2)))) ≈ reference rtol = 1e-8     # constants do not matter
    end

    # one step: ∫ N(x; M(x'), sd²) p(x') dx' on the grid x, by the trapezoidal rule, which is exact to 1e-9 for sd > 1.5 grid steps
    function step_law(x, M, sd, p)
        @assert sd > 1.5step(x)
        q = zero(p)
        Threads.@threads for i in eachindex(x)
            q[i] = sum(p[j] * exp(-abs2((x[i] - M[j]) / sd) / 2) for j in eachindex(x))
        end
        return q ./ sum(q)
    end
    # The law of the denoised estimate x̂₀ after `steps` steps of the reverse process of `m` in one dimension: points and their probabilities
    function process_law((m, ps, st), steps)
        s = m.predictor.schedule
        ts = VariationalDiffusion._logsnr_grid(s, 1.0, s.tmin, steps)
        x = range(-7.0, 7.0; length = 5601)
        p = exp.(-x .^ 2 ./ 2)
        fields(t) = first(VariationalDiffusion._eps_columns(m, reshape(collect(x), 1, :), t, ps, st))
        for k in 1:steps
            M, sd = VariationalDiffusion._ancestral_mean(s, reshape(collect(x), 1, :), fields(ts[k]), ts[k], ts[k + 1])
            p = step_law(x, M, sd, p)
        end
        z = vec((reshape(collect(x), 1, :) .- sigma(s, ts[end]) .* fields(ts[end])) ./ alpha(s, ts[end]))
        return (z, p)
    end
    quantile_(z, p, q) = (c = cumsum(p) .- p ./ 2; i = searchsortedfirst(c, q); z[i - 1] + (z[i] - z[i - 1]) * (q - c[i - 1]) / (c[i] - c[i - 1]))

    processes = map(((4, 1), (10, 2))) do (steps, seed)
        rng = Xoshiro(6100 + seed)
        r = relation([-1.0 0.1 1.1] .+ 0.2 .* randn(rng, 1, 3), 0.25, shares(rng, 3))
        (steps, seed, r, process_law(r, steps))
    end
    @testset "the law of the reverse process in $steps steps times $name, seed $seed" for (name, logg, f) in LIKELIHOODS, (steps, seed, r, (z, prior)) in processes
        @test issorted(z)
        l = logg.(z)
        p = normalize(prior .* exp.(l .- maximum(l)), 1)
        Zs = runs(k -> first(implicit_sample(r[1], [0.0], [0.0], r[2], r[3]; n = 2000, steps, twisted = true, likelihood = AnyLikelihood(f), rng = Xoshiro(100seed + k))))
        for q in (0.1, 0.3, 0.5, 0.7, 0.9)
            a = quantile_(z, p, q)
            @test near([mean(<(a), Z) for Z in Zs], q)
        end
        logg === positive && @test all(Z -> all(>(0), Z), Zs)
    end

    # A likelihood that couples two variables
    coupled(z₁, z₂) = -2log1p(abs2(z₁ * z₂ - 0.4) / 0.04) - abs(z₁ + 0.5z₂)
    function coupled(Z::AbstractMatrix, v)
        a, b, λ = Z[1, :], Z[2, :], 1 / (1 + 10v)
        e, s = a .* b .- 0.4, sign.(a .+ 0.5 .* b)
        c = -4 .* e ./ (0.04 .+ e .^ 2)
        return (λ .* coupled.(a, b), λ .* permutedims([c .* b .- s c .* a .- 0.5 .* s]))
    end

    @testset "the function sees the draws themselves at v = 0, and the clamps always" begin
        a, b = relation([-0.8 0.9; 0.3 -0.4], 0.4), relation([0.1;;], 0.6)
        for (m, ps, st) in (a, product([a => 1:2, b => 1:1], 2))
            seen = Tuple{Matrix{Float64},Float64}[]
            f(Z, v) = (push!(seen, (copy(Z), v)); coupled(Z, v))
            Z, = implicit_sample(m, [0.0, 0.2], [0.0, Inf], ps, st; n = 40, steps = 60, twisted = true, likelihood = AnyLikelihood(f), rng = Xoshiro(1))
            @test all(all(==(0.2), S[2, :]) for (S, _) in seen)
            @test issorted(last.(seen); rev = true) && count(iszero, last.(seen)) == 1 && length(seen) == 61
            @test issubset(eachcol(Z), eachcol(last(seen)[1]))
        end
    end
    @testset "a gradient that is far too large throws no chain away, trial $trial" for trial in 3:5
        # ρ = 100 with `v` ignored, as in `examples/twisted_likelihood.jl`. Without the limit on the guidance the mean is more than 800 posterior standard deviations off (width 0.007)
        rng = Xoshiro(200 + trial)
        μ, w, ρ = randn(rng, 2, 4), shares(rng, 4), 100
        m, ps, st = relation(μ, 0.1, w)
        y = μ[:, 1] .+ 0.1 .* randn(rng, 2)
        Z, = implicit_sample(m, y, zeros(2), ps, st; n = 1000, twisted = true, likelihood = AnyLikelihood((Z, v) -> (-ρ^2 / 2 .* vec(sum(abs2, Z .- y; dims = 1)), ρ^2 .* (y .- Z))), rng = Xoshiro(trial))
        @test maximum(abs, Z .- y) < 0.1
    end

    # Two variables: the clean law on a grid
    logmix(z, μ, s, w) = log(sum(w[k] * exp(-sum(abs2, z .- view(μ, :, k)) / (2s^2)) for k in axes(μ, 2)))
    # exceedance probabilities at the exact quantiles of both variables, and of their product
    function grid_law(logp; x = range(-4.0, 4.0; length = 801), y = x)
        L = [logp(a, b) for a in x, b in y]
        P = exp.(L .- maximum(L)); P ./= sum(P)
        m₁, m₂ = vec(sum(P; dims = 2)), vec(sum(P; dims = 1))
        return ([(i, quantile_(i == 1 ? x : y, i == 1 ? m₁ : m₂, q), q) for i in (1, 2) for q in (0.2, 0.5, 0.8)], sum(P[i, j] * (x[i] > y[j]) + P[i, j] * (x[i] == y[j]) / 2 for i in eachindex(x), j in eachindex(y)))
    end

    @testset "two variables and a clamp, one relation, seed $seed" for seed in 1:2
        rng = Xoshiro(6200 + seed)
        μ, w = randn(rng, 2, 3), shares(rng, 3)
        m, ps, st = relation(μ, 0.35, w)
        cdfs, above = grid_law((a, b) -> logmix((a, b), μ, 0.35, w) + coupled(a, b))
        draw(z₀, ρ, k) = first(implicit_sample(m, z₀, ρ, ps, st; n = 1000, steps = 200, twisted = true, likelihood = AnyLikelihood(coupled), rng = Xoshiro(k)))
        Zs = runs(k -> draw(zeros(2), zeros(2), k))
        for (i, a, q) in cdfs
            @test near([mean(<(a), Z[i, :]) for Z in Zs], q; extra = STEP_ERROR)
        end
        @test near([mean(Z[1, :] .> Z[2, :]) for Z in Zs], above; extra = STEP_ERROR)
        # the likelihood must see the clamp itself, together with soft evidence on the other variable
        c = μ[1, 1] + 0.1
        x = range(-4.0, 4.0; length = 4001)
        l = [logmix((c, b), μ, 0.35, w) + coupled(c, b) - 2(b - 0.3)^2 for b in x]
        p = normalize(exp.(l .- maximum(l)), 1)
        Zs = runs(k -> draw([c, 0.3], [Inf, 2.0], k))
        @test all(Z -> all(==(c), Z[1, :]), Zs)
        for q in (0.2, 0.5, 0.8)
            a = quantile_(x, p, q)
            @test near([mean(<(a), Z[2, :]) for Z in Zs], q; extra = STEP_ERROR)
        end
    end

    @testset "a product, seed $seed" for seed in 1:2
        rng = Xoshiro(6300 + seed)
        # two mixtures on both variables and a separator on the second
        μ, ν, w = 0.8 .* randn(rng, 2, 3), 0.8 .* randn(rng, 2, 2), shares(rng, 3)
        m, ps, st = product([relation(μ, 0.4, w) => 1:2, relation(ν, 0.5) => 1:2, relation([0.0;;], 0.8) => 2:2], 2; weights = [1, 1, -0.5])
        cdfs, above = grid_law((a, b) -> logmix((a, b), μ, 0.4, w) + logmix((a, b), ν, 0.5, [0.5, 0.5]) + b^2 / (4 * 0.8^2) + coupled(a, b))
        draw(k; kw...) = first(implicit_sample(m, zeros(2), zeros(2), ps, st; n = 1000, steps = 100, twisted = true, rng = Xoshiro(k), kw...))
        Zs, Ps = runs(k -> draw(k; likelihood = AnyLikelihood(coupled))), runs(k -> draw(1000 + k))
        # the draws without the likelihood, weighted by it
        weights = [normalize(exp.(coupled.(P[1, :], P[2, :])), 1) for P in Ps]
        weighted(f) = [sum(W .* f(P)) for (W, P) in zip(weights, Ps)]
        function compare(f, exact)
            a, b = [mean(f(Z)) for Z in Zs], weighted(f)
            @test near(a, exact; extra = STEP_ERROR)
            @test near(a .- b, 0)
        end
        for (i, a, q) in cdfs
            compare(Z -> Z[i, :] .< a, q)
        end
        compare(Z -> Z[1, :] .> Z[2, :], above)
    end

    @testset "the checks of a product know nothing of the likelihood's curvature" begin
        two(width) = product([relation([0.0;;], width) => 1:1, relation([0.0;;], width) => 1:1], 1)
        run_((m, ps, st), f; kw...) = first(implicit_sample(m, [0.0], [0.0], ps, st; n = 2000, steps = 200, twisted = true, likelihood = AnyLikelihood(f), rng = Xoshiro(6), kw...))
        @test_throws "smaller tmin" run_(two(0.001), gaussian([0.0], [1.0]))
        # sharp evidence on a wide product is no error, as for ρ
        @test std(run_(two(1.0), gaussian([0.0], [1000.0]))) ≈ 1e-3 rtol = 0.1
        # draws in the valley between two components, where the curvature of the relations is negative. For soft evidence it is known, and the same draws pass
        valley = product([relation([-1.0 1.0], 0.5) => 1:1, relation([0.0;;], 3.0) => 1:1], 1)
        @test abs(mean(run_(valley, gaussian([0.0], [5.0])))) < 0.05
        # N(0, 1) over the root of N(0, 1/4) has the precision 1 - 2, which the likelihood lifts to 1 - 2 + 9: variance 1/8
        sep = product([relation([0.0;;], 1.0) => 1:1, relation([0.0;;], 0.5) => 1:1], 1; weights = [1, -0.5])
        Zs = runs(k -> first(implicit_sample(sep[1], [0.0], [0.0], sep[2], sep[3]; n = 1000, steps = 100, twisted = true, likelihood = AnyLikelihood(gaussian([0.0], [3.0])), rng = Xoshiro(k))))
        @test near([mean(abs2, Z) for Z in Zs], 1 / 8; extra = 0.11 / 8)
    end

    @testset "Float32, and a network" begin
        m, ps, st = relation([-1.0 1.0; 0.0 0.5], 0.3; T = Float32)
        types = Set{DataType}()
        f(Z, v) = (push!(types, typeof(Z), typeof(v)); coupled(Z, v))                # Float64 constants inside must not widen the draws
        Z, = implicit_sample(m, zeros(Float32, 2), zeros(Float32, 2), ps, st; n = 50, steps = 20, twisted = true, likelihood = AnyLikelihood(f), rng = Xoshiro(1))
        @test eltype(Z) == Float32 && types == Set([Matrix{Float32}, Float32])
        net = EnergyNetwork(Lux.Chain(Lux.Dense(2 => 8, tanh), Lux.Dense(8 => 1)))
        pred = NoisePredictor(net, SCHED; input = (x, t) -> x, ad = AutoForwardDiff())
        θ, sθ = LuxCore.setup(Xoshiro(1), pred)
        a, b = (first(implicit_sample(ImplicitDiffusion(pred, nodes(2); batched), zeros(2), [0.0, 1.0], Lux.f64(θ), sθ; n = 5, steps = 6, twisted = true, likelihood = AnyLikelihood(coupled), rng = Xoshiro(3))) for batched in (false, true))
        @test a ≈ b
    end

    @testset "what is refused" begin
        m, ps, st = relation([-1.0 1.0], 0.2)
        draw(f; ρ = 0.0, n = 20, kw...) = first(implicit_sample(m, [0.3], [ρ], ps, st; n, steps = 10, twisted = true, rng = Xoshiro(1), likelihood = AnyLikelihood(f), kw...))
        zeros_(Z) = zeros(size(Z, 2))
        @test_throws "needs twisted = true" draw((Z, v) -> zeros_(Z); twisted = false)
        @test_throws "does not combine" draw((Z, v) -> zeros_(Z); smc = true)
        @test_throws "one log-likelihood per column" draw((Z, v) -> 0.0)
        @test_throws "one log-likelihood per column" draw((Z, v) -> zeros(3))
        @test_throws "one log-likelihood per column" draw((Z, v) -> zeros(1, size(Z, 2)))
        @test_throws "a matrix of the size of the states" draw((Z, v) -> (zeros_(Z), zeros_(Z)))
        @test_throws "a matrix of the size of the states" draw((Z, v) -> (zeros_(Z), zeros(2, 2)))
        @test_throws "gradient of the likelihood is not finite" draw((Z, v) -> (zeros_(Z), fill(NaN, size(Z))))
        @test_throws "Only at v = 0" draw((Z, v) -> vec(positive.(Z)))
        @test_throws "NaN or Inf at v = 0" draw((Z, v) -> v > 0 ? zeros_(Z) : fill(NaN, size(Z, 2)))
        @test_throws "NaN or Inf at v = 0" draw((Z, v) -> v > 0 ? zeros_(Z) : fill(Inf, size(Z, 2)))
        @test_throws "cannot be normalised" draw((Z, v) -> v > 0 ? zeros_(Z) : fill(-Inf, size(Z, 2)))
        # everything clamped: the draws are the clamp, unless the likelihood excludes it
        @test draw((Z, v) -> vec(positive.(Z)); ρ = Inf) == fill(0.3, 1, 20)
        @test_throws "cannot be normalised" draw((Z, v) -> vec(positive.(-Z)); ρ = Inf)
    end
end
