# F60: a likelihood given as a function, in the twisted sampler. Four oracles:
#   - a Gaussian likelihood as a function takes the same draws, up to rounding, as the same soft evidence through ρ, as long as the limit on the guidance (`_most`),
#     which only a function has, does not act (`sampler.md` §6);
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

# the same with a guidance limit of half a standard deviation, which acts all the time but leaves enough effective chains to test the law. With the usual 10 a step that is
# limited costs a chain nearly all its weight, so no feasible number of chains shows the law
struct GentlyLimited
    f::Any
end
(l::GentlyLimited)(Z, v) = l.f(Z, v)
VariationalDiffusion._most(::GentlyLimited, T) = T(0.5)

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

    @testset "the law while the limit on the guidance acts, $steps steps" for (steps, seed, r, (z, prior)) in processes
        l = twopeaks.(z)
        p = normalize(prior .* exp.(l .- maximum(l)), 1)
        moved, all_ = Threads.Atomic{Int}(0), Threads.Atomic{Int}(0)
        # a gradient a thousand times too large
        function f(Z, v)
            G = 1000 .* slope.(twopeaks, Z)
            v > 0 && (Threads.atomic_add!(moved, count(>(50), abs.(G))); Threads.atomic_add!(all_, length(G)))
            return (vec(twopeaks.(Z)) ./ (1 + 5v), G)
        end
        Zs = runs(k -> first(implicit_sample(r[1], [0.0], [0.0], r[2], r[3]; n = 2000, steps, twisted = true, likelihood = GentlyLimited(f), rng = Xoshiro(300seed + k))))
        @test moved[] > 0.9all_[]
        for q in (0.1, 0.3, 0.5, 0.7, 0.9)
            a = quantile_(z, p, q)
            @test near([mean(<(a), Z) for Z in Zs], q)
        end
    end
    @testset "the weight of a limited step" begin
        # log N(Y; M, sd²) - log N(Y; M + sd² G, sd²) with G limited to ±10/sd, and N(clamp; M, sd²) without its constant where the coordinate is set
        rng = Xoshiro(64)
        M, G, z, sd = randn(rng, 3, 50), 200 .* randn(rng, 3, 50), [0.0, 0.0, 0.4], 0.3
        Y, w = VariationalDiffusion._guided_draw(rng, M, sd, G, [false, false, true], z, 10.0)
        L = clamp.(G, -10 / sd, 10 / sd)
        @test count(L .!= G) > 100
        logn(y, m) = -abs2((y - m) / sd) / 2
        @test w ≈ [sum(logn(Y[i, j], M[i, j]) - (i == 3 ? 0.0 : logn(Y[i, j], M[i, j] + sd^2 * L[i, j])) for i in 1:3) for j in 1:50]
        @test all(==(0.4), Y[3, :])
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
            # 61 levels. For a product the check at the end then asks for the draws and their neighbours on the free coordinate, all at v = 0
            @test issorted(last.(seen); rev = true) && findfirst(iszero, last.(seen)) == 61 && length(seen) == (m isa ProductRelation ? 64 : 61)
            @test issubset(eachcol(Z), eachcol(seen[61][1]))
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

    @testset "the checks of a product measure the likelihood's curvature" begin
        one_(widths, weights) = product([relation([0.0;;], w) => 1:1 for w in widths], 1; weights)
        run_((m, ps, st), f; n = 2000, seed = 6) = first(implicit_sample(m, [0.0], [0.0], ps, st; n, steps = 200, twisted = true, likelihood = AnyLikelihood(f), rng = Xoshiro(seed)))
        # exp(-c z²/2), widened; for c < 0 it widens the law
        curved(c) = (Z, v) -> (λ = c / (1 + abs(c) * v); (-λ / 2 .* vec(Z .^ 2), -λ .* Z))
        @test_throws "smaller tmin" run_(one_([0.001, 0.001], [1, 1]), gaussian([0.0], [1.0]))
        # sharp evidence on a wide product is no error, as for ρ
        @test std(run_(one_([1.0, 1.0], [1, 1]), gaussian([0.0], [1000.0]))) ≈ 1e-3 rtol = 0.1
        # draws in the valley between two components, where the curvature of the relations is negative
        valley = product([relation([-1.0 1.0], 0.5) => 1:1, relation([0.0;;], 3.0) => 1:1], 1)
        x = range(-6.0, 6.0; length = 6001)
        second(logp) = (l = logp.(x); p = exp.(l .- maximum(l)); sum(p .* x .^ 2) / sum(p))
        exact = second(z -> logmix((z,), [-1.0 1.0], 0.5, [0.5, 0.5]) - z^2 / 18 - 25z^2 / 2)
        Zs = runs(k -> run_(valley, gaussian([0.0], [5.0]); n = 1000, seed = k))
        @test near(mean.(Zs), 0)
        @test near([mean(abs2, Z) for Z in Zs], exact; extra = 0.11exact)
        # N(0, 1) over the root of N(0, 1/4) has the precision 1 - 2. The likelihood lifts it to 1 - 2 + 9, or not far enough
        sep = one_([1.0, 0.5], [1, -0.5])
        Zs = runs(k -> run_(sep, gaussian([0.0], [3.0]); n = 1000, seed = k))
        @test near([mean(abs2, Z) for Z in Zs], 1 / 8; extra = 0.11 / 8)
        @test_logs (:warn, r"no normalisable law") match_mode = :any run_(sep, gaussian([0.0], [0.5]))
        # for soft evidence the curvature is known, and it is refused
        @test_throws "no normalisable law" implicit_sample(sep[1], [0.0], [0.5], sep[2], sep[3]; n = 2000, steps = 200, twisted = true, rng = Xoshiro(6))
        # so does a wall, which has no curvature: exp(z²/2) on [-1, 1]
        Z = run_(sep, (Z, v) -> vec(v > 0 ? -Z .^ 2 ./ (1 + v) : ifelse.(abs.(Z) .< 1, 0.0, -Inf)))
        @test maximum(abs, Z) < 1

        # Review of #263, finding 1. Two far peaks beside a wide separator: valid, and was refused as "narrower than the noise at tmin"
        function peaks(c, width)
            return function (Z, v)
                u = width^2 + v
                l₁, l₂ = -(Z .+ c) .^ 2 ./ (2u), -(Z .- c) .^ 2 ./ (2u)
                l = logsumexp2.(l₁, l₂)
                q = exp.(l₂ .- l)
                return (vec(l), ((1 .- q) .* (-c .- Z) .+ q .* (c .- Z)) ./ u)
            end
        end
        for (width, c) in ((0.15, 1.0), (0.2, 1.5))
            exact = second(z -> -z^2 / 2 + z^2 / (4width^2) + first(first(peaks(c, 0.05)([z;;], 0.0))))
            Zs = runs(k -> run_(one_([1.0, width], [1, -0.5]), peaks(c, 0.05); n = 1000, seed = k))
            @test near([mean(abs2, Z) for Z in Zs], exact; extra = 0.11exact)
        end
        # a likelihood that widens the law from the precision 2222 to 222: the draws had 57 % of the variance, and were accepted
        @test_throws "smaller tmin" run_(one_([0.03, 0.03], [1, 1]), curved(-0.9 * 2 / 0.03^2))

        # The second review, findings 2a and 2b. Valid laws whose curvature sits where no draw may be: in a peak of g narrower than σ(tmin), or in a wall. They were refused in 3, 2 and 5 of these 5 seeds
        root(Z, v) = vec(-0.5 .* (Z .^ 2 .+ 1e-6 .+ v) .^ 0.25)
        wall(c, inner, outer) = (Z, v) -> vec(v > 0 ? -outer .* Z .^ 2 ./ (1 + v) : ifelse.(abs.(Z) .< c, inner .* Z .^ 2, -Inf))
        silent = (one_([10.0, 10.0], [1, 1]), root), (one_([1.0, 1.0], [1, 1]), wall(2.5, 1.2, 0.2))
        for (m, f) in silent, seed in 1:5
            @test_logs run_(m, f; n = 1000, seed)                                   # neither an error nor a warning: the relations alone have a law
        end
        Zs = runs(k -> run_(sep, wall(2.0, 0.0, 0.25); n = 1000, seed = k))         # may warn: the relations alone have none
        exact = second(z -> abs(z) < 2 ? z^2 / 2 : -Inf)
        @test near([mean(abs2, Z) for Z in Zs], exact; extra = 0.11exact)

        # random widths and curvatures of either sign: what is refused must have a wrong width by the theory of `_check_end`, what is accepted must be right. Without a law there is nothing to compare with,
        # and no warning either, since the relations have one
        rng, outcomes = Xoshiro(12), Int[]
        s = VPSDE()
        a², σ² = alpha(s, s.tmin)^2, sigma(s, s.tmin)^2
        n = 2000
        for _ in 1:24
            widths, weights = [exp(-6rand(rng)), 1.0], [0.3 + rand(rng), 1.0]
            Λ₀ = sum(weights ./ widths .^ 2)
            c = rand(rng, (exp(8rand(rng)), -Λ₀ * (0.3 + rand(rng))))
            Λ = Λ₀ + c
            B, L = sum(weights), sum(weights .* σ² ./ (a² .* widths .^ 2 .+ σ²))
            drawn = L * a² / σ² / (1 - L / B)^2 + c
            Z = try run_(one_(widths, weights), curved(c); n) catch e; e isa ArgumentError || rethrow(); nothing end
            if Λ <= 0
                # no law
            elseif Z === nothing
                @test abs(Λ / drawn - 1) > 0.05
            else
                # the check allows 10 % of the variance, the standard deviation of n/2 effective draws scatters by 1/√n
                @test std(vec(Z)) ≈ 1 / sqrt(max(Λ, 0)) rtol = 0.05 + 6 / sqrt(n)
            end
            push!(outcomes, Λ <= 0 ? 1 : Z === nothing ? 2 : 3)
        end
        @test sort(unique(outcomes)) == [1, 2, 3]
    end

    @testset "F61: a strong separator can hide missing tails" begin
        # The posterior exists, but at ρ = 20 the sampler returned only 82–83 % of its variance.
        prior = relation([0.0;;], 1.0)
        narrow = relation([0.0;;], 0.06)
        m, ps, st = product([prior => 1:1, narrow => 1:1], 1; weights = [1, -0.5])
        draw(ρ, seed; n, steps = 100, likelihood = nothing) = first(implicit_sample(m, [0.0], [ρ], ps, st;
            n, steps, twisted = true, likelihood, rng = Xoshiro(seed)))
        for (seed, n) in enumerate((60, 200, 1000))
            @test_throws "strong separator" draw(20.0, seed; n, steps = 200)
            @test_throws "strong separator" draw(0.0, seed; n, steps = 200, likelihood = AnyLikelihood(gaussian([0.0], [20.0])))
        end
        # The same separator under sharper evidence must remain usable.
        Zs = runs(k -> draw(40.0, k; n = 500))
        @test mean(mean(abs2, Z) for Z in Zs) ≈ 1 / (1 - 0.5 / 0.06^2 + 40^2) rtol = 0.1

        # A valid chain p(x, z) p(z, y) / p(z) with evidence on z. The first version refused it for a single draw in 23 % of the seeds
        c = -3:0.1:3
        w = normalize(exp.(-c .^ 2 ./ 2), 1)
        pair = relation([0.5 .* c'; c'], 0.5, w)
        chain, cp, cs = product([pair => 1:2, pair => [3, 2], relation(reshape(collect(c), 1, :), 0.5, w) => 2:2], 3; weights = [1, 1, -1])

        # What the check says over many seeds. It counts independent states, not the sets of random signs that one state is probed with: with these, 5 % of the
        # seeds refused the first product below at n = 1, and all of them returned a draw of the second, which has no law, without a word (review of #284)
        function verdicts(r, ρ, n; likelihood = nothing, seeds = 100)
            out = Vector{Symbol}(undef, seeds)
            Threads.@threads for k in 1:seeds
                log = Test.TestLogger()
                out[k] = Base.CoreLogging.with_logger(log) do
                    try
                        implicit_sample(r[1], zeros(length(ρ)), ρ, r[2], r[3]; n, steps = 100, twisted = true, likelihood, rng = Xoshiro(k))
                        isempty(log.logs) ? :accepted : any(l -> occursin("too few to check", l.message), log.logs) ? :undecided : :warned
                    catch e
                        e isa ArgumentError || rethrow()
                        occursin("strong separator", e.msg) ? :strong : occursin("no normalisable law", e.msg) ? :nolaw : rethrow()
                    end
                end
            end
            return Set(out)
        end
        wide = product([prior => 1:1, relation([0.0;;], 0.5) => 1:1], 1; weights = [1, -0.5])
        cases = (                                                                   # what is right, and with how many draws it has to be found
            (wide, [0.0], AnyLikelihood((Z, v) -> vec(-2 .* Z .^ 4)), :accepted),
            ((m, ps, st), [40.0], nothing, :accepted),
            ((chain, cp, cs), [0.0, 1.2, 0.0], nothing, :accepted),
            ((m, ps, st), [20.0], nothing, :strong),
            (wide, [0.5], nothing, :nolaw))
        for (r, ρ, likelihood, right) in cases
            @test verdicts(r, ρ, 1; likelihood) == verdicts(r, ρ, 2; likelihood) == Set([:undecided])
            @test verdicts(r, ρ, 30; likelihood) ⊆ Set([right, :undecided])         # resampling can leave too few states
            @test verdicts(r, ρ, 60; likelihood) == Set([right])
        end
        # a clamp on all that the separator sees leaves nothing to check
        @test verdicts((chain, cp, cs), [0.0, Inf, 0.0], 1) == Set([:accepted])

        # The standard error over states, against the true variance S = Σ w² of a weighted mean of independent numbers. With 81 of 100 draws from one chain the first
        # formula was 22 times too small (review of L-014)
        over_states, rng = VariationalDiffusion._variance_over_states, Xoshiro(61)
        for copies in ([81; ones(Int, 19)], fill(5, 20), [2, 1, 1])
            origin = reduce(vcat, fill.(eachindex(copies), copies))
            S = sum(abs2, copies ./ sum(copies))
            @test mean(only(over_states(randn(rng, length(copies))[origin]', origin)) for _ in 1:20_000) ≈ S rtol = 0.05
        end
        @test over_states([1.0 1.0], [3, 3]) == [Inf]
        # two sets of signs for one chain are averaged, and not counted as two states
        @test over_states([0.0 2.0 5.0 5.0], [1, 1, 2, 2]) == over_states([1.0 1.0 5.0 5.0], [1, 1, 2, 2])
        # 20 chains with equally many copies are 20 states, without rounding
        @test VariationalDiffusion._states(repeat(1:20, inner = 3)) >= 20 > VariationalDiffusion._states([1; 1; 2:20])
        @test VariationalDiffusion._states([fill(3, 81); 4:22]) ≈ 1 / 0.658
        # a negative weight that vanishes in the arithmetic of the draws is no separator, and one in a nested product is
        thin = relation([0.0;;], 1.0; T = Float32)[1]
        @test VariationalDiffusion._separated(ProductRelation(thin, thin; weights = [1.0, -1e-50]), 1, 1f0) == [false]
        nested = ProductRelation(ProductRelation(thin, thin; weights = [1.0, -0.5]), thin; weights = [1.0, 1.0])
        @test VariationalDiffusion._separated(nested, 1, 1f0) == [true] && VariationalDiffusion._separated(nested, 1, -1f0) == [true]
        # few draws are looked at in many dimensions, and a chain that gave most of them must be among them
        Z = zeros(100, 1000); Z[1, 51:950] .= 2
        h, = VariationalDiffusion._likelihood_curvature((X, v) -> -X[1, :] .^ 4, Z, [1:50; fill(51, 900); 52:101], falses(100), 1.0)
        @test h[1] ≈ 0.9 * 50 + 0.1 * 2 rtol = 0.05
        # all draws from one chain: the refusal of a product without a law stays, and the separator check is not decided
        check(r, D, n, origin) = (t = 1e-3; s = VPSDE(βmin = 0.1, βmax = 20.0); VariationalDiffusion._check_end(r[1], zeros(1, n), zeros(1, n), origin, t, [D], [0.5],
            VariationalDiffusion.alpha(s, t), VariationalDiffusion.sigma(s, t), r[2], r[3], Xoshiro(1), nothing))
        @test_logs (:warn, r"independent states") match_mode = :any @test_throws "no normalisable law" check(wide, 0.25, 30, fill(1, 30))
        @test_logs (:warn, r"independent states") check((m, ps, st), 400.0, 30, fill(1, 30))
        @test_throws "strong separator" check((m, ps, st), 400.0, 30, collect(1:30))

        # Known limits (`twisted.md`). For a few draws a product without a law gives a warning, no error. And a wide separator is refused, although its draws are right
        @test_broken verdicts(wide, [0.5], 1) == Set([:nolaw])
        @test_broken verdicts(wide, [2.0], 60) == Set([:accepted])

        # A separator inside a nested product acts only on its mapped coordinate.
        joint, p, s = product([prior => 1:1, (m, ps, st) => 2:2], 2)
        sample(ρ) = first(implicit_sample(joint, zeros(2), ρ, p, s; n = 60, steps = 80, twisted = true, rng = Xoshiro(1)))
        @test_throws "strong separator in coordinate 2" sample([0.0, 20.0])
        @test all(iszero, sample([20.0, Inf])[2, :])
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
