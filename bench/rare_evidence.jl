# F22: one joint table p(x, y), a model q of it, and the conditional laws q gives for rare evidence.
#
# x is the evidence, y one of two branches. δ is the total variation (TV) between p and q, m the mass of the
# evidence under p. A model is asked in both directions, y given x and x given y.
#
# 1. The bound TV(p(·|A), q(·|A)) <= δ / max(p(A), q(A)), for every pair of tables with small denominators,
#    in exact fractions.
# 2. One table whose evidence x = 1, 2, … has the masses 1/2, 1/4, …; q swaps the weights of the two
#    branches at one x. Support, TV and Wasserstein distance (W₁) in both directions. The branches lie at
#    ±1, or at ±2^-x, where they merge as the evidence gets rare.
# 3. A fit that makes this error by itself: common and rare evidence with opposite weights, and the
#    best model (in likelihood) in which x and y are independent.
# 4. Tables fitted to N samples of the table of 2: maximum likelihood, and with 1/2 added to every count.
#   julia bench/rare_evidence.jl     (standard library only; LENTICULUM_SMOKE=true: smaller)
using Printf: @printf
using Random: Xoshiro
using Statistics: median

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const Q = Rational{Int}

tv(p, q) = sum(abs, p .- q) / 2
"W₁ on the line between two laws on the same increasing points."
function wasserstein(points, p, q)
    total, gap = zero(eltype(p)) * first(points), zero(eltype(p))
    for i in 1:length(points)-1
        gap += p[i] - q[i]
        total += abs(gap) * (points[i + 1] - points[i])
    end
    return total
end
condition(v) = v ./ sum(v)

# ── 1. the bound ─────────────────────────────────────────────────────────────────────────────────
"All vectors of n nonnegative integers with sum s."
compositions(n, s) = n == 1 ? [[s]] : [[k; c] for k in 0:s for c in compositions(n - 1, s - k)]

"Integer tables of the same sum s are compared by cross multiplication, without rounding."
function bound()
    println("1. TV(p(·|A), q(·|A)) <= δ / max(p(A), q(A)), all pairs of tables with entries k/s, A a row or a column")
    for (rows, cols, s) in (SMOKE ? ((2, 2, 4),) : ((2, 2, 8), (2, 3, 6)))
        tables = [reshape(c, rows, cols) for c in compositions(rows * cols, s)]
        queries = [[CartesianIndices((i:i, 1:cols)) for i in 1:rows]; [CartesianIndices((1:rows, j:j)) for j in 1:cols]]
        checked = attained = beyond = 0
        for p in tables, q in tables
            p == q && continue
            δ = sum(abs, p .- q) // 2s
            for A in queries
                a, b = view(p, A), view(q, A)
                m, n = sum(a), sum(b)
                (m == 0 || n == 0) && continue
                t = sum(abs(a[i] * n - b[i] * m) for i in eachindex(a)) // (2m * n)
                checked += 1
                @assert t <= δ * s // max(m, n)
                attained += t == δ * s // m && n <= m
                beyond += t > δ * s // 2m                      # half the bound would be wrong
            end
        end
        @printf("   %d × %d, s = %d: %d conditional laws, bound δ/m attained in %d, half of it exceeded in %d\n", rows, cols, s, checked, attained, beyond)
        @assert attained > 0
    end
end

# ── 2. swapped weights ───────────────────────────────────────────────────────────────────────────
"Evidence 1 … K with masses 1/2, 1/4, …, the last one twice; branch weights (9/10, 1/10) everywhere."
function halving(K)
    mass = [1 // 2^min(k, K - 1) for k in 1:K]
    return mass .* Q[9//10 1//10]
end

function swapped()
    K = SMOKE ? 6 : 21
    p = halving(K)
    @assert sum(p) == 1
    println("2. weights 9/10, 1/10 swapped at one evidence x of ", K, "; exact")
    println("   x    mass m    joint δ   δ/m   TV y|x   TV x|y (branch 1, 2)   W₁ y|x: at ±1   at ±2^-x")
    for x in 1:K-1
        q = copy(p); q[x, :] = p[x, [2, 1]]
        @assert (q .> 0) == (p .> 0)                           # the support is right in every direction
        δ, m = tv(p, q), sum(p[x, :])
        t = tv(condition(p[x, :]), condition(q[x, :]))
        @assert t == δ / m == 4 // 5                           # the bound is attained
        back = [tv(condition(p[:, j]), condition(q[:, j])) for j in 1:2]
        @assert all(back[j] <= δ / max(sum(p[:, j]), sum(q[:, j])) for j in 1:2)
        w = [wasserstein([-s, s], condition(p[x, :]), condition(q[x, :])) for s in (1 // 1, 1 // 2^x)]
        @assert w[1] == 2t && w[2] == 2t // 2^x == 2δ          # 2^-x is the mass m here
        x in (1, 2, 5, 10, 20) && @printf("   %-4d %.2e  %.2e  %.2f  %.2f     %.2e  %.2e     %.2f            %.2e\n", x, m, δ, δ / m, t, back..., w...)
    end
end

# ── 3. a model without interaction ───────────────────────────────────────────────────────────────
function independent()
    println("3. common evidence with weights (9/10, 1/10), rare evidence with (1/10, 9/10); best independent model")
    println("   rare mass  joint δ   KL        TV y|common  TV y|rare  δ/m    TV x|y (branch 1, 2)")
    for j in (SMOKE ? (2, 6) : (2, 4, 7, 10, 14, 17))
        m = 1 // 2^j
        p = [(1 - m) * 9//10 (1 - m) * 1//10; m * 1//10 m * 9//10]
        q = sum(p; dims = 2) * sum(p; dims = 1)                # maximum likelihood: the product of the marginals
        kl = sum(Float64(a) * log(Float64(a) / Float64(b)) for (a, b) in zip(p, q))
        δ = tv(p, q)
        t = [tv(condition(p[i, :]), condition(q[i, :])) for i in 1:2]
        back = [tv(condition(p[:, i]), condition(q[:, i])) for i in 1:2]
        @assert t == [4m // 5, 4 * (1 - m) // 5] && δ == 8m * (1 - m) // 5
        @printf("   2^-%-6d  %.2e  %.2e  %.2e     %.3f      %.2f   %.2e  %.2e\n", j, δ, kl, t..., δ / m, back...)
    end
end

# ── 4. tables from samples ───────────────────────────────────────────────────────────────────────
"Counts of N draws from the table p, by inversion."
function sample_counts(rng, cumulative, shape, N)
    c = zeros(Int, shape)
    for _ in 1:N
        c[min(searchsortedfirst(cumulative, rand(rng)), length(c))] += 1
    end
    return c
end

function sampled(rng)
    K, N, fits = SMOKE ? (8, 200, 100) : (15, 10_000, 1000)
    p = Float64.(halving(K))
    cumulative = cumsum(vec(p))
    δs = zeros(fits, 2)
    ts = zeros(fits, K, 2)                                     # NaN: the evidence was never seen
    lost = zeros(Int, K); unseen = zeros(Int, K)
    for f in 1:fits
        c = sample_counts(rng, cumulative, size(p), N)
        for (i, a) in enumerate((0.0, 0.5))
            q = (c .+ a) ./ sum(c .+ a)
            δs[f, i] = tv(p, q)
            for x in 1:K
                ts[f, x, i] = sum(q[x, :]) == 0 ? NaN : tv(condition(p[x, :]), condition(q[x, :]))
                m = max(sum(p[x, :]), sum(q[x, :]))
                @assert isnan(ts[f, x, i]) || ts[f, x, i] <= δs[f, i] / m * (1 + 1e-9)
            end
        end
        for x in 1:K
            seen = sum(c[x, :]) > 0
            unseen[x] += !seen
            lost[x] += seen && minimum(c[x, :]) == 0
        end
    end
    println("4. ", fits, " tables fitted to ", N, " samples; median joint δ ", round(median(δs[:, 1]); sigdigits = 3), " (likelihood), ", round(median(δs[:, 2]); sigdigits = 3), " (1/2 added)")
    println("   x    expected  evidence  a branch  median TV y|x        median δ/m")
    println("        samples   unseen    lost      likelihood  1/2 added")
    for x in 1:K-1
        m = sum(p[x, :])
        # the shares have closed forms: no sample at x; one branch without a sample and the other with one
        exact = ((1 - m)^N, sum((1 - b)^N for b in p[x, :]) - 2 * (1 - m)^N)
        for (count, e) in ((unseen[x], exact[1]), (lost[x], exact[2]))
            @assert abs(count / fits - e) <= 5 * sqrt(e * (1 - e) / fits) + 5 / fits
        end
        seen = filter(!isnan, ts[:, x, 1])
        if isodd(x) || x == K - 1
            @printf("   %-4d %-8.3g  %5.1f%%    %5.1f%%    %.3f       %.3f      %.3g\n", x, N * m, 100 * unseen[x] / fits, 100 * lost[x] / fits,
                isempty(seen) ? NaN : median(seen), median(ts[:, x, 2]), median(δs[:, 1]) / m)
        end
    end
end

function main()
    bound()
    swapped()
    independent()
    sampled(Xoshiro(22))
    return nothing
end

main()
