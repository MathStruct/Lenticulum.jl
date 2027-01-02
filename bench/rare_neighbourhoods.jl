# V127: asking a model for the answer at a point, through a neighbourhood of radius r around it.
#
# The evidence x lies in [0, 1], the query is x = 0, and a ball of radius r has the mass r^d. The answers are a and b at distance D = 1.
# The truth gives b the weight t(x) = L x^β, so the exact answer at 0 is a. The laws are tables on N cells of equal mass.
# The bounds are proved in lean/Lenticulum/RareEvidence.lean; what is checked here is how sharp they are, and the hand arguments of the note
# vault/Research Questions/Rare Evidence and Shrinking Neighbourhoods.md.
#
# 1. A joint error δ in total variation: the worst model for each radius, the best radius, and the exponent of the error.
# 2. Evidence that is exponentially rare near the query, a ball of radius r with the mass exp(1 - 1/r): only a power of 1/log(1/δ) is left.
# 3. A joint error ε in W₁: two worlds that differ by a pair of opposite bumps, and the cost of moving one joint law into the other.
# 4. A joint error in W₁ and tent weights: random tables whose atoms are moved, against the bound of `soft_model_error`.
#   julia bench/rare_neighbourhoods.jl     (standard library only; LENTICULUM_SMOKE=true: smaller)
using Printf: @printf, @sprintf
using Random: Xoshiro

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const N = SMOKE ? 2 * 10^5 : 2 * 10^7
const L = 0.5

"Slope of log y against log x between the first and the last point."
slope(x, y) = log(y[end] / y[1]) / log(x[end] / x[1])

"""
Errors of the answer given the first k cells, for k on a grid: the smoothing bias, and the bias plus the error of the worst model, which moves
the mass δ from a to b inside the ball. `radius(m)` is the radius of the ball of mass m.
"""
function errors(radius, β, δs)
    ks = unique(round.(Int, exp.(range(log(10), log(N), length = SMOKE ? 200 : 2000))))
    best = fill((Inf, 0.0, 0.0), length(δs))
    bmass, next = 0.0, 1
    for k in 1:N
        bmass += L * radius((k - 0.5) / N)^β / N
        (next <= length(ks) && k == ks[next]) || continue
        next += 1
        m = k / N
        for (i, δ) in enumerate(δs)
            bmass + δ <= m || continue                       # there must be enough mass at a to move
            e = (bmass + δ) / m
            @assert e <= (L * radius(m)^β + δ / m) * (1 + 1e-9)   # ball_error
            e < best[i][1] && (best[i] = (e, radius(m), bmass / m))
        end
    end
    return best
end

function total_variation()
    println("1. joint error δ in total variation, mass r^d, bias L r^β, L = ", L, "; the best radius against the worst model")
    println("   d    β     δ         best radius   error      its bias   lower bound   proved bound   slope   β/(β+d)")
    δs = SMOKE ? [1e-2, 1e-3] : [1e-2, 1e-3, 1e-4, 1e-5]
    for d in (1, 2, 4), β in (0.5, 1.0)
        best = errors(m -> m^(1 / d), β, δs)
        for (i, δ) in enumerate(δs)
            e, r, bias = best[i]
            scale = L * (δ / L)^(β / (β + d))
            @assert scale / 2 <= e <= 2scale                 # rate_optimal and rate
            last = i == length(δs) ? @sprintf("%.3f   %.3f", slope(δs, first.(best)), β / (β + d)) : ""
            @printf("   %d    %.1f   %.0e     %.2e      %.2e   %.2e   %.2e      %.2e       %s\n", d, β, δ, r, e, bias, scale / 2, 2scale, last)
        end
        @assert abs(slope(δs, first.(best)) - β / (β + d)) < 0.02
    end
end
function thin_evidence()
    println("2. mass exp(1 - 1/r), β = 1: the radius 2/log(1/δ) has a mass above √δ")
    println("   δ         best radius   error      bound L·2/log(1/δ) + √δ")
    δs = SMOKE ? [1e-2, 1e-3] : [1e-2, 1e-3, 1e-4, 1e-5]
    for (δ, (e, r, _)) in zip(δs, errors(m -> 1 / (1 - log(m)), 1.0, δs))
        bound = 2L / log(1 / δ) + sqrt(δ)
        @assert e <= bound
        @printf("   %.0e     %.3f         %.2e   %.2e\n", δ, r, e, bound)
    end
end

# World 0 gives b the weight 1/2 everywhere. World 1 adds A = L r^β / 2 on [0, r] and takes the same mass away on (r, 2r]. In each branch the
# mass is moved along the line, so ∫ |difference of the distribution functions| is the cost of a plan, and W₁ is at most the sum.
function two_bumps()
    println("3. joint error ε in W₁: weight 1/2 against the same with a pair of opposite bumps at the radii r and 2r")
    println("   d    β     r         gap at x = 0   cost ε of a plan   bound 2 L r^(β+d+1)   slope of the gap   β/(β+d+1)")
    n = SMOKE ? 2000 : 200_000
    for d in (1, 2, 4), β in (0.5, 1.0)
        rs, gaps, costs = [2.0^-k for k in 1:6], Float64[], Float64[]
        for r in rs
            A = L * r^β / 2
            B = A * r^d / ((2r)^d - r^d)
            bump(x) = x <= r ? A : x <= 2r ? -B : 0.0
            cdf, cost, moved = 0.0, 0.0, 0.0
            for i in 1:n                                     # cells of [0, 2r]
                x, dx = 2r * (i - 0.5) / n, 2r / n
                @assert abs(bump(x) - bump(0.0)) <= L * x^β || x < r   # inside the ball the difference is 0
                @assert 0 <= 0.5 + bump(x) <= 1
                cdf += bump(x) * ((2r * i / n)^d - (2r * (i - 1) / n)^d)
                cost += 2 * abs(cdf) * dx                    # two branches
            end
            @assert abs(cdf) < 1e-12                         # the masses balance: the evidence and both branches keep their mass
            @assert cost <= 2L * r^(β + d + 1)
            push!(gaps, A); push!(costs, cost)
        end
        s = slope(costs, gaps)
        @assert abs(s - β / (β + d + 1)) < 0.01
        @printf("   %d    %.1f   %.1e   %.2e       %.2e           %.2e              %.3f              %.3f\n", d, β, rs[end], gaps[end], costs[end],
            2L * rs[end]^(β + d + 1), s, β / (β + d + 1))
    end
end

function tent_weights()
    trials = SMOKE ? 2000 : 200_000
    rng = Xoshiro(1)
    worst = Dict(:random => 0.0, :hostile => 0.0)
    hard = checked = 0
    for t in 1:trials, kind in (:random, :hostile)
        n, r = rand(rng, 3:12), 0.05 + 0.9rand(rng)
        x, y, w = 2 .* rand(rng, n) .- 1, Float64.(rand(rng, Bool, n)), rand(rng, n)
        w ./= sum(w)
        step = 0.3r * rand(rng) .* rand(rng, n)
        # the hostile move brings the evidence of one answer closer to the query and takes that of the other away
        x2 = kind == :random ? x .+ step .* randn(rng, n) : x .- step .* sign.(x) .* (2 .* y .- 1)
        ε = sum(w .* abs.(x2 .- x))                          # the cost of this plan, at least W₁
        tent(s) = max(0.0, 1 - abs(s) / r)
        p, q = sum(w .* tent.(x)), sum(w .* tent.(x2))
        (p > 0 && q > 0 && ε > 0) || continue            # the theorem needs weight in both laws
        checked += 1
        gap = abs(sum(w .* tent.(x) .* y) / p - sum(w .* tent.(x2) .* y) / q)
        bound = ε * (1 + 1 / r) / p
        @assert gap <= bound * (1 + 1e-9)
        worst[kind] = max(worst[kind], gap / bound)
        inside, inside2 = abs.(x) .<= r, abs.(x2) .<= r
        if any(inside) && any(inside2)
            hard += abs(sum((w .* y)[inside]) / sum(w[inside]) - sum((w .* y)[inside2]) / sum(w[inside2])) > ε * (1 + 1 / r) / sum(w[inside])
        end
    end
    @printf("4. tent weights, %d tables of each kind, %d in all with weight in both laws and a cost: largest error over the bound ε (1 + D/r) / mass: random moves %.2f, hostile moves %.2f\n", trials, checked,
        worst[:random], worst[:hostile])
    @printf("   the same expression with the mass of the hard ball is exceeded by the hard ball in %d of them\n", hard)
    @assert hard > 0
end

total_variation(); println()
thin_evidence(); println()
two_bumps(); println()
tent_weights()
