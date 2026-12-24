# F20: one distance network, asked in both directions. How wrong is the worst single query?
#
# Relations: the fold x = y² for y in [-1, 1], and the extra answer {y = 0, |x| <= 1} ∪ {(0, 1)}, whose
# answers do not vary continuously with x. A model u within ε of the distance to R (maximum norm)
# accepts S = {u <= ε}. The theorem in "Uniform Approximation of Compact Relations" §2: every
# true answer is accepted, and in a direction with modulus ω the worst accepted answer is at most
# 2ε + ω(2ε) away. ω(r) = √r for the fold asked for y, 2r - r² asked for x.
#
# 1. Exact tubes {d <= r}: worst error over all queries, both directions, against the bound; what grids
#    of queries report, and the query r/2 for the extra answer.
# 2. A network with random ReLU features and fitted output weights, one per relation. ε is the largest
#    error over every point evaluated here. Wrong answers and missed answers are reported separately,
#    also for thresholds below ε.
#   julia -t auto bench/fibre_errors.jl     (standard library only; LENTICULUM_SMOKE=true: smaller)
using LinearAlgebra: I, Symmetric, cholesky
using Printf: @printf
using Random: Xoshiro
using Statistics: mean

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

slope(r, e) = (u = log.(r) .- mean(log.(r)); sum(u .* log.(e)) / sum(abs2, u))

# ── the relations ────────────────────────────────────────────────────────────────────────────────
"Is the fold within r of (x, y)? The y' within r of y have squares in an interval; compare with x."
function fold_within(x, y, r)
    a, b = max(y - r, -1.0), min(y + r, 1.0)
    a > b && return false
    hi = max(a^2, b^2)
    lo = a <= 0 <= b ? 0.0 : min(a^2, b^2)
    return lo <= x + r && hi >= x - r
end
"Distance to the fold in the maximum norm, by bisection."
function fold_distance(x, y)
    lo, hi = 0.0, 4.0
    for _ in 1:45
        m = (lo + hi) / 2
        fold_within(x, y, m) ? (hi = m) : (lo = m)
    end
    return hi
end
extra_distance(x, y) = min(max(abs(y), abs(x) - 1, 0.0), max(abs(x), abs(y - 1)))

# A direction: the queries, the true answers of a query, its bound ω, and the point (x, y).
const FOLD_Y = (name = "fold, ask y", truth = x -> [-sqrt(x), sqrt(x)], ω = r -> min(sqrt(r), 1.0), point = (q, a) -> (q, a), q = (0.0, 1.0), a = (-1.25, 1.25))
const FOLD_X = (name = "fold, ask x", truth = y -> [y^2], ω = r -> 1 - max(1 - r, 0.0)^2, point = (q, a) -> (a, q), q = (-1.0, 1.0), a = (-0.25, 1.25))
const EXTRA_Y = (name = "extra, ask y", truth = x -> x == 0 ? [0.0, 1.0] : [0.0], ω = r -> 1.0, point = (q, a) -> (q, a), q = (-1.0, 1.0), a = (-0.5, 1.5))

# ── 1. exact tubes ───────────────────────────────────────────────────────────────────────────────
"Farthest accepted answer from the true ones, from the end points of the tube's fibre."
function tube_error(::Val{:fold_y}, x, r)
    s = sqrt(x)
    outer, inner = sqrt(min(x + r, 1.0)) + r, sqrt(max(x - r, 0.0)) - r
    @assert fold_distance(x, outer) <= r + 1e-12 && fold_distance(x, outer + 1e-6) > r
    return max(outer - s, s - max(inner, 0.0))
end
function tube_error(::Val{:fold_x}, y, r)
    a = abs(y)
    hi, lo = min(a + r, 1.0)^2 + r, max(a - r, 0.0)^2 - r
    @assert fold_distance(hi, y) <= r + 1e-12 && fold_distance(hi + 1e-6, y) > r
    return max(hi - y^2, y^2 - lo)
end
# y = 0 is thickened to |y| <= r; 1 ± r is accepted for |x| <= r and is a true answer's only at x = 0
function tube_error(::Val{:extra_y}, x, r)
    near = abs(x) <= r
    @assert (extra_distance(x, 1 + r) <= r + 1e-12) == near && extra_distance(x, r) <= r + 1e-12
    @assert extra_distance(x, r + 1e-6) > r                    # r < 1/2: nothing between the two parts
    return near && x != 0 ? 1 + r : r
end

midpoints(a, b, n) = [a + (b - a) * (i - 0.5) / n for i in 1:n]

function tubes()
    rs = [2.0^-j for j in 3:(SMOKE ? 5 : 16)]
    println("1. exact tubes of radius r: worst error over queries")
    println("   direction     r        worst      bound      10 queries  100        1000       probes")
    for (key, d) in ((:fold_y, FOLD_Y), (:fold_x, FOLD_X), (:extra_y, EXTRA_Y))
        worst = Float64[]
        for r in rs
            # the critical queries: the ends and the merger of the fold, half the radius for the extra answer
            probes = key === :extra_y ? [0.0, r / 2] : [d.q..., 0.0]
            grid(n) = maximum(tube_error(Val(key), q, r) for q in midpoints(d.q..., n))
            p = maximum(tube_error(Val(key), q, r) for q in probes)
            w = max(p, grid(SMOKE ? 100 : 100_000))
            bound = r + d.ω(r)
            @assert p ≈ w ≈ bound                             # the bound is attained, at a probe
            # evenly spaced queries miss the extra answer as soon as r is below half their spacing
            key === :extra_y && for n in (10, 100, 1000)
                @assert (grid(n) > 1) == (r >= 1 / n)
            end
            push!(worst, w)
            r in (rs[1], rs[end ÷ 2], rs[end]) &&
                @printf("   %-13s 2^-%-5d %.3e  %.3e  %.3e   %.3e  %.3e  %.3e\n", d.name, -log2(r), w, bound, grid(10), grid(100), grid(1000), p)
        end
        @printf("   %-13s slope of log error against log r: %.3f\n", d.name, slope(rs, worst))
    end
end

# ── 2. a fitted distance network ─────────────────────────────────────────────────────────────────
struct Network
    W::Matrix{Float64}      # hidden weights and bias, one row per unit
    c::Vector{Float64}      # output weights, the last is the constant
end
"Points as the columns of a 3 × n matrix [x; y; 1]."
columns(points) = [(p[1], p[2], 1.0)[i] for i in 1:3, p in vec(points)]
features(W, Z) = vcat(max.(W * Z, 0.0), ones(1, size(Z, 2)))
function (u::Network)(Z)
    out = Vector{Float64}(undef, size(Z, 2))
    for part in Iterators.partition(axes(Z, 2), 4096)
        out[part] = features(u.W, Z[:, part])' * u.c
    end
    return out
end

"Random ReLU units whose kinks cross the box, output weights by least squares with a small ridge."
function fit(rng, distance, xs, ys, width; n = SMOKE ? 40 : 160)
    θ = 2π .* rand(rng, width)
    px, py = xs[1] .+ (xs[2] - xs[1]) .* rand(rng, width), ys[1] .+ (ys[2] - ys[1]) .* rand(rng, width)
    W = hcat(cos.(θ), sin.(θ), -(cos.(θ) .* px .+ sin.(θ) .* py))
    points = vec([(x, y) for x in range(xs..., n), y in range(ys..., n)])
    Φ = features(W, columns(points))
    t = [distance(x, y) for (x, y) in points]
    A = Φ * Φ'
    c = cholesky(Symmetric(A + 1e-9 * maximum(A) * I)) \ (Φ * t)
    return Network(W, c)
end

"For each query: the answers looked at (a grid and the true ones), the model's values, the truth."
function scan(u, distance, d, queries, m)
    err = 0.0
    rows = map(queries) do q
        truth = d.truth(q)
        answers = vcat(collect(range(d.a..., m)), truth)
        points = [d.point(q, a) for a in answers]
        v = u(columns(points))
        err = max(err, maximum(abs(v[i] - distance(points[i]...)) for i in eachindex(v)))
        (; q, truth, answers, v)
    end
    return rows, err
end

"""
Accept u <= τ. `wrong`: the farthest accepted answer from the truth, and its query. `refused`: share of
true answers that are refused; `missed`: the farthest true answer from the accepted ones, over the
queries with an accepted answer; `empty`: share of queries without one. `lost`: among the queries with
two true answers and an accepted one, the share in which every accepted answer is nearer to the same true one.
"""
function score(rows, τ)
    wrong, at, missed = 0.0, NaN, 0.0
    refused = total = empty = double = lost = 0
    for (; q, truth, answers, v) in rows
        S = answers[v .<= τ]
        nt = length(truth)
        total += nt
        refused += count(>(τ), @view v[end-nt+1:end])
        isempty(S) && (empty += 1; continue)
        if nt == 2 && truth[1] != truth[2]
            double += 1
            lost += !(any(a -> abs(a - truth[1]) <= abs(a - truth[2]), S) && any(a -> abs(a - truth[2]) <= abs(a - truth[1]), S))
        end
        e = maximum(minimum(abs(a - b) for b in truth) for a in S)
        e > wrong && ((wrong, at) = (e, q))
        missed = max(missed, maximum(minimum(abs(a - b) for a in S) for b in truth))
    end
    return (; wrong, at, refused = refused / total, missed, empty = empty / length(rows), lost = double < 10 ? NaN : lost / double)
end

function networks(rng)
    nq, m = SMOKE ? (20, 101) : (400, 1001)
    println("2. fitted networks, ", nq, " queries at midpoints and the probes, answers on a grid of ", m)
    println("   direction     units  ε         threshold  worst wrong  bound     at query   grid only   refused  missed    empty   branch lost")
    for (distance, xs, ys, ds) in ((fold_distance, (-0.25, 1.25), (-1.25, 1.25), (FOLD_Y, FOLD_X)),
                                   (extra_distance, (-1.0, 1.0), (-0.5, 1.5), (EXTRA_Y,)))
        for width in (SMOKE ? (50,) : (100, 400, 1600))
            u = fit(rng, distance, xs, ys, width)
            box = vec([(x, y) for x in range(xs..., SMOKE ? 101 : 601), y in range(ys..., SMOKE ? 101 : 601)])
            ε0 = maximum(abs.(u(columns(box)) .- [distance(p...) for p in box]))
            ε = ε0
            scans = map(ds) do d
                # probes: the ends and the middle, and for the extra answer radii down from 2ε
                probes = d === EXTRA_Y ? [0.0; [s * f * ε0 for s in (-1, 1) for f in (0.25, 0.5, 1.0, 2.0)]] : [d.q..., 0.0]
                grid, e1 = scan(u, distance, d, midpoints(d.q..., nq), m)
                extra, e2 = scan(u, distance, d, unique(probes), m)
                ε = max(ε, (1 + 1e-9) * e1, (1 + 1e-9) * e2)      # above rounding
                (d, grid, extra)
            end
            for (d, grid, extra) in scans, f in (1.0, 0.5, 0.25)
                all = score([grid; extra], f * ε)
                bound = 2ε + d.ω(2ε)
                if f == 1.0      # the theorem, at the points looked at
                    d === EXTRA_Y && @assert all.wrong >= 1        # a query beside x = 0 gets the extra answer
                    @assert all.refused == 0 && all.empty == 0 && all.wrong <= bound * (1 + 1e-9)
                end
                @printf("   %-13s %-6d %.2e  %.2f ε     %.3f        %.3f     %+.4f    %.3f       %4.1f%%    %.3f     %4.1f%%   %s\n", d.name, width, ε, f,
                    all.wrong, bound, all.at, score(grid, f * ε).wrong, 100 * all.refused, all.missed, 100 * all.empty, isnan(all.lost) ? "-" : string(round(100 * all.lost; digits = 1), "%"))
            end
        end
    end
end

function main()
    tubes()
    networks(Xoshiro(20))
    return nothing
end

main()
