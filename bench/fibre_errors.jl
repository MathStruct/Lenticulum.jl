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
#    error over every point evaluated here, and at least the exact maximum of u on the relation, so that
#    no true answer at all is refused at ε. A query is decided on its whole fibre, not on a grid. Wrong answers and missed answers are reported separately,
#    also for thresholds below ε.
#   julia -t auto bench/fibre_errors.jl     (standard library only; LENTICULUM_SMOKE=true: smaller)
using LinearAlgebra: I, Symmetric, cholesky
using Printf: @printf, @sprintf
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

"""
Largest u on the relation, exact up to rounding. `curves` gives the relation as pieces (x(t), y(t)) for t in
[-1, 1], each coordinate p t² + q t + r. A unit is a quadratic in t there, so u is one between the sign
changes of the units, and its maximum lies at such a point or at a vertex between two of them.
"""
function largest_on(u, curves)
    best = -Inf
    for ((p1, q1, r1), (p2, q2, r2)) in curves
        at(t) = (p1 * t^2 + q1 * t + r1, p2 * t^2 + q2 * t + r2)
        breaks = [-1.0, 1.0]
        for (a, b, c) in eachrow(u.W)
            A, B, C = a * p1 + b * p2, a * q1 + b * q2, a * r1 + b * r2 + c
            Δ = B^2 - 4A * C
            Δ < 0 && continue
            s = -(B + copysign(sqrt(Δ), B)) / 2                 # stable for small A
            for t in (s / A, C / s)
                -1 < t < 1 && push!(breaks, t)
            end
        end
        sort!(breaks)
        mids = [(breaks[i] + breaks[i + 1]) / 2 for i in 1:length(breaks)-1]
        v, m = u(columns(at.(breaks))), u(columns(at.(mids)))
        vertices = Float64[]
        for i in eachindex(mids)
            α, β = v[i] + v[i + 1] - 2m[i], v[i + 1] - v[i]      # u = m + β s / 2 + α s² / 2 for s in [-1, 1]
            α < 0 && abs(β) < -2α && push!(vertices, mids[i] - β / 2α * (breaks[i + 1] - breaks[i]) / 2)
        end
        best = max(best, maximum(v), maximum(m))
        isempty(vertices) || (best = max(best, maximum(u(columns(at.(vertices))))))
    end
    return best
end

"""
For each query q: u on the whole fibre. It is linear between the kinks of the units, so its values at the
kinks, the ends, the true answers and their middle decide everything below. The second value is the
largest error at those points.
"""
function scan(u, distance, d, queries)
    err = zeros(length(queries))
    rows = map(enumerate(queries)) do (k, q)
        truth = unique(d.truth(q) .+ 0.0)
        z0, z1 = d.point(q, 0.0), d.point(q, 1.0)
        kinks = map(eachrow(u.W)) do (a, b, c)
            f0, f1 = a * z0[1] + b * z0[2] + c, a * z1[1] + b * z1[2] + c
            f0 / (f0 - f1)
        end
        answers = sort!([filter(a -> d.a[1] < a < d.a[2], kinks); d.a...; truth; mean(truth)])
        points = [d.point(q, a) for a in answers]
        v = u(columns(points))
        err[k] = maximum(abs(v[i] - distance(points[i]...)) for i in eachindex(v))
        (; q, truth, answers, v)
    end
    return rows, maximum(err)
end

"The accepted points that matter: accepted entries of `answers`, and where u crosses τ between two entries."
function accepted(answers, v, τ)
    S = answers[v .<= τ]
    for i in 1:length(v)-1
        (v[i] <= τ) != (v[i + 1] <= τ) && push!(S, answers[i] + (answers[i + 1] - answers[i]) * (τ - v[i]) / (v[i + 1] - v[i]))
    end
    return S
end

"""
Accept u <= τ, on whole fibres. `wrong`: the farthest accepted answer from the truth, and its query. `refused`:
share of true answers that are refused; `missed`: the farthest true answer from the accepted ones, over the
queries with an accepted answer; `empty`: share of queries without one. `lost`: among the `double` queries with
two true answers and an accepted one, those where every accepted answer is nearer to the same true one.
"""
function score(rows, τ)
    wrong, at, missed = 0.0, NaN, 0.0
    refused = total = empty = double = lost = 0
    for (; q, truth, answers, v) in rows
        S = accepted(answers, v, τ)
        total += length(truth)
        refused += count(b -> v[searchsortedfirst(answers, b)] > τ, truth)
        isempty(S) && (empty += 1; continue)
        if length(truth) == 2
            double += 1
            middle = mean(truth)
            lost += !(any(<=(middle), S) && any(>=(middle), S))
        end
        e = maximum(minimum(abs(a - b) for b in truth) for a in S)
        e > wrong && ((wrong, at) = (e, q))
        missed = max(missed, maximum(minimum(abs(a - b) for a in S) for b in truth))
    end
    return (; wrong, at, refused = refused / total, missed, empty = empty / length(rows), double, lost)
end

const LINE_AND_POINT = (((0.0, 1.0, 0.0), (0.0, 0.0, 0.0)), ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
const PARABOLA = (((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),)

function networks(rng)
    nq = SMOKE ? 20 : 400
    println("2. fitted networks, ", nq, " queries at midpoints and the probes, whole fibres")
    println("   direction     units  threshold  worst wrong  bound   at query   midpoints   refused  missed  empty   branch lost")
    for (distance, xs, ys, ds, curves) in ((fold_distance, (-0.25, 1.25), (-1.25, 1.25), (FOLD_Y, FOLD_X), PARABOLA),
                                           (extra_distance, (-1.0, 1.0), (-0.5, 1.5), (EXTRA_Y,), LINE_AND_POINT))
        for width in (SMOKE ? (50,) : (100, 400, 1600))
            u = fit(rng, distance, xs, ys, width)
            n = SMOKE ? 101 : 601
            box = vec([(x, y) for x in range(xs..., n), y in range(ys..., n)])
            ε0 = maximum(abs.(u(columns(box)) .- [distance(p...) for p in box]))
            onR = largest_on(u, curves)
            # against evenly spaced points of the relation that are used nowhere else
            ts = range(-1, 1, SMOKE ? 1001 : 200_001)
            R = distance === fold_distance ? [(t^2, t) for t in ts] : [(t, 0.0) for t in ts]
            sampled = maximum(u(columns(R)))
            @assert sampled <= onR + 1e-10
            ε = max(ε0, onR)
            scans = map(ds) do d
                # probes: the ends and the middle, and for the extra answer radii down from 2ε
                probes = d === EXTRA_Y ? [0.0; [s * f * ε0 for s in (-1, 1) for f in (0.25, 0.5, 1.0, 2.0)]] : [d.q..., 0.0]
                grid, e1 = scan(u, distance, d, midpoints(d.q..., nq))
                extra, e2 = scan(u, distance, d, unique(probes))
                ε = max(ε, e1, e2)
                (d, grid, extra)
            end
            ε *= 1 + 1e-9                                      # above rounding
            @printf("   ε = %.6f; largest u on the relation: %.6f, on %d points of it: %.6f\n", ε, onR, length(ts), sampled)
            for (d, grid, extra) in scans, f in (1.0, 0.5, 0.25)
                all = score([grid; extra], f * ε)
                bound = 2ε + d.ω(2ε)
                if f == 1.0
                    d === EXTRA_Y && @assert all.wrong >= 1    # a query beside x = 0 gets the extra answer
                    @assert all.refused == 0 && all.empty == 0 && all.wrong <= bound * (1 + 1e-9)
                end
                branch = all.double < 10 ? "-" : @sprintf("%d of %d", all.lost, all.double)
                @printf("   %-13s %-6d %.2f ε     %.4f       %.3f   %+.4f    %.4f      %4.1f%%    %.3f   %4.1f%%   %s\n", d.name, width, f,
                    all.wrong, bound, all.at, score(grid, f * ε).wrong, 100 * all.refused, all.missed, 100 * all.empty, branch)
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
