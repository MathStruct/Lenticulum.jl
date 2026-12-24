# F19: relations that are not smooth curves: a figure eight, a Cantor set, a sequence of branches
# 0, 1, 1/2, 1/3, … that converges. A model accepts {u <= τ}. How much does it accept that is no answer?
#
# Figure eight: (cos t, sin t cos t), asked for y at x; x has an answer for |x| <= 1. The other two are
# relations [0, 1] × K with K in [0, 1], asked whether y has an answer; x plays no part, so they are treated on
# the line. K has length 0, so every length accepted there is false.
#
# 1. Exact tubes {d <= r}: length of the queries that are accepted without having an answer, against r.
# 2. Truncation: K_n keeps n scales. The largest |d_K - d_{K_n}| against the omitted scale.
# 3. Models fitted to d_{K_n}: a ReLU network on the line with evenly spaced kinks. The error is piecewise
#    linear, so its maximum ε is computed at the kinks, not sampled. Accepted: u <= ε + ρ, ρ from 2.
# 4. A network with random ReLU units for the figure eight; its ε is a maximum over a grid.
#   julia -t auto bench/rough_relations.jl     (standard library only; LENTICULUM_SMOKE=true: smaller)
using LinearAlgebra: I, SymTridiagonal, Symmetric, cholesky
using Printf: @printf
using Random: Xoshiro
using Statistics: mean

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

slope(r, e) = (u = log.(r) .- mean(log.(r)); sum(u .* log.(e)) / sum(abs2, u))

# ── the two sets on the line ─────────────────────────────────────────────────────────────────────
"Intervals of the n-th step of the Cantor set."
function cantor(n)
    K = [(0.0, 1.0)]
    for _ in 1:n
        K = [J for (a, b) in K for J in ((a, a + (b - a) / 3), (b - (b - a) / 3, b))]
    end
    return K
end
"The points 0 and 1/k for k <= n, as intervals of length 0."
sequence(n) = [(0.0, 0.0); [(1 / k, 1 / k) for k in n:-1:1]]

"Distance to a sorted union of intervals."
function distance(K, y)
    i = searchsortedlast(K, y; by = first)
    left = i == 0 ? Inf : max(y - K[i][2], 0.0)
    return i == length(K) ? left : min(left, K[i + 1][1] - y)
end
"Distance to the Cantor set itself, by self-similarity."
function cantor_distance(y)
    s, d = 1.0, 0.0
    y < 0 && return -y
    y > 1 && return y - 1
    for _ in 1:40
        1 / 3 < y < 2 / 3 && return s * min(y - 1 / 3, 2 / 3 - y)
        y = y <= 1 / 3 ? 3y : 3y - 2
        y = clamp(y, 0.0, 1.0)
        s /= 3
    end
    return d
end
"Distance to {0} ∪ {1/k}."
function sequence_distance(y)
    y <= 0 && return -y
    y >= 1 && return y - 1
    k = floor(1 / y)
    return max(min(1 / k - y, y - 1 / (k + 1)), 0.0)
end

# Length of the r-tube around K: both ends, and of every gap g the part min(g, 2r).
cantor_tube(r) = 2r + sum(2.0^(n - 1) * min(3.0^-n, 2r) for n in 1:200)
function sequence_tube(r)
    k = floor(Int, (sqrt(1 + 2 / r) - 1) / 2)                  # the gaps 1/(j(j+1)) >= 2r are j <= k
    return 2r + 2r * k + 1 / (k + 1)
end

const SETS = ((name = "Cantor set", part = cantor, d = cantor_distance, tube = cantor_tube, exponent = 1 - log(2) / log(3), omitted = n -> 3.0^-n / 6),
              (name = "sequence 1/k", part = sequence, d = sequence_distance, tube = sequence_tube, exponent = 1 / 2, omitted = n -> 1 / (2n)))

function tubes()
    rs = [2.0^-j for j in 4:(SMOKE ? 8 : 24)]
    println("1. exact tubes: length of the queries accepted without an answer")
    for S in SETS
        # the closed form against the distance function at the middle of small cells
        n = SMOKE ? 20_000 : 1_000_000
        for r in (0.05, 0.003)
            sampled = 1.5 * count(i -> S.d(-0.25 + 1.5 * (i - 0.5) / n) <= r, 1:n) / n
            @assert abs(sampled - S.tube(r)) < 200 * 1.5 / n   # one cell for each of fewer than 200 ends
        end
        e = S.tube.(rs)
        k = slope(rs, e)
        @printf("   %-13s r = 2^-4: %.3f   2^-%d: %.2e   slope %.3f, 1 - box dimension %.3f\n", S.name, e[1], -log2(rs[end]), e[end], k, S.exponent)
        SMOKE || @assert abs(k - S.exponent) < 0.02
    end
    println("   figure eight  exactly 2r: the tube over x is [-1 - r, 1 + r]; slope 1")
end

# ── 2. truncation ────────────────────────────────────────────────────────────────────────────────
"All kinks of the distance to K: the ends and the middles of the gaps."
kinks(K) = sort!(unique!([[a for (a, _) in K]; [b for (_, b) in K]; [(K[i][2] + K[i + 1][1]) / 2 for i in 1:length(K)-1]]))

function truncation()
    println("2. truncation: largest |d_K - d_{K_n}| over the kinks of a much finer set")
    for (S, ns, fine) in ((SETS[1], 1:(SMOKE ? 4 : 10), SMOKE ? 8 : 14), (SETS[2], (1, 3, 10, 100, 1000), SMOKE ? 2000 : 100_000))
        points = kinks(S.part(fine))
        for n in ns
            K = S.part(n)
            e = maximum(abs(S.d(y) - distance(K, y)) for y in points)
            @assert isapprox(e, S.omitted(n); rtol = 1e-6)
            n in (ns[1], ns[3], ns[end]) && @printf("   %-13s n = %-5d %.3e, omitted scale %.3e\n", S.name, n, e, S.omitted(n))
        end
    end
end

# ── 3. fitted models on the line ─────────────────────────────────────────────────────────────────
"A piecewise linear function with the values v at even knots: a ReLU network with one unit a knot."
struct Line
    a::Float64
    h::Float64
    v::Vector{Float64}
end
function (u::Line)(y)
    s = (y - u.a) / u.h
    i = clamp(floor(Int, s), 0, length(u.v) - 2)
    return u.v[i + 1] + (s - i) * (u.v[i + 2] - u.v[i + 1])
end
knots(u::Line) = [u.a + u.h * i for i in 0:length(u.v)-1]

"Least squares over `per` points in each cell of m cells on [-1/4, 5/4]."
function fit_line(f, m; per = 20)
    a, h = -0.25, 1.5 / m
    D, E, b = fill(1e-12, m + 1), zeros(m), zeros(m + 1)
    for i in 1:m, j in 1:per
        t = (j - 0.5) / per
        y = f(a + h * (i - 1 + t))
        D[i] += (1 - t)^2; D[i + 1] += t^2; E[i] += t * (1 - t)
        b[i] += (1 - t) * y; b[i + 1] += t * y
    end
    return Line(a, h, SymTridiagonal(D, E) \ b)
end

"Length of {u <= τ}, exact for a piecewise linear u."
function accepted_length(u::Line, τ)
    total = 0.0
    for i in 1:length(u.v)-1
        lo, hi = minmax(u.v[i], u.v[i + 1])
        total += hi <= τ ? u.h : lo > τ ? 0.0 : u.h * (τ - lo) / (hi - lo)
    end
    return total
end

function fits()
    println("3. fitted on the line: accepted without an answer, by u <= ε + ρ; `tubes` are the exact ones at ε + ρ and 2(ε + ρ)")
    println("   set           n      cells   ε         ρ         accepted  tubes                 farthest/(ε+ρ)  answers refused by u <= ε")
    for (S, pairs, fine) in ((SETS[1], ((1, 100), (3, 100), (3, 1000), (5, 1000), (5, 10_000), (7, 10_000), (9, 100_000)), 14),
                             (SETS[2], ((3, 100), (10, 100), (10, 1000), (100, 1000), (100, 10_000), (1000, 10_000), (1000, 100_000)), 200_000))
        truth = S.part(SMOKE ? min(fine, 2000) ÷ (fine < 100 ? 2 : 1) : fine)
        answers = unique!([[a for (a, _) in truth]; [b for (_, b) in truth]])
        totals, lengths = Float64[], Float64[]
        for (n, m) in (SMOKE ? pairs[1:3] : pairs)
            K = S.part(n)
            u = fit_line(y -> distance(K, y), m)
            # u and d_{K_n} are linear between these points
            corners = [y for y in [knots(u); kinks(K)] if -0.25 <= y <= 1.25]
            ε = (1 + 1e-9) * maximum(abs(u(y) - distance(K, y)) for y in corners)
            ρ = S.omitted(n)
            τ = ε + ρ
            len = accepted_length(u, τ)
            # the accepted set ends at knots or where u crosses τ, and d_K has its largest values on it at
            # these points or at kinks of d_K: the farthest accepted point
            ends = [u.a + u.h * (i - 1 + (τ - u.v[i]) / (u.v[i + 1] - u.v[i])) for i in 1:m if (u.v[i] <= τ) != (u.v[i + 1] <= τ)]
            far = maximum(S.d(y) for y in [corners; kinks(truth); ends] if u(y) <= τ + 1e-12)
            @assert all(u(y) <= τ for y in answers)            # no answer is missed
            @assert far <= 2τ * (1 + 1e-6)
            @assert len <= S.tube(2τ) * (1 + 1e-6)
            refused = count(y -> u(y) > ε, answers)
            # the answers left out of the list lie within 1/fine of 0 and are accepted as 0 is
            S.name == "sequence 1/k" && @assert maximum(u, range(0, 1 / (length(truth) - 1), 1000)) <= (SMOKE ? τ : ε)
            S.name == "Cantor set" && @assert refused == 0     # K_n contains the Cantor set
            push!(totals, τ); push!(lengths, len)
            @printf("   %-13s %-6d %-7d %.2e  %.2e  %.4f    %.4f to %.4f      %.2f            %d\n", S.name, n, m, ε, ρ, len, S.tube(τ), S.tube(2τ), far / τ, refused)
        end
        @printf("   %-13s slope of log accepted length against log(ε + ρ): %.3f\n", S.name, slope(totals, lengths))
    end
end

# ── 4. the figure eight ──────────────────────────────────────────────────────────────────────────
"""
Distance to (cos t, sin t cos t) in the maximum norm, too large by at most `tol`. Both coordinates have speed at
most 1 in t, so on an interval of half width h the distance is at least the one at its middle minus h.
"""
function eight_distance(x, y; tol = 1e-7)
    at(t) = max(abs(x - cos(t)), abs(y - sin(t) * cos(t)))
    best = Inf
    stack = [(π / 4 * (i - 0.5), π / 8) for i in 1:8]
    while !isempty(stack)
        t, h = pop!(stack)
        d = at(t)
        best = min(best, d)
        d - h >= best - tol && continue
        push!(stack, (t - h / 2, h / 2), (t + h / 2, h / 2))
    end
    return best
end

struct Network
    W::Matrix{Float64}
    c::Vector{Float64}
end
columns(points) = [(p[1], p[2], 1.0)[i] for i in 1:3, p in vec(points)]
features(W, Z) = vcat(max.(W * Z, 0.0), ones(1, size(Z, 2)))
function (u::Network)(points)
    Z = columns(points)
    out = Vector{Float64}(undef, size(Z, 2))
    for part in Iterators.partition(axes(Z, 2), 4096)
        out[part] = features(u.W, Z[:, part])' * u.c
    end
    return out
end
"Random ReLU units whose kinks cross the box, output weights by least squares with a small ridge."
function fit(rng, points, target, xs, ys, width)
    θ = 2π .* rand(rng, width)
    px, py = xs[1] .+ (xs[2] - xs[1]) .* rand(rng, width), ys[1] .+ (ys[2] - ys[1]) .* rand(rng, width)
    W = hcat(cos.(θ), sin.(θ), -(cos.(θ) .* px .+ sin.(θ) .* py))
    Φ = features(W, columns(points))
    A = Φ * Φ'
    return Network(W, cholesky(Symmetric(A + 1e-9 * maximum(A) * I)) \ (Φ * target))
end

function figure_eight(rng)
    xs, ys, n = (-1.3, 1.3), (-0.8, 0.8), SMOKE ? 61 : 401
    grid(n) = vec([(x, y) for x in range(xs..., n), y in range(ys..., n)])
    distances(points) = (d = zeros(length(points)); Threads.@threads(for i in eachindex(points); d[i] = eight_distance(points[i]...); end); d)
    fitted, checked = grid(SMOKE ? 30 : 140), grid(n)
    curve = [(cos(t), sin(t) * cos(t)) for t in range(0, 2π, SMOKE ? 200 : 20_001)]
    target, d = distances(fitted), distances(checked)
    println("4. figure eight, ε a maximum over ", length(checked), " points and ", length(curve), " on the curve")
    println("   units  ε         farthest/ε  |x| - 1 accepted up to  tube ε   other points of the curve refused by u <= ε, ε/2")
    for width in (SMOKE ? (50,) : (100, 400, 1600))
        u = fit(rng, fitted, target, xs, ys, width)
        v, w = u(checked), u(curve)
        ε = (1 + 1e-9) * max(maximum(abs.(v .- d)), maximum(abs, w)) + 1e-7
        S = v .<= ε
        far, over = maximum(d[S]), maximum(abs(p[1]) - 1 for p in checked[S])
        @assert far <= 2ε && over <= 2ε                       # by the choice of ε, at these points
        fresh = u([(cos(t), sin(t) * cos(t)) for t in 2π .* rand(rng, SMOKE ? 1000 : 200_000)])
        @printf("   %-6d %.2e  %.2f        %.4f                  %.4f   %.4f%%, %.1f%%\n", width, ε, far / ε, over, ε, 100 * mean(fresh .> ε), 100 * mean(fresh .> ε / 2))
    end
end

function main()
    tubes()
    truncation()
    fits()
    figure_eight(Xoshiro(19))
    return nothing
end

main()
