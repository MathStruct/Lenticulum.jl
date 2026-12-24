# F30: how well does a switch between quadratics of one shared curvature λ approximate an energy?
#
#   hard switch   min_i q_i(z),   q_i(z) = c_i + λ/2 |z - a_i|²,     soft switch   -T log Σ_i exp(-q_i(z) / T)
#
# Targets: the double well (z² - 1)² on [-1.5, 1.5], and on [-1.5, 1.5]² the distance to the unit circle and to the
# crossing of the two axes. Errors are the largest absolute error on fresh points after one additive offset, which is
# chosen on the training points. So are λ, the starts and every other choice.
#
# Two facts separate what the family can represent from what a fit finds:
#  - For given centres and λ the offsets c_i = max_z f(z) - λ/2 |z - a_i|² are optimal, up to the common offset.
#  - Every switch of curvature λ, hard or soft, minus λ/2 |z|² is concave. So its error is at least half of the
#    largest gap between f - λ/2 |z|² and one of its chords, for any number of branches.
#    In one dimension this bound is the infimum; in higher ones the concave envelope takes the place of the chords.
#  - Where f is concave, on a convex set U of the plane, each branch serves a set of diameter at most 4 sqrt(ε / λ).
#    So a hard switch of error ε has at least λ |U| / (4π ε) branches.
#
# "Seen" means the largest error on finitely many points, which may be too small. `uniform` bounds it on the whole square.
#
# 1. That limit against λ: the lower bound, and the error seen of a hard switch with centres on a dense grid.
# 2. Error against the number of branches: a product, nets, fitted centres from a net and from random starts,
#    an annealed soft switch, and Gaussian quadrature at fixed temperature.
#    With the least number of branches that the fact above allows for the error and λ of the fit.
# 3. Fibres of the thresholded energy under a clamp of either coordinate.
# 4. A quadratic steeper than the curvature cap.
#   julia -t 4 bench/switching_quadratics.jl     (standard library only; LENTICULUM_SMOKE=true: smaller)
using LinearAlgebra: BLAS
using Printf: @printf, @sprintf
using Random: Xoshiro
using Statistics: mean, median

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const R = 1.5
well(z) = (z[1]^2 - 1)^2
circle(z) = abs(hypot(z[1], z[2]) - 1)
crossing(z) = min(abs(z[1]), abs(z[2]))
# name, dimension, energy, the best error of any convex energy: half the largest gap to the convex envelope.
# The circle's energy is concave on the unit disk, the crossing's on each quadrant.
const CONCAVE_AREA = Dict("circle" => π, "crossing" => R^2)
const TARGETS = [("double well", 1, well, 0.5), ("circle", 2, circle, 0.5), ("crossing", 2, crossing, 0.375)]
const LAMBDAS = SMOKE ? [4.0, 16.0] : [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]

# ── points and switches ──────────────────────────────────────────────────────────────────────────
grid(d, h, r = R) = (g = range(-r, r; length = round(Int, 2r / h) + 1);
                     d == 1 ? reshape(collect(g), 1, :) : reduce(hcat, [[x, y] for x in g for y in g]))
"A regular net of n^d centres, each in the middle of its cell of the cube of half width r."
net(d, n, r = R) = (g = ((1:n) .- 0.5) .* (2r / n) .- r; d == 1 ? reshape(collect(g), 1, :) : reduce(hcat, [[x, y] for x in g for y in g]))
fresh(rng, d, n) = R .* (2 .* rand(rng, d, n) .- 1)
values(f, Z) = [f(z) for z in eachcol(Z)]
"Squared distances, points × centres."
distances(Z, A) = max.(sum(abs2, Z; dims = 1)' .+ sum(abs2, A; dims = 1) .- 2 .* (Z' * A), 0)

best_offsets(y, D, λ) = vec(maximum(y .- (λ / 2) .* D; dims = 1))
hard(D, c, λ) = vec(minimum((λ / 2) .* D .+ c'; dims = 2))
function soft(D, c, λ, T)
    Q = (λ / 2) .* D .+ c'
    m = minimum(Q; dims = 2)
    return vec(m .- T .* log.(sum(exp.((m .- Q) ./ T); dims = 2)))
end
middle(e) = (maximum(e) + minimum(e)) / 2
"Half the spread of the error on the training points, and the largest error on the test points after the same offset."
function score(train, y, test, w)
    e = train .- y
    return ((maximum(e) - minimum(e)) / 2, maximum(abs, test .- w .- middle(e)))
end

struct Data
    Z::Matrix{Float64}
    y::Vector{Float64}
    X::Matrix{Float64}                                         # fresh points
    w::Vector{Float64}
end
function data(d, f, rng)
    Z = grid(d, d == 1 ? 0.002 : SMOKE ? 0.1 : 0.03)
    X = fresh(rng, d, SMOKE ? 1000 : 10_000)
    return Data(Z, values(f, Z), X, values(f, X))
end
function error_hard(p::Data, A, λ, c = best_offsets(p.y, distances(p.Z, A), λ))
    return score(hard(distances(p.Z, A), c, λ), p.y, hard(distances(p.X, A), c, λ), p.w)
end

"""
The shift and a bound on |switch - shift - f| over the whole square, for f with Lipschitz constant 1. On a grid of
spacing h every point z lies in a cell with corners g and within δ = h/√2 of the nearest one.
 - Above: the branch that is smallest at g is above the switch at z, and grows by at most λ|g - a|δ + λδ²/2.
 - Below: the switch minus λ/2 |z|² is concave, so it is at least its interpolation between the corners. This costs
   λh²/4, and f differs from its own interpolation by at most 2δ.
"""
function uniform(f, A, c, λ, shift)
    h = SMOKE ? 0.02 : 0.005
    fine, δ = grid(2, h), h / sqrt(2)
    parts = [Threads.@spawn bounds(fine[:, part], f, A, c, λ, δ) for part in Iterators.partition(axes(fine, 2), 5000)]
    low, high = reduce(((a, b), (x, y)) -> (min(a, x), max(b, y)), fetch.(parts))
    return max(high - shift, shift - low + λ * h^2 / 4 + 2δ)
end
function bounds(Z, f, A, c, λ, δ)
    D = distances(Z, A)
    low, high = Inf, -Inf
    for k in axes(Z, 2)
        q, i = findmin(j -> λ / 2 * D[k, j] + c[j], axes(A, 2))
        e = q - f(view(Z, :, k))
        low = min(low, e)
        high = max(high, e + λ * sqrt(D[k, i]) * δ + λ * δ^2 / 2 + δ)
    end
    return (low, high)
end

# ── 1. the limit of the family ───────────────────────────────────────────────────────────────────
"Half the largest gap between f - λ/2 |z|² and a chord, on lines parallel to the first axis."
function lower_bound(f, d, λ)
    xs = -R:0.02:R
    best = 0.0
    for y in (d == 1 ? (0.0,) : (0.0, 0.5, 1.0))
        φ = [(d == 1 ? f((x,)) : f((x, y))) - λ / 2 * x^2 for x in xs]
        for i in eachindex(xs), j in i+2:length(xs), k in i+1:j-1
            chord = φ[i] + (φ[j] - φ[i]) * (k - i) / (j - i)
            best = max(best, chord - φ[k])
        end
    end
    return best / 2
end
"Best offsets on a dense grid of centres, which reaches beyond the domain. A few centres at a time, to save memory."
function dense(p::Data, d, λ)
    h = d == 1 ? 0.005 : SMOKE ? 0.2 : clamp(sqrt(0.08 / λ), 0.04, 0.15)
    A = grid(d, h, R + (d == 1 ? 7.5 : 1.0) / λ + (d == 1 ? 0.0 : 0.3))
    train, test = fill(Inf, length(p.y)), fill(Inf, length(p.w))
    for part in Iterators.partition(axes(A, 2), 200)
        D = distances(p.Z, A[:, part])
        c = best_offsets(p.y, D, λ)
        train .= min.(train, hard(D, c, λ))
        test .= min.(test, hard(distances(p.X, A[:, part]), c, λ))
    end
    return last(score(train, p.y, test, p.w))
end
function limits(sets)
    println("1. error with any number of branches: lower bound, and the error seen of a hard switch with dense centres")
    @printf("   %-12s", "λ"); foreach(λ -> @printf("  %13g", λ), LAMBDAS); println()
    for ((name, d, f, _), p) in zip(TARGETS, sets)
        lows = fetch.([Threads.@spawn lower_bound(f, d, λ) for λ in LAMBDAS])
        highs = fetch.([Threads.@spawn dense(p, d, λ) for λ in LAMBDAS])
        @assert all(highs .>= lows .- 2e-3)
        @printf("   %-12s", name); foreach((l, h) -> @printf("  %.4f–%.4f", l, h), lows, highs); println()
    end
end

# ── 2. branches ──────────────────────────────────────────────────────────────────────────────────
"""
Move the centres to lower the error. Adam on the mean 8th power of the error of a soft switch whose temperature falls.
The final offsets are the exact best ones for the centres found.
"""
function fit(Z, y, A, λ; steps = SMOKE ? 50 : 400)
    A = copy(A)
    c = best_offsets(y, distances(Z, A), λ)
    m, v = zeros(size(A, 1) + 1, size(A, 2)), zeros(size(A, 1) + 1, size(A, 2))
    P = zeros(length(y), length(c))
    best, kept = Inf, A
    for i in 1:steps
        T = 0.05 * 0.02^(i / steps)
        D = distances(Z, A)
        if i % 10 == 1                                         # keep the best centres seen
            e = hard(D, best_offsets(y, D, λ), λ) .- y
            (maximum(e) - minimum(e)) / 2 < best && ((best, kept) = ((maximum(e) - minimum(e)) / 2, copy(A)))
        end
        Q = (λ / 2) .* D .+ c'
        low = minimum(Q; dims = 2)
        P .= exp.((low .- Q) ./ T)
        total = sum(P; dims = 2)
        P ./= total
        e = vec(low .- T .* log.(total)) .- y
        top = maximum(abs, e) + 1e-12
        g = (e ./ top) .^ 7 ./ mean(x -> (x / top)^8, e)^(7 / 8) ./ length(e)
        gc = P' * g                                            # ∂q_i/∂c_i = 1, ∂q_i/∂a_i = λ (a_i - z)
        G = vcat(λ .* (A .* gc' .- (Z .* g') * P), gc')
        m .= 0.9 .* m .+ 0.1 .* G
        v .= 0.99 .* v .+ 0.01 .* G .^ 2
        step = (0.03 * 0.03^(i / steps)) .* (m ./ (1 - 0.9^i)) ./ (sqrt.(v ./ (1 - 0.99^i)) .+ 1e-12)
        A .-= step[1:end-1, :]
        c .-= step[end, :]
    end
    return kept
end

"Gaussian quadrature: weights exp(-f / T) on a net, kernel width s, so λ = T / s². f is used outside the domain too."
function quadrature(p::Data, d, f, n, T)
    best = (Inf, Inf, 0.0)
    for r in (1.6, 2.0, 2.4), k in (0.5, 0.6, 0.75, 1.0, 1.5)  # half width of the net, and s in units of its spacing
        A = net(d, n, r)
        λ = T / (k * 2r / n)^2
        c = values(f, A)
        e = score(soft(distances(p.Z, A), c, λ, T), p.y, soft(distances(p.X, A), c, λ, T), p.w)
        best = min(best, (e..., λ))
    end
    return best[2:3]
end

# a function of its own, so that the parallel tasks share no variable
function trial(p::Data, coarse, yc, A, λ)
    B = fit(coarse, yc, A, λ)
    return (error_hard(p, B, λ)..., λ, B)
end

"""
All pairs of centres (N = 2), and all symmetric quadruples ±a, ±b (N = 4), with spacing 0.02 for the double well: the
best on the training points of the fits. For pairs that is the optimum up to the spacing.
"""
function exhaustive(y, Z, λ, N)
    a = N == 2 ? (-2:0.02:2) : (0:0.02:2)
    A = reshape(collect(a), 1, :)
    D, E = distances(Z, A), distances(Z, -A)
    q = (λ / 2) .* D .+ best_offsets(y, D, λ)' .- y
    N == 4 && (q = min.(q, (λ / 2) .* E .+ best_offsets(y, E, λ)' .- y))
    best, pair = Inf, (1, 1)
    for i in axes(q, 2), j in i:size(q, 2)
        low, high = Inf, -Inf
        for k in axes(q, 1)
            e = min(q[k, i], q[k, j])
            low, high = min(low, e), max(high, e)
        end
        (high - low) / 2 < best && ((best, pair) = ((high - low) / 2, (i, j)))
    end
    B = A[:, collect(pair)]
    return N == 2 ? B : hcat(B, -B)
end

function branches(sets)
    println("2. smallest error over several λ, and the λ chosen")
    println("   net: offsets f(a_i); best offsets; centres fitted from the net; from random starts (range over the seeds)")
    println("   then for the plane a bound on the uniform error of the switch fitted from the net, and the branches it needs at least")
    println("   annealed: the switch fitted from the net, T log N = its error. fixed: quadrature at T = 0.25")
    fits = Dict{Tuple{String,Int},Tuple{Matrix{Float64},Float64}}()
    for ((name, d, f, convex), p) in zip(TARGETS, sets)
        coarse = d == 1 ? grid(1, 0.01) : grid(2, SMOKE ? 0.15 : 0.1)
        yc = values(f, coarse)
        one = minimum(λ -> error_hard(p, zeros(d, 1), λ), 0.01:(SMOKE ? 0.2 : 0.02):4)[2]
        @printf("   %-12s any convex energy (so any product) %.3f, one quadratic %.3f\n", name, convex, one)
        if d == 1
            for N in (2, 4)
                λs = SMOKE ? (4.0,) : (4.0, 8.0, 16.0)
                e = minimum(fetch.([Threads.@spawn error_hard(p, exhaustive(yc, coarse, λ, N), λ) for λ in λs]))
                @printf("     N=%3d by exhaustive search: %.3f, chosen and measured like the fits\n", N, e[2])
            end
        end
        for n in (SMOKE ? (d == 1 ? (4,) : (3,)) : d == 1 ? (2, 4, 8, 16, 32) : (3, 4, 6, 8, 12))
            A = net(d, n)
            N = size(A, 2)
            seeds = 1:(SMOKE ? 2 : 3)
            curvatures = SMOKE ? LAMBDAS : d == 1 ? [4.0, 8.0, 16.0, 32.0] : [1.0, 2.0, 4.0, 8.0, 16.0]
            jobs = [(λ, s) for λ in curvatures for s in 0:length(seeds)]
            found = fetch.([Threads.@spawn trial(p, coarse, yc, s == 0 ? A : fresh(Xoshiro(100s + n), d, N), λ) for (λ, s) in jobs])
            of(s) = minimum(first(found[i], 3) => i for i in eachindex(jobs) if jobs[i][2] == s)
            plain = minimum(λ -> (error_hard(p, A, λ, values(f, A))..., λ), LAMBDAS)[2:3]
            offsets = minimum(λ -> (error_hard(p, A, λ)..., λ), LAMBDAS)[2:3]
            inside, e, λ, B = found[last(of(0))]
            least(ε, λ) = d == 1 ? 1 : ceil(Int, λ * CONCAVE_AREA[name] / (4π * ε))
            random = [first(of(s))[2] for s in seeds]
            D, Dx = distances(p.Z, B), distances(p.X, B)
            c = best_offsets(p.y, D, λ)
            ε = d == 1 ? e : uniform(f, B, c, λ, middle(hard(D, c, λ) .- p.y))
            @assert N >= least(ε, λ) && ε >= max(inside, e) - 1e-12
            T = e / log(N)
            annealed = last(score(soft(D, c, λ, T), p.y, soft(Dx, c, λ, T), p.w))
            @assert annealed <= 2e
            q = quadrature(p, d, f, n, 0.25)
            @printf("     N=%3d  %.3f (%g)  %.3f (%g)  %.3f (%g)  %.3f–%.3f | %s | annealed %.3f | fixed %.3f (%.3g)\n", N, plain...,
                    offsets..., e, λ, extrema(random)..., d == 1 ? "" : @sprintf("≤ %.3f, at least %2d", ε, least(ε, λ)), annealed, q...)
            fits[(name, N)] = (B, λ)
        end
    end
    return fits
end

# ── 3. fibres ────────────────────────────────────────────────────────────────────────────────────
true_fibre(name, x) = name == "circle" ? (abs(x) > 1 ? Float64[] : unique([sqrt(1 - x^2), -sqrt(1 - x^2)])) :
                      x == 0 ? collect(-R:0.005:R) : [0.0]
"""
The set where the switch, shifted by its offset, is at most τ, a multiple of the bound ε on its uniform error. Over the clamps of both polarities: where the
set is empty although answers exist, the true answers with no point of the set within 0.1 (missed; a segment of answers counts once, if any of its points is), and the distance
of the worst point of the set from the true answers (spurious).
"""
function fibres(name, f, p::Data, A, λ, factor)
    D = distances(p.Z, A)
    c = best_offsets(p.y, D, λ)
    e = hard(D, c, λ) .- p.y
    shift = middle(e)
    ε = uniform(f, A, c, λ, shift)
    ys = -R:0.005:R
    spurious = Float64[]
    lost = empty = none = 0
    for swap in (false, true), x in range(-R, R; length = 121)
        line = swap ? vcat(ys', fill(x, 1, length(ys))) : vcat(fill(x, 1, length(ys)), ys')
        set = ys[hard(distances(line, A), c, λ) .- shift .<= factor * ε]
        truth = true_fibre(name, abs(x) < 1e-12 ? 0.0 : x)
        if isempty(truth)
            empty += !isempty(set)
            continue
        end
        far = [isempty(set) ? Inf : minimum(abs, set .- t) for t in truth]
        # {f = 0} lies in {switch ≤ ε}, because ε bounds the error everywhere
        at = swap ? vcat(truth', fill(x, 1, length(truth))) : vcat(fill(x, 1, length(truth)), truth')
        @assert maximum(hard(distances(at, A), c, λ)) - shift <= ε
        lost += count(>(0.1), length(truth) > 2 ? [maximum(far)] : far)
        isempty(set) ? (none += 1) : push!(spurious, maximum(s -> minimum(abs, truth .- s), set))
    end
    @printf("   %-9s N=%3d λ=%-3g ε=%.3f τ=%.2fε | no answer: %d clamps, missed components %d of %d | spurious: median %.3f, largest %.3f, clamps above 0.2: %d of %d | answers where none exist: %d clamps\n",
            name, size(A, 2), λ, ε, factor, none, lost,
            2 * sum(x -> (n = length(true_fibre(name, abs(x) < 1e-12 ? 0.0 : x)); n > 2 ? 1 : n), range(-R, R; length = 121)),
            isempty(spurious) ? NaN : median(spurious), maximum(spurious; init = 0.0), count(>(0.2), spurious), length(spurious), empty)
end

# ── 4. a quadratic steeper than the cap ──────────────────────────────────────────────────────────
function steep()
    println("4. target m/2 z² on [-1.5, 1.5] with m = 32: best offsets on N centres, and the bound (m - λ) R² / 4")
    m = 32.0
    f(z) = m / 2 * z[1]^2
    Z = grid(1, 0.002)
    p = Data(Z, values(f, Z), Z, values(f, Z))
    for λ in (4.0, 16.0, 30.0, 32.0, 40.0)
        bound = max(m - λ, 0) * R^2 / 4
        # the slope of f - λ/2 z² at the ends is (m - λ) R, so the centres reach out to R + mR/λ
        errors = [error_hard(p, net(1, N, R + m * R / λ), λ)[1] for N in (4, 16, 64, 256, 1024)]
        @assert minimum(errors) >= bound - 1e-9
        @printf("   λ=%-3g bound %7.3f | N = 4, 16, 64, 256, 1024: %s\n", λ, bound, join([string(round(e; digits = 3)) for e in errors], "  "))
    end
end

function main()
    BLAS.set_num_threads(1)
    rng = Xoshiro(1)
    sets = [data(d, f, rng) for (_, d, f, _) in TARGETS]
    limits(sets)
    fits = branches(sets)
    println("3. thresholded fibres of the switch fitted from the net")
    for (i, name) in ((2, "circle"), (3, "crossing")), N in (SMOKE ? (9,) : (16, 64, 144)), factor in (1.0, 0.25)
        fibres(name, TARGETS[i][3], sets[i], fits[(name, N)]..., factor)
    end
    steep()
end
main()
