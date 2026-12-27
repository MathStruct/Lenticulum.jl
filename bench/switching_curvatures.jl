# F35: how many branches does a switch min_i q_i(z) need for the distance to a circle, f(z) = | |z| - 1 |, if every
# branch has a curvature of its own?
#
#   shared      q_i(z) = c_i + λ/2 |z - a_i|²          at least of order 1/ε² branches
#   isotropic   q_i(z) = c_i + λ_i/2 |z - a_i|²        of order log(1/ε)/ε
#   full        q_i(z) = c_i + ½ (z - a_i)' H_i (z - a_i)   of order 1/ε
#
# The proofs are in the note "Universal Approximation by Switching Quadratics", section 8. The errors are measured on
# the disk of radius 1.5 (parts 1, 2) and on the square [-1.5, 1.5]² and the disk (part 3), each after one common offset.
#
# 1. Explicit switches of error ε, built from rings of equal branches, and the lower bounds.
# 2. Every ring switch against f on fresh points, and the steps of the proofs on its branches.
# 3. Fitted switches with 16, 64 and 144 branches, all three kinds, from the same starts.
#   julia -t 4 bench/switching_curvatures.jl     (standard library only; LENTICULUM_SMOKE=true: smaller)
using LinearAlgebra: BLAS, Symmetric, eigmin
using Printf: @printf
using Random: Xoshiro
using Statistics: mean

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const R = 1.5
f(z) = abs(hypot(z[1], z[2]) - 1)

# ── 1. rings of branches ─────────────────────────────────────────────────────────────────────────
"""
The branch that touches f from above at the radius a on the first axis: value and slope of f there, curvature `n` along
the axis and `t` across it. It is above f on the whole plane if (s = |a - 1| is the distance to the circle)
 - isotropic: n = t = 1/s inside, max(1/s, 1/a) outside;
 - full: n = 1/s + 1/a and t = 1/a.
"""
struct Touch
    a::Float64
    n::Float64
    t::Float64
end
function touch(kind, a, λ)
    s = abs(a - 1)
    kind == :shared && return Touch(a, λ, λ)                   # with λ at least 1/s and 1/a outside
    kind == :full && a >= 0.3 && 1 / s + 1 / a < 1e9 && return Touch(a, 1 / s + 1 / a, 1 / a)
    λ = a < 1 ? 1 / s : max(1 / s, 1 / a)
    return Touch(a, λ, λ)
end
"The branch minus f at radius r and angle θ from the axis."
function excess(q::Touch, r, θ)
    x, y = r * cos(θ) - q.a, r * sin(θ)
    return abs(q.a - 1) + sign(q.a - 1) * x + (q.n * x^2 + q.t * y^2) / 2 - abs(r - 1)
end
"Is the excess at most 2ε on the arc of radius r and half angle θ? A net of 9 angles."
serves(q, r, θ, ε) = all(i -> excess(q, r, θ * i / 8) <= 2ε, 0:8)
"The largest r up to R such that the arcs from r0 to r are served; r0 itself if that one is not."
function reach(q, r0, θ, ε)
    serves(q, r0, θ, ε) || return r0
    r, h = r0, max(q.a - r0, ε / 4)
    while h > 1e-4 * ε
        ok = r + h <= R && all(k -> serves(q, r + h * k / 8, θ, ε), 1:8)
        r < 1 < r + h && (ok &= serves(q, 1.0, θ, ε))          # the excess has a peak where f has its kink
        ok ? (r += h) : (h /= 2)
    end
    return r
end
"""
Rings from the centre outwards. Each one takes the radius a of its branches and their number K so that the area it
serves per branch is largest. A greedy choice, so the count is an upper bound.
"""
function rings(kind, ε, λ = 0.0)
    out, r0 = Tuple{Touch,Int}[], 0.0
    while r0 < R - 1e-3 * ε
        best, choice, next = 0.0, (touch(:isotropic, 0.5, 0.0), 0), r0
        for u in range(0, 1; length = 41)                      # how far the touching point is ahead of r0
            a = r0 + 3 * sqrt(ε) * u^2
            s = max(abs(a - 1), kind == :shared ? 1 / λ : ε / 2)
            a = a <= 1 ? 1 - s : 1 + s
            a = max(a, 1e-6)
            kind == :shared && a > 1 && λ < 1 / a && continue
            q = touch(kind, a, λ)
            for K in unique(round.(Int, 1.15 .^ (0:60)))
                K <= 60 / ε || break
                r = reach(q, r0, K == 1 ? π : π / K, ε)
                gain = (r^2 - r0^2) / K
                gain > best && ((best, choice, next) = (gain, (q, K), r))
            end
        end
        best > 0 || error("no ring found at radius $r0 for ε = $ε")
        push!(out, choice)
        r0 = next
    end
    return out
end
number(rs) = sum(last, rs)

"Lower bounds on the number of branches: shared (ε < 1/8), isotropic (ε < 1/12), full (ε ≤ 1/100)."
lower(ε) = (ceil(Int, 1 / (4ε)^2), ceil(Int, max(1, log(1 / (12ε)) / (12ε))), ε <= 0.01 ? ceil(Int, 1 / (60ε)) : 1)

function construct()
    println("1. branches of explicit switches of error ε on the disk of radius 1.5, and lower bounds")
    println("   ε        shared (at least)      isotropic (at least)        full (at least)   | N ε²  shared | N ε / log(1/ε) isotropic | N ε full")
    built = Tuple{Symbol,Float64,Vector{Tuple{Touch,Int}}}[]
    εs = SMOKE ? (0.1, 0.05) : (0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)
    jobs = [(kind, ε, c) for ε in εs for kind in (:shared, :isotropic, :full) for c in (kind == :shared ? (0.3, 0.4, 0.5, 0.7, 1.0) : (0.0,)) if kind != :shared || ε >= 0.005]
    found = fetch.([Threads.@spawn rings(kind, ε, c / ε) for (kind, ε, c) in jobs])
    for ε in εs
        N = Dict{Symbol,Int}()
        for kind in (:shared, :isotropic, :full)
            mine = [r for (r, j) in zip(found, jobs) if j[1] == kind && j[2] == ε]
            isempty(mine) && continue
            rs = argmin(number, mine)
            N[kind] = number(rs)
            push!(built, (kind, ε, rs))
        end
        low = lower(ε)
        @assert get(N, :shared, typemax(Int)) >= low[1] && N[:isotropic] >= low[2] && N[:full] >= low[3]
        shared = haskey(N, :shared) ? string(N[:shared]) : "-"
        @printf("   %-6g %9s (%6d)   %9d (%6d)   %9d (%6d)   | %s | %.2f | %.2f\n", ε, shared, low[1], N[:isotropic], low[2], N[:full], low[3],
                haskey(N, :shared) ? string(round(N[:shared] * ε^2; digits = 2)) : "  - ", N[:isotropic] * ε / log(1 / ε), N[:full] * ε)
    end
    return built
end

# ── 2. checks ────────────────────────────────────────────────────────────────────────────────────
"The best branch of a ring at radius r and angle φ is one of the two nearest in angle, by symmetry; all rings are tried."
switch(rs, r, φ) = minimum(rs) do (q, K)
    w = 2π / K
    θ = mod(φ + w / 2, w) - w / 2
    excess(q, r, θ)
end
function check(built)
    rng = Xoshiro(1)
    for (kind, ε, rs) in built
        n = SMOKE ? 2000 : 100_000
        e = map(_ -> switch(rs, R * sqrt(rand(rng)), 2π * rand(rng)), 1:n)
        @assert minimum(e) >= -1e-9 && maximum(e) <= 2ε * (1 + 1e-2)   # the net of angles and radii leaves a little
        # each branch is above f on the whole plane, not only near its ring
        for (q, _) in rs, _ in 1:20
            @assert excess(q, 3 * rand(rng), 2π * rand(rng)) >= -1e-9
        end
        # the step of the lower bounds: a branch within ε of f at the distance s ≥ 4ε inside has radial curvature ≥ 1/4s
        for (q, _) in rs
            s = 1 - q.a
            4ε <= s <= 1 / 3 && @assert q.n >= 1 / (4s)
        end
    end
    println("2. every switch is within ε (+1 %) of f - ε on fresh points, and every branch is above f")
end

"""
The lower bound for full matrices, on random quadratics: one that is ≥ f - ε on the disk and ≤ f + ε at a point p with
1 - |p| ≤ 1/40, ε ≤ 1/100, has no eigenvalue below 0.31, and its radial curvature at p is at least 8.
"""
function random_branches()
    rng, tried, lowest, steepest = Xoshiro(2), 0, Inf, Inf
    Z = [r .* [cos(φ), sin(φ)] for r in range(0, R; length = SMOKE ? 31 : 121) for φ in range(0, 2π; length = SMOKE ? 61 : 241)[1:end-1]]
    values = f.(Z)
    ε = 0.01
    for _ in 1:(SMOKE ? 300 : 20_000)
        p = [1 - rand(rng) / 40, 0.0]
        h = [10.0^(4rand(rng) - 0.5) , 6 * rand(rng) - 1, 0.0]
        h[3] = randn(rng) * sqrt(h[1]) / 2
        H = [h[1] h[3]; h[3] h[2]]
        g = [-1.0 + 0.3randn(rng), 0.3randn(rng)]
        q(z) = (d = z - p; g[1] * d[1] + g[2] * d[2] + (h[1] * d[1]^2 + 2h[3] * d[1] * d[2] + h[2] * d[2]^2) / 2)
        c = maximum(i -> values[i] - q(Z[i]), eachindex(Z)) - ε # the lowest admissible offset, on the grid
        c <= f(p) + ε || continue
        tried += 1
        lowest = min(lowest, eigmin(Symmetric(H)))
        steepest = min(steepest, h[1])
    end
    @assert tried > 0 && lowest >= 0.31 && steepest >= 8
    @printf("   %d random quadratics serve a point within 1/40 of the circle at ε = 0.01: smallest eigenvalue %.2f, smallest radial curvature %.1f\n", tried, lowest, steepest)
end

# ── 3. fits ──────────────────────────────────────────────────────────────────────────────────────
grid(h) = (g = range(-R, R; length = round(Int, 2R / h) + 1); reduce(hcat, [[x, y] for x in g for y in g]))
net(n) = (g = ((1:n) .- 0.5) .* (2R / n) .- R; reduce(hcat, [[x, y] for x in g for y in g]))

"Branches ½ |L'(z - a)|² + c with L = [exp(l1) 0; l3 exp(l2)], as columns (a1, a2, l1, l2, l3, c)."
function quadratics(Z, P)
    Q = zeros(size(Z, 2), size(P, 2))
    for i in axes(P, 2)
        a1, a2, l1, l2, l3 = P[1, i], P[2, i], exp(P[3, i]), exp(P[4, i]), P[5, i]
        for k in axes(Z, 2)
            x, y = Z[1, k] - a1, Z[2, k] - a2
            Q[k, i] = ((l1 * x + l3 * y)^2 + (l2 * y)^2) / 2
        end
    end
    return Q
end
"The best offsets (F30: the smallest that keep every branch above f), and half the spread of the error."
function best(Z, y, P)
    Q = quadratics(Z, P)
    c = vec(maximum(y .- Q; dims = 1))
    e = vec(minimum(Q .+ c'; dims = 2)) .- y
    return (c, maximum(e) / 2, maximum(e) / 2)
end
"Adam on the mean 8th power of the error of a soft switch whose temperature falls, as in F30."
function fit(Z, y, P, kind; steps)
    P = copy(P)
    P[6, :] .= first(best(Z, y, P))
    m, v = zero(P), zero(P)
    low, kept = Inf, copy(P)
    for i in 1:steps
        if i % 10 == 1
            e = best(Z, y, P)[2]
            e < low && ((low, kept) = (e, copy(P)))
        end
        T = 0.05 * 0.02^(i / steps)
        Q = quadratics(Z, P) .+ P[6, :]'
        b = minimum(Q; dims = 2)
        W = exp.((b .- Q) ./ T)
        total = sum(W; dims = 2)
        W ./= total
        e = vec(b .- T .* log.(total)) .- y
        e .-= (maximum(e) + minimum(e)) / 2                     # the common offset
        top = maximum(abs, e) + 1e-12
        g = (e ./ top) .^ 7 ./ mean(x -> (x / top)^8, e)^(7 / 8) ./ length(e)
        G = zero(P)
        for j in axes(P, 2)
            l1, l2, l3 = exp(P[3, j]), exp(P[4, j]), P[5, j]
            for k in axes(Z, 2)
                w = W[k, j] * g[k]
                w == 0 && continue
                x, z = Z[1, k] - P[1, j], Z[2, k] - P[2, j]
                p, q = l1 * x + l3 * z, l2 * z
                G[1, j] -= w * p * l1
                G[2, j] -= w * (p * l3 + q * l2)
                G[3, j] += w * p * l1 * x
                G[4, j] += w * q * l2 * z
                G[5, j] += w * p * z
                G[6, j] += w
            end
        end
        if kind != :full                                       # one number for both axes
            G[3, :] .+= G[4, :]
            G[5, :] .= 0
            kind == :shared && (G[3, :] .= sum(G[3, :]))
            G[4, :] .= G[3, :]
        end
        m .= 0.9 .* m .+ 0.1 .* G
        v .= 0.99 .* v .+ 0.01 .* G .^ 2
        P .-= (0.03 * 0.03^(i / steps)) .* (m ./ (1 - 0.9^i)) ./ (sqrt.(v ./ (1 - 0.99^i)) .+ 1e-12)
    end
    return kept
end
start(A, λ) = vcat(A, fill(log(λ) / 2, 2, size(A, 2)), zeros(2, size(A, 2)))
"A net of N points on the disk: equal areas, turned by the golden angle."
spiral(N) = reduce(hcat, [R * sqrt((j - 0.5) / N) .* [cos(j * π * (3 - sqrt(5))), sin(j * π * (3 - sqrt(5)))] for j in 1:N])
"N random points on the domain."
random(rng, N, disk) = disk ? reduce(hcat, [R * sqrt(rand(rng)) .* [cos(φ), sin(φ)] for φ in 2π .* rand(rng, N)]) : R .* (2 .* rand(rng, 2, N) .- 1)
function fits(disk)
    println("3. fitted on the $(disk ? "disk" : "square"), error seen on 10000 fresh points. From a net and three random starts, each with four first curvatures;")
    println("   the start is chosen by the error on the training points. In brackets the range over the random starts, chosen alike")
    coarse, fine = grid(SMOKE ? 0.15 : 0.1), grid(SMOKE ? 0.1 : 0.03)
    disk && ((coarse, fine) = map(Z -> Z[:, [hypot(z...) <= R for z in eachcol(Z)]], (coarse, fine)))
    X = random(Xoshiro(3), SMOKE ? 1000 : 10_000, disk)
    yc, yf, yx = f.(eachcol(coarse)), f.(eachcol(fine)), f.(eachcol(X))
    for n in (SMOKE ? (3,) : (4, 8, 12))
        jobs = [(kind, s, λ) for kind in (:shared, :isotropic, :full) for s in 0:(SMOKE ? 1 : 3) for λ in (SMOKE ? (4.0,) : (2.0, 4.0, 8.0, 16.0))]
        found = fetch.(map(jobs) do (kind, s, λ)
            Threads.@spawn begin
                A = s == 0 ? (disk ? spiral(n^2) : net(n)) : random(Xoshiro(100s + n), n^2, disk)
                P = fit(coarse, yc, start(A, λ), kind; steps = SMOKE ? 30 : 400)
                c, inside, shift = best(fine, yf, P)
                e = vec(minimum(quadratics(X, P) .+ c'; dims = 2)) .- yx
                (inside, maximum(abs, e .- shift), P)
            end
        end)
        @printf("   N=%3d", n^2)
        for kind in (:shared, :isotropic, :full)
            pick(ss) = argmin(first, [r for (r, j) in zip(found, jobs) if j[1] == kind && j[2] in ss])
            seeds = [pick((s,))[2] for s in 1:(SMOKE ? 1 : 3)]
            b = pick(0:3)
            λs = exp.(2 .* b[3][3, :])
            @printf("  %s %.3f (%.3f–%.3f)", kind, b[2], extrema(seeds)...)
            kind == :isotropic && @printf(" with λ from %.2g to %.2g", extrema(λs)...)
        end
        println()
    end
end

function main()
    BLAS.set_num_threads(1)
    built = construct()
    check(built)
    random_branches()
    fits(false)
    fits(true)
end
main()
