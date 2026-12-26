# Damped Gaussian belief propagation where the precisions and the potentials change in the same sweep.
#
# `bp_damping_vector.jl` measures the sweep of the potentials with the precisions at their fixed point. Here every
# sweep updates both from the messages of the sweep before: the precisions with a damping θ in (0, 1], and the
# potentials with a damping η. The precisions start at zero and the potentials at random numbers. Under the
# condition of `bp_damping_vector.jl` both converge for every θ and every 0 < η ≤ 1/15, and the means converge to the
# exact means J⁻¹h. The proof is in `lean/Lenticulum/DampingTogether.lean`.
#
# The script tries this on random models. It prints the violations: a model that meets the condition, where the
# means are not at J⁻¹h after the last sweep. It also counts how many sweeps are needed until the largest error of
# a mean is below 1e-6, with both updated together and with the precisions at their fixed point from the start.
#
# It then checks the rate of `lean/Lenticulum/SweepRate.lean`. If at each end of an edge the squares of the other
# couplings add up to at most q(1 − q) with q < 1/2, the error of the precisions after k sweeps is at most
# (1 − θ(1 − 2q)/(1 − q))^k / (1 − q) times the square of the coupling. The script prints the largest error divided
# by this bound. For q = 1/2 there is no such factor: five variables, each two with the coupling 1/√12, meet the
# condition, and the precision message after k sweeps is k/(6(k + 1)), with the limit 1/6.
#
# Recorded in `vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`.
# Run:  julia --project=bench bench/bp_damping_together.jl

# Smoke: LENTICULUM_SMOKE=true (bench/smoke.jl) runs it with 10 models of each kind.

using LinearAlgebra, Random, Statistics

@isdefined(provenance) || include(joinpath(@__DIR__, "provenance.jl"))
abspath(PROGRAM_FILE) == (@__FILE__) && provenance()

@isdefined(SMOKE) || const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

"""The dimensions of the variables, and for each ordered pair (u, v) with an edge the block J[u, v]. J[u, u] = I."""
struct Pairwise
    d::Vector{Int}
    K::Dict{Tuple{Int, Int}, Matrix{Float64}}
end

near(M, u) = [w for w in eachindex(M.d) if haskey(M.K, (w, u))]

function blocks(M, own, f)
    o = cumsum(vcat(0, M.d))
    A = zeros(o[end], o[end])
    for u in eachindex(M.d)
        A[(o[u] + 1):o[u + 1], (o[u] + 1):o[u + 1]] = own(u) * Matrix(I, M.d[u], M.d[u])
    end
    for (u, v) in keys(M.K)
        A[(o[u] + 1):o[u + 1], (o[v] + 1):o[v + 1]] = f(u, v)
    end
    Symmetric(A)
end

"""The condition of `damping_vector`."""
function meets(M)
    c = Dict(e => opnorm(K) for (e, K) in M.K)
    all(<=(7 / 20), values(c)) || return false
    all(sum(c[w, u]^2 for w in near(M, u) if w != v; init = 0.0) <= 1 / 4 for (u, v) in keys(M.K)) || return false
    eigmin(blocks(M, u -> 1 - sum(c[w, u] * (1 + 2c[w, u]) / 2 for w in near(M, u); init = 0.0), (u, v) -> (1 - 2c[u, v]) / 2 * M.K[u, v])) > 0
end

"""Couplings that nearly agree in a common direction, scaled to just below the edge of the condition."""
function atedge(rng)
    n = rand(rng, 3:6)
    k = rand(rng, 1:3)
    Q = [Matrix(qr(randn(rng, k, k)).Q) for _ in 1:n]
    noise = 0.3 * rand(rng)
    K = Dict{Tuple{Int, Int}, Matrix{Float64}}()
    for u in 1:n, v in 1:(u - 1)
        A = Q[u]' * Q[v] + noise * randn(rng, k, k)
        A *= (0.9 + 0.1 * rand(rng)) / opnorm(A)
        K[u, v] = A
        K[v, u] = A'
    end
    scaled(a) = Pairwise(fill(k, n), Dict(e => a * B for (e, B) in K))
    lo, hi = 0.0, 1.0
    for _ in 1:40
        a = (lo + hi) / 2
        meets(scaled(a)) ? (lo = a) : (hi = a)
    end
    scaled(lo * (1 - 10.0^(-1 - 3rand(rng))))
end

"""One sweep: new messages from the old ones. `X[u, v]` and `N[u, v]` go from `u` to `v`."""
function sweep(M, h, X, N, θ, η)
    P = [Matrix(1.0I, M.d[u], M.d[u]) - sum(X[w, u] for w in near(M, u); init = zeros(M.d[u], M.d[u])) for u in eachindex(M.d)]
    b = [h[u] + sum(N[w, u] for w in near(M, u); init = zeros(M.d[u])) for u in eachindex(M.d)]
    Y, L = empty(X), empty(N)
    for ((u, v), K) in M.K
        A = K' / Symmetric(P[u] + X[v, u])
        Y[u, v] = (1 - θ) * X[u, v] + θ * A * K
        L[u, v] = (1 - η) * N[u, v] - η * A * (b[u] - N[v, u])
    end
    Y, L
end

means(M, h, X, N) = reduce(vcat, [(I - sum(X[w, u] for w in near(M, u))) \ (h[u] + sum(N[w, u] for w in near(M, u))) for u in eachindex(M.d)])

"""The number of sweeps until the means are within `tol` for good, and the error after the last sweep."""
function run(M, h, X, N, θ, η, sweeps; tol = 1e-6)
    exact = blocks(M, u -> 1, (u, v) -> M.K[u, v]) \ reduce(vcat, h)
    last = 0
    e = Inf
    for k in 1:sweeps
        X, N = sweep(M, h, X, N, θ, η)
        e = maximum(abs, means(M, h, X, N) - exact)
        e <= tol || (last = k)
    end
    last + 1, e
end

zeroprecision(M) = Dict((u, v) => zeros(M.d[v], M.d[v]) for (u, v) in keys(M.K))

function survey(count, η, θs, sweeps, rng)
    println("damping of the potentials η = ", round(η; digits = 4), ", ", sweeps, " sweeps, ", count, " models")
    fixed = Int[]
    together = Dict(θ => Int[] for θ in θs)
    bad = 0
    for _ in 1:count
        M = atedge(rng)
        meets(M) || error("the model does not meet the condition")
        h = [randn(rng, d) for d in M.d]
        N = Dict((u, v) => 3randn(rng, M.d[v]) for (u, v) in keys(M.K))
        Z = zeroprecision(M)
        X = Z
        for _ in 1:3000
            Y, _ = sweep(M, h, X, N, 1.0, 0.0)
            done = all(e -> norm(Y[e] - X[e]) <= 1e-14, keys(X))
            X = Y
            done && break
        end
        push!(fixed, first(run(M, h, X, N, 1.0, η, sweeps)))
        for θ in θs
            k, e = run(M, h, Z, N, θ, η, sweeps)
            push!(together[θ], k)
            bad += e > 1e-6
        end
    end
    println("    precisions at the fixed point:  median ", median(fixed), " sweeps, largest ", maximum(fixed))
    for θ in θs
        println("    together, θ = ", round(θ; digits = 4), ":  median ", median(together[θ]), " sweeps, largest ", maximum(together[θ]))
    end
    println("    violations: ", bad)
end

N = SMOKE ? 10 : 80
survey(N, 1 / 15, (1.0, 0.5, 1 / 15), 1500, Xoshiro(1))
survey(N, 1 / 2, (1.0, 0.5, 1 / 15), 1500, Xoshiro(2))

"""The largest error of the precisions divided by its bound, over 25 sweeps and all messages."""
function precisionrate(count, rng)
    worst = 0.0
    used = 0
    for _ in 1:count
        M = atedge(rng)
        c = Dict(e => opnorm(K) for (e, K) in M.K)
        b = maximum(sum(c[w, u]^2 for w in near(M, u) if w != v; init = 0.0) for (u, v) in keys(M.K))
        b <= 0.2499 || continue
        used += 1
        q = (1 - sqrt(1 - 4b)) / 2
        θ = rand(rng, (1.0, 0.5, 1 / 15))
        h = [zeros(d) for d in M.d]
        L = Dict((u, v) => zeros(M.d[v]) for (u, v) in keys(M.K))
        x = zeroprecision(M)
        for _ in 1:1500
            y, _ = sweep(M, h, x, L, 1.0, 0.0)
            done = all(e -> norm(y[e] - x[e]) <= 1e-15, keys(x))
            x = y
            done && break
        end
        X = zeroprecision(M)
        for k in 0:25
            bound = (1 - θ * (1 - 2q) / (1 - q))^k / (1 - q)
            # the rounding errors of the limit are about 1e-15
            worst = max(worst, maximum(eigmax(Symmetric(x[e] - X[e])) / (bound * c[e]^2 + 1e-13) for e in keys(X)))
            X, _ = sweep(M, h, X, L, θ, 0.0)
        end
    end
    println("precisions, ", used, " models: largest error divided by its bound ", round(worst; digits = 4), worst <= 1 ? "" : "   VIOLATION")
end

"""Five variables at the edge: no geometric rate."""
function critical(sweeps)
    M = Pairwise(fill(1, 5), Dict((u, v) => fill(1 / sqrt(12), 1, 1) for u in 1:5 for v in 1:5 if u != v))
    X = zeroprecision(M)
    L = Dict(e => [0.0] for e in keys(M.K))
    off = 0.0
    for k in 1:sweeps
        X, L = sweep(M, fill([1.0], 5), X, L, 1.0, 1 / 15)
        off = max(off, abs(X[1, 2][1] - k / (6(k + 1))))
    end
    println("five variables, ", sweeps, " sweeps: error of the precision ", round(1 / 6 - X[1, 2][1]; sigdigits = 3), ", largest distance from k/(6(k+1)) ", round(off; sigdigits = 2))
end

precisionrate(SMOKE ? 20 : 300, Xoshiro(3))
critical(SMOKE ? 100 : 1000)
