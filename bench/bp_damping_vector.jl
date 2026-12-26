# The condition for damped Gaussian belief propagation of `bp_damping_condition.jl`, for variables with several
# components, tried on random models.
#
# Every variable has the identity as its own precision, and the coupling of an edge is a matrix R with the
# largest singular value c > 0. The condition has three parts:
#   1. every c is at most 7/20;
#   2. at each end of an edge the squares of the c of the other edges add up to at most 1/4;
#   3. the matrix `mixed` is positive definite. Its diagonal block of a variable is (1 − Σ c(1 + 2c)/2) I, with the
#      sum over the edges of the variable, and the block of an edge is (1 − 2c)/2 · R.
# Then the precisions converge, every eigenvalue λ of the sweep of the potentials is at most 3 in absolute value,
# and every damping 0 < η ≤ 1/15 makes the means converge. The proof is in `lean/Lenticulum/DampingVector.lean`.
#
# The script looks for violations: a model that meets the condition, where the precisions do not converge, or an
# eigenvalue is above 3, or the damping 1/15 does not contract.
#
# It also measures the gap: every eigenvalue has a real part of at most 1 − δ/20, where δ is the smallest
# eigenvalue of the joint precision. The proof is in `lean/Lenticulum/DampingRate.lean`. The script prints the
# smallest (1 − Re λ)/δ, also for models with their couplings scaled up to just below the edge of the condition.
#
# The last part updates one message at a time, in random orders that change from round to round. The proof in
# `lean/Lenticulum/SingleUpdates.lean` says that this converges in every order for every small damping, but gives no
# number for "small". The script measures the spectral radius of one round, also without damping, and runs the updates
# for precisions and potentials together, with the precisions from zero. Without damping a bad order can diverge, also
# under the condition: the script checks the example of `order_matters` and searches for bad orders. Then it looks at
# models outside the condition.
#
# The orders may change from round to round, and that is worse than one order again and again. `changing` has an example
# under the condition: six variables and three orders in turn, for which a damping a little above 0.6 is not enough.
#
# `lean/Lenticulum/SingleRate.lean` has a number for the damping, under a condition of its own with two numbers r < p:
#   1. every c is at most r, and at each end of an edge the squares of the c of the other edges add up to at most p(1 − p);
#   2. the matrix `blend` is positive semidefinite. Its diagonal block of a variable is (1 − 5/8 Σ c/(r + c)) I, and the
#      block of an edge is 3/8/(r + c) · R.
# Then every damping 0 < η ≤ κ/50 with κ = 1 − r/p is enough for every order. The script takes the largest p and the
# smallest r, and looks for violations of three statements about the sweep A of the potentials, in the Euclidean norm
# with the weights 1/c: ⟨V, V − A V⟩ ≥ κ‖V‖², A is bounded by 16/5, and a round with the damping κ/50 multiplies
# ‖V‖² by at most 1 − κ²/50.
#
# `lean/Lenticulum/FixedDamping.lean` has a damping that does not get small at the edge of the condition: if every c is at
# most 1/8 and `mixed` is positive definite, then every damping 0 < η ≤ 1/150 is enough for every order. The proof has an
# energy ⟨V, G(I − A)V⟩ that every round makes smaller. The last part of the script takes models at the edge of this
# condition, and looks for violations of what the proof uses, in the norm with the weights 1/c: G(I − A) is symmetric and
# positive, ⟨V, GV⟩ ≥ 0.07‖V‖², G is bounded by 6.42, the cavity and belief precisions are at least 7/10, and a round that
# changes V by D lowers the energy by at least (299 · 0.07 − 16/5 · 6.42)‖D‖². It also measures the radius of the same rounds with
# the damping 1/2, which is not proved to be enough.
#
# `lean/Lenticulum/WideDamping.lean` has the damping 1/10⁸ under the whole condition above, with couplings up to 7/20. Its
# energy has a weight that is not explicit: the weight exists because an inequality holds at every frequency ω. With
# B = I − A, S the form of the first part of the energy and the weights 1/c in the norm, it is
# ⟨Z, S Z⟩ + 2049‖(iω − B)Z‖² ≥ ‖Z‖²/128. The script looks for violations of it, also at the imaginary parts of the
# eigenvalues of B, and of the bounds 1/2 for the cavity precisions, 5 and 10/3 for the two factors of S, and 16/5 for A.
# It prints the smallest number that could stand in the place of 1/128, and the radius of rounds with the damping 1/2.
#
# `lean/Lenticulum/QuarterDamping.lean` has the damping 1/160 for couplings up to 1/4, with the other two conditions above.
# The energy has the weight h(c)((1 − 4c)I + 8cP) for each end of an edge, where P is the cavity precision there and
# h(c) = (7/2 (1 − 2c) − 1)/((1 − 2c)²(1 + 2c)). The script looks for violations of what the proof uses, in the norm with
# the weights 1/c: G(I − A) is symmetric and positive, ⟨V, GV⟩ ≥ 0.26‖V‖², G is bounded by 24.35, the weight by 81/20, the
# two factors of S by 11/3 and 2, and a round that changes V by D lowers the energy by at least (319 · 0.26 − 16/5 · 24.35)‖D‖².
#
# `lean/Lenticulum/RangeDamping.lean` has the damping 1/750 under the whole condition above, with couplings up to 7/20. The
# weight is a matrix for both ends of an edge together, a combination of I, P, K², K, and three products with (P − K)⁻¹
# (`rangeweight`). The script looks for violations of what the proof uses, in the norm with the weights 1/c: G(I − A) is
# symmetric and positive, ⟨V, GV⟩ ≥ ‖V‖²/5, the weight is bounded by 18 and G by 1384/15, and a round that changes V by D
# lowers the energy by at least (1499/5 − 16/5 · 1384/15)‖D‖². The three brackets are (2/η − 1)a − 16/5 · G, with a lower
# constant a and an upper constant G: the order of a round only decides the signs of the entries of A (`signed`), and A with
# other signs is still bounded by 16/5. The script looks for violations of this bound too.
#
# Recorded in `vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`.
# Run:  julia --project=bench bench/bp_damping_vector.jl

# Smoke: LENTICULUM_SMOKE=true (bench/smoke.jl) runs it with 100 models of each kind.

using LinearAlgebra, Random

@isdefined(provenance) || include(joinpath(@__DIR__, "provenance.jl"))
abspath(PROGRAM_FILE) == (@__FILE__) && provenance()

@isdefined(SMOKE) || const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

"""A model: the dimensions of the variables, and for each ordered pair (u, v) with an edge the block J[u, v]."""
struct Model
    d::Vector{Int}
    K::Dict{Tuple{Int, Int}, Matrix{Float64}}
end

size1(K) = opnorm(K)
neighbours(M, u) = [w for w in eachindex(M.d) if haskey(M.K, (w, u))]

"""The matrix with the diagonal blocks `own(u) I` and the blocks `f(u, v)` of the edges."""
function assemble(M, own, f)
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

function condition(M)
    c = Dict(e => size1(K) for (e, K) in M.K)
    all(<=(7 / 20), values(c)) || return false
    all(sum(c[w, u]^2 for w in neighbours(M, u) if w != v; init = 0.0) <= 1 / 4 for (u, v) in keys(M.K)) || return false
    mixed = assemble(M, u -> 1 - sum(c[w, u] * (1 + 2c[w, u]) / 2 for w in neighbours(M, u); init = 0.0), (u, v) -> (1 - 2c[u, v]) / 2 * M.K[u, v])
    eigmin(mixed) > 0
end

"""The precision that `u` has without the message of `v`."""
cavity(M, X, u, v) = Symmetric(I - sum(X[w, u] for w in neighbours(M, u) if w != v; init = zeros(M.d[u], M.d[u])))

"""The fixed point of the precisions from zero, or `nothing`."""
function fixedpoint(M; sweeps = 20000, tol = 1e-12)
    X = Dict((u, v) => zeros(M.d[v], M.d[v]) for (u, v) in keys(M.K))
    for _ in 1:sweeps
        all(isposdef(cavity(M, X, u, v)) for (u, v) in keys(M.K)) || return nothing
        Y = Dict((u, v) => K' * (cavity(M, X, u, v) \ K) for ((u, v), K) in M.K)
        maximum(maximum(abs, Y[e] - X[e]) for e in keys(X)) <= tol && return Y
        X = Y
    end
    nothing
end

"""The matrix of one sweep of the potentials for zero data."""
function sweepmatrix(M, X)
    e = sort(collect(keys(M.K)))
    o = cumsum(vcat(0, [M.d[v] for (_, v) in e]))
    L = zeros(o[end], o[end])
    for (i, (u, v)) in enumerate(e)
        A = -M.K[u, v]' / cavity(M, X, u, v)
        for (j, (w, x)) in enumerate(e)
            x == u && w != v && (L[(o[i] + 1):o[i + 1], (o[j] + 1):o[j + 1]] = A)
        end
    end
    L
end

"""Couplings of random sizes, with random singular vectors and values."""
function anyhow(rng)
    d = rand(rng, 1:3, rand(rng, 3:6))
    K = Dict{Tuple{Int, Int}, Matrix{Float64}}()
    s = 0.4 * rand(rng)
    for u in eachindex(d), v in 1:(u - 1)
        rand(rng) < 0.8 || continue
        A = randn(rng, d[u], d[v])
        A *= s * (0.5 + 0.5 * rand(rng)) / opnorm(A)
        K[u, v] = A
        K[v, u] = A'
    end
    Model(d, K)
end

"""Couplings that nearly agree in a common direction, seen in different bases, with noise."""
function aligned(rng)
    n = rand(rng, 3:6)
    k = rand(rng, 2:3)
    Q = [Matrix(qr(randn(rng, k, k)).Q) for _ in 1:n]
    K = Dict{Tuple{Int, Int}, Matrix{Float64}}()
    s = 0.36 * rand(rng)
    noise = 0.2 * rand(rng)
    for u in 1:n, v in 1:(u - 1)
        A = Q[u]' * Q[v] + noise * randn(rng, k, k)
        A *= s * (0.9 + 0.1 * rand(rng)) / opnorm(A)
        K[u, v] = A
        K[v, u] = A'
    end
    Model(fill(k, n), K)
end

"""A random model with all couplings multiplied by one number, so that the condition only just holds."""
function atedge(rng)
    M = rand(rng, Bool) ? aligned(rng) : anyhow(rng)
    isempty(M.K) && return M
    scaled(a) = Model(M.d, Dict(e => a * K for (e, K) in M.K))
    lo, hi = 0.0, 20.0
    for _ in 1:40
        a = (lo + hi) / 2
        condition(scaled(a)) ? (lo = a) : (hi = a)
    end
    scaled(lo * (1 - 10.0^(-1 - 4rand(rng))))
end

function survey(name, model, count, rng)
    met = needs = violated = 0
    modulus = 0.0
    size = Inf
    gap = Inf
    margin = Inf
    for _ in 1:count
        M = model(rng)
        isempty(M.K) && continue
        condition(M) || continue
        met += 1
        X = fixedpoint(M)
        if X === nothing || !isposdef(assemble(M, u -> 1, (u, v) -> M.K[u, v]))
            violated += 1
            continue
        end
        l = eigvals(sweepmatrix(M, X))
        r = maximum(abs, l)
        bound = minimum(z -> 2(1 - real(z)) / abs2(z - 1), l)
        needs += r >= 1
        δ = eigmin(assemble(M, u -> 1, (u, v) -> M.K[u, v]))
        ratio = (1 - maximum(real, l)) / δ
        violated += r > 3 || bound <= 1 / 15 || ratio < 1 / 20
        gap = min(gap, ratio)
        margin = min(margin, δ)
        modulus = max(modulus, r)
        size = min(size, bound)
    end
    println(name, ": ", count, " models   condition met: ", met, "   of these diverging without damping: ", needs, "   violations: ", violated)
    println("    largest absolute value of an eigenvalue: ", round(modulus; digits = 4), "   smallest bound for η: ", round(size; digits = 4))
    println("    smallest (1 − Re λ)/δ: ", round(gap; digits = 4), "   smallest δ: ", round(margin; sigdigits = 3))
end
N = SMOKE ? 100 : 5000
survey("random couplings", anyhow, N, Xoshiro(1))
survey("aligned couplings", aligned, N, Xoshiro(2))
survey("couplings at the edge", atedge, N, Xoshiro(3))

"""The rows of the potentials of each message in `sweepmatrix`."""
function rowsof(M)
    e = sort(collect(keys(M.K)))
    o = cumsum(vcat(0, [M.d[v] for (_, v) in e]))
    [(o[i] + 1):o[i + 1] for i in eachindex(e)]
end

"""The matrix of one round of single updates in the given order, for zero data."""
function roundmatrix(A, rows, order, η)
    T = Matrix{Float64}(I, size(A))
    for i in order
        T[rows[i], :] = (1 - η) * T[rows[i], :] + η * A[rows[i], :] * T
    end
    T
end

radius(A) = maximum(abs, eigvals(A))

"""Single updates of precisions and potentials together; the largest error of a mean after `rounds` rounds."""
function meanerror(M, η, rounds, rng)
    e = sort(collect(keys(M.K)))
    X = Dict((u, v) => zeros(M.d[v], M.d[v]) for (u, v) in e)
    N = Dict((u, v) => 3randn(rng, M.d[v]) for (u, v) in e)
    h = [randn(rng, d) for d in M.d]
    for _ in 1:rounds, (u, v) in shuffle(rng, e)
        G = M.K[u, v]' / cavity(M, X, u, v)
        n = -G * (h[u] + sum(N[w, u] for w in neighbours(M, u) if w != v; init = zeros(M.d[u])))
        X[u, v] = G * M.K[u, v]
        N[u, v] = (1 - η) * N[u, v] + η * n
    end
    μ = assemble(M, u -> 1, (u, v) -> M.K[u, v]) \ reduce(vcat, h)
    o = cumsum(vcat(0, M.d))
    maximum(eachindex(M.d)) do u
        P = Symmetric(I - sum(X[w, u] for w in neighbours(M, u); init = zeros(M.d[u], M.d[u])))
        norm(P \ (h[u] + sum(N[w, u] for w in neighbours(M, u); init = zeros(M.d[u]))) - μ[(o[u] + 1):o[u + 1]])
    end
end

function single(name, model, count, rng)
    ηs = (1.0, 0.5, 1 / 15)
    worst = zeros(3)
    met = full = bad = wrong = 0
    for _ in 1:count
        M = model(rng)
        (isempty(M.K) || !condition(M)) && continue
        met += 1
        A = sweepmatrix(M, fixedpoint(M))
        rows = rowsof(M)
        full += radius(A) >= 1
        for _ in 1:3, (k, η) in enumerate(ηs)
            r = radius(roundmatrix(A, rows, randperm(rng, length(rows)), η))
            worst[k] = max(worst[k], r)
            bad += r >= 1
        end
        met % 10 == 0 && (wrong += meanerror(M, 1.0, 400, rng) > 1e-6)
        met % 10 == 5 && (wrong += meanerror(M, 0.5, 400, rng) > 1e-6)
    end
    println("one at a time, ", name, ": ", met, " models met the condition, ", full, " diverge with full sweeps and no damping")
    println("    largest radius of a round for η = 1, 1/2, 1/15: ", join(round.(worst; digits = 4), ", "), "   orders with a radius of at least 1: ", bad, "   wrong means: ", wrong)
end

"""Scalar complete graphs with a positive joint precision, not necessarily within the condition."""
function outside(count, rng)
    used = some = every = 0
    lost = 0
    for _ in 1:count
        n = rand(rng, 4:7)
        s = 0.6 * rand(rng)
        signs = rand(rng, Bool) ? (1,) : (-1, 1)
        K = Dict{Tuple{Int, Int}, Matrix{Float64}}()
        for u in 1:n, v in 1:(u - 1)
            K[u, v] = K[v, u] = fill(s * rand(rng, signs) * (0.7 + 0.3rand(rng)), 1, 1)
        end
        M = Model(ones(Int, n), K)
        isposdef(assemble(M, u -> 1, (u, v) -> M.K[u, v])) || continue
        X = fixedpoint(M; sweeps = 2000)
        X === nothing && continue
        A = sweepmatrix(M, X)
        maximum(real, eigvals(A)) < 1 || continue
        used += 1
        fails = count_fails(A, rowsof(M), rng)
        some += 0 < fails < 6
        every += fails == 6
        lost += fails > 0 && radius(A) < 1
    end
    println("outside the condition, eigenvalues with real parts below 1: ", used, " models, no damping, 6 orders each")
    println("    some orders diverge and others converge: ", some, "   all diverge: ", every, "   an order diverges although full sweeps converge: ", lost)
end
count_fails(A, rows, rng) = sum(radius(roundmatrix(A, rows, randperm(rng, length(rows)), 1.0)) >= 1 for _ in 1:6)

L = SMOKE ? 20 : 700
single("random couplings", anyhow, L, Xoshiro(4))
single("aligned couplings", aligned, L, Xoshiro(5))
single("couplings at the edge", atedge, L, Xoshiro(6))
outside(SMOKE ? 50 : 3000, Xoshiro(7))

"""`n` scalar variables, each two with the coupling `c`."""
complete(n, c) = Model(ones(Int, n), Dict((u, v) => fill(c, 1, 1) for u in 1:n for v in 1:n if u != v))

"""The example of `order_matters`: one round without damping changes the sign of the start."""
function badround()
    M = complete(4, sqrt(3) / 5)
    A = sweepmatrix(M, fixedpoint(M))
    e = sort(collect(keys(M.K)))
    order = [(2, 4), (4, 2), (4, 1), (2, 3), (3, 2), (1, 4), (1, 3), (3, 1), (1, 2), (4, 3), (3, 4), (2, 1)]
    a, b = 1 + sqrt(3), 2 + sqrt(3)
    start = [b, a, -1, 1, b, a, -a, 1, -b, -b, -a, -1]
    T = roundmatrix(A, rowsof(M), [findfirst(==(i), e) for i in order], 1.0)
    println("the example with the coupling √3/5: condition ", condition(M), ", distance of a round from the change of sign ", round(norm(T * start + start); sigdigits = 2))
end

"""The largest radius of a round over orders, by a local search from `starts` random orders."""
function worstorder(n, c, η, starts, rng)
    M = complete(n, c)
    A = sweepmatrix(M, fixedpoint(M))
    rows = rowsof(M)
    best = 0.0
    for _ in 1:starts
        o = randperm(rng, length(rows))
        r = radius(roundmatrix(A, rows, o, η))
        idle = 0
        while idle < 60
            p = copy(o)
            insert!(p, rand(rng, eachindex(o)), popat!(p, rand(rng, eachindex(o))))
            q = radius(roundmatrix(A, rows, p, η))
            q > r + 1e-12 ? ((o, r, idle) = (p, q, 0)) : (idle += 1)
        end
        best = max(best, r)
    end
    println("bad orders, ", n, " variables with the coupling ", c, " (condition ", condition(M), "), η = ", round(η; digits = 4), ": largest radius found ", round(best; digits = 4))
end

badround()
for (n, c) in ((4, 0.35), (5, 0.288)), η in (1.0, 0.5, 1 / 15)
    worstorder(n, c, η, SMOKE ? 1 : 12, Xoshiro(8))
end

"""
Three orders in turn that diverge with a damping above about 0.6025, although the model meets the condition: six variables,
each two with a coupling just below 1/4. The orders are from a search. A pair `u => v` is the message from `u` to `v`.
"""
function changing()
    M = complete(6, 0.249995)
    A = sweepmatrix(M, fixedpoint(M))
    rows = rowsof(M)
    e = sort(collect(keys(M.K)))
    orders = [
        [4 => 2, 4 => 6, 4 => 1, 3 => 4, 5 => 3, 2 => 3, 1 => 3, 3 => 6, 6 => 3, 3 => 1, 3 => 5, 1 => 4, 3 => 2, 6 => 1, 4 => 3,
         6 => 4, 2 => 6, 1 => 6, 2 => 1, 5 => 4, 2 => 4, 1 => 5, 1 => 2, 5 => 1, 6 => 5, 5 => 2, 6 => 2, 4 => 5, 5 => 6, 2 => 5],
        [6 => 5, 4 => 2, 4 => 1, 4 => 5, 3 => 5, 5 => 3, 6 => 2, 1 => 6, 5 => 1, 1 => 2, 4 => 6, 3 => 4, 6 => 1, 3 => 2, 5 => 6,
         3 => 6, 3 => 1, 2 => 5, 1 => 3, 2 => 1, 2 => 3, 6 => 3, 4 => 3, 2 => 6, 1 => 4, 5 => 2, 1 => 5, 2 => 4, 6 => 4, 5 => 4],
        [3 => 4, 5 => 1, 1 => 3, 6 => 3, 2 => 1, 2 => 6, 5 => 6, 1 => 6, 5 => 2, 6 => 1, 2 => 5, 1 => 5, 6 => 5, 6 => 2, 5 => 3,
         2 => 3, 1 => 2, 3 => 6, 3 => 5, 3 => 2, 3 => 1, 4 => 3, 5 => 4, 6 => 4, 2 => 4, 1 => 4, 4 => 2, 4 => 1, 4 => 6, 4 => 5],
    ]
    turns = [[findfirst(==(Tuple(i)), e) for i in order] for order in orders]
    all(isperm, turns) || error("an order has to have every message once")
    three(η) = prod(roundmatrix(A, rows, order, η) for order in reverse(turns))
    rate(η) = radius(three(η))^(1 / 3)
    lo, hi = 0.5, 0.65
    for _ in 1:30
        η = (lo + hi) / 2
        rate(η) < 1 ? (lo = η) : (hi = η)
    end
    alone = maximum(radius(roundmatrix(A, rows, order, 0.61)) for order in turns)
    println("three orders in turn, 6 variables with the coupling 0.249995 (condition ", condition(M), "): radius one at the damping ", round(hi; digits = 4))
    println("    radius per round for η = 0.5, 0.6, 0.61, 1: ", join((round(rate(η); digits = 4) for η in (0.5, 0.6, 0.61, 1.0)), ", "), "   largest for one of the orders alone, η = 0.61: ", round(alone; digits = 4))
end

changing()

"""The numbers r and p of `damping_number`, with the largest p and the smallest r, or `nothing`."""
function numbers(M)
    c = Dict(e => size1(K) for (e, K) in M.K)
    s = maximum(sum(c[w, u]^2 for w in neighbours(M, u) if w != v; init = 0.0) for (u, v) in keys(M.K))
    s < 1 / 4 || return nothing
    p = min(1 / 2 + sqrt(1 / 4 - s), 1 - 1e-9)
    blend(r) = assemble(M, u -> 1 - sum(5 / 8 * c[w, u] / (r + c[w, u]) for w in neighbours(M, u); init = 0.0), (u, v) -> 3 / 8 / (r + c[u, v]) * M.K[u, v])
    lo, hi = maximum(values(c)), p
    (lo < p && eigmin(blend(p)) > 0) || return nothing
    eigmin(blend(lo)) >= 0 && return (r = lo, p = p)
    for _ in 1:40
        r = (lo + hi) / 2
        eigmin(blend(r)) >= 0 ? (hi = r) : (lo = r)
    end
    (r = hi, p = p)
end

function damping(name, model, count, rng)
    all = met = both = old = violated = diverge = 0
    κs = Float64[]
    slack = Inf
    for _ in 1:count
        M = model(rng)
        isempty(M.K) && continue
        all += 1
        old += condition(M)
        q = numbers(M)
        q === nothing && continue
        met += 1
        both += condition(M)
        X = fixedpoint(M)
        if X === nothing
            violated += 1
            continue
        end
        κ = 1 - q.r / q.p
        A = sweepmatrix(M, X)
        rows = rowsof(M)
        w = zeros(size(A, 1))
        for (i, e) in enumerate(sort(collect(keys(M.K))))
            w[rows[i]] .= 1 / sqrt(size1(M.K[e]))
        end
        A = Diagonal(w) * A * Diagonal(1 ./ w)
        a = eigmin(Symmetric(I - (A + A') / 2))
        violated += a < κ - 1e-9 || opnorm(A) > 16 / 5 || minimum(eigmin(cavity(M, X, u, v)) for (u, v) in keys(M.K)) < q.p - 1e-9
        diverge += radius(A) >= 1
        for _ in 1:3
            T = roundmatrix(A, rows, randperm(rng, length(rows)), κ / 50)
            violated += opnorm(T)^2 > 1 - κ^2 / 50 + 1e-12
        end
        push!(κs, κ)
        slack = min(slack, a / κ)
    end
    sort!(κs)
    println("a number for the damping, ", name, ": ", all, " models, ", old, " met the old condition, ", met, " the new one, ", both, " both; ", diverge, " of ", met, " diverge with full sweeps and no damping")
    println("    κ = 1 − r/p: smallest ", round(κs[1]; sigdigits = 2), ", median ", round(κs[(end + 1) ÷ 2]; digits = 3), "   smallest margin/κ: ", round(slack; digits = 4), "   violations: ", violated)
end

L = SMOKE ? 20 : 1000
damping("random couplings", anyhow, L, Xoshiro(9))
damping("aligned couplings", aligned, L, Xoshiro(10))
damping("couplings at the edge", atedge, L, Xoshiro(11))
q = numbers(complete(4, sqrt(3) / 5))
println("the example with the coupling √3/5: r = ", round(q.r; digits = 4), ", p = ", round(q.p; digits = 4), ", damping κ/50 = ", round((1 - q.r / q.p) / 50; digits = 5))

"""The condition of `fixed_damping`: every c is at most 1/8, and `mixed` is positive definite."""
smallcondition(M) = all(<=(1 / 8), (size1(K) for K in values(M.K))) && condition(M)

"""A model with many small couplings of a common sign or mixed signs, scaled up until the condition `holds` only just."""
function smallmodel(rng, sign, holds = smallcondition)
    k = rand(rng, 1:2)
    n = rand(rng, 5:(k == 1 ? 13 : 10))
    Q = [Matrix(qr(randn(rng, k, k)).Q) for _ in 1:n]
    K = Dict{Tuple{Int, Int}, Matrix{Float64}}()
    noise = 0.3 * rand(rng)
    keep = rand(rng, (0.7, 1.0))
    for u in 1:n, v in 1:(u - 1)
        rand(rng) < keep || continue
        s = sign == 0 ? rand(rng, (-1, 1)) : sign
        A = s * Q[u]' * Q[v] + noise * randn(rng, k, k)
        K[u, v] = A
        K[v, u] = A'
    end
    scaled(a) = Model(fill(k, n), Dict(e => a * A for (e, A) in K))
    lo, hi = 0.0, 1.0
    for _ in 1:40
        a = (lo + hi) / 2
        holds(scaled(a)) ? (lo = a) : (hi = a)
    end
    scaled(lo * (1 - 10.0^(-2 - 3rand(rng))))
end

"""The form of the energy of `fixed_damping` in the norm with the weights 1/c, the sweep in the same norm, and the rows of the messages."""
function energyform(M, X)
    e = sort(collect(keys(M.K)))
    rows = rowsof(M)
    o = cumsum(vcat(0, M.d))
    n = rows[end][end]
    T, P, K, w = zeros(n, o[end]), zeros(n, n), zeros(n, n), zeros(n)
    B = zeros(o[end], o[end])
    for (i, (u, v)) in enumerate(e)
        T[rows[i], (o[v] + 1):o[v + 1]] = Matrix(I, M.d[v], M.d[v])
        P[rows[i], rows[i]] = cavity(M, X, v, u)
        K[rows[i], rows[findfirst(==((v, u)), e)]] = M.K[v, u]
        w[rows[i]] .= 1 / sqrt(size1(M.K[u, v]))
    end
    for u in eachindex(M.d)
        B[(o[u] + 1):o[u + 1], (o[u] + 1):o[u + 1]] = I - sum(X[v, u] for v in neighbours(M, u); init = zeros(M.d[u], M.d[u]))
    end
    W, V = Diagonal(w), Diagonal(1 ./ w)
    A = W * sweepmatrix(M, X) * V
    spread, reply = V * T * (B \ (T' * V)), W * P / (P - K) * V
    G = spread' * reply + 3 / 5 * (I - A)'
    (; G, A, rows, P, K, bounds = 1 ./ w .^ 2, spread, reply, cavities = minimum(eigmin(cavity(M, X, u, v)) for (u, v) in keys(M.K)), precision = min(minimum(eigmin(cavity(M, X, u, v)) for (u, v) in keys(M.K)), eigmin(Symmetric(B))))
end

"""The sweep `A` with a minus in front of what a message gets from messages that come later in `order`."""
function signed(A, rows, order)
    place = zeros(Int, size(A, 1))
    for (k, i) in enumerate(order)
        place[rows[i]] .= k
    end
    A .* ifelse.(place .> place', 1, -1)
end

function fixed(name, sign, count, rng)
    violated = met = number = 0
    lower, upper, half, margin = Inf, 0.0, 0.0, Inf
    for _ in 1:count
        M = smallmodel(rng, sign)
        smallcondition(M) || continue
        met += 1
        q = numbers(M)
        number += q !== nothing && 1 - q.r / q.p >= 1 / 3
        X = fixedpoint(M)
        if X === nothing
            violated += 1
            continue
        end
        (; G, A, rows, precision) = energyform(M, X)
        E = G * (I - A)
        a, g = eigmin(Symmetric(G + G') / 2), opnorm(G)
        lower, upper = min(lower, a), max(upper, g)
        margin = min(margin, eigmin(Symmetric(I - (A + A') / 2)))
        violated += precision < 7 / 10 || a < 7 / 100 || g > 642 / 100 || norm(E - E') > 1e-8 || eigmin(Symmetric(E + E')) <= 0
        for _ in 1:3
            order = randperm(rng, length(rows))
            R = roundmatrix(A, rows, order, 1 / 150)
            D = R - I
            loss = Symmetric(E - R' * E * R - (299 * 7 / 100 - 16 / 5 * 642 / 100) * D' * D)
            violated += eigmin(Symmetric(loss + loss') / 2) < -1e-9 || opnorm(signed(A, rows, order)) > 16 / 5
            half = max(half, radius(roundmatrix(A, rows, order, 1 / 2)))
        end
    end
    println("a fixed damping, ", name, ": ", met, " models met the condition, for ", number, " of them `damping_number` gives 1/150 or more; violations: ", violated)
    println("    lower constant ", round(lower; digits = 3), " (needed 0.07), upper ", round(upper; digits = 3), " (at most 6.42), smallest margin of the sweep ", round(margin; sigdigits = 2), ", largest radius with the damping 1/2: ", round(half; digits = 6))
end

L = SMOKE ? 10 : 150
fixed("couplings of one sign, positive", 1, L, Xoshiro(12))
fixed("couplings of one sign, negative", -1, L, Xoshiro(13))
fixed("couplings of both signs", 0, L, Xoshiro(14))

function wide(name, model, count, rng)
    violated = met = large = 0
    lower, half, spreads, replies = Inf, 0.0, 0.0, 0.0
    for _ in 1:count
        M = model(rng)
        (isempty(M.K) || !condition(M)) && continue
        met += 1
        large += maximum(size1, values(M.K)) > 1 / 8
        X = fixedpoint(M)
        if X === nothing
            violated += 1
            continue
        end
        (; A, rows, spread, reply, cavities) = energyform(M, X)
        B = I - A
        F = spread' * reply
        Q = (F + F') / 2
        frequencies = vcat(unique(round.(abs.(imag(eigvals(B))); digits = 9)), 10 .^ (4rand(rng, 6) .- 3))
        length(frequencies) > 16 && (frequencies = shuffle(rng, frequencies)[1:16])
        a = minimum(eigmin(Hermitian(Q + 2049 * (im * ω * I - B)' * (im * ω * I - B))) for ω in frequencies)
        lower, spreads, replies = min(lower, a), max(spreads, opnorm(spread)), max(replies, opnorm(reply))
        violated += a < 1 / 128 || cavities < 1 / 2 - 1e-9 || opnorm(spread) > 5 || opnorm(reply) > 10 / 3 || opnorm(A) > 16 / 5
        for _ in 1:3
            half = max(half, radius(roundmatrix(A, rows, randperm(rng, length(rows)), 1 / 2)))
        end
    end
    println("a fixed damping for couplings up to 7/20, ", name, ": ", met, " models met the condition, ", large, " of them with a coupling above 1/8; violations: ", violated)
    println("    constant at the frequencies ", round(lower; digits = 3), " (needed 1/128), the two factors ", round(spreads; digits = 3), " (at most 5) and ", round(replies; digits = 3), " (at most 10/3), largest radius with the damping 1/2: ", round(half; digits = 6))
end

L = SMOKE ? 10 : 400
wide("random couplings", anyhow, L, Xoshiro(15))
wide("couplings at the edge", atedge, L, Xoshiro(16))
wide("couplings of one sign, positive", rng -> smallmodel(rng, 1, condition), L ÷ 4, Xoshiro(17))
wide("couplings of one sign, negative", rng -> smallmodel(rng, -1, condition), L ÷ 4, Xoshiro(18))
wide("couplings of both signs", rng -> smallmodel(rng, 0, condition), L ÷ 4, Xoshiro(19))

"""The condition of `quarter_damping`: every c is at most 1/4, next to the condition for couplings up to 7/20."""
quartercondition(M) = !isempty(M.K) && all(<=(1 / 4), (size1(K) for K in values(M.K))) && condition(M)

"""The same directions as in `M`, with the size of every coupling drawn again: at most 1/4, and half of them close to it."""
function resized(M, rng)
    K = Dict{Tuple{Int, Int}, Matrix{Float64}}()
    for ((u, v), A) in M.K
        u > v || continue
        c = rand(rng, Bool) ? 0.25 * rand(rng) : 0.2499
        K[u, v] = A * c / size1(A)
        K[v, u] = K[u, v]'
    end
    Model(M.d, K)
end

function quarter(name, model, count, rng)
    violated = met = large = 0
    lower, upper, spreads, replies, half = Inf, 0.0, 0.0, 0.0, 0.0
    for _ in 1:count
        M = model(rng)
        quartercondition(M) || continue
        met += 1
        large += maximum(size1, values(M.K)) > 1 / 8
        X = fixedpoint(M)
        if X === nothing
            violated += 1
            continue
        end
        (; A, rows, P, bounds, spread, reply, cavities) = energyform(M, X)
        height = [(7 / 2 * (1 - 2c) - 1) / ((1 - 2c)^2 * (1 + 2c)) for c in bounds]
        N = Diagonal(height) * (Diagonal(1 .- 4 .* bounds) + 8 * Diagonal(bounds) * P)
        G = spread' * reply + (I - A)' * N
        E = G * (I - A)
        a, g = eigmin(Symmetric(G + G') / 2), opnorm(G)
        lower, upper, spreads, replies = min(lower, a), max(upper, g), max(spreads, opnorm(spread)), max(replies, opnorm(reply))
        violated += cavities < 1 / 2 - 1e-9 || a < 13 / 50 || g > 487 / 20 || opnorm(N) > 81 / 20 || opnorm(spread) > 11 / 3 || opnorm(reply) > 2 || norm(E - E') > 1e-8 || eigmin(Symmetric(E + E')) <= 0
        for _ in 1:3
            order = randperm(rng, length(rows))
            R = roundmatrix(A, rows, order, 1 / 160)
            D = R - I
            loss = Symmetric(E - R' * E * R - (319 * 13 / 50 - 16 / 5 * 487 / 20) * D' * D)
            violated += eigmin(Symmetric(loss + loss') / 2) < -1e-9 || opnorm(signed(A, rows, order)) > 16 / 5
            half = max(half, radius(roundmatrix(A, rows, order, 1 / 2)))
        end
    end
    println("the damping 1/160 for couplings up to 1/4, ", name, ": ", met, " models met the condition, ", large, " of them with a coupling above 1/8; violations: ", violated)
    println("    lower constant ", round(lower; digits = 3), " (needed 0.26), upper ", round(upper; digits = 3), " (at most 24.35), the two factors ", round(spreads; digits = 3), " (at most 11/3) and ", round(replies; digits = 3), " (at most 2), largest radius with the damping 1/2: ", round(half; digits = 6))
end

L = SMOKE ? 10 : 400
quarter("random couplings", rng -> resized(anyhow(rng), rng), L, Xoshiro(20))
quarter("couplings of one sign, positive", rng -> smallmodel(rng, 1, quartercondition), L ÷ 4, Xoshiro(21))
quarter("couplings of one sign, negative", rng -> smallmodel(rng, -1, quartercondition), L ÷ 4, Xoshiro(22))
quarter("couplings of both signs", rng -> smallmodel(rng, 0, quartercondition), L ÷ 4, Xoshiro(23))

"""The weight of `range_damping`, for the cavity precisions `P`, the couplings `K` and their bounds."""
function rangeweight(P, K, bounds)
    f(g) = Diagonal(g.(bounds))
    V = inv(P - K)
    f(c -> 1 / ((1 - 2c)^2 * (1 + 2c))) *
    (f(c -> 9 - 161 / 4 * c + 107 / 2 * c^2) + f(c -> 16c - 40c^2) * P - f(c -> (1 + 2c) / c^2) * K^2 + f(c -> (19 / 2 - 45 / 2 * c) / c) * K * V * K + f(c -> 31 / 4 * c - 2) * (K * V + V * K) +
     f(c -> (53 / 4 * c - 2 - 67 / 2 * c^2) / c) * K - f(c -> c * (1 - 2c)) * V^2)
end

function ranged(name, model, count, rng)
    violated = met = large = 0
    lower, upper, weights, half = Inf, 0.0, 0.0, 0.0
    for _ in 1:count
        M = model(rng)
        (isempty(M.K) || !condition(M)) && continue
        met += 1
        large += maximum(size1, values(M.K)) > 1 / 4
        X = fixedpoint(M)
        if X === nothing
            violated += 1
            continue
        end
        (; A, rows, P, K, bounds, spread, reply, cavities) = energyform(M, X)
        N = rangeweight(P, K, bounds)
        G = spread' * reply + (I - A)' * N
        E = G * (I - A)
        a, g = eigmin(Symmetric(G + G') / 2), opnorm(G)
        lower, upper, weights = min(lower, a), max(upper, g), max(weights, opnorm(N))
        violated += cavities < 1 / 2 - 1e-9 || a < 1 / 5 || g > 1384 / 15 || opnorm(N) > 18 || norm(N - N') > 1e-8 || norm(E - E') > 1e-8 || eigmin(Symmetric(E + E')) <= 0
        for _ in 1:3
            order = randperm(rng, length(rows))
            R = roundmatrix(A, rows, order, 1 / 750)
            D = R - I
            loss = Symmetric(E - R' * E * R - (1499 / 5 - 16 / 5 * 1384 / 15) * D' * D)
            violated += eigmin(Symmetric(loss + loss') / 2) < -1e-9 || opnorm(signed(A, rows, order)) > 16 / 5
            half = max(half, radius(roundmatrix(A, rows, order, 1 / 2)))
        end
    end
    println("the damping 1/750 for couplings up to 7/20, ", name, ": ", met, " models met the condition, ", large, " of them with a coupling above 1/4; violations: ", violated)
    println("    lower constant ", round(lower; digits = 3), " (needed 0.2), upper ", round(upper; digits = 3), " (at most 92.27), size of the weight ", round(weights; digits = 3), " (at most 18), largest radius with the damping 1/2: ", round(half; digits = 6))
end

L = SMOKE ? 10 : 400
ranged("random couplings", anyhow, L, Xoshiro(24))
ranged("couplings at the edge", atedge, L, Xoshiro(25))
ranged("couplings of one sign, positive", rng -> smallmodel(rng, 1, condition), L ÷ 4, Xoshiro(26))
ranged("couplings of one sign, negative", rng -> smallmodel(rng, -1, condition), L ÷ 4, Xoshiro(27))
ranged("couplings of both signs", rng -> smallmodel(rng, 0, condition), L ÷ 4, Xoshiro(28))
