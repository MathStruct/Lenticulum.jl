# The condition for damped Gaussian belief propagation of `bp_damping_condition.jl`, for variables with several
# components, tried on random models.
#
# Every variable has the identity as its own precision, and the coupling of an edge is a matrix R with the
# largest singular value c. The condition has three parts:
#   1. every c is at most 7/20;
#   2. at each end of an edge the squares of the c of the other edges add up to at most 1/4;
#   3. the matrix `mixed` is positive definite. Its diagonal block of a variable is (1 − Σ c(1 + 2c)/2) I, with the
#      sum over the edges of the variable, and the block of an edge is (1 − 2c)/2 · R.
# Then the precisions converge, every eigenvalue λ of the sweep of the potentials is at most 3 in absolute value,
# and every damping η ≤ 1/15 makes the means converge. The proof is in `lean/Lenticulum/DampingVector.lean`.
#
# The script looks for violations: a model that meets the condition, where the precisions do not converge, or an
# eigenvalue is above 3, or the damping 1/15 does not contract.
#
# It also measures the gap: every eigenvalue has a real part of at most 1 − δ/1350, where δ is the smallest
# eigenvalue of the joint precision. The proof is in `lean/Lenticulum/DampingRate.lean`. The script prints the
# smallest (1 − Re λ)/δ, also for models with their couplings scaled up to just below the edge of the condition.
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
        violated += r > 3 || bound <= 1 / 15 || ratio < 1 / 1350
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
