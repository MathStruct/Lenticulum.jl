# A condition on the joint precision alone under which damped Gaussian belief propagation converges, tried on
# random models of scalar variables.
#
# J has ones on the diagonal, and c = |J[u, v]|. The condition has three parts:
#   1. every c is at most 7/20;
#   2. for every variable the squares of its couplings, without that to any one other variable (coupled or not), add up
#      to at most 1/4;
#   3. the matrix `mix(J)` is positive definite. It has 1 − Σ_w c(1 + 2c)/2 on the diagonal and J[u, v](1 − 2c)/2 off it.
# Then the precisions converge, and no eigenvalue of the sweep of the potentials has a real part of one or
# more, so every small damping makes the means converge. The proof is in `lean/Lenticulum/DampingCondition.lean`.
# Every eigenvalue is also at most 3 in absolute value, and every damping 0 < η ≤ 1/15 is small enough, for all models
# that meet the condition (`lean/Lenticulum/DampingSize.lean`). V ↦ (1 − η)V + ηLV contracts for the eigenvalue λ
# exactly if η < 2(1 − Re λ) / |λ − 1|².
#
# The script looks for violations, and counts how many of the models are walk-summable, need the damping, or
# converge with damping although the condition fails. It also records the largest eigenvalue and the smallest bound
# for η among the models that meet the condition, to compare with 3 and 1/15.
#
# Recorded in `vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`.
# Run:  julia --project=bench bench/bp_damping_condition.jl

# Smoke: LENTICULUM_SMOKE=true (bench/smoke.jl) runs it with 200 models of each kind.

using LinearAlgebra, Printf, Random

@isdefined(provenance) || include(joinpath(@__DIR__, "provenance.jl"))
abspath(PROGRAM_FILE) == (@__FILE__) && provenance()

@isdefined(SMOKE) || const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

"""The precision that `u` has without the message of `v`."""
cavity(J, X, u, v) = J[u, u] - sum(X[w, u] for w in axes(J, 1) if w != u && w != v; init = zero(eltype(X)))

"""One flooding sweep of the precisions."""
precisions(J, X) = [u == v ? zero(eltype(X)) : J[u, v]^2 / cavity(J, X, u, v) for u in axes(J, 1), v in axes(J, 2)]

belief(J, X, v) = J[v, v] - sum(X[w, v] for w in axes(J, 1) if w != v)

"""The matrix of one sweep of the potentials for zero data, on the pairs with a coupling."""
function sweepmatrix(J, X)
    n = size(J, 1)
    e = [(u, v) for u in 1:n for v in 1:n if u != v && J[u, v] != 0]
    [e2[2] == e1[1] && e2[1] != e1[2] ? -J[e1...] / cavity(J, X, e1...) : 0.0 for e1 in e, e2 in e]
end

"""The fixed point of the precisions from zero, or `nothing`."""
function fixedpoint(J; sweeps = 5000, tol = 1e-13)
    X = zeros(size(J))
    for _ in 1:sweeps
        Y = precisions(J, X)
        all(isfinite, Y) && all(>(0), belief(J, Y, v) for v in axes(J, 1)) || return nothing
        maximum(abs, Y - X) <= tol * maximum(abs, J) && return Y
        X = Y
    end
    nothing
end

"""The matrix of the condition."""
function mix(J)
    n = size(J, 1)
    [u == v ? 1 - sum(abs(J[w, v]) * (1 + 2abs(J[w, v])) / 2 for w in 1:n if w != v; init = 0.0) : J[u, v] * (1 - 2abs(J[u, v])) / 2 for u in 1:n, v in 1:n]
end

"""The three parts of the condition."""
function condition(J)
    n = size(J, 1)
    e = [(u, v) for u in 1:n for v in 1:n if u != v]
    (all(abs(J[u, v]) <= 7 / 20 for (u, v) in e),
     all(sum(J[w, u]^2 for w in 1:n if w != u && w != v; init = 0.0) <= 1 / 4 for (u, v) in e),
     eigmin(Symmetric(mix(J))) > 0)
end

walksummable(J) = maximum(eigvals(Symmetric(abs.(J - I)))) < 1

unit(J) = J / J[1, 1]
K4 = unit([u == v ? 43.0 : 15.0 for u in 1:4, v in 1:4])
partner(u) = isodd(u) ? u + 1 : u - 1
matched = unit([u == v ? 4908.0 : v == partner(u) ? 1430.0 : -784.0 for u in 1:10, v in 1:10])
hub = [u == v ? 1.0 : (u == 1 || v == 1) ? 0.05 : 0.0 for u in 1:101, v in 1:101]
@assert all(condition(K4)) && !walksummable(K4)
for (name, J) in (("K4", K4), ("matched", matched), ("hub", hub))
    println(rpad(name, 8), " parts of the condition: ", condition(J), "   smallest eigenvalue of mix: ", round(eigmin(Symmetric(mix(J))); digits = 4), "   walk-summable: ", walksummable(J))
end

"""Couplings of random sizes and signs; `positive` takes all of them above zero and close in size."""
function model(rng, positive)
    n = rand(rng, 3:8)
    J = Matrix(1.0I, n, n)
    s = 0.4 * rand(rng)
    for u in 1:n, v in 1:(u - 1)
        positive || rand(rng) < 0.8 || continue
        J[u, v] = J[v, u] = positive ? s * (0.8 + 0.2 * rand(rng)) : s * rand(rng, (-1, 1)) * rand(rng)
    end
    J
end

function survey(name, count, rng; positive)
    met = unsummable = needs = violated = other = 0
    largest = -Inf
    modulus = 0.0
    size = Inf
    for _ in 1:count
        J = model(rng, positive)
        isposdef(Symmetric(J)) || continue
        X = fixedpoint(J)
        ok = all(condition(J))
        if X === nothing
            violated += ok
            continue
        end
        l = eigvals(sweepmatrix(J, X))
        r = isempty(l) ? 0.0 : maximum(real, l)
        if ok
            met += 1
            unsummable += !walksummable(J)
            needs += !isempty(l) && maximum(abs, l) >= 1
            isempty(l) || (modulus = max(modulus, maximum(abs, l)); size = min(size, minimum(z -> 2(1 - real(z)) / abs2(z - 1), l)))
            violated += r >= 1 || modulus > 3 || size <= 1 / 15
            largest = max(largest, r)
        else
            other += r < 1
        end
    end
    println(name, ": ", count, " models   condition met: ", met, "   of these not walk-summable: ", unsummable, ", diverging without damping: ", needs, ", violations: ", violated)
    println("    largest real part with the condition: ", round(largest; digits = 4), "   damping works although the condition fails: ", other)
    println("    largest absolute value of an eigenvalue: ", round(modulus; digits = 4), "   smallest bound for η: ", round(size; digits = 4))
end
N = SMOKE ? 200 : 20000
survey("mixed signs", N, Xoshiro(1); positive = false)
survey("all positive", N, Xoshiro(2); positive = true)
