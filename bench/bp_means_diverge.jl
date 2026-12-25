# Gaussian belief propagation whose precisions converge and whose means do not: two small models where the
# joint precision is positive definite, and what damping does for them.
#
# A model is a joint precision matrix J of scalar variables, with one pairwise factor per nonzero entry off
# the diagonal. The message u → v has the precision X[u, v] and the potential V[u, v] of the note's
# convention: the belief of v has the precision J[v, v] − Σ_u X[u, v]. The precisions do not depend on the
# means; at their fixed point one sweep of the potentials is linear, with the matrix L (for zero data).
#
#   K4:       four variables, 43 on the diagonal and 15 off it. L has the eigenvalue −6/5: the means diverge,
#             and a damped sweep V ↦ (1 − η)V + ηLV converges for small η.
#   matched:  ten variables, 4908 on the diagonal, 1430 between the partners (1,2), (3,4), … and −784 between
#             all others. L has the eigenvalue 8/7: the means diverge for every damping η > 0.
#
# The fixed points and the eigenvectors are checked in exact rational arithmetic, the convergence of the
# precisions and the other eigenvalues in Float64. Then a random search for how often each case occurs.
# The proofs are in `lean/Lenticulum/MeanConvergence.lean`.
#
# Recorded in `vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`.
# Run:  julia --project=bench bench/bp_means_diverge.jl

# Smoke: LENTICULUM_SMOKE=true (bench/smoke.jl) runs it with 200 random models.

using LinearAlgebra, Printf, Random

@isdefined(provenance) || include(joinpath(@__DIR__, "provenance.jl"))
abspath(PROGRAM_FILE) == (@__FILE__) && provenance()

@isdefined(SMOKE) || const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

"""The precision that `u` has without the message of `v`."""
cavity(J, X, u, v) = J[u, u] - sum(X[w, u] for w in axes(J, 1) if w != u && w != v; init = zero(eltype(X)))

"""One flooding sweep of the precisions."""
precisions(J, X) = [u == v ? zero(eltype(X)) : J[u, v]^2 / cavity(J, X, u, v) for u in axes(J, 1), v in axes(J, 2)]

"""One flooding sweep of the potentials for zero data, at the precisions `X`."""
function potentials(J, X, V)
    n = size(J, 1)
    [u == v ? zero(eltype(V)) : -J[u, v] / cavity(J, X, u, v) * sum(V[w, u] for w in 1:n if w != u && w != v; init = zero(eltype(V))) for u in 1:n, v in 1:n]
end

belief(J, X, v) = J[v, v] - sum(X[w, v] for w in axes(J, 1) if w != v)

"""The matrix of `potentials` on the pairs with a coupling."""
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

partner(u) = isodd(u) ? u + 1 : u - 1

function example(name, J, X, V, λ)
    n = size(J, 1)
    @assert precisions(J, X) == X                       # exact
    @assert potentials(J, X, V) == λ * V                # exact
    @assert all(belief(J, X, v) > 0 for v in 1:n)
    F = Float64.(J)
    Y = fixedpoint(F)
    @assert Y !== nothing && maximum(abs, Y - Float64.(X)) <= 1e-9 * maximum(F)
    l = eigvals(sweepmatrix(F, Float64.(X)))
    r(η) = maximum(z -> abs(1 - η + η * z), l)
    @printf("%-8s smallest eigenvalue of J / J[1,1]: %.4f   eigenvalue of the sweep: %s   largest real part: %.4f\n", name, eigmin(Symmetric(F)) / F[1, 1], λ, maximum(real, l))
    @printf("         growth per sweep: η = 1: %.4f   η = 1/2: %.4f   η = 1/10: %.4f   η = 1/100: %.4f\n", r(1), r(1 / 2), r(1 / 10), r(1 / 100))
end

K4 = [u == v ? 43 // 1 : 15 // 1 for u in 1:4, v in 1:4]
example("K4", K4, [u == v ? 0 // 1 : 9 // 1 for u in 1:4, v in 1:4], [u == v ? 0 // 1 : 1 // 1 for u in 1:4, v in 1:4], -6 // 5)
matched(d, p, o) = [u == v ? d // 1 : v == partner(u) ? p // 1 : o // 1 for u in 1:10, v in 1:10]
example("matched", matched(4908, 1430, -784), matched(0, 715, 256), matched(0, -7, 2), 8 // 7)

"""Random models on 3 to 6 variables with unit diagonal and a positive definite joint precision."""
function survey(count, rng)
    fixed = diverge = stuck = 0
    for _ in 1:count
        n = rand(rng, 3:6)
        A = zeros(n, n)
        for u in 1:n, v in 1:(u - 1)
            rand(rng) < 0.8 && (A[u, v] = A[v, u] = randn(rng))
        end
        iszero(A) && continue
        J = I + rand(rng) * 0.99 / -eigmin(Symmetric(A)) * A
        X = fixedpoint(J)
        X === nothing && continue
        fixed += 1
        l = eigvals(sweepmatrix(J, X))
        diverge += maximum(abs, l) > 1
        stuck += maximum(real, l) >= 1
    end
    println("random models: ", count, "   precisions converge: ", fixed, "   means diverge without damping: ", diverge, "   with every damping: ", stuck)
end
survey(SMOKE ? 200 : 20000, Xoshiro(1))
