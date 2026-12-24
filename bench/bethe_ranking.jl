# V44, RQ-004: Gaussian data for which the Bethe score prefers a wrong graph, however many there are.
#
# The precision matrix I + (2/3) 11' has the triangle as its graph. Each graph is fitted by exact maximum
# likelihood and scored with the Bethe partition in place of the exact one.
#
# 1. The score of `gaussian_structure_search.jl`, the repository's own structure search, at the true second
#    moments: the closed forms of the note, and where its greedy search stops.
# 2. Samples, with a BIC penalty: how often each score prefers the path 1 - 2 - 3 to the triangle. Here messages
#    are scalar iterations written out below, compared with the search's own score in 1. "No fixed point" means
#    that a cavity precision is not positive, or no convergence to 1e-13 in 10,000 sweeps.
#   julia --project=bench bench/bethe_ranking.jl     (LENTICULUM_SMOKE=true: smaller)
using LinearAlgebra: I, cholesky, det, inv, logdet, Symmetric, tr
using Printf: @printf
using Random: Xoshiro

include(joinpath(@__DIR__, "..", "lib", "Lenticulum.jl", "examples", "gaussian_structure_search.jl"))
using .GaussianStructureSearch: bethe_score, exact_nll, fit_precision, greedy_search

const SHORT = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const TRIANGLE = [(1, 2), (1, 3), (2, 3)]
const PATH = [(1, 2), (2, 3)]

"Bethe log partition of a Gaussian with precision K on the given edges, or `nothing` without a fixed point."
function bethe_logZ(K, edges)
    n = size(K, 1)
    m = zeros(n, n)                                            # m[i, j]: precision sent from i to j
    directed = [edges; reverse.(edges)]
    cavity(i, j) = K[i, i] + sum(m[k, i] for k in 1:n if k != j; init = 0.0)
    converged = false
    for _ in 1:10_000
        all(cavity(i, j) > 0 for (i, j) in directed) || return nothing
        new = zeros(n, n)
        for (i, j) in directed
            new[i, j] = -K[i, j]^2 / cavity(i, j)
        end
        converged = maximum(abs, new - m) < 1e-13
        m = new
        converged && break
    end
    converged || return nothing
    entropy(C) = (size(C, 1) * log(2π * ℯ) + logdet(Symmetric(C))) / 2
    degree(i) = count(e -> i in e, edges)
    total = 0.0
    for i in 1:n
        v = 1 / (K[i, i] + sum(m[:, i]))
        v > 0 || return nothing
        total += (1 - degree(i)) * entropy(fill(v, 1, 1)) - K[i, i] * v / 2
    end
    for (i, j) in edges
        C = inv([cavity(i, j) K[i, j]; K[i, j] cavity(j, i)])
        total += entropy(C) - K[i, j] * C[1, 2]
    end
    return total
end

"Maximum likelihood on the path: the edge marginals over the middle one."
function fit_path(S)
    K = zeros(3, 3)
    K[1:2, 1:2] += inv(S[1:2, 1:2]); K[2:3, 2:3] += inv(S[2:3, 2:3])
    K[2, 2] -= 1 / S[2, 2]
    return K
end

"Score of the path minus that of the triangle, per observation: with the Bethe partition, and exact."
function gaps(S)
    path, triangle = fit_path(S), inv(Symmetric(S))
    exact = exact_nll(path, S, 1) - exact_nll(triangle, S, 1)
    a, b = bethe_logZ(path, PATH), bethe_logZ(triangle, TRIANGLE)
    (a === nothing || b === nothing) && return nothing, exact
    return tr(path * S) / 2 + a - tr(triangle * S) / 2 - b, exact
end

function population()
    S = inv(I(3) + fill(2 / 3, 3, 3))
    bethe, exact = gaps(S)
    @assert isapprox(bethe, -log(1701 / 1600) / 2; atol = 1e-10) && isapprox(exact, log(25 / 21) / 2; atol = 1e-10)
    # the repository's search, without a penalty and per observation
    score(edges) = bethe_score(fit_precision(S, edges), edges, S, 1; penalty = false).score
    @assert isapprox(score(PATH) - score(TRIANGLE), bethe; atol = 1e-7)
    N = 10_000
    found = greedy_search(S, N)
    @assert length(found.edges) == 2                           # one of the three paths; they tie here
    @printf("1. at the true moments, path minus triangle per observation: Bethe %.6f, exact %.6f\n", bethe, exact)
    @printf("   greedy search with BIC, N = %d: stops at %s\n", N, found.edges)
end

function samples(rng)
    sets = SHORT ? 50 : 2000
    L = cholesky(Symmetric(inv(I(3) + fill(2 / 3, 3, 3)))).L
    println("2. ", sets, " data sets each, BIC penalty")
    println("   N        Bethe prefers the path   no fixed point   exact score prefers the path")
    for N in (100, 1000, 10_000)
        wrong = none = exactly = 0
        for _ in 1:sets
            X = L * randn(rng, 3, N)
            bethe, exact = gaps(X * X' / N)
            penalty = log(N) / 2N                              # of the triangle's additional edge
            bethe === nothing ? (none += 1) : (wrong += bethe < penalty)
            exactly += exact < penalty
        end
        N == 10_000 && @assert wrong == sets && exactly == 0
        @printf("   %-7d  %5.1f%%                   %4.1f%%            %5.1f%%\n", N, 100wrong / sets, 100none / sets, 100exactly / sets)
    end
end

population()
samples(Xoshiro(44))
