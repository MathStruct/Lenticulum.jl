# I44: two binary Gibbs blocks as 4 × 4 transition matrices, before and after an edit of a likelihood.
#
# States (x1, x2) in {0, 1}². G1 redraws x1 given x2, G2 redraws x2 given x1; a sweep is G1 G2. Matrices act
# on row vectors, all in exact fractions. κ(K) is the largest total variation distance of two rows.
# Invariance is checked by multiplication, never inferred from κ.
#
# 1. One target and an edit of the likelihood of x1: every kernel's invariance, κ, stationary law, its
#    distance to the edited target, and the mixing time against the bound κ^t.
# 2. All targets with weights 1 to 3 and all such edits: which cached kernels survive the edit, and the
#    bound TV(π', ν) ≤ TV(π', π'K) / (1 - κ(K)) for the stationary law ν of a stale kernel K.
# 3. Strong coupling: κ of a correct sweep towards 1.
# A statement that the note calls proved is asserted here.
#   julia bench/sampler_composition.jl     (standard library only; LENTICULUM_SMOKE=true: weights 1 and 2)
using LinearAlgebra: I
using Printf: @printf

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const Q = Rational{BigInt}
const STATES = [(x1, x2) for x2 in 0:1 for x1 in 0:1]

normalised(w) = Q.(w) ./ sum(Q, w)
tv(p, q) = sum(abs, p - q) / 2
"Redraw coordinate `c` from its conditional under `p`."
function gibbs(p, c)
    other = 3 - c
    return Q[s[other] == t[other] ? p[j] / sum(p[k] for (k, u) in enumerate(STATES) if u[other] == s[other]) : 0
        for s in STATES, (j, t) in enumerate(STATES)]
end
refresh(p) = Q[p[j] for _ in STATES, j in eachindex(p)]
contraction(K) = maximum(tv(K[i, :], K[j, :]) for i in axes(K, 1), j in axes(K, 1))
invariant(p, K) = vec(p' * K) == p

"The stationary law, when there is exactly one; `nothing` otherwise. Exact elimination of p(K - I) = 0, Σp = 1."
function stationary(K)
    n = size(K, 1)
    M = hcat(vcat(permutedims(K) - I, ones(Q, 1, n)), vcat(zeros(Q, n), one(Q)))
    for col in 1:n
        p = findfirst(k -> M[k, col] != 0, col:n+1)
        p === nothing && return nothing
        M[[col, col + p - 1], :] = M[[col + p - 1, col], :]
        M[col, :] ./= M[col, col]
        for k in 1:n+1
            k == col || (M[k, :] -= M[k, col] * M[col, :])
        end
    end
    return M[1:n, end]
end

"First t with max over starts of TV(row, limit) ≤ ε; `nothing` after `most` steps."
function mixing(K, limit; ε = 1 // 100, most = 5000)
    P = float.(K); l = float.(limit); T = copy(P)
    for t in 1:most
        maximum(tv(T[i, :], l) for i in axes(T, 1)) <= ε && return t
        T = T * P
    end
    return nothing
end
bound(κ; ε = 1 // 100) = κ == 0 ? 1 : κ < 1 ? ceil(Int, log(ε) / log(float(κ))) : nothing
show_time(t) = t === nothing ? "–" : string(t)

function table(target, kernels)
    @printf("  %-34s %-9s %7s %9s %7s %6s\n", "kernel", "invariant", "κ", "TV error", "mixing", "bound")
    for (name, K) in kernels
        κ, ν = contraction(K), stationary(K)
        t = ν === nothing ? nothing : mixing(K, ν)
        b = bound(κ)
        (t === nothing || b === nothing) || @assert t <= b
        @printf("  %-34s %-9s %7.4f %9s %7s %6s\n", name, invariant(target, K), κ,
            ν === nothing ? "–" : string(round(Float64(tv(ν, target)); digits = 4)), show_time(t), show_time(b))
    end
end

function main()
    old = normalised([4, 1, 1, 4])                     # order (0,0), (1,0), (0,1), (1,1)
    likelihood = [s[1] == 0 ? 9 : 1 for s in STATES]   # an edit of the evidence on x1
    new = normalised(old .* likelihood)
    G1, G2, H1, H2 = gibbs(old, 1), gibbs(old, 2), gibbs(new, 1), gibbs(new, 2)
    println("target before the edit: ", join(old, ", "))
    table(old, ["G1" => G1, "G2" => G2, "sweep G1 G2" => G1 * G2, "random scan" => (G1 + G2) / 2,
        "identity" => Matrix{Q}(I, 4, 4), "independent refresh" => refresh(old)])
    println("target after it: ", join(new, ", "), " (the error is the distance of the kernel's own stationary law)")
    table(new, ["fresh sweep" => H1 * H2, "fresh random scan" => (H1 + H2) / 2, "stale sweep" => G1 * G2,
        "fresh x1 block, stale x2 block" => H1 * G2, "stale x1 block, fresh x2 block" => G1 * H2,
        "identity" => Matrix{Q}(I, 4, 4), "stale independent refresh" => refresh(old), "fresh independent refresh" => refresh(new)])

    values = 1:(SMOKE ? 2 : 3)
    n = zeros(Int, 5)     # edits that move the target; x2 block kept; x1 block still right; stale sweep right; bounds checked
    tightest = 0.0
    for w in Iterators.product(ntuple(_ -> values, 4)...), l0 in values, l1 in values
        p = normalised(collect(w))
        q = normalised(p .* [s[1] == 0 ? l0 : l1 for s in STATES])
        p == q && continue
        A, B, C, D = gibbs(p, 1), gibbs(p, 2), gibbs(q, 1), gibbs(q, 2)
        K = A * B
        n .+= (1, B == D, invariant(q, A), invariant(q, K), 0)
        @assert B == D && invariant(q, C * B)
        @assert contraction(K) <= contraction(A) * contraction(B)
        for stale in (K, B * A, (A + B) / 2)
            κ, ν = contraction(stale), stationary(stale)
            κ < 1 || continue
            left, right = tv(q, ν), tv(q, vec(q' * stale)) / (1 - κ)
            @assert left <= right
            n[5] += 1
            tightest = max(tightest, float(left / right))
        end
    end
    println("weights ", values, ": ", n[1], " edits of the likelihood of x1 that move the target")
    println("  cached x2 block unchanged in ", n[2], ", cached x1 block still invariant in ", n[3],
        ", stale sweep still invariant in ", n[4])
    println("  error bound of a stale kernel: ", n[5], " checks, largest error/bound ", round(tightest; digits = 3))
    @assert n[3] == n[4] == 0

    println("coupling weights (c, 1, 1, c): κ of the sweep, mixing time, bound")
    for c in (SMOKE ? (1, 4) : (1, 4, 16, 64))
        p = normalised([c, 1, 1, c]); K = gibbs(p, 1) * gibbs(p, 2)
        println("  c = ", c, ": ", contraction(K), ", ", mixing(K, p), ", ", bound(contraction(K)))
        @assert invariant(p, K)
    end
    return nothing
end

main()
