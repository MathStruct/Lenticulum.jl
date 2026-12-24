# I39: curvature bounds assembled from the factors of a graph, under edits of the wiring.
#
# E(x) = Σ φ_i(a_i·x - b_i) with φ_i(t) = m_i t²/2 + (ℓ_i - m_i) log cosh t, so m_i ≤ φ_i'' ≤ ℓ_i. The bounds
# add up to M ⪯ ∇²E ⪯ L (`vault/Design/Compositional Inference and Optimisation.md` §4). m_i, ℓ_i are integers, so M and L
# are exact.
#
# 1. Chain and grid: insert and remove an anchor, clamp a coordinate, cut a link's lower bound to 0, permute
#    the factors. The nullspace predicted from the wiring against the exact rank and the eigenvalues. A
#    positive lower bound is checked by exact elimination and must be rejected once the rank is lost.
# 2. The step x - L⁻¹∇E(x) on random pairs against two factors: 1 - λ_min(L^-½ M L^-½), and 1 - c with
#    c = min m_i/ℓ_i over the factors, which needs no matrix. The same for a diagonal metric.
# 3. Steps and time to a relative error of 1e-8 on grids: metric step, diagonal step, Newton.
#   julia bench/curvature_wiring.jl        (standard libraries only; LENTICULUM_SMOKE=true: small grids)
using LinearAlgebra: Diagonal, I, Symmetric, cholesky, dot, eigen, eigvals, isposdef, ldiv!, norm
using Printf: @printf
using Random: Xoshiro, randn, shuffle
using SparseArrays: sparse
using Statistics: median

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

struct Term
    a::Vector{Pair{Int,Int}}      # coordinate => coefficient
    b::Float64
    m::Int
    ℓ::Int
end
anchor(i, m, ℓ) = Term([i => 1], 1.0, m, ℓ)
function links(rng, pairs)
    return map(pairs) do (i, j)
        m = rand(rng, 1:3)
        Term([i => -1, j => 1], randn(rng), m, rand(rng, m:9))
    end
end
chain(n) = [(i, i + 1) for i in 1:n-1]
grid(k) = vcat([((j - 1)k + i, (j - 1)k + i + 1) for i in 1:k-1 for j in 1:k], [((j - 1)k + i, j * k + i) for i in 1:k for j in 1:k-1])

function assemble(terms, n, weight)
    H = zeros(Int, n, n)
    for t in terms, (i, p) in t.a, (j, q) in t.a
        H[i, j] += weight(t) * p * q
    end
    return H
end
rows(terms, n) = sparse(reduce(vcat, [fill(k, length(t.a)) for (k, t) in enumerate(terms)]),
    reduce(vcat, [first.(t.a) for t in terms]), Float64.(reduce(vcat, [last.(t.a) for t in terms])), length(terms), n)

"""
The nullspace of M from the wiring alone: components of the links with m > 0 that hold neither an anchor
with m > 0 nor a clamped coordinate. Each gives one direction, its indicator.
"""
function floating(terms, n, clamped = Int[])
    root = collect(1:n)
    find(i) = root[i] == i ? i : (root[i] = find(root[i]))
    for t in terms
        t.m > 0 && length(t.a) == 2 && (root[find(first(t.a[1]))] = find(first(t.a[2])))
    end
    held = Set(find(i) for i in clamped)
    for t in terms
        t.m > 0 && length(t.a) == 1 && push!(held, find(first(t.a[1])))
    end
    return [[i for i in 1:n if find(i) == r] for r in unique(find.(1:n)) if !(r in held)]
end

"Pivots of LDLᵀ without exchanges, exact. All positive if and only if the matrix is positive definite."
function pivots(A)
    A = Rational{BigInt}.(A); d = Rational{BigInt}[]
    for k in axes(A, 1)
        push!(d, A[k, k])
        d[k] > 0 || return d
        for i in k+1:size(A, 1)
            A[i, :] -= A[i, k] / d[k] * A[k, :]
        end
    end
    return d
end
certified(M, λ) = (d = pivots(M - λ * I); length(d) == size(M, 1) && all(>(0), d))
"Exact nullity of a positive semidefinite matrix: a zero pivot has a zero row, which is skipped."
function nullity(A)
    A = Rational{BigInt}.(A); zero_pivots = 0
    for k in axes(A, 1)
        if A[k, k] == 0
            @assert all(==(0), A[k, k:end])
            zero_pivots += 1
        else
            for i in k+1:size(A, 1)
                A[i, :] -= A[i, k] / A[k, k] * A[k, :]
            end
        end
    end
    return zero_pivots
end

function wiring(name, terms, n)
    println(name)
    middle = cld(n, 2)
    held = [terms; anchor(1, 2, 4)]
    cut = [k == 1 ? Term(t.a, t.b, 0, t.ℓ) : t for (k, t) in enumerate(held)]
    λ_old = 0 // 1
    for (what, ts, clamped) in (("no anchor", terms, Int[]), ("anchor inserted", held, Int[]),
            ("anchor removed", terms, Int[]), ("one coordinate clamped", terms, [middle]),
            ("anchored, first link with m = 0", cut, Int[]))
        free = setdiff(1:n, clamped)
        M = assemble(ts, n, t -> t.m)[free, free]
        @assert M == assemble(shuffle(Xoshiro(3), ts), n, t -> t.m)[free, free]      # order of the factors
        floats = floating(ts, n, clamped)
        λs = eigvals(Symmetric(float.(M)))
        dense = count(<(1e-9 * last(λs)), λs)
        @assert length(floats) == nullity(M) == dense
        for part in floats                                                           # the refutation
            v = [i in part for i in free]
            @assert v' * M * v == 0
        end
        λ = isempty(floats) ? rationalize(BigInt, 0.999 * first(λs); tol = 1e-12) : 0 // 1
        ok = λ > 0 && certified(M, λ)
        @assert ok == isempty(floats)
        kept = λ_old > 0 ? (certified(M, λ_old) ? "kept" : "rejected") : "–"
        λ_old > 0 && !isempty(floats) && @assert kept == "rejected"
        @printf("  %-34s nullity %d, λ_min %9.2e, exact lower bound %-8s previous bound %s\n", what, length(floats),
            max(first(λs), 0), ok ? "accepted" : "none", kept)
        λ_old = ok ? λ : λ_old
    end
end

gradient!(g, A, terms, x) = (r = A * x; for (k, t) in enumerate(terms); s = r[k] - t.b; r[k] = t.m * s + (t.ℓ - t.m) * tanh(s); end; g .= A' * r)
hessian(A, terms, x) = (r = A * x; h = [t.m + (t.ℓ - t.m) * sech(r[k] - t.b)^2 for (k, t) in enumerate(terms)]; A' * Diagonal(h) * A)
value(A, terms, x) = (r = A * x; sum(t.m * (r[k] - t.b)^2 / 2 + (t.ℓ - t.m) * log(cosh(r[k] - t.b)) for (k, t) in enumerate(terms)))

function contraction(name, terms, n, rng)
    A = rows(terms, n)
    M, L = float.(assemble(terms, n, t -> t.m)), float.(assemble(terms, n, t -> t.ℓ))
    c = minimum(t.m // t.ℓ for t in terms)
    dominating = vec(sum(abs, L; dims = 2))        # Gershgorin: L ⪯ this diagonal
    @assert first(eigvals(Symmetric(Diagonal(dominating) - L))) > -1e-9 * maximum(dominating)
    short = last(eigvals(Symmetric(L), Symmetric(Matrix(Diagonal(L)))))
    @printf("%s, c = %.3f, the plain diagonal of L would need the factor %.2f to dominate it\n", name, float(c), short)
    for (metric, H) in (("L", L), ("diagonal", Matrix(Diagonal(dominating))))
        q = 1 - first(eigvals(Symmetric(M), Symmetric(H)))
        F = cholesky(Symmetric(H)); worst = 0.0
        size_H(v) = sqrt(dot(v, H, v))
        g, h = zeros(n), zeros(n)
        for trial in 1:(SMOKE ? 50 : 500)
            x = 10.0^rand(rng, -2:2) * randn(rng, n); y = trial % 2 == 0 ? 10.0^rand(rng, -2:2) * randn(rng, n) : x + 1e-2randn(rng, n)
            gradient!(g, A, terms, x); gradient!(h, A, terms, y)
            worst = max(worst, size_H((x - F \ g) - (y - F \ h)) / size_H(x - y))
        end
        @assert worst <= q + 1e-9
        metric == "L" && @assert q <= 1 - c + 1e-9
        @printf("  metric %-9s bound %.4f, largest ratio measured %.4f%s\n", metric, q, worst,
            metric == "L" ? ", bound from the factors alone $(round(float(1 - c); digits = 4))" : "")
    end
end

function cost(k, rng)
    n = k^2
    terms = [links(rng, grid(k)); anchor(1, 2, 4)]
    A = rows(terms, n)
    L = A' * Diagonal([float(t.ℓ) for t in terms]) * A
    c = float(minimum(t.m // t.ℓ for t in terms))
    D = Diagonal(vec(sum(abs, L; dims = 2)))
    # reference by Newton with halving, to its rounding floor
    newton(tol, xs) = begin
        x, g, steps = zeros(n), zeros(n), 0
        while steps < 100
            gradient!(g, A, terms, x)
            d = cholesky(Symmetric(hessian(A, terms, x))) \ g
            steps += 1
            s, E = 1.0, value(A, terms, x)
            while s > 1e-8 && value(A, terms, x - s * d) > E
                s /= 2
            end
            x -= s * d
            (xs === nothing ? norm(d) <= tol * norm(x) : norm(x - xs) <= tol * norm(xs)) && break
        end
        x, steps
    end
    xs, _ = newton(1e-13, nothing)
    limit = SMOKE ? 500 : 20_000
    fixed(solve) = begin
        x, g = zeros(n), zeros(n)
        for s in 1:limit
            gradient!(g, A, terms, x)
            x -= solve(g)
            norm(x - xs) <= 1e-8 * norm(xs) && return s
        end
        nothing
    end
    time(f) = (f(); median([(t = time_ns(); f(); (time_ns() - t) / 1e6) for _ in 1:(SMOKE ? 1 : 5)]))
    F = cholesky(Symmetric(L))
    factor = time(() -> cholesky(Symmetric(L)))
    a, b, c_ = fixed(g -> F \ g), fixed(g -> D \ g), newton(1e-8, xs)[2]
    ta, tc = time(() -> fixed(g -> F \ g)), time(() -> newton(1e-8, xs))
    t0 = time_ns(); fixed(g -> D \ g); tb = (time_ns() - t0) / 1e6
    @printf("  %6d %6.3f %9.2f %7s %9.1f %7s %9.1f %7d %9.1f\n", n, 1 - c, factor, something(a, "> $limit"), ta + factor,
        something(b, "> $limit"), tb, c_, tc)
end

function main()
    rng = Xoshiro(39)
    wiring("chain of 20", links(rng, chain(20)), 20)
    wiring("grid of 5 × 5", links(rng, grid(5)), 25)
    println("\nthe step x - H⁻¹∇E(x) in the metric H")
    contraction("chain of 20", [links(rng, chain(20)); anchor(1, 2, 4)], 20, rng)
    contraction("grid of 5 × 5", [links(rng, grid(5)); anchor(1, 2, 4)], 25, rng)
    println("\ngrids: steps and milliseconds (one run of the diagonal step, medians otherwise) to a relative error of 1e-8")
    @printf("  %6s %6s %9s %7s %9s %7s %9s %7s %9s\n", "n", "1 - c", "factor L", "metric", "ms", "diag", "ms", "Newton", "ms")
    foreach(k -> cost(k, rng), SMOKE ? (5,) : (10, 30, 60))
    return nothing
end

main()
