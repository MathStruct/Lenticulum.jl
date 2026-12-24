# I40: two-block consensus ADMM compiled from the factors of a graph, with local MAP as the only primitive.
#
# min Σ f_i(A_i x), A_i a selection of coordinates. All copies z_i form one block, the shared x the other
# (`vault/Design/Compositional Inference and Optimisation.md` §5). A factor answers one query: argmin f(z) + ρ/2‖z - v‖².
#
# 1. One variable, (x - y)²/2 + λ|x|: the soft threshold is the answer.
# 2. A chain with quadratic links, and quadratic or absolute-value data terms, for ρ = 0.1, 1, 10. References: a
#    dense solve, and for |·| the enumeration of all sign patterns with a check of the optimality conditions.
#    The links as one factor each, in two blocks, or in one block: the same problem, other copies.
# 3. Outside the guarantee: contradictory clamps, local answers with an error that is constant or summable, and the
#    posterior mean in place of the local MAP.
#   julia bench/consensus_admm.jl          (standard libraries only; LENTICULUM_SMOKE=true: a short chain)
using LinearAlgebra: Diagonal, I, Symmetric, cholesky, norm
using Printf: @printf
using Random: Xoshiro, randn

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

abstract type Local end
struct Quadratic <: Local          # (z - b)'P(z - b)/2, P ⪰ 0
    at::Vector{Int}
    P::Matrix{Float64}
    b::Vector{Float64}
end
struct Absolute <: Local           # λ|z - b|
    at::Vector{Int}
    λ::Float64
    b::Float64
end
struct Clamp <: Local              # z = b
    at::Vector{Int}
    b::Float64
end
(f::Quadratic)(z) = (e = z - f.b; e' * f.P * e / 2)
(f::Absolute)(z) = f.λ * abs(only(z) - f.b)
(f::Clamp)(z) = only(z) == f.b ? 0.0 : Inf

# the local MAP query with Gaussian evidence N(v, I/ρ); what is factorised is made once per ρ
prepare(f::Quadratic, ρ) = cholesky(Symmetric(f.P + ρ * I))
prepare(::Local, ρ) = nothing
nearest(f::Quadratic, F, v, ρ) = F \ (f.P * f.b + ρ * v)
nearest(f::Absolute, _, v, ρ) = (e = only(v) - f.b; [f.b + sign(e) * max(abs(e) - f.λ / ρ, 0)])
nearest(f::Clamp, _, v, ρ) = [f.b]
"The posterior mean under exp(-λ|z - b|) and the same evidence, by quadrature."
function posterior_mean(f::Absolute, _, v, ρ)
    ts = range(-12, 12; length = 4001) ./ sqrt(ρ) .+ (only(v) - f.b)
    ts = vcat(ts, range(-12, 12; length = 4001) ./ max(f.λ, sqrt(ρ)))      # the kink at 0
    sort!(ts)
    logs = [-f.λ * abs(t) - ρ / 2 * (t + f.b - only(v))^2 for t in ts]
    p = exp.(logs .- maximum(logs))
    Δ = diff(ts); mid(q) = sum(Δ .* (q[1:end-1] .+ q[2:end]) ./ 2)
    return [f.b + mid(p .* ts) / mid(p)]
end

"""
Scaled consensus ADMM from zero. `answer(f, F, v, ρ, k)` is the local query. Stops when `done(x, primal, dual)` or after
`most` sweeps. Work counts the multiplications of the local triangular solves, and of the factorisations once.
"""
function admm(factors, n, ρ; most = 20_000, done = (x, p, d) -> max(p, d) < 1e-12, answer = (f, F, v, ρ, k) -> nearest(f, F, v, ρ))
    x = zeros(n); u = [zeros(length(f.at)) for f in factors]; z = deepcopy(u)
    copies = zeros(Int, n)
    foreach(f -> copies[f.at] .+= 1, factors)
    @assert all(>(0), copies)
    prepared = [prepare(f, ρ) for f in factors]
    work = sum(f isa Quadratic ? length(f.at)^3 ÷ 3 : 0 for f in factors)
    each = sum(f isa Quadratic ? 2length(f.at)^2 : 1 for f in factors)
    p = d = Inf
    for k in 1:most
        for (i, f) in enumerate(factors)
            z[i] = answer(f, prepared[i], x[f.at] - u[i], ρ, k)
        end
        old = x; x = zeros(n)
        for (i, f) in enumerate(factors)
            x[f.at] .+= z[i] .+ u[i]
        end
        x ./= copies
        for (i, f) in enumerate(factors)
            u[i] += z[i] - x[f.at]
        end
        p = sqrt(sum(norm(z[i] - x[f.at])^2 for (i, f) in enumerate(factors)))
        d = ρ * sqrt(sum(norm(x[f.at] - old[f.at])^2 for f in factors))
        done(x, p, d) && return (; x, z, u, sweeps = k, primal = p, dual = d, work = work + k * each, converged = true)
    end
    return (; x, z, u, sweeps = most, primal = p, dual = d, work = work + most * each, converged = false)
end
objective(factors, x) = sum(f(x[f.at]) for f in factors)

"Quadratic factors of a chain, w(x_{i+1} - x_i)²/2, added up in `parts` consecutive pieces."
function chain_links(n, w, parts)
    cuts = round.(Int, range(0, n - 1; length = parts + 1))
    return map(1:parts) do k
        links = cuts[k]+1:cuts[k+1]
        at = collect(first(links):last(links)+1)
        P = zeros(length(at), length(at))
        for i in links
            j = i - first(links) + 1
            P[j:j+1, j:j+1] += w * [1 -1; -1 1]
        end
        Quadratic(at, P, zeros(length(at)))
    end
end

"All 3ⁿ sign patterns of x - y: solve for the free coordinates, keep the pattern that satisfies the optimality conditions."
function enumerate_signs(P, y, λ)
    n = length(y); @assert isodd(n)
    found = Vector{Float64}[]
    for pattern in Iterators.product(ntuple(_ -> (-1, 0, 1), n)...)
        s = collect(pattern); free = findall(!=(0), s); x = copy(y)
        length(free) == n && continue        # P has the constants as kernel and Σs ≠ 0 for odd n: no solution
        if !isempty(free)
            fixed = findall(==(0), s)
            x[free] = P[free, free] \ (-λ * s[free] - P[free, fixed] * y[fixed])
        end
        g = P * x
        ok = all(i -> s[i] == 0 ? abs(g[i]) <= λ + 1e-12 : s[i] * (x[i] - y[i]) > 0, 1:n)
        ok && push!(found, x)
    end
    @assert length(found) >= 1 && all(x -> x ≈ first(found), found)
    return first(found)
end

function main()
    println("(x - y)²/2 + 0.5|x|: largest error against the soft threshold, over y in -2:0.25:2")
    for ρ in (0.1, 1.0, 10.0)
        worst, sweeps = 0.0, 0
        for y in -2:0.25:2
            r = admm([Quadratic([1], ones(1, 1), [y]), Absolute([1], 0.5, 0.0)], 1, ρ)
            worst = max(worst, abs(only(r.x) - sign(y) * max(abs(y) - 0.5, 0))); sweeps = max(sweeps, r.sweeps)
        end
        @printf("  ρ = %-4.1f %.1e in at most %d sweeps\n", ρ, worst, sweeps)
        @assert worst < 1e-10
    end

    n, w, λ = SMOKE ? 5 : 9, 2.0, 0.7
    y = cumsum(randn(Xoshiro(40), n))
    y[2] += 4                                                              # an outlier
    P = sum(p -> (M = zeros(n, n); M[p.at, p.at] = p.P; M), chain_links(n, w, 1))
    quadratic = (P + λ * I) \ (λ * y)
    absolute = enumerate_signs(P, y, λ)
    println("\nchain of ", n, ": sweeps until the relative error of x is below 1e-8")
    @printf("  %-10s %-8s %5s %7s %10s %10s %10s %9s\n", "data", "links in", "ρ", "sweeps", "gap", "primal", "dual", "work")
    for (what, data, xs) in (("quadratic", [Quadratic([i], fill(λ, 1, 1), [y[i]]) for i in 1:n], quadratic),
            ("absolute", [Absolute([i], λ, y[i]) for i in 1:n], absolute)), parts in (n - 1, 2, 1), ρ in (0.1, 1.0, 10.0)
        factors = Local[chain_links(n, w, parts); data]
        r = admm(factors, n, ρ; done = (x, p, d) -> norm(x - xs) <= 1e-8norm(xs))
        gap = objective(factors, r.x) - objective(factors, xs)
        @assert r.converged && gap >= -1e-12
        # run on: the residuals vanish and the limit is the same
        full = admm(factors, n, ρ)
        @assert full.converged && norm(full.x - xs) <= 1e-9norm(xs)
        @printf("  %-10s %-8s %5.1f %7d %10.1e %10.1e %10.1e %9d\n", what, "$parts part$(parts == 1 ? "" : "s")", ρ, r.sweeps, gap, r.primal, r.dual, r.work)
    end
    direct = n^3 ÷ 3 + 2n^2
    println("  (one dense factorisation and solve of the quadratic problem: ", direct, ")")

    println("\noutside the guarantee")
    for ρ in (0.1, 10.0)
        r = admm(Local[Clamp([1], 0.0), Clamp([1], 1.0)], 1, ρ; most = 1000)
        @printf("  x = 0 and x = 1, ρ = %-4.1f x = %.2f, primal %.4f, dual %.1e, |u| after 1000 sweeps %.0f\n", ρ, only(r.x), r.primal, r.dual, norm(only.(r.u)))
        @assert !r.converged && r.primal ≈ 1 / sqrt(2) && r.dual == 0
    end
    factors = Local[chain_links(n, w, n - 1); [Absolute([i], λ, y[i]) for i in 1:n]]
    error_of(r) = norm(r.x - absolute) / norm(absolute)
    rng = Xoshiro(4)
    noisy(size_) = (f, F, v, ρ, k) -> (z = nearest(f, F, v, ρ); e = randn(rng, length(z)); z + size_(k) * e / norm(e))
    for (what, size_) in (("error 1e-2 in every local answer", k -> 1e-2), ("error 1e-4", k -> 1e-4), ("error 1/k²", k -> 1 / k^2))
        r = admm(factors, n, 1.0; most = SMOKE ? 500 : 5000, answer = noisy(size_))
        @printf("  %-34s relative error of x %.1e, primal %.1e, dual %.1e\n", what, error_of(r), r.primal, r.dual)
    end
    for ρ in (0.1, 1.0, 10.0)
        r = admm(factors, n, ρ; done = (x, p, d) -> max(p, d) < 1e-9, most = 5000,
            answer = (f, F, v, ρ, k) -> f isa Absolute ? posterior_mean(f, F, v, ρ) : nearest(f, F, v, ρ))
        @printf("  posterior mean for |·|, ρ = %-6.1f relative error of x %.1e, primal %.1e, dual %.1e\n", ρ, error_of(r), r.primal, r.dual)
        @assert r.converged && error_of(r) > 1e-3
    end
    return nothing
end

main()
