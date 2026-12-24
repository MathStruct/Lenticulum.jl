# L26: how far does the backward pass of one new factor have to go into the host, with a bound on what is left out?
#
# Scalar Gaussian belief propagation, m = T(m, θ): one message (linear term, precision) per link and direction. For a
# loss ℓ(m) the gradient is B'λ, (I - J')λ = g, with J = D_m T, B = D_θ T, g = ∇ℓ (`vault/Research Questions/RQ-011
# Local Gradients After Graph Edits.md`). For any candidate λ̂ with residual r = g - (I - J')λ̂,
#   |B'(λ - λ̂)| ≤ v'|r|   if v ≥ 0 and v ≥ b + |J| v, b the row norms of B.
# v is a certificate: it is found by iteration with a slack of 5 % and then checked. No v: unchecked, full pass.
# The test for a relative error ε is v'|r| ≤ ε(|ĝ| - v'|r|), which uses nothing but the candidate.
#
# 1. The three edits of `bench/appended_factor.jl`, and a grid with a long link. Candidates: the adjoint solved on a set
#    of messages that grows from those of the new factor by the largest v'|r| outside; all messages within a radius;
#    pushes of single residuals; on the small graphs the smallest valid set, by enumeration.
# 2. Work, counted in 2×2 block products with J and B, the certificate included, against the full adjoint and forward mode.
# 3. Random graphs with loops: no claimed bound may be exceeded; how often is there no certificate?
# 4. One v for many records, and while the new factor is trained.
#   julia bench/backward_cut.jl [compare] [random] [reuse]    (standard libraries only; LENTICULUM_SMOKE=true: few random graphs)
using LinearAlgebra: Symmetric, I, cholesky, dot, eigvals, norm
using Printf: @printf, @sprintf
using Random: Xoshiro, randn, shuffle!

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const SLACK = 0.05

struct Link                   # y = a x + b + noise of precision w
    x::Int
    y::Int
    a::Float64
    b::Float64
    w::Float64
end
struct Graph
    q::Vector{Float64}        # sensors: precision and linear term per variable
    h::Vector{Float64}
    links::Vector{Link}
    into::Vector{Vector{Int}}  # messages into a variable: 2k - 1 is link k towards y, 2k towards x
end
function Graph(q, h, links)
    into = [Int[] for _ in q]
    for (k, l) in enumerate(links)
        push!(into[l.y], 2k - 1); push!(into[l.x], 2k)
    end
    return Graph(q, h, links, into)
end
with(g::Graph, θ) = (l = last(g.links); Graph(g.q, g.h, [g.links[1:end-1]; Link(l.x, l.y, θ[1], θ[2], l.w)]))
source(g, i) = (l = g.links[(i + 1) ÷ 2]; isodd(i) ? l.x : l.y)
"The messages that message `i` reads."
reads(g, i) = [j for j in g.into[source(g, i)] if (j + 1) ÷ 2 != (i + 1) ÷ 2]

"Message `i` from the cavity (H, P) at its source, with its derivatives in (H, P) and in (a, b)."
function message(g, i, H, P)
    l = g.links[(i + 1) ÷ 2]; (; a, b, w) = l
    if isodd(i)
        D = P + w * a^2; Λ = w * P / D; η = w * (a * H + b * P) / D
        return [η, Λ], [w*a/D (w*b-η)/D; 0 (w*a/D)^2], [(w*H-2w*a*η)/D Λ; -2w*a*Λ/D 0]
    else
        D = P + w; k = w * P / D; η = a * w * (H - b * P) / D
        return [η, a^2 * k], [a*w/D (-a*w*b-η)/D; 0 (a*w/D)^2], [w*(H-b*P)/D -a*k; 2a*k 0]
    end
end
cavity(g, m, i) = (u = source(g, i); c = [g.h[u], g.q[u]]; for j in reads(g, i); c += m[j]; end; c)
posterior(g, m, u) = (c = [g.h[u], g.q[u]]; for j in g.into[u]; c += m[j]; end; c)

function converge(g; most = 20_000)
    m = [zeros(2) for _ in 1:2length(g.links)]
    for _ in 1:most
        change = 0.0
        for i in eachindex(m)
            new = message(g, i, cavity(g, m, i)...)[1]
            change = max(change, maximum(abs, new - m[i])); m[i] = new
        end
        isfinite(change) || return nothing
        change < 1e-14 * (1 + maximum(x -> maximum(abs, x), m)) && return m
    end
    return nothing
end
function dense_precision(g)
    n = length(g.q); Λ = zeros(n, n)
    for i in 1:n
        Λ[i, i] = g.q[i]
    end
    for l in g.links
        Λ[l.x, l.x] += l.w * l.a^2; Λ[l.y, l.y] += l.w; Λ[l.x, l.y] -= l.w * l.a; Λ[l.y, l.x] -= l.w * l.a
    end
    return Λ
end
function dense_mean(g, u)
    h = copy(g.h)
    for l in g.links
        h[l.x] -= l.w * l.a * l.b; h[l.y] += l.w * l.b
    end
    return (cholesky(Symmetric(dense_precision(g))) \ h)[u]
end

"The linearisation at the messages `m`: J by target message (one block for all it reads), B of the new (last) link, g."
struct Linear
    reads::Vector{Vector{Int}}
    readers::Vector{Vector{Int}}
    J::Vector{Matrix{Float64}}
    B::Vector{Matrix{Float64}}
    g::Vector{Vector{Float64}}
end
function linearise(g, m, u, y)
    N = length(m); parts = [message(g, i, cavity(g, m, i)...) for i in 1:N]
    H, P = posterior(g, m, u); μ = H / P
    r = [reads(g, i) for i in 1:N]; back = [Int[] for _ in 1:N]
    for i in 1:N, j in r[i]
        push!(back[j], i)
    end
    return Linear(r, back, [p[2] for p in parts], [i > N - 2 ? parts[i][3] : zeros(2, 2) for i in 1:N],
        [i in g.into[u] ? (μ - y) * [1 / P, -μ / P] : zeros(2) for i in 1:N])
end
function assembled(L)
    N = length(L.J); J = zeros(2N, 2N)
    for i in 1:N, j in L.reads[i]
        J[2i-1:2i, 2j-1:2j] = L.J[i]
    end
    return J, reduce(vcat, L.B), reduce(vcat, L.g)
end
weighted(v, r) = sum(dot(v[i], abs.(r[i])) for i in eachindex(r))
gradient(L, λ) = sum(L.B[i]' * λ[i] for i in eachindex(λ))
passes(bound, ĝ, ε) = bound <= ε * (norm(ĝ) - bound)

"""
v ≥ b + |J|v by the iteration v ← b + (1 + SLACK)|J|v, stopped as soon as the inequality holds, or `nothing`. Entries of
messages that the new factor does not reach stay 0. Also the block products used. `K` and `b` can bound several
linearisations. With `margin` > 0 the inequality holds for K and b larger by that fraction.
"""
function certificate(L; K = [abs.(J) for J in L.J], b = [[norm(B[k, :]) for k in 1:2] for B in L.B], slack = SLACK, margin = 0.0, most = 2000)
    v, work = copy.(b), 0
    for _ in 1:most
        Kv = [(any(j -> any(>(0), v[j]), L.reads[i]) ? (work += 1; K[i] * sum(v[j] for j in L.reads[i])) : zeros(2)) for i in eachindex(v)]
        all(i -> all(v[i] .>= (1 + margin) .* (b[i] .+ Kv[i])), eachindex(v)) && return v, work
        v = [(1 + margin) .* b[i] .+ (1 + slack) * (1 + margin) .* Kv[i] for i in eachindex(v)]
        maximum(x -> maximum(x), v) < 1e12 || break
    end
    return nothing, work
end
"Does v ≥ b + |J|v hold? Also the products used, up to the first failure."
function holds(v, L)
    work = 0
    for i in eachindex(v)
        any(j -> any(>(0), v[j]), L.reads[i]) && (work += 1)
        all(v[i] .>= [norm(L.B[i][k, :]) for k in 1:2] .+ abs.(L.J[i]) * sum((v[j] for j in L.reads[i]); init = zeros(2))) || return false, work
    end
    return true, work
end

"The adjoint equations of the messages in `set` solved exactly, 0 elsewhere, with the computed residual of the full system."
function restricted(L, set)
    J, _, g = assembled(L); at = sort!([c for i in set for c in (2i - 1, 2i)])
    λ = zeros(length(g)); isempty(at) || (λ[at] = (I - J[at, at]') \ g[at])
    r = g - λ + J' * λ    # inside the set: the rounding of the solve
    split(x) = [x[2i-1:2i] for i in eachindex(L.J)]
    return split(λ), split(r)
end

"Grow the set from the messages of the new factor by the message with the largest v'|r|."
function expand(L, v, ε)
    N = length(L.J); set = [N - 1, N]
    while true
        λ, r = restricted(L, set); bound = weighted(v, r); ĝ = gradient(L, λ)
        passes(bound, ĝ, ε) && return (; set, ĝ, bound)
        length(set) == N && return (; set, ĝ, bound)
        scores = [i in set ? -1.0 : dot(v[i], abs.(r[i])) for i in 1:N]
        # rounding: nothing outside counts any more, the candidate is exact
        maximum(scores) <= 0 && return (; set, ĝ, bound)
        push!(set, argmax(scores))
    end
end
"Messages of the new factor, and those within `k` steps in the graph of who reads whom."
function within(L, k)
    N = length(L.J); set = Set([N - 1, N])
    for _ in 1:k
        union!(set, [j for i in set for j in [L.reads[i]; L.readers[i]]])
    end
    return sort!(collect(set))
end
"Move the residual of one message at a time into λ̂, the largest v'|r| first. Any λ̂ is a candidate; no system is solved."
function pushes(L, v, ε; most = 100_000)
    λ = [zeros(2) for _ in L.J]; r = deepcopy(L.g); work = count_ = 0
    scores = [dot(v[i], abs.(r[i])) for i in eachindex(r)]; ĝ = zeros(2); N = length(r)
    while count_ < most
        bound = sum(scores)
        passes(bound, ĝ, ε) && return (; λ, ĝ, bound, work, pushes = count_)
        i = argmax(scores)
        count_ += 1; δ = r[i]; λ[i] += δ; r[i] = zeros(2); scores[i] = 0.0
        i > N - 2 && (ĝ += L.B[i]' * δ; work += 1)
        back = L.J[i]' * δ; work += 1
        for j in L.reads[i]
            r[j] += back; scores[j] = dot(v[j], abs.(r[j]))
        end
    end
    error("no end of pushes")
end
"Sweeps λ ← g + J'λ over all messages with a nonzero λ, or M ← B + JM, until the gradient changes by less than ε/10: no guarantee."
function full_work(L, ε)
    λ, work, old = copy.(L.g), 0, [Inf, Inf]
    for _ in 1:10_000
        new = copy.(L.g)
        for i in eachindex(λ)
            iszero(λ[i]) && continue
            back = L.J[i]' * λ[i]; work += 1
            foreach(j -> new[j] += back, L.reads[i])
        end
        ĝ = gradient(L, new); same = maximum(abs, new - λ |> x -> reduce(vcat, x)) < ε / 10 * maximum(abs, reduce(vcat, new))
        λ = new
        same && norm(ĝ - old) <= ε / 10 * norm(ĝ) && return work + 2    # B'λ once, at the end
        old = ĝ
    end
    return typemax(Int)
end
function forward_work(L, ε)
    M, work = copy.(L.B), 0
    for _ in 1:10_000
        new = [any(j -> !iszero(M[j]), L.reads[i]) ? (work += 2; L.B[i] + L.J[i] * sum(M[j] for j in L.reads[i])) : L.B[i] for i in eachindex(M)]
        change = maximum(x -> maximum(abs, x), new - M); M = new
        change < ε / 10 * maximum(x -> maximum(abs, x), M) && return work + count(i -> !iszero(L.g[i]) && !iszero(M[i]), eachindex(M))    # g'M
    end
    return typemax(Int)
end

# --- graphs -----------------------------------------------------------------------------------------------

sensors(n, at, q, h) = ([i in keys(at) ? q : 0.0 for i in 1:n], [i in keys(at) ? q * at[i] : 0.0 for i in 1:n])
"The host and the edits of `bench/appended_factor.jl`; variables 1:n, then `out` and `in`. The new link is the last."
function chain_edits(n)
    a = [0.9, 1.1, 0.8, 1.05]; chain = [Link(i, i + 1, a[mod1(i, 4)], 0.1, 20.0) for i in 1:n-1]
    at(k) = (q = zeros(k); h = zeros(k); q[1] = q[n] = 1.0; h[1] = 0.8; h[n] = -0.4; k > n + 1 && (q[n+2] = 20.0; h[n+2] = 6.0); (q, h))
    output = Link(n, n + 1, 0.7, -0.6, 20.0); input = Link(n + 2, 1, 1.2, 0.5, 20.0)
    return [("new leaf, read there", Graph(at(n + 1)..., [chain; Link(n, n + 1, 0.3, 0.0, 20.0)]), n + 1),
        ("new input, read at the far end", Graph(at(n + 2)..., [chain; output; Link(n + 2, 1, 0.3, 0.0, 20.0)]), n),
        ("long link", Graph(at(n + 2)..., [chain; output; input; Link(1, n, 0.3, 0.0, 20.0)]), n - 1)]
end
function grid(k, rng, prior)
    at(i, j) = (j - 1)k + i
    links = [[Link(at(i, j), at(i + 1, j), 0.8 + 0.4rand(rng), randn(rng), 1.0) for i in 1:k-1 for j in 1:k]
        [Link(at(i, j), at(i, j + 1), 0.8 + 0.4rand(rng), randn(rng), 1.0) for i in 1:k for j in 1:k-1]]
    q = fill(prior, k^2)
    return Graph(q, q .* randn(rng, k^2), [links; Link(at(2, 2), at(k - 1, k - 1), 0.5, 0.2, 1.0)]), at(2, 3)
end
"""
A random connected graph. With `repulsive` one link has a negative precision, so it is no factor of its own, while the
whole stays positive definite: such a model need not be a sum of proper links and priors.
"""
function random_graph(rng; repulsive = false)
    n = rand(rng, 4:7); order = shuffle!(rng, collect(1:n)); pairs = [(order[rand(rng, 1:i-1)], order[i]) for i in 2:n]
    for _ in 1:rand(rng, 1:n)
        i, j = rand(rng, 1:n), rand(rng, 1:n)
        i == j || (i, j) in pairs || (j, i) in pairs || push!(pairs, (i, j))
    end
    shuffle!(rng, pairs)
    q = 10.0 .^ (3rand(rng, n) .- 2)
    links = [Link(i, j, rand(rng, (-1, 1)) * (0.3 + rand(rng)), randn(rng), 10.0^(2rand(rng) - 1)) for (i, j) in pairs]
    if repulsive
        k = rand(rng, 1:length(links)); l = links[k]; links[k] = Link(l.x, l.y, l.a, l.b, -l.w)
    end
    g = Graph(q, q .* randn(rng, n), links)
    repulsive && minimum(eigvals(Symmetric(dense_precision(g)))) < 1e-2 && return random_graph(rng; repulsive)
    return g, rand(rng, 1:n)
end

exact(L) = ((J, B, g) = assembled(L); B' * ((I - J') \ g))
rel(a, b) = norm(a - b) / norm(b)
function differences(g, u, y; δ = 1e-5)
    θ = [last(g.links).a, last(g.links).b]; loss(θ) = (dense_mean(with(g, θ), u) - y)^2 / 2
    return [(e = [i == k ? δ : 0.0 for i in 1:2]; (loss(θ + e) - loss(θ - e)) / 2δ) for k in 1:2]
end
"Error of a claim: never above the bound, up to rounding: 1e-9 of the bound and 1e-11 of the gradients of the parameters and the loss."
function check(L, ĝ, bound)
    truth = exact(L); @assert norm(ĝ - truth) <= bound * (1 + 1e-9) + 1e-11 * (norm(truth) + sum(norm, L.g))
    return norm(ĝ - truth) / norm(truth)
end

function smallest(L, v, ε)
    N = length(L.J); truth = exact(L); valid, certified = N, N
    for mask in 0:2^N-1
        k = count_ones(mask); k < max(valid, certified) || continue
        set = [i for i in 1:N if mask >> (i - 1) & 1 == 1]
        λ, r = restricted(L, set); ĝ = gradient(L, λ)
        norm(ĝ - truth) <= ε * norm(truth) && (valid = min(valid, k))
        passes(weighted(v, r), ĝ, ε) && (certified = min(certified, k))
    end
    return valid, certified
end

function compare()
    println("messages in the backward pass, and its work in block products (c: the certificate alone)")
    @printf("  %-31s %6s %6s | %5s %9s | %6s | %6s %6s | %6s %5s | %6s %6s %6s %6s\n", "edit", "tol.", "all", "grown", "error", "radius", "least", "cert.", "pushes", "error", "c", "push", "full", "forw.")
    cases = Any[(name, g, u, 1.0, true) for (name, g, u) in chain_edits(SMOKE ? 4 : 5)]
    for (what, prior) in (("strong", 3.0), ("weak", 0.3))
        g, u = grid(SMOKE ? 4 : 8, Xoshiro(26), prior); push!(cases, ("grid, $what priors, long link", g, u, 1.0, false))
    end
    for (name, g, u, y, tiny) in cases
        m = converge(g); L = linearise(g, m, u, y); N = length(L.J)
        @assert rel(exact(L), differences(g, u, y)) < 1e-6
        v, cost = certificate(L)
        if v === nothing
            println("  ", rpad(name, 31), " no certificate after ", cost, " products; spectral radius of J ", round(maximum(abs, eigvals(assembled(L)[1])); digits = 3), ", of |J| ", round(maximum(abs, eigvals(abs.(assembled(L)[1]))); digits = 3))
            continue
        end
        @assert first(holds(v, L))
        for ε in (1e-2, 1e-3, 1e-4)
            a = expand(L, v, ε); e = check(L, a.ĝ, a.bound); p = pushes(L, v, ε); f = check(L, p.ĝ, p.bound)
            @assert e <= ε && f <= ε
            radius = findfirst(k -> ((λ, r) = restricted(L, within(L, k)); passes(weighted(v, r), gradient(L, λ), ε)), 0:N) - 1
            least = tiny && N <= 14 ? smallest(L, v, ε) : ("–", "–")
            @printf("  %-31s %6.0e %6d | %5d %9.1e | %6s | %6s %6s | %6d %5.0e | %6d %6d %6d %6d\n", name, ε, N, length(a.set), e, "$(radius): $(length(within(L, radius)))",
                least..., p.pushes, f, cost, p.work, full_work(L, ε), forward_work(L, ε))
            all(x -> x isa Int, least) && @assert least[1] <= least[2] <= length(a.set)
        end
    end
end

function random_study(trials; repulsive = false)
    counts = Dict{Symbol,Int}(); bump(k, n = 1) = (counts[k] = get(counts, k, 0) + n); looseness = Float64[]
    for seed in 1:trials
        rng = Xoshiro(seed); g, u = random_graph(rng; repulsive); y = randn(rng); m = converge(g; most = 2000)
        m === nothing && (bump(:noconvergence); continue)
        L = linearise(g, m, u, y); J, B, _ = assembled(L)
        norm(exact(L)) < 1e-9 && (bump(:zero); continue)
        @assert rel(exact(L), differences(g, u, y)) < 1e-3
        ρ, ρ_ = maximum(abs, eigvals(J)), maximum(abs, eigvals(abs.(J)))
        v, _ = certificate(L)
        # one norm per 2×2 block, as in the note, in these coordinates
        blocks = certificate(L; K = [fill(norm(X), 1, 1) |> only |> x -> [x 0; 0 x] for X in L.J], b = [fill(norm(B), 2) for B in L.B])[1]
        bump(blocks === nothing ? :blocks_none : :blocks)
        if v === nothing
            bump(:unchecked); ρ_ < 0.95 && bump(:missed); continue
        end
        @assert first(holds(v, L)); bump(:certified); ρ_ >= 1 && bump(:beyond)
        for ε in (1e-2, 1e-3, 1e-4)
            a, p = expand(L, v, ε), pushes(L, v, ε)
            for (ĝ, bound) in ((a.ĝ, a.bound), (p.ĝ, p.bound))
                e = check(L, ĝ, bound); bump(:claims); @assert e <= ε * (1 + 1e-9)
                e > 1e-12 && push!(looseness, bound / (e * norm(exact(L))))
            end
            bump(:messages, length(a.set)); bump(:all, length(L.J))
        end
        # candidates that are no good either: the bound holds for them too
        λ = [randn(rng, 2) for _ in L.J]; r = [L.g[i] - λ[i] for i in eachindex(λ)]
        for i in eachindex(λ), j in L.reads[i]
            r[j] += L.J[i]' * λ[i]
        end
        check(L, gradient(L, λ), weighted(v, r)); bump(:claims)
    end
    println("\n", trials, " random graphs of 4 to 7 variables", repulsive ? ", one link of negative precision: " : ": ", counts)
    s = sort(looseness)
    @printf("  bound over error, %d claims with a relative error above 1e-12: median %.1f, 90 %% below %.1f, largest %.0f; messages used: %.0f %%\n", length(s), s[end÷2+1], s[ceil(Int, 0.9length(s))], s[end], 100counts[:messages] / counts[:all])
end

"One v for all records: |J| depends on the data through the derivative of the linear term in the precision only."
function reuse(records, steps)
    println("\none certificate for ", records, " records, tolerance 1e-3, work per record")
    for (what, prior) in (("strong", 3.0), ("weak", 0.3)), margin in (0.0, 0.05)
        g, u = grid(SMOKE ? 4 : 8, Xoshiro(26), prior); rng = Xoshiro(1)
        data = [(Graph(g.q, g.q .* randn(rng, length(g.q)), g.links, g.into), randn(rng)) for _ in 1:records]
        Ls(θ) = [(h = with(d, θ); linearise(h, converge(h), u, y)) for (d, y) in data]
        θ = [0.5, 0.2]; L = Ls(θ)
        bounds_(L) = ([reduce((a, b) -> max.(a, b), [abs.(l.J[i]) for l in L]) for i in eachindex(L[1].J)],
            [reduce((a, b) -> max.(a, b), [[norm(l.B[i][k, :]) for k in 1:2] for l in L]) for i in eachindex(L[1].J)])
        K, b = bounds_(L); v, cost = certificate(L[1]; K, b, margin)
        v === nothing && (println("  ", what, " priors, margin ", margin, ": no common certificate"); continue)
        p = [pushes(l, v, 1e-3) for l in L]; foreach((l, q) -> check(l, q.ĝ, q.bound), L, p)
        own = [(w = certificate(l); (w[2], pushes(l, w[1], 1e-3).work)) for l in L]
        @printf("  %s priors, margin %.2f: common v %.0f + %.0f, own v %.0f + %.0f, full adjoint %.0f, forward mode %.0f\n", what, margin, cost / records, sum(q.work for q in p) / records,
            sum(first, own) / records, sum(last, own) / records, sum(full_work(l, 1e-3) for l in L) / records, sum(forward_work(l, 1e-3) for l in L) / records)
        # training: keep v while its inequality holds
        rebuilt = checks = 0
        for _ in 1:steps
            θ -= 0.3 * sum(pushes(l, v, 1e-3).ĝ for l in L) / records
            L = Ls(θ)
            if !all(l -> ((ok, work) = holds(v, l); checks += work; ok), L)
                rebuilt += 1; K, b = bounds_(L); v, _ = certificate(L[1]; K, b, margin)
            end
            foreach(l -> (q = pushes(l, v, 1e-3); check(l, q.ĝ, q.bound)), L)
        end
        println("    ", steps, " training steps: v found again ", rebuilt, " times, checking it ", round(checks / steps / records; digits = 1), " products per record; θ from [0.5, 0.2] to ", round.(θ; digits = 2))
    end
end

parts = isempty(ARGS) ? ["compare", "random", "reuse"] : ARGS
"compare" in parts && compare()
"random" in parts && foreach(repulsive -> random_study(SMOKE ? 100 : 2000; repulsive), (false, true))
"reuse" in parts && reuse(SMOKE ? 4 : 8, SMOKE ? 3 : 10)
