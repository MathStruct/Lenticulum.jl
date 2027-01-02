# V128: approximation in elimination. The bounds of `vault/Gaussian Graphs/Errors of Approximate Elimination.md`
# against the true error, on graphs small enough to enumerate.
#
# 1. Loops: belief propagation, clusters of factors chosen by the bound or at random, and loop corrections, on binary graphs.
# 2. The counterexamples: a converged fixed point with wrong marginals, and what the bound says there.
# 3. Merging the entries of a discrete message, alone and together with a cut loop.
# 4. Merging and pruning Gaussian components in a switching chain, with typical and with surprising evidence.
# The script stops if a bound is violated.
#   julia -t auto bench/elimination_error.jl   (about a minute with 4 threads; standard libraries only; LENTICULUM_SMOKE=true: few instances)
using Printf: @printf
using Random: Xoshiro, randn, rand, shuffle!
using Statistics: median

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const TOL = 1e-8                       # for rounding and the tolerance of the fixed points
const violations = Threads.Atomic{Int}(0)
const comparisons = Threads.Atomic{Int}(0)
function check(err, bound)
    Threads.atomic_add!(comparisons, 1)
    err <= bound + TOL || (Threads.atomic_add!(violations, 1); @printf("VIOLATED: error %.3e, bound %.3e\n", err, bound))
end

# --- discrete factor graphs --------------------------------------------------------------------------------

struct Graph
    card::Vector{Int}
    scopes::Vector{Vector{Int}}        # sorted
    tables::Vector{Array{Float64}}     # one axis per variable of the scope
end
axis(card, scope, v) = ntuple(k -> scope[k] == v ? card[v] : 1, length(scope))
"The table `T` on `scope`, as an array that broadcasts over the variables of `big`."
spread(T, scope, big) = reshape(T, ntuple(k -> (j = findfirst(==(big[k]), scope); j === nothing ? 1 : size(T, j)), length(big)))
joint(g::Graph) = (p = ones(g.card...); for (s, T) in zip(g.scopes, g.tables); p .*= spread(T, s, eachindex(g.card)); end; p ./ sum(p))
marginal(p, v) = vec(sum(p; dims = Tuple(k for k in 1:ndims(p) if k != v)))
tv(p, q) = sum(abs, p .- q) / 2        # the largest difference over events of one variable
worst(P, Q) = maximum(tv(a, b) for (a, b) in zip(P, Q))

"Flooding from uniform messages. Returns the messages `m[f][k]` from factor `f` to its `k`-th variable, and whether they converged."
function propagate(g::Graph; start = nothing, damping = 0.3, sweeps = 1000)
    m = start === nothing ? [[fill(1 / g.card[v], g.card[v]) for v in s] for s in g.scopes] : deepcopy(start)
    for _ in 1:sweeps
        total = [ones(c) for c in g.card]
        for (f, s) in enumerate(g.scopes), (k, v) in enumerate(s); total[v] .*= m[f][k]; end
        change = 0.0
        new = map(enumerate(g.scopes)) do (f, s)
            map(eachindex(s)) do k
                T = g.tables[f]
                for (j, w) in enumerate(s)
                    j == k || (T = T .* reshape(total[w] ./ m[f][j], axis(g.card, s, w)))
                end
                u = vec(sum(T; dims = Tuple(j for j in eachindex(s) if j != k))); u ./= sum(u)
                change = max(change, maximum(abs, u .- m[f][k]))
                u = u .^ (1 - damping) .* m[f][k] .^ damping
                u ./ sum(u)
            end
        end
        m = new
        change < 1e-13 && return m, true
    end
    return m, false
end
function beliefs(g, m)
    b = [ones(c) for c in g.card]
    for (f, s) in enumerate(g.scopes), (k, v) in enumerate(s); b[v] .*= m[f][k]; end
    return [x ./ sum(x) for x in b]
end

"`ψ_f / ∏ messages`, and the range of its logarithm."
function residual(g, m, f)
    R = g.tables[f]
    for (k, v) in enumerate(g.scopes[f]); R = R ./ reshape(m[f][k], axis(g.card, g.scopes[f], v)); end
    return R
end
spreadlog(R) = log(maximum(R)) - log(minimum(R))

"A forest of the factors with the largest ranges first; the rest is cut."
function forest(g, D)
    parent = collect(eachindex(g.card)); root(v) = parent[v] == v ? v : root(parent[v])
    kept, cut = Int[], Int[]
    for f in sort(eachindex(D); by = f -> -D[f])
        r = root.(g.scopes[f])
        if allunique(r)
            foreach(v -> parent[v] = r[1], r); push!(kept, f)
        else
            push!(cut, f)
        end
    end
    return kept, cut
end

struct Loopy
    m; b; converged::Bool; D::Vector{Float64}; kept::Vector{Int}; cut::Vector{Int}; bound::Float64
end
function loopy(g; kw...)
    m, ok = propagate(g; kw...)
    D = [spreadlog(residual(g, m, f)) for f in eachindex(g.scopes)]
    kept, cut = forest(g, D)
    return Loopy(m, beliefs(g, m), ok, D, kept, cut, tanh(sum(D[cut]; init = 0.0) / 4))
end

"The law of the cut graph, normalised."
function cutlaw(g, L)
    p = ones(g.card...); n = eachindex(g.card)
    for f in L.kept; p .*= spread(g.tables[f], g.scopes[f], n); end
    for f in L.cut, (k, v) in enumerate(g.scopes[f]); p .*= spread(L.m[f][k], [v], n); end
    return p ./ sum(p)
end

"Loop corrections with at most `k` cut factors. `r_f = c R_f - 1` with the `c` that makes `ρ_f = max |r_f|` smallest. Returns marginals and bound."
function corrected(g, L, k)
    q = cutlaw(g, L); n = eachindex(g.card)
    E = [j == 0 ? ones(size(q)) : zeros(size(q)) for j in 0:k]   # elementary symmetric functions
    s = [j == 0 ? 1.0 : 0.0 for j in 0:length(L.cut)]
    for f in L.cut
        R = residual(g, L.m, f); lo, hi = extrema(R)
        r = spread(2 .* R ./ (hi + lo) .- 1, g.scopes[f], n); ρ = (hi - lo) / (hi + lo)
        for j in k:-1:1; E[j+1] .+= r .* E[j]; end
        for j in length(L.cut):-1:1; s[j+1] += ρ * s[j]; end
    end
    w = q .* sum(E); D = sum(w)
    D > 0 || return nothing, Inf
    return [marginal(w, v) ./ D for v in n], sum(s[k+2:end]; init = 0.0) / D
end

"The factors `fs` multiplied into one; factors inside the new scope are absorbed."
function clustered(g, fs)
    scope = sort!(unique(reduce(vcat, g.scopes[fs])))
    inside = [f for f in eachindex(g.scopes) if f in fs || issubset(g.scopes[f], scope)]
    T = ones(g.card[scope]...)
    for f in inside; T = T .* spread(g.tables[f], g.scopes[f], scope); end
    rest = setdiff(eachindex(g.scopes), inside)
    return Graph(g.card, [g.scopes[rest]; [scope]], [g.tables[rest]; [T ./ maximum(T)]])
end
"The factors on the loops that `f` closes in the forest: the smallest set of kept factors that joins its variables."
function loopof(g, L, f)
    keep = copy(L.kept); used = Set(g.scopes[f])
    while true                          # strip leaves
        i = findfirst(keep) do h
            count(v -> v in used || any(h2 -> h2 != h && v in g.scopes[h2], keep), g.scopes[h]) <= 1
        end
        i === nothing && return [f; [h for h in keep if joined(g, keep, h, f)]]
        deleteat!(keep, i)
    end
end
function joined(g, keep, h, f)
    seen = Set(g.scopes[f]); grew = true
    while grew
        grew = false
        for k in keep
            any(in(seen), g.scopes[k]) && !issubset(g.scopes[k], seen) && (union!(seen, g.scopes[k]); grew = true)
        end
    end
    return any(in(seen), g.scopes[h])
end
"Clusters of at most `width` variables: absorb the loop of the cut factor with the largest range (or of a random one), and run again."
function clusters(g, width; rng = nothing)
    L = loopy(g)
    while !isempty(L.cut)
        order = rng === nothing ? sort(L.cut; by = f -> -L.D[f]) : shuffle!(rng, copy(L.cut))
        i = findfirst(f -> length(unique(reduce(vcat, g.scopes[loopof(g, L, f)]))) <= width, order)
        i === nothing && break
        g = clustered(g, loopof(g, L, order[i])); L = loopy(g)
    end
    return g, L
end
largest(g) = maximum(length, g.tables)
"The largest table of exact elimination, by the order that makes the next table smallest."
function eliminationsize(g)
    scopes = [Set(s) for s in g.scopes]; left = Set(eachindex(g.card)); peak = 0
    while !isempty(left)
        merged(v) = reduce(union, (s for s in scopes if v in s); init = Set([v]))
        v = argmin(v -> (length(merged(v)), v), left); S = merged(v)
        peak = max(peak, prod(g.card[w] for w in S))
        filter!(s -> !(v in s), scopes); push!(scopes, setdiff(S, v)); delete!(left, v)
    end
    return peak
end

edges(kind) = kind == :cycle ? [(i, mod1(i + 1, 6)) for i in 1:6] : kind == :K4 ? [(i, j) for i in 1:4 for j in i+1:4] :
    [[(3r + c, 3r + c + 1) for r in 0:2 for c in 1:2]; [(3r + c, 3r + c + 3) for r in 0:1 for c in 1:3]]
"Random pairwise binary graph: couplings of scale `β`, fields of scale 1/2, put into the first factor of each variable."
function pairwise(rng, kind, β)
    E = [minmax(e...) for e in edges(kind)]; n = maximum(last, E)
    θ = randn(rng, n) ./ 2; seen = falses(n)
    tables = map(E) do (i, j)
        J = β * randn(rng); a = seen[i] ? 0.0 : θ[i]; b = seen[j] ? 0.0 : θ[j]; seen[i] = seen[j] = true
        [exp(J * s * t + a * s + b * t) for s in (-1, 1), t in (-1, 1)]
    end
    return Graph(fill(2, n), [[i, j] for (i, j) in E], tables)
end

fmt(x) = isfinite(x) ? rpad(string(round(x; sigdigits = 2)), 7) : "-      "

function loops(instances)
    println("\n1. Loops. Per row: median error, largest error, median bound. Width: variables per cluster.")
    println("graph  β     method               median   largest  bound    bound<1/2  largest table  (not converged)")
    settings = [(kind, β) for β in (0.25, 0.5, 1.0, 2.0), kind in (:cycle, :K4, :grid)]
    results = Vector{String}(undef, length(settings))
    Threads.@threads :dynamic for setting in eachindex(settings)
        kind, β = settings[setting]; io = IOBuffer()
        rng = Xoshiro(128); rows = Dict{String,Vector{NTuple{4,Float64}}}(); names = String[]
        put(name, e, b, size, ok) = (haskey(rows, name) || (push!(names, name); rows[name] = []); push!(rows[name], (e, b, size, ok)))
        for i in 1:instances
            g = pairwise(rng, kind, β); P = joint(g); exact = [marginal(P, v) for v in eachindex(g.card)]
            L = loopy(g); q = cutlaw(g, L)
            # the beliefs are the marginals of the cut graph (a fixed point only)
            L.converged && worst(L.b, [marginal(q, v) for v in eachindex(g.card)]) > 1e-9 && error("beliefs are not the marginals of the cut graph")
            # the bound holds for the cut graph with any messages; for the beliefs at a fixed point
            check(worst(exact, [marginal(q, v) for v in eachindex(g.card)]), L.bound)
            put("propagation", worst(exact, L.b), L.converged ? L.bound : Inf, largest(g), L.converged)
            for k in 1:2
                c, b = corrected(g, L, k)
                c === nothing && continue
                e = worst(exact, c); check(e, b); put("correction, order $k", e, b, largest(g), L.converged)
            end
            for w in (kind == :grid ? (4, 6) : kind == :K4 ? (3,) : (6,)), (tag, r) in (("adaptive", nothing), ("random", Xoshiro(i)))
                gc, Lc = clusters(g, w; rng = r); qc = cutlaw(gc, Lc)
                check(worst(exact, [marginal(qc, v) for v in eachindex(g.card)]), Lc.bound)
                put("clusters $w, $tag", worst(exact, Lc.b), Lc.converged ? Lc.bound : Inf, largest(gc), Lc.converged)
            end
            put("exact elimination", 0.0, 0.0, eliminationsize(g), true)
        end
        for name in names
            r = rows[name]; e = first.(r); b = getindex.(r, 2)
            println(io, rpad(kind, 7), rpad(β, 6), rpad(name, 21), fmt(median(e)), "  ", fmt(maximum(e)), "  ", fmt(median(b)), "  ",
                rpad(string(count(<(0.5), b), "/", length(b)), 11), rpad(Int(maximum(getindex.(r, 3))), 13), "  (", count(x -> x[4] == 0, r), ")")
        end
        results[setting] = String(take!(io))
    end
    foreach(print, results)
end

# --- the counterexamples -------------------------------------------------------------------------------------

function counterexamples()
    println("\n2. Counterexamples (state 2 is `+1`)")
    T = [10 0.1; 0.1 10.0]; field = [1.0, 91 / 100]
    g = Graph([2, 2, 2], [[1, 2], [2, 3], [1, 3]], [T .* field, T .* field, T .* [1.0 field[2]]])
    L = loopy(g); e = marginal(joint(g), 1)[2]
    @printf("triangle: converged %s, belief %.5f (1/92 = %.5f), exact %.5f, bound %.3f\n", L.converged, L.b[1][2], 1 / 92, e, L.bound)
    for start in 1:5                    # flooding forgets its start
        rng = Xoshiro(start); m, ok = propagate(g; start = [[exp.(6 .* randn(rng, 2)) for _ in s] for s in g.scopes])
        ok && isapprox(beliefs(g, m)[1][2], 1 / 92; atol = 1e-9) || error("the triangle has another fixed point")
    end
    check(abs(e - L.b[1][2]), L.bound)
    println("three factors on two variables, correlation 2/5 at the fixed point:")
    for p in (0.1, 0.03, 0.01, 0.001)
        π = [1 - p, p]; R = [1+0.4p/(1-p) 0.6; 0.6 1+0.4(1-p)/p]
        g = Graph([2, 2], [[1, 2], [1, 2], [1, 2]], [R .* π .* π', R, R])
        fixed = [[π, π], [[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]]
        near = [[normal(x .* [1, 1.05]) for x in y] for y in fixed]
        e = marginal(joint(g), 1)[2]
        m, ok = propagate(g; start = near, damping = 0.0); L = loopy(g; start = near, damping = 0.0); F = loopy(g; damping = 0.0)
        @printf("  p = %.3f: from 5%% beside the fixed point: converged %s, belief %.5f; from uniform messages: %s, belief %.5f; exact %.5f; bounds %.4f, %.4f\n",
            p, ok, L.b[1][2], F.converged, F.b[1][2], e, L.bound, F.bound)
        check(abs(e - L.b[1][2]), L.bound); check(abs(e - F.b[1][2]), F.bound)
    end
end
normal(x) = x ./ sum(x)

# --- merging the entries of a message --------------------------------------------------------------------------

"At most `K` classes of entries, each replaced by the middle of its range on the log scale. Returns the new message and the half range `ε`."
function lump(M, K)
    l = sort(vec(log.(M)))
    classes(w) = (n = 1; a = l[1]; for x in l; x > a + w && (n += 1; a = x); end; n)
    lo, hi = 0.0, l[end] - l[1]
    for _ in 1:60; mid = (lo + hi) / 2; classes(mid) <= K ? (hi = mid) : (lo = mid); end
    starts = [l[1]]; for x in l; x > starts[end] + hi && push!(starts, x); end
    ends = [maximum(x for x in l if x <= s + hi) for s in starts]
    mid = (starts .+ ends) ./ 2
    return map(x -> exp(mid[searchsortedlast(starts, log(x))]), M), maximum(ends .- starts) / 2
end
"""
The marginals of all variables of the ring with the tables `ring[t]` on `(x_t, x_{t+1})`, the last one on `(x_n, x_1)`. The marginal of `v` has an elimination of its own, from `v + 1`
round to `v`, with messages on `(x_{v+1}, x_t)` that are merged to `K` classes. Returns the marginals and the sums of the `ε`.
"""
function around(ring, K)
    n = length(ring)
    results = map(1:n) do v
        M = ring[mod1(v + 1, n)]; E = 0.0
        for t in v+2:v+n-1
            K < typemax(Int) && ((M, ε) = lump(M, K); E += ε)
            M = M * ring[mod1(t, n)]; M ./= sum(M)
        end
        normal(vec(sum(M .* ring[v]'; dims = 1))), E
    end
    return first.(results), last.(results)
end
"""
The marginals of all variables of the chain `a(x_1) ψ_1(x_1,x_2) ⋯ ψ_{n-1}(x_{n-1},x_n) b(x_n)`, each from the messages of both sides, merged to `L` classes before they are sent on.
Returns the marginals and the sums of the `ε` that enter each.
"""
function along(tables, a, b, L)
    n = length(tables) + 1
    function side(start, steps)
        out = [(start, 0.0)]; v = start; E = 0.0
        for (i, T) in enumerate(steps)
            i > 1 && L < typemax(Int) && ((v, ε) = lump(v, L); E += ε)
            v = vec(v' * T); v ./= sum(v); push!(out, (v, E))
        end
        return out
    end
    left = side(a, tables); right = reverse(side(b, [permutedims(T) for T in reverse(tables)]))
    return [normal(left[v][1] .* right[v][1]) for v in 1:n], [left[v][2] + right[v][2] for v in 1:n]
end
function messages(instances)
    println("\n3. A ring of 6 variables with 5 values. Messages of 25 entries (exact) or 5 (ring cut), merged to K classes and L classes; the largest error over the variables.")
    println("β     K, L   merging alone: error, bound      loop cut alone: error, bound     both: error, sum of the bounds")
    for β in (0.1, 0.3, 1.0), (K, L) in ((3, 2), (5, 3), (10, 4))
        rng = Xoshiro(7); r = NTuple{6,Float64}[]
        for _ in 1:instances
            q, n = 5, 6
            tables = [exp.(β .* randn(rng, q, q)) for _ in 1:n]          # (t, t+1), the last one (1, n)
            g = Graph(fill(q, n), [[[t, t + 1] for t in 1:n-1]; [[1, n]]], tables)
            ring = [tables[1:n-1]; [permutedims(tables[n])]]
            exact, _ = around(ring, typemax(Int)); P = joint(g)
            worst(exact, [marginal(P, v) for v in 1:n]) < 1e-12 || error("the elimination is not exact")
            merged, E = around(ring, K)
            m, ok = propagate(g); ok || error("not converged")
            cutbound = tanh(spreadlog(residual(g, m, n)) / 4)
            cut, _ = along(tables[1:n-1], m[n][1], m[n][2], typemax(Int))
            worst(cut, beliefs(g, m)) < 1e-9 || error("the beliefs are not the marginals of the cut graph")
            both, Eb = along(tables[1:n-1], m[n][1], m[n][2], L)
            for v in 1:n
                check(tv(exact[v], merged[v]), tanh(E[v] / 2)); check(tv(exact[v], cut[v]), cutbound)
                check(tv(exact[v], both[v]), cutbound + tanh(Eb[v] / 2)); check(tv(cut[v], both[v]), tanh(Eb[v] / 2))
            end
            push!(r, (worst(exact, merged), tanh(maximum(E) / 2), worst(exact, cut), cutbound, worst(exact, both), cutbound + tanh(maximum(Eb) / 2)))
        end
        c = [median(getindex.(r, j)) for j in 1:6]
        println(rpad(β, 6), rpad("$K, $L", 7), fmt(c[1]), "  ", fmt(c[2]), "               ", fmt(c[3]), "  ", fmt(c[4]), "               ", fmt(c[5]), "  ", fmt(c[6]))
    end
end

# --- merging Gaussian components ---------------------------------------------------------------------------------

struct Component
    s::Int; w::Float64; m::Float64; v::Float64
end
struct Switching
    P::Matrix{Float64}; a::Vector{Float64}; b::Vector{Float64}; q::Vector{Float64}; r::Float64; y::Vector{Float64}
end
gauss(x, m, v) = exp(-(x - m)^2 / 2v) / sqrt(2π * v)
"One step: the next switch, the next state, the observation `y[t]`."
function forward(c::Switching, message, t)
    out = Component[]
    for k in message, s in 1:2
        m = c.a[s] * k.m + c.b[s]; v = c.a[s]^2 * k.v + c.q[s]; S = v + c.r
        push!(out, Component(s, k.w * c.P[k.s, s] * gauss(c.y[t], m, S), m + v / S * (c.y[t] - m), v * c.r / S))
    end
    return out
end
"Equal Gaussians of the same switch joined into one, which is exact."
function joined(message)
    out = Component[]
    for k in message
        i = findfirst(j -> j.s == k.s && j.m == k.m && j.v == k.v, out)
        i === nothing ? push!(out, k) : (out[i] = Component(k.s, out[i].w + k.w, k.m, k.v))
    end
    return out
end
pair(j, k) = (w = j.w + k.w; m = (j.w * j.m + k.w * k.m) / w; Component(j.s, w, m, (j.w * (j.v + (j.m - m)^2) + k.w * (k.v + (k.m - m)^2)) / w))
cost(j, k) = (n = pair(j, k); max(0.0, (n.w * log(n.v) - j.w * log(j.v) - k.w * log(k.v)) / 2))   # Runnalls
"The largest change on an event by merging `j` and `k`: half the L1 distance, by quadrature."
function change(j, k)
    n = pair(j, k); xs = min(j.m - 8sqrt(j.v), k.m - 8sqrt(k.v), n.m - 8sqrt(n.v)):sqrt(min(j.v, k.v))/20:max(j.m + 8sqrt(j.v), k.m + 8sqrt(k.v), n.m + 8sqrt(n.v))
    return step(xs) * sum(x -> abs(j.w * gauss(x, j.m, j.v) + k.w * gauss(x, k.m, k.v) - n.w * gauss(x, n.m, n.v)), xs) / 2
end
"Greedy merging to `K` components per switch. Returns the message, `δ` by quadrature, `δ` by Pinsker from the cost."
function reduced(message, K)
    out = Component[]; δ = 0.0; pinsker = 0.0
    for s in 1:2
        list = filter(k -> k.s == s, message)
        while length(list) > K
            best = argmin(((i, j),) -> cost(list[i], list[j]), ((i, j) for i in eachindex(list) for j in i+1:length(list)))
            j, k = list[best[1]], list[best[2]]
            δ += change(j, k); pinsker += min(j.w + k.w, sqrt((j.w + k.w) * cost(j, k) / 2))
            list[best[1]] = pair(j, k); deleteat!(list, best[2])
        end
        append!(out, list)
    end
    return out, δ, pinsker
end
"The heaviest `K` components per switch, without rescaling; `δ` is the mass dropped."
function pruned(message, K)
    out = reduce(vcat, (first(sort(filter(k -> k.s == s, message); by = k -> -k.w), K) for s in 1:2))
    δ = sum(k -> k.w, message) - sum(k -> k.w, out)
    return out, δ, δ
end
"An upper bound of the density of `y[t+1:T]` given the switch and the state after step `t`, over all states: for each sequence of switches the largest value."
function ceiling_(c::Switching, t)
    T = length(c.y); d = T - t
    d == 0 && return 1.0
    # y = A x + c0 + noise with covariance S, for one sequence at a time; the noise is accumulated by a Kalman filter on [slope, offset, variance]
    best = [0.0, 0.0]
    for code in 0:2^d-1, s0 in 1:2
        p = 1.0; prev = s0
        # innovations are affine in x: e_i = g_i x + h_i with variance S_i, so the exponent is a parabola in x
        G, H, V = 1.0, 0.0, 0.0; A = B = C = 0.0; norm = 1.0
        for i in 1:d
            s = ((code >> (i - 1)) & 1) + 1; p *= c.P[prev, s]; prev = s
            G, H, V = c.a[s] * G, c.a[s] * H + c.b[s], c.a[s]^2 * V + c.q[s]
            S = V + c.r; g, h = -G, c.y[t+i] - H
            A += g^2 / S; B += g * h / S; C += h^2 / S; norm /= sqrt(2π * S)
            G, H, V = G + V / S * g, H + V / S * h, V * c.r / S
        end
        best[s0] += p * norm * exp(-max(0.0, C - B^2 / A) / 2)
    end
    return maximum(best)
end
mass(message) = sum(k -> k.w, message)
queries(message) = (Z = mass(message); m = sum(k -> k.w * k.m, message) / Z;
    [sum(k -> k.w, filter(k -> k.s == 1, message); init = 0.0) / Z, sum(k -> k.w * above(k), message) / Z])
above(k) = (z = -k.m / sqrt(k.v); z < 0 ? 1 - tail(-z) : tail(z))
function tail(z)                       # of the standard normal, z ≥ 0, by Simpson's rule
    h = 0.005; f(i) = exp(-(z + i * h)^2 / 2)
    return h / 3 * (f(0) + f(2000) + 4sum(f, 1:2:1999) + 2sum(f, 2:2:1998)) / sqrt(2π)
end
abs(tail(1.0) - 0.15865525393145705) < 1e-10 || error("the normal tail is off")

function components(instances)
    T = SMOKE ? 5 : 8
    println("\n4. A switching chain of $T steps ($(2^T) components). K components per switch. Error: the larger of P(s_T = 1) and P(x_T > 0).")
    println("evidence    method   K   median   largest  bound: median   largest   with Pinsker  median B/Z  bound<1/2")
    for evidence in (:typical, :surprising), (name, method) in (("merge", reduced), ("prune", pruned)), K in (1, 2, 4, 8)
        rng = Xoshiro(31); rows = NTuple{4,Float64}[]
        for _ in 1:instances
            stay = 0.6 + 0.35rand(rng); P = [stay 1-stay; 1-stay stay]
            a = 0.5 .+ 0.5 .* rand(rng, 2); b = 1.5 .* randn(rng, 2); q = 0.1 .+ 0.4 .* rand(rng, 2); r = 0.2 + 0.8rand(rng)
            x = randn(rng); s = rand(rng, 1:2)
            y = map(1:T) do _
                s = rand(rng) < P[s, 1] ? 1 : 2; x = a[s] * x + b[s] + sqrt(q[s]) * randn(rng); x + sqrt(r) * randn(rng)
            end
            evidence == :surprising && (y[T] += rand(rng, (-1, 1)) * 5)
            c = Switching(P, a, b, q, r, y); prior = [Component(1, 0.5, 0.0, 1.0), Component(2, 0.5, 0.0, 1.0)]
            # the first switch before the data does not matter, so its two values leave equal Gaussians: one component per switch after step 1
            start = joined(forward(c, prior, 1)); length(start) == 2 || error("the start has duplicates")
            exact = foldl((M, t) -> forward(c, M, t), 2:T; init = start); length(exact) == 2^T || error("duplicates")
            M = start; Δ = Δp = 0.0; amp = 0.0
            for t in 1:T
                t > 1 && (M = forward(c, M, t))
                t == T && break
                M, δ, δp = method(M, K); B = ceiling_(c, t)
                Δ += B * δ; Δp += B * δp; amp = max(amp, B * mass(M))
            end
            Z = mass(M); e = maximum(abs, queries(exact) .- queries(M))
            check(e, Δ / Z); check(e, Δp / Z)
            push!(rows, (e, Δ / Z, Δp / Z, amp / Z))
        end
        e, b, bp, am = ([x[j] for x in rows] for j in 1:4)
        println(rpad(evidence, 12), rpad(name, 9), rpad(K, 4), fmt(median(e)), "  ", fmt(maximum(e)), "  ", fmt(median(b)), "         ", fmt(maximum(b)), "   ",
            fmt(median(bp)), "       ", fmt(median(am)), "   ", count(<(0.5), b), "/", length(b))
    end
end

seconds = [@elapsed(loops(SMOKE ? 4 : 100)), @elapsed(counterexamples()), @elapsed(messages(SMOKE ? 4 : 200)), @elapsed(components(SMOKE ? 4 : 100))]
println("\n$(comparisons[]) comparisons of a bound with the error, $(violations[]) violated; seconds per part: $(round.(Int, seconds))")
violations[] == 0 || exit(1)
