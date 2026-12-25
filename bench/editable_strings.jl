# F17: a finite categorical relation on strings, with factors that can be edited.
#
# A string a_1…a_L over V symbols has the weight u' M_{a_1} ⋯ M_{a_L} v with nonnegative S × S tables M_a and
# nonnegative boundary vectors. A free position sums over the alphabet, a clamped one takes its table. The all-free contraction
# normalises. An equality link between two positions multiplies the weight by [a_p = a_q]; it is a factor of its own.
#
# 1. Learned capacity: fits by normalised likelihood for several numbers of states, against tables tied through token
#    vectors, M_a = Σ_r E[a, r] G_r, and against one state with links. Two languages:
#      names:  five symbols, two of them fillers; one of three names occurs exactly twice, at random places;
#      copies: a word of two letters, three times in a row.
# 2. Edits: links inserted, moved and deleted, positions clamped and freed; every answer against enumeration.
# 3. Samples, one conditional at a time.
# 4. Work of an edit and the largest table, for long strings.
#   julia -t 4 bench/editable_strings.jl     (standard library only; LENTICULUM_SMOKE=true: smaller)
using LinearAlgebra: BLAS, I, dot
using Printf: @printf
using Random: Xoshiro
using Statistics: mean

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

# ── the relation as a segment tree ───────────────────────────────────────────────────────────────
"Contraction of positions lo:hi. `table[i, j, s]`: states before and after, and the symbols of the links that leave the range."
mutable struct Segment
    lo::Int
    hi::Int
    links::Vector{Int}
    table::Array{Float64,3}                                    # logarithms, so entries may drift apart without limit
    left::Union{Nothing,Segment}
    right::Union{Nothing,Segment}
end
mutable struct Relation
    u::Vector{Float64}
    M::Array{Float64,3}                                        # S × S × V
    logM::Array{Float64,3}
    v::Vector{Float64}
    evidence::Vector{Int}                                      # 0: free
    links::Dict{Int,Tuple{Int,Int}}
    root::Segment
    work::Int                                                  # products of two entries in products of tables so far
end
alphabet(R) = size(R.M, 3)
"log(exp(x) + exp(y)), with -Inf for zero"
logadd(x, y) = (m = max(x, y); m == -Inf ? m : m + log1p(exp(min(x, y) - m)))
"C ← log(exp(C) + exp(A) exp(B))"
function logmul!(C, A, B)
    for j in axes(B, 2), i in axes(A, 1)
        m = maximum(A[i, k] + B[k, j] for k in axes(B, 1))
        m == -Inf && continue
        C[i, j] = logadd(C[i, j], m + log(sum(exp(A[i, k] + B[k, j] - m) for k in axes(B, 1))))
    end
end
function leaf!(R, s)
    S, V, t = size(R.M, 1), alphabet(R), s.lo
    s.links = sort([l for (l, (p, q)) in R.links if t in (p, q)])
    k = length(s.links)
    s.table = fill(-Inf, S, S, V^k)
    stride = sum(V^(i - 1) for i in 1:k; init = 0)             # all links of a position carry its symbol
    for a in 1:V
        R.evidence[t] in (0, a) && (@views s.table[:, :, 1+(a-1)*stride] .= logadd.(s.table[:, :, 1+(a-1)*stride], R.logM[:, :, a]))
    end
end
"A link in both halves has both ends inside: its symbol is summed out."
function join!(R, s)
    A, B, S, V = s.left, s.right, size(R.M, 1), alphabet(R)
    all = sort(union(A.links, B.links))
    s.links = symdiff(A.links, B.links) |> sort
    s.table = fill(-Inf, S, S, V^length(s.links))
    place(links) = Int[l in links ? V^(findfirst(==(l), links) - 1) : 0 for l in all]
    a, b, c = place(A.links), place(B.links), place(s.links)
    for x in CartesianIndices(ntuple(_ -> V, length(all)))
        sym = Int[y - 1 for y in Tuple(x)]
        @views logmul!(s.table[:, :, 1+dot(c, sym)], A.table[:, :, 1+dot(a, sym)], B.table[:, :, 1+dot(b, sym)])
    end
    R.work += V^length(all) * S^3
end
function build!(R, lo, hi)
    s = Segment(lo, hi, Int[], zeros(0, 0, 0), nothing, nothing)
    if lo == hi
        leaf!(R, s)
    else
        mid = (lo + hi) ÷ 2
        s.left, s.right = build!(R, lo, mid), build!(R, mid + 1, hi)
        join!(R, s)
    end
    return s
end
function Relation(u, M, v, L; links = Dict{Int,Tuple{Int,Int}}(), evidence = zeros(Int, L))
    foreach(l -> distinct(l...), values(links))
    R = Relation(u, M, log.(M), v, copy(evidence), copy(links), Segment(0, 0, Int[], zeros(0, 0, 0), nothing, nothing), 0)
    R.root = build!(R, 1, L)
    return R
end
"Recompute the leaves of the given positions and what lies above them."
function refresh!(R, positions, s = R.root)
    any(t -> s.lo <= t <= s.hi, positions) || return
    s.left === nothing && return leaf!(R, s)
    refresh!(R, positions, s.left)
    refresh!(R, positions, s.right)
    join!(R, s)
    return
end
clamp!(R, t, a) = (R.evidence[t] = a; refresh!(R, t))
distinct(p, q) = p == q && throw(ArgumentError("a link needs two different positions"))
function link!(R, id, p, q)
    distinct(p, q)
    old = get(R.links, id, ())
    R.links[id] = (p, q)
    refresh!(R, (old..., p, q))
end
unlink!(R, id) = (old = pop!(R.links, id); refresh!(R, old))
log_mass(R) = reduce(logadd, log.(R.u) .+ R.root.table[:, :, 1] .+ log.(R.v)'; init = -Inf)
mass(R) = exp(log_mass(R))                                    # for short strings; it can overflow
struct Impossible <: Exception end
"p(a_t | evidence, links); the evidence at t itself is put back."
function conditional(R, t)
    old = R.evidence[t]
    l = [(clamp!(R, t, a); log_mass(R)) for a in 1:alphabet(R)]
    clamp!(R, t, old)
    maximum(l) > -Inf || throw(Impossible())
    q = exp.(l .- maximum(l))
    return q ./ sum(q)
end
largest(s) = s.left === nothing ? length(s.table) : max(length(s.table), largest(s.left), largest(s.right))

"The same weights string by string."
function enumerate_weights(R, X)
    map(eachcol(X)) do x
        all(t -> R.evidence[t] in (0, x[t]), eachindex(x)) || return 0.0
        all(((p, q),) -> x[p] == x[q], values(R.links)) || return 0.0
        h = R.u'
        for a in x
            h = h * R.M[:, :, a]
        end
        return h * R.v
    end
end
strings(V, L) = reduce(hcat, [collect(x) for x in vec(collect(Iterators.product(ntuple(_ -> 1:V, L)...)))])

# ── learning ─────────────────────────────────────────────────────────────────────────────────────
"Parameters are logarithms. With E and G the tables are tied, M_a = Σ_r E[a, r] G_r."
function tables(θ)
    haskey(θ, :M) && return exp.(θ[:M])
    E, G = exp.(θ[:E]), exp.(θ[:G])
    S = size(G, 1)
    return reshape(reshape(G, S^2, :) * E', S, S, :)
end
"Σ over strings of log weight, and the derivative with respect to u, M and v. X = nothing: all positions free."
function log_weight(u, M, v, X, w, L)
    S, V, N = size(M, 1), size(M, 3), X === nothing ? 1 : size(X, 2)
    free = X === nothing ? dropdims(sum(M; dims = 3); dims = 3) : zeros(0, 0)
    F, B = zeros(S, N, L + 1), zeros(S, N, L + 1)
    F[:, :, 1] .= u
    B[:, :, L+1] .= v
    groups = X === nothing ? [] : [[findall(==(a), view(X, t, :)) for a in 1:V] for t in 1:L]
    step!(out, in, t, back) = if X === nothing
        out .= (back ? free : free') * in
    else
        for a in 1:V
            g = groups[t][a]
            isempty(g) || (out[:, g] .= (back ? M[:, :, a] : M[:, :, a]') * in[:, g])
        end
    end
    total = zeros(N)
    for t in 1:L                                               # each message is scaled to sum one
        @views step!(F[:, :, t+1], F[:, :, t], t, false)
        c = sum(F[:, :, t+1]; dims = 1)
        F[:, :, t+1] ./= c
        total .+= log.(vec(c))
    end
    last = vec(sum(F[:, :, L+1] .* v; dims = 1))
    total .+= log.(last)
    for t in L:-1:1
        @views step!(B[:, :, t], B[:, :, t+1], t, true)
        B[:, :, t] ./= sum(B[:, :, t]; dims = 1)
    end
    gM = zeros(size(M))
    for t in 1:L
        f, b = F[:, :, t], B[:, :, t+1]
        if X === nothing
            x = f * b'
            gM .+= x ./ dot(x, free)
        else
            for a in 1:V
                g = groups[t][a]
                isempty(g) && continue
                fg, bg = f[:, g], b[:, g]
                z = vec(sum((M[:, :, a]' * fg) .* bg; dims = 1))
                gM[:, :, a] .+= (fg .* (w[g] ./ z)') * bg'
            end
        end
    end
    gu = B[:, :, 1] ./ (u' * B[:, :, 1])
    gv = F[:, :, L+1] ./ last'
    return (dot(w, total), gu * w, gM, gv * w)
end
function loss(θ, X, w, L)
    u, v, M = exp.(θ[:u]), exp.(θ[:v]), tables(θ)
    a, ua, Ma, va = log_weight(u, M, v, X, w, L)
    b, ub, Mb, vb = log_weight(u, M, v, nothing, [1.0], L)
    gM = Mb .- Ma
    g = Dict{Symbol,Array{Float64}}(:u => (ub .- ua) .* u, :v => (vb .- va) .* v)
    if haskey(θ, :M)
        g[:M] = gM .* M
    else
        E, G = exp.(θ[:E]), exp.(θ[:G])
        S = size(G, 1)
        flat = reshape(gM, S^2, :)
        g[:E] = (flat' * reshape(G, S^2, :)) .* E
        g[:G] = reshape(flat * E, size(G)) .* G
    end
    return (b - a, g)
end
function initial(S, V, R, rng)
    θ = Dict{Symbol,Array{Float64}}(:u => randn(rng, S), :v => randn(rng, S))
    R == 0 ? (θ[:M] = randn(rng, S, S, V)) : (θ[:E] = randn(rng, V, R); θ[:G] = randn(rng, S, S, R))
    return θ
end
function fit(S, V, R, X, Xv, rng, steps)
    θ, L = initial(S, V, R, rng), size(X, 1)
    w, wv = fill(1 / size(X, 2), size(X, 2)), fill(1 / size(Xv, 2), size(Xv, 2))
    m, s = Dict(k => zero(a) for (k, a) in θ), Dict(k => zero(a) for (k, a) in θ)
    best, kept = Inf, deepcopy(θ)
    for i in 1:steps
        _, g = loss(θ, X, w, L)
        for k in keys(θ)
            m[k] .= 0.9 .* m[k] .+ 0.1 .* g[k]
            s[k] .= 0.99 .* s[k] .+ 0.01 .* g[k] .^ 2
            θ[k] .-= 0.1 .* 0.03^(i / steps) .* (m[k] ./ (1 - 0.9^i)) ./ (sqrt.(s[k] ./ (1 - 0.99^i)) .+ 1e-10)
        end
        if i % 20 == 0
            e = first(loss(θ, Xv, wv, L))
            e < best && ((best, kept) = (e, deepcopy(θ)))
        end
    end
    return (best, kept)
end

function names_law(X)
    p = map(eachcol(X)) do x
        n = filter(<=(3), x)
        length(n) == 2 && n[1] == n[2] ? 1.0 : 0.0
    end
    return p ./ sum(p)
end
function copies_law(X)
    q = [0.5, 0.3, 0.2]
    return [x[1:2] == x[3:4] == x[5:6] ? q[x[1]] * q[x[2]] : 0.0 for x in eachcol(X)]
end
function sample_strings(rng, X, p, N)
    c = cumsum(p)
    return X[:, [min(searchsortedfirst(c, rand(rng) * c[end]), length(c)) for _ in 1:N]]
end
bits(p, logq) = -sum(p[i] * logq[i] for i in eachindex(p) if p[i] > 0) / log(2)
function log_law(θ, X, L)
    v = exp.(θ[:v]); u = exp.(θ[:u]); M = tables(θ)
    f = repeat(u', size(X, 2))
    for t in 1:L
        g = zero(f)
        for a in axes(M, 3)
            i = findall(==(a), view(X, t, :))
            g[i, :] .= f[i, :] * M[:, :, a]
        end
        f = g
    end
    w = f * v
    return log.(w ./ sum(w))
end

function gradient_check(rng)
    worst, X = 0.0, rand(rng, 1:3, 4, 7)
    w = rand(rng, 7); w ./= sum(w)
    for R in (0, 2)
        θ = initial(3, 3, R, rng)
        _, g = loss(θ, X, w, 4)
        for (k, a) in θ, i in eachindex(a)
            old = a[i]
            a[i] = old + 1e-5; up = first(loss(θ, X, w, 4))
            a[i] = old - 1e-5; down = first(loss(θ, X, w, 4))
            a[i] = old
            worst = max(worst, abs((up - down) / 2e-5 - g[k][i]))
        end
        Y = strings(3, 4)
        logq = log_law(θ, Y, 4)
        direct = -sum(w[j] * logq[findfirst(y -> y == X[:, j], eachcol(Y))] for j in 1:7)
        worst = max(worst, abs(direct - first(loss(θ, X, w, 4))))
    end
    @assert worst < 1e-7
    @printf("1. gradient and normalisation: largest deviation %.1e\n", worst)
end

function capacity()
    gradient_check(Xoshiro(1))
    println("   bits per string above the entropy, expected over all strings; 1000 strings for training, 1000 for validation")
    L, seeds, steps = 6, 1:(SMOKE ? 1 : 6), SMOKE ? 40 : 600
    learned = nothing
    for (name, V, truth, full, tied) in (("names", 5, names_law, 1:6, ((5, 4), (6, 3), (8, 2))),
                                         ("copies", 3, copies_law, (1, 3, 5, 7, 9, 11), ((9, 2), (11, 2))))
        X = strings(V, L)
        p = truth(X)
        entropy = bits(p, log.(p))
        data = sample_strings(Xoshiro(10), X, p, 1000)
        valid = sample_strings(Xoshiro(20), X, p, 1000)
        @printf("   %s: entropy %.3f bits\n", name, entropy)
        configs = SMOKE ? [(3, 0), (tied[1]...,)] : [[(S, 0) for S in full]; [(S, R) for (S, R) in tied]]
        jobs = [(c, q) for c in configs for q in seeds]
        runs = fetch.([Threads.@spawn fit(S, V, R, data, valid, Xoshiro(100q), steps) for ((S, R), q) in jobs])
        for c in configs
            mine = [r for (r, (d, _)) in zip(runs, jobs) if d == c]
            S, R = c
            _, θ = argmin(first, mine)                         # the start with the best validation loss
            excess = [bits(p, log_law(r[2], X, L)) - entropy for r in mine]
            n = R == 0 ? V * S^2 : V * R + R * S^2
            @printf("     %-22s %4d table entries | %7.3f | all starts: %s\n", R == 0 ? "S=$S" : "tied, S=$S, R=$R", n,
                    bits(p, log_law(θ, X, L)) - entropy, join([string(round(e; digits = 3)) for e in sort(excess)], " "))
            name == "names" && S == (SMOKE ? 3 : 4) && R == 0 && (learned = θ)
        end
        if name == "names" && !SMOKE                           # five states by hand, with zeros in the boundaries
            N = zeros(5, 5, 5)                                 # nothing yet, one of the names, done
            for i in 1:5, a in 4:5
                N[i, i, a] = 1
            end
            foreach(a -> (N[1, 1+a, a] = 1; N[1+a, 5, a] = 1), 1:3)
            R = Relation([1.0, 0, 0, 0, 0], N, [0.0, 0, 0, 0, 1], L)
            w = enumerate_weights(R, X)
            @assert w ./ sum(w) ≈ p
            println("     five states represent the names exactly if the boundaries may have zeros")
        end
        if name == "copies"                                    # one state, fitted in closed form, and four links
            q = [count(==(a), data[1:2, :]) for a in 1:V] ./ (2 * size(data, 2))
            # a class of three linked positions has the weight M_a³
            R = Relation([1.0], reshape(cbrt.(q), 1, 1, V), [1.0], L; links = Dict(1 => (1, 3), 2 => (3, 5), 3 => (2, 4), 4 => (4, 6)))
            w = enumerate_weights(R, X)
            @assert sum(w) ≈ mass(R)
            @printf("     %-22s %4d table entries | %7.3f\n", "S=1 and four links", V, bits(p, log.(w ./ sum(w))) - entropy)
        end
    end
    return learned
end

# ── 2. edits ─────────────────────────────────────────────────────────────────────────────────────
function edits(θ)
    L, V = 6, 5
    M = tables(θ)
    X = strings(V, L)
    rng = Xoshiro(7)
    R = Relation(exp.(θ[:u]), M, exp.(θ[:v]), L)
    worst, refused, next = zeros(2), 0, 1
    steps = SMOKE ? 20 : 300
    counts = Dict(k => 0 for k in ("insert", "move", "delete", "clamp", "free"))
    pair() = (p = rand(rng, 1:L); (p, rand(rng, setdiff(1:L, p))))
    for _ in 1:steps
        kind = rand(rng, ("insert", "move", "delete", "clamp", "clamp", "free", "free"))
        ids = sort(collect(keys(R.links)))
        kind in ("move", "delete") && isempty(ids) && (kind = "insert")
        kind == "insert" && length(ids) == 3 && (kind = "delete")
        counts[kind] += 1
        kind == "insert" && (link!(R, next, pair()...); next += 1)
        kind == "move" && link!(R, rand(rng, ids), pair()...)
        kind == "delete" && unlink!(R, rand(rng, ids))
        kind == "clamp" && clamp!(R, rand(rng, 1:L), rand(rng, 1:V))
        kind == "free" && clamp!(R, rand(rng, 1:L), 0)
        w = enumerate_weights(R, X)
        worst[1] = max(worst[1], abs(mass(R) - sum(w)) / max(sum(w), 1e-300))
        t = rand(rng, 1:L)
        others = copy(R.evidence); others[t] = 0
        R2 = Relation(R.u, M, R.v, L; R.links, evidence = others)
        w = enumerate_weights(R2, X)
        if sum(w) == 0
            @assert try conditional(R, t); false catch e; e isa Impossible || rethrow(); true end
            refused += 1
        else
            q = [sum(w[X[t, :] .== a]) for a in 1:V] ./ sum(w)
            worst[2] = max(worst[2], maximum(abs, q .- conditional(R, t)))
        end
    end
    @assert worst[1] < 1e-10 && worst[2] < 1e-10
    @printf("2. %d edits (%s): largest relative error of the mass %.1e, of a conditional %.1e; %d queries with impossible evidence, all refused\n",
            steps, join(["$v $k" for (k, v) in sort(collect(counts))], ", "), worst..., refused)
    # deletion: the link was never written into the tables
    R = Relation(exp.(θ[:u]), M, exp.(θ[:v]), L)
    before = (mass(R), [conditional(R, t) for t in 1:L])
    w = enumerate_weights(R, X)
    link!(R, 1, 2, 5)
    kept = sum(w[X[2, :] .== X[5, :]]) / sum(w)
    @assert mass(R) / before[1] ≈ kept
    clamp!(R, 2, 1); clamp!(R, 5, 2)
    @assert mass(R) == 0
    clamp!(R, 2, 0); clamp!(R, 5, 0); unlink!(R, 1)
    @assert before == (mass(R), [conditional(R, t) for t in 1:L])
    @printf("   insert and delete a link: every probability returns bit for bit. The linked law keeps %.3f of the mass; from it alone the rest cannot be recovered\n", kept)
end

# ── 3. samples ───────────────────────────────────────────────────────────────────────────────────
function sample!(R, rng, order)
    kept = copy(R.evidence)
    for t in order
        R.evidence[t] == 0 || continue
        c = cumsum(conditional(R, t))
        clamp!(R, t, min(searchsortedfirst(c, rand(rng)), length(c)))
    end
    x = copy(R.evidence)
    foreach(t -> kept[t] == x[t] || clamp!(R, t, kept[t]), eachindex(x))
    return x
end
function draws(θ, seed, N, order)
    R = Relation(exp.(θ[:u]), tables(θ), exp.(θ[:v]), 6; links = Dict(1 => (2, 5)), evidence = [0, 0, 4, 0, 0, 0])
    rng, c = Xoshiro(seed), zeros(Int, 5^6)
    for _ in 1:N
        c[1+sum((a - 1) * 5^(t - 1) for (t, a) in enumerate(sample!(R, rng, order)))] += 1
    end
    return c
end
function sampling(θ)
    X = strings(5, 6)
    R = Relation(exp.(θ[:u]), tables(θ), exp.(θ[:v]), 6; links = Dict(1 => (2, 5)), evidence = [0, 0, 4, 0, 0, 0])
    w = enumerate_weights(R, X)
    p, n = w ./ sum(w), SMOKE ? 200 : 5000
    for (name, order) in (("left to right", 1:6), ("in the order 5 1 6 2 4", (5, 1, 6, 2, 4)))
        c = sum(fetch.([Threads.@spawn draws(θ, s, n, order) for s in 1:4]))
        N = sum(c)
        exact = mean(1:20) do s                                # the same statistic for exact draws
            Y = zeros(length(p)); cp = cumsum(p); rng = Xoshiro(500 + s)
            foreach(_ -> Y[min(searchsortedfirst(cp, rand(rng) * cp[end]), length(p))] += 1, 1:N)
            sum(abs, Y ./ N .- p) / 2
        end
        @printf("3. %d samples with one link and one clamp, %s: total variation %.4f, exact draws have %.4f\n", N, name, sum(abs, c ./ N .- p) / 2, exact)
        @assert all(c[p .== 0] .== 0)
    end
end

# ── 4. work ──────────────────────────────────────────────────────────────────────────────────────
function work()
    M = rand(Xoshiro(4), 4, 4, 5)                              # far beyond the range of the numbers without logarithms
    query(c) = (R = Relation(ones(4), c .* M, ones(4), 256; links = Dict(1 => (3, 200))); (log_mass(R), conditional(R, 200)))
    (l, q), (l1, q1), (l2, q2) = query(1.0), query(1e-200), query(1e200)
    # the logarithms reach 1e5, so rounding leaves about 1e-11
    @assert maximum(abs, q1 .- q) < 1e-10 && maximum(abs, q2 .- q) < 1e-10 && l1 ≈ l - 256log(1e200) && l2 ≈ l + 256log(1e200)
    # one symbol, and the only path runs through the small entry: the entries drift apart by 10^512
    drift = Relation([0.0, 1.0], [1.0 0.0; 0.0 0.01;;;], [0.0, 1.0], 256)
    @assert log_mass(drift) ≈ 256log(0.01) && conditional(drift, 100) == [1.0]
    @assert try link!(Relation(ones(4), M, ones(4), 4), 1, 2, 2); false catch e; e isa ArgumentError || rethrow(); true end
    println("4. S = 4, V = 5: products of two entries in products of tables to clamp a middle position, and to rebuild; largest table")
    rng = Xoshiro(3)
    M = rand(rng, 4, 4, 5) ./ 10
    for L in (SMOKE ? (16,) : (16, 64, 256)), (name, links) in (
            ("no link", Tuple{Int,Int}[]), ("one link, far", [(1, L)]), ("one link, near", [(L ÷ 2 - 1, L ÷ 2)]),
            ("three links in a row", [(1, 3), (5, 7), (9, 11)]), ("a word of three copied", [(i, L ÷ 2 + i) for i in 1:3]))
        R = Relation(ones(4), M, ones(4), L; links = Dict(enumerate(links)))
        rebuild = R.work
        R.work = 0
        clamp!(R, L ÷ 2, 1)
        fresh = Relation(ones(4), M, ones(4), L; R.links, R.evidence)
        @assert log_mass(R) == log_mass(fresh)
        @printf("   L=%3d %-23s clamp %8d | rebuild %8d | largest table %5d\n", L, name, R.work, rebuild, largest(R.root))
    end
end

function main()
    BLAS.set_num_threads(1)
    θ = capacity()
    edits(θ)
    sampling(θ)
    work()
end
main()
