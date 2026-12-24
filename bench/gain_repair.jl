# I43: does a certificate for Gaussian belief propagation survive an edit of the graph, and what does its repair cost?
#
# Scalar variables with proper priors and links w(x_u - c x_v - r)²/2. The certificate is a vector d > 0 with
#   Σ_f |(A_f)_{vu}| d_u ≤ q Λ_vv d_v,   q < 1,   for every variable v
# ("When the means converge" in `vault/Gaussian Graphs/Loopy Message Passing.md`): the means then converge to the exact ones in every
# order of the messages. The inequality of v reads the links at v only, so an edit invalidates the rows of
# the variables it touches. Rows that fail are repaired by raising d there, which invalidates the
# neighbours' rows, and so on. Two goals for the repair: q stays as it was, or 1 - q may halve.
#
# Three graphs: grids with weak and with strong priors, and a binary tree.
#
# Edits, applied one after the other and then reversed: append a leaf, close a loop, change a weight shared by
# several links, change a weight shared by all. After each one:
# - every row that was not invalidated equals its value in a full rebuild, bit for bit;
# - messages by a queue, from the old messages (warm) and from flat ones (fresh): how many are
#   evaluated until one queried mean, and all means, stay within 1e-8 (relative to the largest |mean|) of the dense solve.
#   julia bench/gain_repair.jl             (standard libraries only; LENTICULUM_SMOKE=true: a small grid)
using LinearAlgebra: Symmetric, cholesky, eigvals
using Printf: @printf, @sprintf
using Random: Xoshiro, randn

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const TARGET = 1 - 1e-6       # a certificate needs q below this

struct Link
    u::Int
    v::Int
    c::Float64
    r::Float64
    weight::Symbol            # the key of a shared weight
end

mutable struct Model
    prior::Vector{Float64}    # precisions; prior means are 0
    links::Dict{Int,Link}
    at::Vector{Vector{Int}}   # links of a variable
    w::Dict{Symbol,Float64}
end

# a link adds w to Λ_uu, wc² to Λ_vv, -wc to Λ_uv; wr to h_u, -wcr to h_v
share(m, k, x) = (l = m.links[k]; m.w[l.weight] * (x == l.u ? 1.0 : l.c^2))
coupling(m, k) = (l = m.links[k]; m.w[l.weight] * abs(l.c))
other(m, k, x) = (l = m.links[k]; x == l.u ? l.v : l.u)
diagonal(m, x) = m.prior[x] + sum((share(m, k, x) for k in m.at[x]); init = 0.0)
"Left side over Λd in the row of `x`: the smallest q it allows."
ratio(m, d, x) = sum((coupling(m, k) * d[other(m, k, x)] for k in m.at[x]); init = 0.0) / (diagonal(m, x) * d[x])

function dense(m)
    n = length(m.prior)
    Λ, h = zeros(n, n), zeros(n)
    for x in 1:n
        Λ[x, x] = m.prior[x]
    end
    for l in values(m.links)
        w = m.w[l.weight]
        Λ[l.u, l.u] += w; Λ[l.v, l.v] += w * l.c^2
        Λ[l.u, l.v] -= w * l.c; Λ[l.v, l.u] -= w * l.c
        h[l.u] += w * l.r; h[l.v] -= w * l.c * l.r
    end
    return cholesky(Symmetric(Λ)) \ h
end

# --- the certificate -------------------------------------------------------------------------------

mutable struct Certificate
    d::Vector{Float64}
    q::Vector{Float64}        # the ratio of every row
end

"""
A certificate from nothing: (Λ - |A|) d = Λ1 solved densely. Its q is not the best one, which is the spectral radius of the
row matrix K: K = [0 1/2; 1/4 0] gives 5/12, the best is 1/√8. Returns the certificate and K.
"""
function rebuild(m)
    n = length(m.prior)
    K = zeros(n, n)
    for x in 1:n, k in m.at[x]
        K[x, other(m, k, x)] += coupling(m, k) / diagonal(m, x)
    end
    d = (one(K) - K) \ ones(n)
    all(>(0), d) || return nothing, K
    C = Certificate(d, [ratio(m, d, x) for x in 1:n])
    return C, K
end

"""
Recompute the rows in `dirty` and raise d where one is above the target `goal`, as long as that is needed. Returns the
number of times a ratio was evaluated (twice for a visit that raises d) and of rows visited, or `nothing` after more than
`most` visits.
"""
function repair!(C, m, dirty; goal, most)
    queue, waiting = collect(Int, dirty), Set{Int}(dirty)
    visits = evaluated = 0
    seen = Set{Int}()
    while !isempty(queue)
        x = popfirst!(queue); delete!(waiting, x)
        visits += 1; evaluated += 1; push!(seen, x)
        visits > most && return nothing
        C.q[x] = ratio(m, C.d, x)
        C.q[x] <= goal && continue
        C.d[x] *= C.q[x] / goal * (1 + 1e-12)
        C.q[x] = ratio(m, C.d, x); evaluated += 1
        for k in m.at[x]
            y = other(m, k, x)
            y in waiting || (push!(queue, y); push!(waiting, y))
        end
    end
    return (; evaluated, rows = length(seen))
end

# --- belief propagation: one message per link and direction, (precision, linear term) ----------------

const Messages = Dict{Tuple{Int,Int},NTuple{2,Float64}}     # (link, receiving variable)

function message(m, msgs, k, x)
    l = m.links[k]; y = other(m, k, x); w = m.w[l.weight]
    P, H = m.prior[y], 0.0
    for j in m.at[y]
        j == k && continue
        p, h = get(msgs, (j, y), (0.0, 0.0))
        P += p; H += h
    end
    # eliminate y from w(x_u - c x_v - r)²/2 + P y²/2 - H y
    if x == l.u                 # y = v:  x - c y - r
        s = w * P / (P + w * l.c^2)
        return (s, s * (l.r + l.c * H / P))
    else                        # y = u:  y - c x - r
        s = w * P / (P + w)
        return (s * l.c^2, s * l.c * (H / P - l.r))
    end
end
mean(m, msgs, x) = (P = m.prior[x]; H = 0.0; for k in m.at[x]; p, h = get(msgs, (k, x), (0.0, 0.0)); P += p; H += h; end; H / P)

"""
Evaluate the messages in `dirty`, then those that read a changed one, until no change exceeds 1e-12 (relative). Returns
the evaluations needed until the error of the queried mean, and of all means, stays below 1e-8 times the largest |mean|, the total,
and the number of different messages evaluated.
"""
function propagate!(msgs, m, dirty, query, exact)
    queue, waiting = collect(dirty), Set(dirty)
    n = length(m.prior)
    current = [mean(m, msgs, x) for x in 1:n]
    scale = maximum(abs, exact)
    wrong = Set(x for x in 1:n if abs(current[x] - exact[x]) > 1e-8scale)
    count = 0; one = Int(query in wrong); all_ = Int(!isempty(wrong))
    touched = Set{Tuple{Int,Int}}()
    while !isempty(queue)
        key = popfirst!(queue); delete!(waiting, key)
        k, x = key
        count += 1; push!(touched, key)
        old = get(msgs, key, (0.0, 0.0)); new = message(m, msgs, k, x)
        msgs[key] = new
        abs(mean(m, msgs, x) - exact[x]) > 1e-8scale ? push!(wrong, x) : delete!(wrong, x)
        query in wrong && (one = count + 1)
        isempty(wrong) || (all_ = count + 1)
        if maximum(abs.(new .- old)) > 1e-12 * max(1.0, maximum(abs.(new)))
            for j in m.at[x]
                next = (j, other(m, j, x))
                j == k || next in waiting || (push!(queue, next); push!(waiting, next))
            end
        end
        count > 10^6 && error("no convergence")
    end
    @assert isempty(wrong)
    return (; one, all = all_, total = count, touched = length(touched))
end
every(m) = [(k, x) for k in sort!(collect(keys(m.links))) for x in (m.links[k].u, m.links[k].v)]

# --- edits: each returns the variables whose rows it touches and the messages to renew --------------

ends(m, ks) = unique(x for k in ks for x in (m.links[k].u, m.links[k].v))
"Messages that read something new: those along the links `ks`, and those leaving their ends."
renew(m, xs) = unique((k, other(m, k, x)) for x in xs for k in m.at[x])

function add_link!(m, k, l)
    m.links[k] = l; push!(m.at[l.u], k); push!(m.at[l.v], k)
    return [l.u, l.v]
end
function remove_link!(m, k)
    l = pop!(m.links, k)
    filter!(!=(k), m.at[l.u]); filter!(!=(k), m.at[l.v])
    return [l.u, l.v]
end

grid_pairs(k) = vcat([((j - 1)k + i, (j - 1)k + i + 1) for i in 1:k-1 for j in 1:k], [((j - 1)k + i, j * k + i) for i in 1:k for j in 1:k-1])
tree_pairs(n) = [(i ÷ 2, i) for i in 2:n]
function model(n, pairs, prior, rng)
    m = Model([prior * (0.5 + rand(rng)) for _ in 1:n], Dict{Int,Link}(), [Int[] for _ in 1:n], Dict(:all => 1.0, :few => 1.0))
    few = Set(round.(Int, range(1, length(pairs); length = 4)))
    for (e, (u, v)) in enumerate(pairs)
        add_link!(m, e, Link(u, v, 0.8 + 0.4rand(rng), randn(rng), e in few ? :few : :all))
    end
    return m
end

function study(what, n, pairs, prior; centre, corners)
    m = model(n, pairs, prior, Xoshiro(43))
    first_, K = rebuild(m)
    goals = (q -> min(TARGET, q), q -> min(TARGET, (1 + q) / 2))
    Cs = [first_, deepcopy(first_)]
    @printf("\n%s: %d variables, %d links; q = %.4f, spectral radius of the row matrix %.4f\n", what, n, length(m.links),
        maximum(first_.q), maximum(abs, eigvals(K)))
    msgs = Messages()
    propagate!(msgs, m, every(m), 1, dense(m))
    @printf("  %-28s %4s %4s | %-22s | %-22s | %-25s | %-13s\n", "", "", "", "repair, q kept", "repair, 1 - q halved", "warm", "fresh")
    @printf("  %-28s %4s %4s | %5s %6s %9s | %5s %6s %9s | %6s %6s %11s | %6s %6s\n", "edit", "rows", "bad", "eval.", "unread", "q",
        "eval.", "unread", "q", "one", "all", "touched", "one", "all")
    base = length(m.links)
    leaf = Link(n + 1, centre, 1.1, 0.5, :all)
    far = Link(corners..., 1.0, 2.0, :all)
    set!(key, value) = (m.w[key] = value; ends(m, [e for (e, l) in m.links if l.weight === key]))
    # w|c| d_u = wc² d_v uses up exactly the leaf link's share at v, and leaves u its prior as slack
    grow!() = (push!(m.prior, prior); push!(m.at, Int[]);
        foreach(C -> (push!(C.d, leaf.c * C.d[centre]); push!(C.q, 0.0)), Cs); add_link!(m, base + 1, leaf))
    shrink!() = (remove_link!(m, base + 1); pop!(m.prior); pop!(m.at); foreach(C -> (pop!(C.d); pop!(C.q)), Cs); [centre])
    edits = (("append a leaf", grow!, n + 1), ("close a long loop", () -> add_link!(m, base + 2, far), first(corners)),
        ("weight of 4 links, 1 to 3", () -> set!(:few, 3.0), 1), ("weight of the others, 1 to 2", () -> set!(:all, 2.0), 1),
        ("  back to 1", () -> set!(:all, 1.0), 1), ("  back to 1", () -> set!(:few, 1.0), 1),
        ("  open the loop", () -> remove_link!(m, base + 2), first(corners)), ("  remove the leaf", shrink!, centre))
    for (name, edit!, query) in edits
        xs = edit!()
        filter!(((key, _),) -> haskey(m.links, key[1]), msgs)
        now = length(m.prior)
        bad = count(x -> ratio(m, Cs[1].d, x) > TARGET, xs)
        cells = map(eachindex(Cs)) do i
            r = repair!(Cs[i], m, xs; goal = goals[i](maximum(Cs[i].q)), most = 10now)
            r === nothing && (Cs[i] = first(rebuild(m)))
            C = Cs[i]
            # the rows not read against a full rebuild of all rows, and the certificate itself
            @assert C.q == [ratio(m, C.d, x) for x in 1:now]
            @assert maximum(C.q) <= TARGET && all(>(0), C.d)
            r === nothing ? @sprintf("%5s %6s %9.6f", "solve", "–", maximum(C.q)) : @sprintf("%5d %6d %9.6f", r.evaluated, now - r.rows, maximum(C.q))
        end
        exact = dense(m)
        warm = propagate!(msgs, m, renew(m, xs), query, exact)
        fresh = propagate!(Messages(), m, every(m), query, exact)
        @printf("  %-28s %4d %4d | %s | %s | %6d %6d %5d/%5d | %6d %6d\n", name, length(xs), bad, cells..., warm.one, warm.all,
            warm.touched, 2length(m.links), fresh.one, fresh.all)
    end
end

"An edit can break a certificate that still exists, and deletion is an edit like the others."
function pitfalls()
    println("\ndeleting a link removes its share of Λ as well as its coupling")
    # x1 is held by x2's strong link with a small c on its side: share w, coupling wc
    m = Model([0.1, 0.1, 0.1], Dict{Int,Link}(), [Int[] for _ in 1:3], Dict(:a => 1.0, :b => 1.0))
    add_link!(m, 1, Link(1, 2, 0.1, 0.0, :a)); add_link!(m, 2, Link(3, 1, 1.0, 0.0, :b))
    d = [1.0, 1.0, 1.5]
    before = [ratio(m, d, x) for x in 1:3]
    remove_link!(m, 1)
    after = [ratio(m, d, x) for x in 1:3]
    println("  rows before ", round.(before; digits = 3), ", after ", round.(after; digits = 3))
    @assert maximum(before) < 1 < maximum(after)
    C, _ = rebuild(m)
    println("  another d works: q = ", round(maximum(C.q); digits = 3))
end

let k = SMOKE ? 4 : 14, n = SMOKE ? 15 : 255
    middle = (k ÷ 2) * k + k ÷ 2 + 1
    study("grid, weak priors", k^2, grid_pairs(k), 0.1; centre = middle, corners = (1, k^2))
    study("grid, strong priors", k^2, grid_pairs(k), 3.0; centre = middle, corners = (1, k^2))
    study("binary tree, weak priors", n, tree_pairs(n), 0.1; centre = (n + 1) ÷ 2, corners = ((n + 1) ÷ 2 + 1, n))
end
pitfalls()
