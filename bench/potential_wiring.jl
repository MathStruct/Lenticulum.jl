# G12: does a quadratic game with one scalar action per player keep a weighted potential under edits?
#
# An interaction on players i, j adds a_ij x_i x_j to the cost of i and a_ji x_i x_j to that of j. A
# weighted potential needs constants w > 0 with a_ij / w_i = a_ji / w_j, so w_i / w_j = a_ij / a_ji. Parallel
# interactions are summed first. Weights are propagated along a spanning forest that is kept under
# edits. All arithmetic is exact.
#
# 1. The triangle with ratios 2, 3, 1/6: the last changed to 1/5, removed, restored.
# 2. Parallel contributions: sums that repair and sums that break the property.
# 3. Random edit sequences: the verdict against the rank of the dense linear system for w after every
#    edit; a kept w against the dense symmetry condition; a returned cycle against its product.
# 4. Edges visited by the kept forest against a rebuild after every edit.
# A disagreement stops the script.
#   julia bench/potential_wiring.jl        (standard library only; LENTICULUM_SMOKE=true: fewer edits)
using Random: Xoshiro

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const Q = Rational{BigInt}

mutable struct Wiring
    a::Matrix{Q}                      # summed cross derivatives, a[i, j] = ∂²J_i/∂x_i∂x_j
    w::Vector{Q}                      # weights, normalised per tree of the forest
    tree::Set{Tuple{Int,Int}}         # forest edges, i < j
    bad::Set{Tuple{Int,Int}}          # edges whose ratio contradicts w, or that admit no ratio
    visited::Int
end
Wiring(n) = Wiring(zeros(Q, n, n), ones(Q, n), Set{Tuple{Int,Int}}(), Set{Tuple{Int,Int}}(), 0)

key(i, j) = minmax(i, j)
coupled(a, i, j) = a[i, j] != 0 || a[j, i] != 0
admissible(a, i, j) = a[i, j] * a[j, i] > 0
agrees(g, i, j) = admissible(g.a, i, j) && g.a[i, j] * g.w[j] == g.a[j, i] * g.w[i]
intree(g, i) = [j for j in axes(g.a, 1) if j != i && key(i, j) in g.tree]

"The players reached from `i` in the forest, with the player each was reached from."
function reach(g, i)
    from = Dict(i => 0)
    queue = [i]
    while !isempty(queue)
        u = popfirst!(queue)
        for v in intree(g, u)
            g.visited += 1
            haskey(from, v) || (from[v] = u; push!(queue, v))
        end
    end
    return from
end

"Put the edge into the forest if it joins two trees; otherwise compare its ratio with the weights."
function insert_edge!(g, i, j)
    g.visited += 1
    admissible(g.a, i, j) || (push!(g.bad, key(i, j)); return)
    side = reach(g, j)
    if haskey(side, i)
        agrees(g, i, j) || push!(g.bad, key(i, j))
    else
        scale = g.w[i] * g.a[j, i] / (g.a[i, j] * g.w[j])
        for v in keys(side)
            g.w[v] *= scale
        end
        push!(g.tree, key(i, j))
    end
    return
end

"Add an interaction: `aij` to the cost of `i`, `aji` to that of `j`. Its negative removes it."
function add!(g, i, j, aij, aji)
    was_tree = key(i, j) in g.tree
    delete!(g.tree, key(i, j)); delete!(g.bad, key(i, j))
    g.a[i, j] += aij; g.a[j, i] += aji
    if was_tree
        # the tree fell apart: edges between its two sides, and those that disagreed, are tried again
        left, right = keys(reach(g, i)), keys(reach(g, j))
        for u in left, v in right
            (u, v) != (i, j) && coupled(g.a, u, v) || continue
            delete!(g.bad, key(u, v))
            insert_edge!(g, u, v)
        end
    end
    coupled(g.a, i, j) && insert_edge!(g, i, j)
    return g
end

function rebuild(a)
    g = Wiring(size(a, 1))
    g.a .= a
    for i in axes(a, 1), j in i+1:size(a, 1)
        coupled(a, i, j) && insert_edge!(g, i, j)
    end
    return g
end

"A cycle whose product of ratios is not 1, or a pair of players without a positive ratio; `nothing` if consistent."
function obstruction(g)
    isempty(g.bad) && return nothing
    i, j = minimum(g.bad)
    admissible(g.a, i, j) || return [i, j]
    visited = g.visited
    from = reach(g, i)
    g.visited = visited           # item 4 counts the edits, not this query
    path = [j]
    while last(path) != i
        push!(path, from[last(path)])
    end
    return reverse(path)          # i, …, j; the bad edge closes it
end
cycle_product(a, c) = prod(a[c[k], c[mod1(k + 1, end)]] // a[c[mod1(k + 1, end)], c[k]] for k in eachindex(c))

"Rank over the rationals."
function exact_rank(M)
    M = copy(M); r = 0
    for col in axes(M, 2)
        p = findfirst(k -> M[k, col] != 0, r+1:size(M, 1))
        p === nothing && continue
        r += 1
        M[[r, r + p - 1], :] = M[[r + p - 1, r], :]
        for k in r+1:size(M, 1)
            M[k, :] -= M[k, col] / M[r, col] * M[r, :]
        end
        r == size(M, 1) && break
    end
    return r
end

"""
Dense verdict, without the forest: a positive ratio on every coupled pair, and as many independent
solutions of `a_ij w_j = a_ji w_i` as components (a component has at most one, and with positive ratios
it has one sign).
"""
function dense(a)
    n = size(a, 1)
    pairs = [(i, j) for i in 1:n for j in i+1:n if coupled(a, i, j)]
    all(p -> admissible(a, p...), pairs) || return false
    isempty(pairs) && return true
    M = zeros(Q, length(pairs), n)
    incidence = zeros(Q, length(pairs), n)
    for (k, (i, j)) in enumerate(pairs)
        M[k, j], M[k, i] = a[i, j], -a[j, i]
        incidence[k, i], incidence[k, j] = 1, -1
    end
    return exact_rank(M) == exact_rank(incidence)
end

"The verdict of `g`, checked with its own certificate and against the dense one."
function check(g)
    ok = isempty(g.bad)
    n = length(g.w)
    @assert all(>(0), g.w)
    if ok
        @assert all(g.a[i, j] / g.w[i] == g.a[j, i] / g.w[j] for i in 1:n, j in 1:n if i != j)
    else
        c = obstruction(g)
        @assert length(c) == 2 ? !admissible(g.a, c...) : cycle_product(g.a, c) != 1
    end
    @assert ok == dense(g.a)
    return ok
end

report(what, g) = println("  ", rpad(what, 34), check(g) ? "potential, w = $(join(g.w .// g.w[1], ", "))" :
    "none, obstruction $(obstruction(g))" * (length(obstruction(g)) > 2 ? ", product $(cycle_product(g.a, obstruction(g)))" : ""))

function edits(rng, n, steps)
    g = Wiring(n)
    placed = Tuple{Int,Int,Q,Q}[]
    counts = zeros(Int, 3)          # edits, consistent, visited by rebuilds
    for _ in 1:steps
        if !isempty(placed) && rand(rng) < 0.5
            i, j, x, y = popat!(placed, rand(rng, eachindex(placed)))
            add!(g, i, j, -x, -y)
        else
            i = rand(rng, 1:n); j = rand(rng, setdiff(1:n, i))
            # ratios of a hidden weight vector 1, 2, 4, …, disturbed now and then; signs vary too
            s = rand(rng, (-1, 1, 2))
            x, y = Q(s) * 2^(i - 1), Q(s) * 2^(j - 1)
            rand(rng) < 0.15 && (x *= rand(rng, (3, -1, 1 // 2)))
            push!(placed, (i, j, x, y))
            add!(g, i, j, x, y)
        end
        fresh = rebuild(g.a)
        @assert isempty(fresh.bad) == isempty(g.bad)
        counts .+= (1, check(g), fresh.visited)
    end
    return counts, g.visited
end

function main()
    println("triangle, ratios w1/w2 = 2, w2/w3 = 3, w3/w1 = 1/6")
    g = Wiring(3)
    add!(g, 1, 2, 2, 1); add!(g, 2, 3, 3, 1); add!(g, 3, 1, 1, 6)
    report("as wired", g); @assert check(g)
    add!(g, 3, 1, 0, -1)
    report("last ratio 1/5", g); @assert !check(g)
    add!(g, 3, 1, -1, -5)
    report("last removed", g); @assert check(g)
    add!(g, 3, 1, 1, 6)
    report("last restored", g); @assert check(g)
    add!(g, 1, 2, 1, 0)
    report("first ratio 3 (a forest edge)", g); @assert !check(g)

    println("parallel interactions on one pair")
    for (what, terms) in (("(2, 1) and (1, 2)", ((2, 1), (1, 2))), ("(2, 1) and (-1, -1)", ((2, 1), (-1, -1))),
            ("(2, 1) and (-2, -1)", ((2, 1), (-2, -1))), ("(1, 1) and (-2, 1)", ((1, 1), (-2, 1))))
        h = Wiring(2)
        foreach(t -> add!(h, 1, 2, t...), terms)
        report(what, h)
    end

    println("random edits, half of them removals: verdicts agree with the dense one after every edit")
    for n in (3, 5, 8)
        total, visited = zeros(Int, 3), 0
        for seed in 1:(SMOKE ? 5 : 100)
            c, v = edits(Xoshiro(seed), n, 60)
            total .+= c; visited += v
        end
        println("  ", n, " players: ", total[1], " edits, ", total[2], " with a potential; edges visited ",
            visited, " kept, ", total[3], " rebuilt")
        @assert 0 < total[2] < total[1]
    end
    return nothing
end

main()
