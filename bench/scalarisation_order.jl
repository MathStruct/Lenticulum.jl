# G14: a scalarisation before or after an expectation, on a three-stage tree, in exact fractions.
#
# Stage 1 picks an action, stage 2 its outcome, stage 3 refines each outcome into two equiprobable
# leaves: copies of the outcome's cost c, or c - δ and c + δ. Costs are minimised.
#
# 1. The tree of the backlog row: A costs 0 or 2 fairly, B costs 1.2. σ applied at the leaves, between
#    the stages, and at the root; values, Jensen gaps and the preferred action.
# 2. The pair (mean, second moment) as the message, with the two chance stages grouped both ways.
# 3. How often the preferred action reverses over a grid of fair lotteries against sure costs, and the
#    sufficient condition of RQ-015 (errors below half the action gap).
# A statement that the note calls proved is asserted here.
#   julia bench/scalarisation_order.jl     (standard library only; LENTICULUM_SMOKE=true: a smaller grid)
using Printf: @printf

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const Q = Rational{Int}

"A lottery is a vector of (probability, value); values are numbers, messages or lotteries."
expect(f, lottery) = sum(p * f(v) for (p, v) in lottery)
expect(lottery) = expect(identity, lottery)
sure(c) = [(1 // 1, c)]
fair(a, b) = [(1 // 2, a), (1 // 2, b)]
refine(lottery, δ) = [(p, fair(c - δ, c + δ)) for (p, c) in lottery]
"The two chance stages grouped first: one lottery over the leaves."
flatten(tree) = [(p * q, c) for (p, inner) in tree for (q, c) in inner]

leaves(σ, tree) = expect(inner -> expect(σ, inner), tree)
between(σ, tree) = expect(inner -> σ(expect(inner)), tree)
root(σ, tree) = σ(expect(expect, tree))

"The preferred action; `:tie` when the costs agree."
prefer(a, b) = a == b ? :tie : a < b ? :A : :B

function main()
    square(z) = z^2
    A, B = fair(0 // 1, 2 // 1), sure(6 // 5)
    for (δ, what) in ((0 // 1, "copies"), (1 // 2, "a spread of 1/2"))
        a, b = refine(A, δ), refine(B, δ)
        println("refinement: ", what)
        for (name, σ) in (("identity", identity), ("square", square))
            direct = [expect(σ, flatten(t)) for t in (a, b)]
            for (place, value) in (("leaves", leaves), ("between", between), ("root", root))
                v = [value(σ, t) for t in (a, b)]
                gap = direct - v
                @printf("  %-9s σ at %-8s A %-6s B %-7s gaps %-6s %-6s prefers %s\n", name, place,
                    string.(v)..., string.(gap)..., prefer(v...))
                @assert all(>=(0), gap)                       # Jensen, σ convex
                name == "identity" && @assert all(==(0), gap)
                place == "leaves" && @assert all(==(0), gap)  # σ at the leaves: grouping is irrelevant
            end
            # σ = z²: the gap at the root is the variance, and it splits by the law of total variance
            if name == "square"
                for t in (a, b)
                    m = expect(expect, t)
                    within = leaves(σ, t) - between(σ, t)
                    across = between(σ, t) - root(σ, t)
                    @assert within + across == expect(z -> (z - m)^2, flatten(t))
                    @assert within == δ^2
                end
            end
        end
        # the message (mean, second moment): both groupings give the leaves' values
        for t in (a, b)
            nested = expect(inner -> expect(c -> [c, c^2], inner), t)
            grouped = expect(c -> [c, c^2], flatten(t))
            @assert nested == grouped == [expect(expect, t), leaves(square, t)]
        end
    end
    @assert root(square, refine(A, 0 // 1)) == 1 && leaves(square, refine(A, 0 // 1)) == 2

    # fair lotteries {a, b} against a sure cost c
    n = SMOKE ? 2 : 4
    grid = Q[k // 5 for k in 0:5n]
    total = reversals = ties = covered = covered_reversed = 0
    for i in eachindex(grid), j in i+1:length(grid), c in grid
        a, b = grid[i], grid[j]
        early = ((a + b) // 2)^2                 # σ of the mean
        late = (a^2 + b^2) // 2                  # the mean of σ
        s = c^2
        total += 1
        if early == s || late == s
            ties += 1
            continue
        end
        reversed = prefer(early, s) != prefer(late, s)
        reversals += reversed
        # condition: every action's error is below half the gap of the true values
        if late - early < abs(late - s) / 2
            covered += 1
            covered_reversed += reversed
        end
    end
    println("fair lotteries against a sure cost, costs 0, 1/5, …, ", n, ", σ = z²: ", total, " problems, ", ties, " with a tie")
    println("  preferred action reversed in ", reversals, "; condition holds in ", covered, ", reversed there in ", covered_reversed)
    @assert covered_reversed == 0 && reversals > 0
    return nothing
end

main()
