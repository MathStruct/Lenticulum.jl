# S7: how often does `structure_search` find the best structure, and with how many fits? Linear regressions with correlated columns, where all
# subsets can be enumerated. Numbers in `lib/MyceliumLearning.jl/src/structure_search.md`.
#   julia --project=bench bench/structure_search.jl
using MyceliumLearning, LinearAlgebra, Printf, Random, Statistics
const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const TRIALS, P, N = SMOKE ? (3, 4, 20) : (500, 10, 60)

function fit(X, y, s)
    w = isempty(s) ? zeros(0) : X[:, s] \ y
    r = y - X[:, s] * w
    return (set = s, w = w, r = r), dot(r, r) / 2 + length(s) * log(length(y)) / 2          # noise variance 1
end
key(m) = m isa AbstractVector ? m : m.set
subsets = [[i for i in 1:P if b >> (i - 1) & 1 == 1] for b in 0:(2^P - 1)]
# the change of the score, without a fit: of an added column with the others held (an upper bound), and of a removed one with the others refitted (exact)
function quick(X)
    price = log(size(X, 1)) / 2
    return function (m, name, s)
        x = X[:, name[2]]
        name[1] === :add && return price - abs2(dot(x, m.r)) / sum(abs2, x) / 2
        rest = X[:, s]; own = isempty(s) ? x : x - rest * (rest \ x)
        return (abs2(m.w[findfirst(==(name[2]), m.set)]) * sum(abs2, own)) / 2 - price
    end
end

for mix in (0.0, 1.0)
    data = map(1:TRIALS) do t
        rng = Xoshiro(t); X = randn(rng, N, P) * (I + mix .* randn(rng, P, P) ./ sqrt(P) .* 3)
        X ./= sqrt.(mean(abs2, X; dims = 1))
        X, X * (randn(rng, P) .* (rand(rng, P) .< 0.4)) .+ randn(rng, N)
    end
    best = [minimum(fit(X, y, s)[2] for s in subsets) for (X, y) in data]
    println(mix == 0 ? "independent columns" : "correlated columns", ", $TRIALS problems, $(2^P) structures each")
    for (name, moves, kw) in (("greedy, additions only", (; remove = false), (;)), ("greedy", (;), (;)), ("greedy, screened to 3", (;), (; screen = quick, keep = 3)),
                              ("greedy with swaps", (; swap = true), (;)), ("beam 3", (;), (; beam = 3)), ("beam 3, patience 1", (;), (; beam = 3, patience = 1)),
                              ("beam 3 with swaps", (; swap = true), (; beam = 3)))
        out = map(zip(data, best)) do ((X, y), b)
            k = haskey(kw, :screen) ? merge(kw, (; screen = kw.screen(X))) : kw
            r = structure_search(m -> subset_moves(m.set, 1:P; moves...), s -> fit(X, y, s), Int[]; key, repeat_fits = false, k...)
            (r.score <= b + 1e-8, r.score - b, r.fits)
        end
        @printf("  %-24s best found %5.1f %%   mean gap %.3f nats   fits %.0f\n", name, 100 * mean(first.(out)), mean(getindex.(out, 2)), mean(last.(out)))
    end
end
