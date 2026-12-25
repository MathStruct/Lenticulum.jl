# S7, S2: `structure_search`. Oracles: enumeration of all subsets of a linear regression, a greedy search written out, and the same
# regression as a graph with its own free energy.
using Test, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, LuxCore, Random

# BIC/2 of the least-squares fit on the columns `s`, known noise
function ss_fit(X, y, s, σ²)
    w = isempty(s) ? zeros(0) : X[:, s] \ y
    r = y - X[:, s] * w
    return (set = s, w = w), (dot(r, r) / σ² + length(y) * log(2π * σ²) + length(s) * log(length(y))) / 2
end
ss_all(p) = [[i for i in 1:p if b >> (i - 1) & 1 == 1] for b in 0:(2^p - 1)]
ss_moves(p; kw...) = m -> subset_moves(m.set, 1:p; kw...)
ss_key(m) = m isa AbstractVector ? m : m.set                # an unfitted candidate is the set itself
function ss_problem(seed; N = 30, p = 5)
    rng = Xoshiro(seed); X = randn(rng, N, p) * (I + 0.9 .* randn(rng, p, p))         # correlated columns
    return X, X * (randn(rng, p) .* (rand(rng, p) .< 0.6)) .+ 0.8 .* randn(rng, N), 0.64
end
# the greedy search, written out: the best single change while it helps
function ss_greedy(X, y, σ²)
    p = size(X, 2); s = Int[]; F = ss_fit(X, y, s, σ²)[2]; seen = Set([s]); n = 1
    while true
        near = setdiff([sort(symdiff(s, [i])) for i in 1:p], seen); isempty(near) && return s, F, n
        Fs = [ss_fit(X, y, t, σ²)[2] for t in near]; n += length(near)
        minimum(Fs) < F || return s, F, n
        s, F = near[argmin(Fs)], minimum(Fs); push!(seen, s)
    end
end

@testset "against enumeration and a greedy search written out (random)" begin
    worse = 0
    for seed in 1:40
        X, y, σ² = ss_problem(seed); fit(s) = ss_fit(X, y, s, σ²)
        best = minimum(fit(s)[2] for s in ss_all(5))
        r = structure_search(ss_moves(5), fit, Int[]; key = ss_key)
        s, F, n = ss_greedy(X, y, σ²)
        @test r.model.set == s && r.score == F && r.fits == n
        @test fit(r.model.set)[2] == r.score && foldl((t, m) -> sort(symdiff(t, [m[2]])), r.path; init = Int[]) == s
        worse += F > best + 1e-9
        wide = structure_search(ss_moves(5), fit, Int[]; key = ss_key, beam = 32, patience = 5)     # keeps every structure it meets
        @test wide.score ≈ best && wide.score <= r.score
        once = structure_search(ss_moves(5), fit, Int[]; key = ss_key, beam = 32, patience = 5, repeat_fits = false)
        @test once.score ≈ best && once.fits == 32 && once.stopped === :no_moves                    # each structure once
        two = structure_search(ss_moves(5; swap = true), fit, Int[]; key = ss_key, beam = 2, patience = 1)
        @test best - 1e-9 <= two.score <= F + 1e-9
    end
    @test worse > 0                                          # so the wide beam had something to find
end

@testset "a graph: the score is its free energy" begin
    X, y, σ² = ss_problem(7; N = 12, p = 3)
    # each present column is a scalar weight variable with a wide prior, a channel of every datum's node
    function model(s)
        b = GraphBuilder(); ps = Pair{Symbol,Any}[]
        for j in s
            variable!(b, Symbol(:w, j), 1); factor!(b, Symbol(:p, j), GaussianPrior(:w, 0.0, 4.0)); connect!(b, Symbol(:p, j), :w, Symbol(:w, j)); push!(ps, Symbol(:p, j) => (;))
        end
        for i in 1:12
            v, d, f = Symbol(:y, i), Symbol(:d, i), Symbol(:f, i); variable!(b, v, 1)
            factor!(b, d, DataFactor(:y, [y[i]])); connect!(b, d, :y, v; direction = Emitting()); push!(ps, d => (;))
        end
        isempty(s) || (variable!(b, :w, length(s)); factor!(b, :join, LinearConstraintFactor((; w = length(s), (Symbol(:w, j) => 1 for j in s)...), length(s); noise = 1e-9)); connect!(b, :join, :w, :w);
                       foreach(j -> connect!(b, :join, Symbol(:w, j), Symbol(:w, j)), s);
                       push!(ps, :join => (A = (; w = Matrix(1.0I, length(s), length(s)), (Symbol(:w, j) => -Matrix(1.0I, length(s), length(s))[:, k:k] for (k, j) in enumerate(s))...), c = zeros(length(s)))))
        for i in 1:12
            f = Symbol(:f, i)
            factor!(b, f, LinearConstraintFactor(isempty(s) ? (; y = 1) : (; y = 1, w = length(s)), 1; noise = σ²)); connect!(b, f, :y, Symbol(:y, i))
            isempty(s) || connect!(b, f, :w, :w)
            push!(ps, f => (A = isempty(s) ? (; y = [1.0;;]) : (; y = [1.0;;], w = -X[i:i, s]), c = [0.0]))
        end
        return (set = s, g = build(b), ps = (; ps...))
    end
    function fit(m)
        _, _, st, s = infer!(m.g, isempty(m.set) ? flooding_schedule(m.g) : tree_schedule(m.g), m.ps, map(_ -> (;), m.ps))
        return m, first(scalar_free_energy(s, m.g, m.ps, st))
    end
    evidence(s) = (C = σ² * I + 4 .* X[:, s] * X[:, s]'; (dot(y, C \ y) + logdet(2π .* C)) / 2)       # −log p(y | s)
    r = structure_search(m -> [n => (() -> model(t)) for (n, t) in subset_moves(m.set, 1:3)], fit, model(Int[]); key = m -> m.set, beam = 8, patience = 3)
    @test r.score ≈ minimum(evidence, ss_all(3)) rtol = 1e-6
    @test r.model.set == argmin(evidence, ss_all(3))
end

@testset "screening, refits and stopping" begin
    X, y, σ² = ss_problem(3); fit(s) = ss_fit(X, y, s, σ²); calls = Ref(0); counted(s) = (calls[] += 1; fit(s))
    full = structure_search(ss_moves(5), fit, Int[]; key = ss_key)
    exact = structure_search(ss_moves(5), counted, Int[]; key = ss_key, screen = (m, name, s) -> fit(s)[2], keep = 1)
    @test exact.score == full.score && exact.path == full.path && exact.fits == calls[] == 1 + length(exact.rounds) < full.fits
    @test structure_search(ss_moves(5), fit, Int[]; key = ss_key, screen = (m, name, s) -> NaN, keep = 2).rounds[1].fitted == 2
    @test structure_search(ss_moves(5), fit, Int[]; key = ss_key, maxrounds = 1).stopped === :maxrounds
    few = structure_search(ss_moves(5), counted, Int[]; key = ss_key, maxfits = 4)
    @test few.fits == 4 && few.stopped in (:maxfits, :no_improvement)
    @test structure_search(m -> Pair[], fit, Int[]; key = ss_key).stopped === :no_moves

    # a fit with two valleys: every start of the search lands in the bad one, a refit does not
    valley((k, x)) = (k, x), (x > 0 ? 1.0 : 0.0) - k
    steps((k, x)) = k < 2 ? [:up => (k + 1, 1.0)] : Pair[]
    @test structure_search(steps, valley, (0, 1.0); key = first).score == -1
    r = structure_search(steps, valley, (0, 1.0); key = first, refit = ((k, x),) -> [(k, 2.0), (k, -1.0), (k + 5, -1.0)])
    @test r.score == -2 && r.model == (2, -1.0) && r.fits == 6 && r.path == [:up, :up]              # another structure is not a refit

    # NaN never wins; patience crosses one bad round
    ladder(k) = [:up => k + 1, :nan => -1]; F = Dict(0 => 0.0, 1 => 1.0, 2 => -3.0, 3 => 5.0, 4 => 6.0, -1 => NaN)
    @test structure_search(ladder, k -> (k, F[k]), 0).score == 0
    r = structure_search(ladder, k -> (k, F[k]), 0; patience = 1)
    @test r.score == -3 && r.path == [:up, :up] && r.stopped === :no_improvement && [q.best for q in r.rounds] == [0, -3, -3, -3]
    # several warm starts of one structure: the best counts, whatever the order, and NaN does not replace it
    for xs in ([3.0, 1.0, 2.0, NaN], [NaN, 2.0, 1.0], [1.0, 3.0])
        r = structure_search(((k, x),) -> k == 0 ? [Symbol(:s, i) => (1, v) for (i, v) in enumerate(xs)] : Pair[], ((k, x),) -> ((k, x), k == 0 ? 9.0 : x), (0, 0.0); key = first)
        @test r.model == (1, 1.0) && length(r.rounds[1].kept) == 1
    end
    # a fit that falls back to a structure already expanded is no new one
    r = structure_search(k -> [:up => k + 1], k -> (min(k, 1), k == 0 ? 0.0 : k == 1 ? -1.0 : -2.0), 0)
    @test r.model == 1 && r.score == -1 && isempty(r.rounds[2].kept) && r.stopped === :no_improvement
    seen = []; structure_search(ladder, k -> (k, F[k]), 0; map = (f, v) -> (push!(seen, length(v)); map(f, v)))
    @test first(seen) == 2
    @test_throws ArgumentError structure_search(ladder, k -> (k, F[k]), 0; beam = 0)
end

@testset "moves on sets" begin
    m = Dict(subset_moves([:c, :a, :z], [:a, :b, :c, :d]; swap = true))
    @test m == Dict((:add, :b) => [:a, :b, :c, :z], (:add, :d) => [:a, :c, :d, :z], (:remove, :a) => [:c, :z], (:remove, :c) => [:a, :z],
                    (:swap, :a, :b) => [:b, :c, :z], (:swap, :a, :d) => [:c, :d, :z], (:swap, :c, :b) => [:a, :b, :z], (:swap, :c, :d) => [:a, :d, :z])
    @test first.(subset_moves([2], [2, 1]; add = false)) == [(:remove, 2)] && isempty(subset_moves([1], [1]; remove = false))
end

@testset "refits in every round undo poor local optima (S9)" begin
    better = 0
    for seed in 1:12
        rng = Xoshiro(seed); p, n = 6, 40; X = randn(rng, n, p); y = X[:, 1:3] * (1 .+ rand(rng, 3)) .+ randn(rng, n)
        trap = Dict(s => rand(rng) < 0.6 ? 30rand(rng) : 0.0 for s in ss_all(p))          # what the first start of each structure loses
        clean(m) = ss_fit(X, y, m.set, 1.0)
        stuck(m) = ((f, s) = ss_fit(X, y, m.set, 1.0); m.again ? ((; f..., again = true), s) : ((; f..., again = false), s + trap[m.set]))
        moves(m) = [n => (set = s, again = false) for (n, s) in subset_moves(m.set, 1:p)]
        refit(m) = [(set = m.set, again = false), (set = m.set, again = true)]
        run(fit; kw...) = structure_search(moves, fit, (set = Int[], again = true); key = m -> m.set, beam = 2, kw...)
        late, each = run(stuck; refit), run(stuck; refit, refit_rounds = true)
        # the best kept score of a round is the true score of a structure, never a trapped one
        @test all(r -> all(k -> any(s -> isapprox(k.second, ss_fit(X, y, s, 1.0)[2]; atol = 1e-9), ss_all(p)), r.kept), each.rounds)
        @test each.score ≈ ss_fit(X, y, each.model.set, 1.0)[2]
        @test each.fits == 1 + sum(r -> r.fitted, each.rounds)
        @test issorted([k.second for k in each.rounds[1].kept])
        better += (each.score < late.score - 1e-9) - (each.score > late.score + 1e-9)
        # without traps the option changes nothing but the number of fits
        a, b = run(m -> clean(m)), run(m -> clean(m); refit = m -> [m], refit_rounds = true)
        @test a.score == b.score && a.path == b.path && b.fits > a.fits
    end
    @test better > 0                                      # 4 more problems won than lost, of 12
    lim = structure_search(m -> [1 => (set = [1],)], m -> (m, float(-length(m.set))), (set = Int[],); key = m -> m.set, refit = m -> fill(m, 10), refit_rounds = true, maxfits = 5)
    @test lim.fits == 5
    @test_throws ArgumentError structure_search(m -> [], m -> (m, 0.0), 1; refit_rounds = true)
end
