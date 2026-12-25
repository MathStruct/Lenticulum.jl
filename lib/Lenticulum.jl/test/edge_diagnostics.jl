# S5: `edge_diagnostics`. Oracle: densities written out here: per datum the gain of an edge is a log-likelihood ratio, the usage a posterior mass.
using Test, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, LuxCore, Random

mean(v) = sum(v) / length(v)

# x = c + s + ε, s from a switch (rare: a large offset in few data); y = a₁ x₁ + a₂ x₂ + noise is a plain relation
function dg_graph(X, Y, Q, Qs, R; clustered = true, weight = 1.0)
    n = size(X, 2); b = GraphBuilder()
    for i in 1:n
        r(s) = replica_name(s, i)
        foreach(v -> variable!(b, r(v), 2), clustered ? (:x, :y, :u) : (:x, :y))
        variable!(b, r(:k), 2)
        factor!(b, r(:dx), DataFactor(:x, X[:, i])); connect!(b, r(:dx), :x, r(:x); direction = Emitting())
        factor!(b, r(:dy), DataFactor(:y, Y[:, i])); connect!(b, r(:dy), :y, r(:y); direction = Emitting())
        # without a cluster the switch reads x itself: then u is integrated out by hand
        factor!(b, r(:sw), SwitchingConstraintFactor((u = 2,), 2, 2; noise = clustered ? Qs : Q + Qs); params = :sw, freeze = (:A,))
        connect!(b, r(:sw), :u, r(clustered ? :u : :x)); connect!(b, r(:sw), :k, r(:k))
        clustered && (factor!(b, r(:sum), LinearConstraintFactor((x = 2, u = 2), 2; noise = Q); params = :sum, freeze = (:A,));
        connect!(b, r(:sum), :x, r(:x)); connect!(b, r(:sum), :u, r(:u)))
        factor!(b, r(:reg), GaussianFactor(2 => 2; noise = R); params = :reg); connect!(b, r(:reg), :x, r(:x)); connect!(b, r(:reg), :y, r(:y))
    end
    g = build(b)
    return clustered ? cluster(as_plate(g, :pts, n; weight), :pts, :c, [:sw, :sum]; params = :mix) : as_plate(g, :pts, n; weight)
end
function dg_params(g, p, clustered)
    I2 = Matrix(1.0I, 2, 2)
    mix = (sw = (A = (u = I2,), b = clustered ? p.b : p.b .+ p.c, logw = p.logw), sum = (A = (x = I2, u = -I2), c = p.c))
    return merge(NamedTuple(k => NamedTuple() for k in Mycelium.parameter_keys(g)), (reg = (A = p.A, b = p.d),), clustered ? (mix = mix,) : (sw = mix.sw,))
end
dg_logN(r, C) = -dot(r, C \ r) / 2 - logdet(Symmetric(C)) / 2 - length(r) * log(2π) / 2

@testset "value, usage and gain are the densities' (random)" begin
    for seed in 1:3, clustered in (true, false), weight in (1.0, 2.5)
        rng = Xoshiro(seed); n = 30; psd(s) = (L = randn(rng, 2, 2); s .* (L * L' + I))
        Q, Qs, R = psd(0.2), psd(0.1), psd(0.3)
        p = (b = [zeros(2) 3 .* randn(rng, 2)], logw = randn(rng, 2), c = randn(rng, 2), A = [1.0 0.3; -0.4 0.8], d = randn(rng, 2))
        X = 2 .* randn(rng, 2, n); Y = p.A * X .+ p.d .+ randn(rng, 2, n)
        g = dg_graph(X, Y, Q, Qs, R; clustered, weight); ps = dg_params(g, p, clustered)
        at(path...) = clustered ? (:mix, path...) : path
        edges = [:rare => EdgeCandidate(at(:sw, :logw) => w -> [w[1], -Inf]; nparameters = 3, switch = clustered ? (:c, :k) : :k, states = 2),
                 :a2 => EdgeCandidate((:reg, :A) => A -> [A[:, 1] zeros(2)]; nparameters = 2)]
        rare, a2 = edge_diagnostics(g, ps, NamedTuple(), edges; schedule = plate_schedule(g), sweeps = 3)
        lw = p.logw .- log(sum(exp, p.logw)); C = Q + Qs
        l = [lw[k] + dg_logN(X[:, i] .- p.b[:, k] .- p.c, C) for k in 1:2, i in 1:n]
        lse(a, b) = max(a, b) + log1p(exp(-abs(a - b)))
        full = [lse(l[1, i], l[2, i]) for i in 1:n]
        v = full .- (l[1, :] .- lw[1]); q = exp.(l[2, :] .- full)
        @test rare.values ≈ v rtol = 1e-8
        @test rare.used ≈ q atol = 1e-9
        @test rare.usage ≈ mean(q) && rare.gain_when_used ≈ sum(q .* v) / sum(q)
        @test rare.value ≈ weight * sum(v) && rare.cost ≈ 1.5log(weight * n) && rare.net ≈ rare.value - rare.cost
        va = [dg_logN(Y[:, i] .- p.A * X[:, i] .- p.d, R) - dg_logN(Y[:, i] .- p.A[:, 1] .* X[1, i] .- p.d, R) for i in 1:n]
        @test a2.values ≈ va rtol = 1e-8
        @test a2.usage == mean(va .> 0) && a2.gain_when_used ≈ mean(va[va .> 0]) && a2.name === :a2
    end
end

@testset "a rare large edge against a common useless one; stability" begin
    rng = Xoshiro(5); n = 200; I2 = Matrix(1.0I, 2, 2)
    rarely = 1:6                                            # 3 % of the data are far off
    X = 0.5 .* randn(rng, 2, n); X[:, rarely] .+= [6.0, 0.0]
    Y = X .* [1.0, 1.0] .+ 0.5 .* randn(rng, 2, n)
    p = (b = [0.0 6.0; 0 0], logw = log.([0.97, 0.03]), c = zeros(2), A = [1.0 0.0; 0.02 1.0], d = zeros(2))
    g = dg_graph(X, Y, 0.2 .* I2, 0.05 .* I2, 0.25 .* I2); ps = dg_params(g, p, true)
    edges = [:rare => EdgeCandidate(((:mix, :sw, :logw) => w -> [w[1], -Inf],); nparameters = 3, switch = (:c, :k), states = [2]),
             :tiny => EdgeCandidate(q -> without_edge(q, (:reg, :A) => [1.0 0.0; 0.0 1.0]); nparameters = 1),
             :main => EdgeCandidate((:reg, :A) => [1.0 0.0; 0.02 0.0]; nparameters = 1)]
    run(; kw...) = edge_diagnostics(g, ps, NamedTuple(), edges; schedule = plate_schedule(g), sweeps = 3, kw...)
    rare, tiny, main = ds = run()
    @info "edges" ds
    @test 0.02 < rare.usage < 0.05 && rare.gain_when_used > 30 && rare.net > 0 && rare.stability > 0.95
    @test tiny.usage > 0.3 && tiny.net < 0 && tiny.stability < 0.05
    @test main.net > 0 && main.stability > 0.95 && main.gain_when_used < rare.gain_when_used
    @test [d.stability for d in run()] == [d.stability for d in ds]            # reproducible
    # the bootstrap's share against the exact resampling law: an edge whose value sits in one datum survives when that datum is drawn
    one = edge_diagnostics(g, ps, NamedTuple(), [:one => edges[1][2]]; schedule = plate_schedule(g), sweeps = 3, resamples = 4000,
                           cost = (p, n) -> 1.5 * maximum(rare.values))[1]
    m = rare.values; est = mean(sum(m[rand(rng, 1:n, n)]) > 1.5 * maximum(m) for _ in 1:4000)
    @test one.stability ≈ est atol = 0.04
    # refitting without the edge never ends above the value: the bound of the docstring, for a least-squares fit
    Z = [X; ones(1, n)]; W = Y * Z' / (Z * Z'); W0 = Y * Z[[1, 3], :]' / (Z[[1, 3], :] * Z[[1, 3], :]')
    fit = merge(ps, (reg = (A = W[:, 1:2], b = W[:, 3]),)); refit = merge(ps, (reg = (A = [W0[:, 1] zeros(2)], b = W0[:, 2]),))
    F(q) = sum(edge_diagnostics(g, q, NamedTuple(), [:x => EdgeCandidate(_ -> refit; nparameters = 2)]; schedule = plate_schedule(g), sweeps = 3)[1].values)
    held = edge_diagnostics(g, fit, NamedTuple(), [:x => EdgeCandidate((:reg, :A) => A -> [A[:, 1] zeros(2)]; nparameters = 2)]; schedule = plate_schedule(g), sweeps = 3)[1]
    @test 0 < F(fit) < held.value
end

@testset "what is refused" begin
    X = randn(Xoshiro(1), 2, 4); I2 = Matrix(1.0I, 2, 2)
    p = (b = [0.0 6.0; 0 0], logw = zeros(2), c = zeros(2), A = I2, d = zeros(2))
    g = dg_graph(X, X, I2, I2, I2); ps = dg_params(g, p, true); sch = plate_schedule(g)
    run(e) = edge_diagnostics(g, ps, NamedTuple(), [:e => e]; schedule = sch)
    @test_throws r"no entry \(:mix, :nothing\)" run(EdgeCandidate((:mix, :nothing) => 1; nparameters = 1))
    @test_throws r"together" EdgeCandidate(identity; nparameters = 1, switch = :k)
    @test_throws r"has 2 states" run(EdgeCandidate(identity; nparameters = 1, switch = (:c, :k), states = 3))
    @test_throws r"not a discrete variable" run(EdgeCandidate(identity; nparameters = 1, switch = (:c, :u), states = 1))
    @test_throws r"has no variable :z" run(EdgeCandidate(identity; nparameters = 1, switch = :z, states = 1))
    @test_throws r"needs an EdgeCandidate" run(1)
end
