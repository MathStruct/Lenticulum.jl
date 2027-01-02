# S4: `edge_gates`, spike-and-slab gates from the marginal with all gates open. Oracle: the dense evidence of every submodel,
# written out: y = X θ + Z u + ε with θ's closed blocks left out.
using Test, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, LuxCore, Random, Adapt, JLArrays

const EG_BLOCKS = [1:2, [3], [5, 4]]                        # the sixth weight is always there
# the weights θ are one variable; every datum is a node of a plate, with a latent uₙ of its own if `latent`
function eg_graph(X, Z, y, μ, P, σ²; latent, clustered)
    N, p = size(X); b = GraphBuilder()
    variable!(b, :w, p); factor!(b, :slab, GaussianPrior(:w, μ, P)); connect!(b, :slab, :w, :w)
    for i in 1:N
        r(s) = replica_name(s, i)
        variable!(b, r(:y), 1); factor!(b, r(:d), DataFactor(:y, [y[i]])); connect!(b, r(:d), :y, r(:y); direction = Emitting())
        factor!(b, r(:lik), LinearConstraintFactor(latent ? (y = 1, w = p, u = 1) : (y = 1, w = p), 1; noise = σ²))
        connect!(b, r(:lik), :y, r(:y)); connect!(b, r(:lik), :w, :w)
        if latent
            variable!(b, r(:u), 1); factor!(b, r(:pu), GaussianPrior(:u, [0.0], [1.0;;])); connect!(b, r(:pu), :u, r(:u)); connect!(b, r(:lik), :u, r(:u))
        end
    end
    g = build(b)
    lik(i) = (A = (y = [1.0;;], w = -X[i:i, :], (latent ? (u = [-Z[i];;],) : (;))...), c = [0.0])
    ps = NamedTuple(k => startswith(string(k), "lik") ? lik(findfirst(i -> replica_name(:lik, i) === k, 1:N)) : NamedTuple() for k in Mycelium.parameter_keys(g))
    clustered || return g, ps
    inside = [f.name for f in g.factors if !startswith(string(f.name), "d[")]
    gc = cluster(g, :m, inside)
    return gc, cluster_parameters(gc, ps)
end
eg_logN(r, C) = -dot(r, C \ r) / 2 - logdet(Symmetric(C)) / 2 - length(r) * log(2π) / 2
eg_patterns(E) = [BitVector(t) for t in Iterators.product(ntuple(_ -> (true, false), E)...)][:]
function eg_dense(X, Z, y, μ, P, σ², π; latent)
    N, p = size(X)
    out = map(eg_patterns(length(EG_BLOCKS))) do on
        R = sort([6; reduce(vcat, [collect(b) for (b, o) in zip(EG_BLOCKS, on) if o]; init = Int[])])
        C = σ² * I + (latent ? Diagonal(Z .^ 2) : zeros(N, N))
        K = X[:, R] * P[R, R] * X[:, R]' + C
        S = inv(inv(P[R, R]) + X[:, R]' * (C \ X[:, R])); m = zeros(p); m[R] = S * (P[R, R] \ μ[R] + X[:, R]' * (C \ y))
        Sf = zeros(p, p); Sf[R, R] = S
        (on = on, l = eg_logN(y - X[:, R] * μ[R], K) + sum(log.(ifelse.(on, π, 1 .- π))), m = m, S = Sf)
    end
    top = maximum(o.l for o in out); w = [exp(o.l - top) for o in out]; F = -(top + log(sum(w))); w ./= sum(w)
    M = sum(w .* [o.m for o in out]); C = sum(w .* [o.S + o.m * o.m' for o in out]) - M * M'
    return (F = F, w = Dict(o.on => q for (o, q) in zip(out, w)), p = [sum(q for (o, q) in zip(out, w) if o.on[e]) for e in 1:3], M = M, C = C)
end

@testset "the posterior of the gates is the dense one (random)" begin
    for seed in 1:4, latent in (false, true), clustered in (false, true)
        rng = Xoshiro(seed); N, p = 12, 6; X = randn(rng, N, p); Z = randn(rng, N); σ² = 0.3
        y = X * (randn(rng, p) .* [1, 1, 0, 0.3, 0.3, 1]) + sqrt(σ²) .* randn(rng, N) + (latent ? Z .* randn(rng, N) : zeros(N))
        L = [randn(rng, 2, 2), randn(rng, 1, 1), randn(rng, 3, 3)]                    # blocks of the slab: {1, 2}, {3}, {4, 5} and 6
        P = cat(L[1] * L[1]' + I, L[2] * L[2]' + I, cat(L[3][1:2, 1:2] * L[3][1:2, 1:2]' + I, [2.0;;]; dims = (1, 2)); dims = (1, 2))
        μ = 0.3 .* randn(rng, p); π = [0.5, 0.2, 0.7]
        g, ps = eg_graph(X, Z, y, μ, P, σ²; latent, clustered); st = LuxCore.initialstates(rng, g)
        _, _, st, s = infer!(g, tree_schedule(g), ps, st)
        e = edge_gates(s, g, ps, st; weights = clustered ? (:m, :w) : :w, prior = clustered ? (:m, :slab) : :slab, blocks = EG_BLOCKS, probability = π)
        d = eg_dense(X, Z, y, μ, P, σ², π; latent)
        @test e.exact && length(e.patterns) == 8 && issorted(e.weights; rev = true)
        @test e.probability ≈ d.p rtol = 1e-7
        @test all(k -> isapprox(e.weights[k], d.w[e.patterns[k]]; atol = 1e-9), 1:8)
        @test e.mean ≈ d.M rtol = 1e-7
        @test e.cov ≈ d.C rtol = 1e-7
        @test first(scalar_free_energy(s, g, ps, st)) + e.shift ≈ d.F rtol = 1e-9
    end
end

@testset "the sampler, Float32 and device arrays" begin
    rng = Xoshiro(3); p = 6; X = randn(rng, 12, p); y = X * [0.9, 0, 0.3, 0, 0, 0.5] + 0.5 .* randn(rng, 12)
    S = inv(Symmetric(I + X'X / 0.25)); m = S * X'y / 0.25; μ = zeros(p); P = Matrix(1.0I, p, p); blocks = [[i] for i in 1:p]
    a = edge_gates(m, S, μ, P; blocks); b = edge_gates(m, S, μ, P; blocks, maxexact = 0, sweeps = 20_000)
    @test a.exact && !b.exact
    @test maximum(abs, a.probability - b.probability) < 0.01
    @test maximum(abs, a.mean - b.mean) < 0.01 && maximum(abs, a.cov - b.cov) < 0.01
    @test a.shift - 1e-9 <= b.shift < a.shift + 1e-3              # the sets seen are nearly all the mass here
    few = edge_gates(m, S, μ, P; blocks, maxexact = 0, sweeps = 1)
    @test few.shift > a.shift                                     # an upper bound
    f = edge_gates(Float32.(m), Float32.(S), Float32.(μ), Float32.(P); blocks)
    @test f isa EdgeGates{Float32}
    @test f.probability ≈ a.probability rtol = 1e-3
    g, ps = eg_graph(X, zeros(12), y, μ, P, 0.25; latent = false, clustered = false); st = LuxCore.initialstates(rng, g)
    gd, pd = adapt(JLArray, g), adapt(JLArray, ps)
    _, _, sd, s = infer!(gd, tree_schedule(gd), pd, st)
    @test edge_gates(s, gd, pd, sd; weights = :w, prior = :slab, blocks).probability ≈ a.probability rtol = 1e-7
end

@testset "a large rare edge keeps its size, an absent one goes" begin
    # edge 1 acts on 5 of 400 data only, but strongly; edges 2 to 8 are absent
    rng = Xoshiro(6); N, p = 400, 8; X = randn(rng, N, p); X[6:end, 1] .= 0
    y = 5 .* X[:, 1] + randn(rng, N); P = 9.0 * Matrix(I, p, p)
    S = inv(Symmetric(inv(P) + X'X)); m = S * X'y
    e = edge_gates(m, S, zeros(p), P; blocks = [[i] for i in 1:p], probability = 0.1)
    @test e.probability[1] > 0.999 && all(<(0.2), e.probability[2:end])
    @test e.patterns[1] == BitVector([1; zeros(7)])
    @test abs(e.mean[1] - 5) < 1 && norm(e.mean[2:end]) < 0.3norm(m[2:end])
    # two copies of one edge share the probability; the sets say why
    X2 = [X[:, 1] X[:, 1]]; S2 = inv(Symmetric(I / 9 + X2'X2)); t = edge_gates(S2 * X2'y, S2, zeros(2), 9.0 * Matrix(I, 2, 2); blocks = [[1], [2]], probability = 0.1)
    @test all(<(0.7), t.probability) && t.weights[findfirst(==(BitVector([0, 0])), t.patterns)] < 1e-6
end

@testset "the fitted probability and slab are a minimum of the dense evidence (random)" begin
    for seed in 1:4, latent in (false, true)
        rng = Xoshiro(20 + seed); N, p = 40, 6; X = randn(rng, N, p); Z = randn(rng, N); σ² = 0.3
        y = X * [2.0, -1, 0, 0, 1.5, 0.7] + sqrt(σ²) .* randn(rng, N) + (latent ? Z .* randn(rng, N) : zeros(N))
        L = randn(rng, 2, 2); P = Matrix(1.0I, p, p); P[1:2, 1:2] .+= L * L'; P[6, 6] = 2; μ = [0.2, 0, 0.1, -0.1, 0, 0.3]
        g, ps = eg_graph(X, Z, y, μ, P, σ²; latent, clustered = false); st = LuxCore.initialstates(rng, g)
        _, _, st, s = infer!(g, tree_schedule(g), ps, st); F0 = first(scalar_free_energy(s, g, ps, st))
        scaled(c) = (Q = copy(P); foreach(b -> Q[b, b] .*= c, EG_BLOCKS); Q)
        dense(π, c) = eg_dense(X, Z, y, μ, scaled(c), σ², fill(π, 3); latent)
        counts = (2, 2); penalty(π) = -log(π) - log1p(-π)
        f = fit_edge_gates(s, g, ps, st; weights = :w, prior = :slab, blocks = EG_BLOCKS, counts, tol = 1e-14, iters = 5000)
        d = dense(f.probability, f.scale)
        @test f.converged && all(<=(1e-9), diff(f.trace))
        @test F0 + f.gates.shift ≈ d.F rtol = 1e-9
        @test f.gates.probability ≈ d.p rtol = 1e-7
        @test f.gates.mean ≈ d.M rtol = 1e-7
        @test f.gates.cov ≈ d.C rtol = 1e-7
        # stationary, and lower than its neighbours
        J(lπ, lc) = (π = 1 / (1 + exp(-lπ)); dense(π, exp(lc)).F + penalty(π))
        lπ, lc = log(f.probability / (1 - f.probability)), log(f.scale); h = 1e-3
        @test abs(J(lπ + h, lc) - J(lπ - h, lc)) / 2h < 1e-4 && abs(J(lπ, lc + h) - J(lπ, lc - h)) / 2h < 1e-4
        @test all(J(lπ + x, lc + z) > J(lπ, lc) for (x, z) in ((0.1, 0), (-0.1, 0), (0, 0.1), (0, -0.1)))
        # one of the two only
        o = fit_edge_gates(s, g, ps, st; weights = :w, prior = :slab, blocks = EG_BLOCKS, probability = 0.3, learn = :scale)
        @test o.probability ≈ 0.3 && o.scale != 1
        @test fit_edge_gates(s, g, ps, st; weights = :w, prior = :slab, blocks = EG_BLOCKS, learn = :probability).scale == 1
    end
end

# The latent uₙ with the gates averaged out, against the mixture over the submodels written out.
@testset "the other variables, averaged over the gates (random)" begin
    for seed in 1:3
        rng = Xoshiro(40 + seed); N, p = 10, 6; X = randn(rng, N, p); Z = randn(rng, N); σ² = 0.3; μ = 0.3 .* randn(rng, p); π = [0.5, 0.2, 0.7]
        P = Matrix(1.5I, p, p); y = X * [1, 1, 0, 0.3, 0.3, 1] + Z .* randn(rng, N) + sqrt(σ²) .* randn(rng, N)
        g, ps = eg_graph(X, Z, y, μ, P, σ²; latent = true, clustered = false); st = LuxCore.initialstates(rng, g)
        _, _, st, s = infer!(g, tree_schedule(g), ps, st)
        e = edge_gates(s, g, ps, st; weights = :w, prior = :slab, blocks = EG_BLOCKS, probability = π)
        us = [replica_name(:u, i) for i in 1:N]
        b = gated_marginals(e, s, g, ps, st; weights = :w, prior = :slab, variables = [us; :w; replica_name(:y, 1)])
        d = eg_dense(X, Z, y, μ, P, σ², π; latent = true)
        for i in 1:N                                      # given θ: precision 1 + z²/σ², mean z (y - xθ) / σ² over it
            v = 1 / (1 + Z[i]^2 / σ²); k = -v * Z[i] / σ² .* X[i, :]; a = v * Z[i] * y[i] / σ²
            @test only(belief_mean(b[us[i]])) ≈ a + dot(k, d.M) rtol = 1e-7
            @test only(belief_cov(b[us[i]])) ≈ v + dot(k, d.C, k) rtol = 1e-7
        end
        @test belief_mean(b[:w]) ≈ d.M rtol = 1e-7
        @test b[replica_name(:y, 1)] isa DiracBelief
        @test !isapprox(belief_mean(b[us[1]]), belief_mean(marginal(s, g, g.variable_index[us[1]])); rtol = 1e-3)     # the gates matter here
    end
    # Float32 and device arrays agree with the host
    rng = Xoshiro(44); X = randn(rng, 8, 6); Z = randn(rng, 8); y = X * [1, 1, 0, 0, 0, 1.0] + randn(rng, 8)
    g, ps = eg_graph(X, Z, y, zeros(6), Matrix(1.0I, 6, 6), 0.3; latent = true, clustered = false); st = LuxCore.initialstates(rng, g)
    u = replica_name(:u, 2)
    function run(g, ps, st)
        _, _, st, s = infer!(g, tree_schedule(g), ps, st)
        f = fit_edge_gates(s, g, ps, st; weights = :w, prior = :slab, blocks = EG_BLOCKS, counts = (2, 2))
        return f, gated_marginals(f, s, g, ps, st; weights = :w, prior = :slab, variables = u)[u]
    end
    f, b = run(g, ps, st); fd, bd = run(adapt(JLArray, g), adapt(JLArray, ps), st)
    @test fd.scale ≈ f.scale rtol = 1e-6
    @test belief_mean(bd) ≈ belief_mean(b) rtol = 1e-6
    S = inv(Symmetric(I + X'X)); f2(T) = fit_edge_gates(T.(S * X'y), T.(S), zeros(T, 6), Matrix{T}(I, 6, 6); blocks = EG_BLOCKS, counts = (2, 2), tol = 1e-9)
    @test f2(Float32) isa GateFit{Float32} && isapprox(f2(Float32).scale, f2(Float64).scale; rtol = 1e-3)
end

@testset "what is refused" begin
    I2 = Matrix(1.0I, 2, 2); z = zeros(2)
    @test_throws r"independent" edge_gates(z, I2, z, [1 0.5; 0.5 1]; blocks = [[1], [2]])
    @test edge_gates(z, 0.5 .* I2, z, [1 0.5; 0.5 1]; blocks = [[1, 2]]).exact
    @test_throws r"disjoint" edge_gates(z, I2, z, I2; blocks = [[1], [1, 2]])
    @test_throws r"within 1:2" edge_gates(z, I2, z, I2; blocks = [[3]])
    @test_throws r"prior probability" edge_gates(z, I2, z, I2; blocks = [[1]], probability = 1.0)
    g, ps = eg_graph(randn(3, 6), zeros(3), randn(3), zeros(6), Matrix(1.0I, 6, 6), 1.0; latent = false, clustered = false)
    _, _, st, s = infer!(g, tree_schedule(g), ps, LuxCore.initialstates(Xoshiro(0), g)); run(; kw...) = edge_gates(s, g, ps, st; blocks = [[1]], kw...)
    @test_throws r"no variable :v" run(weights = :v, prior = :slab)
    @test_throws r"no factor :q" run(weights = :w, prior = :q)
    @test_throws r"not a Gaussian prior" run(weights = :w, prior = Symbol("lik[1]"))
    @test_throws r"learn :probability" fit_edge_gates(z, I2, z, I2; blocks = [[1]], learn = :noise)
    @test_throws r"counts" fit_edge_gates(z, I2, z, I2; blocks = [[1]], counts = (0.5, 1))
    @test_throws r"more than maxexact" fit_edge_gates(z, I2, z, I2; blocks = [[1], [2]], maxexact = 1)
    @test_throws r"no variable :v" gated_marginals(run(weights = :w, prior = :slab), s, g, ps, st; weights = :w, prior = :slab, variables = :v)
    @test_throws r"Gaussian marginal" run(weights = Symbol("y[1]"), prior = :slab)
end

# The log odds of the closed gates by the two densities at zero, in 20000 bits: no cancellation matters there.
function eg_exact_probability(m, S, μ, P, blocks, π)
    setprecision(BigFloat, 20_000) do
        m, S, μ, P = big.(m), big.(S), big.(μ), big.(P)
        logN(x, C) = (F = cholesky(Symmetric(C)); -sum(abs2, F.L \ x) / 2 - logdet(F) / 2)
        sets = eg_patterns(length(blocks))
        l = map(sets) do on
            O = reduce(vcat, [blocks[e] for e in eachindex(blocks) if !on[e]]; init = Int[])
            (isempty(O) ? big(0.0) : logN(m[O], S[O, O]) - logN(μ[O], P[O, O])) + sum(log.(ifelse.(on, big(π), 1 - big(π))))
        end
        w = exp.(l .- maximum(l)); w ./= sum(w)
        return [Float64(sum(w[i] for i in eachindex(sets) if sets[i][e])) for e in eachindex(blocks)]
    end
end

@testset "LP-134, 6 and 7: the bits for any scale and for BigFloat" begin
    # m = ¾μ, S = 9/16 P: the exponents cancel and the odds are those of the determinants, 3/7
    one_(T, k, p; kw...) = (u = T(2)^p; edge_gates([3 * T(2)^k / 4], [9u/16;;], [T(2)^k], [u;;]; blocks = [[1]], kw...))
    for k in (0, 130, 500, 3000), p in (0, -2000, 1000)
        e = one_(BigFloat, k, p)
        @test only(e.probability) ≈ big(3) / 7 rtol = 1e-70
        @test e isa EdgeGates{BigFloat} && precision(only(e.probability)) == precision(only(e.mean)) == precision(e.shift) == precision(BigFloat)
    end
    for (k, p) in ((1000, 0), (1000, -500), (1000, -1000), (500, -1000), (-500, -1000), (1000, 1000), (0, 1000)); @test only(one_(Float64, k, p).probability) ≈ 3 / 7; end
    for (k, p) in ((100, -100), (120, -120), (120, 0)); @test only(one_(Float32, k, p).probability) ≈ 3f0 / 7; end
    @test only(one_(Float64, 1000, -1000; maxexact = 0, sweeps = 10).probability) ≈ 3 / 7
    @test edge_gates(big.([0.0]), big.([1.0;;]), big.([0.0]), big.([1.0;;]); blocks = [[1]]).probability == [0.5]
    # the independence of the slabs is judged in the caller's precision, not in that of the computation
    P = BigFloat[1 1e-60; 1e-60 1]; @test edge_gates(big(2.0)^900 .* [1, 1], P, big(2.0)^900 .* [1, 1], P; blocks = [[1], [2]]).probability ≈ [0.5, 0.5]
    # a posterior much narrower than the prior and far from the prior's mean: μᵀS⁻¹μ is the largest term, and the other two forms do not show it
    @test only(edge_gates([1e-5], [1e-10;;], [30.0], [1.0;;]; blocks = [[1]]).probability) ≈
          only(eg_exact_probability([1e-5], [1e-10;;], [30.0], [1.0;;], [[1]], 0.5)) rtol = 1e-9
    # random problems whose means and covariances span many orders of magnitude; with S = sPs and m = sμ both forms are equal, so the odds stay moderate
    for T in (Float32, Float64), seed in 1:20
        rng = Xoshiro(1340 + seed); blocks = [[1], [2, 3]]; lim = T === Float32 ? 30 : 300
        scale = exp2(rand(rng, (-lim):lim)); far = exp2(rand(rng, 0:lim))
        P = T.(scale^2 .* [1 0 0; 0 4 1; 0 1 4]); s = rand(rng, (T(1) / 2, T(3) / 4, T(1) / 4), 3)
        μ = T.(far * scale .* rand(rng, -3:3, 3)); m = s .* μ .+ T(scale) .* T.(rand(rng, -2:2, 3)) .* (far < 2^10)
        S = s .* P .* s'
        @test edge_gates(m, S, μ, P; blocks, probability = 0.3).probability ≈ T.(eg_exact_probability(m, S, μ, P, blocks, 0.3)) atol = 1e-6
    end
end
