# Smoothing of a linear-Gaussian chain in O(log N) steps (I34). Oracles: the dense joint Gaussian, and the tree schedule message by message.
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, LuxCore, Random, JLArrays, ForwardDiff
using LenticulumCore: GaussianBelief, TrivialBelief, belief_mean, belief_cov, scalar_free_energy
using MyceliumLearning

cs_spd(rng, d, s = 0.3) = (B = randn(rng, d, d); B * B' / d + s * I)
# the joint precision and vector of a chain in potential form
function cs_dense(J, h, Λ, η)
    d, N = size(η); P, v = zeros(eltype(J), d * N, d * N), zeros(eltype(J), d * N); b(k) = (k - 1) * d .+ (1:d)
    for k in 1:N; P[b(k), b(k)] += Λ[:, :, k]; v[b(k)] += η[:, k]; end
    for k in 1:N-1; z = [b(k); b(k + 1)]; P[z, z] += J[:, :, k]; v[z] += h[:, k]; end
    return P, v, b
end

@testset "smooth_chain against the dense joint Gaussian (random)" begin
    for seed in 1:60
        rng = Xoshiro(seed); d, N = rand(rng, 1:4), seed <= 50 ? rand(rng, 2:23) : rand(rng, 60:200)
        A, b, Q = randn(rng, d, d), randn(rng, d), cs_spd(rng, d)
        p = rand(rng, 1:2); H, R, y = randn(rng, p, d), cs_spd(rng, p), randn(rng, p, N); m0, P0 = randn(rng, d), cs_spd(rng, d)
        c = chain_potentials(A, b, Q; H, R, y, m0, P0)
        out = smooth_chain(c.J, c.h, c.Λ, c.η)
        P, v, at = cs_dense(c.J, c.h, c.Λ, c.η); C = inv(Symmetric(P)); m = C * v
        @test vec(out.mean) ≈ m rtol = 1e-7
        @test all(k -> isapprox(out.cov[:, :, k], C[at(k), at(k)]; rtol = 1e-7), 1:N)
        @test all(k -> isapprox(out.cross[:, :, k], C[at(k), at(k + 1)]; rtol = 1e-6, atol = 1e-9), 1:N-1)
        @test out.logZ ≈ (v' * m - logdet(Symmetric(P)) + d * N * log(2π)) / 2 rtol = 1e-8
        seed <= 50 || continue
        # log p(y) from the joint law of the observations, by its covariance
        # in BigFloat: with an unstable A the covariance grows by many orders of magnitude along the chain
        X = zeros(BigFloat, d * N, d * N); μ = zeros(BigFloat, d * N); X[1:d, 1:d] = P0; μ[1:d] = m0
        for k in 2:N
            i, o = at(k), at(k - 1); μ[i] = A * μ[o] + b
            X[i, 1:(k-1)*d] = A * X[o, 1:(k-1)*d]; X[1:(k-1)*d, i] = X[i, 1:(k-1)*d]'; X[i, i] = A * X[o, o] * A' + Q
        end
        HH = kron(I(N), H); S = Symmetric(HH * X * HH' + kron(I(N), R)); e = vec(y) - HH * μ
        @test out.logZ + c.logc ≈ -(logdet(S) + dot(e, S \ e) + N * p * log(2π)) / 2 rtol = 1e-7 atol = 1e-7
    end
end

@testset "potentials of any kind, Float32, a device, duals" begin
    for seed in 1:10
        rng = Xoshiro(seed); d, N = rand(rng, 1:3), rand(rng, 2:20)
        J = stack([cs_spd(rng, 2d) for _ in 1:N-1]); h = randn(rng, 2d, N - 1); Λ = stack([cs_spd(rng, d) for _ in 1:N]); η = randn(rng, d, N)
        out = smooth_chain(J, h, Λ, η); P, v, at = cs_dense(J, h, Λ, η)
        @test vec(out.mean) ≈ P \ v
        single = smooth_chain(Float32.(J), Float32.(h), Float32.(Λ), Float32.(η))
        @test eltype(single.mean) == eltype(single.cov) == typeof(single.logZ) == Float32
        @test single.mean ≈ out.mean rtol = 1e-3
        dev = smooth_chain(JLArray(J), JLArray(h), JLArray(Λ), JLArray(η))         # scalar indexing is an error on JLArrays
        @test dev.mean isa JLArray && dev.cov isa JLArray && dev.cross isa JLArray
        @test Array(dev.mean) ≈ out.mean && Array(dev.cov) ≈ out.cov && Array(dev.cross) ≈ out.cross && dev.logZ ≈ out.logZ
        # d log Z / dη is the mean
        @test ForwardDiff.gradient(e -> smooth_chain(J, h, Λ, reshape(e, d, N)).logZ, vec(η)) ≈ vec(out.mean)
    end
    # Float32: accurate, or with a warning. Small noise and precise sensors cost digits in this form.
    warned = 0
    for seed in 1:60
        rng = Xoshiro(seed); d = rand(rng, 1:4); q, r = 10.0^rand(rng, -5:0), 10.0^rand(rng, -4:0); A = 0.95 * Matrix(qr(randn(rng, d, d)).Q)
        c = chain_potentials(A, randn(rng, d), q * cs_spd(rng, d); H = randn(rng, 1, d), R = fill(r, 1, 1), y = randn(rng, 1, 90), m0 = zeros(d), P0 = Matrix(1.0I, d, d))
        a, l = smooth_chain(c.J, c.h, c.Λ, c.η), Test.TestLogger()
        b = Test.with_logger(() -> smooth_chain(Float32.(c.J), Float32.(c.h), Float32.(c.Λ), Float32.(c.η)), l)
        if isempty(l.logs)
            @test isapprox(b.mean, a.mean; rtol = 1e-3) && isapprox(b.cov, a.cov; rtol = 1e-3) && isapprox(b.cross, a.cross; rtol = 1e-3) && isapprox(b.logZ, a.logZ; rtol = 1e-3)
        else
            warned += 1; @test q < 0.05 || r < 0.05
        end
    end
    @test 5 < warned < 45
    # several blocks, a tree of blocks over blocks, and threads
    for N in (64, 65, 66, 129, 64 * 64 + 70)
        rng = Xoshiro(N); d = 2; J = stack([cs_spd(rng, 2d) for _ in 1:N-1]); h = randn(rng, 2d, N - 1); Λ = stack([cs_spd(rng, d) for _ in 1:N]); η = randn(rng, d, N)
        out = smooth_chain(J, h, Λ, η); dev = smooth_chain(JLArray(J), JLArray(h), JLArray(Λ), JLArray(η))         # a device has one block
        @test out.mean ≈ Array(dev.mean) && out.cov ≈ Array(dev.cov) && out.cross ≈ Array(dev.cross) && out.logZ ≈ dev.logZ
        @test smooth_chain(J, h, Λ, η; scheduler = Mycelium.DynamicScheduler(nchunks = 3)) == out
    end
    @test_throws DimensionMismatch smooth_chain(zeros(2, 2, 3), zeros(2, 2), zeros(1, 1, 4), zeros(1, 4))
    @test_throws ArgumentError smooth_chain(zeros(2, 2, 0), zeros(2, 0), zeros(1, 1, 1), zeros(1, 1))
    @test_throws "flat" smooth_chain(zeros(2, 2, 3), zeros(2, 3), zeros(1, 1, 4), zeros(1, 4))
    @test_throws "flat" smooth_chain(JLArray(zeros(2, 2, 3)), JLArray(zeros(2, 3)), JLArray(zeros(1, 1, 4)), JLArray(zeros(1, 4)))
end

# A chain whose links are GaussianFactors in either direction or constraints; observations through a factor, a prior, a longer branch or nothing.
# `rng` draws the structure, `val` the numbers.
function cs_graph(rng, d, N; val = rng, T = Float64, first_prior = true, kinds = (:none, :obs, :prior, :branch))
    b = GraphBuilder(); x(k) = Symbol(:x, k); ps = Dict{Symbol,Any}(); M(a) = T.(a)
    dir = (; direction = Bidirectional())
    order = shuffle(rng, 1:N)                                       # the names do not follow the chain's order in the graph
    foreach(k -> variable!(b, x(k), d), order)
    observe(n, v, d) = begin
        z, f, o = Symbol(:z, n), Symbol(:m, n), Symbol(:o, n)
        variable!(b, z, 2); factor!(b, f, GaussianFactor(d => 2; noise = M(cs_spd(val, 2)))); factor!(b, o, DataFactor(z, M(randn(val, 2))))
        connect!(b, f, :x, v; dir...); connect!(b, f, :y, z; dir...); connect!(b, o, z, z; direction = Emitting())
        ps[f] = (A = M(randn(val, 2, d)), b = M(randn(val, 2))); ps[o] = NamedTuple()
    end
    prior(n, v, dim) = (p = Symbol(:p, n); factor!(b, p, GaussianPrior(:x, M(randn(val, dim)), M(cs_spd(val, dim)))); connect!(b, p, :x, v; dir...); ps[p] = NamedTuple())
    for k in shuffle(rng, 1:N-1)
        f = Symbol(:f, k); kind = rand(rng, 1:3)
        if kind < 3
            l, r = kind == 1 ? (:x, :y) : (:y, :x)
            factor!(b, f, GaussianFactor(d => d; noise = M(cs_spd(val, d)))); connect!(b, f, l, x(k); dir...); connect!(b, f, r, x(k + 1); dir...)
            ps[f] = (A = M(randn(val, d, d) + I), b = M(randn(val, d)))
        else
            factor!(b, f, LinearConstraintFactor((u = d, w = d), d; noise = M(cs_spd(val, d)))); connect!(b, f, :u, x(k); dir...); connect!(b, f, :w, x(k + 1); dir...)
            ps[f] = (A = (u = M(randn(val, d, d) + I), w = M(randn(val, d, d) + I)), c = M(randn(val, d)))
        end
    end
    first_prior && prior(1, x(1), d)
    for k in 1:N
        kind = rand(rng, kinds)
        kind === :obs && observe(k, x(k), d)
        kind === :prior && prior(100 + k, x(k), d)
        if kind === :branch                                         # x_k → w_k (another dimension) with its own observation
            w, f = Symbol(:w, k), Symbol(:g, k)
            variable!(b, w, d + 1); factor!(b, f, GaussianFactor(d => d + 1; noise = M(cs_spd(val, d + 1)))); connect!(b, f, :x, x(k); dir...); connect!(b, f, :y, w; dir...)
            ps[f] = (A = M(randn(val, d + 1, d)), b = M(randn(val, d + 1))); observe(200 + k, w, d + 1)
        end
    end
    g = build(b); keys_ = parameter_keys(g)
    return g, NamedTuple{keys_}(Tuple(ps[k] for k in keys_)), LuxCore.initialstates(rng, g)
end
cs_mean(s, g, v) = belief_mean(marginal(s, g, g.variable_index[v]))
cs_canon(b, d) = b isa TrivialBelief ? (zeros(d), zeros(d, d)) : (c = b isa GaussianBelief ? b : GaussianBelief(b); (c.η, c.Λ))

@testset "chain_schedule: every message of the tree schedule (random graphs)" begin
    for seed in 1:6, draw in 1:5                                    # one structure compiles once
        d, N = mod1(seed, 3), (2, 4, 7, 11, 9, 5)[seed]; g, ps, st = cs_graph(Xoshiro(seed), d, N; val = Xoshiro(100seed + draw))
        c = chain_schedule(g; ends = (:x1, Symbol(:x, N)))
        @test [g.variables[v].name for v in c.spine] == [Symbol(:x, k) for k in 1:N]
        @test Set((t.edge, t.kind) for t in Mycelium.tasks(c)) == Set((t.edge, t.kind) for t in Mycelium.all_tasks(g))
        a, b = MessageStore(g), MessageStore(g)
        ra, _ = propagate!(a, g, c, ps, st); propagate!(b, g, tree_schedule(g), ps, st)
        @test ra.converged && ra.exact && ra.sweeps == 1
        for m in (:to_variable, :to_factor), ei in 1:Mycelium.nedges(g)
            x, y = Mycelium._belief(getfield(a, m), ei), Mycelium._belief(getfield(b, m), ei)
            (x === nothing || y === nothing || y isa LenticulumCore.DiracBelief) && (@test (x === nothing) == (y === nothing); continue)
            @test (x isa TrivialBelief) == (y isa TrivialBelief)          # a flat message is exactly flat, not a rounding error
            x isa TrivialBelief && y isa TrivialBelief && continue
            n = LenticulumCore.dimension(x isa TrivialBelief ? y : x)
            (ηx, Λx), (ηy, Λy) = cs_canon(x, n), cs_canon(y, n); s = 1 + maximum(abs, Λy) + maximum(abs, ηy)
            @test maximum(abs, Λx - Λy) < 1e-7s && maximum(abs, ηx - ηy) < 1e-7s
        end
        @test first(scalar_free_energy(a, g, ps, st)) ≈ first(scalar_free_energy(b, g, ps, st)) rtol = 1e-7 atol = 1e-7
        # a second sweep changes nothing, and the messages can be computed one by one in the order of `tasks`
        @test first(Mycelium.sweep!(a, g, c, ps, st)) < 1e-6
        one = MessageStore(g); foreach(t -> Mycelium.step!(one, g, t, ps, st), Mycelium.tasks(c))
        @test all(v -> isapprox(cs_mean(one, g, v), cs_mean(a, g, v); rtol = 1e-6, atol = 1e-6), [Symbol(:x, k) for k in 1:N])
    end
end

@testset "chain_schedule in Float32 against Float64 and the tree schedule" begin
    for seed in 1:6
        d, N = mod1(seed, 3), (2, 4, 7, 11, 9, 5)[seed]; names = [Symbol(:x, k) for k in 1:N]
        g, ps, st = cs_graph(Xoshiro(seed), d, N; val = Xoshiro(seed)); g32, ps32, st32 = cs_graph(Xoshiro(seed), d, N; val = Xoshiro(seed), T = Float32)
        a, b, t = MessageStore(g), MessageStore(g32), MessageStore(g32); ends = (:x1, Symbol(:x, N))
        propagate!(a, g, chain_schedule(g; ends), ps, st); propagate!(b, g32, chain_schedule(g32; ends), ps32, st32); propagate!(t, g32, tree_schedule(g32), ps32, st32)
        for v in names
            i = g.variable_index[v]; x, y, z = marginal(a, g, i), marginal(b, g32, g32.variable_index[v]), marginal(t, g32, g32.variable_index[v])
            @test eltype(belief_mean(y)) == eltype(belief_cov(y)) == Float32
            for w in (y, z)
                @test belief_mean(w) ≈ belief_mean(x) rtol = 1e-3 atol = 1e-3
                @test belief_cov(w) ≈ belief_cov(x) rtol = 1e-3
            end
        end
    end
end

@testset "learning, duals, Float32, and what is refused" begin
    rng = Xoshiro(5); g, ps, st = cs_graph(rng, 2, 9; kinds = (:obs,)); c = chain_schedule(g; ends = (:x1, :x9)); t = tree_schedule(g)
    A, B = MessageStore(g), MessageStore(g); propagate!(A, g, c, ps, st); propagate!(B, g, t, ps, st)
    flat(x) = LenticulumCore._flatten(x)
    @test flat(LenticulumCore.free_energy_gradient(A, g, ps, st)) ≈ flat(LenticulumCore.free_energy_gradient(B, g, ps, st)) rtol = 1e-6
    F(e, sched) = (q = merge(ps, (f3 = merge(ps.f3, (; Symbol(keys(ps.f3)[2]) => ps.f3[2] .+ e)),)); s = MessageStore(g); propagate!(s, g, sched, q, st); first(scalar_free_energy(s, g, q, st)))
    @test ForwardDiff.derivative(e -> F(e, c), 0.0) ≈ ForwardDiff.derivative(e -> F(e, t), 0.0) rtol = 1e-6
    g32, ps32, st32 = cs_graph(Xoshiro(5), 2, 9; T = Float32, kinds = (:obs,)); s = MessageStore(g32); propagate!(s, g32, chain_schedule(g32; ends = (:x1, :x9)), ps32, st32)
    @test eltype(cs_mean(s, g32, :x4)) == Float32
    @test cs_mean(s, g32, :x4) ≈ cs_mean(A, g, :x4) rtol = 1e-2
    # without `ends` the longest chain of one dimension is found
    g8 = cs_graph(Xoshiro(3), 3, 8; kinds = (:obs,))[1]
    @test Set(g8.variables[v].name for v in chain_schedule(g8).spine) == Set(Symbol(:x, k) for k in 1:8)
    @test_throws "damped" propagate!(MessageStore(g), g, c, ps, st; damping = 0.5)
    pinned = MessageStore(g); pin!(pinned, g, :x4, [0.0, 0.0]); @test_throws "pinned" propagate!(pinned, g, c, ps, st)
    @test_throws "no variable" chain_schedule(g; ends = (:x1, :nope)); @test_throws "no path" chain_schedule(g; ends = (:x1, :z2))
    # no prior and nothing known on the left: the messages that nothing informs are flat, as in the tree schedule
    g0, p0, s0 = cs_graph(Xoshiro(8), 1, 6; first_prior = false, kinds = (:none,)); 
    m = MessageStore(g0); r, _ = propagate!(m, g0, chain_schedule(g0; ends = (:x1, :x6)), p0, s0)
    @test all(ei -> Mycelium._belief(m.to_variable, ei) isa TrivialBelief, 1:Mycelium.nedges(g0))
end
