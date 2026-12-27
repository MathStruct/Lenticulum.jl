# LP-124, findings 11 to 20 of the review of December 2026 (21 is in LenticulumCore's `parameter_ad.jl`): each case as it was reported, and random ones.
module LP124LibraryTests
using Test, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, Random, ForwardDiff, SpecialFunctions, JLArrays, Adapt
const F = Float32

@testset "11: the scale of a slab far from zero" begin
    fit(; kw...) = fit_edge_gates([1e8 + 1], [0.5;;], [1e8], [1.0;;]; blocks = [[1]], learn = :scale, kw...)
    @test fit(; iters = 1).scale ≈ 1.5
    r = fit()
    @test r.converged && issorted(r.trace; rev = true)
    @test r.scale ≈ 3 rtol = 1e-4                                       # EM slows near the optimum
    # the same problem moved: with the gate open for certain only the difference of the means counts
    a = fit_edge_gates([41.0, 39], [0.5 0.1; 0.1 0.4], [40.0, 40], [1.0 0; 0 2]; blocks = [[1], [2]], learn = :scale)
    b = fit_edge_gates([1e6 + 1, 1e6 - 1], [0.5 0.1; 0.1 0.4], [1e6, 1e6], [1.0 0; 0 2]; blocks = [[1], [2]], learn = :scale)
    @test a.scale ≈ b.scale rtol = 1e-6
end

@testset "12: the moments over gates and of other variables, with data at 1e6, $T" for T in (Float32, Float64)
    b = GraphBuilder(); foreach(v -> variable!(b, v, 1), (:w, :u, :y))
    for v in (:w, :u)
        factor!(b, Symbol(:p, v), GaussianPrior(:x, zeros(T, 1), ones(T, 1, 1))); connect!(b, Symbol(:p, v), :x, v)
    end
    factor!(b, :sum, LinearConstraintFactor((w = 1, u = 1, y = 1), 1; noise = one(T))); foreach(v -> connect!(b, :sum, v, v), (:w, :u, :y))
    factor!(b, :d, DataFactor(:y, T[1e6])); connect!(b, :d, :y, :y; direction = Emitting())
    g = build(b); o = ones(T, 1, 1)
    ps = (pw = (;), pu = (;), sum = (A = (w = o, u = o, y = -o), c = zeros(T, 1)), d = (;))[Mycelium.parameter_keys(g)]
    s = MessageStore(g); propagate!(s, g, tree_schedule(g), ps, NamedTuple())
    e = edge_gates(s, g, ps, NamedTuple(); weights = :w, prior = :pw, blocks = [[1]])
    m = gated_marginals(e, s, g, ps, NamedTuple(); weights = :w, prior = :pw, variables = [:w, :u])
    for v in (:w, :u)
        @test only(belief_cov(m[v])) ≈ 2 / 3 rtol = 1e-4
        @test only(belief_mean(m[v])) ≈ 1e6 / 3 rtol = 1e-6
    end
end

@testset "12: a set of tiny probability counts where its mean is far away" begin
    # one gate, closed with probability q below eps(Float32): the variance is S + q(1 − q)m², which q·m² ≈ 5 dominates
    m, S, q = 1f4, 1f0, 5f-8
    e = MyceliumLearning._gates([m], [S;;], [[1]], [1 - q], [trues(1), falses(1)], [1f0, q], 0f0, true)
    @test only(e.cov) ≈ S + q * m^2 rtol = 1e-2
end

@testset "13: slabs are independent by correlation, not by size" begin
    P = [1 0.9 0; 0.9 1 0; 0 0 1e10]
    @test_throws ArgumentError edge_gates(zeros(3), P, zeros(3), P; blocks = [[1], [2]])
    @test edge_gates(zeros(3), P, zeros(3), P; blocks = [[1, 2], [3]]).exact             # within one block they may be correlated
    Q = Diagonal([1e10, 1e-10]); @test edge_gates(zeros(2), Q, zeros(2), Q; blocks = [[1], [2]]).exact
end

@testset "14: smooth_trajectory at a point where the slope vanishes, $T, $method" for T in (Float32, Float64), method in (:scan, :sequential)
    run(start) = smooth_trajectory(identity, X -> X .^ 2; Q = T[1;;], R = T[1;;], y = T[4 4], m0 = T[0], P0 = T[1f6;;], start = fill(T(start), 1, 2), method)
    objective(x) = x[1]^2 / 2e6 + (x[2] - x[1])^2 / 2 + sum(abs2, 4 .- x .^ 2) / 2
    r = run(3f-7)
    @test r.report.converged
    @test r.mean ≈ T[2 2] rtol = 1e-3
    @test objective(Float64.(vec(r.mean))) <= r.report.objective[end] + 1e-4
    # the covariances belong to the trajectory returned: the model linearised there, h'(2) = 4
    Λ = [1e-6+1+16 -1; -1 1+16]; C = inv(Λ)
    @test vec(r.cov) ≈ diag(C) rtol = 1e-3
    @test only(r.cross) ≈ C[1, 2] rtol = 1e-3
    @test run(1.5).mean ≈ r.mean rtol = 1e-3
end

@testset "15: the scan says when the predicted covariance hides information" begin
    a = (; A = F[1 0; 1 0.001], Q = zeros(F, 2, 2), H = cat(F[0 0], F[-1 1]; dims = 3), R = fill(1f-6, 1, 1), y = zeros(F, 1, 2), m0 = zeros(F, 2), P0 = Matrix{F}(I, 2, 2))
    for on in (identity, x -> adapt(JLArray, x))
        s = @test_logs (:warn, r"hides a nearly singular direction") kalman_smoother(; map(on, a)..., method = :scan)
        @test_broken isapprox(Array(s.cov)[2, 2, 1], 0.5; rtol = 0.05)                    # 1: needs the square-root scan (I51)
    end
    @test kalman_smoother(; a...).cov[2, 2, 1] ≈ 0.5 rtol = 1e-3                          # on the host by default: computed in Float64
    @test_logs kalman_smoother(; a..., A = F[1 0; 1 0.5], method = :scan)                 # nothing hidden, no warning
    @test_logs kalman_smoother(; a..., A = F[1 0; 1 0], method = :scan)                   # singular, but nothing lost
    # the sharper gain that notices it: random predictions whose second direction is 1e-3 of the first
    for seed in 1:20
        rng = Xoshiro(seed); d = rand(rng, 2:4)
        U, V = Matrix(qr(randn(rng, d, d)).Q), Matrix(qr(randn(rng, d, d)).Q)
        A = F.(U * Diagonal([1; fill(1e-3, d - 1)]) * V'); M = randn(rng, d, d); P = F.(M * M' + I); Q = zeros(F, d, d)
        batch(x) = reshape(x, 1, d, d)
        E = Mycelium._bgain_root(batch(A), batch(P), batch(Q))[1, :, :]
        @test E * A ≈ I atol = 0.02                                                       # without noise the past is determined
    end
    # singular on purpose: a direction that is lost stays lost
    A, P = F[1 1; 1 1], F[2 0.5; 0.5 1]; one_(x) = reshape(x, 1, 2, 2)
    E = Mycelium._bgain_root(one_(A), one_(P), one_(zeros(F, 2, 2)))[1, :, :]
    @test E * (A * P * A') ≈ P * A' rtol = 1e-5
end

@testset "16 and 17: grouped damping of a wider message, and the keys of the state" begin
    b = GraphBuilder(); T = F
    for i in 1:3
        for (v, p) in ((:x, :p), (:y, :q))
            variable!(b, Symbol(v, i), 1); factor!(b, Symbol(p, i), GaussianPrior(:x, ones(T, 1), ones(T, 1, 1))); connect!(b, Symbol(p, i), :x, Symbol(v, i))
        end
        f = Symbol(:f, i); factor!(b, f, GaussianFactor(1 => 1; noise = one(T), channels = (:a, :b))); connect!(b, f, :a, Symbol(:x, i)); connect!(b, f, :b, Symbol(:y, i))
    end
    g = build(b); ks = Mycelium.parameter_keys(g)
    ps = NamedTuple{ks}(map(k -> startswith(String(k), "f") ? (A = ones(T, 1, 1), b = zeros(T, 1)) : (;), ks))
    flood = flooding_schedule(g); grouped = grouped_schedule(g, flood; atleast = 1, stacked = true)
    es = [e for e in eachindex(g.edges) if g.edges[e].channel === :b]
    out = map((flood, grouped)) do sched
        s = MessageStore(g); foreach(_ -> sweep!(s, g, flood, ps, NamedTuple()), 1:3)
        st = last(sweep!(s, g, sched, ps, NamedTuple()))
        foreach(e -> s.to_variable[e] = Message(GaussianBelief([1e10], [1.0;;]), 1), es)
        sweep!(s, g, sched, ps, NamedTuple(); damping = 1e-8)
        (st, [s.to_variable[e].belief for e in es])
    end
    @test out[1][1] === out[2][1] && keys(out[2][1]) == keys(ps)
    for (x, y) in zip(out[1][2], out[2][2])
        @test only(x.η) > 100                                                              # the old message's share is 100
        @test y.η ≈ x.η rtol = 1e-6
        @test eltype(y.η) === eltype(x.η)
    end
end

@testset "18: the evidence of one observation, $T" for T in (Float32, Float64)
    for (m0, δ) in ((1e6, 0.0625), (0.0, 0.0625), (-3e5, 0.25))
        x = T(m0) + T(δ); b = GraphBuilder()
        shared_normal_plate!(b, :s, fill(x, 1, 1); prior = (mean = m0, count = 1, shape = 2, rate = 1e-4))
        g = build(b); _, _, _, s = infer!(g, tree_schedule(g), NamedTuple(), NamedTuple())
        a, r = 2.0, 1e-4
        exact = -(loggamma(a + 0.5) - loggamma(a) + (log(1 / 2) - log(2π)) / 2 + a * log(r) - (a + 0.5) * log(r + δ^2 / 4))
        @test first(scalar_free_energy(s, g, NamedTuple(), NamedTuple())) ≈ exact rtol = (T === F ? 1e-4 : 1e-10)
    end
end

@testset "19 and 20: shapes near zero, moments that do not exist, and arguments of the wrong size" begin
    @test_throws ArgumentError NormalGammaBelief(F[0], F[1], F[1f-8], F[1])
    @test isproper(NormalGammaBelief([0.0], [1.0], [1e-8], [1.0])) && isproper(NormalGammaBelief(F[0], F[1], F[1f-3], F[1]))
    low = NormalGammaBelief([3.0], [1.0], [0.5], [1.0])
    @test_throws ArgumentError belief_mean(low)
    @test isnan(only(shared_moments(low).mean)) && predictive(low).location == [3.0]
    @test belief_mean(NormalGammaBelief([3.0], [1.0], [0.6], [1.0])) == [3.0]
    for (X, prior) in ((zeros(1, 0), (;)), (zeros(0, 2), (;)), (zeros(2, 3), (; mean = zeros(3), count = ones(3), shape = ones(3), rate = ones(3))), (zeros(1, 2), (; rate = -1)))
        b = GraphBuilder()
        @test_throws Exception shared_normal_plate!(b, :s, X; prior)
        @test isempty(b.variables) && isempty(b.factors)
    end
    two = NormalGammaBelief(zeros(2), ones(2), ones(2), ones(2))
    @test_throws DimensionMismatch Mycelium.belief_logdensity(two, ([0.0], [1.0]))
    @test Mycelium.belief_logdensity(two, ([0.0, 1], [1.0, 2])) isa Float64
end
end
