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

@testset "15 and 60: a nearly singular direction of the predicted covariance" begin
    a = (; A = F[1 0; 1 0.001], Q = zeros(F, 2, 2), H = cat(F[0 0], F[-1 1]; dims = 3), R = fill(1f-6, 1, 1), y = zeros(F, 1, 2), m0 = zeros(F, 2), P0 = Matrix{F}(I, 2, 2))
    d = 1f-6; c = (; A = Matrix{F}(I, 2, 2), Q = F[1 1; 1 1+d], H = cat(F[0 0], F[-1 1]; dims = 3), R = fill(d, 1, 1), y = zeros(F, 1, 2), m0 = zeros(F, 2), P0 = F[0 0; 0 d])
    exact = Float64(kalman_smoother(; map(v -> Float64.(v), c)...).cov[2, 2, 1])
    for (on, method) in ((identity, :scan), (identity, :sequential), (x -> adapt(JLArray, x), :auto))
        @test Array((@test_logs kalman_smoother(; map(on, a)..., method)).cov)[2, 2, 1] ≈ 0.5 rtol = 1e-3                      # 1 before
        @test Array((@test_logs kalman_smoother(; map(on, c)..., method)).cov)[2, 2, 1] ≈ exact rtol = 1e-3                    # 1e-6 instead of 6.6e-7 before
    end
    @test exact ≈ 6.614e-7 rtol = 1e-3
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

# The second round, findings 61 to 65 (60 is a limit of the scan, see `kalman.md`)
@testset "61: the evidence of several observations near the rounding error of their mean, $T" for T in (Float32, Float64)
    # −log p(X), row by row, in BigFloat from the numbers as T holds them
    function evidence(X, m0, k, a, r)
        n = size(X, 2); B = big
        sum(axes(X, 1)) do i
            x = B.(X[i, :]); x̄ = sum(x) / n; rn = B(r) + sum(abs2, x .- x̄) / 2 + B(k) * n * (x̄ - B(m0))^2 / (2(B(k) + n))
            -(loggamma(B(a) + B(n) / 2) - loggamma(B(a)) + log(B(k) / (B(k) + n)) / 2 - n * log(2B(π)) / 2 + a * log(B(r)) - (B(a) + B(n) / 2) * log(rn))
        end
    end
    function ours(X, m0, k, a, r, on = identity)
        b = GraphBuilder(); shared_normal_plate!(b, :s, X; prior = (mean = m0, count = k, shape = a, rate = r)); g = adapt(on, build(b))
        _, _, _, s = infer!(g, tree_schedule(g), NamedTuple(), NamedTuple()); return first(scalar_free_energy(s, g, NamedTuple(), NamedTuple()))
    end
    X, m0 = T === F ? (fill(1f6 + 0.0625f0, 1, 2), 1f6) : (fill(1e14 + 0.125, 1, 3), 1e14)
    @test ours(X, m0, 1, 2, 1e-4) ≈ evidence(X, m0, 1, 2, T(1e-4)) rtol = 1e-4
    for seed in 1:10
        rng = Xoshiro(seed); d, n = rand(rng, 1:3), rand(rng, 2:30); c = T === F ? 1f5 : 1e13; unit = eps(c)
        X = c .+ unit .* T.(rand(rng, -20:20, d, n)); m0 = c + 3unit; k, a, r = T.((rand(rng, 1:4), 1.5, 9 * unit^2))
        @test ours(X, m0, k, a, r) ≈ evidence(X, m0, k, a, r) rtol = 2e-4
    end
end

# the log weights of all sets of gates and their probabilities by the definition, in BigFloat
function dense_gates(m, S, μ, P, B, π)
    lognormal(m, S) = isempty(m) ? big(0.0) : (C = cholesky(Symmetric(S)); -(sum(abs2, C.L \ m) + logdet(C) + length(m) * log(2big(Base.π))) / 2)
    m, S, μ, P = map(x -> big.(x), (m, S, μ, P)); E = length(B)
    logs = map(0:2^E-1) do bits
        O = [i for e in 1:E if !isodd(bits >> (e - 1)) for i in B[e]]
        sum(e -> isodd(bits >> (e - 1)) ? log(big(π)) : log1p(-big(π)), 1:E) + lognormal(m[O], S[O, O]) - sum((lognormal(μ[B[e]], P[B[e], B[e]]) for e in 1:E if !isodd(bits >> (e - 1))); init = big(0.0))
    end
    top = maximum(logs); w = exp.(logs .- top); w ./= sum(w)
    return [Float64(sum(w[bits+1] for bits in 0:2^E-1 if isodd(bits >> (e - 1)))) for e in 1:E], -Float64(top + log(sum(exp.(logs .- top))))
end
@testset "62 and 64: gates far from zero" begin
    @test edge_gates([1e8], [1.0;;], [1e8], [1.0;;]; blocks = [[1]], probability = 0.5).probability == [0.5]      # the data say nothing
    for (T, x, p) in ((F, 1f8, 0.6f0), (Float64, 1e17, 0.3))
        m, P = T[0, 0, 0, x], Matrix{T}(I, 4, 4)
        e = edge_gates(m, P, m, P; blocks = [[1], [2], [3]], probability = p)
        @test e.cov ≈ Diagonal([p, p, p, 1]) rtol = 1e-5                                    # a gated weight is 0 or has variance 1
        @test e.mean[4] == x
    end
    for seed in 1:12
        # a posterior from random data on random weights: means of size 1 and of size 1e4, blocks of one and two, one coordinate without a gate
        rng = Xoshiro(seed); B = [[1], [2, 3], [5]]; far = isodd(seed) ? 1e4 : 1.0; n = 5
        P = zeros(n, n); for b in (B..., [4]); M = randn(rng, length(b), length(b)); P[b, b] .= M * M' + I; end
        μ = far .* randn(rng, n); X = 0.3 .* randn(rng, 4, n) ./ (seed % 3 == 0 ? 1 : far); S = inv(Symmetric(inv(P) + X'X)); S = (S + S') / 2; m = μ + S * (X' * randn(rng, 4))
        p, shift = dense_gates(m, S, μ, P, B, 0.4)
        e = edge_gates(m, S, μ, P; blocks = B, probability = 0.4)
        @test e.probability ≈ p atol = 1e-6
        @test e.shift ≈ shift atol = 1e-6 rtol = 1e-9
        sampled = edge_gates(m, S, μ, P; blocks = B, probability = 0.4, maxexact = 0, sweeps = 4000, rng = Xoshiro(seed))
        @test !sampled.exact && maximum(abs, sampled.probability - p) < 0.06
    end
end

@testset "63: a rise of the objective is no step" begin
    r = fit_edge_gates([2.0], [0.5;;], [4.0], [1.0;;]; blocks = [[1]], learn = :probability, probability = 1e-8)
    @test issorted(r.trace; rev = true) && r.probability <= 1e-8
    for seed in 1:20                                                                       # also from starts near 0 and 1
        rng = Xoshiro(seed); n = 3; M = randn(rng, n, n); P = Matrix(Diagonal(1 .+ rand(rng, n))); S = inv(Symmetric(inv(P) + M'M)); m = 3 .* randn(rng, n)
        f = fit_edge_gates(m, S, zeros(n), P; blocks = [[1], [2], [3]], probability = (1e-9, 0.5, 1 - 1e-9)[mod1(seed, 3)], iters = 10^5)
        @test f.converged && issorted(f.trace; rev = true)
    end
end

@testset "65: the report's last objective is that of the result, $T" for T in (Float32, Float64)
    for method in (:scan, :sequential), (tol, start) in ((2, 0), (1e-6, 0), (1e-6, 3))
        r = smooth_trajectory(identity, X -> X .+ X .^ 2 ./ 10; Q = T[1;;], R = T[1;;], P0 = T[1;;], m0 = T[1], y = T[1 2], start = fill(T(start), 1, 2), tol, method)
        x = Float64.(vec(r.mean)); objective = ((x[1] - 1)^2 + (x[2] - x[1])^2 + sum(abs2, [1, 2] .- x .- x .^ 2 ./ 10)) / 2
        @test r.report.converged
        @test r.report.objective[end] ≈ objective rtol = 1e-5
    end
end

@testset "70: the odds of a gate where large terms cancel, $T" for T in (Float32, Float64)
    μ, m = T(2)^30, T(3) * T(2)^28
    e = edge_gates([m], T[9/16;;], [μ], T[1;;]; blocks = [[1]])
    @test only(e.probability) ≈ 3 / 7 && eltype(e.probability) == T && e.shift isa T
    for k in (T === Float32 ? (60, 120) : (60, 130, 500, 1000))     # beyond the 256 bits of a BigFloat, and beyond Float64 (91)
        @test only(edge_gates([T(3) * T(2)^(k - 2)], T[9/16;;], [T(2)^k], T[1;;]; blocks = [[1]]).probability) ≈ 3 / 7
    end
    # S = diag(s²) and m = sμ: the two quadratic forms are equal, and the odds are those of the determinants
    s = [3/4, 5/8, 1/2]; μ = [2.0^28, 2.0^29, -2.0^27]
    e = edge_gates(T.(s .* μ), T.(Matrix(Diagonal(s .^ 2))), T.(μ), Matrix{T}(I, 3, 3); blocks = [[1], [2, 3]], probability = 0.3)
    odds = 0.7 / 0.3 ./ [s[1], s[2] * s[3]]; @test e.probability ≈ 1 ./ (1 .+ odds)
    sampled = edge_gates(T.(s .* μ), T.(Matrix(Diagonal(s .^ 2))), T.(μ), Matrix{T}(I, 3, 3); blocks = [[1], [2, 3]], probability = 0.3, maxexact = 0, sweeps = 200)
    @test sampled.probability ≈ e.probability                       # the gates are independent here, so each conditional probability is the marginal one
end

@testset "71: the covariance over gates of a weight far away, $T" for T in (Float32, Float64)
    cov(x) = edge_gates(T[1, x], T[1 0.5; 0.5 1], T[0, x], T[2 0; 0 2]; blocks = [[1]]).cov
    @test cov(T === F ? 1f8 : 1e17) ≈ cov(zero(T)) rtol = 1e-5
    @test cov(zero(T))[2, 2] ≈ 0.9467 atol = 1e-4
end

@testset "72: the remainder of a mean counts in the distance of two beliefs, $T" for T in (Float32, Float64)
    x = T(1e6); u = eps(x); ng(e) = NormalGammaBelief(Val(:centred), T[2], T[1], [x], T[1], T[e])
    @test belief_distance(ng(0), ng(u / 4)) == u / 4 && belief_distance(ng(0), ng(0)) == 0
    @test Mycelium.relative_residual(ng(0), ng(u / 4), 0.0, 1e-3) ≈ u / 4 / (1e-3 * x) rtol = 1e-5
end

@testset "73: a rise within the tolerance is convergence" begin
    # EM started at its optimum: what changes is rounding
    for seed in 1:30
        rng = Xoshiro(seed); n = 3; M = randn(rng, n, n); P = Matrix(Diagonal(1 .+ rand(rng, n))); S = inv(Symmetric(inv(P) + M'M)); m = 3 .* randn(rng, n)
        f = fit_edge_gates(m, S, zeros(n), P; blocks = [[1], [2], [3]], tol = 0, iters = 3000)
        @test issorted(f.trace; rev = true)
        @test fit_edge_gates(m, S, zeros(n), P; blocks = [[1], [2], [3]], iters = 10^5).converged
    end
end
end
