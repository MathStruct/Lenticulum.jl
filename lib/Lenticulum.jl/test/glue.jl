# U5: SumFactor and FunctionFactor. Oracles: the dense joint Gaussian of a tree; HardConstraintFactor with the
# coefficients as parameters; the density of a transformed variable; roots found by hand.
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, LuxCore, Random
using LenticulumCore: DiracBelief, TrivialBelief, ExtendedGaussian, extended

gl_spd(rng, n) = (M = randn(rng, n, n); Matrix(Symmetric(M * M' + 0.3I)))
gl_msg(f, t, inputs, prior = TrivialBelief()) = first(Mycelium.factor_message(f, t, nothing, inputs, prior, (;), (;)))
gl_F(f, msgs) = sum(values(first(Mycelium.local_free_energy(f, msgs, (;), (;))).parts))
gl_nll(x, m, S) = (dot(x - m, S \ (x - m)) + logdet(S) + length(x) * log(2π)) / 2

# priors on the terms, and y = Σ wᵢ xᵢ (or g(x)) seen through a noisy measurement of y, or as data
function gl_graph(f, xs, priors, y, R)
    b = GraphBuilder(); factor!(b, :f, f); ny = length(y)
    for (c, (m, S)) in zip(xs, priors)
        variable!(b, c, length(m)); connect!(b, :f, c, c)
        factor!(b, Symbol(:p, c), GaussianPrior(:x, m, S)); connect!(b, Symbol(:p, c), :x, c)
    end
    variable!(b, :y, ny); connect!(b, :f, :y, :y)
    factor!(b, :obs, R === nothing ? DataFactor(:x, y) : GaussianPrior(:x, y, R))
    R === nothing ? connect!(b, :obs, :x, :y; direction = Emitting()) : connect!(b, :obs, :x, :y)
    return build(b)
end
function gl_run(g; kw...)
    ps, st = LuxCore.setup(Xoshiro(0), g)
    marg, rep, _, s = infer!(g, tree_schedule(g), ps, st; kw...)
    return marg, first(scalar_free_energy(s, g, ps, st)), rep
end

@testset "SumFactor in a tree equals the dense joint" begin
    for seed in 1:12
        rng = Xoshiro(seed); n, d = rand(rng, 1:3), rand(rng, 1:3); xs = (:a, :b, :c)[1:n]
        weights = rand(rng, Any[nothing, :mean, Tuple(randn(rng, n) .+ 0.1)])
        w = weights === nothing ? ones(n) : weights === :mean ? fill(1 / n, n) : collect(weights)
        f = SumFactor(:y, xs, d; weights)
        priors = [(randn(rng, d), gl_spd(rng, d)) for _ in 1:n]; y = randn(rng, d)
        R = isodd(seed) ? nothing : gl_spd(rng, d)
        marg, F, rep = gl_run(gl_graph(f, xs, priors, y, R))
        @test rep.converged
        my = sum(w[i] * priors[i][1] for i in 1:n); Sy = sum(w[i]^2 * priors[i][2] for i in 1:n) .+ (R === nothing ? zeros(d, d) : R)
        @test F ≈ gl_nll(y, my, Sy) rtol = 1e-8
        for (i, c) in enumerate(xs)
            m, S = priors[i]; K = w[i] * S / Sy
            @test belief_mean(marg[c]) ≈ m + K * (y - my) atol = 1e-7
            @test belief_cov(marg[c]) ≈ S - w[i] * K * S atol = 1e-7
        end
    end
    # points: a term from the total and the others; the average; nothing known about one other term
    f = SumFactor(:y, (:a, :b), 2; weights = (1, -1))
    p(x) = DiracBelief(x)
    m = gl_msg(f, :b, (a = p([3.0, 1.0]), y = p([1.0, 5.0])))
    @test m.μ ≈ [2.0, -4.0] && iszero(m.Σ) && size(m.D, 2) == 0
    @test size(gl_msg(f, :b, (y = p([1.0, 5.0]),)).D, 2) == 2
    @test gl_msg(SumFactor(:y, (:a, :b), 1; weights = :mean), :y, (a = p([1f0]), b = p([2f0]))).μ == [1.5f0]
    @test eltype(gl_msg(SumFactor(:y, (:a, :b), 1; weights = (0.1, 0.2)), :y, (a = p([1f0]), b = p([2f0]))).μ) === Float32
    @test_throws ArgumentError SumFactor(:y, (), 1)
    @test_throws ArgumentError SumFactor(:y, (:y,), 1)
    @test_throws ArgumentError SumFactor(:y, (:a,), 0)
    @test_throws ArgumentError SumFactor(:y, (:a, :b), 1; weights = (1, 0))
    @test_throws ArgumentError SumFactor(:y, (:a, :b), 1; weights = (1,))
end

@testset "FunctionFactor: an affine map is exact" begin
    for seed in 1:12
        rng = Xoshiro(seed); nx, ny = rand(rng, 1:3), rand(rng, 1:3); A, b = randn(rng, ny, nx), randn(rng, ny)
        R = ny > nx || isodd(seed) ? gl_spd(rng, ny) : nothing        # data on y need A of full row rank
        f = FunctionFactor(x -> A * x + b, nx => ny; jacobian = iseven(seed ÷ 2) ? (_ -> A) : nothing)
        m, S = randn(rng, nx), gl_spd(rng, nx); y = randn(rng, ny)
        marg, F, rep = gl_run(gl_graph(f, (:x,), [(m, S)], y, R); maxsweeps = 20)
        Sy = A * S * A' .+ (R === nothing ? zeros(ny, ny) : R); K = S * A' / Sy
        @test rep.converged
        @test F ≈ gl_nll(y, A * m + b, Sy) rtol = 1e-6
        @test belief_mean(marg.x) ≈ m + K * (y - A * m - b) atol = 1e-5
        @test belief_cov(marg.x) ≈ S - K * A * S atol = 1e-5
    end
end

@testset "FunctionFactor: nonlinear maps" begin
    g(x) = [x[1] * cos(x[2]), x[1] * sin(x[2])]
    J(x) = [cos(x[2]) -x[1]*sin(x[2]); sin(x[2]) x[1]*cos(x[2])]
    for seed in 1:6
        rng = Xoshiro(seed); x = [1 + rand(rng), rand(rng)]; S = 0.01 * gl_spd(rng, 2)
        f = FunctionFactor(g, 2 => 2; jacobian = J, method = Linearization(iterations = 12))
        # a point goes forwards exactly; a Gaussian by the linear model
        m = gl_msg(f, :y, (x = DiracBelief(x),)); @test m.μ ≈ g(x) && norm(m.Σ) < 1e-12
        m = gl_msg(f, :y, (x = Gaussian(x, S),)); @test m.μ ≈ g(x) && isapprox(m.Σ, J(x) * S * J(x)'; rtol = 1e-8)
        # backwards from a point the iterations solve g(x) = y, from a cavity nearby or from x0
        near = x .+ 0.1 .* randn(rng, 2)
        m = gl_msg(f, :x, (y = DiracBelief(g(x)),), Gaussian(near, S)); @test m.μ ≈ x rtol = 1e-9
        f0 = FunctionFactor(g, 2 => 2; x0 = near, method = Linearization(iterations = 12))     # difference Jacobian
        m = gl_msg(f0, :x, (y = DiracBelief(g(x)),)); @test m.μ ≈ x rtol = 1e-7
        # one equation in two unknowns: with a prior the most probable point of {x : g(x) = y}; without, a point of the set
        u = normalize(randn(rng, 2)); o = near .- (1.7 + 0.7rand(rng)) .* u; h(x) = [sum(abs2, x - o)]; closest = o .+ 2 .* (near - o) ./ norm(near - o)      # a circle about o
        # x starts within 0.4 of a circle of radius 2; from far away the iteration need not converge
        fh = FunctionFactor(h, 2 => 1; jacobian = x -> 2(x - o)', x0 = near, method = Linearization(iterations = 60))
        P = Gaussian(near, 0.3 * Matrix(1.0I, 2, 2)); q = Mycelium.combine(P, gl_msg(fh, :x, (y = DiracBelief([4.0]),), P))
        @test belief_mean(q) ≈ closest rtol = 1e-6
        free = gl_msg(fh, :x, (y = DiracBelief([4.0]),))
        @test size(free.D, 2) == 1
        @test free.D * (free.D' * closest) .+ free.μ ≈ closest rtol = 1e-6            # reached along the radius from x0, the tangent there
        @test abs(dot(free.D, closest - o)) < 1e-5
        # the limit of NonlinearFactor as its noise vanishes, messages and free energy
        fn = NonlinearFactor(g, 2 => 2; jacobian = J, noise = 1e-9); f1 = FunctionFactor(g, 2 => 2; jacobian = J)
        By, Bx = Gaussian(g(near), 0.02 * gl_spd(rng, 2)), Gaussian(x, S)
        a, b = gl_msg(f1, :x, (y = By,), Bx), first(Mycelium.factor_message(fn, :x, nothing, (y = By,), Bx, (;), (;)))
        @test a.μ ≈ belief_mean(b) rtol = 1e-5
        @test a.Σ ≈ belief_cov(b) rtol = 1e-5
        @test gl_F(f1, (x = Bx, y = By)) ≈ gl_F(fn, (x = Bx, y = By)) rtol = 1e-5
    end
    # the density of y = exp(x) at a point, x ~ N(m, s²), linearised at x = log y, is exact
    m, s, y = 0.3, 0.7, 2.1
    f = FunctionFactor(x -> exp.(x), 1 => 1; jacobian = x -> Matrix(Diagonal(exp.(x))))
    exact = gl_nll([log(y)], [m], fill(s^2, 1, 1)) + log(y)
    @test gl_nll([y], [exp(log(y)) + y * (m - log(y))], fill((y * s)^2, 1, 1)) ≈ exact       # the linear model at log y
    marg, F, _ = gl_run(gl_graph(f, (:x,), [([m], fill(s^2, 1, 1))], [y], nothing); maxsweeps = 20)
    @test belief_mean(marg.x) ≈ [m + (y - exp(m)) / exp(m)] rtol = 1e-9       # one linearisation, at the prior's mean
    @test F ≈ gl_nll([y], [exp(m)], fill((exp(m) * s)^2, 1, 1)) rtol = 1e-9
    # `iterations` counts the linearisations: Newton steps for exp(x) = y from x0 = 0
    for k in 1:3
        n = FunctionFactor(x -> exp.(x), 1 => 1; jacobian = x -> Matrix(Diagonal(exp.(x))), x0 = [0.0], method = Linearization(iterations = k))
        @test only(gl_msg(n, :x, (y = DiracBelief([y]),)).μ) ≈ foldl((x, _) -> x + (y - exp(x)) / exp(x), 1:k; init = 0.0)
    end
    # nothing known, no x0; a contradiction; refusals
    @test gl_msg(f, :y, (x = TrivialBelief(),)) isa TrivialBelief && gl_msg(f, :x, (y = DiracBelief([1.0]),)) isa TrivialBelief
    @test_throws ArgumentError gl_msg(FunctionFactor(x -> [x[1], x[1]], 1 => 2; x0 = [0.0]), :x, (y = DiracBelief([1.0, 2.0]),))
    @test_throws "Linearization" FunctionFactor(identity, 1 => 1; method = Unscented())
    @test_throws "no noise" FunctionFactor(identity, 1 => 1; noise = 0.1)
    @test_throws ArgumentError gl_msg(f, :z, (;))
    @test residual(f, [0.0], [3.0]) ≈ [2.0]
end
