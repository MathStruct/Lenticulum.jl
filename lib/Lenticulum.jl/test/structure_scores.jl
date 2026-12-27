# Structure scores (S6): Laplace's evidence against closed forms and dense quadrature, and the free energy
# of a prediction against dense Gaussian conditionals, on random models.
using Test, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, LuxCore, Random
using ADTypes, DifferentiationInterface, ForwardDiff, Zygote

ss_logn(x, m, C) = -(length(x) * log(2π) + logdet(Symmetric(C)) + dot(x - m, Symmetric(C) \ (x - m))) / 2
ss_prior(τ) = v -> -(length(v) * log(2π * τ^2) + sum(abs2, v) / τ^2) / 2

@testset "Laplace evidence: exact for a Gaussian posterior" begin
    for seed in 1:4
        rng = Xoshiro(seed); N, p = 12, rand(rng, 1:4)
        X, τ, σ2 = randn(rng, N, p), 0.5 + rand(rng), 0.3 + rand(rng)
        y = X * randn(rng, p) + sqrt(σ2) * randn(rng, N)
        F(w) = (N * log(2π * σ2) + sum(abs2, y - X * w) / σ2) / 2
        exact = -ss_logn(y, zeros(N), τ^2 * X * X' + σ2 * I)
        # at the least-squares fit, not the mode under the prior: the Newton step carries the difference
        for (ad, tol) in ((AutoForwardDiff(), 1e-8), (AutoZygote(), 1e-8), (nothing, 1e-5))
            e = laplace_evidence(F, X \ y; logprior = ss_prior(τ), ad)
            @test e.value ≈ exact atol = tol
            @test e.nparameters == p && e.decrement > 0
            @test e.hessian ≈ X'X / σ2 + I / τ^2 rtol = 1e-5
        end
    end
end

# n points x = A z + b + ε, one factor z per point, a precision per dimension
function ss_factor_graph(X, k; freeze = (), weight = 1, obs = i -> DataFactor(:y, X[:, i]))
    d, n = size(X); T = eltype(X)
    b = GraphBuilder()
    plate!(b, :pts, n; weight) do p, i
        variable!(p, :z, k); variable!(p, :x, d)
        factor!(p, :data, obs(i)); connect!(p, :data, :y, :x; direction = Emitting())
        factor!(p, :prior, GaussianPrior(:z, zeros(T, k), Matrix{T}(I, k, k))); connect!(p, :prior, :z, :z)
        factor!(p, :lik, GaussianFactor(k => d; noise = ones(T, d), learn_noise = :diagonal); freeze)
        connect!(p, :lik, :x, :z); connect!(p, :lik, :y, :x)
    end
    return build(b)
end
function ss_dense_nll(X, A, b, logprec)
    C = A * A' + Diagonal(exp.(-logprec))
    isposdef(Symmetric(C)) || return convert(eltype(C), Inf)      # a step of the search below can go too far
    return -sum(ss_logn(x, b, C) for x in eachcol(X))
end

@testset "Laplace evidence of a graph equals that of its closed-form likelihood" begin
    for seed in 1:3
        rng = Xoshiro(10 + seed); d, n = 3, 25
        X = randn(rng, d, 1) * randn(rng, 1, n) + 0.6 * randn(rng, d, n) .+ randn(rng, d)
        freeze = seed == 3 ? (:b,) : ()
        g = ss_factor_graph(X, 1; freeze); sched = plate_schedule(g)
        ps, st = LuxCore.initialparameters(rng, g), LuxCore.initialstates(rng, g)
        free = freeze == () ? (1:9) : [1, 2, 3, 7, 8, 9]              # A, b, log precisions
        lp = ss_prior(1.5)
        tree_prior(p) = lp(p.lik.A) + lp(p.lik.noise.log_precision) + (freeze == () ? lp(p.lik.b) : 0.0)
        full(v) = (w = Vector{eltype(v)}(LenticulumCore._flatten(ps.lik)); w[free] = v; w)
        F(v) = (w = full(v); ss_dense_nll(X, w[1:3], w[4:6], w[7:9]))
        # Newton's method on the closed form, from the generic start
        v = LenticulumCore._flatten(ps.lik)[free]
        J(v) = F(v) - lp(v)
        for _ in 1:200
            G, H = ForwardDiff.gradient(J, v), ForwardDiff.hessian(J, v)
            λ, U = eigen(Symmetric(H)); step = U * ((U' * G) ./ max.(abs.(λ), 1e-2)); t = 1.0
            while J(v - t * step) > J(v) && t > 1e-10; t /= 2; end
            v -= t * step
        end
        fitted = merge(ps, (lik = LenticulumCore._unflatten(full(v), ps.lik),))
        reference = laplace_evidence(F, v; logprior = lp, ad = AutoForwardDiff())
        H = ForwardDiff.hessian(J, v)
        @test reference.hessian ≈ H rtol = 1e-7
        @test reference.value ≈ J(v) - length(v) * log(2π) / 2 + logdet(Symmetric(H)) / 2 atol = 1e-6
        for (ad, tol) in ((AutoForwardDiff(), 1e-6), (AutoZygote(), 1e-6), (nothing, 1e-3))
            e = laplace_evidence(g, fitted, st; schedule = sched, logprior = tree_prior, ad)
            @test e.nparameters == length(free)
            @test e.free_energy ≈ F(v) rtol = 1e-10
            @test e.value ≈ reference.value atol = tol
            @test e.hessian ≈ H rtol = 100tol
        end
        # Float32, with the default steps, against the same Hessian
        g32 = ss_factor_graph(Float32.(X), 1; freeze)
        fitted32 = merge(fitted, (lik = LenticulumCore._unflatten(Float32.(full(v)), fitted.lik),))
        lp32(w) = -(length(w) * log(2 * Float32(π) * 2.25f0) + sum(abs2, w) / 2.25f0) / 2
        prior32(p) = lp32(p.lik.A) + lp32(p.lik.noise.log_precision) + (freeze == () ? lp32(p.lik.b) : 0.0f0)
        for (ad, tol) in ((AutoForwardDiff(), 5e-3), (AutoZygote(), 5e-3), (nothing, 3e-2))
            e = laplace_evidence(g32, fitted32, st; schedule = plate_schedule(g32), logprior = prior32, ad)
            @test e isa LaplaceEvidence{Float32}
            @test e.hessian ≈ H rtol = tol
            @test e.value ≈ reference.value atol = 5tol
        end
    end
end

@testset "Laplace evidence in Float32" begin
    for N in (20, 200, 2000)
        rng = Xoshiro(N); p = 3
        X = randn(rng, Float32, N, p); σ2, τ = 0.5f0, 1.0f0
        y = X * randn(rng, Float32, p) + sqrt(σ2) * randn(rng, Float32, N)
        F(w) = (N * log(2 * Float32(π) * σ2) + sum(abs2, y - X * w) / σ2) / 2
        lp(w) = -(length(w) * log(2 * Float32(π) * τ^2) + sum(abs2, w) / τ^2) / 2
        Xd, yd = Float64.(X), Float64.(y)
        exact = -ss_logn(yd, zeros(N), Xd * Xd' + 0.5I)
        for (ad, tol) in ((AutoForwardDiff(), 1e-2), (AutoZygote(), 1e-2), (nothing, 2e-2))
            e = laplace_evidence(F, X \ y; logprior = lp, ad)
            @test e isa LaplaceEvidence{Float32}
            @test e.hessian ≈ Xd'Xd / 0.5 + I rtol = 1e-2
            @test e.value ≈ exact atol = tol rtol = 1e-5
        end
    end
end

@testset "Laplace evidence approaches the exact evidence with more data" begin
    # x ~ N(0, a² + 1) with a ~ N(0, 1): two modes ±a, so the value is log 2 above the exact one.
    errors = map((80, 320, 1280, 5120)) do n
        s = 5.0n                                                          # Σ x²
        F(v) = (n * log(2π * (v[1]^2 + 1)) + s / (v[1]^2 + 1)) / 2
        lp = ss_prior(1.0)
        grid = range(-8, 8; length = 400_001)
        J = [F((a,)) - lp((a,)) for a in grid]
        exact = minimum(J) - log(sum(exp.(minimum(J) .- J)) * step(grid))
        fit = [2.0]
        for _ in 1:50                                                     # the mode under the prior
            h(v) = F(v) - lp(v)
            fit -= ForwardDiff.hessian(h, fit) \ ForwardDiff.gradient(h, fit)
        end
        laplace_evidence(F, fit; logprior = lp, ad = AutoForwardDiff()).value - log(2) - exact
    end
    @test all(abs.(errors[2:end]) .< abs.(errors[1:3]) ./ 3.2)           # O(1/N)
    @test abs(errors[end]) < 1e-3
end

@testset "Laplace evidence: refusals" begin
    rng = Xoshiro(3); X = randn(rng, 3, 10); lp = ss_prior(1.0)
    f(v) = sum(abs2, v)
    @test_throws UndefKeywordError laplace_evidence(f, [0.0])                                       # no prior
    @test_throws ArgumentError laplace_evidence(v -> -v[1]^2, [0.0]; logprior = v -> 0.0)            # a maximum
    @test_throws ArgumentError laplace_evidence(v -> (v[1] + v[2])^2, [0.0, 0.0]; logprior = v -> 0.0, ad = AutoForwardDiff())
    # two factors can be rotated without changing model or prior: a flat direction at every mode
    g = ss_factor_graph(randn(rng, 4, 2) * randn(rng, 2, 40) + 0.2randn(rng, 4, 40), 2; freeze = (:b,)); st = LuxCore.initialstates(rng, g)
    ps, _ = fit_em(g, LuxCore.initialparameters(rng, g), st; schedule = plate_schedule(g), iters = 3000, tol = 1e-12, accelerate = true)
    flat(p) = -sum(abs2, p.lik.A) * 0
    @test_throws ArgumentError laplace_evidence(g, ps, st; schedule = plate_schedule(g), logprior = flat, ad = AutoForwardDiff())
    @test_throws ArgumentError laplace_evidence(ss_factor_graph(X, 1; freeze = :all), LuxCore.initialparameters(rng, ss_factor_graph(X, 1; freeze = :all)),
        NamedTuple(); schedule = plate_schedule(g), logprior = flat)
end

# x (observed), y (the target), z latent, every factor a relation with free coefficients: not normalised
# in the data. Returns the graph and the joint's mean and covariance.
function ss_relation(rng, dx, dy, dz, x, y; frozen = false)
    k = dx + dy
    f = LinearConstraintFactor((x = dx, y = dy, z = dz), k; noise = 0.5)
    b = GraphBuilder(); variable!(b, :x, dx); variable!(b, :y, dy); variable!(b, :z, dz)
    factor!(b, :rel, f; freeze = frozen ? (:A,) : ())
    for v in (:x, :y, :z); connect!(b, :rel, v, v); end
    factor!(b, :pz, GaussianPrior(:z, zeros(dz), Matrix(1.0I, dz, dz))); connect!(b, :pz, :z, :z)
    factor!(b, :dx, DataFactor(:x, x)); connect!(b, :dx, :x, :x; direction = Emitting())
    factor!(b, :dy, DataFactor(:x, y)); connect!(b, :dy, :x, :y; direction = Emitting())
    return build(b)
end

@testset "predictive free energy: the normalised density of the targets" begin
    for seed in 1:5
        rng = Xoshiro(20 + seed); dx, dy, dz = rand(rng, 1:2), 1, rand(rng, 1:2); k = dx + dy
        x, y = randn(rng, dx), randn(rng, dy)
        A = (x = randn(rng, k, dx), y = randn(rng, k, dy), z = randn(rng, k, dz)); c = randn(rng, k)
        g = ss_relation(rng, dx, dy, dz, x, y); st = LuxCore.initialstates(rng, g)
        ps = merge(LuxCore.initialparameters(rng, g), (rel = (A = A, c = c),))
        # the relation A.x x + A.y y + A.z z = c + ε (sign from the factor itself): residual precision Λ
        r0 = A.x * x; Λ = inv(A.z * A.z' + 0.5I)
        P = A.y' * Λ * A.y
        predicted(s) = P \ (-A.y' * Λ * (r0 + s * c))
        value = predictive_free_energy(g, ps, st, :dy; schedule = tree_schedule)
        @test minimum(abs(value + ss_logn(y, predicted(s), inv(P))) for s in (-1, 1)) < 1e-9
        # it integrates to one over the target, which exp(-F) alone does not
        σ = sqrt(inv(P)[1]); centre = minimum(((abs(value + ss_logn(y, predicted(s), inv(P))), predicted(s)[1]) for s in (-1, 1)))[2]
        grid = range(centre - 9σ, centre + 9σ; length = 401)
        mass(h) = sum(exp(-h(ss_relation(rng, dx, dy, dz, x, [t]))) for t in grid) * step(grid)
        @test mass(gt -> predictive_free_energy(gt, ps, st, (:dy,); schedule = tree_schedule)) ≈ 1 atol = 1e-8
        F(gt, p) = (r = infer!(gt, tree_schedule(gt), p, st); first(scalar_free_energy(r[4], gt, p, r[3])))
        @test !isapprox(mass(gt -> F(gt, ps)), 1; atol = 1e-2)
        # a relation that gives up: the plain free energy of held-out data falls, the prediction gets worse
        weak = merge(ps, (rel = (A = map(a -> 1e-3 * a, A), c = zero(c)),))
        far = ss_relation(rng, dx, dy, dz, x, y .+ 3)
        @test F(far, weak) < F(far, ps)
        @test predictive_free_energy(g, weak, st, :dy; schedule = tree_schedule) > 6
        @test_throws ArgumentError laplace_evidence(g, ps, st; schedule = tree_schedule(g), logprior = p -> 0.0)
    end
end

@testset "predictive free energy on a plate, and refusals" begin
    rng = Xoshiro(31); d, n = 3, 6
    X = randn(rng, d, n)
    g = ss_factor_graph(X, 1; obs = i -> InputFactor(:y, i))
    ps = LuxCore.initialparameters(rng, g); st = with_data(g, LuxCore.initialstates(rng, g); data = X)
    θ = ps.lik
    nll = ss_dense_nll(X, θ.A, θ.b, θ.noise.log_precision)
    # every point is a target: a normalised model's prediction is its negative log likelihood
    @test predictive_free_energy(g, ps, st, :data; schedule = plate_schedule) ≈ nll rtol = 1e-10
    one = replica_name(:data, 2)
    @test predictive_free_energy(g, ps, st, one; schedule = flooding_schedule, sweeps = 8) ≈ ss_dense_nll(X[:, 2:2], θ.A, θ.b, θ.noise.log_precision) rtol = 1e-10
    # a weighted plate: the scaled prediction, for all replicas or none
    gw = ss_factor_graph(X, 1; weight = 3 // 2)
    @test predictive_free_energy(gw, ps, LuxCore.initialstates(rng, gw), :data; schedule = plate_schedule) ≈ 1.5nll rtol = 1e-10
    without = Mycelium._without_factors(gw, [replica_name(:data, i) for i in 1:n])
    pl, pg = only(plates(without)), only(plates(gw))
    @test pl.weight == 3 // 2 && pl.n == n
    @test [without.variables[v].name for v in pl.variables] == [gw.variables[v].name for v in pg.variables]
    @test [without.factors[f].name for f in pl.factors] == [replica_name(nm, i) for nm in (:prior, :lik), i in 1:n]
    @test all(e -> without.edges[pl.edges[e]].variable in pl.variables[:, e[2]] && without.edges[pl.edges[e]].factor in pl.factors[:, e[2]],
              CartesianIndices(pl.edges)) && length(pl.edges) == nedges(without)
    @test_throws ArgumentError predictive_free_energy(gw, ps, st, one; schedule = tree_schedule)
    @test_throws ArgumentError predictive_free_energy(g, ps, st, :nothing_here; schedule = plate_schedule)
    @test_throws ArgumentError predictive_free_energy(g, ps, st, :prior; schedule = plate_schedule)
    b = GraphBuilder(); variable!(b, :x, 1); variable!(b, :z, 1)
    factor!(b, :lik, LinearConstraintFactor((x = 1, z = 1), 1; noise = 0.5)); connect!(b, :lik, :x, :x; direction = Absorbing()); connect!(b, :lik, :z, :z)
    factor!(b, :d, DataFactor(:x, [0.0])); connect!(b, :d, :x, :x; direction = Emitting())
    h = build(b)
    @test_throws ArgumentError predictive_free_energy(h, LuxCore.initialparameters(rng, h), LuxCore.initialstates(rng, h), :d; schedule = tree_schedule)
end
