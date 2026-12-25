# Hyperparameters by the evidence (L8): the M-step of a single variance for a prior and for the noise,
# against the dense evidence of Bayesian linear regression and MacKay's conditions at its maximum.
using Test, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, LuxCore, Random, JLArrays, Adapt
using ADTypes, DifferentiationInterface, ForwardDiff, Zygote
using Mycelium: marginal

# y = X w + ε, w ~ N(0, Λ⁻¹), ε ~ N(0, I/β); the weights are the variable
function ev_graph(X, y; prior = :isotropic, noise = :isotropic)
    N, p = size(X)
    b = GraphBuilder(); variable!(b, :w, p); variable!(b, :y, N)
    factor!(b, :prior, GaussianPrior(:w, zeros(p), Matrix(1.0I, p, p); learn_noise = prior))
    factor!(b, :lik, GaussianFactor(p => N; noise = 1.0, learn_noise = noise); freeze = ((:A,), (:b,)))
    factor!(b, :data, DataFactor(:y, y))
    connect!(b, :prior, :w, :w); connect!(b, :lik, :x, :w); connect!(b, :lik, :y, :y); connect!(b, :data, :y, :y; direction = Emitting())
    return cluster(build(b), :m, [:prior, :lik])
end
function ev_params(g, X; α = nothing, β = nothing)
    ps = LuxCore.initialparameters(Xoshiro(0), g)
    lik = merge(ps.m.lik, (A = X, b = zeros(size(X, 1))))
    β === nothing || (lik = merge(lik, (noise = (log_precision = [log(β)],),)))
    prior = α === nothing ? ps.m.prior : (noise = (log_precision = log.(vcat(α)),),)
    return merge(ps, (m = merge(ps.m, (; prior, lik)),))
end
function ev_dense(X, y, α, β)                          # −log N(y; 0, X Λ⁻¹ Xᵀ + I/β)
    C = Symmetric(X * Diagonal(inv.(α .* ones(size(X, 2)))) * X' + I / β)
    return (length(y) * log(2π) + logdet(C) + dot(y, C \ y)) / 2
end
ev_free(g, ps) = (r = infer!(g, tree_schedule(g), ps, LuxCore.initialstates(Xoshiro(0), g)); first(scalar_free_energy(r[4], g, ps, r[3])))

@testset "the evidence of a shared precision (random)" begin
    for seed in 1:4
        rng = Xoshiro(seed); N, p = 15, rand(rng, 2:4)
        X = randn(rng, N, p); y = X * (0.7 .* randn(rng, p)) + 0.5 .* randn(rng, N)
        g = ev_graph(X, y); st = LuxCore.initialstates(rng, g)
        @test LuxCore.parameterlength(GaussianPrior(:w, zeros(p), Matrix(1.0I, p, p); learn_noise = :isotropic)) == 1
        for (α, β) in ((1.0, 1.0), (exp(randn(rng)), exp(randn(rng))))
            @test ev_free(g, ev_params(g, X; α, β)) ≈ ev_dense(X, y, α, β) rtol = 1e-10
        end
        # the gradient in the two log precisions
        ps = ev_params(g, X; α = 0.6, β = 2.0)
        s = last(infer!(g, tree_schedule(g), ps, st))
        ref = ForwardDiff.gradient(v -> ev_dense(X, y, exp(v[1]), exp(v[2])), [log(0.6), log(2.0)])
        for ad in (nothing, AutoForwardDiff(), AutoZygote())
            G = free_energy_gradient(s, g, ps, st; ad).m
            @test [G.prior.noise.log_precision; G.lik.noise.log_precision] ≈ ref rtol = 1e-5
            @test all(iszero, G.lik.A)
        end
        # one EM step is the closed form: α' = p / E|w|², β' = N / E|y − Xw|²
        Σ = inv(Symmetric(0.6I + 2.0 * X'X)); m = 2.0 * Σ * X' * y
        new = em_step(s, g, ps, st).m
        @test exp(only(new.prior.noise.log_precision)) ≈ p / (dot(m, m) + tr(Σ)) rtol = 1e-9
        @test exp(only(new.lik.noise.log_precision)) ≈ N / (sum(abs2, y - X * m) + tr(X * Σ * X')) rtol = 1e-9
        @test new.lik.A == X
        # at the maximum MacKay's conditions hold: with γ = p − α tr Σ, α = γ/|m|² and β = (N − γ)/|y − X m|²
        fit, Fs = fit_em(g, ps, st; schedule = tree_schedule(g), iters = 5000, tol = 1e-13)
        @test all(diff(Fs) .< 1e-9)
        α, β = exp(only(fit.m.prior.noise.log_precision)), exp(only(fit.m.lik.noise.log_precision))
        if α < 1e4                                    # otherwise the evidence prefers no weights at all
            Σ = inv(Symmetric(α * I + β * X'X)); m = β * Σ * X' * y; γ = p - α * tr(Σ)
            @test α ≈ γ / dot(m, m) rtol = 1e-4
            @test β ≈ (N - γ) / sum(abs2, y - X * m) rtol = 1e-4
            @test maximum(abs, ForwardDiff.gradient(v -> ev_dense(X, y, exp(v[1]), exp(v[2])), [log(α), log(β)])) < 1e-3
        end
        @test last(Fs) <= minimum(ev_dense(X, y, exp(a), exp(b)) for a in -4:0.5:6, b in -4:0.5:6) + 1e-6
    end
end

@testset "one precision per weight finds the irrelevant ones" begin
    rng = Xoshiro(7); N = 60
    X = randn(rng, N, 5); y = X[:, 1:2] * [1.5, -1.0] + 0.3 .* randn(rng, N)
    g = ev_graph(X, y; prior = :diagonal); st = LuxCore.initialstates(rng, g)
    fit, Fs = fit_em(g, ev_params(g, X), st; schedule = tree_schedule(g), iters = 2000, tol = 1e-12)
    α = exp.(fit.m.prior.noise.log_precision)
    @test last(Fs) ≈ ev_dense(X, y, α, exp(only(fit.m.lik.noise.log_precision))) rtol = 1e-9
    @test maximum(α[1:2]) < 5 && minimum(α[3:5]) > 20
end

@testset "a shared variance: M-step pooled over dimensions, Float32, devices, refusals" begin
    rng = Xoshiro(3); n = 30; X = [0.9, -0.5, 1.2] * randn(rng, 1, n) + 0.5 .* randn(rng, 3, n)
    # probabilistic PCA (Tipping & Bishop): the maximum is known in closed form
    fa = GaussianFactor(1 => 3; noise = 1.0, learn_noise = :isotropic)
    b = GraphBuilder()
    plate!(b, :pts, n) do p, i
        variable!(p, :z, 1); variable!(p, :x, 3)
        factor!(p, :data, DataFactor(:y, X[:, i])); connect!(p, :data, :y, :x; direction = Emitting())
        factor!(p, :prior, GaussianPrior(:z, 0.0, 1.0)); connect!(p, :prior, :z, :z)
        factor!(p, :lik, fa); connect!(p, :lik, :x, :z); connect!(p, :lik, :y, :x)
    end
    g = cluster(build(b), :pts, :c, [:prior, :lik]; params = :m)
    fit, _ = fit_em(g, LuxCore.initialparameters(rng, g), LuxCore.initialstates(rng, g); schedule = plate_schedule(g), iters = 5000, tol = 1e-13)
    λ = eigvals(Symmetric((X .- sum(X; dims = 2) / n) * (X .- sum(X; dims = 2) / n)' / n))
    @test exp(-only(fit.m.lik.noise.log_precision)) ≈ (λ[1] + λ[2]) / 2 rtol = 1e-6
    @test norm(fit.m.lik.A)^2 ≈ λ[3] - (λ[1] + λ[2]) / 2 rtol = 1e-6
    @test noise_covariance(fa, fit.m.lik) ≈ (λ[1] + λ[2]) / 2 * I rtol = 1e-6
    # Float32 stays Float32, and a device covariance gives the host's
    f32 = GaussianPrior(:w, zeros(Float32, 3), Matrix{Float32}(2I, 3, 3); learn_noise = :isotropic)
    p32 = LuxCore.initialparameters(rng, f32)
    @test p32.noise.log_precision isa Vector{Float32} && length(p32.noise.log_precision) == 1
    @test noise_covariance(f32, p32) ≈ 2I && eltype(noise_covariance(f32, p32)) == Float32
    fj, pj = Adapt.adapt(JLArray, f32), Adapt.adapt(JLArray, p32)
    m = GaussianBelief(Float32[1, 2, 3], Matrix{Float32}(I, 3, 3))
    host = first(local_free_energy(f32, (w = m,), p32, NamedTuple()))
    dev = first(local_free_energy(fj, (w = Adapt.adapt(JLArray, m),), pj, NamedTuple()))
    @test LenticulumCore.scalarise(LenticulumCore.scalarisation(f32), host) ≈ LenticulumCore.scalarise(LenticulumCore.scalarisation(f32), dev) rtol = 1e-5
    @test_throws ArgumentError GaussianPrior(:w, zeros(2), [1.0 0; 0 2]; learn_noise = :isotropic)
    @test_throws ArgumentError GaussianPrior(:w, zeros(2), [1.0 0.5; 0.5 1]; learn_noise = :isotropic)
    @test_throws ArgumentError GaussianPrior(:w, zeros(2), [1.0 0; 0 1]; learn_noise = :isotropic, noise_prior = LogNormalVariancePrior(0.0, 1.0))
    @test_throws ArgumentError GaussianPrior(:w, zeros(2), [1.0 0; 0 1]; learn_noise = :shared)
end
