# L2: EM with a prior on the noise. Oracles: the free energy outside the cluster, which charges the prior by its own code,
# a zero gradient at the M-step, and the closed form for one prior over all data.
using Test, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, LuxCore, Random, ADTypes, DifferentiationInterface, ForwardDiff
using Mycelium: replica_name, Emitting

# y = A x + b + ε with a Gaussian prior on x, both with learned noise; only y is observed
function mn_graph(fx, fy, Y; clustered = true)
    N = size(Y, 2); b = GraphBuilder()
    for i in 1:N
        r(s) = replica_name(s, i)
        variable!(b, r(:x), 2); variable!(b, r(:y), 2)
        factor!(b, r(:dy), DataFactor(:y, Y[:, i])); connect!(b, r(:dy), :y, r(:y); direction = Emitting())
        factor!(b, r(:pr), fx; params = :pr); connect!(b, r(:pr), :x, r(:x))
        factor!(b, r(:gf), fy; params = :gf); connect!(b, r(:gf), :x, r(:x)); connect!(b, r(:gf), :y, r(:y))
    end
    g = build(b)
    return clustered ? cluster(as_plate(g, :pts, N), :pts, :c, [:pr, :gf]; params = :mix) : g
end
mn_data(N) = NamedTuple(replica_name(:dy, i) => NamedTuple() for i in 1:N)
function mn_store(g, ps, sched)
    s = MessageStore(g); foreach(_ -> sweep!(s, g, sched, ps, (;)), 1:6); return s
end

@testset "EM with a noise prior: $name" for (name, mode, prior) in (
        ("Wishart", :full, rng -> (R = randn(rng, 2, 2); WishartPrecisionPrior(2.3 + 4rand(rng), Matrix(Symmetric(R * R' + 0.3I))))),
        ("log-normal", :diagonal, rng -> LogNormalVariancePrior(randn(rng, 2), 0.2 .+ 2 .* rand(rng, 2))),
        ("log-normal, scalar arguments", :diagonal, rng -> LogNormalVariancePrior(randn(rng), 0.7)))
    for seed in 1:4
        rng = Xoshiro(seed); N = 6; Y = randn(rng, 2, N) .* [2.0, 0.5] .+ [1.0, -1.0]
        fx = GaussianPrior(:x, randn(rng, 2), Matrix(1.0I, 2, 2); learn_noise = mode, noise_prior = prior(rng))
        fy = GaussianFactor(2 => 2; noise = 0.5, learn_noise = mode, noise_prior = prior(rng))
        inner = (pr = LuxCore.initialparameters(rng, fx), gf = merge(LuxCore.initialparameters(rng, fy), (A = randn(rng, 2, 2),)))
        gc, gu = mn_graph(fx, fy, Y), mn_graph(fx, fy, Y; clustered = false)
        pc, pu = merge(mn_data(N), (mix = inner,)), merge(mn_data(N), inner)
        s = mn_store(gc, pc, plate_schedule(gc)); u = mn_store(gu, pu, SequentialSchedule(all_tasks(gu)))
        F = first(scalar_free_energy(s, gc, pc, (;)))
        @test F ≈ first(scalar_free_energy(u, gu, pu, (;))) rtol = 1e-10
        # the M-step minimises the free energy with the beliefs held. Its noise is the root, for the residual
        # covariance S about the new A and b, of the gradient of ½(log|Q| + tr Q⁻¹S) + the prior's penalty
        stats = moment_statistics(s, gc, pc, (;)); p1 = em_step(s, gc, pc, (;)).mix
        S = let m = stats[(:mix, :pr)][2], μ = fx.μ
            (m.S[:, :, 1] .- m.m[:, 1] * μ' .- μ * m.m[:, 1]' .+ m.n[1] .* (μ * μ')) ./ m.n[1]
        end
        function objective(v)
            p = LenticulumCore._unflatten(v, p1.pr)
            P, ld = Lenticulum._noise_metrics(fx.noise_learning, fx.Σ, p)
            return (ld + tr(P * S)) / 2 + Lenticulum._noise_penalty(fx.noise_learning.prior, P, ld)
        end
        v = LenticulumCore._flatten(p1.pr)
        @test norm(ForwardDiff.gradient(objective, v)) < 1e-9 * (1 + norm(S))
        @test all(objective(v .+ 0.1 .* randn(rng, length(v))) > objective(v) for _ in 1:20)
        # EM does not raise the free energy, and ends where its gradient vanishes, for A, b and both covariances
        p, Fs, sf = fit_em(gc, pc, (;); schedule = plate_schedule(gc), iters = 3000, tol = 1e-13, accelerate = true)
        @test all(diff(Fs) .<= 1e-8) && Fs[end] < F
        G = free_energy_gradient(sf, gc, p, (;); ad = AutoForwardDiff()).mix
        @test maximum(abs, LenticulumCore._flatten(G)) < 1e-4
    end
end

@testset "one noise prior over N tied factors (per_replica)" begin
    rng = Xoshiro(5); N = 7; X = randn(rng, 2, N) .* [1.5, 0.4]; μ = [0.2, -0.1]
    function points(f; weight = 1)
        b = GraphBuilder()
        for i in 1:N
            r(s) = replica_name(s, i)
            variable!(b, r(:x), 2); factor!(b, r(:dx), DataFactor(:x, X[:, i])); connect!(b, r(:dx), :x, r(:x); direction = Emitting())
            factor!(b, r(:pr), f; params = :pr); connect!(b, r(:pr), :x, r(:x))
        end
        return cluster(as_plate(build(b), :pts, N), :pts, :c, [:pr]; params = :mix)
    end
    step(f) = (g = points(f); ps = merge(NamedTuple(replica_name(:dx, i) => (;) for i in 1:N), (mix = (pr = LuxCore.initialparameters(rng, f),),));
        noise_covariance(f, em_step(mn_store(g, ps, plate_schedule(g)), g, ps, (;)).mix.pr))
    T = (X .- μ) * (X .- μ)'
    w = WishartPrecisionPrior(4.5, [0.8 0.1; 0.1 0.6])
    # `noise.md`: the precision (N + ν − d − 1)(T + V⁻¹)⁻¹
    @test step(GaussianPrior(:x, μ, Matrix(1.0I, 2, 2); learn_noise = true, noise_prior = per_replica(w, N))) ≈ (T + inv(w.scale)) ./ (N + 4.5 - 3) rtol = 1e-10
    @test step(GaussianPrior(:x, μ, Matrix(1.0I, 2, 2); learn_noise = true, noise_prior = w)) ≈ (T ./ N + inv(w.scale)) ./ 2.5 rtol = 1e-10
    ln = LogNormalVariancePrior([0.3, -0.4], [0.5, 0.9])
    q = diag(step(GaussianPrior(:x, μ, Matrix(1.0I, 2, 2); learn_noise = :diagonal, noise_prior = per_replica(ln, N))))
    # one prior: N/2 (u + s e⁻ᵘ) + u + (u − m)²/2σ² is stationary in u = log q
    @test norm(@.(N / 2 - $diag(T) / (2q) + 1 + (log(q) - ln.logmean) / ln.logstd^2)) < 1e-9
    # n shares are the prior up to a constant
    for (p, at) in ((w, () -> (R = randn(rng, 2, 2); R * R' + 0.1I)), (ln, () -> Matrix(Diagonal(0.1 .+ rand(rng, 2)))))
        pen(p, P) = Lenticulum._noise_penalty(p, P, -logdet(P))
        gap(P) = N * pen(per_replica(p, N), P) - pen(p, P)
        @test gap(at()) ≈ gap(at()) rtol = 1e-9
    end
    @test_throws ArgumentError per_replica(w, 0)
    @test per_replica(WishartPrecisionPrior(5f0, Matrix{Float32}(I, 2, 2)), 3) isa WishartPrecisionPrior{Float32,Matrix{Float32}}
    @test per_replica(LogNormalVariancePrior(0f0, 1f0), 3) isa LogNormalVariancePrior{Float32,Float32}
end

@testset "noise priors in EM: refusals, frozen noise, Lambert's function" begin
    rng = Xoshiro(2); Y = randn(rng, 2, 3)
    run(fx, freeze = nothing) = begin
        g = mn_graph(fx, GaussianFactor(2 => 2; noise = 0.5), Y)
        ps = merge(mn_data(3), (mix = (pr = LuxCore.initialparameters(rng, fx), gf = (A = randn(rng, 2, 2), b = zeros(2))),))
        em_step(mn_store(g, ps, plate_schedule(g)), g, ps, (;))
    end
    # no minimum with df ≤ dimension on every node
    @test_throws "raise df" run(GaussianPrior(:x, zeros(2), Matrix(1.0I, 2, 2); learn_noise = true, noise_prior = WishartPrecisionPrior(1.5, Matrix(1.0I, 2, 2))))
    fx = GaussianPrior(:x, zeros(2), Matrix(1.0I, 2, 2); learn_noise = true, noise_prior = WishartPrecisionPrior(1.5, Matrix(1.0I, 2, 2)))
    st = MomentStats([:x], [2], [1.0], zeros(2, 1), ones(2, 2, 1)); ps = LuxCore.initialparameters(rng, fx)
    @test m_step(fx, st, ps, ((:noise,),)) === nothing
    # tied priors with other means or noise priors do not pool
    sig(μ, p) = MyceliumLearning.m_step_signature(GaussianPrior(:x, μ, Matrix(1.0I, 2, 2); learn_noise = true, noise_prior = p))
    W(ν) = WishartPrecisionPrior(ν, Matrix(1.0I, 2, 2))
    @test isequal(sig([0.0, 1.0], W(4.0)), sig([0.0, 1.0], W(4.0)))
    @test !isequal(sig([0.0, 1.0], W(4.0)), sig([0.0, 2.0], W(4.0))) && !isequal(sig([0.0, 1.0], W(4.0)), sig([0.0, 1.0], W(5.0)))
    for T in (Float64, Float32), l in T.([-80, -5, -1, 0, 0.9, 1, 1.1, 5, 80, 1e4])
        w = Lenticulum._lambertw_exp(l)
        @test w isa T && w > 0 && abs(w + log(w) - l) <= 8eps(T) * max(1, abs(l))
    end
    @test isfinite(Lenticulum._lambertw_exp(-1e6))
end
