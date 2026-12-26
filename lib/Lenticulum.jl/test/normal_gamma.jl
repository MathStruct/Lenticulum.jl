# A mean and a variance shared by a plate (U4). Oracles: numerical integration over (μ, log λ), and the textbook update of the Normal–Gamma posterior.
using Test, Lenticulum, Mycelium, LenticulumCore, LinearAlgebra, Random, ForwardDiff

# log ∫∫ of the unnormalised prior × likelihood, and the posterior means of μ and σ², one dimension, on a grid in log λ and (μ − m)√(κλ)
function ng_integral(x, m0, κ0, a, r)
    k = length(x); κ = κ0 + k; m = (κ0 * m0 + sum(x; init = 0.0)) / κ; A = a + k / 2          # only to place the grid
    c = log(A / (r + (sum(abs2, x .- m; init = 0.0) + κ0 * (m - m0)^2) / 2)); ls = range(c - 16 / sqrt(A), c + 8 / sqrt(A), 1201); us = range(-9, 9, 201)
    terms = [(λ = exp(l); μ = m + u / sqrt(κ * λ);
        (a * l - r * λ + (l - κ0 * λ * (μ - m0)^2) / 2 + k * (l - log(2π)) / 2 - λ * sum(abs2, x .- μ; init = 0.0) / 2 - (log(κ) + l) / 2, μ, 1 / λ)) for l in ls, u in us]
    top = maximum(first, terms); w = [exp(t[1] - top) for t in terms]; Z = sum(w)
    return (; logZ = log(Z * step(ls) * step(us)) + top, mean = sum(w .* getindex.(terms, 2)) / Z, variance = sum(w .* getindex.(terms, 3)) / Z)
end
ng_grid(x, prior...) = (o = ng_integral(x, prior...); merge(o, (; logZ = o.logZ - ng_integral(Float64[], prior...).logZ)))

@testset "shared_normal_plate!: posterior and evidence against integration (random)" begin
    for seed in 1:8
        rng = Xoshiro(seed); d, n = rand(rng, 1:3), rand(rng, 1:12); X = randn(rng, d, n) .* (0.5 .+ rand(rng, d)) .+ 3randn(rng, d)
        prior = (mean = randn(rng, d), count = 0.2 .+ rand(rng, d), shape = 2.5 .+ rand(rng, d), rate = 0.5 .+ rand(rng, d))
        b = GraphBuilder(); shared_normal_plate!(b, :bn, X; prior)
        # and an observation that is still unknown
        variable!(b, :new, d); factor!(b, :next, SharedNormalFactor(d)); connect!(b, :next, :x, :new; direction = Bidirectional()); connect!(b, :next, :shared, :bn; direction = Bidirectional())
        g = validate(build(b)); ps, st = LenticulumCore.LuxCore.setup(rng, g); marg, _, st, store = infer!(g, tree_schedule(g), ps, st)
        o = [ng_grid(X[i, :], prior.mean[i], prior.count[i], prior.shape[i], prior.rate[i]) for i in 1:d]
        q = marg[:bn]; s = shared_moments(q)
        @test s.mean ≈ getfield.(o, :mean) rtol = 1e-6 atol = 1e-8
        @test s.variance ≈ getfield.(o, :variance) rtol = 1e-4
        @test first(scalar_free_energy(store, g, ps, st)) ≈ -sum(getfield.(o, :logZ)) rtol = 1e-6
        # the new observation: mean μ, variance E σ² (1 + 1/count)
        @test belief_mean(marg[:new]) ≈ s.mean && diag(belief_cov(marg[:new])) ≈ s.variance .* (1 .+ 1 ./ (prior.count .+ n))
        t = predictive(q); @test t.scale .^ 2 .* t.dof ./ (t.dof .- 2) ≈ diag(belief_cov(marg[:new]))
    end
end

@testset "NormalGammaBelief: algebra, density, entropy, Float32, refusals" begin
    rng = Xoshiro(1); r(d) = NormalGammaBelief(randn(rng, d), 0.5 .+ rand(rng, d), 1.5 .+ rand(rng, d), 0.5 .+ rand(rng, d)); point() = (randn(rng, 2), 0.1 .+ rand(rng, 2))
    a, b, c = r(2), r(2), r(2); same(x, y) = belief_distance(x, y) < 1e-12
    @test same(combine(a, b), combine(b, a)) && same(combine(combine(a, b), c), combine(a, combine(b, c)))
    # densities multiply, up to one constant; a damped message is a geometric mean
    p, q = point(), point(); ld = belief_logdensity
    @test ld(combine(a, b), p) - ld(combine(a, b), q) ≈ ld(a, p) + ld(b, p) - ld(a, q) - ld(b, q)
    h = Mycelium.damp(a, b, 0.3); @test ld(h, p) - ld(h, q) ≈ 0.3 * (ld(a, p) - ld(a, q)) + 0.7 * (ld(b, p) - ld(b, q))
    # the entropy is minus the mean log density, by sampling; the Gamma draws are sums of exponentials
    e = NormalGammaBelief([1.0], [2.0], [3.0], [0.5]); draw() = (λ = sum(randexp(rng, 3)) / 0.5; ([1.0 + randn(rng) / sqrt(2λ)], [λ])); N = 200_000
    @test variable_entropy(e) ≈ -sum(ld(e, draw()) for _ in 1:N) / N atol = 0.02
    # Float32 with a mean 1000 times the spread
    f, X = SharedNormalFactor(1), 1000 .+ randn(rng, 1, 2000); pool(T) = foldl(combine, [first(Mycelium.factor_message(f, :shared, nothing, (x = DiracBelief(T.(X[:, i])),), nothing, NamedTuple(), NamedTuple())) for i in 1:2000]; init = NormalGammaBelief(T[1000], T[1], T[2], T[1]))
    s32, s64 = shared_moments(pool(Float32)), shared_moments(pool(Float64)); @test s32.variance isa Vector{Float32} && isapprox(s32.variance, s64.variance; rtol = 1e-3)
    # the evidence in the data and in the prior, differentiated
    function F(θ)
        fp, x = NormalGammaPrior(:s, θ[1:1], [0.7], [2.0], exp.(θ[2:2])), θ[3:3]
        o = first(Mycelium.factor_message(f, :shared, nothing, (x = DiracBelief(x),), nothing, NamedTuple(), NamedTuple())); msgs = (x = DiracBelief(x), shared = fp.belief); q = combine(fp.belief, o)
        first(Mycelium.local_free_energy(f, msgs, NamedTuple(), NamedTuple())) + first(Mycelium.local_free_energy(fp, (s = o,), NamedTuple(), NamedTuple())) + variable_entropy(q)
    end
    θ = [0.3, -0.2, 1.1]; g = ForwardDiff.gradient(F, θ); e_(i) = [j == i ? 1e-5 : 0.0 for j in 1:3]
    @test g ≈ [(F(θ + e_(i)) - F(θ - e_(i))) / 2e-5 for i in 1:3] rtol = 1e-6
    message(target, inputs) = first(Mycelium.factor_message(f, target, nothing, inputs, nothing, NamedTuple(), NamedTuple()))
    @test message(:shared, (x = LenticulumCore.TrivialBelief(),)) isa LenticulumCore.TrivialBelief
    @test message(:x, (shared = message(:shared, (x = DiracBelief([1.0]),)),)) isa LenticulumCore.TrivialBelief           # improper
    @test_throws "must be observed or unknown" message(:shared, (x = Gaussian([0.0], [1.0;;]),))
    @test_throws "improper" shared_moments(message(:shared, (x = DiracBelief([1.0]),)))
    @test_throws ArgumentError NormalGammaBelief([0.0], [1.0], [-1.0], [1.0]); @test_throws ArgumentError shared_normal_plate!(GraphBuilder(), :a, ones(1, 2); prior = (sd = 1,))
end
