# The training loop (L7) against loops written out, maximum likelihood in closed form, and rules
# that rest at the wrong places.
using Test, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, LuxCore, Random
using ADTypes, DifferentiationInterface, ForwardDiff, JLArrays

# rules that break the condition on fixed points, and one of a user's own that keeps it
struct TrDecay <: Mycelium.AbstractUpdateRule end
Mycelium.rule_get(::TrDecay, s, p) = p
Mycelium.rule_put(::TrDecay, s, p, ḡ) = (s, p .- 0.1 .* (ḡ .+ 0.01 .* p))
struct TrDeadZone <: Mycelium.AbstractUpdateRule end
Mycelium.rule_get(::TrDeadZone, s, p) = p
Mycelium.rule_put(::TrDeadZone, s, p, ḡ) = (s, p .- 0.1 .* ifelse.(abs.(ḡ) .< 1e-2, 0, ḡ))
struct TrBrake <: Mycelium.AbstractUpdateRule end          # its state comes to cancel a constant gradient
Mycelium.rule_get(::TrBrake, s, p) = p
Mycelium.rule_put(::TrBrake, s, p, ḡ) = (0.5 .* s .+ 0.5 .* ḡ, p .- 0.1 .* (abs.(ḡ .- s) .> 1e-9) .* (ḡ .- s))
struct TrShift <: Mycelium.AbstractUpdateRule end
Mycelium.rule_get(::TrShift, s, p) = p .+ 1
Mycelium.rule_put(::TrShift, s, p, ḡ) = (s, p .- 0.1 .* ḡ)
struct TrNormalised <: Mycelium.AbstractUpdateRule end     # RMSprop-like
Mycelium.rule_get(::TrNormalised, s, p) = p
Mycelium.rule_put(::TrNormalised, s, p, ḡ) = (v = 0.9 .* s .+ 0.1 .* abs2.(ḡ); (v, p .- 0.01 .* ḡ ./ (sqrt.(v) .+ 1e-8)))

@testset "update rules: fixed points are stationary points" begin
    for rule in (GradientDescent(0.1), Momentum(0.01, 0.9), Nesterov(0.01, 0.9), TrNormalised(), GradientDescent(1e-14))
        @test check_rule(rule) === nothing
        @test check_rule(rule, randn(Xoshiro(1), 4)) === nothing
        @test check_rule(rule, Float32[1, -2]) === nothing
        @test check_rule(rule, JLArray(Float32[1, -2, 3])) === nothing
    end
    for (rule, says) in ((TrDecay(), "gradient is zero"), (TrDeadZone(), "unmoved"), (TrBrake(), "unmoved"), (TrShift(), "at rest"), (GradientDescent(0.0), "unmoved"))
        err = try check_rule(rule); nothing catch e; e end
        @test err isa ArgumentError && occursin(says, err.msg)
    end
end

# x_i ~ N(A z_i + b, diag(exp(-λ))), z_i ~ N(0, 1): the data given at each call
function tr_graph(n; weight = 1, d = 3, freeze = ())
    b = GraphBuilder()
    plate!(b, :pts, n; weight) do p, i
        variable!(p, :z, 1); variable!(p, :x, d)
        factor!(p, :data, InputFactor(:y, i)); connect!(p, :data, :y, :x; direction = Emitting())
        factor!(p, :prior, GaussianPrior(:z, 0.0, 1.0)); connect!(p, :prior, :z, :z)
        factor!(p, :lik, GaussianFactor(1 => d; noise = ones(d), learn_noise = :diagonal); freeze)
        connect!(p, :lik, :x, :z); connect!(p, :lik, :y, :x)
    end
    return build(b)
end
tr_nll(X, θ) = (C = θ.A * θ.A' + Diagonal(exp.(-θ.noise.log_precision)); R = X .- θ.b;
    (length(X) * log(2π) + size(X, 2) * logdet(Symmetric(C)) + dot(R, Symmetric(C) \ R)) / 2)

@testset "train! equals the loop written by hand (random)" begin
    ad = AutoForwardDiff()
    for (seed, rule) in ((1, GradientDescent(0.01)), (2, Momentum(0.005, 0.9)), (3, Nesterov(0.005, 0.8)))
        rng = Xoshiro(seed); n, N = 4, 12
        X = randn(rng, 3, N)
        g = tr_graph(n; weight = N // n, freeze = seed == 3 ? (:b,) : ()); sched = plate_schedule(g)
        ps0, st0 = LuxCore.initialparameters(rng, g), LuxCore.initialstates(rng, g)
        batches = [(data = X[:, r],) for r in Iterators.partition(randperm(rng, N), n)]
        seen = Tuple{Int,Float64}[]
        r = train!(g, ps0, st0; schedule = sched, steps = 7, rule, data = batches, ad, callback = (t, ps, F) -> (push!(seen, (t, F)); nothing))
        ps, st, os, Fs = ps0, st0, nothing, Float64[]
        for t in 1:7
            st = with_data(g, st; batches[mod1(t, 3)]...); s = MessageStore(g)
            for _ in 1:2; _, st = sweep!(s, g, sched, ps, st); end
            push!(Fs, first(scalar_free_energy(s, g, ps, st)))
            @test Fs[end] ≈ N / n * tr_nll(batches[mod1(t, 3)].data, ps.lik) rtol = 1e-9
            ps, st, os = parameter_step(s, g, ps, st; ad, rule, optimiser_state = os)
        end
        @test r.ps == ps && r.optimiser_state == os && r.free_energies == Fs && !r.converged
        @test seen == collect(enumerate(Fs))
        # in two parts, with everything passed on; the batches start again from the first
        a = train!(g, ps0, st0; schedule = sched, steps = 3, rule, data = batches, ad)
        b = train!(g, a.ps, a.st; schedule = sched, steps = 4, rule, data = batches, ad, optimiser_state = a.optimiser_state)
        @test b.ps == r.ps && [a.free_energies; b.free_energies] == Fs
        # one batch of everything is training on the full data, bit for bit
        full = tr_graph(N); fs = plate_schedule(full); fst = LuxCore.initialstates(rng, full)
        one = train!(full, ps0, fst; schedule = fs, steps = 5, rule, data = [(data = X,)], ad)
        whole = train!(full, ps0, with_data(full, fst; data = X); schedule = fs, steps = 5, rule, ad)
        @test one.ps == whole.ps && one.free_energies == whole.free_energies
    end
end

@testset "train! reaches maximum likelihood" begin
    # with A frozen at zero the fit is the mean and the variances, in closed form
    rng = Xoshiro(9); n = 20; X = 0.5 .* randn(rng, 3, n) .+ [1.0, -2.0, 0.3]
    g = tr_graph(n; freeze = (:A,)); st = with_data(g, LuxCore.initialstates(rng, g); data = X)
    ps = LuxCore.initialparameters(rng, g); ps = merge(ps, (lik = merge(ps.lik, (A = zeros(3, 1),)),))
    for rule in (GradientDescent(0.01), Momentum(0.004, 0.5), Nesterov(0.004, 0.5))
        r = train!(g, ps, st; schedule = plate_schedule(g), steps = 3000, rule, ad = AutoForwardDiff(), tol = 1e-10)
        @test r.converged && length(r.free_energies) < 3000
        m = sum(X; dims = 2) ./ size(X, 2)
        @test r.ps.lik.b ≈ vec(m) atol = 1e-7
        @test exp.(-r.ps.lik.noise.log_precision) ≈ vec(sum(abs2, X .- m; dims = 2) ./ size(X, 2)) atol = 1e-7
        @test r.free_energies[end] ≈ tr_nll(X, r.ps.lik) rtol = 1e-9
    end
    # with A free: at rest the gradient is zero
    rng = Xoshiro(9); g = tr_graph(n); X = [0.9, -0.5, 1.2] * randn(rng, 1, n) + 0.5 .* randn(rng, 3, n)
    st = with_data(g, LuxCore.initialstates(rng, g); data = X)
    r = train!(g, LuxCore.initialparameters(rng, g), st; schedule = plate_schedule(g), steps = 4000, rule = Momentum(0.004, 0.9), ad = AutoForwardDiff(), tol = 1e-9)
    s = last(infer!(g, plate_schedule(g), r.ps, st))
    G = free_energy_gradient(s, g, r.ps, st; ad = AutoForwardDiff())
    @test r.converged && maximum(abs, LenticulumCore._flatten(G)) < 1e-5
end

@testset "train!: no message of the last batch is left, and a turning point is not convergence" begin
    # two latent variables, each read by two observed equations: a loop, on which two sweeps are not enough,
    # so the messages in the store at the start of a step matter
    rng = Xoshiro(5); b = GraphBuilder()
    for v in (:z, :w, :x, :y); variable!(b, v, 1); end
    for (k, v, w) in ((:e, :x, (0.8, 0.7)), (:f, :y, (0.9, -0.6)))
        factor!(b, k, LinearConstraintFactor((o = 1, z = 1, w = 1), 1; noise = 0.3)); factor!(b, Symbol(:data, v), InputFactor(:y))
        connect!(b, k, :o, v; direction = Absorbing()); connect!(b, k, :z, :z); connect!(b, k, :w, :w)
        connect!(b, Symbol(:data, v), :y, v; direction = Emitting())
    end
    for v in (:z, :w); factor!(b, Symbol(:prior, v), GaussianPrior(:p, 0.0, 1.0)); connect!(b, Symbol(:prior, v), :p, v); end
    g = build(b); ps0, st0 = LuxCore.initialparameters(rng, g), LuxCore.initialstates(rng, g)
    eq(z, w) = (A = (o = [1.0;;], z = [-z;;], w = [-w;;]), c = [0.0])
    ps0 = merge(ps0, (e = eq(0.8, 0.7), f = eq(0.9, -0.6)))
    batches = [(datax = randn(rng, 1), datay = randn(rng, 1)) for _ in 1:2]; sched = SequentialSchedule(all_tasks(g))
    r = train!(g, ps0, st0; schedule = sched, sweeps = 2, steps = 4, data = batches, ad = AutoForwardDiff())
    ps, st, os, Fs, kept = ps0, st0, nothing, Float64[], MessageStore(g)
    for t in 1:4
        s = MessageStore(g); st = with_data(g, st; batches[mod1(t, 2)]...)
        for _ in 1:2; sweep!(s, g, sched, ps, st); sweep!(kept, g, sched, ps, st); end
        push!(Fs, first(scalar_free_energy(s, g, ps, st)))
        t > 1 && @test !isapprox(first(scalar_free_energy(kept, g, ps, st)), Fs[end]; rtol = 1e-6)      # it does matter
        ps, st, os = parameter_step(s, g, ps, st; ad = AutoForwardDiff(), rule = GradientDescent(0.01), optimiser_state = os)
    end
    @test r.ps == ps && r.free_energies == Fs
    # momentum past the minimum: at the turning point the parameters rest for a moment, where the gradient is about 5, but the
    # state s′ = γs − ηG still changes: with both changes at most tol, η|G| ≤ (2 − γ) tol
    g = tr_graph(4; freeze = ((:A,), (:noise,))); ps = LuxCore.initialparameters(rng, g)
    ps = merge(ps, (lik = merge(ps.lik, (A = zeros(3, 1), b = zeros(3))),)); st = with_data(g, LuxCore.initialstates(rng, g); data = fill(2.0, 3, 4))
    r = train!(g, ps, st; schedule = plate_schedule(g), steps = 2000, rule = Momentum(0.01, 0.95), tol = 0.038, ad = AutoForwardDiff())
    @test r.converged
    @test maximum(abs, 4 .* (r.ps.lik.b .- 2)) < 4.1
end

@testset "train!: stopping and refusals" begin
    rng = Xoshiro(4); g = tr_graph(4); sched = plate_schedule(g)
    ps, st = LuxCore.initialparameters(rng, g), LuxCore.initialstates(rng, g); X = randn(rng, 3, 4)
    go(; kw...) = train!(g, ps, st; schedule = sched, ad = AutoForwardDiff(), data = [(data = X,)], steps = 3, kw...)
    @test length(go(; callback = (t, p, F) -> t == 2).free_energies) == 2
    @test go(; steps = 0).ps === ps && go(; steps = 0).gradient === nothing
    named = go(; steps = 1).gradient                                       # L5
    @test (named.kind, named.beliefs, named.held) == (:envelope, :store, Symbol[])
    @test_throws ArgumentError go(; rule = TrDecay())
    @test go(; rule = TrDecay(), check = false).ps != ps
    @test_throws ArgumentError go(; sweeps = 0)
    @test_throws ArgumentError go(; steps = -1)
    @test_throws ArgumentError go(; tol = -1.0)
    @test_throws ArgumentError go(; data = [])
    @test_throws ArgumentError go(; data = [(data = X,), (data = X,)], tol = 1e-3)
    @test_throws ArgumentError go(; data = Iterators.Stateful([(data = X,)]))               # one pass only
    @test_throws ArgumentError train!(tr_graph(4; freeze = :all), ps, st; schedule = sched, steps = 1)
    @test_throws UndefKeywordError train!(g, ps, st; steps = 1)
end
