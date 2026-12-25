# Data at call time (U6): `InputFactor`s read their observations from the state. Oracle: the graph
# built anew with a `DataFactor` per observation, on random models and over several batches; the graph,
# the schedule, the inference cache and the store of the first are used for every batch.
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, LuxCore, Random
using MyceliumLearning, JLArrays
using Mycelium: init, solve!            # CommonSolve's verbs, not exported by Mycelium
using ADTypes, DifferentiationInterface, ForwardDiff, Zygote
using LenticulumCore: DiracBelief, ExactCoupling, DiagonalCoupling

id_flat(x) = LenticulumCore._flatten(x)
# z ~ N(0, I), x = W z + c + ε per replica, `obs(i)` the factor observing x; and one observation outside
# the plate, `obs0`, of a variable of the same model.
function id_graph(n, dx, dz, coupling, obs, obs0; weight = 1)
    lik() = LinearConstraintFactor((x = dx, z = dz), dx; noise = 0.7)
    prior() = GaussianPrior(:z, zeros(dz), Matrix(1.0I, dz, dz))
    b = GraphBuilder()
    plate!(b, :obs, n; weight) do p, i
        variable!(p, :z, dz); variable!(p, :x, dx)
        factor!(p, :prior, prior()); factor!(p, :lik, lik()); factor!(p, :data, obs(i))
        connect!(p, :prior, :z, :z; coupling); connect!(p, :lik, :z, :z; coupling)
        connect!(p, :lik, :x, :x; direction = Absorbing(), coupling); connect!(p, :data, :x, :x; direction = Emitting(), coupling)
    end
    variable!(b, :z0, dz); variable!(b, :x0, dx)
    factor!(b, :prior0, prior(); params = :prior); factor!(b, :lik0, lik(); params = :lik); factor!(b, :data0, obs0)
    connect!(b, :prior0, :z, :z0; coupling); connect!(b, :lik0, :z, :z0; coupling)
    connect!(b, :lik0, :x, :x0; direction = Absorbing(), coupling); connect!(b, :data0, :x, :x0; direction = Emitting(), coupling)
    return build(b)
end
id_same(s1, s2, g) = all(1:nedges(g)) do e
    all(((a, b),) -> (a === nothing) == (b === nothing) && (a === nothing || belief_distance(a.belief, b.belief) == 0),
        ((s1.to_variable[e], s2.to_variable[e]), (s1.to_factor[e], s2.to_factor[e])))
end

@testset "data at call time equals the graph built with it (random, over batches)" begin
    for seed in 1:4
        rng = Xoshiro(seed)
        dx, dz, n = rand(rng, 2:3), rand(rng, 1:2), rand(rng, 3:5)
        coupling = isodd(seed) ? DiagonalCoupling() : ExactCoupling()
        weight = seed == 3 ? 7 // 2 : 1
        g = id_graph(n, dx, dz, coupling, i -> InputFactor(:x, i), InputFactor(:x); weight)
        validate(g)
        @test parameter_keys(g) == (:prior, :lik, :data, :data0)
        ps = LuxCore.initialparameters(Xoshiro(0), g)
        ps = merge(ps, (lik = merge(ps.lik, (A = (x = Matrix(1.0I, dx, dx), z = randn(rng, dx, dz)), c = randn(rng, dx))),))
        st = LuxCore.initialstates(Xoshiro(0), g)
        plated, sequential = plate_schedule(g), SequentialSchedule(all_tasks(g))
        cache = init(InferenceProblem(g, ps, with_data(g, st; data = zeros(dx, n), data0 = zeros(dx))), plated)
        solve!(cache)
        for batch in 1:3
            X, x0 = randn(rng, dx, n), randn(rng, dx)
            gd = id_graph(n, dx, dz, coupling, i -> DataFactor(:x, X[:, i]), DataFactor(:x, x0); weight)
            std = LuxCore.initialstates(Xoshiro(0), gd)
            sti = with_data(g, st; data = X, data0 = x0)
            for (schi, schd) in ((plated, plate_schedule(gd)), (sequential, SequentialSchedule(all_tasks(gd))))
                _, _, st1, s1 = infer!(g, schi, ps, sti)
                _, _, _, s2 = infer!(gd, schd, ps, std)
                @test id_same(s1, s2, g)
                @test st1.data.value === X                              # the data comes back untouched
                F = first(scalar_free_energy(s1, g, ps, st1))
                @test F === first(scalar_free_energy(s2, gd, ps, std))
                grad(s, g, st; kw...) = id_flat(free_energy_gradient(s, g, ps, st; kw...).lik)
                for ad in (AutoForwardDiff(), AutoZygote())
                    @test grad(s1, g, sti; ad) == grad(s2, gd, std; ad)
                end
                if coupling isa ExactCoupling && batch == 1 && schi === sequential
                    for kw in ((nsweeps = 4,), (adjoint = :implicit,)), ad in (AutoForwardDiff(), AutoZygote())
                        @test grad(s1, g, sti; ad, schedule = schi, kw...) ≈ grad(s2, gd, std; ad, schedule = schd, kw...) rtol = 1e-12
                    end
                end
            end
            # the cache of the first batch, given the next: cleared, or warm
            for reset in (true, false)
                reinit!(cache; st = sti, reset); solve!(cache)
                @test id_same(cache.store, last(infer!(gd, plate_schedule(gd), ps, std)), g)
            end
            # one optimiser step
            q, stq, _ = parameter_step(cache.store, g, ps, sti; ad = AutoForwardDiff())
            @test q.lik == first(parameter_step(cache.store, gd, ps, std; ad = AutoForwardDiff())).lik && stq.data.value === X
        end
    end
end

@testset "data at call time: EM over batches in one graph" begin
    rng = Xoshiro(5); N, B = 24, 8
    Y = [0.8, -0.4, 1.5, 1.0, 0.7] * randn(rng, 1, N) .+ [0.6, 0.5, 0.7, 0.4, 0.8] .* randn(rng, 5, N)
    fa = GaussianFactor(1 => 5; noise = ones(5), learn_noise = :diagonal)
    function graph(obs)
        b = GraphBuilder()
        plate!(b, :pts, B; weight = N // B) do p, i
            variable!(p, :x, 1); variable!(p, :y, 5)
            factor!(p, :dy, obs(i)); connect!(p, :dy, :y, :y; direction = Emitting())
            factor!(p, :pr, GaussianPrior(:x, 0.0, 1.0)); connect!(p, :pr, :x, :x)
            factor!(p, :gf, fa); connect!(p, :gf, :x, :x); connect!(p, :gf, :y, :y)
        end
        return cluster(build(b), :pts, :c, [:pr, :gf]; params = :mix)     # keeps the plate and the inputs
    end
    p0 = merge(LuxCore.initialparameters(Xoshiro(3), fa), (A = reshape([0.5, -0.2, 0.5, 0.5, 0.5], 5, 1),))
    g = graph(i -> InputFactor(:y, i)); sched = plate_schedule(g); s = MessageStore(g)
    pa = pb = (dy = NamedTuple(), mix = (pr = NamedTuple(), gf = p0))
    ra, rb = RunningStatistics(), RunningStatistics()
    for t in 1:6
        idx = (1:B) .+ B * mod(t - 1, 3)
        st = with_data(g, NamedTuple(); dy = Y[:, idx])
        reset!(s); for _ in 1:2; sweep!(s, g, sched, pa, st); end
        pa = em_step!(ra, s, g, pa, st)
        gd = graph(i -> DataFactor(:y, Y[:, idx[i]])); sd = MessageStore(gd)
        for _ in 1:2; sweep!(sd, gd, plate_schedule(gd), pb, NamedTuple()); end
        pb = em_step!(rb, sd, gd, pb, NamedTuple())
    end
    @test pa.mix == pb.mix
    st = with_data(g, NamedTuple(); dy = Y[:, 1:B])
    gd = graph(i -> DataFactor(:y, Y[:, i]))
    @test fit_em(g, pa, st; schedule = sched, iters = 3, tol = 0.0)[2] == fit_em(gd, pb, NamedTuple(); schedule = plate_schedule(gd), iters = 3, tol = 0.0)[2]
end

@testset "data at call time: other kinds of data, sampling, devices and refusals" begin
    # class indices, one element per replica: a switch observed
    function switch(obs)
        b = GraphBuilder()
        plate!(b, :obs, 3) do p, i
            variable!(p, :k, 2); variable!(p, :x, 1)
            factor!(p, :f, RegimeFactor((x = 1,), 2, 1)); connect!(p, :f, :x, :x); connect!(p, :f, :k, :k)
            factor!(p, :dk, obs(i)); connect!(p, :dk, :k, :k; direction = Emitting())
        end
        return build(b)
    end
    ks = [2, 1, 2]
    g, gd = switch(i -> InputFactor(:k, i)), switch(i -> DataFactor(:k, ks[i]))
    f = LuxCore.initialparameters(Xoshiro(1), RegimeFactor((x = 1,), 2, 1))
    ps = (f = merge(f, (b = [0.5 -2.0],)), dk = NamedTuple())
    st = with_data(g, LuxCore.initialstates(Xoshiro(0), g); dk = ks)
    for (a, b) in ((plate_schedule(g), plate_schedule(gd)), (SequentialSchedule(all_tasks(g)), SequentialSchedule(all_tasks(gd))))
        @test id_same(last(infer!(g, a, ps, st)), last(infer!(gd, b, ps, NamedTuple())), g)
    end
    # Gibbs sampling: the incremental pass is taken with data in the state, and draws the same points
    function mix(obs)
        b = GraphBuilder(); variable!(b, :k, 2); variable!(b, :x, 1)
        factor!(b, :f, RegimeFactor((x = 1,), 2, 1)); connect!(b, :f, :x, :x); connect!(b, :f, :k, :k)
        factor!(b, :d, obs); connect!(b, :d, :x, :x; direction = Emitting())
        return build(b)
    end
    function draws(g, st)
        sm = GibbsSampler(g, [:k]; schedule = tree_schedule(g)); rng = Xoshiro(2)
        return [gibbs_init(sm, (f = ps.f, d = NamedTuple()), st; rng) for _ in 1:3]
    end
    gi, gf = mix(InputFactor(:x)), mix(DataFactor(:x, [0.2]))
    pinned(xs) = [only(values(first(x).store.pins)) for x in xs]
    @test pinned(draws(gi, with_data(gi, NamedTuple(); d = [0.2]))) == pinned(draws(gf, NamedTuple()))
    # a device batch stays on the device and gives the host's messages and free energy
    h = id_graph(3, 2, 1, DiagonalCoupling(), i -> InputFactor(:x, i), DataFactor(:x, [0.1, 0.2]))
    X = randn(Xoshiro(8), 2, 3)
    fs = [InputFactor(:x, i) for i in 1:3]
    blk, _ = factor_messages(fs, :x, nothing, NamedTuple(), [], NamedTuple(), (value = JLArray(X),))
    @test blk isa PointBlock && blk.X isa JLArray && Array(blk.X) == X
    blk2, _ = factor_messages(fs, :x, nothing, NamedTuple(), [], NamedTuple(), (value = X,))
    @test blk2.X == X && blk2.X !== X                               # a copy: refilling X changes no message
    @test first(factor_messages(fs[[3, 1]], :x, nothing, NamedTuple(), [], NamedTuple(), (value = X,))).X == X[:, [3, 1]]
    # no gradient reaches the data
    @test Zygote.gradient(x -> sum(first(factor_message(fs[2], :x, nothing, NamedTuple(), nothing, NamedTuple(), (value = x,))).value), X) == (nothing,)
    # refusals
    st0 = LuxCore.initialstates(Xoshiro(0), h); hp = LuxCore.initialparameters(Xoshiro(0), h)
    @test_throws ArgumentError infer!(h, plate_schedule(h), hp, st0)                     # no data
    @test_throws ArgumentError with_data(h, st0; lik = X)                                # not an input
    @test_throws ArgumentError with_data(h, st0; data0 = X[:, 1])                        # a `DataFactor`
    @test_throws DimensionMismatch with_data(h, st0; data = X[:, 1:2])
    @test_throws DimensionMismatch with_data(h, st0; data = X[1:1, :])
    @test_throws DimensionMismatch with_data(h, st0; data = [[1.0], [2.0], [3.0]])
    @test_throws ArgumentError with_data(h, st0; data = 1.0)
    @test_throws DimensionMismatch with_data(gi, NamedTuple(); d = [0.2, 0.3])
    @test with_data(h, nothing; data = X).data.value === X
end
