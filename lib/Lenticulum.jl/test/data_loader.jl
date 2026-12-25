# Minibatches from a loader (U1): a batch smaller than its plate, and what carries over between batches.
# Oracles: graphs built with that many replicas, loops written out, and the average over all batches.
using Test, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, LuxCore, Random
using ADTypes, DifferentiationInterface, ForwardDiff
using MLUtils: DataLoader
using LenticulumCore: scalar_free_energy

# points x_i = A z_i + b + ε in a plate of n; with `outside`, one more point that the graph holds itself; with `shared`, two latent
# variables u, v with a loop between them, u read by every replica
function dl_graph(n; weight = 1, outside = nothing, shared = false, d = 2)
    b = GraphBuilder()
    lik() = LinearConstraintFactor((x = d, z = 1), d; noise = 0.5)
    if shared
        foreach(v -> variable!(b, v, 1), (:u, :v))
        for (k, v) in ((:pu, :u), (:pv, :v)); factor!(b, k, GaussianPrior(:x, 0.3, 1.0)); connect!(b, k, :x, v); end
        for k in (:c1, :c2); factor!(b, k, LinearConstraintFactor((s = 1, t = 1), 1; noise = 2.0)); connect!(b, k, :s, :u); connect!(b, k, :t, :v); end
    end
    plate!(b, :pts, n; weight) do p, i
        variable!(p, :x, d); factor!(p, :data, InputFactor(:y, i)); connect!(p, :data, :y, :x; direction = Emitting())
        factor!(p, :lik, lik()); connect!(p, :lik, :x, :x; direction = Absorbing())
        if shared
            connect!(p, :lik, :z, :u)
        else
            variable!(p, :z, 1); factor!(p, :prior, GaussianPrior(:z, 0.0, 1.0)); connect!(p, :prior, :z, :z); connect!(p, :lik, :z, :z)
        end
    end
    if outside !== nothing
        variable!(b, :z0, 1); variable!(b, :x0, d)
        factor!(b, :prior0, GaussianPrior(:z, 0.0, 1.0)); connect!(b, :prior0, :z, :z0)
        factor!(b, :lik0, lik(); params = :lik); connect!(b, :lik0, :z, :z0); connect!(b, :lik0, :x, :x0; direction = Absorbing())
        factor!(b, :data0, DataFactor(:x, outside)); connect!(b, :data0, :x, :x0; direction = Emitting())
    end
    return build(b)
end
dl_names(g, ts) = [(g.factors[g.edges[t.edge].factor].name, g.edges[t.edge].channel, t.kind) for t in ts]

@testset "first_replicas: the graph built with fewer replicas" begin
    rng = Xoshiro(1); x0 = randn(rng, 2)
    for (kw, small_kw) in (((; weight = 12 // 4, outside = x0), (; weight = 12 // 3, outside = x0)), ((; shared = true), (; shared = true)), ((;), (;)))
        g = dl_graph(4; kw...); h = first_replicas(g, 3); ref = dl_graph(3; small_kw...)
        @test [v.name for v in h.variables] == [v.name for v in ref.variables]
        @test [(f.name, f.params) for f in h.factors] == [(f.name, f.params) for f in ref.factors]
        @test [(e.factor, e.channel, e.variable, e.direction) for e in h.edges] == [(e.factor, e.channel, e.variable, e.direction) for e in ref.edges]
        @test only(plates(h)).weight == only(plates(ref)).weight
        @test all(f -> getfield(only(plates(h)), f) == getfield(only(plates(ref)), f), (:n, :variables, :factors, :edges))
        X = randn(rng, 2, 3); ps = LuxCore.initialparameters(rng, ref)
        order = SequentialSchedule(all_tasks(ref))
        sh, sr = MessageStore(h), MessageStore(ref); sth, str = with_data(h, nothing; data = X), with_data(ref, nothing; data = X)
        for _ in 1:3; sweep!(sh, h, order, ps, sth); sweep!(sr, ref, order, ps, str); end
        @test first(scalar_free_energy(sh, h, ps, sth)) == first(scalar_free_energy(sr, ref, ps, str))
        # schedules carry over in order
        keep = Set((r.name, e.channel) for e in h.edges for r in (h.factors[e.factor],))
        ts = shuffle(rng, all_tasks(g)); left = filter(t -> t[1:2] in keep, dl_names(g, ts))
        for sched in (SequentialSchedule(ts), FloodingSchedule(ts), HybridSchedule(ts), TreeSchedule(ts, ts), ForwardBackwardSchedule(ts, MessageTask[]), plate_schedule(g, [t for t in ts if t.edge in union(plates(g)[1].edges[:, 1], setdiff(1:nedges(g), plates(g)[1].edges))]))
            new = transfer(sched, g, h)
            @test typeof(new) == typeof(sched)
            @test dl_names(h, tasks(new)) == filter(t -> t[1:2] in keep, dl_names(g, tasks(sched)))
        end
        a = transfer(AndersonSchedule(SequentialSchedule(ts); m = 2), g, h)
        @test a.m == 2 && dl_names(h, tasks(a.inner)) == left
        @test transfer(ResidualSchedule(7), g, h).maxtasks == 7
    end
    g = dl_graph(4)
    @test first_replicas(g, 4) === g
    @test_throws ArgumentError first_replicas(g, 0)
    @test_throws ArgumentError first_replicas(g, 5)
    # a factor outside the plate that reads a replica's variable
    b = GraphBuilder(); factor!(b, :sum, LinearConstraintFactor((a = 1, b = 1), 1))
    plate!(b, :p, 2) do p, i
        variable!(p, :x, 1); factor!(p, :prior, GaussianPrior(:x, 0.0, 1.0)); connect!(p, :prior, :x, :x)
    end
    connect!(b, :sum, :a, Symbol("x[1]")); connect!(b, :sum, :b, Symbol("x[2]"))
    @test_throws "would go" first_replicas(build(b), 1)
end

@testset "a batch smaller than its plate estimates the dataset without bias" begin
    subsets(N, B) = B == 0 ? [Int[]] : [[s; n] for n in B:N for s in subsets(n - 1, B - 1)]
    rng = Xoshiro(2); N = 5; X = randn(rng, 2, N); x0 = randn(rng, 2); full = dl_graph(N; outside = x0)
    ps = LuxCore.initialparameters(rng, full); ad = AutoForwardDiff()
    function at(g, X)
        s, st = MessageStore(g), with_data(g, nothing; data = X)
        for _ in 1:2; sweep!(s, g, plate_schedule(g), ps, st); end
        return first(scalar_free_energy(s, g, ps, st)), LenticulumCore._flatten(free_energy_gradient(s, g, ps, st; ad).lik)
    end
    F, G = at(full, X); g = dl_graph(3; weight = N // 3, outside = x0)
    for b in 1:3
        rs = [at(first_replicas(g, b), X[:, i]) for i in subsets(N, b)]
        @test sum(first, rs) / length(rs) ≈ F rtol = 1e-10
        @test sum(last, rs) / length(rs) ≈ G rtol = 1e-9
    end
end

@testset "train! with a loader whose last batch is smaller (random)" begin
    ad = AutoForwardDiff()
    for (seed, N, n) in ((1, 7, 3), (2, 5, 4), (3, 6, 3)), sched in (plate_schedule, flooding_schedule)
        rng = Xoshiro(seed); X = randn(rng, 2, N); g = dl_graph(n; weight = N // n); rule = Momentum(0.005, 0.9)
        ps0, st0 = LuxCore.initialparameters(rng, g), LuxCore.initialstates(rng, g); steps = 3cld(N, n) + 1
        seen = Matrix{Float64}[]; loader = DataLoader((data = X,); batchsize = n, shuffle = true, rng = Xoshiro(seed))
        it = Iterators.map(b -> (push!(seen, b.data); b), loader)
        r = train!(g, ps0, st0; schedule = sched(g), sweeps = 3, steps, rule, data = it, ad)
        ps, os, Fs = ps0, nothing, Float64[]
        for X in seen[1:steps]                       # the loop by hand, a graph for each batch
            h = dl_graph(size(X, 2); weight = N // size(X, 2)); s = MessageStore(h); st = with_data(h, LuxCore.initialstates(rng, h); data = X)
            for _ in 1:3; _, st = sweep!(s, h, sched(h), ps, st); end
            push!(Fs, first(scalar_free_energy(s, h, ps, st)))
            ps, _, os = parameter_step(s, h, ps, st; ad, rule, optimiser_state = os)
        end
        @test r.free_energies ≈ Fs rtol = 1e-12
        @test LenticulumCore._flatten(r.ps) ≈ LenticulumCore._flatten(ps) rtol = 1e-12
        # every epoch holds each point once, in another order
        k = cld(N, n); epoch(e) = reduce(hcat, seen[(e-1)*k+1:e*k])
        @test all(e -> sortslices(epoch(e); dims = 2) == sortslices(X; dims = 2), 1:3)
        @test epoch(1) != epoch(2)
    end
    # parameters per replica
    b = GraphBuilder()
    plate!(b, :pts, 2) do p, i
        variable!(p, :x, 1); factor!(p, :data, InputFactor(:y, i)); connect!(p, :data, :y, :x; direction = Emitting())
        factor!(p, :lik, GaussianPrior(:x, 0.0, 1.0; learn_noise = :diagonal); tie = false); connect!(p, :lik, :x, :x)
    end
    g = build(b); ps, st = LuxCore.initialparameters(Xoshiro(1), g), LuxCore.initialstates(Xoshiro(1), g)
    @test_throws "for each replica" train!(g, ps, st; schedule = plate_schedule(g), steps = 1, data = [(data = randn(1, 1),)], ad)
end

@testset "keep_outside: the messages of the shared part carry over" begin
    ad = AutoForwardDiff(); rng = Xoshiro(4); X = randn(rng, 2, 7); batches = [(data = X[:, r],) for r in (1:3, 4:6, 7:7)]
    g = dl_graph(3; shared = true); order(h) = SequentialSchedule(all_tasks(h))
    ps0, st0 = LuxCore.initialparameters(rng, g), LuxCore.initialstates(rng, g)
    outside(h) = [i for (i, e) in enumerate(h.edges) if h.factors[e.factor].name in (:pu, :pv, :c1, :c2)]
    for keep in (false, true)
        r = train!(g, ps0, st0; schedule = order(g), sweeps = 1, steps = 5, data = batches, ad, keep_outside = keep)
        ps, os, Fs, held = ps0, nothing, Float64[], nothing
        for t in 1:5
            X = batches[mod1(t, 3)].data; h = dl_graph(size(X, 2); shared = true); s = MessageStore(h)
            keep && held !== nothing && for (i, (a, b)) in zip(outside(h), held); s.to_variable[i] = a; s.to_factor[i] = b; end
            st = with_data(h, LuxCore.initialstates(rng, h); data = X); sweep!(s, h, order(h), ps, st)
            push!(Fs, first(scalar_free_energy(s, h, ps, st)))
            ps, _, os = parameter_step(s, h, ps, st; ad, optimiser_state = os)
            held = [(s.to_variable[i], s.to_factor[i]) for i in outside(h)]
        end
        @test r.free_energies ≈ Fs rtol = 1e-12
        keep || (global dl_cleared = r.free_energies)
        keep && @test !(r.free_energies ≈ dl_cleared)       # it makes a difference on this loop
    end
end

# a loop inside every replica: z and v with two constraints between them, so that a start from nothing needs many sweeps
function dl_loop(n; weight = 1)
    b = GraphBuilder()
    plate!(b, :pts, n; weight) do p, i
        variable!(p, :x, 2); foreach(v -> variable!(p, v, 1), (:z, :v))
        factor!(p, :data, InputFactor(:y, i)); connect!(p, :data, :y, :x; direction = Emitting())
        factor!(p, :lik, LinearConstraintFactor((x = 2, z = 1), 2; noise = 0.5)); connect!(p, :lik, :x, :x; direction = Absorbing()); connect!(p, :lik, :z, :z)
        for (k, v) in ((:pz, :z), (:pv, :v)); factor!(p, k, GaussianPrior(:x, 0.3, 1.0)); connect!(p, k, :x, v); end
        for k in (:c1, :c2); factor!(p, k, LinearConstraintFactor((s = 1, t = 1), 1; noise = 0.7)); connect!(p, k, :s, :z); connect!(p, k, :t, :v); end
    end
    return build(b)
end
dl_plates(h) = (es = Set(only(plates(h)).edges[:, 1]); plate_schedule(h, [t for t in all_tasks(h) if t.edge in es]))        # replica 1's tasks, for all

@testset "remember: every point starts from its own messages (random)" begin
    ad = AutoForwardDiff()
    for (seed, N, n) in ((1, 7, 3), (2, 6, 3), (3, 5, 4)), sched in (dl_plates, h -> SequentialSchedule(all_tasks(h))), sweeps in (1, 2)
        rng = Xoshiro(seed); X = randn(rng, 2, N); g = dl_loop(n; weight = N // n)
        ps0, st0 = LuxCore.initialparameters(rng, g), LuxCore.initialstates(rng, g); steps = 3cld(N, n) + 1
        seen = Vector{Int}[]; loader = DataLoader((data = X, id = 1:N); batchsize = n, shuffle = true, rng = Xoshiro(seed))
        it = Iterators.map(b -> (push!(seen, collect(b.id)); b), loader)
        r = train!(g, ps0, st0; schedule = sched(g), sweeps, steps, data = it, ad, remember = :id)
        ps, os, Fs, held = ps0, nothing, Float64[], Dict{Tuple{Int,Symbol,Symbol},Any}()
        for ids in seen[1:steps]                     # by hand: the messages under (point, factor, channel)
            h = dl_loop(length(ids); weight = N // length(ids)); s = MessageStore(h); st = with_data(h, LuxCore.initialstates(rng, h); data = X[:, ids])
            name(e) = (m = match(r"^(.*)\[(\d+)\]$", String(h.factors[e.factor].name)); (ids[parse(Int, m[2])], Symbol(m[1]), e.channel))
            for (i, e) in enumerate(h.edges); haskey(held, name(e)) && ((s.to_variable[i], s.to_factor[i]) = held[name(e)]); end
            for _ in 1:sweeps; _, st = sweep!(s, h, sched(h), ps, st); end
            for (i, e) in enumerate(h.edges); held[name(e)] = (s.to_variable[i], s.to_factor[i]); end
            push!(Fs, first(scalar_free_energy(s, h, ps, st)))
            ps, _, os = parameter_step(s, h, ps, st; ad, optimiser_state = os)
        end
        @test r.free_energies ≈ Fs rtol = 1e-10
        @test LenticulumCore._flatten(r.ps) ≈ LenticulumCore._flatten(ps) rtol = 1e-10
        # the same batches without it differ, unless the sweeps suffice for a start from nothing
        batches = [(data = X[:, i], id = i) for i in seen[1:steps]]
        run(sweeps; kw...) = train!(g, ps0, st0; schedule = sched(g), sweeps, steps, data = batches, ad, remember = :id, kw...)
        cold(sweeps) = train!(g, ps0, st0; schedule = sched(g), sweeps, steps, data = [(data = b.data,) for b in batches], ad)
        @test !(cold(sweeps).free_energies ≈ r.free_energies)
        seed == 1 && @test run(60).free_energies ≈ cold(60).free_energies rtol = 1e-9
    end
    g = dl_loop(2); ps, st = LuxCore.initialparameters(Xoshiro(1), g), LuxCore.initialstates(Xoshiro(1), g); X = randn(Xoshiro(1), 2, 2)
    go(; kw...) = train!(g, ps, st; schedule = dl_plates(g), steps = 1, ad, kw...)
    @test_throws "needs `data`" go(remember = :id)
    @test_throws "no entry :id" go(data = [(data = X,)], remember = :id)
    @test_throws "3 numbers" go(data = [(data = X, id = 1:3)], remember = :id)
end
