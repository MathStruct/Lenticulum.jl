# Many graphs of one structure as one (I36). Oracle: each graph solved alone, by the same schedule.
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, LuxCore, Random
using LenticulumCore: GaussianBelief, scalar_free_energy

# a random tree or loopy graph of linear constraints with a prior on each variable; `structure` fixes the wiring, `rng` the numbers
function gb_graph(structure, rng; loops)
    nv = rand(structure, 3:5); d = rand(structure, 1:2); b = GraphBuilder()
    for i in 1:nv
        variable!(b, Symbol(:x, i), d); factor!(b, Symbol(:prior, i), GaussianPrior(:x, randn(rng, d), Matrix(1.0I, d, d)))
        connect!(b, Symbol(:prior, i), :x, Symbol(:x, i))
    end
    pairs = [(rand(structure, 1:i-1), i) for i in 2:nv]
    loops && (pairs = [pairs; [(1, nv) for _ in 1:1 if (1, nv) ∉ pairs]; (nv - 1, nv) ∉ pairs ? [(nv - 1, nv)] : Tuple{Int,Int}[]])
    for (k, (i, j)) in enumerate(pairs)
        factor!(b, Symbol(:e, k), LinearConstraintFactor((u = d, w = d), d; noise = 0.5 + rand(rng)); params = k > 2 ? :shared : Symbol(:e, k))
        connect!(b, Symbol(:e, k), :u, Symbol(:x, i)); connect!(b, Symbol(:e, k), :w, Symbol(:x, j))
    end
    variable!(b, :y, d); factor!(b, :lik, GaussianFactor(d => d; noise = 0.4)); connect!(b, :lik, :x, :x1); connect!(b, :lik, :y, :y)
    factor!(b, :data, DataFactor(:y, randn(rng, d))); connect!(b, :data, :y, :y; direction = Emitting())
    return build(b)
end
gb_same(a, b; kw...) = isapprox(a.η, b.η; kw...) && isapprox(Matrix(a.Λ), Matrix(b.Λ); kw...)
gb_vars(g) = [v.name for v in g.variables if v.name !== :y]

@testset "a batch of graphs equals the graphs one by one" begin
    for seed in 1:12, loops in (false, true)
        rng = Xoshiro(100 + seed); n = rand(rng, 2:4)
        gs = [gb_graph(Xoshiro(seed), rng; loops) for _ in 1:n]
        untied = isodd(seed) ? (:e1,) : ()
        pss = [LuxCore.initialparameters(rng, g) for g in gs]
        pss = [merge(pss[1], (e1 = isempty(untied) ? pss[1].e1 : p.e1,)) for p in pss]
        gb = graph_batch(gs; untied); ps = batch_parameters(pss; untied)
        @test Set(keys(ps)) == Set(parameter_keys(gb))
        st = NamedTuple(); order(g) = loops ? SequentialSchedule(all_tasks(g)) : tree_schedule(g)
        kw = loops ? (; maxsweeps = 7, tol = 0) : (;)               # the same number of sweeps, converged or not
        mb, _, _, sb = infer!(gb, plate_schedule(gb, order(gs[1])), ps, st; kw...)
        Fs = replica_free_energies(sb, gb, ps, st)
        for i in 1:n
            m, _, _, s = infer!(gs[i], order(gs[i]), pss[i], st; kw...)
            @test all(v -> gb_same(mb[replica_name(v, i)], m[v]; rtol = 1e-10), gb_vars(gs[i]))
            @test Fs[i] ≈ first(scalar_free_energy(s, gs[i], pss[i], st)) rtol = 1e-10
        end
        @test sum(Fs) ≈ first(scalar_free_energy(sb, gb, ps, st)) rtol = 1e-10
        # the messages are computed as rows: every group has one task per problem
        @test all(grp -> length(grp) == n, plate_schedule(gb, order(gs[1])).groups)
    end
end

@testset "a batch of graphs that have plates of their own" begin
    rng = Xoshiro(3)
    function model(X)
        b = GraphBuilder(); variable!(b, :w, 1); factor!(b, :prior, GaussianPrior(:w, 0.0, 1.0)); connect!(b, :prior, :w, :w)
        plate!(b, :obs, length(X)) do p, i
            variable!(p, :y, 1); factor!(p, :lik, GaussianFactor(1 => 1; noise = 0.5)); connect!(p, :lik, :x, :w); connect!(p, :lik, :y, :y)
            factor!(p, :data, DataFactor(:y, [X[i]])); connect!(p, :data, :y, :y; direction = Emitting())
        end
        return build(b)
    end
    gs = [model(randn(rng, 4)) for _ in 1:3]; ps = LuxCore.initialparameters(rng, gs[1]); st = LuxCore.initialstates(rng, gs[1])
    gb = graph_batch(gs)
    mb, = infer!(gb, plate_schedule(gb, tree_schedule(gs[1])), ps, st)
    for i in 1:3
        m, = infer!(gs[i], tree_schedule(gs[i]), ps, st)
        @test gb_same(mb[replica_name(:w, i)], m.w; rtol = 1e-12)
    end
end

@testset "graph_batch: refusals" begin
    rng = Xoshiro(1); g = gb_graph(Xoshiro(1), rng; loops = false); h = gb_graph(Xoshiro(1), rng; loops = true)
    @test_throws ArgumentError graph_batch(FactorGraph[])
    @test_throws "graph 2" graph_batch([g, h])
    @test_throws ArgumentError graph_batch([g]; untied = :nothing_reads_this)
    @test_throws ArgumentError batch_parameters([(a = 1,), (b = 1,)]; untied = :a)
    b = GraphBuilder(); variable!(b, :w, 1); factor!(b, :prior, GaussianPrior(:w, 0.0, 1.0)); connect!(b, :prior, :w, :w)
    plate!(b, :obs, 2) do p, i
        factor!(p, :other, GaussianPrior(:w, 1.0, 1.0)); connect!(p, :other, :w, :w)
    end
    shared = build(b); _, _, st, s = infer!(shared, tree_schedule(shared), NamedTuple(), NamedTuple())
    @test_throws "leaves its replica" replica_free_energies(s, shared, NamedTuple(), st)
end
