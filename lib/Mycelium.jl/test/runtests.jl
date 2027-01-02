using Mycelium
using LenticulumCore
using LenticulumCore: DiracBelief, TrivialBelief, Observed, Unobserved, Latent, Polarity
using Test
include(joinpath(@__DIR__, "..", "..", "LenticulumCore.jl", "test", "support", "strict_jlarrays.jl"))  # JLArrays refuses host arrays in kernels, as CUDA does (Q21)


struct UnsupportedGraphCoupling <: AbstractGradientCoupling end
struct FreezeTraitFactor{Frozen,Learnable} <: AbstractLenticulumFactor end
LenticulumCore.isfrozen(::FreezeTraitFactor{F,L}) where {F,L} = F
LenticulumCore.islearnable(::FreezeTraitFactor{F,L}) where {F,L} = L
LenticulumCore.channels(::FreezeTraitFactor) = (LenticulumCore.Channel(:x, nothing),)

@testset "LP-011 construction" begin
    for coupling in (DiagonalCoupling(), PathwiseCoupling(), ScoreFunctionCoupling(), ExactCoupling())
        b = GraphBuilder()
        variable!(b, :x)
        factor!(b, :data, DataFactor(:x, 1.0))
        connect!(b, :data, :x, :x; coupling, detach=true)
        @test validate(build(b)) isa FactorGraph
        @test only(b.edges).detach
        @test Edge{Bidirectional,typeof(coupling)}(1, :x, 1, Bidirectional(), coupling).coupling === coupling
    end
    @test_throws ArgumentError Edge(1, :x, 1, Bidirectional(), UnsupportedGraphCoupling())
    for learnable in (false, true), frozen in (false, true)
        b = GraphBuilder()
        variable!(b, :x)
        factor!(b, :pinned, FreezeTraitFactor{frozen,learnable}())
        connect!(b, :pinned, :x, :x)
        @test validate(build(b)) isa FactorGraph
        @test learnable_factors(build(b)) == (learnable ? [1] : Int[])
    end
end

# ---------------------------------------------------------------------------
# A small supervised-learning graph, built the Lenticulum way: data, model and loss are
# ALL factors.  x --[relay/"model"]-- y --[loss]  , with y also observed via a target.
#
#     data_x --- x --- model --- y --- loss --- t --- data_t
#
# is a tree; adding an edge closes a loop.
# ---------------------------------------------------------------------------
function chain_graph()
    b = GraphBuilder()
    variable!(b, :x); variable!(b, :y); variable!(b, :t)
    factor!(b, :data_x, DataFactor(:x, 2.0))
    factor!(b, :model, RelayFactor(:in, :out))
    factor!(b, :data_t, DataFactor(:t, 5.0))
    factor!(b, :loss, LossFactor((:pred, :target), (p, t) -> (p - t)^2 / 2))
    connect!(b, :data_x, :x, :x; direction = Emitting())
    connect!(b, :model, :in, :x; direction = Bidirectional())
    connect!(b, :model, :out, :y; direction = Bidirectional())
    connect!(b, :data_t, :t, :t; direction = Emitting())
    connect!(b, :loss, :pred, :y; direction = Absorbing())
    connect!(b, :loss, :target, :t; direction = Absorbing())
    return build(b)
end

@testset "Mycelium" begin

@testset "graph structure" begin
    g = chain_graph()
    @test nvariables(g) == 3
    @test nfactors(g) == 4
    @test nedges(g) == 6
    @test isconnected(g)
    # |F| + |V| - |E| = 4 + 3 - 6 = 1  =>  a tree
    @test euler_characteristic(g) == 1
    @test istree(g)
    validate(g)

    @test variable_degree(g, g.variable_index[:x]) == 2
    @test variable_degree(g, g.variable_index[:y]) == 2
    @test variable_degree(g, g.variable_index[:t]) == 2
    @test sort(collect(channels_of(g, g.factor_index[:loss]))) == [:pred, :target]
end

@testset "two acyclicity notions are independent" begin
    g = chain_graph()
    @test istree(g)             # undirected: no loops
    @test !isdag(g)             # directed: the Bidirectional model edges are 2-cycles
    @test_throws ArgumentError topological_order(g)

    # the same wiring with every edge unidirectional IS a DAG
    b = GraphBuilder()
    variable!(b, :x); variable!(b, :y)
    factor!(b, :d, DataFactor(:x, 1.0))
    factor!(b, :m, RelayFactor(:in, :out))
    connect!(b, :d, :x, :x; direction = Emitting())
    connect!(b, :m, :in, :x; direction = Absorbing())
    connect!(b, :m, :out, :y; direction = Emitting())
    dag = build(b)
    @test isdag(dag)
    @test istree(dag)
    order = topological_order(dag)
    @test length(order) == nvariables(dag) + nfactors(dag)
    # the data factor must come before the variable it writes
    @test findfirst(==((:factor, dag.factor_index[:d])), order) <
          findfirst(==((:variable, dag.variable_index[:x])), order)
end

@testset "loops are detected" begin
    b = GraphBuilder()
    variable!(b, :a); variable!(b, :c)
    factor!(b, :f, RelayFactor(:p, :q))
    factor!(b, :g, RelayFactor(:p, :q))
    connect!(b, :f, :p, :a); connect!(b, :f, :q, :c)
    connect!(b, :g, :p, :a); connect!(b, :g, :q, :c)
    loopy = build(b)
    @test isconnected(loopy)
    @test euler_characteristic(loopy) == 2 + 2 - 4 == 0   # one independent loop
    @test !istree(loopy)
    @test_throws ArgumentError tree_schedule(loopy)
end

@testset "edge directions constrain polarity" begin
    g = chain_graph()
    fid = g.factor_index[:model]
    @test sort(legal_targets(g, fid)) == [:in, :out]
    @test sort(legal_sources(g, fid)) == [:in, :out]

    # a DataFactor only emits
    d = g.factor_index[:data_x]
    @test legal_targets(g, d) == [:x]
    @test isempty(legal_sources(g, d))

    # a LossFactor only absorbs, and is a sink
    l = g.factor_index[:loss]
    @test isempty(legal_targets(g, l))
    @test sort(legal_sources(g, l)) == [:pred, :target]
    @test issink(factornode(g, l).factor)
end

@testset "polarity resolution" begin
    g = chain_graph()
    fid = g.factor_index[:model]
    p = resolve_polarity(g, fid, :out, (:in,))
    @test p[:in] isa Observed
    @test p[:out] isa Unobserved
    @test observed_channels(p) == (:in,)
    @test unobserved_channels(p) == (:out,)
    check_legal(g, fid, p)                      # legal: both edges bidirectional

    # the reverse polarity is equally legal — this is what "implicit" buys
    q = resolve_polarity(g, fid, :in, (:out,))
    @test q[:in] isa Unobserved
    check_legal(g, fid, q)

    # a channel with no message becomes Latent
    r = resolve_polarity(g, fid, :out, ())
    @test r[:in] isa Latent

    # target cannot also be observed
    @test_throws Mycelium.PolarityError resolve_polarity(g, fid, :out, (:in, :out))
    # unknown channel
    @test_throws Mycelium.PolarityError resolve_polarity(g, fid, :nope, ())

    # The cache: a repeated call returns what a fresh resolution builds, an invalid key throws every
    # time (it is not stored), and a vector or a set of channels gives the same polarity as a tuple.
    for f in 1:nfactors(g), t in map(LenticulumCore.channelname, LenticulumCore.channels(factornode(g, f).factor))
        others = filter(!=(t), map(LenticulumCore.channelname, LenticulumCore.channels(factornode(g, f).factor)))
        for mask in 0:(2^length(others) - 1)
            av = Tuple(others[i] for i in eachindex(others) if isodd(mask >> (i - 1)))
            fresh = Mycelium._resolve_polarity(g, f, t, av)
            @test resolve_polarity(g, f, t, av) == fresh
            @test resolve_polarity(g, f, t, av) == fresh
            @test resolve_polarity(g, f, t, collect(Symbol, av)) == fresh
            @test resolve_polarity(g, f, t, Set{Symbol}(av)) == fresh
            @test typeof(resolve_polarity(g, f, t, reverse(av))) == typeof(fresh)
        end
    end
    for _ in 1:2
        @test_throws Mycelium.PolarityError resolve_polarity(g, fid, :out, (:in, :out))
        @test_throws Mycelium.PolarityError resolve_polarity(g, fid, :nope, ())
    end
end

@testset "illegal polarities are rejected by direction, not by the factor" begin
    g = chain_graph()
    l = g.factor_index[:loss]
    # the factor would refuse anyway, but the EDGE refuses first and names the channel
    p = resolve_polarity(g, l, :pred, (:target,))
    err = try; check_legal(g, l, p); nothing; catch e; e; end
    @test err isa Mycelium.PolarityError
    @test err.channel === :pred
    @test occursin("Absorbing", err.reason)
end

@testset "tree schedule: two sweeps, minus what the edge directions forbid" begin
    # all-bidirectional tree: the full 2|E| messages, each edge once per sweep,
    # in opposite directions
    b = GraphBuilder()
    variable!(b, :x); variable!(b, :y)
    factor!(b, :f, RelayFactor(:p, :q)); factor!(b, :g, RelayFactor(:p, :q))
    connect!(b, :f, :p, :x); connect!(b, :f, :q, :y)
    connect!(b, :g, :p, :y); connect!(b, :g, :q, :x)   # NB: makes a loop
    # use a genuine bidirectional TREE instead
    b = GraphBuilder()
    variable!(b, :x); variable!(b, :y)
    factor!(b, :f, RelayFactor(:p, :q)); factor!(b, :g, RelayFactor(:p, :q))
    connect!(b, :f, :p, :x); connect!(b, :f, :q, :y); connect!(b, :g, :p, :y)
    bt = build(b)
    @test istree(bt)
    s = tree_schedule(bt)
    @test s.pruned == 0
    @test length(s.inward) == nedges(bt)
    @test length(s.outward) == nedges(bt)
    @test length(tasks(s)) == 2 * nedges(bt)
    @test sort([t.edge for t in s.inward]) == collect(1:nedges(bt))
    inkind = Dict(t.edge => t.kind for t in s.inward)
    outkind = Dict(t.edge => t.kind for t in s.outward)
    @test all(inkind[e] != outkind[e] for e in 1:nedges(bt))

    # the supervised graph has unidirectional edges, so some messages are pruned:
    # 2 Emitting edges + 2 Absorbing edges each lose one direction
    g2 = chain_graph()
    s2 = tree_schedule(g2)
    @test s2.pruned == 4
    @test length(tasks(s2)) == 2 * nedges(g2) - 4
    @test all(islegal(g2, t) for t in tasks(s2))
end

@testset "spanning-tree schedule: off-tree messages, then a tree's two sweeps" begin
    # a loop (two relays between the same pair of variables) and a second component
    b = GraphBuilder()
    variable!(b, :a); variable!(b, :c); variable!(b, :z1); variable!(b, :z2)
    factor!(b, :f, RelayFactor(:p, :q)); factor!(b, :g, RelayFactor(:p, :q)); factor!(b, :h, RelayFactor(:p, :q))
    connect!(b, :f, :p, :a); connect!(b, :f, :q, :c)
    connect!(b, :g, :p, :a); connect!(b, :g, :q, :c)
    connect!(b, :h, :p, :z1); connect!(b, :h, :q, :z2)
    g = build(b)
    @test !istree(g)
    s = spanning_tree_schedule(g)
    @test s isa SequentialSchedule
    # every legal message exactly once
    @test sort(tasks(s); by = t -> (t.edge, t.kind)) == sort(Mycelium.all_tasks(g); by = t -> (t.edge, t.kind))
    # the loop's closing edge is the only one off the tree, and its two messages come first
    ts = tasks(s)
    offtree = ts[1:2]
    @test offtree[1].edge == offtree[2].edge
    @test count(t -> t.edge == offtree[1].edge, ts) == 2
    # the second component is covered
    zedges = g.edges_of_variable[g.variable_index[:z1]]
    @test all(any(t -> t.edge == e, ts) for e in zedges)

    # on a tree it is the tree schedule's two lists
    b = GraphBuilder()
    variable!(b, :x); variable!(b, :y)
    factor!(b, :f, RelayFactor(:p, :q)); factor!(b, :g, RelayFactor(:p, :q))
    connect!(b, :f, :p, :x); connect!(b, :f, :q, :y); connect!(b, :g, :p, :y)
    bt = build(b)
    @test tasks(spanning_tree_schedule(bt)) == tasks(tree_schedule(bt))
    @test tasks(spanning_tree_schedule(bt; root = :y)) == tasks(tree_schedule(bt; root = :y))
end

@testset "weighted and alternating spanning forests" begin
    for disconnected in (false, true)
        b = GraphBuilder()
        for v in (:a, :c); variable!(b, v); end
        for f in (:f, :g)
            factor!(b, f, RelayFactor(:p, :q))
            connect!(b, f, :p, :a); connect!(b, f, :q, :c)
        end
        if disconnected
            variable!(b, :z1); variable!(b, :z2)
            factor!(b, :h, RelayFactor(:p, :q))
            connect!(b, :h, :p, :z1); connect!(b, :h, :q, :z2)
        end
        g = build(b)
        weights = Dict(name => 1 for name in keys(g.factor_index))
        @test tasks(spanning_tree_schedule(g)) == tasks(spanning_tree_schedule(g; ntrees = 1))
        for strong in (:f, :g)
            w = merge(weights, Dict(strong => 2))
            for wt in (w, fi -> w[g.factors[fi].name])
                forest = only(Mycelium._spanning_forests(g; weights = wt))
                @test all(forest[ei] for ei in g.edges_of_factor[g.factor_index[strong]])
                @test g.edges[only(findall(!, forest))].factor != g.factor_index[strong]
            end
        end
        @test tasks(spanning_tree_schedule(g; weights)) == tasks(spanning_tree_schedule(g; weights))
        @test_throws ArgumentError spanning_tree_schedule(g; weights = Dict(:f => 1))
        for bad in (1.0, [1, 2], "w")   # neither a Dict nor callable on a factor index
            @test_throws ArgumentError spanning_tree_schedule(g; weights = bad)
        end
        for bad in (NaN, Inf)
            @test_throws ArgumentError spanning_tree_schedule(g; weights = fi -> bad)
        end
        for bad in (0, -1, :foo, 1.5)
            @test_throws ArgumentError spanning_tree_schedule(g; ntrees = bad)
        end
        for w in (nothing, weights), k in (1, 2, 3, :cover), root in (nothing, :c, :f)
            forests = Mycelium._spanning_forests(g; weights = w, ntrees = k, root)
            sc = spanning_tree_schedule(g; weights = w, ntrees = k, root)
            legal = Mycelium.all_tasks(g)
            @test Set(tasks(sc)) == Set(legal)
            @test all(count(tree) == nvariables(g) + nfactors(g) - (disconnected ? 2 : 1) for tree in forests)
            covered = reduce(.|, forests)
            @test length(tasks(sc)) == count(t -> !covered[t.edge], legal) +
                  sum(count(t -> tree[t.edge], legal) for tree in forests)
            k == 1 && @test length(tasks(sc)) == length(legal)
            if k === :cover
                @test length(forests) == 2
                @test all(covered)
                offset = 0
                for tree in forests
                    segment = tasks(sc)[offset + 1:offset + 2count(tree)]
                    @test Set(t.edge for t in segment) == Set(findall(tree))
                    offset += 2count(tree)
                end
            end
        end
    end
    b = GraphBuilder()
    variable!(b, :a); variable!(b, :c)
    factor!(b, :f, RelayFactor(:p, :q))
    connect!(b, :f, :p, :a); connect!(b, :f, :q, :c)
    g = build(b)
    for k in (1, :cover), root in (nothing, :a, :f)
        @test tasks(spanning_tree_schedule(g; weights = fi -> -3, ntrees = k, root)) == tasks(tree_schedule(g; root))
        @test length(Mycelium._spanning_forests(g; ntrees = k)) == 1
    end
end

@testset "Anderson schedule: messages it cannot mix pass through unchanged" begin
    # relays without data carry no Gaussian messages: the accelerated sweep is the inner one
    b = GraphBuilder()
    variable!(b, :a); variable!(b, :c)
    factor!(b, :f, RelayFactor(:p, :q)); factor!(b, :g, RelayFactor(:p, :q))
    connect!(b, :f, :p, :a); connect!(b, :f, :q, :c)
    connect!(b, :g, :p, :a); connect!(b, :g, :q, :c)
    g = build(b)
    ps = (f = NamedTuple(), g = NamedTuple()); st = ps
    inner = spanning_tree_schedule(g)
    an = AndersonSchedule(inner; m = 2)
    s1 = MessageStore(g); s2 = MessageStore(g)
    for _ in 1:3
        r1, _ = sweep!(s1, g, an, ps, st); r2, _ = sweep!(s2, g, inner, ps, st)
        @test r1 == r2
    end
    @test all(i -> typeof(s1.to_variable[i]) == typeof(s2.to_variable[i]), eachindex(s1.to_variable))
    @test anderson_restarts(an, s1) == 0
    @test Mycelium._default_criterion(an) === Mycelium._default_criterion(inner)
end

@testset "forward-backward on a strict DAG has an empty backward sweep" begin
    b = GraphBuilder()
    variable!(b, :x); variable!(b, :y)
    factor!(b, :d, DataFactor(:x, 3.0))
    factor!(b, :m, RelayFactor(:in, :out))
    connect!(b, :d, :x, :x; direction = Emitting())
    connect!(b, :m, :in, :x; direction = Absorbing())
    connect!(b, :m, :out, :y; direction = Emitting())
    g = build(b)
    s = forward_backward_schedule(g)
    @test !isempty(s.forward)
    # no Bidirectional edges => no backward BELIEF flow. This graph is explicit (Lux-like).
    @test isempty(s.backward)
end

@testset "messages: combine, exclusion, damping" begin
    @test combine(TrivialBelief(), DiracBelief(1)) === DiracBelief(1)
    @test combine(DiracBelief(2), TrivialBelief()) === DiracBelief(2)
    @test combine(DiracBelief(2), DiracBelief(2)) === DiracBelief(2)
    @test_throws ArgumentError combine(DiracBelief(2), DiracBelief(3))
    # a point with zero probability under a categorical belief is a contradiction, not a clamp
    @test combine(DiracBelief(2), CategoricalBelief([0.3, 0.7])) === DiracBelief(2)
    @test combine(CategoricalBelief([0.3, 0.7]), DiracBelief([1])).value == [1]
    @test combine(DiracBelief([2.0]), CategoricalBelief([0.5, 0.5]; labels = [[1.0], [2.0]])).value == [2.0]   # vector labels
    @test_throws ArgumentError combine(DiracBelief([3.0]), CategoricalBelief([0.5, 0.5]; labels = [[1.0], [2.0]]))
    @test_throws ArgumentError combine(DiracBelief(2), CategoricalBelief([1.0, 0.0]))
    @test_throws ArgumentError combine(CategoricalBelief([1.0, 0.0]), DiracBelief(2.0))

    @test belief_distance(DiracBelief(1.0), DiracBelief(1.0)) == 0.0
    @test belief_distance(DiracBelief(1.0), DiracBelief(4.0)) == 3.0
    @test belief_distance(nothing, DiracBelief(1.0)) == Inf

    @test can_damp(DiracBelief(1.0), DiracBelief(3.0))
    @test damp(DiracBelief(1.0), DiracBelief(3.0), 0.5).value ≈ 2.0
    @test !can_damp(TrivialBelief(), TrivialBelief())

    # exclusion: the message a factor gets back must not contain its own contribution
    g = chain_graph()
    s = MessageStore(g)
    ex = g.edges_of_variable[g.variable_index[:x]]
    s.to_variable[ex[1]] = Message(DiracBelief(7.0), 1)
    @test marginal(s, g, g.variable_index[:x]) === DiracBelief(7.0)
    @test excluded_marginal(s, g, g.variable_index[:x], ex[1]) isa TrivialBelief
end

@testset "message passing on the tree gives the right answer" begin
    g = chain_graph()
    sched = tree_schedule(g)
    marg, report, st, store = infer!(g, sched, NamedTuple(), NamedTuple())
    @test report.converged
    @test report.sweeps == 1
    @test occursin("exact", report.reason)
    @test report.exact                         # data, relay and an absorbing loss: exact (P13)
    @test marg.x === DiracBelief(2.0)          # from data_x
    @test marg.t === DiracBelief(5.0)          # from data_t
    @test marg.y === DiracBelief(2.0)          # relayed through the model
end

@testset "counting numbers and the Euler characteristic" begin
    g = chain_graph()
    cn = counting_numbers(g)
    @test cn.x == -1 && cn.y == -1 && cn.t == -1      # all degree 2
    # Σ_f 1 + Σ_v (1 - d_v)  ==  |F| + |V| - |E|  ==  χ
    @test total_counting_number(g) == euler_characteristic(g) == 1

    b = GraphBuilder()
    variable!(b, :a); variable!(b, :c)
    factor!(b, :f, RelayFactor(:p, :q)); factor!(b, :g, RelayFactor(:p, :q))
    connect!(b, :f, :p, :a); connect!(b, :f, :q, :c)
    connect!(b, :g, :p, :a); connect!(b, :g, :q, :c)
    loopy = build(b)
    @test total_counting_number(loopy) == euler_characteristic(loopy) == 0   # 1 loop
end

@testset "free energy: graded, Bethe, and the chain form agree when deterministic" begin
    g = chain_graph()
    sched = tree_schedule(g)
    _, _, st, store = infer!(g, sched, NamedTuple(), NamedTuple())

    F, st = factor_free_energies(store, g, NamedTuple(), st)
    # E_G = ⊕_f E_f : the composite energy IS the per-factor breakdown
    @test sort(collect(keys(F))) == [:data_t, :data_x, :loss, :model]
    @test F[:data_x] == 0.0
    @test F[:model] == 0.0
    @test F[:loss] ≈ (2.0 - 5.0)^2 / 2          # y = 2 relayed, t = 5
    @test F[:loss] ≈ 4.5

    # every variable is a Dirac, so all counting corrections vanish
    V = variable_corrections(store, g)
    @test all(==(-0.0), values(V.parts)) || all(==(0.0), values(V.parts))

    B, st = bethe_free_energy(store, g, NamedTuple(), st)
    @test B[:factors][:loss] ≈ 4.5
    total, st = LenticulumCore.scalar_free_energy(store, g, NamedTuple(), st)
    @test total ≈ 4.5

    # AutoBayes Theorem 23 folded along an order agrees in the deterministic regime
    Fs = [F[n] for n in (:data_x, :model, :data_t, :loss)]
    chain = chain_free_energy(Fs)
    flat(x) = x isa LenticulumCore.GradedEnergy ? sum(flat, values(x.parts)) : x
    @test flat(chain) ≈ total
end

@testset "LP-014: cavity messages and edge directions" begin
    nt = NamedTuple()
    p = [0.25, 0.75]
    prior = PriorFactor(:z, CategoricalBelief(p), x -> -log(p[x]))
    @test uses_cavity(prior)
    @test uses_cavity(LossFactor((:z,), identity))
    @test !uses_cavity(DataFactor(:z, 1))
    @test uses_cavity(RelayFactor(:in, :out))   # its Bethe belief has entropy (LP-019 item 1)
    @test !uses_cavity(OptimiserFactor(:z, GradientDescent(0.1)))
    @test !uses_cavity(nothing)  # the public default

    for direction in (Emitting(), Bidirectional())
        b = GraphBuilder()
        variable!(b, :latent)
        factor!(b, :prior, prior)
        connect!(b, :prior, :z, :latent; direction)
        g = build(b)
        _, _, st, store = infer!(g, tree_schedule(g), nt, nt)
        if direction isa Emitting
            err = try
                bethe_free_energy(store, g, nt, st)
            catch e
                e
            end
            @test err isa ArgumentError
            if err isa ArgumentError
                msg = sprint(showerror, err)
                @test occursin(":prior", msg)
                @test occursin(":z", msg)
                @test occursin(":latent", msg)
                @test occursin("Bidirectional()", msg)
            end
            @test_throws ArgumentError factor_free_energies(store, g, nt, st)
            @test_throws ArgumentError scalar_free_energy(store, g, nt, st)
        else
            @test first(bethe_free_energy(store, g, nt, st))[:factors][:prior] ≈ 0 atol = 1e-14
            @test first(scalar_free_energy(store, g, nt, st)) ≈ 0 atol = 1e-14
            # A permitted edge need not already have a message (e.g. before inference).
            empty_store = MessageStore(g)
            @test messages_into(empty_store, g, 1).z === nothing
            @test first(factor_free_energies(empty_store, g, nt, nt))[:prior] ≈ 0 atol = 1e-14
        end
    end

    # A data -> relay -> loss graph. Only the data factor is constant-zero; the relay's free
    # energy is −H of its pooled incoming messages (LP-019 item 1), so a directed relay edge is
    # refused like any cavity reader's, and the relay's edges must be bidirectional.
    function data_relay_loss(reldir)
        b = GraphBuilder()
        variable!(b, :x); variable!(b, :y)
        factor!(b, :data, DataFactor(:x, 2.0))
        factor!(b, :relay, RelayFactor(:in, :out))
        factor!(b, :loss, LossFactor((:y,), y -> (y - 5)^2 / 2))
        connect!(b, :data, :x, :x; direction = Emitting())
        connect!(b, :relay, :in, :x; direction = reldir)
        connect!(b, :relay, :out, :y; direction = reldir == Absorbing() ? Emitting() : reldir)
        connect!(b, :loss, :y, :y; direction = Absorbing())
        return build(b)
    end
    g = data_relay_loss(Absorbing())
    _, _, st, store = infer!(g, tree_schedule(g), nt, nt)
    @test_throws ArgumentError scalar_free_energy(store, g, nt, st)
    g = data_relay_loss(Bidirectional())
    _, _, st, store = infer!(g, tree_schedule(g), nt, nt)
    @test first(scalar_free_energy(store, g, nt, st)) ≈ 4.5
    B, _ = bethe_free_energy(store, g, nt, st)
    @test B[:factors][:data] == B[:factors][:relay] == 0.0
    @test B[:factors][:loss] ≈ 4.5
    @test all(iszero, values(B[:variables].parts))
end

@testset "optimisers are Cruttwell's Definition 3.14 lenses" begin
    # gradient descent: get = p, put = p - η ḡ
    gd = GradientDescent(0.1)
    @test rule_get(gd, nothing, 1.0) == 1.0
    _, p = rule_put(gd, nothing, 1.0, 2.0)
    @test p ≈ 0.8

    # momentum: s' = γ s - η ḡ ; p' = p + s' (Cruttwell et al. Example 3.16 with v = -s).
    # γ = 0 recovers gradient descent.
    m0 = Momentum(0.1, 0.0)
    s′, p′ = rule_put(m0, 0.0, 1.0, 2.0)
    @test p′ ≈ 0.8
    m = Momentum(0.1, 0.9)
    s1, p1 = rule_put(m, 0.0, 1.0, 2.0)
    @test s1 ≈ -0.2 && p1 ≈ 0.8
    s2, p2 = rule_put(m, s1, p1, 2.0)
    @test s2 ≈ 0.9 * (-0.2) - 0.2             # = -0.38: the step accelerates
    @test p2 ≈ p1 + s2

    # Nesterov is the one with a NON-TRIVIAL get — the whole reason optimisers are lenses
    n = Nesterov(0.1, 0.9)
    @test rule_get(n, -0.2, 1.0) ≈ 1.0 + 0.9 * (-0.2)
    @test rule_get(n, -0.2, 1.0) != 1.0
    @test rule_get(gd, -0.2, 1.0) == 1.0

    # as a factor: non-learnable (it holds state, it does not have parameters)
    of = OptimiserFactor(:θ, gd)
    @test !LenticulumCore.islearnable(of)
    @test length(LenticulumCore.supported_polarities(of)) == 1
    @test LenticulumCore.isunidirectional(of)
end

@testset "factor traits" begin
    @test !LenticulumCore.islearnable(DataFactor(:x, 1.0))
    @test !LenticulumCore.islearnable(LossFactor((:a,), identity))
    @test !LenticulumCore.islearnable(RelayFactor(:a, :b))
    @test LenticulumCore.isunidirectional(DataFactor(:x, 1.0))     # emits only
    @test !LenticulumCore.isunidirectional(RelayFactor(:a, :b))    # two polarities
    @test issink(LossFactor((:a,), identity))                      # zero polarities
    @test !issink(DataFactor(:x, 1.0))
end

@testset "a multivariate loss factor carries a vector energy" begin
    lf = LossFactor((:a, :b), (a, b) -> [a - b, a + b];
                    scalarisation = LenticulumCore.SquaredNorm(),
                    energyspace = LenticulumCore.EuclideanEnergySpace(2))
    @test LenticulumCore.energyspace(lf) isa LenticulumCore.EuclideanEnergySpace
    @test !LenticulumCore.islinear(LenticulumCore.scalarisation(lf))
    e, _ = local_free_energy(lf, (; a = DiracBelief(3.0), b = DiracBelief(1.0)), nothing, nothing)
    @test e == [2.0, 4.0]
    @test LenticulumCore.scalarise(LenticulumCore.scalarisation(lf), e) ≈ (4 + 16) / 2
end

@testset "validation catches wiring errors" begin
    b = GraphBuilder()
    variable!(b, :x)
    factor!(b, :d, DataFactor(:x, 1.0))
    connect!(b, :d, :nosuchchannel, :x)
    @test_throws Mycelium.PolarityError validate(build(b))

    b2 = GraphBuilder()
    variable!(b2, :x); variable!(b2, :orphan)
    factor!(b2, :d, DataFactor(:x, 1.0))
    connect!(b2, :d, :x, :x)
    @test_throws ArgumentError validate(build(b2))

    b3 = GraphBuilder()
    variable!(b3, :x)
    factor!(b3, :d, DataFactor(:x, 1.0))
    connect!(b3, :d, :x, :x)
    @test_throws ArgumentError connect!(b3, :d, :x, :x)   # one channel, one port
end

end

@testset "belief algebra: categorical, mixture and sample beliefs" begin
    a = CategoricalBelief([0.5, 0.3, 0.2]); b = CategoricalBelief([0.1, 0.1, 0.8])
    c = combine(a, b)
    @test probabilities(c) ≈ [0.05, 0.03, 0.16] ./ 0.24
    @test probabilities(combine(b, a)) ≈ probabilities(c)                       # commutative
    @test_throws ArgumentError combine(CategoricalBelief([1, 0]), CategoricalBelief([0, 1]))   # disjoint
    @test_throws ArgumentError combine(a, CategoricalBelief([1, 1]))            # different support
    @test combine(a, TrivialBelief()) === a
    @test combine(a, DiracBelief(2)) isa DiracBelief                            # a clamp dominates
    @test variable_entropy(CategoricalBelief([1, 1, 1, 1])) ≈ log(4)
    @test variable_entropy(CategoricalBelief([1, 0])) == 0.0
    @test belief_distance(a, b) ≈ 0.6
    @test probabilities(damp(a, b, 0.25)) ≈ 0.25 .* [0.5, 0.3, 0.2] .+ 0.75 .* [0.1, 0.1, 0.8]
    lab = CategoricalBelief([1, 3]; labels = [:x, :y])
    @test belief_logdensity(lab, :y) ≈ log(0.75)
    @test belief_logdensity(lab, :z) == -Inf

    # a mixture of categoricals pooled with a categorical: the exact product
    m = MixtureBelief([CategoricalBelief([1, 0, 0]), CategoricalBelief([0, 0.5, 0.5])], [0.5, 0.5])
    mb = combine(m, b)
    direct = [0.5, 0.25, 0.25] .* [0.1, 0.1, 0.8]
    @test [exp(belief_logdensity(mb, k)) for k in 1:3] ≈ direct ./ sum(direct)
    @test mixture_weights(mb) ≈ [0.05, 0.225] ./ 0.275

    # samples reweighted by any belief with a density; two sample beliefs refuse
    s = SampleBelief([1, 2, 3, 3])
    rs = combine(s, b)
    @test rs.weights ≈ [0.1, 0.1, 0.8, 0.8] ./ 1.8
    @test combine(b, s).weights ≈ rs.weights
    @test_throws ArgumentError combine(s, SampleBelief([1, 2]))
    # a collapse of the effective sample size is reported, not silent
    peaked = CategoricalBelief([1.0; fill(1e-12, 999)])
    @test_logs (:warn, r"degenerated") combine(SampleBelief(collect(1:1000)), peaked)

    # belief_distance, damp, and variable_entropy for MixtureBelief and SampleBelief
    m2 = MixtureBelief([CategoricalBelief([1, 0, 0]), CategoricalBelief([0, 0.5, 0.5])], [0.2, 0.8])
    @test isfinite(belief_distance(m, m2)) && belief_distance(m, m2) ≈ 0.3
    @test can_damp(m, m2)
    @test mixture_weights(damp(m, m2, 0.5)) ≈ [0.35, 0.65]
    @test variable_entropy(m) ≈ variable_entropy(CategoricalBelief([0.5, 0.25, 0.25]))
    @test_throws ArgumentError variable_entropy(s)
    s_w1 = SampleBelief([1, 2], [0.2, 0.8])
    s_w2 = SampleBelief([1, 2], [0.6, 0.4])
    @test belief_distance(s_w1, s_w2) ≈ 0.4
    @test can_damp(s_w1, s_w2)
    @test damp(s_w1, s_w2, 0.5).weights ≈ [0.4, 0.6]
end

@testset "ResidualSchedule, uninformative available_channels, PriorFactor, and Check 4" begin
    g = chain_graph()
    @test tree_schedule(g; root = :x) isa TreeSchedule
    marg, report, _, _ = infer!(g, ResidualSchedule(; maxtasks = 20), NamedTuple(), NamedTuple())
    @test report.converged
    @test marg.y === DiracBelief(2.0)

    # available_channels excludes uninformative beliefs so channels resolve to Latent()
    s = MessageStore(g)
    fid = g.factor_index[:model]
    ei_in = first(g.edges_of_factor[fid])
    s.to_factor[ei_in] = Mycelium.Message(TrivialBelief(), 1)
    @test isempty(available_channels(s, g, fid))
    s.to_factor[ei_in] = Mycelium.Message(uninformative(1), 1)
    @test isempty(available_channels(s, g, fid))

    # Direct local_free_energy accepts missing messages; graph-level direction checks are separate.
    # CategoricalBeliefs and GaussianBeliefs (exact trace term).
    pf = PriorFactor(:z, CategoricalBelief([0.25, 0.75]), k -> k == 1 ? -log(0.25) : -log(0.75))
    F_pf, _ = local_free_energy(pf, (; z = nothing), NamedTuple(), NamedTuple())
    @test abs(F_pf) < 1e-12
    g0 = LenticulumCore.Gaussian([1.0], fill(2.0, 1, 1))
    pf_g = PriorFactor(:z, g0, z -> ((z[1] - 1.0)^2 / 2.0 + log(2π * 2.0)) / 2)
    F_pfg, _ = local_free_energy(pf_g, (; z = nothing), NamedTuple(), NamedTuple())
    @test abs(F_pfg) < 1e-12

    # OptimiserFactor requires :p and :state in st
    of = OptimiserFactor(:θ, GradientDescent(0.1))
    @test_throws ArgumentError factor_message(of, :θ, nothing, NamedTuple(), TrivialBelief(), NamedTuple(), NamedTuple())

    # Check 4 warns when two Emitting edges write to a variable that no edge absorbs from
    b4 = GraphBuilder()
    variable!(b4, :v)
    factor!(b4, :d1, DataFactor(:v, 1.0))
    factor!(b4, :d2, DataFactor(:v, 1.0))
    connect!(b4, :d1, :v, :v; direction = Emitting())
    connect!(b4, :d2, :v, :v; direction = Emitting())
    @test_logs (:warn, r"dangling output") validate(build(b4))
end

@testset "PriorFactor exact game free energy and entropy" begin
    nt = NamedTuple()
    prior = CategoricalBelief([0.25, 0.75]; labels = [:a, :b])
    cavity = CategoricalBelief([0.8, 0.2]; labels = [:a, :b])
    f = PriorFactor(:z, prior, s -> s === :a ? 0.3 : 1.2)
    q = [4 / 7, 3 / 7]
    H = -sum(q .* log.(q))
    F, _ = LenticulumCore.free_energy(f, cavity, nothing, nt, nt)
    h, _ = LenticulumCore.entropy(f, cavity, nothing, nt, nt)
    @test F ≈ q[1] * 0.3 + q[2] * 1.2 - H
    @test h ≈ H
    @test scalarise(scalarisation(f), F) ≈ F
    @test first(local_free_energy(f, (z = cavity,), nt, nt)) ≈ F
    @test first(LenticulumCore.free_energy(f, cavity, (z = DiracBelief(:a),), nt, nt)) ≈ 0.3
    @test first(LenticulumCore.entropy(f, cavity, :a, nt, nt)) == 0
    # Arbitrary Gaussian energy functions have no exact expectation interface.
    g = LenticulumCore.Gaussian([0.0], fill(1.0, 1, 1))
    fg = PriorFactor(:z, g, z -> z[1]^4)
    @test_throws ArgumentError LenticulumCore.free_energy(fg, TrivialBelief(), nothing, nt, nt)
    @test_throws ArgumentError LenticulumCore.entropy(fg, TrivialBelief(), nothing, nt, nt)
end

include("overlap.jl")

include("message_rules.jl")

include("cluster.jl")

include("edits.jl")

include("sampling.jl")

include("conformance.jl")

@testset "log-potential pooling (LP-016)" begin
    # Two unary ratio sites, log r1 = 1/2-x and log r2 = 2-2x.
    a = LogPotentialBelief(x -> 0.5 - x[1])
    b = LogPotentialBelief(x -> 2 - 2x[1])
    particles = SampleBelief([[0.0], [1.0]], [0.5, 0.5])
    ab = combine(a, b)
    @test ab isa AbstractPotentialBelief
    @test belief_logdensity(ab, [0.0]) ≈ 2.5
    @test belief_logdensity(ab, [1.0]) ≈ -0.5
    @test belief_logdensity(combine(b, a), [0.2]) ≈ belief_logdensity(ab, [0.2])
    @test combine(particles, a).weights ≈ [exp(1)/(1+exp(1)), 1/(1+exp(1))]
    @test combine(a, particles).weights ≈ combine(particles, a).weights
    expected = [exp(3)/(1+exp(3)), 1/(1+exp(3))]
    @test combine(particles, ab).weights ≈ expected
    @test combine(combine(particles, a), b).weights ≈ expected
    @test combine(combine(b, particles), a).weights ≈ expected
    @test combine(SampleBelief(reshape([0.0, 1.0], 1, 2)), ab).weights ≈ expected
    @test combine(SampleBelief([[0.0], [1.0]], [0.0, 1.0]), a).weights == [0.0, 1.0]
    @test_throws ArgumentError combine(particles, LogPotentialBelief(x -> -Inf))
    d, t = DiracBelief([1.0]), TrivialBelief()
    for p in (a, ab)
        @test combine(d, p) === d
        @test combine(p, d) === d
        @test combine(t, p) === p
        @test combine(p, t) === p
    end
    g = Gaussian([0.0], ones(1, 1))
    c = CategoricalBelief([0.5, 0.5])
    labeled = CategoricalBelief([0.5, 0.5]; labels=[[0.0], [1.0]])
    mix = MixtureBelief([g])
    for unsupported in (g, c, labeled, mix)
        @test_throws ArgumentError combine(unsupported, a)
        @test_throws ArgumentError combine(a, unsupported)
    end
    @test belief_distance(nothing, nothing) == Inf
    @test belief_distance(a, a) == 0
    @test belief_distance(a, LogPotentialBelief(a.logφ)) == 0
    @test belief_distance(a, b) == Inf
    @test !can_damp(a, b)
    @test damp(a, b, 0.3) === a
    # Catch crossed-dispatch ambiguities with downstream belief methods loaded.
    @test isempty(Test.detect_ambiguities(Mycelium, LenticulumCore; recursive=true))
end

include("lp018.jl")
include("lp019.jl")
include("device_improper.jl")
include("state_tree.jl")
include("emit_plan.jl")
include("forms_crossing.jl")
include("mixture_reduction.jl")
include("element_type.jl")
include("hard_overlap_term.jl")
# review of 2026-11-09
@testset "damping keeps a message's improper declaration" begin
    a = GaussianBelief([1.0, 0.0], [1.0 0.0; 0.0 0.0], true); b = GaussianBelief([2.0, 0.0], [1.0 0.0; 0.0 0.0], true)
    @test damp(a, b, 0.5).improper
    a1 = GaussianBelief([1.0], fill(1.0, 1, 1), true); b1 = GaussianBelief([2.0], fill(1.0, 1, 1), true)
    @test !LenticulumCore.isproper(damp(a1, b1, 0.5))
    @test !damp(a1, GaussianBelief([2.0], fill(1.0, 1, 1)), 0.5).improper      # one proper side decides
end

# GH-18: two declared-improper sites with complementary nullspaces damp to a proper belief (the sum
# is positive definite); coincident nullspaces, a flag contradicted by a full-rank side and the
# damping endpoints keep the declaration. Oracles: the precisions written out, and belief_cov.
@testset "GH-18: damping decides properness from the combined support" begin
    a = GaussianBelief(zeros(2), Diagonal([1.0, 0.0]), true)      # flat along e₂
    b = GaussianBelief(zeros(2), Diagonal([0.0, 1.0]), true)      # flat along e₁
    c = damp(a, b, 0.5)
    @test !c.improper && isproper(c)
    @test c.Λ ≈ Diagonal([0.5, 0.5]) && belief_cov(c) ≈ 2.0 * Matrix(1.0I, 2, 2)
    # coincident nullspaces stay improper
    d = damp(a, GaussianBelief(zeros(2), Diagonal([2.0, 0.0]), true), 0.5)
    @test d.improper && !isproper(d)
    @test_throws ArgumentError belief_cov(d)
    # a flag the spectrum contradicts (full-rank precision, declared improper) is kept: the
    # nullspace it claims is not visible, so complementarity cannot be verified
    e = damp(GaussianBelief([1.0], fill(1.0, 1, 1), true), GaussianBelief([2.0], fill(1.0, 1, 1), true), 0.5)
    @test e.improper && !isproper(e)
    # endpoints: the damped belief is the flagged side itself, and is improper there
    @test damp(a, b, 1.0).improper && damp(a, b, 0.0).improper
    # one proper side: proper, as before
    @test !damp(a, GaussianBelief(zeros(2), Diagonal([1.0, 1.0])), 0.5).improper
    # dense (non-diagonal) precisions with complementary nullspaces
    a2 = GaussianBelief(zeros(2), Diagonal([1.0, 0.0]), true)
    b2 = GaussianBelief(zeros(2), [0.0 0.0; 0.0 1.0], true)
    @test !damp(a2, b2, 0.5).improper
    # Float32 precisions: the rank tolerance is eps(Float32), so a 1e-7 entry counts as zero
    a32 = GaussianBelief(zeros(Float32, 2), Diagonal(Float32[1, 0]), true)
    b32 = GaussianBelief(zeros(Float32, 2), Diagonal(Float32[0, 1]), true)
    @test !damp(a32, b32, 0.5f0).improper
    a32c = GaussianBelief(zeros(Float32, 2), Diagonal(Float32[1, 1f-8]), true)   # roundoff-level entry
    b32c = GaussianBelief(zeros(Float32, 2), Diagonal(Float32[2, 1f-8]), true)   # coincident null direction
    @test damp(a32c, b32c, 0.5f0).improper
end

@testset "clamps that differ by rounding are one clamp" begin
    @test combine(DiracBelief(0.1 + 0.2), DiracBelief(0.3)).value == 0.1 + 0.2
    @test combine(DiracBelief([0.1 + 0.2, 1.0]), DiracBelief([0.3, 1.0])).value == [0.1 + 0.2, 1.0]
    @test_throws ArgumentError combine(DiracBelief(0.3), DiracBelief(0.3001))
    @test_throws ArgumentError combine(DiracBelief([0.3]), DiracBelief([0.3, 0.3]))
end

@testset "docstrings sit on what they describe" begin
    for name in (:MessageStore, :mean_field_message, :variable_degree)
        @test Base.Docs.hasdoc(Mycelium, name)
    end
end

@testset "combine with extended Gaussians: exact for flat and hard directions" begin
    LC = LenticulumCore
    # a Gaussian on (x₁, x₂) and a constraint x₁ = 1 with x₂ flat: the product conditions on x₁
    g = LC.Gaussian([0.0, 0.0], [1.0 0.5; 0.5 1.0])
    h = LC.ExtendedGaussian([1.0, 0.0], zeros(2, 2), reshape([0.0, 1.0], 2, 1))
    p = combine(g, h)
    @test p isa LC.ExtendedGaussian && combine(h, g).μ ≈ p.μ
    @test p.μ ≈ [1.0, 0.5] && p.Σ ≈ [0.0 0.0; 0.0 0.75] && size(p.D, 2) == 0
    # two proper Gaussians: the same as the canonical sum
    g2 = LC.Gaussian([1.0, -1.0], [2.0 0.0; 0.0 1.0])
    e = combine(LC.extended(g), LC.extended(g2))
    c = combine(g, g2)
    @test e.μ ≈ belief_mean(c) && e.Σ ≈ belief_cov(c)
    # an improper site: its flat direction passes through
    s = combine(LC.extended(GaussianBelief([2.0, 0.0], [2.0 0.0; 0.0 0.0], true)), LC.extended(LC.TrivialBelief(), 2))
    @test size(s.D, 2) == 1 && s.μ ≈ [1.0, 0.0]
    # a clamp dominates, but not one that violates a hard constraint
    @test combine(h, LC.DiracBelief([1.0, 7.0])) isa LC.DiracBelief
    @test_throws ArgumentError combine(h, LC.DiracBelief([2.0, 7.0]))
    @test_throws ArgumentError combine(LC.DiracBelief([2.0, 7.0]), h)
end

@testset "the message store takes extended Gaussians: distance and damping" begin
    LC = LenticulumCore
    a = LC.ExtendedGaussian([1.0, 2.0], [1.0 0.0; 0.0 0.0])                               # x₂ = 2 hard
    b = LC.ExtendedGaussian([3.0, 0.0], [2.0 0.0; 0.0 0.0], reshape([0.0, 1.0], 2, 1))     # x₂ flat
    @test belief_distance(a, a) == 0
    # the flat directions are compared as a projector, independent of their basis
    @test belief_distance(b, LC.ExtendedGaussian([3.0, 0.0], [2.0 0.0; 0.0 0.0], reshape([0.0, -1.0], 2, 1))) ≈ 0 atol = 1e-15
    @test belief_distance(a, b) ≈ 2.0                                                       # |Δμ₁| = 2 (μ₂ of b is projected away)
    # other kinds are compared as their extended form
    g = LC.Gaussian([1.0, 2.0], [1.0 0.0; 0.0 1.0])
    @test belief_distance(LC.extended(g), g) ≈ 0 atol = 1e-15
    @test belief_distance(LC.extended(LC.TrivialBelief(), 2), LC.TrivialBelief()) == 0
    # damping: the geometric mixture; on Gaussian directions it is the canonical rule
    @test can_damp(a, b)
    d = Mycelium.damp(a, b, 0.5)
    ga, gb = LC.Gaussian([1.0], fill(1.0, 1, 1)), LC.Gaussian([3.0], fill(2.0, 1, 1))
    gd = Mycelium.damp(ga, gb, 0.5)
    @test d.μ[1] ≈ belief_mean(gd)[1] && d.Σ[1, 1] ≈ belief_cov(gd)[1, 1]
    @test d.μ[2] ≈ 2.0                                                                      # hard on one side, flat on the other: hard
    @test abs(d.Σ[2, 2]) < 1e-15
    # two hard values are averaged with the damping weights, not refused
    a2 = LC.ExtendedGaussian([1.0, 4.0], [1.0 0.0; 0.0 0.0])
    @test Mycelium.damp(a, a2, 0.25).μ[2] ≈ 0.25 * 2.0 + 0.75 * 4.0
end

include("p36_exposure.jl")
include("p36_overlay_ad.jl")
include("block_ad.jl")
include("store_ad.jl")      # Q22

include("anderson.jl")
include("anderson_coverage.jl")   # Q60
include("blocks.jl")
include("blocks_coverage.jl")   # Q60
include("plates.jl")
include("plates_coverage.jl")   # Q60
include("inference_cache.jl")   # Q11c review regression tests
include("report_checks.jl")     # Q63: ConvergenceReport property checks
include("provenance.jl")        # I56: declarations of composed messages against exact joints
include("budgeted.jl")          # I55: certified answers against enumeration

include("ad_matrix.jl")
include("thread_safety.jl")
include("parallel_flooding.jl")
include("lp113.jl")
include("lp114.jl")
include("lp125.jl")
include("aqua.jl")
include("jet.jl")
include("explicit_imports.jl")   # ExplicitImports beside Aqua (Q3)
