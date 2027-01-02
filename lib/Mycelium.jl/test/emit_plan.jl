# The planned factor -> variable message (I18; `src/polarity_resolution.md`, difficulty 3). `step!`
# keeps, per (edge, set of informative inputs), the polarity, its legality and the input edges. The
# test compares it with the code it replaced (resolve, check, gather the inputs by name, call the
# rule), on random wirings, edge directions and store contents, for a factor with a few channels
# (planned, cached) and one with more than 64 (planned afresh on every message).
using Random
using ForwardDiff: Dual, value, partials
using OhMyThreads: DynamicScheduler

# A factor on `n` channels that records each call: what it was asked, and with which inputs.
struct EchoFactor <: AbstractLenticulumFactor
    names::Tuple{Vararg{Symbol}}
    free::Bool   # whether it emits with nothing observed
end
const ECHO_CALLS = Any[]
const ECHO_LOCK = ReentrantLock()
LenticulumCore.channels(f::EchoFactor) = map(c -> LenticulumCore.Channel(c, nothing), f.names)
LenticulumCore.hasnopolarity(::EchoFactor) = false
LenticulumCore.supports_polarity(f::EchoFactor, p::Polarity) =
    f.free || !isempty(LenticulumCore.observed_channels(p))
function Mycelium.factor_message(::EchoFactor, target::Symbol, pol, inputs, prior, ps, st)
    @lock ECHO_LOCK push!(ECHO_CALLS, (target, pol, inputs, prior))
    return DiracBelief(1.0), st
end

function echo_graph(rng, n; free, rule)
    names = Tuple(Symbol(:c, i) for i in 1:n)
    b = GraphBuilder()
    factor!(b, :f, EchoFactor(names, free); rule)
    for (i, c) in enumerate(names)
        v = Symbol(:v, i)
        variable!(b, v)
        connect!(b, :f, c, v; direction = rand(rng, (Bidirectional(), Bidirectional(), Absorbing(), Emitting())))
        # a second factor on the variable, so that the target has a prior to exclude
        factor!(b, Symbol(:d, i), DataFactor(v, Float64(i)))
        connect!(b, Symbol(:d, i), v, v; direction = Emitting())
    end
    return build(b)
end

# The store: each input of `f` is missing, uninformative or a point; each data edge holds its point
# or nothing.
function fill_store!(rng, s, g)
    for ei in g.edges_of_factor[g.factor_index[:f]]
        r = rand(rng, 1:3)
        s.to_factor[ei] = r == 1 ? nothing : Mycelium.Message(r == 2 ? TrivialBelief() : DiracBelief(rand(rng)), 0)
    end
    for ei in eachindex(g.edges)
        g.edges[ei].factor == g.factor_index[:f] && continue
        s.to_variable[ei] = rand(rng, Bool) ? Mycelium.Message(DiracBelief(rand(rng)), 0) : nothing
    end
    return s
end

# The code `_step!` ran before the plans: an exception, `:trivial`, or the recorded call.
function reference_message(s, g, ei)
    e = g.edges[ei]; fn = factornode(g, e.factor)
    try
        chans = available_channels(s, g, e.factor; skip = ei)
        pol = Mycelium._resolve_polarity(g, e.factor, e.channel, chans)
        isempty(chans) && !issink(fn.factor) && !LenticulumCore.supports_polarity(fn.factor, pol) && return :trivial
        check_legal(g, e.factor, pol)
        inputs = Mycelium._inputs(s, g, e.factor, chans)
        prior = excluded_marginal(s, g, e.variable, ei)
        empty!(ECHO_CALLS)
        Mycelium._rule_message(fn.rule, fn.factor, e.channel, pol, inputs, prior, NamedTuple(), NamedTuple())
        return only(ECHO_CALLS)
    catch err
        err isa Mycelium.PolarityError || rethrow()
        return (err.factor, err.channel, err.reason)
    end
end

function planned_message(s, g, ei)
    empty!(ECHO_CALLS)
    try
        b, _, _ = step!(s, g, Mycelium.MessageTask(ei, :to_variable), NamedTuple(), NamedTuple(); commit = false)
        b isa TrivialBelief && return :trivial
        return only(ECHO_CALLS)
    catch err
        err isa Mycelium.PolarityError || rethrow()
        return (err.factor, err.channel, err.reason)
    end
end

@testset "planned messages agree with the unplanned path (I18)" begin
    rng = Xoshiro(18)
    # Each new set of inputs is a new `NamedTuple` type and compiles, so the wide factors get few trials.
    for n in (1, 2, 4, 64, 65, 70), trial in 1:(n <= 4 ? 12 : 2)
        g = echo_graph(rng, n; free = rand(rng, Bool), rule = rand(rng, (BeliefPropagation(), ExpectationPropagationRule())))
        s = MessageStore(g)
        fid = g.factor_index[:f]
        for _ in 1:(n <= 4 ? 4 : 2)
            fill_store!(rng, s, g)
            for ei in g.edges_of_factor[fid]
                can_emit(g, ei) || continue
                ref = reference_message(s, g, ei)
                @test planned_message(s, g, ei) == ref
                @test planned_message(s, g, ei) == ref   # from the stored plan
            end
        end
        if n <= 64
            # every stored plan is the one a fresh planning builds
            for ((ei, mask), plan) in g.emit_plans
                eofs = g.edges_of_factor[fid]
                chans = Tuple(g.edges[eofs[i]].channel for i in eachindex(eofs) if isodd(mask >> (i - 1)))
                fresh = Mycelium._make_plan(g, fid, ei, chans)
                @test typeof(plan) == typeof(fresh)
                @test plan === nothing || (plan.polarity == fresh.polarity && plan.edges == fresh.edges)
            end
        else
            @test isempty(g.emit_plans)          # past 64 edges nothing is stored
        end
    end
end

@testset "an illegal plan is not stored" begin
    # A message with no inputs that the factor does not support is planned as `nothing` and stored;
    # a message whose input sits on an edge that cannot absorb is refused by `check_legal` and not
    # stored, so it throws on every call.
    b = GraphBuilder()
    variable!(b, :x); variable!(b, :y)
    factor!(b, :f, EchoFactor((:x, :y), false))
    connect!(b, :f, :x, :x; direction = Emitting())
    connect!(b, :f, :y, :y; direction = Emitting())
    g = build(b)
    s = MessageStore(g)
    ex, ey = g.edges_of_factor[1]
    # `x` has no incoming message (its edge only emits), so the message on `y` has no inputs and
    # this factor does not emit freely: the plan is `nothing`, a TrivialBelief, and it is stored.
    @test planned_message(s, g, ey) === :trivial
    @test haskey(g.emit_plans, (ey, UInt64(0))) && g.emit_plans[(ey, UInt64(0))] === nothing

    b = GraphBuilder()
    variable!(b, :x); variable!(b, :y)
    factor!(b, :f, EchoFactor((:x, :y), false))
    connect!(b, :f, :x, :x; direction = Emitting())
    connect!(b, :f, :y, :y; direction = Bidirectional())
    g = build(b)
    s = MessageStore(g)
    ex, ey = g.edges_of_factor[1]
    s.to_factor[ex] = Mycelium.Message(DiracBelief(1.0), 0)   # an input on an edge that cannot absorb
    for _ in 1:2
        @test planned_message(s, g, ey) isa Tuple{Symbol,Symbol,String}   # check_legal: x cannot be Observed
    end
    @test isempty(g.emit_plans)
end

@testset "plans under concurrent tasks and several stores (I18)" begin
    # Several tasks, each with its own store, compute messages on one graph at once: every result is
    # the old path's, and every stored plan is the one a fresh planning builds (review of I18, LP-027).
    rng = Xoshiro(27)
    g = echo_graph(rng, 6; free = true, rule = BeliefPropagation())
    fid = g.factor_index[:f]
    em = [ei for ei in g.edges_of_factor[fid] if can_emit(g, ei)]
    stores = [fill_store!(Xoshiro(k), MessageStore(g), g) for k in 1:8]
    refs = [[reference_message(s, g, ei) for ei in em] for s in stores]
    # `ECHO_CALLS` is shared, so the tasks compare the beliefs `step!` returns instead
    got = Vector{Any}(undef, length(stores))
    Threads.@sync for k in eachindex(stores)
        Threads.@spawn begin
            out = Any[]
            for _ in 1:20, ei in em
                b, _, _ = try
                    step!(stores[k], g, Mycelium.MessageTask(ei, :to_variable), NamedTuple(), NamedTuple(); commit = false)
                catch err
                    err isa Mycelium.PolarityError || rethrow()
                    (err, nothing, nothing)
                end
                push!(out, b)
            end
            got[k] = out
        end
    end
    for k in eachindex(stores)
        expected = repeat([r === :trivial ? TrivialBelief() : r isa Tuple{Symbol,Symbol,String} ? r : DiracBelief(1.0) for r in refs[k]], 20)
        actual = [b isa Mycelium.PolarityError ? (b.factor, b.channel, b.reason) : b for b in got[k]]
        @test actual == expected
    end
    for ((ei, mask), plan) in g.emit_plans
        g.edges[ei].factor == fid || continue
        eofs = g.edges_of_factor[fid]
        fresh = Mycelium._make_plan(g, fid, ei, Tuple(g.edges[eofs[i]].channel for i in eachindex(eofs) if isodd(mask >> (i - 1))))
        @test typeof(plan) == typeof(fresh)
        @test plan === nothing || (plan.polarity == fresh.polarity && plan.edges == fresh.edges)
    end
end

@testset "the check of the energy edges is made once per graph and mode (Q52)" begin
    function graph(; rule = BeliefPropagation(), direction = Bidirectional())
        b = GraphBuilder(); variable!(b, :x, 1); variable!(b, :y, 1)
        factor!(b, :px, PriorFactor(:x, Gaussian(1, 2), _ -> 0.0)); connect!(b, :px, :x, :x)
        factor!(b, :relay, RelayFactor(:x, :y); rule); connect!(b, :relay, :x, :x; direction); connect!(b, :relay, :y, :y)
        return build(b)
    end
    check(g; kw...) = Mycelium._check_energy_edges(g; kw...)
    g = graph(); @test g.energy_ok == (true, true)
    @test check(g) === nothing && check(g; mean_field = false) === nothing
    g = graph(; rule = MeanField())                                              # allowed in one mode, refused in the other, in either order
    @test check(g) === nothing && g.energy_ok == (false, true)
    for _ in 1:2; @test_throws ArgumentError check(g; mean_field = false); end
    @test check(g) === nothing
    g = graph(; direction = Emitting())                                          # refused in both
    for _ in 1:2; @test_throws "LP-014" check(g); end
    @test g.energy_ok == (false, false)
end

# Q57: a sweep passes the graph to calls that dispatch at run time (`_emit`). An immutable graph was copied to the heap for each
# of them, once per factor -> variable message. The test is of the declaration; the sweep's allocations are in `graph.md`.
@testset "the graph is passed by reference (Q57)" begin
    @test ismutabletype(Mycelium.FactorGraph)
    @test all(i -> isconst(Mycelium.FactorGraph, i), 1:fieldcount(Mycelium.FactorGraph))
end

# I2: a sweep of the schedule against messages computed from the definition, without `step!`, its plans or its result cell; and the
# same on an edited graph, whose sweeps must not use what the graph before the edit had planned.
# The factor's message depends on its parameter, every input, the cavity and a state that counts its messages.
struct WeighFactor <: AbstractLenticulumFactor; names::Tuple{Vararg{Symbol}}; w::Float64; end
LenticulumCore.channels(f::WeighFactor) = map(c -> LenticulumCore.Channel(c, nothing), f.names)
LenticulumCore.hasnopolarity(::WeighFactor) = false
LenticulumCore.islearnable(::WeighFactor) = true
LenticulumCore.supports_polarity(::WeighFactor, ::Polarity) = true
weigh(::TrivialBelief) = 0.0
weigh(b::GaussianBelief) = only(b.η) / (1 + only(b.Λ))
function Mycelium.factor_message(f::WeighFactor, target::Symbol, pol, inputs, prior, ps, st)
    n = get(st, :n, 0) + 1
    η = f.w + ps.a * sum(weigh, values(inputs); init = 0.0) + weigh(prior) / 3 + 0.01n + 0.1findfirst(==(target), f.names)
    return GaussianBelief([η], fill(1.0 + length(inputs), 1, 1)), (; n)
end

function weigh_builder(rng, nv, nf)
    b = GraphBuilder()
    foreach(i -> variable!(b, Symbol(:v, i), 1), 1:nv)
    for k in 1:nf
        vs = randperm(rng, nv)[1:rand(rng, 1:3)]
        names = Tuple(Symbol(:c, i) for i in eachindex(vs))
        factor!(b, Symbol(:f, k), WeighFactor(names, randn(rng)))
        foreach((c, v) -> connect!(b, Symbol(:f, k), c, Symbol(:v, v)), names, vs)
    end
    return b
end

pool(bs) = isempty(bs) ? TrivialBelief() : GaussianBelief(foldl(+, (b.η for b in bs)), foldl(+, (b.Λ for b in bs)))
# One message from its definition; `M` maps (edge, kind) to a message, `counts` factor names to their states.
function defined_message(g, M, counts, ps, t)
    e = g.edges[t.edge]; f = g.factors[e.factor]
    cavity = pool([M[(i, :to_variable)] for i in g.edges_of_variable[e.variable] if i != t.edge && haskey(M, (i, :to_variable))])
    t.kind === :to_factor && return cavity
    ins = [i for i in g.edges_of_factor[e.factor] if i != t.edge && !(get(M, (i, :to_factor), TrivialBelief()) isa TrivialBelief)]
    inputs = NamedTuple{Tuple(g.edges[i].channel for i in ins)}(Tuple(M[(i, :to_factor)] for i in ins))
    b, counts[f.name] = Mycelium.factor_message(f.factor, e.channel, nothing, inputs, cavity, ps[f.name], counts[f.name])
    return b
end
bits(b::GaussianBelief) = (only(b.η), only(b.Λ))
bits(::TrivialBelief) = nothing
function same_as_defined(g, sched, ps, st; sweeps = 3)
    s, M, counts = MessageStore(g), Dict{Tuple{Int,Symbol},Any}(), Dict{Symbol,Any}(pairs(st))
    for _ in 1:sweeps
        _, st = sweep!(s, g, sched, ps, st)
        new = sched isa FloodingSchedule ? Dict{Tuple{Int,Symbol},Any}() : M
        foreach(t -> new[(t.edge, t.kind)] = defined_message(g, M, counts, ps, t), tasks(sched))
        M = new
        all((((e, kind), b),) -> bits(getproperty(s, kind)[e].belief) === bits(b), pairs(M)) || return false
        all(k -> st[k] === counts[k], keys(st)) || return false
    end
    return true
end
trees(g, rng) = (ks = Tuple(f.name for f in g.factors); (NamedTuple{ks}(Tuple((a = randn(rng),) for _ in ks)), NamedTuple{ks}(map(_ -> (n = 0,), ks))))

@testset "sweeps agree with the messages' definition, also after an edit (I2)" begin
    for seed in 1:12
        rng = Xoshiro(seed)
        g = build(weigh_builder(rng, 5, 7))
        ps, st = trees(g, rng)
        schedules(h) = (SequentialSchedule(shuffle(rng, all_tasks(h))), FloodingSchedule(all_tasks(h)))
        @test all(sch -> same_as_defined(g, sch, ps, st), schedules(g))
        @test !isempty(g.emit_plans)
        # Another factor under an old name, with the same channels (so the same keys of the plans), and one removed: edge ids move.
        b = GraphBuilder(g)
        replace_factor!(b, :f3, WeighFactor(g.factors[g.factor_index[:f3]].factor.names, 10.0))
        remove_factor!(b, :f1)
        h = build(b)
        @test isempty(h.emit_plans)
        ph, sh = Base.structdiff(ps, (f1 = 0,)), Base.structdiff(st, (f1 = 0,))
        @test all(sch -> same_as_defined(h, sch, ph, sh), schedules(h))
        @test all(p -> p === nothing || any(f -> f.factor === p.factor, h.factors), values(h.emit_plans))
        # new numbers in the old graph: its plans hold none
        pn, _ = trees(g, rng)
        @test all(sch -> same_as_defined(g, sch, pn, st), schedules(g))
    end
end

# I2: the key of a node is in the type of `ps` and `st`, so a function specialised on a tree is compiled again for every new structure
# (`infer!` on 599 factors: 1.7 s). Nothing that runs once per call or per sweep may be: no compiled signature may name a key.
# Whether the symbol occurs anywhere in a type. (Printing the types, or specialising this on them, took a minute.)
function mentions!(seen, @nospecialize(x), key)
    x === key && return true
    x isa Core.TypeofVararg && return isdefined(x, :T) && mentions!(seen, x.T, key)
    x isa Union && return mentions!(seen, x.a, key) || mentions!(seen, x.b, key)
    x isa UnionAll && return mentions!(seen, x.body, key)
    x isa Union{Tuple,DataType} || return false
    return get!(seen, x) do
        seen[x] = false                   # a type that holds itself
        parts = x isa Tuple ? x : x.parameters
        for i in 1:(x isa Tuple ? nfields(x) : length(parts))
            mentions!(seen, x isa Tuple ? getfield(x, i) : parts[i], key) && return true
        end
        return false
    end
end
collect_methods!(ms, @nospecialize(f)) = (foreach(m -> m.module === Mycelium && push!(ms, m), methods(f)); ms)

@testset "inference is compiled once, not per structure (I2)" begin
    key = :only_in_this_graph
    b = weigh_builder(Xoshiro(3), 4, 5)
    variable!(b, :extra, 1); factor!(b, key, WeighFactor((:x,), 1.0)); connect!(b, key, :x, :extra)
    g = build(b); ps, st = trees(g, Xoshiro(4))
    for sch in (SequentialSchedule(all_tasks(g)), FloodingSchedule(all_tasks(g)), ResidualSchedule(; maxtasks = 4))
        infer!(g, sch, ps, (; st...); maxsweeps = 3)
    end
    # Every method of the package, the bodies of keyword functions included: they are bound under names of their own (`#init#…`), and a
    # call with keywords goes through `Core.kwcall`.
    methods_here = IdSet{Method}()
    for n in names(Mycelium; all = true, imported = true)
        f = isdefined(Mycelium, n) ? getfield(Mycelium, n) : nothing
        f isa Union{Function,Type} && collect_methods!(methods_here, f)
    end
    collect_methods!(methods_here, Core.kwcall)
    signatures(ms) = (mi.specTypes for m in ms for mi in Base.specializations(m))
    compiled = [m for m in methods_here if !isempty(signatures((m,)))]
    seen = IdDict{Any,Bool}()
    @test mentions!(seen, Tuple{typeof(infer!),Vector{typeof(ps)}}, key) && !mentions!(seen, Tuple{typeof(infer!),Vector{Int}}, key)
    @test any(m -> startswith(string(m.name), "#init#"), compiled) && any(m -> m.name === :_keypositions, compiled)       # the query sees them
    @test isempty([(m.name, T) for m in compiled for T in signatures((m,)) if mentions!(seen, T, key)])
end

# `infer!` is `solve` on an `InferenceProblem`, so a schedule's own `solve` or `init` is the place to replace the whole run or its cache
# (the review of #328 by Codex: for a while `infer!` passed over both).
struct OwnSolve <: Mycelium.AbstractSchedule end
Mycelium.solve(p::InferenceProblem, ::OwnSolve; note = :none) = (:own_solve, p.g, p.ps, p.st, note)
struct OwnInit{T} <: Mycelium.AbstractSchedule; tasks::T; end
Mycelium.tasks(s::OwnInit) = s.tasks
Mycelium.init(p::InferenceProblem, s::OwnInit; kwargs...) =
    Mycelium.init(InferenceProblem(p.g, map(x -> (a = 2x.a,), p.ps), p.st), SequentialSchedule(s.tasks); kwargs...)

@testset "infer! reaches a schedule's own solve and init (I2)" begin
    g = build(weigh_builder(Xoshiro(5), 4, 5)); ps, st = trees(g, Xoshiro(6))
    @test infer!(g, OwnSolve(), ps, st; note = :given) === (:own_solve, g, ps, st, :given)
    own = infer!(g, OwnInit(all_tasks(g)), ps, st; maxsweeps = 2)
    doubled = infer!(g, SequentialSchedule(all_tasks(g)), map(x -> (a = 2x.a,), ps), st; maxsweeps = 2)
    plain = infer!(g, SequentialSchedule(all_tasks(g)), ps, st; maxsweeps = 2)
    means(r) = map(b -> b isa TrivialBelief ? nothing : bits(b), values(r[1]))
    @test means(own) === means(doubled) !== means(plain)
end

# The cell a step writes into, where it could be shared by mistake: several tasks, an inference inside a factor's message, duals, and a step
# that throws (the review of #328: read, not run). `CellFactor` has no state, so that flooding really uses its threads.
struct CellFactor{F} <: AbstractLenticulumFactor; names::Tuple{Vararg{Symbol}}; w::Float64; inner::F; end
LenticulumCore.channels(f::CellFactor) = map(c -> LenticulumCore.Channel(c, nothing), f.names)
LenticulumCore.hasnopolarity(::CellFactor) = false
LenticulumCore.islearnable(::CellFactor) = true
LenticulumCore.supports_polarity(::CellFactor, ::Polarity) = true
Mycelium.repeatable_messages(::CellFactor) = true
function Mycelium.factor_message(f::CellFactor, target::Symbol, pol, inputs, prior, ps, st)
    η = f.w + ps.a * sum(weigh, values(inputs); init = 0.0) + weigh(prior) / 3 + 0.1findfirst(==(target), f.names) + f.inner(f, ps)
    return GaussianBelief([η], fill(one(η) + length(inputs), 1, 1)), st
end
no_inner(f, ps) = 0.0
function cell_graph(rng, inner; nv = 6, nf = 9)
    b = GraphBuilder(); foreach(i -> variable!(b, Symbol(:v, i), 1), 1:nv)
    for k in 1:nf
        vs = randperm(rng, nv)[1:rand(rng, 1:3)]; names = Tuple(Symbol(:c, i) for i in eachindex(vs))
        factor!(b, Symbol(:f, k), CellFactor(names, randn(rng), inner))
        foreach((c, v) -> connect!(b, Symbol(:f, k), c, Symbol(:v, v)), names, vs)
    end
    return build(b)
end
cell_trees(g, rng) = (ks = Tuple(f.name for f in g.factors); (NamedTuple{ks}(Tuple((a = randn(rng),) for _ in ks)), NamedTuple{ks}(map(_ -> (;), ks))))
const THREADED = DynamicScheduler(; ntasks = 8)
cell_schedules(g, rng) = (SequentialSchedule(shuffle(rng, all_tasks(g))), FloodingSchedule(all_tasks(g)), FloodingSchedule(all_tasks(g); scheduler = THREADED))

@testset "the step's cell: threads, nested inference, duals, a step that throws (I2)" begin
    @testset "seed $seed" for seed in 1:6
        rng = Xoshiro(seed)
        g = cell_graph(rng, no_inner); ps, st = cell_trees(g, rng)
        @test all(sch -> same_as_defined(g, sch, ps, st), cell_schedules(g, rng))

        # Each message runs an inference of its own, on another graph and by each kind of schedule; `defined_message` calls it outside any sweep.
        h = cell_graph(rng, no_inner; nv = 3, nf = 4); ph, sh = cell_trees(h, rng)
        @test all(cell_schedules(h, rng)) do sch
            nested = (f, ps) -> weigh(first(infer!(h, sch, map(x -> (a = x.a + ps.a,), ph), sh; maxsweeps = 2)[1]))
            gn = cell_graph(Xoshiro(seed), nested)
            all(s -> same_as_defined(gn, s, ps, st), cell_schedules(gn, rng))
        end

        # Duals: the values are those without, and the derivative is the difference quotient's.
        dual(x, dx) = Dual{:cell}(x, dx)
        pd = map(x -> (a = dual(x.a, 1.0),), ps)
        @test all(sch -> same_as_defined(g, sch, pd, st), cell_schedules(g, rng))
        for sch in cell_schedules(g, rng)
            sums(p) = (s = MessageStore(g); foreach(_ -> sweep!(s, g, sch, p, st), 1:3); sum(only(m.belief.η) for m in s.to_variable if m !== nothing))
            moved(ε) = sums(map(x -> (a = x.a + ε,), ps))
            d = sums(pd)
            @test value(d) === sums(ps)
            @test only(partials(d)) ≈ (moved(1e-5) - moved(-1e-5)) / 2e-5 rtol = 1e-6 atol = 1e-7
        end

        # A step that throws, in the middle of a sweep; then normal sweeps of the same graph, with the same schedule.
        fault = Ref(false)
        gt = cell_graph(Xoshiro(seed), (f, ps) -> fault[] && length(f.names) == 3 ? error("refused") : 0.0)
        @test any(f -> length(f.factor.names) == 3, gt.factors)
        for sch in cell_schedules(gt, rng)
            s = MessageStore(gt)
            sweep!(s, gt, sch, ps, st); before = copy(s.to_variable)
            fault[] = true
            @test_throws "refused" sweep!(s, gt, sch, ps, st)
            sch isa FloodingSchedule && @test all(s.to_variable .=== before)       # a flooding sweep commits at its end
            fault[] = false
            @test same_as_defined(gt, sch, ps, st)
            clean = MessageStore(gt); reset!(s)
            foreach(_ -> (sweep!(s, gt, sch, ps, st); sweep!(clean, gt, sch, ps, st)), 1:3)
            @test all(bits(a.belief) === bits(b.belief) for (a, b) in zip(s.to_variable, clean.to_variable))
        end
    end
end
