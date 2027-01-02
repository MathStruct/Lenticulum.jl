# ---------------------------------------------------------------------------
# Whole models and trainings in portable files (backlog Q66): a graph, its parameters and state, and
# whatever continues a training (schedule, messages, rule, optimiser state, random generator). The
# format is LenticulumCore's (`portable.jl` there); here are the descriptions of this package's types.
# What can be computed from the graph (adjacency, polarities, plans, queues) is not stored. See `portable.md`.
# ---------------------------------------------------------------------------

import LenticulumCore: portable_description, portable_construct, portable_shapes, portable_members, portable_shared, portable_refusal
using LenticulumCore: _refuse, _fit_trees, _save_portable, _load_portable

_require(ok::Bool, what) = ok || throw(ArgumentError(what))

# --- The structural factors ------------------------------------------------------

const _NO_TREES = (; ps = (;), st = (;))

portable_description(f::DataFactor) = (; f.channel, f.value)
portable_construct(::Type{DataFactor}, d::NamedTuple) = DataFactor(d.channel, d.value)
portable_shared(::Type{DataFactor}) = (:value,)
portable_shapes(::DataFactor) = _NO_TREES
portable_description(f::InputFactor) = (; f.channel, f.index)
portable_construct(::Type{InputFactor}, d::NamedTuple) = InputFactor(d.channel, d.index)
portable_shapes(::InputFactor) = (; ps = (;), st = nothing)                 # the data of the last call
portable_description(f::RelayFactor) = (; f.a, f.b)
portable_construct(::Type{RelayFactor}, d::NamedTuple) = RelayFactor(d.a, d.b)
portable_shapes(::RelayFactor) = _NO_TREES
portable_description(f::TableFactor) = (; f.dims, f.logtable)
portable_construct(::Type{TableFactor}, d::NamedTuple) = TableFactor(d.dims, d.logtable)
portable_shared(::Type{TableFactor}) = (:logtable,)
portable_shapes(::TableFactor) = _NO_TREES
portable_description(f::OptimiserFactor) = (; f.channel, f.rule)
portable_construct(::Type{OptimiserFactor}, d::NamedTuple) = OptimiserFactor(d.channel, d.rule)
portable_shapes(::OptimiserFactor) = (; ps = (;), st = nothing)

portable_description(f::OverlayFactor) =
    (; members = NamedTuple{f.names}(f.members), normalise = f.normalise === nothing ? nothing : Tuple(f.normalise))
portable_construct(::Type{OverlayFactor}, d::NamedTuple) = OverlayFactor(pairs(d.members)...; d.normalise)
portable_members(::Type{OverlayFactor}, d) = map(k -> (:members, k) => (k,), keys(d.members))
function portable_shapes(f::OverlayFactor)
    shapes = map(portable_shapes, f.members)
    return (; ps = NamedTuple{f.names}(map(s -> s.ps, shapes)), st = NamedTuple{f.names}(map(s -> s.st, shapes)))
end

portable_description(f::ExposedFactor) = (; f.factor, f.params, f.chans, f.shapes)
function portable_construct(::Type{ExposedFactor}, d::NamedTuple)
    n = length(d.params)
    d.params isa Tuple{Vararg{Symbol}} && d.chans isa NTuple{n,Symbol} && d.shapes isa NTuple{n,Tuple{Vararg{Int}}} ||
        throw(ArgumentError("an exposed factor needs a channel and a size for each parameter"))
    inner = portable_shapes(d.factor).ps
    inner === nothing || all(i -> get(inner, d.params[i], nothing) === d.shapes[i], 1:n) ||
        throw(ArgumentError("the exposed blocks are not blocks of the factor of these sizes"))
    own = map(LenticulumCore.channelname, LenticulumCore.channels(d.factor))
    _require(allunique(d.params) && allunique(d.chans) && isdisjoint(own, d.chans), "exposed blocks and channels must be distinct")
    return ExposedFactor(d.factor, d.params, d.chans, d.shapes, any(c -> c in d.params, own))
end
portable_members(::Type{ExposedFactor}, d) = ((:factor,) => (),)            # what is exposed is missing in its parameters
function portable_shapes(f::ExposedFactor)
    ps, st = portable_shapes(f.factor)
    ps === nothing || (ps = NamedTuple{filter(k -> !(k in f.params), keys(ps))}(ps))
    return (; ps, st)
end

function portable_description(f::ClusterFactor)
    return (; names = Tuple(f.names), keys = Tuple(f.keys), factors = copy(f.factors), wiring = Tuple(NamedTuple(w) for w in f.wiring),
              variables = NamedTuple(v => f.dims[v] for v in f.variables), discrete = Tuple(f.discrete), boundary = Tuple(f.boundary))
end
function portable_construct(::Type{ClusterFactor}, d::NamedTuple)
    n, vs = length(d.factors), d.variables
    d.names isa NTuple{n,Symbol} && d.keys isa NTuple{n,Symbol} && d.wiring isa NTuple{n,NamedTuple} && d.discrete isa Tuple{Vararg{Symbol}} && d.boundary isa Tuple{Vararg{Symbol}} ||
        throw(ArgumentError("a cluster node needs a name, a parameter key and a wiring for each factor"))
    _require(all(k -> k isa Int && k >= 1, values(vs)), "the dimensions of a cluster's variables must be positive")
    _require(allunique(d.discrete) && allunique(d.boundary) && issubset(d.discrete, keys(vs)) && issubset(d.boundary, keys(vs)), "a cluster node names a variable it does not have")
    discrete = Set{Symbol}()
    for (f, w) in zip(d.factors, d.wiring)
        _require(_has_cluster_form(f), "a $(nameof(typeof(f))) has no cluster_form")
        channels = Dict{Symbol,Any}(LenticulumCore.channelname(c) => LenticulumCore.channelspace(c) for c in LenticulumCore.channels(f))
        _require(issetequal(keys(w), keys(channels)) && all(ch -> w[ch] isa Symbol && get(vs, w[ch], nothing) == channels[ch], keys(w)),
                 "the wiring of a cluster node does not fit its factors")
        sws = cluster_switch(f)
        sws === nothing || union!(discrete, map(s -> w[s], sws isa Symbol ? (sws,) : sws))
    end
    _require(issetequal(discrete, d.discrete), "the discrete variables of a cluster node are not those its factors switch on")
    variables = collect(Symbol, keys(vs))
    return ClusterFactor(collect(Symbol, d.names), collect(Symbol, d.keys), Any[f for f in d.factors], [collect(Pair{Symbol,Symbol}, pairs(w)) for w in d.wiring],
                         variables, Dict{Symbol,Int}(pairs(vs)), collect(Symbol, d.discrete), [v for v in variables if !(v in d.discrete)], collect(Symbol, d.boundary))
end
portable_members(::Type{ClusterFactor}, d) = unique((:factors, i) => (k,) for (i, k) in enumerate(d.keys))
function portable_shapes(f::ClusterFactor)
    names = Tuple(_unique_keys(f))
    shapes = map(k -> portable_shapes(f.factors[findfirst(==(k), f.keys)]), names)
    return (; ps = NamedTuple{names}(map(s -> s.ps, shapes)), st = NamedTuple{names}(map(s -> s.st, shapes)))
end

portable_refusal(::PriorFactor) = "it holds the function nlogp, and functions are not stored; a Gaussian prior is Lenticulum's GaussianPrior, a table a TableFactor"
portable_refusal(::LossFactor) = "it holds the loss function, and functions are not stored; build the graph again in code"

# --- Rules -----------------------------------------------------------------------

for T in (BeliefPropagation, MeanField, ExpectationPropagationRule)
    @eval portable_description(::$T) = (;)
    @eval portable_construct(::Type{$T}, d::NamedTuple) = $T()
end
portable_description(r::MixtureReduction) = (; r.maxcomponents)
portable_construct(::Type{MixtureReduction}, d::NamedTuple) = MixtureReduction(d.maxcomponents)
portable_description(r::GradientDescent) = (; r.η)
portable_construct(::Type{GradientDescent}, d::NamedTuple) = GradientDescent(d.η)
for T in (Momentum, Nesterov)
    @eval portable_description(r::$T) = (; r.η, r.γ)
    @eval portable_construct(::Type{$T}, d::NamedTuple) = $T(d.η, d.γ)
end

# --- The graph -------------------------------------------------------------------

const _DIRECTIONS = (bidirectional = Bidirectional(), emitting = Emitting(), absorbing = Absorbing())
_direction_name(d::EdgeDirection) = something(findfirst(==(d), _DIRECTIONS), :unknown)

# Every factor object once, and the nodes point to it: replicas that share a factor share it again.
function portable_description(g::FactorGraph)
    place(table, ids, x) = get!(() -> (push!(table, x); length(table)), ids, x)
    factors, rules, couplings = Any[], Any[], Any[]
    fid, rid, cid = IdDict{Any,Int}(), IdDict{Any,Int}(), IdDict{Any,Int}()
    return (; variables = Any[(v.name, v.space) for v in g.variables],
              nodes = Any[(f.name, place(factors, fid, f.factor), f.params, f.freeze, place(rules, rid, f.rule)) for f in g.factors],
              edges = Any[(e.factor, e.channel, e.variable, _direction_name(e.direction), place(couplings, cid, e.coupling), e.detach) for e in g.edges],
              plates = Any[(pl.name, pl.variables, pl.factors, pl.edges, pl.weight) for pl in g.plates],
              factors, rules, couplings)
end
# through the builder, which checks names, ports, ties and the weights of plates
function portable_construct(::Type{FactorGraph}, d::NamedTuple)
    b = GraphBuilder()
    for (name, space) in d.variables
        variable!(b, name, space)
    end
    for (name, factor, params, freeze, rule) in d.nodes
        f = d.factors[factor]
        f isa LenticulumCore.AbstractLenticulumFactor || throw(ArgumentError("node :$name holds a $(typeof(f)), not a factor"))
        factor!(b, name, f; freeze, rule = d.rules[rule], params)
    end
    for (factor, channel, variable, direction, coupling, detach) in d.edges
        connect!(b, b.factors[factor].name, channel, b.variables[variable].name; direction = _DIRECTIONS[direction], coupling = d.couplings[coupling], detach)
    end
    for (name, variables, factors, edges, weight) in d.plates
        pl = Plate(name, size(edges, 2), variables, factors, edges, _plate_weight_value(weight))
        _check_plate(b, pl)
        push!(b.plates, pl)
    end
    _check_ties(b.factors)
    foreach(pl -> _check_plate_weight(b, pl), b.plates)
    return _freeze_graph(b, copy(b.factors))
end
# What `plate!` makes sure of: each row is one template position, in every replica the same.
function _check_plate(b::GraphBuilder, pl::Plate)
    fail(what) = throw(ArgumentError("plate :$(pl.name): $what"))
    any(q -> q.name === pl.name, b.plates) && fail("there are two of this name")
    pl.n >= 1 && size(pl.variables, 2) == size(pl.factors, 2) == pl.n || fail("its tables have different numbers of replicas")
    for (ids, all_) in ((pl.variables, b.variables), (pl.factors, b.factors), (pl.edges, b.edges))
        all(i -> 1 <= i <= length(all_), ids) && allunique(ids) || fail("its tables name a node or an edge that is not there, or one twice")
    end
    at(ids) = Dict{Int,NTuple{2,Int}}(ids[k, i] => (k, i) for i in axes(ids, 2) for k in axes(ids, 1))
    vat, fat = at(pl.variables), at(pl.factors)
    # an end of an edge: its row in the plate, or the node outside it
    function place(table, id, i)
        k, j = get(table, id, (0, i))
        j == i || fail("an edge joins two replicas")
        return k == 0 ? -id : k
    end
    for r in axes(pl.edges, 1)
        kind(i) = (e = b.edges[pl.edges[r, i]]; (place(fat, e.factor, i), e.channel, place(vat, e.variable, i), e.direction, e.coupling, e.detach))
        first_ = kind(1)
        first_[1] < 0 && first_[3] < 0 && fail("it holds an edge between nodes outside it")
        all(i -> isequal(kind(i), first_), 2:pl.n) || fail("its replicas are not alike")
    end
    return nothing
end
portable_members(::Type{FactorGraph}, d) = unique((:factors, n[2]) => (n[3],) for n in d.nodes)
function portable_shapes(g::FactorGraph)
    shapes = Dict{Symbol,Any}()
    known = IdDict{Any,Any}()                         # replicas share their factors
    for f in g.factors
        s = get!(() -> portable_shapes(f.factor), known, f.factor)
        get!(shapes, f.params, s) == s || _refuse("the factors that read the parameters :", f.params, " need parameters of different sizes")
    end
    names = parameter_keys(g)
    tree(part) = NamedTuple{names}(Tuple(Any[shapes[k][part] for k in names]))
    return (; ps = tree(:ps), st = tree(:st))
end

# --- Schedules: the order of the messages, without what is made from the graph or kept between sweeps ---

_task_data(ts::Vector{MessageTask}) = (; edges = Int[t.edge for t in ts], to_factor = Bool[t.kind === :to_factor for t in ts])
function _tasks_from(d)
    d.edges isa Vector{Int} && d.to_factor isa Vector{Bool} && length(d.edges) == length(d.to_factor) && all(>=(1), d.edges) ||
        throw(ArgumentError("a list of tasks needs an edge and a direction for each"))
    return MessageTask[f ? to_factor_task(e) : to_variable_task(e) for (e, f) in zip(d.edges, d.to_factor)]
end

# made when asked for: their defaults hold the number of threads of the running process
_schedulers() = (serial = SerialScheduler(), dynamic = DynamicScheduler(), static = StaticScheduler())
function _scheduler_name(s::Scheduler)
    name = findfirst(==(s), _schedulers())
    name === nothing && _refuse("a schedule with a ", s, " cannot be stored: only `SerialScheduler()`, `DynamicScheduler()` and `StaticScheduler()` without settings, which belong to a machine")
    return name
end

for T in (SequentialSchedule, HybridSchedule)
    @eval portable_description(s::$T) = (; tasks = _task_data(s.tasks))
    @eval portable_construct(::Type{$T}, d::NamedTuple) = $T(_tasks_from(d.tasks))
end
portable_description(s::FloodingSchedule) = (; tasks = _task_data(s.tasks), scheduler = _scheduler_name(s.scheduler))
portable_construct(::Type{FloodingSchedule}, d::NamedTuple) = FloodingSchedule(_tasks_from(d.tasks); scheduler = _schedulers()[d.scheduler])
portable_description(s::TreeSchedule) = (; inward = _task_data(s.inward), outward = _task_data(s.outward), s.pruned)
portable_construct(::Type{TreeSchedule}, d::NamedTuple) = TreeSchedule(_tasks_from(d.inward), _tasks_from(d.outward), d.pruned)
portable_description(s::ForwardBackwardSchedule) = (; forward = _task_data(s.forward), backward = _task_data(s.backward))
portable_construct(::Type{ForwardBackwardSchedule}, d::NamedTuple) = ForwardBackwardSchedule(_tasks_from(d.forward), _tasks_from(d.backward))
portable_description(s::ResidualSchedule) = (; s.maxtasks, s.reuse)
portable_construct(::Type{ResidualSchedule}, d::NamedTuple) = ResidualSchedule(d.maxtasks; d.reuse)
portable_description(s::AndersonSchedule) = (; s.inner, s.m, s.ridge)
portable_construct(::Type{AndersonSchedule}, d::NamedTuple) = AndersonSchedule(d.inner; d.m, d.ridge)

portable_description(s::PlateSchedule) =
    (; tasks = _task_data(tasks(s)), lengths = Int[length(grp) for grp in s.groups], s.hybrid, planned = !isempty(s.groups) && (s.graph !== nothing || any(!isnothing, s.plans)))
function portable_construct(::Type{PlateSchedule}, d::NamedTuple)
    ts = _tasks_from(d.tasks)
    d.lengths isa Vector{Int} && all(l -> 1 <= l <= length(ts), d.lengths) && sum(widen, d.lengths; init = widen(0)) == length(ts) || throw(ArgumentError("the groups do not divide the tasks"))
    stops = cumsum(d.lengths)
    groups = Vector{MessageTask}[ts[(stop - l + 1):stop] for (l, stop) in zip(d.lengths, stops)]
    # `missing` marks plans that `_attach` makes for the graph
    return PlateSchedule(groups, Any[d.planned ? missing : nothing for _ in groups], d.hybrid)
end
# these two are made from the graph: until `_attach` they hold what is needed for that
portable_description(s::GroupedSchedule) = (; s.inner, s.atleast, s.stacked, s.reuse)
portable_construct(::Type{GroupedSchedule}, d::NamedTuple) =
    GroupedSchedule(d.inner, MessageTask[], Vector{_TaskGroup}[], d.atleast, d.stacked, d.reuse, WeakKeyDict{MessageStore,_GroupedMemory}())
portable_description(s::ChainSchedule) = (; s.spine, scheduler = _scheduler_name(s.scheduler))
portable_construct(::Type{ChainSchedule}, d::NamedTuple) =
    ChainSchedule(copy(d.spine), Int[], NTuple{2,Int}[], MessageTask[], MessageTask[], _schedulers()[d.scheduler])

# --- Messages ------------------------------------------------------------------------
#
# Beliefs are LenticulumCore's. Messages share arrays (the replicas of a plate one precision), and the batched rules ask
# by identity whether they do, so the arrays stay shared. Flags and labels are copied: one block may stand on both sides of a variable.

portable_description(b::TrivialBlock) = (; b.n)
portable_construct(::Type{TrivialBlock}, d::NamedTuple) = TrivialBlock(d.n)
portable_description(b::PointBlock) = (; b.X)
portable_construct(::Type{PointBlock}, d::NamedTuple) = PointBlock(d.X)
portable_shared(::Type{PointBlock}) = (:X,)
portable_description(b::GaussianBlock) = (; b.η, Λ = _shared(b) ? b.Λ : Any[Λ for Λ in b.Λ], improper = copy(b.improper))
function portable_construct(::Type{GaussianBlock}, d::NamedTuple)
    n = size(d.η, 1)
    _require(all(Λ -> size(Λ) == (n, n), d.Λ isa AbstractMatrix ? (d.Λ,) : d.Λ), "each precision must be $n × $n")
    return GaussianBlock(d.η, d.Λ isa AbstractMatrix ? d.Λ : identity.(d.Λ), d.improper)
end
portable_shared(::Type{GaussianBlock}) = (:η, :Λ)
portable_description(b::CategoricalBlock) = (; b.logp, labels = LenticulumCore._plain_list(b.labels, copy))
function portable_construct(::Type{CategoricalBlock}, d::NamedTuple)
    d.labels === nothing || d.labels isa Vector && length(d.labels) == size(d.logp, 1) || throw(ArgumentError("need one label per state"))
    return CategoricalBlock(d.logp, LenticulumCore._from_list(d.labels))
end
portable_shared(::Type{CategoricalBlock}) = (:logp,)
portable_description(b::MixtureBlock) = (; b.η, b.Λ, b.logw, b.improper)
portable_construct(::Type{MixtureBlock}, d::NamedTuple) = MixtureBlock(d.η, d.Λ, d.logw, d.improper)
portable_shared(::Type{MixtureBlock}) = (:η, :Λ, :logw)
portable_description(b::ComponentMixtureBlock) = (; b.η, Λs = Any[Λ for Λ in b.Λs], b.logw, improper = copy(b.improper))
portable_construct(::Type{ComponentMixtureBlock}, d::NamedTuple) = ComponentMixtureBlock(d.η, identity.(d.Λs), d.logw, d.improper)
portable_shared(::Type{ComponentMixtureBlock}) = (:η, :Λs, :logw)
portable_description(b::VectorBlock) = (; beliefs = copy(b.beliefs))
portable_construct(::Type{VectorBlock}, d::NamedTuple) = VectorBlock(copy(d.beliefs))

_messages_data(m::EdgeMessages) = (; beliefs = copy(m.beliefs), iterations = copy(m.iterations),
    blocks = Any[b === nothing ? nothing : (b.belief, b.iteration) for b in m.blocks])
function _messages_from(d, rows)
    n = length(d.beliefs)
    length(d.iterations) == n && length(d.blocks) == length(rows) || throw(ArgumentError("a message store needs a sweep for each message and a block for each row"))
    all(b -> b === nothing || b isa LenticulumCore.AbstractBelief, d.beliefs) || throw(ArgumentError("a message must be a belief"))
    m = EdgeMessages(n, rows)
    copyto!(m.beliefs, d.beliefs); copyto!(m.iterations, d.iterations)
    for (r, x) in enumerate(d.blocks)
        x === nothing && continue
        b, iteration = x
        b isa BeliefBlock && nreplicas(b) == length(rows[r]) || throw(ArgumentError("a block of messages does not fit its row"))
        m.blocks[r] = Message(b, iteration::Int)
    end
    return m
end
portable_description(s::MessageStore) =
    (; s.iteration, rows = Any[copy(r) for r in s.to_variable.rows], to_variable = _messages_data(s.to_variable), to_factor = _messages_data(s.to_factor),
       pins = Any[(v, s.pins[v]) for v in sort!(collect(keys(s.pins)))])
function portable_construct(::Type{MessageStore}, d::NamedTuple)
    rows = Vector{Int}[copy(r) for r in d.rows]
    length(d.to_variable.beliefs) == length(d.to_factor.beliefs) || throw(ArgumentError("a message store holds both directions of each edge"))
    return MessageStore(_messages_from(d.to_variable, rows), _messages_from(d.to_factor, rows), d.iteration, Dict{Int,Any}(d.pins))
end
portable_shared(::Type{MessageStore}) = (:pins,)                            # the messages of a pinned variable hold its value

# An accelerated schedule with its memory for the store that is saved with it: the next sweep mixes the last ones.
# A schedule only so that another one can hold it, until `_attach`.
struct _AndersonState{S<:AndersonSchedule} <: AbstractSchedule
    schedule::S
    memory::_AndersonMemory{Float64}
end
portable_description(s::_AndersonState) =
    (; s.schedule, layout = Any[l for l in s.memory.layout], w = copy(s.memory.w), X = Any[copy(x) for x in s.memory.X], G = Any[copy(x) for x in s.memory.G], s.memory.restarts)
function portable_construct(::Type{_AndersonState}, d::NamedTuple)
    layout = Tuple{Symbol,Int,Int}[l for l in d.layout]
    n = sum(((_, _, k),) -> widen(k) * (widen(k) + 3) ÷ 2, layout; init = widen(0))
    _require(all(l -> l[1] in (:to_factor, :to_variable) && l[3] >= 0, layout) && length(d.w) == n && length(d.X) == length(d.G) && all(x -> length(x) == n, d.X) &&
             all(x -> length(x) == n, d.G), "the memory of an AndersonSchedule does not fit its messages")
    return _AndersonState(d.schedule, _AndersonMemory{Float64}(layout, copy(d.w), Vector{Float64}[copy(x) for x in d.X], Vector{Float64}[copy(x) for x in d.G], d.restarts))
end

# --- What belongs to the graph ---------------------------------------------------------

# `f(x)` for every schedule and store in a tree of plain data
function _map_parts(f, @nospecialize(x), depth = 0, seen = IdDict{Any,Any}())          # each list once, also if it occurs again
    depth <= LenticulumCore._LIST_DEPTH || _refuse("a part is nested too deeply, or a list contains itself")
    map_(ys) = Any[_map_parts(f, y, depth + 1, seen) for y in ys]
    return x isa NamedTuple ? NamedTuple{keys(x)}(Tuple(map_(values(x)))) : x isa Tuple ? Tuple(map_(x)) : x isa Vector{Any} ? (haskey(seen, x) ? seen[x] : (seen[x] = map_(x))) : f(x)
end
function _find_store(parts)
    stores, accelerated = MessageStore[], false
    _map_parts(x -> (x isa MessageStore && push!(stores, x); accelerated |= x isa Union{AndersonSchedule,_AndersonState}; x), parts)
    length(stores) > 1 && accelerated && _refuse("an AndersonSchedule keeps a memory for its messages, and there are ", length(stores), " stores of messages; use one file for each")
    return length(stores) == 1 ? only(stores) : nothing
end

_detach(x, store) = x
function _detach(s::AndersonSchedule, store)
    inner = _detach(s.inner, store)                         # which may have a memory, too
    mem = store === nothing ? nothing : get(s.memory, store, nothing)
    inner === s.inner || (s = AndersonSchedule(inner; s.m, s.ridge))
    mem === nothing && return s
    mem isa _AndersonMemory{Float64} || _refuse("the AndersonSchedule's memory holds ", eltype(eltype(mem.G)), " numbers; call `empty!(schedule.memory)` before saving")
    return _AndersonState(s, mem)
end


_attach(x, g, store) = x
_attach(s::AbstractSchedule, g, store) = (_check_tasks(s, tasks(s), g); s)
_attach(s::ResidualSchedule, g, store) = s
function _check_tasks(s, ts, g)
    all(t -> t.edge <= nedges(g), ts) || _refuse("the ", nameof(typeof(s)), " is not one for this graph: it has tasks on edges that the graph does not have")
    return nothing
end
_attach(s::AndersonSchedule, g, store) = AndersonSchedule(_attach(s.inner, g, store); s.m, s.ridge)
function _attach(s::_AndersonState, g, store)
    store === nothing && _refuse("the memory of an AndersonSchedule is stored without its messages")
    all(l -> l[2] in 1:nedges(g), s.memory.layout) || _refuse("the memory of the AndersonSchedule is not one for this graph")
    sched = _attach(s.schedule, g, store)
    sched.memory[store] = s.memory
    return sched
end
function _attach(s::PlateSchedule, g, store)
    _check_tasks(s, tasks(s), g)
    all(isnothing, s.plans) && return s
    index = _row_index(g)
    return PlateSchedule(s.groups, Any[_group_plan(g, grp, index) for grp in s.groups], s.hybrid, g)
end
_attach(s::GroupedSchedule, g, store) = grouped_schedule(g, _attach(s.inner, g, store); s.atleast, s.stacked, s.reuse)
function _attach(s::ChainSchedule, g, store)
    !isempty(s.spine) && all(v -> v in 1:nvariables(g), s.spine) || _refuse("the ChainSchedule is not one for this graph")
    new = chain_schedule(g; ends = (g.variables[first(s.spine)].name, g.variables[last(s.spine)].name), s.scheduler)
    new.spine == s.spine || _refuse("the ChainSchedule is not one for this graph")
    return new
end
function _attach(s::MessageStore, g, store)
    length(s.to_variable) == nedges(g) && s.to_variable.rows == s.to_factor.rows == _block_rows(g) && all(v -> v in 1:nvariables(g), keys(s.pins)) ||
        _refuse("the MessageStore is not one for this graph")
    return s
end

# --- Models ------------------------------------------------------------------------------

const _MODEL = ("graph", "ps", "st", "parts")

function _fit_model(g, ps, st, parts)
    g isa FactorGraph || _refuse("a model needs a FactorGraph; got a ", typeof(g))
    ps isa NamedTuple && st isa NamedTuple && parts isa NamedTuple || _refuse("ps and st must be named tuples; got ", typeof(ps), " and ", typeof(st))
    isdisjoint(keys(parts), (:graph, :ps, :st)) || _refuse("a part of a model cannot be called graph, ps or st")
    # a state may name only some nodes (`with_data` on an empty one names the inputs): the others get an empty one
    empty_ = filter(k -> !haskey(st, k), parameter_keys(g))
    ps, st = _fit_trees(g, ps, merge(st, NamedTuple{empty_}(map(_ -> (;), empty_))))
    for f in g.factors
        paths = LenticulumCore._freeze_paths(f.freeze)
        paths === :all || all(p -> _has_path(ps[f.params], p), paths) || _refuse("a frozen path of :", f.name, " is not in its parameters")
    end
    store = _find_store(parts)
    parts = try
        _map_parts(x -> _attach(x, g, store), parts)
    catch e
        e isa Union{ArgumentError,DimensionMismatch,BoundsError} || rethrow()
        _refuse("a schedule is not one for this graph: ", first(split(sprint(showerror, e), '\n')))
    end
    return (; graph = g, ps, st, parts...)
end

"""
    save_model(path, g::FactorGraph, ps, st = (;); parts...)

Write a whole model to the file `path`: the graph (variables, factors, edges, plates, which nodes share which parameters), its parameters and state, and under any further names
what belongs to it or continues its training. [`load_model`](@ref) gives all of it back, in another process too. The format is that of
[`save_node`](@ref LenticulumCore.save_node) and holds no code.

```julia
r = train!(store, g, ps, st; schedule, steps = 1000, rule, ad)
save_model("model.safetensors", g, r.ps, r.st; schedule, messages = store, rule, r.optimiser_state, rng, settings = (; sweeps = 2), step = 1000)

m = load_model("model.safetensors")
train!(m.messages, m.graph, m.ps, m.st; m.schedule, m.rule, m.optimiser_state, steps = 1000, m.settings..., ad)   # the same steps, bit for bit
```

A part is plain data (numbers, symbols, strings, arrays, tuples, named tuples, `Vector{Any}`), a schedule, a `MessageStore`, an update rule, a belief, a `Xoshiro`, or a value of another registered type
([`register_portable!`](@ref LenticulumCore.register_portable!)). Anything else throws a [`PortableError`](@ref LenticulumCore.PortableError) that says why, and no file is written. What is made from the graph, such as the plans of a schedule,
is not stored and made again. An array of numbers that occurs in several places comes back as one array; a `Vector{Any}` comes back as a list of its own in each place. The AD backend and the data loader are not stored: see `portable.md`.
"""
function save_model(path::AbstractString, g, ps, st = (;); parts...)
    named = NamedTuple(parts)
    store = _find_store(named)
    return _save_portable(_fit_model, path, "model", _MODEL, g, (ps, st, _map_parts(x -> _detach(x, store), named)))
end

"""
    load_model(path; mmap = false) -> (; graph, ps, st, parts...)

Read a model that [`save_model`](@ref) wrote. `mmap = true` maps the arrays of `ps` and `st` read-only, as [`load_node`](@ref LenticulumCore.load_node) does, which is meant for inference and not for training.
Nothing in the file is run; what is unknown, damaged or does not fit together throws a [`PortableError`](@ref LenticulumCore.PortableError).
"""
load_model(path::AbstractString; mmap::Bool = false) = _load_portable(_fit_model, path, "model", _MODEL, mmap)

const _PORTABLE = (FactorGraph, DataFactor, InputFactor, RelayFactor, TableFactor, OptimiserFactor, OverlayFactor, ExposedFactor, ClusterFactor,
                   BeliefPropagation, MeanField, ExpectationPropagationRule, MixtureReduction, GradientDescent, Momentum, Nesterov,
                   SequentialSchedule, HybridSchedule, FloodingSchedule, TreeSchedule, ForwardBackwardSchedule, ResidualSchedule, AndersonSchedule, PlateSchedule,
                   GroupedSchedule, ChainSchedule, MessageStore, TrivialBlock, PointBlock, GaussianBlock, CategoricalBlock, MixtureBlock, ComponentMixtureBlock, VectorBlock)
function __init__()
    foreach(T -> LenticulumCore.register_portable!("Mycelium.$(nameof(T))", T), _PORTABLE)
    LenticulumCore.register_portable!("Mycelium.AndersonState", _AndersonState)
end
