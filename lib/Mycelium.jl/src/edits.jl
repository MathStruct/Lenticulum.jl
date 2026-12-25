# ---------------------------------------------------------------------------
# Structure edits on a built graph (Extending Mycelium §6, L-SPEC-010).
#
# A `FactorGraph` is immutable. An edit opens it as a builder (`GraphBuilder(g)`), changes it by
# name (the builder's `variable!`, `factor!`, `connect!`, and the removals below), and builds a new
# graph; `transfer` carries the messages of the edges both graphs share into a store for the new
# one, as a warm start. Nodes and edges are identified by name, so ids may change freely.
#
# See `edits.md`.
# ---------------------------------------------------------------------------

"""
    GraphBuilder(g::FactorGraph) -> GraphBuilder

A builder holding a copy of `g`'s variables, factors and edges, to be edited (`variable!`,
`factor!`, `connect!`, [`remove_factor!`](@ref), [`remove_variable!`](@ref),
[`disconnect!`](@ref), [`replace_factor!`](@ref)) and built again. Graphs with plates are refused:
their replica records would not survive the edits.
"""
function GraphBuilder(g::FactorGraph)
    isempty(g.plates) || throw(ArgumentError(
        "GraphBuilder(g): graphs with plates cannot be edited (edit the graph before `as_plate`)"))
    return _copy_builder(g)
end
# A builder holding g's nodes and edges, without its plate records.
function _copy_builder(g::FactorGraph)
    b = GraphBuilder()
    b.variables = copy(g.variables)
    b.factors = copy(g.factors)
    b.edges = copy(g.edges)
    b.variable_index = copy(g.variable_index)
    b.factor_index = copy(g.factor_index)
    b.ports = Set((e.factor, e.channel) for e in g.edges)
    return b
end

# Keep the marked variables, factors and edges, renumbering ids (names stay).
function _keep!(b::GraphBuilder, keepv, keepf, keepe)
    vmap, fmap = zeros(Int, length(b.variables)), zeros(Int, length(b.factors))
    vs, fs = VariableNode[], FactorNode[]
    for v in b.variables
        keepv[v.id] || continue
        push!(vs, VariableNode(length(vs) + 1, v.name, v.space)); vmap[v.id] = length(vs)
    end
    for f in b.factors
        keepf[f.id] || continue
        push!(fs, FactorNode(length(fs) + 1, f.name, f.factor, f.freeze, f.rule, f.params)); fmap[f.id] = length(fs)
    end
    es = Edge[]
    for (i, e) in enumerate(b.edges)
        keepe[i] && keepv[e.variable] && keepf[e.factor] || continue
        push!(es, Edge(fmap[e.factor], e.channel, vmap[e.variable], e.direction, e.coupling, e.detach))
    end
    b.variables, b.factors, b.edges = vs, fs, es
    b.variable_index = Dict(v.name => v.id for v in vs)
    b.factor_index = Dict(f.name => f.id for f in fs)
    b.ports = Set((e.factor, e.channel) for e in es)
    return b
end

"""
    remove_factor!(b::GraphBuilder, name) -> GraphBuilder

Remove a factor node and its edges. Ids are renumbered; names stay.
"""
function remove_factor!(b::GraphBuilder, name::Symbol)
    haskey(b.factor_index, name) || throw(ArgumentError("no factor :$name"))
    fid = b.factor_index[name]
    return _keep!(b, trues(length(b.variables)), [f.id != fid for f in b.factors], trues(length(b.edges)))
end
"""
    remove_variable!(b::GraphBuilder, name) -> GraphBuilder

Remove a variable and its edges. A factor left with an unconnected channel is allowed, as at
construction (its channel then resolves as latent).
"""
function remove_variable!(b::GraphBuilder, name::Symbol)
    haskey(b.variable_index, name) || throw(ArgumentError("no variable :$name"))
    vid = b.variable_index[name]
    return _keep!(b, [v.id != vid for v in b.variables], trues(length(b.factors)), trues(length(b.edges)))
end
"""
    disconnect!(b::GraphBuilder, factor, channel) -> GraphBuilder

Remove the edge of `factor`'s `channel`; `connect!` can attach the channel again.
"""
function disconnect!(b::GraphBuilder, factor::Symbol, channel::Symbol)
    haskey(b.factor_index, factor) || throw(ArgumentError("no factor :$factor"))
    fid = b.factor_index[factor]
    i = findfirst(e -> e.factor == fid && e.channel === channel, b.edges)
    i === nothing && throw(ArgumentError("channel :$channel of factor :$factor is not connected"))
    return _keep!(b, trues(length(b.variables)), trues(length(b.factors)), [j != i for j in eachindex(b.edges)])
end

"""
    replace_factor!(b::GraphBuilder, name, factor; freeze, rule, params) -> GraphBuilder

Put `factor` in node `name`, keeping the node's edges whose channels `factor` still has and
dropping the others; `freeze`, `rule` and `params` default to the node's. Its new channels are
connected with `connect!` as usual. Invalid freeze syntax raises `ArgumentError` before replacement. A sum node that gains an input is replaced this way.
"""
function replace_factor!(b::GraphBuilder, name::Symbol, factor; freeze = nothing, rule = nothing, params = nothing)
    haskey(b.factor_index, name) || throw(ArgumentError("no factor :$name"))
    fid = b.factor_index[name]
    f = b.factors[fid]
    spec = something(freeze, f.freeze)
    LenticulumCore._freeze_paths(spec)
    b.factors[fid] = FactorNode(fid, name, factor, spec, something(rule, f.rule), something(params, f.params))
    chans = Set(LenticulumCore.channelname(c) for c in LenticulumCore.channels(factor))
    return _keep!(b, trues(length(b.variables)), trues(length(b.factors)),
                  [e.factor != fid || e.channel in chans for e in b.edges])
end

"""
    transfer(s::MessageStore, g_old, g_new) -> MessageStore

A store for `g_new` holding `s`'s messages on every edge both graphs have: the same factor name,
channel, variable name and variable space, in the directions allowed by the new edge's polarity.
It also keeps the pins of the variables both have (with the same space). Other slots keep their
initial messages. A warm start: a message kept next to an edit (into a node whose
neighbourhood changed) is a starting point, and the schedule replaces it.
"""
function transfer(s::MessageStore, g_old::FactorGraph, g_new::FactorGraph)
    # the variable's space is part of the key: a variable re-added under its name with another
    # dimension keeps nothing
    key(g, e) = (g.factors[e.factor].name, e.channel, g.variables[e.variable].name, g.variables[e.variable].space)
    old = Dict(key(g_old, e) => i for (i, e) in enumerate(g_old.edges))
    t = MessageStore(g_new)
    for (i, e) in enumerate(g_new.edges)
        j = get(old, key(g_new, e), 0)
        j == 0 && continue
        if emits(e.direction)
            m = s.to_variable[j]
            m === nothing || (t.to_variable[i] = m)
        end
        if absorbs(e.direction)
            m = s.to_factor[j]
            m === nothing || (t.to_factor[i] = m)
        end
    end
    for (vid, value) in s.pins
        name = g_old.variables[vid].name
        v = get(g_new.variable_index, name, 0)
        v != 0 && isequal(g_new.variables[v].space, g_old.variables[vid].space) && (t.pins[v] = value)
    end
    t.iteration = s.iteration
    return t
end

# `g` without the factor nodes `names`. A plate that loses a node in every replica stays a plate, with its weight; one that
# loses it in some replicas only becomes ordinary nodes, which a weighted plate cannot.
function _without_factors(g::FactorGraph, names)
    gone = Set{Symbol}(names)
    b = _copy_builder(g)
    foreach(nm -> remove_factor!(b, nm), gone)
    edge_id = Dict((e.factor, e.channel) => i for (i, e) in enumerate(b.edges))
    for pl in g.plates
        lost = [g.factors[f].name in gone for f in pl.factors]
        rows = [all(lost[r, :]) for r in axes(lost, 1)]
        if any(any(lost[r, :]) && !rows[r] for r in axes(lost, 1))
            isone(pl.weight) || throw(ArgumentError(
                "plate :$(pl.name) has the weight $(pl.weight): remove a node from all of its replicas or from none"))
            continue
        end
        factor(f) = b.factor_index[g.factors[f].name]
        kept = [g.edges[e].factor ∉ view(pl.factors, rows, :) for e in pl.edges]
        edges = [edge_id[(factor(g.edges[e].factor), g.edges[e].channel)] for e in pl.edges[vec(all(kept; dims = 2)), :]]
        push!(b.plates, Plate(pl.name, pl.n, map(v -> b.variable_index[g.variables[v].name], pl.variables),
                              map(factor, pl.factors[.!rows, :]), edges, pl.weight))
    end
    return build(b)
end

"""
    first_replicas(g, n; plate = nothing) -> FactorGraph

`g` with only the first `n` replicas of a plate, for a batch that is smaller than the others. A weight ``w`` other than 1 becomes
``w\\,B/n`` with ``B`` the plate's size, so that the plate stands for as many points as before. Everything else keeps its name, factor, edges and
parameter key. [`transfer`](@ref) carries a schedule or a store over.
"""
function first_replicas(g::FactorGraph, n::Integer; plate = nothing)
    pl = _plate(g, plate)
    1 <= n <= pl.n || throw(ArgumentError("first_replicas: plate :$(pl.name) has $(pl.n) replicas; got n = $n"))
    n == pl.n && return g
    keepv, keepf = trues(nvariables(g)), trues(nfactors(g))
    keepv[vec(pl.variables[:, n+1:end])] .= false; keepf[vec(pl.factors[:, n+1:end])] .= false
    keepe = [keepv[e.variable] && keepf[e.factor] for e in g.edges]
    cut = findfirst(e -> keepf[e.factor] && !keepv[e.variable], g.edges)
    cut === nothing || throw(ArgumentError(
        "first_replicas: factor :$(g.factors[g.edges[cut].factor].name) outside plate :$(pl.name) is connected to a replica that would go"))
    vmap, fmap, emap = cumsum(keepv), cumsum(keepf), cumsum(keepe)
    b = _keep!(_copy_builder(g), keepv, keepf, keepe)
    for q in g.plates
        m = q.name === pl.name ? n : q.n
        w = q.name === pl.name && !isone(q.weight) ? q.weight * q.n // n : q.weight
        push!(b.plates, Plate(q.name, m, vmap[q.variables[:, 1:m]], fmap[q.factors[:, 1:m]], emap[q.edges[:, 1:m]], w))
    end
    return build(b)
end

"""
    transfer(schedule, g_old, g_new) -> schedule

The schedule of the same kind for `g_new`, with `schedule`'s tasks on the edges that both graphs have (matched by name, as for a store), in the
same order. An edge that only `g_new` has gets no task.
"""
function transfer(sched::AbstractSchedule, g_old::FactorGraph, g_new::FactorGraph)
    key(g, e) = (g.factors[e.factor].name, e.channel, g.variables[e.variable].name)
    new = Dict(key(g_new, e) => i for (i, e) in enumerate(g_new.edges))
    id = [get(new, key(g_old, e), 0) for e in g_old.edges]
    return _map_tasks(sched, ts -> [MessageTask(id[t.edge], t.kind) for t in ts if id[t.edge] != 0], g_new)
end
_map_tasks(s::SequentialSchedule, f, _) = SequentialSchedule(f(s.tasks))
_map_tasks(s::FloodingSchedule, f, _) = FloodingSchedule(f(s.tasks); s.scheduler)
_map_tasks(s::TreeSchedule, f, _) = TreeSchedule(f(s.inward), f(s.outward), s.pruned)
_map_tasks(s::ForwardBackwardSchedule, f, _) = ForwardBackwardSchedule(f(s.forward), f(s.backward))
_map_tasks(s::HybridSchedule, f, _) = HybridSchedule(f(s.tasks))
_map_tasks(s::ResidualSchedule, f, _) = ResidualSchedule(s.maxtasks; s.reuse)
_map_tasks(s::AndersonSchedule, f, g) = AndersonSchedule(_map_tasks(s.inner, f, g); s.m, s.ridge)
function _map_tasks(s::PlateSchedule, f, g)
    groups = filter!(!isempty, Vector{MessageTask}[f(grp) for grp in s.groups]); index = _row_index(g)
    return PlateSchedule(groups, Any[_group_plan(g, grp, index) for grp in groups], s.hybrid, g)
end
_map_tasks(s::AbstractSchedule, _, _) = throw(ArgumentError("transfer: no rule for a $(nameof(typeof(s)))"))
