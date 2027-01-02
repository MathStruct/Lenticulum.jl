# ---------------------------------------------------------------------------
# Plates: one template, replicated over n observations, with tied parameters.
#
# A plate is built by calling a template function once per replica on a `PlateBuilder`, which
# names the replica's own variables and factors `name[i]` and resolves any other name to the
# enclosing graph (a shared variable or factor). The graph is unrolled: every replica is an
# ordinary set of nodes, so inference, the free energy and every gradient path are the ones of
# any graph. What the plate adds:
#
#   - parameter tying: a factor inside the plate reads the parameter entry of its template
#     name, so the replicas share one parameter vector and its gradient is their sum;
#   - a record of which node of which replica is which (`Plate`), checked to be the same
#     template in every replica;
#   - `plate_schedule`, which lifts a schedule of replica 1 to all replicas, as groups of the
#     same template task.
#
# See `plates.md`.
# ---------------------------------------------------------------------------

# `Plate` is defined in `graph.jl`, before the `FactorGraph` that holds it.

"""
    PlateBuilder

What the template function of [`plate!`](@ref) receives: [`variable!`](@ref),
[`factor!`](@ref) and [`connect!`](@ref) on it add one replica's nodes and edges to the
enclosing [`GraphBuilder`](@ref). Its `index` field is the replica number.

Not safe to use from several tasks at once; give each task its own.
"""
mutable struct PlateBuilder
    builder::GraphBuilder
    plate::Symbol
    index::Int
    variables::Vector{Symbol}
    factors::Vector{Symbol}
    signature::Vector{Any}
    vids::Vector{Int}
    fids::Vector{Int}
    eids::Vector{Int}
    created::Tuple{Set{Int},Set{Int}}
end

"""
    replica_name(name::Symbol, i::Integer) -> Symbol

The graph name of replica `i` of a plate node declared as `name`: `Symbol("name[i]")`.
"""
replica_name(name::Symbol, i::Integer) = Symbol(name, "[", i, "]")

"""
    variable!(p::PlateBuilder, name, space = nothing) -> Int

Add replica `p.index`'s copy of the plate variable `name`, as [`replica_name`](@ref)`(name, i)`.
"""
function variable!(p::PlateBuilder, name::Symbol, space = nothing)
    name in p.variables && throw(ArgumentError("duplicate plate variable :$name"))
    id = variable!(p.builder, replica_name(name, p.index), space)
    push!(p.variables, name); push!(p.vids, id); push!(p.created[1], id)
    return id
end

"""
    factor!(p::PlateBuilder, name, factor; params = name, tie = true, kwargs...) -> Int

Add replica `p.index`'s copy of the plate factor `name`. With `tie = true` (the default) every
replica reads the parameter entry `params`, so the replicas share one parameter vector; with
`tie = false` each reads its own, `replica_name(params, i)`. Other keywords are those of
[`factor!`](@ref).
"""
function factor!(p::PlateBuilder, name::Symbol, factor; params::Symbol = name, tie::Bool = true, kwargs...)
    name in p.factors && throw(ArgumentError("duplicate plate factor :$name"))
    key = tie ? params : replica_name(params, p.index)
    id = factor!(p.builder, replica_name(name, p.index), factor; params = key, kwargs...)
    push!(p.factors, name); push!(p.fids, id); push!(p.created[2], id)
    return id
end

"""
    connect!(p::PlateBuilder, factor, channel, variable; kwargs...) -> Int

Connect inside a plate. A name declared in this replica (by `variable!(p, ...)` or
`factor!(p, ...)`) refers to the replica's own node; any other name refers to a node of the
enclosing graph, shared by all replicas. Other keywords are those of [`connect!`](@ref).
"""
function connect!(p::PlateBuilder, factor::Symbol, channel::Symbol, variable::Symbol; kwargs...)
    fref, fname = _plate_ref(p, factor, p.factors, p.builder.factor_index, 2, "factor")
    vref, vname = _plate_ref(p, variable, p.variables, p.builder.variable_index, 1, "variable")
    fref[1] === :outer && vref[1] === :outer && throw(ArgumentError(
        "connect!(p, :$factor, :$channel, :$variable) joins two nodes outside plate :$(p.plate); \
         connect them on the GraphBuilder"))
    id = connect!(p.builder, fname, channel, vname; kwargs...)
    e = p.builder.edges[id]
    push!(p.signature, (fref, channel, vref, e.direction, e.coupling, e.detach))
    push!(p.eids, id)
    return id
end

function _plate_ref(p, name, locals, index, which, what)
    name in locals && return (:local, name), replica_name(name, p.index)
    haskey(index, name) || throw(ArgumentError("no $what :$name in plate :$(p.plate) or outside it"))
    index[name] in p.created[which] && throw(ArgumentError(
        "$what :$name belongs to another replica of plate :$(p.plate); refer to plate nodes by their template names"))
    return (:outer, name), name
end

"""
    plate!(template, b::GraphBuilder, name::Symbol, n::Integer; weight = 1) -> Plate

Replicate a template `n` times: `template(p, i)` is called for `i = 1:n` with a
[`PlateBuilder`](@ref) `p`, and adds replica `i`'s nodes through `variable!(p, ...)`,
`factor!(p, ...)` and `connect!(p, ...)`. Use it as a `do` block:

```julia
plate!(b, :obs, N) do p, i
    variable!(p, :z, k); variable!(p, :x, d)
    factor!(p, :prior, GaussianPrior(:z, zeros(k), I(k)))
    factor!(p, :lik, LinearConstraintFactor((x = d, z = k), d))   # parameters :lik, shared
    factor!(p, :data, DataFactor(:x, X[:, i]))
    connect!(p, :prior, :z, :z); connect!(p, :lik, :z, :z); connect!(p, :lik, :x, :x)
    connect!(p, :data, :x, :x; direction = Emitting())
end
```

Replica `i`'s nodes are named [`replica_name`](@ref)`(name, i)` (`:x` becomes `Symbol("x[3]")`).
Factors are tied across replicas by default (`factor!(p, ...; tie)`), so their gradient is the
sum over replicas. A name not declared in the replica is a node of the enclosing graph, shared
by all replicas: a shared latent variable couples the replicas, a shared parameter does not.
Every replica must declare the same nodes and edges in the same order, with the same
directions, couplings and shared nodes; otherwise this throws. The data may differ. Plates do
not nest.

For a minibatch of `n` points from a dataset of `N`, `weight = N//n` scales the replicas' terms in
the scalar free energy, its parameter gradient and the EM statistics, so that they estimate those of
the whole dataset and nodes outside the plate keep their share ([`Plate`](@ref)). Messages and
beliefs are not scaled. The replicas may then share parameters only: [`build`](@ref) refuses a
weighted plate with an edge to a node outside it.
"""
function plate!(template, b::GraphBuilder, name::Symbol, n::Integer; weight::Real = 1)
    w = _plate_weight_value(weight)
    n >= 1 || throw(ArgumentError("a plate needs n ≥ 1 replicas; got $n"))
    any(pl -> pl.name === name, b.plates) && throw(ArgumentError("duplicate plate :$name"))
    created = (Set{Int}(), Set{Int}())
    reps = map(1:n) do i
        p = PlateBuilder(b, name, i, Symbol[], Symbol[], Any[], Int[], Int[], Int[], created)
        template(p, i)
        return p
    end
    r = first(reps)
    for p in reps
        p.variables == r.variables && p.factors == r.factors && isequal(p.signature, r.signature) ||
            throw(ArgumentError("replica $(p.index) of plate :$name does not have replica 1's nodes and edges \
                                 (the same names, channels, directions, couplings and shared nodes, in order)"))
    end
    # without `init`, which would copy the whole array once per replica (I32: 40 s for 10⁵ replicas)
    cols(f) = reshape(reduce(vcat, map(f, reps)), length(f(r)), n)
    pl = Plate(name, n, cols(p -> p.vids), cols(p -> p.fids), cols(p -> p.eids), w)
    push!(b.plates, pl)
    return pl
end
function _plate_weight_value(weight)
    isfinite(weight) && weight > 0 || throw(ArgumentError("a plate's weight must be positive and finite; got $weight"))
    w = try
        weight isa AbstractFloat ? rationalize(Int, weight) : Rational{Int}(weight)
    catch err
        err isa Union{InexactError,OverflowError} ? 0 // 1 : rethrow()
    end
    # The converted value is the one used: it must be a positive finite number, equal to `weight` up to rounding, and
    # 1 (no weight at all) only for 1.
    exact, tol = weight isa AbstractFloat ? (rationalize(BigInt, weight; tol = 0), 4eps(typeof(weight))) : (big(Rational(weight)), 0)
    close = !iszero(w) && isfinite(w) && abs(big(w) / exact - 1) <= tol
    close && (isone(w) == isone(weight)) || throw(ArgumentError(
        "a plate's weight $weight cannot be held as a Rational{Int}; give it as one, such as `N//B`"))
    return w
end
"""
    as_plate(g, name::Symbol, n::Integer; weight = 1) -> FactorGraph

`g` with the nodes named [`replica_name`](@ref)`(base, i)`, `i = 1:n`, recorded as a plate `name`:
the graph [`plate!`](@ref) would build from a template declaring each `base`, with the same nodes,
factors, edges and parameter keys. Every other node is shared. A factor whose replicas read one
parameter key is tied; one whose replica `i` reads `replica_name(key, i)` is untied. The replicas
must be alike as `plate!` requires (checked by it), and an edge may not join two replicas.

This is how a graph changed by structure edits (`GraphBuilder(g)`, which refuses plates) gets
its plate back, so that plate schedules and batched messages apply to it. `g` must have no plates.
`weight` is that of [`plate!`](@ref).
"""
function as_plate(g::FactorGraph, name::Symbol, n::Integer; weight::Real = 1)
    isempty(g.plates) || throw(ArgumentError("as_plate: the graph has plates already"))
    n >= 1 || throw(ArgumentError("as_plate: a plate needs n ≥ 1 replicas; got $n"))
    function split(nm::Symbol)
        m = match(r"^(.*)\[(\d+)\]$", String(nm))
        m === nothing && return nothing
        i = parse(Int, m.captures[2])
        return 1 <= i <= n ? (Symbol(m.captures[1]), i) : nothing
    end
    vrep = Dict(v.id => split(v.name) for v in g.variables if split(v.name) !== nothing)
    frep = Dict(f.id => split(f.name) for f in g.factors if split(f.name) !== nothing)
    function bases(rep, what)
        bs = sort!(unique(first.(values(rep))))
        for b in bs
            count(x -> x[1] === b, values(rep)) == n || throw(ArgumentError(
                "as_plate: $what :$b has $(count(x -> x[1] === b, values(rep))) replicas, not $n"))
        end
        return bs
    end
    vb, fb = bases(vrep, "variable"), bases(frep, "factor")
    # tying: the key of each factor base
    keyof = Dict{Symbol,Tuple{Symbol,Bool}}()
    for base in fb
        ks = [g.factors[g.factor_index[replica_name(base, i)]].params for i in 1:n]
        if all(==(ks[1]), ks)
            keyof[base] = (ks[1], true)
        else
            s1 = split(ks[1])
            s1 !== nothing && all(i -> ks[i] === replica_name(s1[1], i), 1:n) || throw(ArgumentError(
                "as_plate: the replicas of :$base read the keys $(unique(ks)), neither one key nor one per replica"))
            keyof[base] = (s1[1], false)
        end
    end
    b = GraphBuilder()
    for v in g.variables
        haskey(vrep, v.id) || variable!(b, v.name, v.space)
    end
    for f in g.factors
        haskey(frep, f.id) || factor!(b, f.name, f.factor; freeze = f.freeze, rule = f.rule, params = f.params)
    end
    conn(b, fname, e, vname) = connect!(b, fname, e.channel, vname; direction = e.direction, coupling = e.coupling, detach = e.detach)
    for e in g.edges
        haskey(frep, e.factor) || haskey(vrep, e.variable) || conn(b, g.factors[e.factor].name, e, g.variables[e.variable].name)
    end
    plate!(b, name, n; weight) do p, i
        for base in vb
            variable!(p, base, g.variables[g.variable_index[replica_name(base, i)]].space)
        end
        for base in fb
            f = g.factors[g.factor_index[replica_name(base, i)]]
            key, tie = keyof[base]
            factor!(p, base, f.factor; params = key, tie = tie, freeze = f.freeze, rule = f.rule)
        end
        es = [e for e in g.edges if haskey(frep, e.factor) && frep[e.factor][2] == i]
        sort!(es; by = e -> (frep[e.factor][1], e.channel))
        for e in es
            ref = if haskey(vrep, e.variable)
                vrep[e.variable][2] == i || throw(ArgumentError(
                    "as_plate: an edge joins replica $i's :$(frep[e.factor][1]) to replica $(vrep[e.variable][2])'s :$(vrep[e.variable][1])"))
                vrep[e.variable][1]
            else
                g.variables[e.variable].name
            end
            conn(p, frep[e.factor][1], e, ref)
        end
    end
    for e in g.edges     # shared factors to replica variables
        !haskey(frep, e.factor) && haskey(vrep, e.variable) && conn(b, g.factors[e.factor].name, e, g.variables[e.variable].name)
    end
    return build(b)
end

"""
    plates(g) -> Vector{Plate}

The [`Plate`](@ref)s of a graph, in the order they were declared.
"""
plates(g::FactorGraph) = Plate[pl for pl in g.plates]

function _plate(g::FactorGraph, name)
    pls = plates(g)
    isempty(pls) && throw(ArgumentError("the graph has no plates"))
    name === nothing && length(pls) == 1 && return only(pls)
    name === nothing && throw(ArgumentError("the graph has $(length(pls)) plates; pass plate = name"))
    i = findfirst(pl -> pl.name === name, pls)
    i === nothing && throw(ArgumentError("no plate :$name"))
    return pls[i]
end

# --- Schedules ---------------------------------------------------------------

mutable struct _OtherPlans
    @atomic pair::Union{Nothing,Tuple{FactorGraph,Vector{Any}}}
end

"""
    PlateSchedule(groups)

A static schedule of groups of tasks. A group is one template task of a plate lifted to every
replica (or a single task outside it). A sweep gives the same messages as the
[`SequentialSchedule`](@ref) of `tasks(sched)`. Where the members of a group are independent, a
group of factor → variable messages is computed in one call of [`factor_messages`](@ref), with
the polarity resolved once: a belief-propagation node, tied replicas (one parameter key), the
same available channels, and a different target variable for each member (a shared target
would see the earlier members' messages in its prior). Otherwise the members run one by one.
Build one with [`plate_schedule`](@ref), which also finds each lifted group's structure once
(`plans`); the polarity of such a group is resolved and checked on its first member. A schedule
built from `groups` alone checks every group at run time.

The plans hold the factors of the graph they were made for. A sweep over another graph of the same structure (other
data, another prior or noise, a device copy) makes its own plans, once until yet another graph is given.
"""
struct PlateSchedule <: AbstractSchedule
    groups::Vector{Vector{MessageTask}}
    plans::Vector{Any}            # per group: a `_GroupPlan`, or `nothing` (checked at run time)
    hybrid::Bool                  # lifted from a hybrid schedule: `propagate!` converges on marginals
    graph::Union{Nothing,FactorGraph}   # the graph the plans were made for; `nothing` if unknown
    other::_OtherPlans            # the plans for the last other graph swept
end
PlateSchedule(groups, plans, hybrid, graph = nothing) = PlateSchedule(groups, plans, hybrid, graph, _OtherPlans(nothing))
PlateSchedule(groups::Vector{Vector{MessageTask}}) = PlateSchedule(groups, Any[nothing for _ in groups], false)
PlateSchedule(groups, plans) = PlateSchedule(groups, plans, false)

# The plans to use on `g`. A plan holds factors, parameter keys and row numbers of its graph, so another
# graph needs its own (Q55); identity decides, as two graphs of one structure differ in their data.
function _plans_for(sched::PlateSchedule, g::FactorGraph)
    (sched.graph === g || all(isnothing, sched.plans)) && return sched.plans
    known = @atomic sched.other.pair
    known !== nothing && known[1] === g && return known[2]
    index = _row_index(g)
    plans = Any[_group_plan(g, grp, index) for grp in sched.groups]
    @atomic sched.other.pair = (g, plans)          # one reference: a concurrent sweep sees a graph with its plans
    return plans
end

# What a lifted group of factor -> variable messages needs, found once when the schedule is
# built: member i's factor `factors[i]` (tied, belief propagation, one type) and its edge on
# channel `channels[j]` at `edges[j, i]`, the same channel layout and directions in every member,
# the target channel's position, and distinct targets.
# `rows[j]` is the block row (`blocks.jl`) that holds channel j's edges in member order, or 0.
# `keys` is `nothing` when the members are tied (one parameter key); otherwise each member's own
# key, allowed only for factors that are not learnable (data factors): such a group runs as one
# when every key's parameters and state are empty, checked each sweep (`_untied_empty`).
struct _CavityPlan
    target::Int
    others::Vector{Int}
end

struct _GroupPlan{F}
    factors::Vector{F}
    channels::Vector{Symbol}
    edges::Matrix{Int}
    target::Int
    rows::Vector{Int}
    detach::Bool              # a target edge is detached: commit per edge (`stop_gradient`)
    ep::Union{Nothing,_CavityPlan}   # expectation-propagation nodes: the targets' cavity rows; else `nothing`
    keys::Union{Nothing,Vector{Symbol}}
end

# A lifted group of variable -> factor messages whose members' variables have their edges in the
# same block rows, member i in column i: the messages are the combine of the rows `others`,
# written to the row `target`. No edge involved is detached.

# The block row holding the edges `es` as its columns 1:n in this order, or 0.
function _row_of(index::EdgeMessages, es)
    r = index.row[first(es)]
    r != 0 && length(index.rows[r]) == length(es) && all(i -> index.row[es[i]] == r && index.col[es[i]] == i, eachindex(es)) || return 0
    return r
end
_row_index(g::FactorGraph) = EdgeMessages(nedges(g), _block_rows(g))

function _cavity_plan(g::FactorGraph, grp::Vector{MessageTask}, index::EdgeMessages)
    length(grp) > 1 && _to_factor_group(g, grp) || return nothing
    return _variable_rows(g, [t.edge for t in grp], index)
end

# The rows of the other edges at each edge's variable, in the same order for every member, with
# `es` itself a row (member i in column i): what a cavity of these edges combines.
function _variable_rows(g::FactorGraph, es::Vector{Int}, index::EdgeMessages)
    target = _row_of(index, es)
    target == 0 && return nothing
    vs = [g.edges[e].variable for e in es]
    allunique(vs) || return nothing
    E1 = g.edges_of_variable[first(vs)]
    seq = [index.row[e] for e in E1]
    for (i, v) in enumerate(vs)
        Ei = g.edges_of_variable[v]
        length(Ei) == length(E1) || return nothing
        for (k, e) in enumerate(Ei)
            index.row[e] == seq[k] != 0 && index.col[e] == i && !g.edges[e].detach || return nothing
        end
    end
    return _CavityPlan(target, [r for r in seq if r != target])
end

function _group_plan(g::FactorGraph, grp::Vector{MessageTask}, index::EdgeMessages = _row_index(g))
    length(grp) > 1 && _to_factor_group(g, grp) && return _cavity_plan(g, grp, index)
    length(grp) > 1 && all(t -> t.kind === :to_variable && can_emit(g, t.edge), grp) || return nothing
    nodes = [factornode(g, g.edges[t.edge].factor) for t in grp]
    f1 = first(nodes)
    _cavity_rule(f1.rule) && all(h -> h.rule === f1.rule, nodes) || return nothing
    tied = all(h -> h.params === f1.params, nodes)
    tied || all(h -> !LenticulumCore.islearnable(h.factor), nodes) || return nothing
    allunique(g.edges[t.edge].variable for t in grp) || return nothing
    E1 = g.edges_of_factor[f1.id]
    layout(h) = [(g.edges[e].channel, typeof(g.edges[e].direction)) for e in g.edges_of_factor[h.id]]
    l1 = layout(f1)
    all(h -> layout(h) == l1, nodes) || return nothing
    target = findfirst(==(first(grp).edge), E1)
    all(((t, h),) -> g.edges_of_factor[h.id][target] == t.edge, zip(grp, nodes)) || return nothing
    edges = reshape(reduce(hcat, [g.edges_of_factor[h.id] for h in nodes]), length(E1), length(nodes))
    factors = [h.factor for h in nodes]
    rows = [_row_of(index, edges[j, :]) for j in axes(edges, 1)]
    ep = nothing
    if f1.rule isa ExpectationPropagationRule        # needs the targets' cavities as rows, or no plan
        ep = _variable_rows(g, [t.edge for t in grp], index)
        ep === nothing && return nothing
    end
    return _GroupPlan(identity.(factors), first.(l1), edges, target, rows, any(t -> g.edges[t.edge].detach, grp), ep,
                      tied ? nothing : [h.params for h in nodes])
end
# without `init`, which would copy the tasks once per group
tasks(s::PlateSchedule) = isempty(s.groups) ? MessageTask[] : reduce(vcat, s.groups)

"""
    plate_schedule(g, replica_tasks; plate = nothing) -> PlateSchedule
    plate_schedule(g, sched::AbstractSchedule; plate = nothing) -> PlateSchedule
    plate_schedule(g; plate = nothing) -> PlateSchedule

Lift a schedule written for replica 1 to every replica. Each task on an edge of replica 1 becomes
the group of the same template task in replicas `1:n`; a task on an edge outside the plate stays
a group of one; a task on another replica's edge throws.

Without a schedule, each connected component gets its tree schedule, or its
[`hybrid_schedule`](@ref) when it has mean-field nodes, and replica 1's component is lifted.
This needs the replicas to be separate components (parameters shared, no shared variable) and
every component (or, for a hybrid one, every belief-propagation cluster) to be a tree; otherwise
it throws. A schedule lifted from a hybrid one converges on marginals in [`propagate!`](@ref). A graph with shared variables
can use `tree_schedule(g)` directly, or a hand-written replica schedule. `plate` names the plate
when the graph has more than one.
"""
function plate_schedule(g::FactorGraph, replica_tasks::AbstractVector{MessageTask}; plate = nothing, hybrid::Bool = false)
    pl = _plate(g, plate)
    where_ = Dict{Int,Tuple{Int,Int}}()
    for i in 1:pl.n, k in axes(pl.edges, 1)
        where_[pl.edges[k, i]] = (k, i)
    end
    groups = map(replica_tasks) do t
        haskey(where_, t.edge) || return [t]
        k, i = where_[t.edge]
        i == 1 || throw(ArgumentError(
            "task on edge $(t.edge) belongs to replica $i of plate :$(pl.name); write the schedule for replica 1"))
        return [MessageTask(pl.edges[k, j], t.kind) for j in 1:pl.n]
    end
    index = _row_index(g)
    return PlateSchedule(groups, Any[_group_plan(g, grp, index) for grp in groups], hybrid, g)
end
plate_schedule(g::FactorGraph, sched::AbstractSchedule; plate = nothing) =
    plate_schedule(g, tasks(sched); plate, hybrid = sched isa HybridSchedule)

function plate_schedule(g::FactorGraph; plate = nothing)
    pl = _plate(g, plate)
    replica_of = Dict{Tuple{Symbol,Int},Int}()
    for i in 1:pl.n
        foreach(v -> replica_of[(:variable, v)] = i, pl.variables[:, i])
        foreach(f -> replica_of[(:factor, f)] = i, pl.factors[:, i])
    end
    seen = Set{Tuple{Symbol,Int}}()
    groups = Vector{MessageTask}[]
    plans = Any[]
    hybrid = false
    for node in vcat([(:variable, v) for v in 1:nvariables(g)], [(:factor, f) for f in 1:nfactors(g)])
        node in seen && continue
        comp = _component(g, node)
        union!(seen, comp)
        reps = unique(get(replica_of, c, 0) for c in comp)
        length(reps) == 1 || throw(ArgumentError(
            "plate_schedule(g) needs plate :$(pl.name)'s replicas to be separate components, but replicas \
             $(filter(!=(0), reps)) share a variable or factor; use tree_schedule(g) or a replica schedule"))
        only(reps) >= 2 && continue                      # lifted from replica 1
        if any(c -> c[1] === :factor && g.factors[c[2]].rule isa MeanField, comp)
            # a hybrid component: its belief-propagation clusters must be trees (checked there)
            ts = _hybrid_tasks(g, [c[2] for c in comp if c[1] === :variable])
            hybrid = true
        else
            ne = sum(c -> c[1] === :factor ? factor_degree(g, c[2]) : 0, comp)
            ne == length(comp) - 1 || throw(ArgumentError(
                "a component of the graph has a loop; plate_schedule(g) builds tree schedules only"))
            root = something(findfirst(c -> (c[1] === :variable ? variable_degree(g, c[2]) : factor_degree(g, c[2])) == 1, comp), 1)
            ts = tasks(_tree_sweeps(g, comp[root]))
        end
        sub = plate_schedule(g, ts; plate = pl.name)
        append!(groups, sub.groups); append!(plans, sub.plans)
    end
    return PlateSchedule(groups, plans, hybrid, g)
end

# The nodes reachable from `node`, breadth first.
function _component(g::FactorGraph, node)
    out = [node]; seen = Set([node]); i = 1
    while i <= length(out)
        kind, id = out[i]; i += 1
        nbrs = kind === :variable ?
            [(:factor, g.edges[e].factor) for e in g.edges_of_variable[id]] :
            [(:variable, g.edges[e].variable) for e in g.edges_of_factor[id]]
        for m in nbrs
            m in seen && continue
            push!(seen, m); push!(out, m)
        end
    end
    return out
end

# --- Grouped execution ---------------------------------------------------------

function sweep!(s::MessageStore, g::FactorGraph, sched::PlateSchedule, @nospecialize(ps), @nospecialize(st); damping::Real = 0.0)
    0 <= damping < 1 || throw(ArgumentError("damping must be in [0, 1); got $damping"))
    s.iteration += 1
    maxres = 0.0
    later = _DeviceResiduals(length(sched.groups))
    ps, st = _indexed(ps), _statebuffer(st)
    # The plans hold the block row numbers of `MessageStore(g)` (P22): a store numbered otherwise
    # runs the groups without them.
    planned = _graph_layout(s, g)
    for (grp, plan0) in zip(sched.groups, planned ? _plans_for(sched, g) : sched.plans)
        plan = planned ? plan0 : nothing
        res, st = length(grp) == 1 ? _step_each!(s, g, grp, ps, st, damping) :
                  plan isa _CavityPlan ? (_step_cavity!(s, g, grp, plan, later), st) :
                  _to_factor_group(g, grp) ? (_step_to_factor_group!(s, g, grp), st) :
                  plan isa _GroupPlan ? _step_planned!(s, g, grp, plan, ps, st, damping, later) :
                  _batchable(s, g, grp) ? _step_group!(s, g, grp, ps, st, damping) :
                  _step_each!(s, g, grp, ps, st, damping)
        maxres = max(maxres, res)
    end
    return max(maxres, _gather(later)), _tree(st)
end

function _step_each!(s, g, grp, ps, st, damping)
    maxres = 0.0
    for t in grp
        _, res, st = step!(s, g, t, ps, st; damping)
        maxres = max(maxres, res)
    end
    return maxres, st
end

# Variable -> factor messages: each is the product of the other messages at its variable, which
# no member of the group writes (they write variable -> factor messages only).
_to_factor_group(g, grp) = all(t -> t.kind === :to_factor && can_absorb(g, t.edge), grp)

function _step_to_factor_group!(s, g, grp)
    maxres = 0.0
    for t in grp
        e = g.edges[t.edge]
        belief = excluded_marginal(s, g, e.variable, t.edge)
        belief = e.detach ? LenticulumCore.stop_gradient(belief) : belief
        maxres = max(maxres, _residual(_belief(s.to_factor, t.edge), belief))
        _put!(s.to_factor, t.edge, belief, s.iteration)
    end
    return maxres
end

# Whether the store has the graph's block rows (a store built from vectors has none).
_has_rows(s::MessageStore, g) = length(s.to_variable.rows) == length(s.to_factor.rows) == sum(pl -> size(pl.edges, 1), g.plates; init = 0) > 0
_has_rows(s, g) = false

# Whether both directions of the store number their block rows as `MessageStore(g)` does
# (`_block_rows(g)`), which is what the plans of `plate_schedule` were built against. A store
# without rows has nothing a plan could write to wrongly. One pass over the plate edges per sweep.
_graph_layout(s::MessageStore, g) = !_has_rows(s, g) ||
    (_graph_layout(s.to_variable, g) && (s.to_factor.rows === s.to_variable.rows || _graph_layout(s.to_factor, g)))
_graph_layout(s, g) = true
function _graph_layout(m::EdgeMessages, g)
    r = 0
    for pl in g.plates, k in axes(pl.edges, 1)
        r += 1
        r <= length(m.rows) && m.rows[r] == view(pl.edges, k, :) || return false
    end
    return r == length(m.rows)
end

# A cavity group on blocks: the combine of the other rows at each member's variable, one block
# operation per row. Falls back to the per-edge path when a variable is pinned or a row is
# partly filled.
function _step_cavity!(s, g, grp, plan::_CavityPlan, later)
    _has_rows(s, g) && (isempty(s.pins) || !any(t -> _pin(s, g.edges[t.edge].variable) !== nothing, grp)) ||
        return _step_to_factor_group!(s, g, grp)
    acc = TrivialBlock(length(grp))
    for r in plan.others
        b = _row_block(s.to_variable, r)
        b === nothing && continue
        b === missing && return _step_to_factor_group!(s, g, grp)
        acc = combine_blocks(acc, b)
    end
    old = _row_block(s.to_factor, plan.target)
    res = old isa BeliefBlock ? _deferred_distance!(later, old, acc) : Inf
    _set_block!(s.to_factor, plan.target, acc, s.iteration)
    return res
end

# Whether the group's factor -> variable messages can be computed together (see `PlateSchedule`).
function _batchable(s, g, grp)
    t1 = first(grp)
    t1.kind === :to_variable && can_emit(g, t1.edge) || return false
    e1 = g.edges[t1.edge]
    fn = factornode(g, e1.factor)
    fn.rule isa BeliefPropagation || return false
    chans = available_channels(s, g, e1.factor; skip = t1.edge)
    # no inputs and no method for that polarity: `step!` sends TrivialBelief() with a warning
    isempty(chans) && !issink(fn.factor) &&
        !LenticulumCore.supports_polarity(fn.factor, resolve_polarity(g, e1.factor, e1.channel, chans)) && return false
    targets = Set{Int}()
    for t in grp
        t.kind === :to_variable && can_emit(g, t.edge) || return false
        e = g.edges[t.edge]
        h = factornode(g, e.factor)
        e.channel === e1.channel && h.params === fn.params && h.rule isa BeliefPropagation || return false
        e.variable in targets && return false
        push!(targets, e.variable)
        available_channels(s, g, e.factor; skip = t.edge) == chans || return false
    end
    return true
end

function _step_group!(s, g, grp, ps, st, damping)
    e1 = g.edges[first(grp).edge]
    fn = factornode(g, e1.factor)
    chans = available_channels(s, g, e1.factor; skip = first(grp).edge)
    pol = resolve_polarity(g, e1.factor, e1.channel, chans)
    foreach(t -> check_legal(g, g.edges[t.edge].factor, pol), grp)   # edge directions may differ
    psf = _factor_parameters(fn, _subtree(ps, fn.params))
    stf0 = _stored(st, fn.params); stf = something(stf0, NamedTuple())
    inputs = [_inputs(s, g, g.edges[t.edge].factor, chans) for t in grp]
    priors = _LazyPriors(s, g, grp)
    factors = [factornode(g, g.edges[t.edge].factor).factor for t in grp]
    beliefs, stf = factor_messages(factors, e1.channel, pol, inputs, priors, psf, stf)
    length(beliefs) == length(grp) || throw(ArgumentError(
        "factor_messages of $(nameof(typeof(fn.factor))) returned $(length(beliefs)) messages for $(length(grp)) replicas"))
    maxres = 0.0
    for (t, belief) in zip(grp, beliefs)
        e = g.edges[t.edge]
        old = _belief(s.to_variable, t.edge)
        if old !== nothing && damping > 0
            belief = damp(belief, old, 1 - damping)
        end
        belief = e.detach ? LenticulumCore.stop_gradient(belief) : belief
        maxres = max(maxres, _residual(old, belief))
        _put!(s.to_variable, t.edge, belief, s.iteration)
    end
    return maxres, _writeback(st, fn.params, stf0, stf)
end

# The `priors` of a group, computed when a factor reads them (most ignore them). Read before
# any member's message is committed, so they are the sequential schedule's priors.
struct _LazyPriors{S,G} <: AbstractVector{Any}
    s::S
    g::G
    grp::Vector{MessageTask}
end
Base.size(p::_LazyPriors) = (length(p.grp),)
Base.getindex(p::_LazyPriors, i::Int) = excluded_marginal(p.s, p.g, p.g.edges[p.grp[i].edge].variable, p.grp[i].edge)

_informative_input(s, e) = has_to_factor(s, e) && !LenticulumCore.isuninformative(_belief(s.to_factor, e))

# A group with a `_GroupPlan`: availability is read through the plan's edges, the polarity is
# resolved and checked on the first member only (the plan holds one layout of channels and
# directions, and one factor type), and the inputs are gathered without searching edges.
function _step_planned!(s, g, grp, plan::_GroupPlan, @nospecialize(ps), @nospecialize(st), damping, later)
    if _has_rows(s, g) && all(!=(0), plan.rows)
        r = _step_blocks!(s, g, grp, plan, ps, st, damping, later)
        r === nothing || return r
    end
    # expectation propagation is batched on blocks only; otherwise each message goes through `step!`
    plan.ep === nothing || return _step_each!(s, g, grp, ps, st, damping)
    E, n, nc = plan.edges, length(grp), length(plan.channels)
    mask = [j != plan.target && _informative_input(s, E[j, 1]) for j in 1:nc]
    for i in 2:n, j in 1:nc
        j == plan.target && continue
        _informative_input(s, E[j, i]) == mask[j] || return _step_each!(s, g, grp, ps, st, damping)
    end
    js = findall(mask)
    chans = Tuple(plan.channels[js])
    e1 = g.edges[first(grp).edge]
    fn = factornode(g, e1.factor)
    pol = resolve_polarity(g, e1.factor, e1.channel, chans)
    isempty(chans) && !issink(fn.factor) && !LenticulumCore.supports_polarity(fn.factor, pol) &&
        return _step_each!(s, g, grp, ps, st, damping)
    check_legal(g, e1.factor, pol)
    trees = _group_trees(fn, plan.keys, ps, st)
    trees === nothing && return _step_each!(s, g, grp, ps, st, damping)
    psf, stf0, stf = trees
    inputs = _gather_inputs(NamedTuple{chans}, s.to_factor, E, js)
    beliefs, stf = factor_messages(plan.factors, e1.channel, pol, inputs, _LazyPriors(s, g, grp), psf, stf)
    length(beliefs) == n || throw(ArgumentError(
        "factor_messages of $(nameof(typeof(fn.factor))) returned $(length(beliefs)) messages for $n replicas"))
    plan.keys === nothing || _empty_graph_state(stf) || return _step_each!(s, g, grp, ps, st, damping)
    return _commit_group!(s, g, grp, beliefs, damping), _group_writeback(st, fn, plan.keys, stf0, stf)
end

# The planned group on blocks: inputs are the rows' blocks, the result is one block for the target
# row. Returns `nothing` (nothing done) when a row is partly filled or partly uninformative.
function _step_blocks!(s, g, grp, plan::_GroupPlan, @nospecialize(ps), @nospecialize(st), damping, later)
    n, nc = length(grp), length(plan.channels)
    blocks = Vector{Any}(nothing, nc)
    mask = falses(nc)
    for j in 1:nc
        j == plan.target && continue
        b = _row_block(s.to_factor, plan.rows[j])
        b === missing && return nothing
        b === nothing && continue
        u = _uninformative(b)
        u === missing && return nothing
        u && continue
        blocks[j], mask[j] = b, true
    end
    js = findall(mask)
    chans = Tuple(plan.channels[js])
    e1 = g.edges[first(grp).edge]
    fn = factornode(g, e1.factor)
    pol = resolve_polarity(g, e1.factor, e1.channel, chans)
    isempty(chans) && !issink(fn.factor) && !LenticulumCore.supports_polarity(fn.factor, pol) && return nothing
    check_legal(g, e1.factor, pol)
    trees = _group_trees(fn, plan.keys, ps, st)
    trees === nothing && return nothing
    psf, stf0, stf = trees
    inputs = NamedTuple{chans}(Tuple(blocks[js]))
    if plan.ep !== nothing                 # an EP update would be skipped, or a pin: the per-edge path decides
        isempty(s.pins) && !any(_indefinite_block, blocks[js]) || return nothing
    end
    out, stf = factor_messages(plan.factors, e1.channel, pol, inputs, _LazyPriors(s, g, grp), psf, stf)
    out isa BeliefBlock || (out = belief_block(out))
    nreplicas(out) == n || throw(ArgumentError(
        "factor_messages of $(nameof(typeof(fn.factor))) returned $(nreplicas(out)) messages for $n replicas"))
    plan.keys === nothing || _empty_graph_state(stf) || return nothing
    if plan.ep !== nothing
        cav = _cavity_block(s, plan.ep, n)
        cav === nothing && return nothing
        out = ep_block(out, cav)
        out === nothing && return nothing
    end
    st = _group_writeback(st, fn, plan.keys, stf0, stf)
    if damping > 0 || plan.detach
        return _commit_group!(s, g, grp, replicas(out), damping), st
    end
    r = plan.rows[plan.target]
    old = _row_block(s.to_variable, r)
    res = old isa BeliefBlock ? _deferred_distance!(later, old, out) : Inf
    _set_block!(s.to_variable, r, out, s.iteration)
    return res, st
end

# A planned group's parameters and state, `(psf, stf0, stf)`: the tied key's, or for untied members
# (`keys`) empty trees when every member's parameters and state are empty, else `nothing` (the
# group then goes edge by edge, as `step!` reads each member's own key).
function _group_trees(fn, ::Nothing, ps, st)
    psf = _factor_parameters(fn, _subtree(ps, fn.params))
    stf0 = _stored(st, fn.params)
    return psf, stf0, something(stf0, NamedTuple())
end
_group_trees(fn, keys::Vector{Symbol}, ps, st) = _untied_empty(keys, ps, st) ? (NamedTuple(), nothing, NamedTuple()) : nothing

_untied_empty(keys, ps, st) =
    all(k -> isempty(_subtree(ps, k)) && _empty_graph_state(something(_stored(st, k), NamedTuple())), keys)

# Untied members leave the state as it was (it is empty, and the factors returned an empty one).
_group_writeback(st, fn, ::Nothing, stf0, stf) = _writeback(st, fn.params, stf0, stf)
_group_writeback(st, fn, ::Vector{Symbol}, stf0, stf) = st

function _gather_inputs(::Type{NT}, tf, E, js) where {NT}
    return [NT(Tuple(_belief(tf, E[j, i]) for j in js)) for i in axes(E, 2)]
end

function _commit_group!(s, g, grp, beliefs, damping)
    maxres = 0.0
    for (t, belief) in zip(grp, beliefs)
        e = g.edges[t.edge]
        old = _belief(s.to_variable, t.edge)
        if old !== nothing && damping > 0
            belief = damp(belief, old, 1 - damping)
        end
        belief = e.detach ? LenticulumCore.stop_gradient(belief) : belief
        maxres = max(maxres, _residual(old, belief))
        _put!(s.to_variable, t.edge, belief, s.iteration)
    end
    return maxres
end

_default_criterion(s::PlateSchedule) = s.hybrid ? :marginals : :messages

# --- Expectation propagation on blocks ------------------------------------------------

# The cavity block of a group's targets: the combine of the other rows at their variables, as
# `excluded_marginal` combines the other edges (a row without messages is skipped). `nothing`
# when a row is partly filled.
function _cavity_block(s, plan::_CavityPlan, n)
    acc = TrivialBlock(n)
    for r in plan.others
        b = _row_block(s.to_variable, r)
        b === missing && return nothing
        b === nothing && continue
        acc = combine_blocks(acc, b)
    end
    return acc
end

_indefinite_block(b) = false
_indefinite_block(b::GaussianBlock) = _shared(b) ? _indefinite(replica(b, 1)) : any(i -> _indefinite(replica(b, i)), 1:nreplicas(b))
_indefinite_block(b::VectorBlock) = any(_indefinite, b.beliefs)

"""
    ep_block(message::BeliefBlock, cavity::BeliefBlock) -> BeliefBlock or nothing

[`ep_message`](@ref) of every column, for a plate of `ExpectationPropagationRule()` nodes: a
block of mixtures of Gaussians with one precision times a Gaussian cavity block is projected and
divided in one pass; anything else goes column by column. `nothing` when some column's update
would be skipped, so the group takes the per-edge path and skips exactly those.
"""
function ep_block(m::BeliefBlock, cav::BeliefBlock)
    m isa MixtureBlock && cav isa GaussianBlock && (r = _ep_mixture_block(m, cav)) !== nothing && return r
    out = Vector{Any}(undef, nreplicas(m))
    for i in 1:nreplicas(m)
        b = ep_message(replica(m, i), replica(cav, i))
        b === nothing && return nothing
        out[i] = b
    end
    return belief_block(out)
end
ep_block(m::Union{TrivialBlock,PointBlock,GaussianBlock,CategoricalBlock}, ::BeliefBlock) = m   # in their family

# Tilted = cavity × mixture (one precision for every component, `combine_blocks`); its moments per
# replica; the site (moments)⁻¹ minus the cavity. Each replica gets its own precision, since the
# scatter of the component means differs. `nothing` falls back to the columns.
function _ep_mixture_block(m::MixtureBlock, cav::GaussianBlock)
    n = nreplicas(m)
    _first_device((m.η, m.Λ, m.logw, cav.η, cav.Λ)) === nothing || return nothing
    _shared(cav) && !any(cav.improper) && LenticulumCore._precision_isproper(cav.Λ) || return nothing
    t = combine_blocks(cav, m)
    t isa MixtureBlock && !t.improper && LenticulumCore._precision_isproper(t.Λ) || return nothing
    return _ep_sites(t, cav, n)            # a function barrier: `t` is typed concretely there
end

function _ep_sites(t::MixtureBlock, cav::GaussianBlock, n)
    d, K, _ = size(t.η)
    Ct = LenticulumCore._precision_factor(t.Λ)
    Σt = inv(Ct)
    μ = reshape(LenticulumCore._precision_solve(Ct, reshape(t.η, d, K * n)), d, K, n)
    W = exp.(t.logw); W = W ./ sum(W; dims = 1)
    T = promote_type(eltype(cav.η), eltype(cav.Λ), eltype(μ), eltype(W), eltype(Σt))
    η = similar(cav.η, T, d, n)
    Λs = Vector{Matrix{T}}(undef, n)
    flags = Vector{Bool}(undef, n)
    Σt = Matrix{T}(LinearAlgebra.Symmetric(Σt))
    S, μi, δ = similar(Σt), zeros(T, d), zeros(T, d)
    for i in 1:n                                   # loops, not broadcasts: d and K are small, n is not
        fill!(μi, zero(T))
        for k in 1:K, j in 1:d
            μi[j] += W[k, i] * μ[j, k, i]
        end
        copyto!(S, Σt)
        for k in 1:K
            w = W[k, i]
            for j in 1:d
                δ[j] = μ[j, k, i] - μi[j]
            end
            for b in 1:d, a in 1:d
                S[a, b] += w * δ[a] * δ[b]
            end
        end
        C = LenticulumCore._small_cholesky!(S; check = false)
        LinearAlgebra.issuccess(C) || return nothing
        Λp = inv(C)                                # as `ep_project`: from the factor of the moment test
        η[:, i] .= (C \ μi) .- view(cav.η, :, i)
        Λp .-= cav.Λ                               # the site, `ep_divide`
        Λs[i] = Λp
        flags[i] = !LenticulumCore._small_isposdef(Λp)
    end
    return GaussianBlock(η, Λs, flags)
end
