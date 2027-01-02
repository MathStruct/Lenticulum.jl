# ---------------------------------------------------------------------------
# Incremental inference on trees (I10): after an edit, only the messages it can have altered.
#
# On a tree a directed message depends only on the part of the graph behind it. An edit therefore
# clears the messages that have an edited node behind them and leaves the others as they are; the
# messages asked for are then computed on demand, behind-first, as the Gibbs sampler does for its
# pins (I38, `sampling.jl`). A cleared message whose inputs come out bit for bit as they were is
# put back without being computed.
#
# See `incremental.md` for the design: which messages stay valid after which change, and why.
# ---------------------------------------------------------------------------

# Parameters or state by key, read by `_step!` as the graph-wide trees are. A `Dict`, because the
# type of a `NamedTuple` tree changes with every edit of the structure and compiles its readers anew.
struct _KeyedTree
    entries::Dict{Symbol,Any}
end
_subtree(t::_KeyedTree, name::Symbol) = get(t.entries, name, NamedTuple())
_stored(t::_KeyedTree, name::Symbol) = get(t.entries, name, nothing)
function _writeback(t::_KeyedTree, name::Symbol, old, new)
    new === old || _empty_graph_state(new) || throw(ArgumentError(
        "incremental inference: the factor of :$name changed its state, so a reused message need not be the one a full solve computes"))
    return t
end

# Whether two values are the same: the same type and the same bits. `false` where that cannot be
# told (a mutable object other than an array, an array on a device): such a value counts as changed.
_same(@nospecialize(x), @nospecialize(y)) = x === y || (typeof(x) === typeof(y) && _same_parts(x, y))
function _same_parts(x::Array{T}, y::Array{T}) where {T}
    size(x) == size(y) || return false
    isbitstype(T) && return all(i -> @inbounds(x[i] === y[i]), eachindex(x, y))
    return all(i -> isassigned(x, i) && isassigned(y, i) && _same(x[i], y[i]), eachindex(x, y))
end
function _same_parts(@nospecialize(x), @nospecialize(y))
    T = typeof(x)
    (isstructtype(T) && !ismutabletype(T) && fieldcount(T) > 0) || return false
    for i in 1:fieldcount(T)
        isdefined(x, i) && isdefined(y, i) && _same(getfield(x, i), getfield(y, i)) || return false
    end
    return true
end

"""
    IncrementalInference(g::FactorGraph, ps, st)

Belief propagation on a tree or forest that is edited again and again: an edit clears the messages
it can have altered, every other message is reused, and what is asked for is computed on demand.
Nothing is computed on construction.

    inc = IncrementalInference(g, ps, st)
    marginal(inc, :x3)                       # computes the messages towards :x3
    report = edit!(inc; ps = (h7 = (A = H, b = c),)) do b       # append a measurement
        variable!(b, :y7, 1)
        factor!(b, :h7, GaussianFactor(2 => 1; noise = R, channels = (:x, :y)))
        connect!(b, :h7, :x, :x7); connect!(b, :h7, :y, :y7)
        factor!(b, :d7, DataFactor(:v, y)); connect!(b, :d7, :v, :y7; direction = Emitting())
    end
    marginal(inc, :x7)

[`edit!`](@ref) changes the structure, factors, parameters and pins; [`propagate!`](@ref) computes the
missing messages and reports; [`marginal`](@ref) and [`marginals`](@ref) read the answer. Every message is the
one a full solve of the edited graph computes, bit for bit, so the marginals are too; whether they
are the model's exact marginals is `report.exact`, as for a tree sweep.

It holds copies of the factors, parameters and pins it is given, and an edit is found by comparing
the new graph with these. So changing an array in place outside has no effect until the array is
given to [`edit!`](@ref) again. Do not change what `inc` holds in place: that cannot be seen.

Refused with an `ArgumentError`, also when an edit would lead there (`inc` is then unchanged): a graph
with a loop (a warm start is `transfer(store, g_old, g_new)` with an iterated schedule), plates,
nodes whose rule is not belief propagation or mixture reduction, factors that do not declare
[`exact_messages`](@ref) and [`repeatable_messages`](@ref), and factors with state other than an
[`InputFactor`](@ref)'s data.

Not safe to use from several tasks at once; give each task its own.
"""
mutable struct IncrementalInference
    graph::FactorGraph
    store::MessageStore                 # a message is present exactly when it is current
    ps::_KeyedTree
    st::_KeyedTree
    revision::Int                       # the number of edits
    # Per directed message (`_slot_id`): the value it had last, the revision at which it was last
    # known to be current, and the revision at which its value last changed.
    last::Vector{Any}
    verified::Vector{Int}
    changed::Vector{Int}
    # The revision of the last edit at each variable (its pin, its edges) and each factor (the
    # factor, its rule, parameters, state, edges).
    variable_edit::Vector{Int}
    factor_edit::Vector{Int}
end

function IncrementalInference(g::FactorGraph, @nospecialize(ps), @nospecialize(st))
    pst, stt = _KeyedTree(Dict{Symbol,Any}()), _KeyedTree(Dict{Symbol,Any}())
    read = Set{Symbol}(f.params for f in g.factors)
    _set_entries!(pst, ps, read); _set_entries!(stt, st, read)
    own = _own_factors(g, nothing)
    _refuse_incremental(own, 1:nfactors(own), pst, stt)
    n = 2nedges(g)
    return IncrementalInference(own, MessageStore(own), pst, stt, 0, Vector{Any}(nothing, n), fill(-1, n), zeros(Int, n),
                                zeros(Int, nvariables(g)), zeros(Int, nfactors(g)))
end

Base.show(io::IO, inc::IncrementalInference) =
    print(io, "IncrementalInference(", inc.graph, ", ", inc.revision, " edits, ",
          _npresent(inc), " of ", length(all_tasks(inc.graph)), " messages current)")

# The keys of a tree, a `NamedTuple` of entries or `nothing`.
_entry_keys(::Nothing) = ()
_entry_keys(@nospecialize(tree::NamedTuple)) = keys(tree)
_entry_keys(tree) = throw(ArgumentError("incremental inference takes a NamedTuple keyed by parameter key; got a $(typeof(tree))"))
# Copy the entries that some node reads; returns the keys whose value is not the one held.
function _set_entries!(t::_KeyedTree, @nospecialize(tree), read)
    out = Set{Symbol}()
    for (i, k) in enumerate(_entry_keys(tree))
        k in read || continue
        v = getfield(tree, i)
        haskey(t.entries, k) && _same(t.entries[k], v) && continue
        t.entries[k] = deepcopy(v)
        push!(out, k)
    end
    return out
end

# `g` with factors of its own: the one held for a node of that name if it is the same, else a copy.
# The same for a variable whose space is not plain bits. The rest of a graph is never written to, so it
# is shared.
function _own_factors(g::FactorGraph, old::Union{Nothing,FactorGraph})
    fs = map(g.factors) do f::FactorNode
        i = old === nothing ? 0 : get(old.factor_index, f.name, 0)
        held = i == 0 ? nothing : (old::FactorGraph).factors[i].factor
        held === f.factor && return f
        FactorNode(f.id, f.name, held !== nothing && _same(held, f.factor) ? held : deepcopy(f.factor), f.freeze, f.rule, f.params)
    end
    vs = map(g.variables) do v::VariableNode
        isbits(v.space) && return v
        i = old === nothing ? 0 : get(old.variable_index, v.name, 0)
        held = i == 0 ? nothing : (old::FactorGraph).variables[i].space
        return VariableNode(v.id, v.name, i != 0 && isequal(held, v.space) ? held : _copy_space(v))
    end
    return FactorGraph(Vector{VariableNode}(vs), Vector{FactorNode}(fs), g.edges, g.edges_of_factor, g.edges_of_variable,
                       g.variable_index, g.factor_index, g.plates)
end

# A variable is recognised by its name and space, so a copy of the space must be equal to it.
function _copy_space(v::VariableNode)
    c = deepcopy(v.space)
    isequal(c, v.space) || throw(ArgumentError("incremental inference: the space of variable :$(v.name) ($(typeof(v.space))) is not \
        `isequal` to a copy of itself, so an edit could not tell whether the variable is the same"))
    return c
end

# Throws if the graph cannot be handled; of the nodes, `fids` are looked at.
function _refuse_incremental(g::FactorGraph, fids, ps::_KeyedTree, st::_KeyedTree)
    refuse(why) = throw(ArgumentError("incremental inference: $why"))
    isempty(g.plates) || refuse("graphs with plates are not supported")
    _is_acyclic(g) || refuse("the graph has a loop, so a message depends on itself and none can be kept as exact. " *
        "For a warm start carry the messages over with `transfer(store, g_old, g_new)` and iterate a schedule")
    for f in view(g.factors, fids)
        _reads_cavity(f) && refuse("the messages of :$(f.name) ($(nameof(typeof(f.factor))), $(nameof(typeof(f.rule)))) may depend on " *
            "the target's side (it needs `exact_messages` under BeliefPropagation or MixtureReduction)")
        repeatable_messages(f.factor) || refuse("factor :$(f.name) ($(nameof(typeof(f.factor)))) does not declare `repeatable_messages`")
        haskey(ps.entries, f.params) || !_needs_parameters(f.factor) || refuse("no parameters for :$(f.params)")
        f.factor isa InputFactor || _empty_graph_state(_subtree(st, f.params))::Bool || refuse("factor :$(f.name) has state")
    end
    return nothing
end

# The directed message on edge `e` as one number: `e` to the variable, `e + |E|` to the factor.
_slot_id(inc::IncrementalInference, e::Int, tofactor::Bool) = tofactor ? e + nedges(inc.graph) : e
_npresent(inc::IncrementalInference) =
    count(e -> has_to_variable(inc.store, e), 1:nedges(inc.graph)) + count(e -> has_to_factor(inc.store, e), 1:nedges(inc.graph))

# --- edits ---------------------------------------------------------------------------------------

"""
    IncrementalReport

What [`edit!`](@ref) and [`propagate!`](@ref) of an [`IncrementalInference`](@ref) did, in messages:

- `total`: the legal messages of the graph, the number a full solve computes;
- `cleared`: those present before the edit that it can have altered (0 for `propagate!`);
- `kept`: those reused because no edited node lies behind them;
- `restored`: those cleared and put back, since all their inputs came out bit for bit as before;
- `computed`: those computed;
- `missing`: those the targets did not need. They are not in the store, so none is out of date.

`total == kept + restored + computed + missing`. `exact` says that the targets' marginals are the
model's exact ones, by the rule [`propagate!`](@ref) uses for a tree sweep, and `reason` says why or why
not. `revision` is the number of edits so far.
"""
struct IncrementalReport
    revision::Int
    total::Int
    cleared::Int
    kept::Int
    restored::Int
    computed::Int
    missing::Int
    exact::Bool
    reason::String
end

Base.show(io::IO, r::IncrementalReport) = print(io, "IncrementalReport(revision ", r.revision, ": of ", r.total, " messages ",
    r.cleared, " cleared, ", r.kept, " kept, ", r.restored, " restored, ", r.computed, " computed, ", r.missing, " missing; ", r.reason, ")")

"""
    edit!(inc::IncrementalInference; ps, st, pins, targets = :all) -> IncrementalReport
    edit!(f, inc::IncrementalInference; ps, st, pins, targets = :all)
    edit!(inc::IncrementalInference, g_new::FactorGraph; ps, st, pins, targets = :all)

Edit the model and compute the messages the `targets` need, as [`propagate!`](@ref) does (`:all`, a variable
name, or a collection of names; `()` computes nothing).

The structure and the factors are changed by `f(b)`, which gets the current graph as a
[`GraphBuilder`](@ref) with copies of the factors and variables, which it may change in place, or by giving the new graph. `ps` and `st` hold the entries that are new or
changed, by parameter key; the others stay. A key that no node reads is an error, and so is a node
without parameters. `pins` observes variables at a point, or releases them:
`pins = (x3 = [1.0], x4 = nothing)`. A point must consist of finite real numbers and have the dimension of its variable; an `Integer` or a label
pins a discrete variable to a state.

What changed is found by comparison with the graph and values held, by name. A node counts as
edited when its factor, rule, parameters, state, pin or ordered list of edges differs, so giving
more than what changed costs comparisons, not messages, and nothing has to be declared.

If the edited model is refused (see [`IncrementalInference`](@ref)), or `f` throws, `inc` is as before. If a
message cannot be computed (two contradictory clamps, say), the edit stands, the error is passed
on, and the messages not computed are missing, not out of date.
"""
function edit!(inc::IncrementalInference, g::FactorGraph = inc.graph; ps = nothing, st = nothing, pins = nothing, targets = :all)
    ids = _target_ids(g, targets)
    cleared = _commit_edit!(inc, g, ps, st, pins)
    return _demand_report!(inc, ids, cleared)
end
function edit!(f, inc::IncrementalInference; kwargs...)
    b = GraphBuilder(inc.graph)
    # `f` may change a factor's arrays or a variable's space in place, and may throw after it: it gets
    # copies. Those it leaves alone are found equal to the held ones (`_own_factors`).
    map!(n -> FactorNode(n.id, n.name, deepcopy(n.factor), n.freeze, n.rule, n.params), b.factors, b.factors)
    map!(v -> isbits(v.space) ? v : VariableNode(v.id, v.name, _copy_space(v)), b.variables, b.variables)
    f(b)
    return edit!(inc, build(b); kwargs...)
end

function _target_ids(g::FactorGraph, targets)
    targets === :all && return nothing
    names = targets isa Symbol ? (targets,) : targets
    return Int[haskey(g.variable_index, v) ? g.variable_index[v] : throw(ArgumentError("no variable :$v")) for v in names]
end

# Whether a node has the same edges in the same order, by name: what its messages are computed from.
function _same_ports(old::FactorGraph, olds::Vector{Int}, new::FactorGraph, news::Vector{Int})
    length(olds) == length(news) || return false
    for k in eachindex(olds, news)
        a, b = old.edges[olds[k]], new.edges[news[k]]
        # one `===` for an edge that kept its ids, field by field otherwise
        (a === b || (a.channel === b.channel && a.direction === b.direction && a.detach === b.detach)) || return false
        va, vb = old.variables[a.variable], new.variables[b.variable]
        (va === vb || (va.name === vb.name && isequal(va.space, vb.space))) || return false
        old.factors[a.factor].name === new.factors[b.factor].name || return false
    end
    return true
end

# A pin must fit its variable. Its numbers are finite and real. An array is a vector of the variable's dimension, and a number is its
# only coordinate or one of its states. The dimension is the variable's space if that is an integer, else that of a
# channel on it. Whether a variable is discrete is not declared anywhere, so a state or a label given to
# a continuous variable of several dimensions passes here and fails in the first message that reads it.
function _check_pin(g::FactorGraph, vid::Int, @nospecialize(value))
    v = g.variables[vid]
    usable(x) = x isa Real && isfinite(x)
    (value isa AbstractArray ? all(usable, value) : value isa Number ? usable(value) : value !== missing) ||
        throw(ArgumentError("edit!: the pin of :$(v.name) must consist of finite real numbers; got $value"))
    n = v.space
    for ei in g.edges_of_variable[vid]
        n isa Integer && break
        e = g.edges[ei]
        for c in LenticulumCore.channels(g.factors[e.factor].factor)
            LenticulumCore.channelname(c) === e.channel && (n = LenticulumCore.channelspace(c))
        end
    end
    n isa Integer || return nothing
    ok = value isa AbstractArray ? value isa AbstractVector && length(value) == n :
        value isa Number ? n == 1 || (value isa Integer && 1 <= value <= n) : n != 1
    ok || throw(DimensionMismatch("edit!: the pin of :$(v.name) is $(value isa AbstractArray ? "an array of size $(size(value))" : value); the variable has dimension $n"))
    return nothing
end

function _commit_edit!(inc::IncrementalInference, gnew::FactorGraph, @nospecialize(ps), @nospecialize(st), pins)
    old = inc.graph
    # Everything that can be refused comes first and works on copies.
    read = Set{Symbol}(f.params for f in gnew.factors)
    for tree in (ps, st), k in _entry_keys(tree)
        k in read || throw(ArgumentError("edit!: no factor reads the key :$k"))
    end
    held(t) = _KeyedTree(filter(kv -> first(kv) in read, t.entries))
    pst, stt = held(inc.ps), held(inc.st)
    changed_keys = union!(_set_entries!(pst, ps, read), _set_entries!(stt, st, read))
    same_graph = gnew === old
    g = same_graph ? old : _own_factors(gnew, old)
    edited_factors = filter(eachindex(g.factors)) do fid
        f = g.factors[fid]
        i = same_graph ? fid : get(old.factor_index, f.name, 0)
        i == 0 && return true
        o = old.factors[i]
        return !(o.factor === f.factor && o.rule === f.rule && o.params === f.params && !(f.params in changed_keys) &&
            (same_graph || _same_ports(old, old.edges_of_factor[i], g, g.edges_of_factor[fid])))
    end
    _refuse_incremental(g, edited_factors, pst, stt)
    newpins = Dict{Int,Any}()
    for (vid, value) in inc.store.pins
        i = get(g.variable_index, old.variables[vid].name, 0)
        i != 0 && isequal(g.variables[i].space, old.variables[vid].space) && (newpins[i] = value)
    end
    repinned = Set{Int}()
    for (name, value) in pairs(something(pins, NamedTuple()))
        haskey(g.variable_index, name) || throw(ArgumentError("edit!: no variable :$name to pin"))
        vid = g.variable_index[name]
        before = get(newpins, vid, nothing)
        _same(before, value) && continue
        value === nothing ? delete!(newpins, vid) : (newpins[vid] = deepcopy(value))
        push!(repinned, vid)
    end
    for (vid, value) in newpins; _check_pin(g, vid, value); end

    # From here nothing throws. Carry what is known of each message over to the new ids; an edge is
    # the same if its factor, channel, variable, space, direction and detachment are.
    rev = inc.revision += 1
    present = _npresent(inc)
    same_graph || _carry_over!(inc, g)
    inc.ps, inc.st = pst, stt
    empty!(inc.store.pins); merge!(inc.store.pins, newpins)

    stack = Int[]
    for fid in edited_factors
        inc.factor_edit[fid] = rev
        append!(stack, g.edges_of_factor[fid])                         # its messages to the variables
    end
    for vid in eachindex(g.variables)
        if !(vid in repinned)
            same_graph && continue
            v = g.variables[vid]
            i = get(old.variable_index, v.name, 0)
            i != 0 && isequal(v.space, old.variables[i].space) &&
                _same_ports(old, old.edges_of_variable[i], g, g.edges_of_variable[vid]) && continue
        end
        inc.variable_edit[vid] = rev
        append!(stack, (-e for e in g.edges_of_variable[vid]))         # its messages to the factors
    end
    _clear_downstream!(inc.store, g, stack)
    return present - _npresent(inc)
end

function _carry_over!(inc::IncrementalInference, g::FactorGraph)
    old, s = inc.graph, inc.store
    ids = Dict{Tuple{Symbol,Symbol},Int}()                  # a factor's channel has one edge at most
    for (i, e) in enumerate(old.edges); ids[(old.factors[e.factor].name, e.channel)] = i; end
    n, m = nedges(g), nedges(old)
    t = MessageStore(g)
    last, verified, changed = Vector{Any}(nothing, 2n), fill(-1, 2n), zeros(Int, 2n)
    for (i, e) in enumerate(g.edges)
        j = get(ids, (g.factors[e.factor].name, e.channel), 0)
        j == 0 && continue
        o = old.edges[j]
        v, w = g.variables[e.variable], old.variables[o.variable]
        v.name === w.name && isequal(v.space, w.space) && e.direction === o.direction && e.detach == o.detach || continue
        has_to_variable(s, j) && _put!(t.to_variable, i, _belief(s.to_variable, j), _iteration(s.to_variable, j))
        has_to_factor(s, j) && _put!(t.to_factor, i, _belief(s.to_factor, j), _iteration(s.to_factor, j))
        for (a, b) in ((i, j), (i + n, j + m))
            last[a], verified[a], changed[a] = inc.last[b], inc.verified[b], inc.changed[b]
        end
    end
    vedit = [(i = get(old.variable_index, v.name, 0); i == 0 ? inc.revision : inc.variable_edit[i]) for v in g.variables]
    fedit = [(i = get(old.factor_index, f.name, 0); i == 0 ? inc.revision : inc.factor_edit[i]) for f in g.factors]
    inc.graph, inc.store = g, t
    inc.last, inc.verified, inc.changed, inc.variable_edit, inc.factor_edit = last, verified, changed, vedit, fedit
    return inc
end

# Clear the messages on the stack (`+e` to the variable, `-e` to the factor) and all that depend on
# them. The walk stops at a message that is already missing, since what depends on a missing
# message is missing too. The values stay in `inc.last`.
function _clear_downstream!(s::MessageStore, g::FactorGraph, stack::Vector{Int})
    while !isempty(stack)
        k = pop!(stack)
        e = abs(k)
        if k < 0
            has_to_factor(s, e) || continue
            _put!(s.to_factor, e, nothing, 0)
            for e2 in g.edges_of_factor[g.edges[e].factor]
                e2 != e && push!(stack, e2)
            end
        else
            has_to_variable(s, e) || continue
            _put!(s.to_variable, e, nothing, 0)
            v = g.edges[e].variable
            _pin(s, v) === nothing || continue            # a pinned variable sends its point, whatever it receives
            for e2 in g.edges_of_variable[v]
                e2 != e && push!(stack, -e2)
            end
        end
    end
    return s
end

# --- computing on demand -------------------------------------------------------------------------

# Compute the missing messages into the variables `ids` (`nothing`: every missing message) and the
# missing ones behind them.
# Returns how many were put back and how many computed.
function _demand!(inc::IncrementalInference, ids)
    s, g = inc.store, inc.graph
    restored = computed = 0
    stack = Int[]
    if ids === nothing
        for t in all_tasks(g); push!(stack, t.kind === :to_factor ? -t.edge : t.edge); end
    else
        for vid in ids, e in g.edges_of_variable[vid]
            can_emit(g, e) && push!(stack, e)
        end
    end
    while !isempty(stack)
        k = stack[end]
        e = abs(k)
        tofactor = k < 0
        if tofactor ? has_to_factor(s, e) : has_to_variable(s, e)
            pop!(stack); continue
        end
        # The inputs: a pinned variable's message has none.
        node = tofactor ? g.edges[e].variable : g.edges[e].factor
        inputs = !tofactor ? g.edges_of_factor[node] : _pin(s, node) === nothing ? g.edges_of_variable[node] : ()
        slot = _slot_id(inc, e, tofactor)
        since = inc.verified[slot]
        ready = true
        unchanged = since >= 0 && (tofactor ? inc.variable_edit[node] : inc.factor_edit[node]) <= since
        for e2 in inputs
            e2 != e && (tofactor ? can_emit(g, e2) : can_absorb(g, e2)) || continue
            if tofactor ? has_to_variable(s, e2) : has_to_factor(s, e2)
                unchanged &= inc.changed[_slot_id(inc, e2, !tofactor)] <= since
            else
                push!(stack, tofactor ? e2 : -e2); ready = false
            end
        end
        ready || continue
        pop!(stack)
        s.iteration = inc.revision + 1                      # the stamp of the messages stored now
        if unchanged
            _put!(tofactor ? s.to_factor : s.to_variable, e, inc.last[slot], s.iteration)
            restored += 1
        else
            belief, _, _, skipped = _step!(s, g, tofactor ? to_factor_task(e) : to_variable_task(e), inc.ps, inc.st)
            skipped && _unset_message(g, e)
            computed += 1
            since >= 0 && _same(inc.last[slot], belief) || (inc.changed[slot] = inc.revision)
            inc.last[slot] = belief
        end
        inc.verified[slot] = inc.revision
    end
    return restored, computed
end

function _demand_report!(inc::IncrementalInference, ids, cleared::Int)
    before = _npresent(inc)
    total = length(all_tasks(inc.graph))
    restored, computed = _demand!(inc, ids)
    kept = before
    left = total - kept - restored - computed
    defect = _message_defect(inc.store, inc.graph; required = false)
    exact, reason = if defect !== nothing
        false, defect[2]
    else
        why = _inexact_reasons(inc.store, inc.graph)
        rounding = _rounding_reason(inc.store, inc.graph, false; owner = inc)       # as `propagate!` asks (LP-130)
        rounding === nothing || push!(why, rounding)
        isempty(why) ? (true, "the marginals are exact, as after a full tree sweep") :
            (false, "the messages are those of a full tree sweep, but not exact: " * join(why, "; "))
    end
    left > 0 && (reason *= ", for the variables asked for; the missing messages are not stored")
    return IncrementalReport(inc.revision, total, cleared, kept, restored, computed, left, exact, reason)
end

"""
    propagate!(inc::IncrementalInference; targets = :all) -> IncrementalReport

Compute the missing messages that the marginals of `targets` need: a variable name or a collection of
names, or `:all` for every message, as a full tree sweep leaves them. On a tree an edit can alter one of the
two messages of each edge, half of a full solve's; one marginal needs only those between the edit and
its variable.
"""
propagate!(inc::IncrementalInference; targets = :all) = _demand_report!(inc, _target_ids(inc.graph, targets), 0)

"""
    marginal(inc::IncrementalInference, name::Symbol) -> belief
    marginals(inc::IncrementalInference) -> NamedTuple

The marginal of one variable, or of all by name, after computing the messages that are missing for it.
The beliefs can share their arrays with the messages held; copy them before changing them.
"""
function marginal(inc::IncrementalInference, name::Symbol)
    ids = _target_ids(inc.graph, name)
    _demand!(inc, ids)
    return marginal(inc.store, inc.graph, only(ids))
end
function marginals(inc::IncrementalInference)
    _demand!(inc, 1:nvariables(inc.graph))
    return NamedTuple{Tuple(v.name for v in inc.graph.variables)}(Tuple(marginal(inc.store, inc.graph, v.id) for v in inc.graph.variables))
end
