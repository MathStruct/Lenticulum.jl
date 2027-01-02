# ---------------------------------------------------------------------------
# Grouped kernels for a sweep outside plates (I35).
#
# A sweep's tasks are put into levels: no task of a level reads what another task of the level
# writes, so a level can be computed as a whole and committed afterwards. Inside a level the tasks
# are grouped by what one kernel can compute: messages to factors by dimension, messages of
# linear-Gaussian relations by (factor type, channels, target, dimensions). A group whose arrays
# lie on a device gathers its inputs and parameters into stacks (d × n, d × d × n) by index arrays
# and computes its messages with a number of kernels that does not depend on n. The factors of a
# group are not tied: each has its own parameters. On the host every message is computed as the
# plain sweep computes it.
#
# See `grouped.md`.
# ---------------------------------------------------------------------------

"""
    linear_relation(factor) -> Union{Nothing,Int}

The number ``m`` of equations of a factor whose messages are those of the linear relation ``\\sum_c A_c x_c = C + ε``,
``ε \\sim \\mathcal N(0, Q)``, that its [`cluster_form`](@ref) states (one outcome, no switch): likelihoods in canonical form,
computed from the other channels' messages. `nothing`, the default, for every other factor. A [`GroupedSchedule`](@ref) computes
the messages of such factors together, from their forms.
"""
linear_relation(factor) = nothing

struct _TaskGroup
    kind::Symbol               # :to_factor, :relation, or :single (each task by itself)
    tasks::Vector{Int}         # positions in the schedule's task list
end

# A message that is a column of a stack: `belief` is the object in the store, column `col` of `stack`.
# The stack's data may be used for an edge only while the store still holds this very belief.
struct _StackedColumn
    belief::Any
    stack::Any
    col::Int
end

const _Column = Union{Nothing,_StackedColumn}

# n Gaussians in canonical form: η is d × n, Λ is d × d × n
struct _GaussianStack{E<:AbstractMatrix,L<:AbstractArray}
    η::E
    Λ::L
end
struct _PointStack{X<:AbstractMatrix}
    x::X
end

# the parameters of a group's relations, stacked over all its tasks
struct _RelationStack{C<:AbstractMatrix,L<:AbstractArray}
    A::Dict{Symbol,L}                      # per channel m × d × n
    c::C                                   # m × n
    Q::L                                   # m × m × n
    deficient::Vector{Bool}                # the target's coefficient has not full column rank
end

# What a schedule keeps for one store between sweeps
mutable struct _GroupedMemory
    graph::FactorGraph
    to_variable::Vector{_Column}           # per edge
    to_factor::Vector{_Column}
    sent::Vector{Any}                      # per edge: (parameters, inputs, belief) of its last message to the variable
    # (level, group) → each task's parameters, and their `_RelationStack` (`nothing`: they do not stack)
    relations::Dict{Tuple{Int,Int},Tuple{Vector{Any},Any}}
end
_GroupedMemory(g::FactorGraph) = _GroupedMemory(g, _Column[nothing for _ in 1:nedges(g)], _Column[nothing for _ in 1:nedges(g)],
                                                Vector{Any}(nothing, nedges(g)), Dict{Tuple{Int,Int},Tuple{Vector{Any},Any}}())

"""
    GroupedSchedule

`inner`, a static schedule, with its tasks in levels and groups: what [`grouped_schedule`](@ref) returns.
"""
struct GroupedSchedule{S<:AbstractSchedule} <: AbstractSchedule
    inner::S
    tasks::Vector{MessageTask}
    levels::Vector{Vector{_TaskGroup}}
    atleast::Int
    stacked::Union{Nothing,Bool}
    reuse::Bool
    memory::WeakKeyDict{MessageStore,_GroupedMemory}
end
tasks(s::GroupedSchedule) = s.tasks
_default_criterion(s::GroupedSchedule) = _default_criterion(s.inner)
_map_tasks(s::GroupedSchedule, f, g) = grouped_schedule(g, _map_tasks(s.inner, f, g); s.atleast, s.stacked, s.reuse)
_one_sweep(::AbstractSchedule) = false
_one_sweep(::Union{TreeSchedule,ChainSchedule}) = true
_one_sweep(s::GroupedSchedule) = _one_sweep(s.inner)
# the edges whose messages a parallel chain computes (`rounding.jl`)
_chain_edges(::AbstractSchedule) = BitSet()
_chain_edges(s::ChainSchedule) = BitSet(Iterators.flatten(s.edges))
_chain_edges(s::GroupedSchedule) = _chain_edges(s.inner)
# A sweep runs `inner` or the levels (`_worth_grouping`), which were made from a copy of its tasks, so what is
# claimed must hold of both.
_grouped_tasks(s::GroupedSchedule) = SequentialSchedule(MessageTask[s.tasks[i] for level in s.levels for group in level for i in group.tasks])
_valid_tree_schedule(s::GroupedSchedule, g::FactorGraph) =
    _valid_tree_schedule(s.inner, g) && _valid_tree_schedule(_grouped_tasks(s), g)
_covers_all_tasks(s::GroupedSchedule, g::FactorGraph) =
    _covers_all_tasks(s.inner, g) && _covers_all_tasks(_grouped_tasks(s), g)

"""
    grouped_schedule(g, sched; atleast = 8, stacked = nothing, reuse = true) -> GroupedSchedule

The schedule `sched` of `g` with the messages that do not depend on each other computed together. `sched` is a [`FloodingSchedule`](@ref) (one level),
or a [`TreeSchedule`](@ref), [`SequentialSchedule`](@ref), [`ForwardBackwardSchedule`](@ref) or [`HybridSchedule`](@ref), whose tasks are put into the
fewest levels that keep every message reading what it reads in the plain sweep. The messages, residuals and states of a sweep are those of `sched`.

It is meant for **device arrays**: there every message costs a few kernels of its own, and a group of `n` alike costs about as many as one. Grouped are

- messages to factors from variables of one dimension that receive several Gaussian messages, and
- messages of the factors with a [`linear_relation`](@ref) (`GaussianFactor`, `LinearConstraintFactor`) of one type and shape to one channel, whose
  other inputs are points or proper Gaussians and whose message is not flat. Their parameters may differ.

A group of fewer than `atleast` messages, and every other message, is computed by itself. On the host grouping does not pay, so there a sweep is that of
`sched`, bit for bit. `stacked = true` uses the stacked kernels on the host too (messages equal up to rounding; the residual is that of the canonical form, see `grouped.md`), `false` nowhere.

With `reuse = true` the stacked parameters and the messages whose inputs did not change are kept for the next sweep of the same store, as long as the
parameters are the same objects: pass `false` if you change parameters or a factor's data in place between sweeps.

The factors must all declare [`repeatable_messages`](@ref) and have no state but input data; otherwise a sweep is that of `sched`. A chain gains nothing
under a tree schedule: its levels have one message each ([`smooth_chain`](@ref) is the parallel form). Not differentiated by reverse mode.
"""
function grouped_schedule(g::FactorGraph, sched::AbstractSchedule; atleast::Int = 8, stacked::Union{Nothing,Bool} = nothing, reuse::Bool = true)
    sched isa Union{FloodingSchedule,TreeSchedule,SequentialSchedule,ForwardBackwardSchedule,HybridSchedule} ||
        throw(ArgumentError("grouped_schedule takes a static schedule of single tasks; got a $(nameof(typeof(sched)))"))
    atleast >= 1 || throw(ArgumentError("atleast must be at least 1; got $atleast"))
    ts = tasks(sched)
    level = sched isa FloodingSchedule ? ones(Int, length(ts)) : _task_levels(g, ts)
    members = [Int[] for _ in 1:maximum(level; init = 0)]
    foreach(((i, l),) -> push!(members[l], i), enumerate(level))
    return GroupedSchedule(sched, collect(ts), [_task_groups(g, ts, m) for m in members], atleast, stacked, reuse,
                           WeakKeyDict{MessageStore,_GroupedMemory}())
end

# The level of each task: after every earlier task that writes what it reads (or writes), and not before an earlier
# task that reads what it writes. A level is computed before it is committed, so the reader may share the level.
function _task_levels(g::FactorGraph, ts)
    all_ts = all_tasks(g)
    vix, fix = _residual_task_indices(g, all_ts)
    unpinned = MessageStore(g)                         # a pin only removes dependences
    reads = [Int[] for _ in all_ts]
    out = Int[]
    for (i, t) in enumerate(all_ts)
        for j in _dependents!(empty!(out), unpinned, g, t, vix, fix)
            push!(reads[j], i)
        end
    end
    written, read = zeros(Int, length(all_ts)), zeros(Int, length(all_ts))
    return map(ts) do t
        i = (t.kind === :to_factor ? fix : vix)[t.edge]
        i == 0 && throw(ArgumentError("grouped_schedule: the direction of edge $(t.edge) forbids a $(t.kind) message"))
        l = max(1, written[i] + 1, read[i], maximum(j -> written[j] + 1, reads[i]; init = 0))
        written[i] = l
        foreach(j -> read[j] = max(read[j], l), reads[i])
        l
    end
end

function _task_groups(g::FactorGraph, ts, members::Vector{Int})
    groups = Dict{Any,Vector{Int}}(); order = Any[]
    for i in members
        key = _group_key(g, ts[i])
        push!(get!(() -> (push!(order, key); Int[]), groups, key), i)
    end
    return [_TaskGroup(first(key), groups[key]) for key in order]
end
function _group_key(g::FactorGraph, t::MessageTask)
    e = g.edges[t.edge]
    t.kind === :to_factor && return (:to_factor, g.variables[e.variable].space)
    fn = factornode(g, e.factor)
    m = linear_relation(fn.factor)
    fn.rule isa BeliefPropagation && m !== nothing && !e.detach && length(g.edges_of_factor[e.factor]) > 1 || return (:single,)
    # one edge per channel, in one order, so that the coefficients of a channel stack
    chans = Tuple(g.edges[k].channel for k in g.edges_of_factor[e.factor])
    declared = LenticulumCore.channels(fn.factor)
    allunique(chans) && length(chans) == length(declared) || return (:single,)
    dims = Tuple((LenticulumCore.channelname(c), LenticulumCore.channelspace(c)) for c in declared)
    return (:relation, nameof(typeof(fn.factor)), e.channel, chans, dims, m)
end

# --- A sweep -------------------------------------------------------------------

# The sweep's working values, by position in the task list
struct _GroupedResults
    beliefs::Vector{Any}
    columns::Vector{_Column}
    residuals::Vector{Any}                 # `nothing`: part of a stack's residual
    updates::Vector{Any}                   # (key, state) of a message to a variable
    skipped::Vector{Bool}
end
_GroupedResults(n::Int) = _GroupedResults(Vector{Any}(nothing, n), _Column[nothing for _ in 1:n], Vector{Any}(nothing, n), Vector{Any}(nothing, n), fill(false, n))

function sweep!(s::MessageStore, g::FactorGraph, sched::GroupedSchedule, @nospecialize(ps), @nospecialize(st); damping::Real = 0.0)
    _repeatable_graph_messages(g) && _only_data(g, st) && _worth_grouping(sched, s) || return sweep!(s, g, sched.inner, ps, st; damping)
    return _grouped_sweep!(s, g, sched, ps, st; damping)
end

# On the host the groups cost more than they save: the plain sweep, unless stacks are asked for. Told from the messages; an
# empty store's first sweep is grouped, since only its messages show where the arrays are.
function _worth_grouping(sched, s)
    sched.stacked === nothing || return sched.stacked
    empty = true
    for m in (s.to_variable, s.to_factor), e in eachindex(m)
        b = _belief(m, e)
        b === nothing && continue
        _device_leaf(b) === nothing || return true
        empty = false
    end
    return empty
end

function _grouped_sweep!(s::MessageStore, g::FactorGraph, sched::GroupedSchedule, @nospecialize(ps), @nospecialize(st); damping::Real = 0.0)
    0 <= damping < 1 || throw(ArgumentError("damping must be in [0, 1); got $damping"))
    s.iteration += 1
    mem = _grouped_memory!(sched, s, g)
    ts, r = sched.tasks, _GroupedResults(length(sched.tasks))
    ps, st = _indexed(ps), _statebuffer(st)
    snapshot = _FloodingState(_readonly(st))
    later = _DeviceResiduals(2 * sum(length, sched.levels; init = 0) + 1)
    maxres = 0.0
    for (l, level) in enumerate(sched.levels)
        for (k, group) in enumerate(level)
            res = _group!(r, mem, sched, s, g, (l, k), group, ps, snapshot, damping, later)
            maxres = max(maxres, res)
        end
        for group in level, i in group.tasks
            t = ts[i]
            r.residuals[i] === nothing || (maxres = max(maxres, r.residuals[i]))
            r.skipped[i] && continue
            _put!(t.kind === :to_factor ? s.to_factor : s.to_variable, t.edge, r.beliefs[i], s.iteration)
            (t.kind === :to_factor ? mem.to_factor : mem.to_variable)[t.edge] = r.columns[i]
        end
    end
    for u in r.updates                     # in task order, as the plain sweep adds the keys of empty states
        u === nothing || (st = _writeback(st, u[1], _stored(st, u[1]), u[2]))
    end
    return max(maxres, _gather(later)), _tree(st)
end

function _grouped_memory!(sched, s, g)
    mem = sched.reuse ? get(sched.memory, s, nothing) : nothing
    mem !== nothing && mem.graph === g && return mem
    mem = _GroupedMemory(g)
    sched.reuse && (sched.memory[s] = mem)
    return mem
end
_forget!(sched::GroupedSchedule, store) = (delete!(sched.memory, store); nothing)

# Whether arrays of the kind of `leaf` (`nothing`: on the host) are stacked
_stacks(sched::GroupedSchedule, leaf) = something(sched.stacked, leaf !== nothing)

function _group!(r, mem, sched, s, g, id, group, @nospecialize(ps), snapshot, damping, later)
    group.kind === :to_factor && return _to_factor_group!(r, mem, sched, s, g, group, later)
    left = group.tasks
    if group.kind === :relation
        left = _relation_group!(r, mem, sched, s, g, id, group, ps, damping)
        for i in setdiff(group.tasks, left)          # a stacked message has no state, but the plain sweep adds the key (LP-124, 17)
            key = factornode(g, g.edges[sched.tasks[i].edge].factor).params
            _stored(snapshot, key) === nothing && (r.updates[i] = (key, NamedTuple()))
        end
    end
    for i in left
        _single_to_variable!(r, mem, sched, s, g, i, ps, snapshot, damping)
    end
    return _stack_residuals!(r, mem, sched, s, group, later)
end

# One message to a variable, as `_step!` computes it, or the last one again when its parameters, data and inputs are
# the objects it was computed from (stacked storage only; undamped, as damping reads the old message).
function _single_to_variable!(r, mem, sched, s, g, i, @nospecialize(ps), snapshot, damping)
    t = sched.tasks[i]
    e = g.edges[t.edge]
    fn = factornode(g, e.factor)
    if iszero(damping) && !_reads_cavity(fn)
        read = (_subtree(ps, fn.params), _stored(snapshot, fn.params), _input_objects(s, g, e.factor, t.edge))
        sent = mem.sent[t.edge]
        if sent !== nothing && sent[1] === read
            r.beliefs[i] = sent[2]
            old = _belief(s.to_variable, t.edge)
            # an extended Gaussian holds the finite result of a decomposition: equal to itself, at distance 0
            r.residuals[i] = old === sent[2] && old isa _EG ? 0.0 : _maybe_stacked(old, sent[2]) ? nothing : _residual(old, sent[2])
            old === sent[2] && (r.columns[i] = mem.to_variable[t.edge])
            r.updates[i] = sent[3]
            return nothing
        end
    else
        read = nothing
    end
    r.beliefs[i], r.residuals[i], update, r.skipped[i] = _step!(s, g, t, ps, snapshot; damping, commit = false)
    r.updates[i] = update isa Tuple ? update : nothing
    mem.sent[t.edge] = read !== nothing && !r.skipped[i] && _stacks(sched, _device_leaf(r.beliefs[i])) ?
        (read, r.beliefs[i], r.updates[i]) : nothing
    return nothing
end
_input_objects(s, g, fid, skip) = Tuple(e == skip ? nothing : _belief(s.to_factor, e) for e in g.edges_of_factor[fid])

# --- Messages to factors ---------------------------------------------------------

# A Gaussian that a stack can hold: dense arrays of one floating type
_stackable(b) = false
_stackable(b::GaussianBelief) = b.η isa DenseVector && b.Λ isa DenseMatrix && eltype(b.η) <: AbstractFloat && eltype(b.η) === eltype(b.Λ)
_stackable(b::LenticulumCore.DiracBelief) = b.value isa DenseVector{<:AbstractFloat}
# also an extended Gaussian without hard directions, by its canonical form; what matters beside a proper Gaussian is the sum
_summable(b) = b isa GaussianBelief && _stackable(b)
_summable(b::_EG) = b.μ isa DenseVector{<:AbstractFloat} && _soft(b)
_maybe_stacked(old, new) = old isa GaussianBelief && new isa GaussianBelief && _stackable(old) && _stackable(new) && length(old.η) == length(new.η) ||
    old isa LenticulumCore.DiracBelief && new isa LenticulumCore.DiracBelief && _stackable(old) && _stackable(new) && length(old.value) == length(new.value)

function _to_factor_group!(r, mem, sched, s, g, group, later)
    classes = Dict{Tuple{Int,Int,DataType},Vector{Int}}()
    sources = Dict{Int,Vector{Int}}()
    for i in group.tasks
        t = sched.tasks[i]
        v = g.edges[t.edge].variable
        es = Int[]
        plain = _pin(s, v) !== nothing || any(e -> g.edges[e].detach, g.edges_of_variable[v])
        for e in (plain ? () : g.edges_of_variable[v])
            e == t.edge && continue
            b = _belief(s.to_variable, e)
            b === nothing || b isa LenticulumCore.TrivialBelief || push!(es, e)
        end
        if !plain && length(es) > 1 && _sum_class(s, es, sched)
            b = _belief(s.to_variable, es[1])
            sources[i] = es
            push!(get!(Vector{Int}, classes, (length(es), LenticulumCore.dimension(b), eltype(b isa _EG ? b.μ : b.η))), i)
        else
            _single_to_factor!(r, mem, s, g, i, t, plain ? 0 : length(es) == 1 ? es[1] : 0)
        end
    end
    for ((k, _, _), is) in classes
        sum_ = length(is) < sched.atleast ? nothing : _sum_stack(mem, s, [sources[i] for i in is], k)
        if sum_ === nothing
            foreach(i -> _single_to_factor!(r, mem, s, g, i, sched.tasks[i], 0), is)
        else
            _publish!(r, sum_, is)
        end
    end
    return _stack_residuals!(r, mem, sched, s, group, later)
end

# Whether the messages on `es` are summed in a stack: canonical Gaussians, one of them proper, so that the sum is
function _sum_class(s, es, sched)
    proper = false
    for e in es
        b = _belief(s.to_variable, e)
        _summable(b) || return false
        proper |= b isa GaussianBelief ? !b.improper : size(b.D, 2) == 0
    end
    return proper && _stacks(sched, _device_leaf(_belief(s.to_variable, es[1])))
end

function _single_to_factor!(r, mem, s, g, i, t, only_source)
    e = g.edges[t.edge]
    b = excluded_marginal(s, g, e.variable, t.edge)
    r.beliefs[i] = e.detach ? LenticulumCore.stop_gradient(b) : b
    if only_source != 0 && _belief(s.to_variable, only_source) === r.beliefs[i]        # passed on: still that column
        r.columns[i] = mem.to_variable[only_source]
    end
    old = _belief(s.to_factor, t.edge)
    r.residuals[i] = old === b && b isa _EG ? 0.0 : _maybe_stacked(old, r.beliefs[i]) ? nothing : _residual(old, r.beliefs[i])
    return nothing
end

function _sum_stack(mem, s, sources, k)
    acc = nothing
    for j in 1:k
        part = _gather_stack(mem.to_variable, [es[j] for es in sources], [_belief(s.to_variable, es[j]) for es in sources])
        part isa _GaussianStack || return nothing
        acc = acc === nothing ? part : _GaussianStack(acc.η .+ part.η, acc.Λ .+ part.Λ)
    end
    return acc
end

# --- Messages of linear relations -------------------------------------------------

# Computes the messages it can stack; returns the tasks left.
function _relation_group!(r, mem, sched, s, g, id, group, @nospecialize(ps), damping)
    length(group.tasks) >= sched.atleast || return group.tasks
    ts = sched.tasks
    left, classes = Int[], Dict{Any,Vector{Int}}()       # positions in `group.tasks`
    es1 = g.edges_of_factor[g.edges[ts[group.tasks[1]].edge].factor]
    target = findfirst(==(ts[group.tasks[1]].edge), es1)
    for (n, i) in enumerate(group.tasks)
        key = _relation_class(s, g, sched, ts[i].edge, damping)
        key === nothing ? push!(left, i) : push!(get!(Vector{Int}, classes, key), n)
    end
    filter!(((_, ns),) -> length(ns) >= sched.atleast || (append!(left, group.tasks[ns]); false), classes)
    isempty(classes) && return left
    rel = _relation_stack!(mem, g, sched, id, group, target, ps)
    for (key, ns) in classes
        if rel !== nothing && any(rel.deficient[ns])
            append!(left, group.tasks[ns[rel.deficient[ns]]])
            ns = ns[.!rel.deficient[ns]]
        end
        is = group.tasks[ns]
        out = rel === nothing || length(ns) < sched.atleast ? nothing : _relation_messages(mem, s, g, rel, ts[is], ns, target, key, damping)
        out === nothing ? append!(left, is) : _publish!(r, out, is)
    end
    return left
end

# What the inputs of the message on edge `ei` are, `(old, (kind, dimension, type)...)`; `nothing` if it is computed by itself.
function _relation_class(s, g, sched, ei, damping)
    old = iszero(damping) ? nothing : _belief(s.to_variable, ei)
    old === nothing || old isa GaussianBelief && _stackable(old) || return nothing
    inputs = Any[]
    for e in g.edges_of_factor[g.edges[ei].factor]
        e == ei && continue
        b = _belief(s.to_factor, e)
        _stackable(b) && _stacks(sched, _device_leaf(b)) || return nothing
        b isa GaussianBelief && b.improper && return nothing
        push!(inputs, b isa GaussianBelief ? (:gaussian, length(b.η), eltype(b.η)) : (:point, length(b.value), eltype(b.value)))
    end
    return (old !== nothing, inputs...)
end

# The parameters of every relation of the group as stacks, kept while they are the same objects.
function _relation_stack!(mem, g, sched, id, group, target, @nospecialize(ps))
    nodes = [factornode(g, g.edges[sched.tasks[i].edge].factor) for i in group.tasks]
    now = Any[_subtree(ps, fn.params) for fn in nodes]
    known = get(mem.relations, id, nothing)
    known !== nothing && length(known[1]) == length(now) && all(((a, b),) -> a === b, zip(known[1], now)) && return known[2]
    for i in group.tasks                       # the direction of each edge may differ: an illegal message throws, as alone
        ei = sched.tasks[i].edge
        fid = g.edges[ei].factor
        _make_plan(g, fid, ei, Tuple(g.edges[e].channel for e in g.edges_of_factor[fid] if e != ei))
    end
    rel = _build_relation_stack(nodes, now, g.edges[g.edges_of_factor[nodes[1].id][target]].channel)
    mem.relations[id] = (now, rel)
    return rel
end

function _build_relation_stack(nodes, now, target)
    forms = [cluster_form(fn.factor, _factor_parameters(fn, p)) for (fn, p) in zip(nodes, now)]
    all(F -> F.switch === nothing && size(F.C, 2) == 1 && ndims(F.Q) == 2 && all(A -> A isa AbstractMatrix, values(F.A)), forms) || return nothing
    T = mapreduce(F -> promote_type(eltype(F.C), eltype(F.Q), map(eltype, values(F.A))...), promote_type, forms)
    T <: AbstractFloat || return nothing
    leaf = _first_device([(values(F.A)..., F.C, F.Q) for F in forms])
    A = Dict(c => _stack_arrays(T, leaf, [F.A[c] for F in forms]) for c in keys(forms[1].A))
    At = _host_values(A[target])               # one read; the ranks are decided on the host
    deficient = [size(At, 1) < size(At, 2) || _numerical_rank(At[:, :, i]) < size(At, 2) for i in axes(At, 3)]
    return _RelationStack(A, _stack_arrays(T, leaf, [vec(F.C) for F in forms]),
                          _stack_arrays(T, leaf, [LenticulumCore._matrix(F.Q) for F in forms]), deficient)
end

# Σ_c A_c x_c = C + ε to channel t, from inputs N(m_c, S_c): R = Q + Σ A_c S_c A_cᵀ and d = C − Σ A_c m_c give the
# message N⁻¹(A_tᵀ R⁻¹ d, A_tᵀ R⁻¹ A_t). With Λ_c = L Lᵀ and W = L⁻¹A_cᵀ, A_c S_c A_cᵀ = WᵀW and A_c m_c = Wᵀ L⁻¹η_c.
function _relation_messages(mem, s, g, rel, ts, ns, target, key, damping)
    factors = [g.edges_of_factor[g.edges[t.edge].factor] for t in ts]
    channel(j) = g.edges[factors[1][j]].channel
    R, d = _columns(rel.Q, ns), _columns(rel.c, ns)
    d = reshape(d, size(d, 1), 1, :)
    for j in eachindex(factors[1])
        j == target && continue
        es = [f[j] for f in factors]
        x = _gather_stack(mem.to_factor, es, [_belief(s.to_factor, e) for e in es])
        x === nothing && return nothing
        A = _columns(rel.A[channel(j)], ns)
        (x isa _PointStack ? size(x.x, 1) : size(x.η, 1)) == size(A, 2) && _same_storage(A, x) || return nothing
        if x isa _PointStack
            d = d .- _stack_mul(A, reshape(x.x, size(x.x, 1), 1, :))
        else
            L = _stack_cholesky(x.Λ)
            L === nothing && return nothing
            W = _stack_solve(L, permutedims(A, (2, 1, 3)))
            R = R .+ _stack_tmul(W, W)
            d = d .- _stack_tmul(W, _stack_solve(L, reshape(x.η, size(x.η, 1), 1, :)))
        end
    end
    L = _stack_cholesky(R)
    L === nothing && return nothing
    V = _stack_solve(L, _columns(rel.A[channel(target)], ns))
    out = _GaussianStack(reshape(_stack_tmul(V, _stack_solve(L, d)), size(V, 2), :), _stack_tmul(V, V))
    key[1] || return out
    es = [t.edge for t in ts]                          # damped against the messages in the store
    old = _gather_stack(mem.to_variable, es, [_belief(s.to_variable, e) for e in es])
    old isa _GaussianStack && size(old.η) == size(out.η) || return nothing
    α = 1 - damping
    α isa AbstractFloat && (α = convert(promote_type(eltype(out.η), eltype(old.η)), α))
    return _GaussianStack(α .* out.η .+ (1 - α) .* old.η, α .* out.Λ .+ (1 - α) .* old.Λ)
end

# --- Stacks -------------------------------------------------------------------------

_same_storage(A, x::_PointStack) = eltype(A) === eltype(x.x) && (_device_leaf(A) === nothing) == (_device_leaf(x.x) === nothing)
_same_storage(A, x::_GaussianStack) = eltype(A) === eltype(x.η) && (_device_leaf(A) === nothing) == (_device_leaf(x.η) === nothing)

# The messages of a stack to the tasks `is`: each a belief on its column
function _publish!(r, st::_GaussianStack, is)
    for (k, i) in enumerate(is)
        r.beliefs[i] = b = GaussianBelief(_column(st.η, k), _column(st.Λ, k), false)
        r.columns[i] = _StackedColumn(b, st, k)
    end
    return nothing
end
# a view of a device array is a device array, made without a kernel; on the host a copy, as every other message has
_column(x::AbstractMatrix, k) = _device_leaf(x) === nothing ? x[:, k] : view(x, :, k)
_column(x::AbstractArray, k) = _device_leaf(x) === nothing ? x[:, :, k] : view(x, :, :, k)

# The beliefs on the edges `es` as one stack (column k for `es[k]`), or `nothing` if they do not fit in one. A belief that is
# no column of a stack yet is copied into a new one, and `columns` remembers it, so a message that stays is copied once.
function _gather_stack(columns, es, beliefs)
    loose = findall(k -> (c = columns[es[k]]; c === nothing || c.belief !== beliefs[k]), eachindex(es))
    if !isempty(loose)
        st = _stack_beliefs(beliefs[loose])
        st === nothing && return nothing
        foreach(((c, k),) -> columns[es[k]] = _StackedColumn(beliefs[k], st, c), enumerate(loose))
    end
    from = _StackedColumn[columns[e] for e in es]
    st1 = from[1].stack
    all(c -> typeof(c.stack) === typeof(st1) && _stack_dim(c.stack) == _stack_dim(st1), from) || return nothing
    return _map_stack(x -> _gather_columns(x, from), st1)
end
_stack_dim(st::_GaussianStack) = size(st.η, 1)
_stack_dim(st::_PointStack) = size(st.x, 1)
# `f(get)` for each array of a stack, where `get` takes that array out of any stack of the kind
_map_stack(f, ::_GaussianStack) = _GaussianStack(f(st -> st.η), f(st -> st.Λ))
_map_stack(f, ::_PointStack) = _PointStack(f(st -> st.x))

function _gather_columns(get, from)
    stacks = Any[]
    foreach(c -> any(x -> x === c.stack, stacks) || push!(stacks, c.stack), from)
    length(stacks) == 1 && return _columns(get(stacks[1]), [c.col for c in from])
    x1 = get(stacks[1])
    out = similar(x1, size(x1)[1:(end - 1)]..., length(from))
    for st in stacks
        to = findall(c -> c.stack === st, from)
        src = _columns(get(st), [from[k].col for k in to])
        view(out, ntuple(_ -> Colon(), ndims(out) - 1)..., _index_on(out, to)) .= src
    end
    return out
end
# the columns (or slices) `ns` of a stack, the stack itself if these are all of them in order
_columns(x::AbstractArray, ns::Vector{Int}) = ns == axes(x, ndims(x)) ? x : x[ntuple(_ -> Colon(), ndims(x) - 1)..., _index_on(x, ns)]
_index_on(x, ns) = _device_leaf(x) === nothing ? ns : copyto!(similar(_device_leaf(x), Int, length(ns)), ns)

function _stack_beliefs(bs)
    if all(b -> b isa LenticulumCore.DiracBelief, bs)
        all(_stackable, bs) && allequal(b -> (length(b.value), eltype(b.value)), bs) || return nothing
        return _PointStack(_stack_arrays(eltype(bs[1].value), _device_leaf(bs[1].value), [b.value for b in bs]))
    end
    all(_summable, bs) || return nothing
    gs = [b isa _EG ? GaussianBelief(b) : b for b in bs]
    allequal(b -> (length(b.η), eltype(b.η)), gs) || return nothing
    T, leaf = eltype(gs[1].η), _device_leaf(gs[1].η)
    return _GaussianStack(_stack_arrays(T, leaf, [b.η for b in gs]), _stack_arrays(T, leaf, [b.Λ for b in gs]))
end
# equal arrays side by side along a new last dimension, in the storage of `leaf`: a copy each
function _stack_arrays(::Type{T}, leaf, xs) where {T}
    sz = size(xs[1])
    out = leaf === nothing ? Array{T}(undef, sz..., length(xs)) : similar(leaf, T, sz..., length(xs))
    for (k, x) in enumerate(xs)
        size(x) == sz || throw(DimensionMismatch("grouped_schedule: arrays of sizes $sz and $(size(x)) in one group"))
        copyto!(view(out, ntuple(_ -> Colon(), length(sz))..., k), LenticulumCore._on_device(leaf, x))
    end
    return out
end

# The residuals of a group's messages that `_step!` did not compute, in one stack per kind of belief
function _stack_residuals!(r, mem, sched, s, group, later)
    classes = Dict{Any,Vector{Int}}()
    msgs(t) = t.kind === :to_factor ? s.to_factor : s.to_variable
    for i in group.tasks
        (r.residuals[i] === nothing && !r.skipped[i]) || continue
        old, new = _belief(msgs(sched.tasks[i]), sched.tasks[i].edge), r.beliefs[i]
        if !_maybe_stacked(old, new) || !_stacks(sched, _device_leaf(new)) || _device_leaf(old) === nothing && _device_leaf(new) !== nothing
            r.residuals[i] = _residual(old, new)
        else
            push!(get!(Vector{Int}, classes, (nameof(typeof(new)), new isa GaussianBelief ? (length(new.η), eltype(new.η), eltype(old.η)) : (length(new.value), eltype(new.value), eltype(old.value)))), i)
        end
    end
    maxres = 0.0
    for is in values(classes)
        t = sched.tasks[is[1]]
        columns = t.kind === :to_factor ? mem.to_factor : mem.to_variable
        es = [sched.tasks[i].edge for i in is]
        old = _gather_stack(columns, es, [_belief(msgs(t), e) for e in es])
        new = _gather_stack(r.columns, is, r.beliefs[is])
        if old === nothing || new === nothing
            foreach(i -> r.residuals[i] = _residual(_belief(msgs(t), sched.tasks[i].edge), r.beliefs[i]), is)
        else
            maxres = max(maxres, _stack_residual(later, old, new))
        end
    end
    return maxres
end

function _stack_residual(later, a::_GaussianStack, b::_GaussianStack)
    _RELATIVE_TOL[] === nothing || return max(_stack_ratio(a.η, b.η), _stack_ratio(a.Λ, b.Λ))
    return max(_stack_distance(later, a.η, b.η), _stack_distance(later, a.Λ, b.Λ))
end
function _stack_residual(later, a::_PointStack, b::_PointStack)
    d = _norms(a.x .- b.x)
    if _RELATIVE_TOL[] === nothing
        return _device_leaf(d) === nothing ? maximum(d; init = 0.0) : _defer!(later, d)
    end
    dh, sh = _host_values(d), _host_values(max.(_norms(a.x), _norms(b.x)))
    return maximum(i -> _ratio(dh[i], sh[i], _RELATIVE_TOL[]...), eachindex(dh); init = 0.0)
end
_norms(x) = sqrt.(sum(abs2, x; dims = 1))
_stack_distance(later, x, y) = _device_leaf(x) === nothing ? _maxabsdiff(x, y) : _defer!(later, x, y)
function _stack_ratio(x, y)                    # per message, each array at its own scale (`relative_residual`)
    rows = Tuple(1:(ndims(x) - 1))
    d = _host_values(vec(maximum(abs, x .- y; dims = rows)))
    s = _host_values(vec(max.(maximum(abs, x; dims = rows), maximum(abs, y; dims = rows))))
    return maximum(i -> _ratio(d[i], s[i], _RELATIVE_TOL[]...), eachindex(d); init = 0.0)
end

# --- Linear algebra on stacks: broadcasts over the last dimension, their number independent of its length ------

# A·B and Aᵀ·B, slice by slice
function _stack_mul(A, B)
    C = fill!(similar(A, size(A, 1), size(B, 2), size(A, 3)), false)
    for l in axes(A, 2)
        C .+= view(A, :, l:l, :) .* view(B, l:l, :, :)
    end
    return C
end
function _stack_tmul(A, B)
    C = fill!(similar(A, size(A, 2), size(B, 2), size(A, 3)), false)
    for l in axes(A, 1)
        C .+= reshape(A[l:l, :, :], size(A, 2), 1, :) .* view(B, l:l, :, :)
    end
    return C
end
# The lower Cholesky factors of symmetric matrices (the upper triangles hold rests); `nothing` if one is not positive definite.
function _stack_cholesky(S)
    L = copy(S)
    d, n = size(L, 1), size(L, 3)
    for j in 1:d
        col = L[j:d, j:j, :]
        col ./= sqrt.(max.(col[1:1, :, :], false))     # a pivot that is not positive gives NaN or Inf, found below
        view(L, j:d, j:j, :) .= col
        j == d && break
        low = col[2:end, :, :]
        view(L, (j + 1):d, (j + 1):d, :) .-= low .* reshape(low, 1, d - j, n)
    end
    pivots = view(reshape(L, d * d, n), 1:(d + 1):(d * d), :)
    return all(p -> isfinite(p) && p > 0, pivots) ? L : nothing
end
# X with L X = B
function _stack_solve(L, B)
    X = copy(B)
    for j in axes(L, 1)
        x = X[j:j, :, :] ./ view(L, j:j, j:j, :)
        view(X, j:j, :, :) .= x
        j == size(L, 1) || (view(X, (j + 1):size(X, 1), :, :) .-= view(L, (j + 1):size(L, 1), j:j, :) .* x)
    end
    return X
end
