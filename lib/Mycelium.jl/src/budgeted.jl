# ---------------------------------------------------------------------------
# Inference under a budget (I55): the methods that answer a query on a graph, with the cost, the
# memory and the error bound of each, and a choice among them.
#
# A bound is only what a theorem or an exact computation gives: the rounding of an exact method, or
# the bound for cut loops (V128, `Errors of Approximate Elimination`). The fixed point of a loopy
# schedule has none, however well it converged. With `certified = true` the answer has a bound
# below the requested error, or it is an `InferenceRefusal`.
#
# See `budgeted.md`.
# ---------------------------------------------------------------------------

const _BUDGET_METHODS = (:elimination, :tree_messages, :cluster, :cut_messages, :messages, :sampling)

"""
    InferenceBudget(; cost = Inf, memory = Inf, error = 1e-6, certified = false)

What [`budgeted_infer`](@ref) may spend and what it has to reach. `cost` is in operations (entries of
tables that are read, or multiplications of a dense solve), `memory` in bytes of the numbers that are
held at one time, and `error` is in total variation: the largest difference in the probability of any
event, for each queried variable by itself. With `certified = true` only an answer with a proved bound
of at most `error` is accepted.
"""
struct InferenceBudget
    cost::Float64
    memory::Float64
    error::Float64
    certified::Bool
    function InferenceBudget(cost::Real, memory::Real, error::Real, certified::Bool)
        all(x -> x >= 0, (cost, memory, error)) || throw(ArgumentError(
            "an InferenceBudget needs nonnegative numbers; got cost = $cost, memory = $memory, error = $error"))
        return new(cost, memory, error, certified)
    end
end
InferenceBudget(; cost::Real = Inf, memory::Real = Inf, error::Real = 1e-6, certified::Bool = false) =
    InferenceBudget(cost, memory, error, certified)

"""
    InferenceMethod

One row of [`inference_methods`](@ref): what a method would cost for this graph and query, and what it can certify.

| field | meaning |
|---|---|
| `method` | `:elimination`, `:tree_messages`, `:cluster`, `:cut_messages`, `:messages` or `:sampling` |
| `cost`, `memory` | the prediction, in the units of [`InferenceBudget`](@ref); `Inf` when it is not known |
| `error` | a bound on the error that is known before the method runs, `Inf` without one |
| `width` | the largest number of variables eliminated from one table, minus 1: an upper bound on the treewidth of the graph without the observed variables; `-1` for the other methods |
| `checks` | `PropertyCheck`s, read with [`property_status`](@ref) and the other queries |

The checks are `:applicable`, `:exact` (whether the method computes the marginals up to rounding) and
`:error_bound`: `:verified` when `error` holds, `:unknown` when a bound is computed only by running the
method, or when none is known (the reason says which), and `:inapplicable` when the method does not apply.
"""
struct InferenceMethod
    method::Symbol
    cost::Float64
    memory::Float64
    error::Float64
    width::Int
    checks::Vector{PropertyCheck}
end
LenticulumCore.property_checks(m::InferenceMethod) = m.checks

"""
    InferenceAnswer

The answer of [`budgeted_infer`](@ref): the `marginals` (a `NamedTuple` over the queried variables), the
`method` used, `error` (a proved bound on the error in total variation, or `Inf`), the predicted `cost` and the
`operations` counted in the run, the `checks` `:error_bound`, `:within_cost` and `:within_memory`, and the
`methods` that were considered. `all_verified(answer)` holds if and only if the bound was proved, is at
most the requested error, and the prediction was within the budget.
"""
struct InferenceAnswer{M<:NamedTuple}
    marginals::M
    method::Symbol
    error::Float64
    cost::Float64
    operations::Float64
    checks::Vector{PropertyCheck}
    methods::Vector{InferenceMethod}
end
LenticulumCore.property_checks(a::InferenceAnswer) = a.checks

"""
    InferenceRefusal

What [`budgeted_infer`](@ref) returns when no method can answer as requested. It has no marginals.

- `checks`: one `PropertyCheck` per method, named after it, with the reason why it was not used.
- `sufficient`: the methods that would answer with a larger budget. Their `cost` and `memory` are the
  budgets; the one with the smallest cost comes first, and none of them is at least as good as another in both.
- `possible`: the methods whose bound is known only after a run, which the budget did not allow. A
  budget of their `cost` and `memory` decides them, and may still end in a refusal.
- `methods`: all that were considered.
"""
struct InferenceRefusal
    budget::InferenceBudget
    checks::Vector{PropertyCheck}
    sufficient::Vector{InferenceMethod}
    possible::Vector{InferenceMethod}
    methods::Vector{InferenceMethod}
end
LenticulumCore.property_checks(r::InferenceRefusal) = r.checks

"""
    isrefused(r) -> Bool

Whether the result `r` of [`budgeted_infer`](@ref) is an [`InferenceRefusal`](@ref).
"""
isrefused(::InferenceAnswer) = false
isrefused(::InferenceRefusal) = true

function Base.show(io::IO, ::MIME"text/plain", m::InferenceMethod)
    print(io, "InferenceMethod :", m.method, ", cost ", m.cost, ", memory ", m.memory, ", error ", m.error)
    for c in m.checks
        println(io); _show_check_line(io, c)
    end
    return nothing
end
function Base.show(io::IO, ::MIME"text/plain", r::InferenceRefusal)
    print(io, "InferenceRefusal")
    for c in r.checks
        println(io); _show_check_line(io, c)
    end
    for m in r.sufficient
        print(io, "\n  would do: cost = ", m.cost, ", memory = ", m.memory, " (", m.method, ")")
    end
    for m in r.possible
        print(io, "\n  may do: cost = ", m.cost, ", memory = ", m.memory, " (", m.method, ")")
    end
    isempty(r.sufficient) && isempty(r.possible) && print(io, "\n  no budget would do for an error of ", r.budget.error)
    return nothing
end

# --- A discrete graph as tables ----------------------------------------------------

# The law of a discrete graph, with the observed variables substituted: table `f` holds the logarithms
# of a factor on the variables `scopes[f]` (the first varies fastest), which are not observed.
struct _LogTables
    card::Vector{Int}
    scopes::Vector{Vector{Int}}
    logs::Vector{Vector{Float64}}
end
_entries(card, scope) = prod(v -> Float64(card[v]), scope; init = 1.0)

# What the planner reads from the graph once. `tables` is `nothing` when the graph is not one of
# tables, and `why` says why; `observed` holds the state or the point of each observed variable.
struct _BudgetProblem
    query::Vector{Int}
    observed::Dict{Int,Any}
    tables::Union{Nothing,_LogTables}
    factor_ids::Vector{Int}                    # per table, its factor in the graph
    why::String
    unit::Float64                              # the unit roundoff of the coarsest table
    messages::Float64                          # operations of one sweep, `Inf` if unknown
end

# The joint state of a factor's switch channels at the states `x` of the graph's variables.
function _table_index(vars, card, x)
    i, stride = 1, 1
    for v in vars
        i += (x[v] - 1) * stride; stride *= card[v]
    end
    return i
end

# The logarithms of a discrete factor over its free variables, or why it has none.
function _log_table(g::FactorGraph, f::FactorNode, card, states, @nospecialize(ps))
    what = ":$(f.name) ($(nameof(typeof(f.factor))))"
    f.rule isa BeliefPropagation || return nothing, "$what is not a BeliefPropagation() node"
    has_form = which(cluster_form, Tuple{typeof(f.factor),Any}) !== which(cluster_form, Tuple{Any,Any})
    sw = has_form ? cluster_switch(f.factor) : nothing
    sw === nothing && return nothing, "$what is not a table over discrete variables"
    chans = sw isa Symbol ? (sw,) : sw
    vars = Int[]
    for ch in chans
        k = findfirst(ei -> g.edges[ei].channel === ch, g.edges_of_factor[f.id])
        k === nothing && return nothing, "channel :$ch of $what is not connected"
        push!(vars, g.edges[g.edges_of_factor[f.id][k]].variable)
    end
    length(vars) == length(g.edges_of_factor[f.id]) || return nothing, "$what has a continuous channel"
    length(vars) == 1 || all(ei -> g.edges[ei].direction isa Bidirectional, g.edges_of_factor[f.id]) ||
        return nothing, "$what has an edge that is not bidirectional"
    F = cluster_form(f.factor, _subtree(ps, f.params))
    size(F.C, 1) == 0 || return nothing, "$what has a continuous part"
    logw = Float64.(_primal.(LenticulumCore._host_values(F.logw)))
    Float64(length(logw)) == _entries(card, vars) ||
        return nothing, "$what has $(length(logw)) entries, its variables $(_entries(card, vars)) joint states"
    any(l -> isnan(l) || l == Inf, logw) && return nothing, "$what has an entry that is NaN or infinite"
    scope = unique(v for v in vars if states[v] == 0)
    x = copy(states)
    out = Vector{Float64}(undef, Int(_entries(card, scope)))
    for (i, I) in enumerate(CartesianIndices(Tuple(card[v] for v in scope)))
        for (j, v) in enumerate(scope)
            x[v] = I[j]
        end
        out[i] = logw[_table_index(vars, card, x)]
    end
    T = typeof(float(zero(typeof(_primal(zero(eltype(F.logw)))))))
    return (scope, out, max(eps(Float64), Float64(eps(T))) / 2), ""
end

function _observed(g::FactorGraph, @nospecialize(st))
    out = Dict{Int,Any}()
    for f in g.factors
        f.factor isa _Observation || continue
        b, _ = factor_message(f.factor, f.factor.channel, nothing, NamedTuple(), nothing, NamedTuple(), _subtree(st, f.params))
        for ei in g.edges_of_factor[f.id]
            v = g.edges[ei].variable
            haskey(out, v) && !isequal(out[v], b.value) && throw(ArgumentError(
                "budgeted inference: :$(g.variables[v].name) is observed twice, with different values"))
            out[v] = b.value
        end
    end
    return out
end

function _budget_problem(g::FactorGraph, query, @nospecialize(ps), @nospecialize(st))
    names = query isa Symbol ? (query,) : query
    ids = Int[]
    for q in names
        q isa Symbol && haskey(g.variable_index, q) || throw(ArgumentError("budgeted inference: no variable $(repr(q)) in the graph"))
        push!(ids, g.variable_index[q])
    end
    !isempty(ids) && allunique(ids) || throw(ArgumentError("budgeted inference: give each queried variable once, and at least one"))
    observed = _observed(g, st)
    no(why) = _BudgetProblem(ids, observed, nothing, Int[], why, eps(Float64) / 2, _sweep_cost(g))
    all(v -> v.space isa Integer && (v.space >= 1)::Bool, g.variables) || return no("a variable has no Int dimension")
    isempty(g.plates) || return no("the graph has plates")
    card = Int[v.space for v in g.variables]
    states = zeros(Int, length(card))
    for (v, x) in observed
        k = x isa AbstractArray ? (length(x) == 1 ? _only_entry(x) : nothing) : x
        k isa Integer && 1 <= k <= card[v] || return no("the observation of :$(g.variables[v].name) is not a state in 1:$(card[v])")
        states[v] = k
    end
    scopes, logs, fids, unit = Vector{Int}[], Vector{Float64}[], Int[], eps(Float64) / 2
    for f in g.factors
        f.factor isa _Observation && continue
        t, why = _log_table(g, f, card, states, ps)
        t === nothing && return no(why)
        push!(scopes, t[1]); push!(logs, t[2]); push!(fids, f.id); unit = max(unit, t[3])
    end
    return _BudgetProblem(ids, observed, _LogTables(card, scopes, logs), fids, "", unit, _sweep_cost(g))
end

# --- Predicted costs ------------------------------------------------------------------

# One operation is an entry of a large table read by `:elimination`, about 8 ns on the machine of
# `bench/budgeted_inference.jl`. The fixed costs in this unit, fitted to that script: of a message (its
# dispatch and allocations), of summing out one variable, and of one joint state in a cluster, per variable and factor.
const _MESSAGE_OVERHEAD = 500.0
const _STEP_OVERHEAD = 60.0
const _STATE_OVERHEAD = 18.0

# The discrete variables of the graph: those that some factor switches on.
function _discrete_variables(g::FactorGraph)
    out = falses(nvariables(g))
    for f in g.factors
        sw = cluster_switch(f.factor)
        sw === nothing && continue
        for ei in g.edges_of_factor[f.id]
            (sw isa Symbol ? g.edges[ei].channel === sw : g.edges[ei].channel in sw) && (out[g.edges[ei].variable] = true)
        end
    end
    return out
end

# One sweep over all messages. `Inf` with both discrete and continuous variables, whose messages are
# mixtures that can grow from step to step, and without Int dimensions.
function _sweep_cost(g::FactorGraph)
    all(v -> v.space isa Integer, g.variables) || return Inf
    discrete = _discrete_variables(g)
    any(discrete) && !all(discrete) && return Inf
    total = 0.0
    for es in g.edges_of_factor
        dims = [Float64(g.variables[g.edges[ei].variable].space) for ei in es]
        one = any(discrete) ? prod(dims; init = 1.0) * length(es) : sum(dims; init = 0.0)^3
        total += length(es) * (_MESSAGE_OVERHEAD + one)
    end
    for (v, es) in zip(g.variables, g.edges_of_variable)
        k = Float64(v.space)
        total += length(es) * (_MESSAGE_OVERHEAD + length(es) * (any(discrete) ? k : k^2))
    end
    return total
end
# The numbers in the messages of both directions.
_message_bytes(g::FactorGraph, discrete::Bool) =
    16 * sum(e -> (k = Float64(g.variables[e.variable].space); discrete ? k : k + k^2), g.edges; init = 0.0)

# An elimination that leaves the variable `keep`: always the variable whose table is smallest, and the
# first of those. `cost` counts the entries read, `peak` the largest number of entries held at one
# time. The graph without the kept variable eliminates it last, so `width` covers it.
function _elimination_order(card::Vector{Int}, scopes0::Vector{Vector{Int}}, keep::Int)
    scopes = copy(scopes0)
    at = [Int[] for _ in card]                       # per variable, its tables
    for (i, s) in enumerate(scopes), v in s
        push!(at[v], i)
    end
    left = [v for v in eachindex(card) if v != keep && !isempty(at[v])]
    joined(v) = union!([v], (scopes[i] for i in at[v])...)
    size = zeros(length(card))                       # of the table that summing out `v` needs
    for v in left
        size[v] = _entries(card, joined(v))
    end
    order = Int[]
    cost, width, ntables = 0.0, 0, length(scopes)
    held = sum(s -> _entries(card, s), scopes; init = 0.0)
    peak = held
    while !isempty(left)
        v = left[argmin(view(size, left))]
        S = joined(v)
        rest = S[2:end]
        cost += size[v] * (length(at[v]) + 1) + _STEP_OVERHEAD
        peak = max(peak, held + size[v] + _entries(card, rest))
        held += _entries(card, rest) - sum(i -> _entries(card, scopes[i]), at[v])
        width = max(width, length(rest))
        used = copy(at[v])
        ntables += 1 - length(used)
        push!(scopes, rest)
        for w in S
            filter!(i -> !(i in used), at[w])
            w == v || push!(at[w], length(scopes))
        end
        for w in rest
            w == keep || (size[w] = _entries(card, joined(w)))
        end
        filter!(!=(v), left); push!(order, v)
    end
    cost += card[keep] * (ntables + 1.0) + _STEP_OVERHEAD
    return order, cost, max(peak, held + card[keep]), width
end

function _elimination_cost(t::_LogTables, scopes, query)
    cost, peak, width = 0.0, 0.0, 0
    for q in query
        _, c, p, w = _elimination_order(t.card, scopes, q)
        cost += c; peak = max(peak, p); width = max(width, w)
    end
    return cost, 8 * peak, width
end

# --- Rounding -----------------------------------------------------------------------------

# The largest magnitude of a partial sum of logarithms, and a bound on the error of the computed
# marginals. Each logarithm is a sum of entries and of `log Σ exp` over at most `terms` numbers in total;
# if every entry of the last table is right up to E, the marginal is right up to tanh(E/2) ≤ E/2 on every
# event (`budgeted.md`, "Rounding"; the theorem for merged messages with factors close to 1).
_log_range(t::_LogTables) = sum(l -> maximum(x -> isfinite(x) ? abs(x) : 0.0, l; init = 0.0), t.logs; init = 0.0) +
    sum(k -> log(float(k)), t.card; init = 0.0)
_log_rounding(unit, range, terms) = 2unit * (1 + range) * terms
_elimination_terms(t::_LogTables) = length(t.scopes) + 8.0length(t.card) + sum(t.card; init = 0)
_message_terms(g::FactorGraph, t::_LogTables) =
    sum(s -> (length(s) + 1) * (_entries(t.card, s) + length(s) + 8), t.scopes; init = 0.0) +
    sum(es -> 8.0length(es) + 8, g.edges_of_variable; init = 0.0) + sum(t.card; init = 0)

# --- Cutting loops ----------------------------------------------------------------------------

_range(l) = maximum(l; init = -Inf) - minimum(l; init = Inf)

# The factors that are cut, with the sum of their ranges `D`: a forest of the factors with the largest
# ranges is kept. A table with a zero cannot be cut (`D[f] == Inf`), so it comes first.
function _cut(t::_LogTables, D::Vector{Float64})
    parent = collect(eachindex(t.card))
    function root(v)
        while parent[v] != v
            v = parent[v]
        end
        return v
    end
    cut = Int[]
    for f in sortperm(D; rev = true)
        r = [root(v) for v in t.scopes[f]]
        if allunique(r)
            for a in r
                parent[a] = r[1]
            end
        else
            push!(cut, f)
        end
    end
    return cut, sum(f -> D[f], cut; init = 0.0)
end
_table_ranges(t::_LogTables) = [length(s) < 2 ? 0.0 : _range(l) for (s, l) in zip(t.scopes, t.logs)]
# The tables after the cut: a cut one becomes one table per variable.
function _cut_scopes(t::_LogTables, cut)
    scopes = t.scopes[[f for f in eachindex(t.scopes) if !(f in cut)]]
    for f in cut, v in t.scopes[f]
        push!(scopes, [v])
    end
    return scopes
end

# --- The list of methods ---------------------------------------------------------------------

_check(property, status, method, reason; kw...) = PropertyCheck(property, status; method, reason, kw...)
_inapplicable(m::Symbol, why) = InferenceMethod(m, Inf, Inf, Inf, -1, PropertyCheck[
    _check(:applicable, :violated, :graph_audit, why; evidence = :graph_structure),
    _check(:exact, :inapplicable, :none, "the method does not apply"),
    _check(:error_bound, :inapplicable, :none, "the method does not apply")])
_applicable(why) = _check(:applicable, :verified, :graph_audit, why; evidence = :graph_structure)

const _NEEDS_RUN = "the bound is computed by running the method"
const _LOG_ROUNDING = "first-order bound on the accumulated rounding of the logarithms (budgeted.md, \"Rounding\")"

_exact_bound(err, why) = PropertyCheck[
    _check(:exact, :verified, :exact_computation, why; evidence = :graph_structure),
    _check(:error_bound, :verified, :rounding, "exact up to rounding"; tolerance = err, evidence = :tables, assumptions = _LOG_ROUNDING)]

function _plan_elimination(p::_BudgetProblem)
    t = p.tables
    t === nothing && return _inapplicable(:elimination, p.why)
    cost, memory, width = _elimination_cost(t, t.scopes, p.query)
    memory < 2.0^62 || return _inapplicable(:elimination, "the largest table has more entries than can be addressed")
    err = _log_rounding(p.unit, _log_range(t), _elimination_terms(t))
    return InferenceMethod(:elimination, cost, memory, err, width,
        [_applicable("every factor is a table over discrete variables"); _exact_bound(err, "variables are summed out of the product of the tables")])
end

function _plan_tree(g::FactorGraph, p::_BudgetProblem)
    istree(g) || return _inapplicable(:tree_messages, "the graph is not a tree")
    for f in g.factors
        f.rule isa BeliefPropagation && !message_uses_cavity(f.factor) && exact_messages(f.factor) ||
            return _inapplicable(:tree_messages, ":$(f.name) ($(nameof(typeof(f.factor)))) does not declare exact messages")
    end
    ok = _applicable("a tree whose factors declare exact messages")
    if p.tables === nothing
        memory = isfinite(p.messages) ? _message_bytes(g, false) : Inf
        return InferenceMethod(:tree_messages, p.messages, memory, Inf, -1, PropertyCheck[ok,
            _check(:exact, :unknown, :exact_messages_audit, "decided by the run: a collapsed mixture, or digits lost to rounding, are not exact"),
            _check(:error_bound, :unknown, :none, "the rounding of these messages is estimated by the run, not bounded")])
    end
    t = p.tables
    err = _log_rounding(p.unit, 2_log_range(t), _message_terms(g, t))
    memory = _message_bytes(g, true) + 8 * sum(length, t.logs; init = 0)
    return InferenceMethod(:tree_messages, p.messages, memory, err, -1, [ok; _exact_bound(err, "two sweeps over a tree of tables")])
end

# One cluster that holds every factor but the observations, or why there is none.
function _whole_cluster(g::FactorGraph)
    isempty(g.plates) || return nothing, "the graph has plates"
    fids = [f.id for f in g.factors if !(f.factor isa _Observation)]
    isempty(fids) && return nothing, "the graph has only observations"
    return try
        inside = Set(fids)
        _cluster_node(g, fids, inside, inside, false), ""
    catch e
        e isa ArgumentError || rethrow()
        nothing, e.msg
    end
end

function _plan_cluster(g::FactorGraph, p::_BudgetProblem, c, why, @nospecialize(ps))
    c === nothing && return _inapplicable(:cluster, why)
    seen(v) = haskey(p.observed, g.variable_index[v])
    all(v -> seen(v) || g.variables[g.variable_index[v]].name in c.variables, [g.variables[q].name for q in p.query]) ||
        return _inapplicable(:cluster, "a queried variable has no factor")
    free = [v for v in c.discrete if !seen(v)]
    A = prod(v -> Float64(c.dims[v]), free; init = 1.0)
    A <= 2^16 || return _inapplicable(:cluster, "$A joint discrete states; a cluster enumerates at most 2^16")
    forms = [cluster_form(f, _subtree(ps, c.keys[i])) for (i, f) in enumerate(c.factors)]
    n = Float64(sum(v -> seen(v) ? 0 : c.dims[v], c.continuous; init = 0))
    rows = Float64(sum(F -> size(F.C, 1), forms; init = 0))
    classes = any(_varies, forms) ? A : 1.0
    nd, nf = length(c.discrete), length(forms)
    cost = _STATE_OVERHEAD * A * (nd + nf + length(p.query)) + classes * (2n^3 + rows * n^2) + A * (4n^2 + 2rows * n)
    memory = 8 * (classes * 4n^2 + A * (3n + nf + 4)) + A * (16nd + 96)
    ok = _applicable("every factor has a cluster form")
    if n == 0 && p.tables !== nothing
        err = _log_rounding(p.unit, _log_range(p.tables), nf + 8.0 + 3A)
        return InferenceMethod(:cluster, cost, memory, err, -1, [ok; _exact_bound(err, "the joint states are enumerated")])
    end
    return InferenceMethod(:cluster, cost, memory, Inf, -1, PropertyCheck[ok,
        _check(:exact, :verified, :exact_computation, "the joint Gaussian of every joint discrete state is solved"; evidence = :graph_structure),
        _check(:error_bound, :unknown, :none, "$_NEEDS_RUN: it depends on the conditioning of the joint precision")])
end

function _plan_cut(g::FactorGraph, p::_BudgetProblem, sweeps::Int)
    t = p.tables
    t === nothing && return _inapplicable(:cut_messages, p.why)
    D = _table_ranges(t)
    cut, ΣD = _cut(t, D)
    isempty(cut) && return _inapplicable(:cut_messages, "without the observed variables the graph has no loop")
    isfinite(ΣD) || return _inapplicable(:cut_messages, "a factor that has to be cut has an entry of probability zero")
    cost, memory, _ = _elimination_cost(t, _cut_scopes(t, cut), p.query)
    err = tanh(ΣD / 4) + _log_rounding(p.unit, 3_log_range(t), _elimination_terms(t) + sum(length, t.scopes; init = 0))
    return InferenceMethod(:cut_messages, cost + sweeps * p.messages + 2sum(length, t.logs; init = 0), memory + _message_bytes(g, true), err, -1, PropertyCheck[
        _applicable("$(length(cut)) positive factors are cut, and the others form a forest"),
        _check(:exact, :violated, :cut_loops, "the cut factors are replaced by messages"; evidence = :graph_structure),
        _check(:error_bound, :verified, :cut_bound, "from the ranges of the cut factors; the messages can only lower it";
               tolerance = err, evidence = :tables, assumptions = "Errors of Approximate Elimination, theorem for cut loops, part 1; $_LOG_ROUNDING")])
end

const _NO_CERTIFICATE = "that a schedule converges says nothing about the error of its marginals"

function _plan_messages(g::FactorGraph, p::_BudgetProblem, sweeps::Int)
    memory = isfinite(p.messages) ? _message_bytes(g, p.tables !== nothing) : Inf
    ok = p.tables === nothing ?
        _check(:applicable, :unknown, :none, "whether flooding runs on these factors is not checked ($(p.why))") :
        _applicable("every factor is a table over discrete variables")
    return InferenceMethod(:messages, sweeps * p.messages, memory, Inf, -1, PropertyCheck[ok,
        _check(:exact, :unknown, :none, _NO_CERTIFICATE), _check(:error_bound, :unknown, :none, _NO_CERTIFICATE)])
end

function _plan_sampling(g::FactorGraph, p::_BudgetProblem, samples::Int)
    t = p.tables
    t === nothing && return _inapplicable(:sampling, p.why)
    all(l -> all(isfinite, l), t.logs) || return _inapplicable(:sampling, "a probability of zero can keep the Gibbs sampler from reaching every state")
    free = nvariables(g) - length(p.observed)
    free > 0 || return _inapplicable(:sampling, "every variable is observed")
    # with all but one variable pinned the messages settle in two sweeps, and a third finds that out
    return InferenceMethod(:sampling, 3.0 * p.messages * free * samples, _message_bytes(g, true), Inf, -1, PropertyCheck[
        _applicable("positive tables: every state can be reached"),
        _check(:exact, :violated, :none, "an average over samples"),
        _check(:error_bound, :unknown, :none, "no bound on the mixing time of the Gibbs sampler is known")])
end

function _inference_methods(g, p, c, why, @nospecialize(ps), sweeps, samples)
    return InferenceMethod[_plan_elimination(p), _plan_tree(g, p), _plan_cluster(g, p, c, why, ps),
        _plan_cut(g, p, sweeps), _plan_messages(g, p, sweeps), _plan_sampling(g, p, samples)]
end

"""
    inference_methods(g, query, ps, st; sweeps = 50, samples = 1000) -> Vector{InferenceMethod}

The methods for the marginals of the variables `query` (a name or several) of `g`, one
[`InferenceMethod`](@ref) each, in this order. None of them is run.

| method | what it does | the bound it certifies |
|---|---|---|
| `:elimination` | sums out the variables of a discrete graph, always the one with the smallest table next | rounding |
| `:tree_messages` | [`tree_schedule`](@ref) on a tree whose factors declare [`exact_messages`](@ref) | rounding, for tables only |
| `:cluster` | one [`cluster`](@ref) of all factors: enumerates the discrete states and solves the Gaussian of each | rounding; with continuous variables from the conditioning, found in the run |
| `:cut_messages` | floods, replaces factors on the loops by their messages, and eliminates in the forest that is left | the theorem for cut loops, before the run from the tables and after it from the messages |
| `:messages` | floods, and reads the beliefs | none |
| `:sampling` | a [`GibbsSampler`](@ref) over all variables of a discrete graph | none |

`sweeps` bounds the sweeps of flooding, `samples` is the number of Gibbs sweeps.
"""
function inference_methods(g::FactorGraph, query, ps, st; sweeps::Int = 50, samples::Int = 1000)
    _check_counts(sweeps, samples)
    c, why = _whole_cluster(g)
    return _inference_methods(g, _budget_problem(g, query, ps, st), c, why, ps, sweeps, samples)
end
_check_counts(sweeps, samples) = sweeps >= 1 && samples >= 1 ||
    throw(ArgumentError("sweeps and samples must be at least 1; got $sweeps and $samples"))

# --- Running them -------------------------------------------------------------------------------

# Adds the table `l` on `scope` to `w` on `S` (which contains `scope`).
function _add_table!(w::Vector{Float64}, card::Vector{Int}, S::Vector{Int}, scope::Vector{Int}, l::Vector{Float64})
    strides = zeros(Int, length(S))
    s = 1
    for v in scope
        strides[findfirst(==(v), S)::Int] = s; s *= card[v]
    end
    x = ones(Int, length(S))
    k = 1
    for i in eachindex(w)
        w[i] += l[k]
        for j in eachindex(S)
            if x[j] < card[S[j]]
                x[j] += 1; k += strides[j]
                break
            end
            k -= (x[j] - 1) * strides[j]; x[j] = 1
        end
    end
    return length(w)
end

# The logarithms of the unnormalised marginal of `keep`, and the entries read.
function _eliminate(card::Vector{Int}, scopes0::Vector{Vector{Int}}, logs0::Vector{Vector{Float64}}, keep::Int)
    scopes, logs = copy(scopes0), copy(logs0)
    ops = 0.0
    for v in first(_elimination_order(card, scopes0, keep))
        used = findall(s -> v in s, scopes)
        S = [v]
        for f in used
            union!(S, scopes[f])
        end
        w = zeros(prod(card[S]))
        for f in used
            ops += _add_table!(w, card, S, scopes[f], logs[f])
        end
        K = card[v]
        out = [_lse(view(w, (i - 1) * K + 1:i * K)) for i in 1:length(w) ÷ K]
        ops += length(w) + _STEP_OVERHEAD
        deleteat!(scopes, used); deleteat!(logs, used)
        push!(scopes, S[2:end]); push!(logs, out)
    end
    last = zeros(card[keep])
    for (s, l) in zip(scopes, logs)
        ops += _add_table!(last, card, [keep], s, l)
    end
    return last, ops + length(last) + _STEP_OVERHEAD
end
function _normalised(w)
    z = _lse(w)
    z == -Inf && throw(ArgumentError("budgeted inference: every joint state has zero probability"))
    return LenticulumCore.CategoricalBelief(Val(:log), w .- z, nothing)
end

# Per query the marginal and the operations; an observed variable is its point.
function _by_elimination(p::_BudgetProblem, scopes, logs)
    out, ops = Any[], 0.0
    card = (p.tables::_LogTables).card
    for q in p.query
        w, n = _eliminate(card, scopes, logs, q)
        b = _normalised(w)
        push!(out, haskey(p.observed, q) ? LenticulumCore.DiracBelief(p.observed[q]) : b); ops += n
    end
    return out, ops
end

# Each runner returns the marginals, a bound on their error (`Inf` without one), the operations and the
# check of the bound.
function _run_elimination(p, plan)
    t = p.tables::_LogTables
    out, ops = _by_elimination(p, t.scopes, t.logs)
    return out, plan.error, ops, property_check(plan, :error_bound)
end

function _run_tree(g, p, plan, @nospecialize(ps), @nospecialize(st))
    m, report, _, _ = infer!(g, tree_schedule(g), ps, st)
    out = Any[m[g.variables[q].name] for q in p.query]
    # On tables the plan has checked that the tree is exact, and has a bound on the rounding; what the run adds
    # is that the sweep was the fixed point. `report.exact` is an estimate of the rounding, which does not read observed states.
    ok = p.tables === nothing ? report.exact : property_status(report, :fixed_point) === :verified
    ok && return out, plan.error, p.messages, property_check(plan, :error_bound)
    return out, Inf, p.messages, _check(:error_bound, :unknown, :none, report.reason)
end

function _run_messages(g, p, @nospecialize(ps), @nospecialize(st), sweeps)
    m, report, _, _ = infer!(g, flooding_schedule(g), ps, st; maxsweeps = sweeps)
    out = Any[m[g.variables[q].name] for q in p.query]
    return out, Inf, report.sweeps * p.messages, _check(:error_bound, :unknown, :none, _NO_CERTIFICATE)
end

# The logarithms of the message of table `i` to each variable of its scope, as they are after flooding;
# zeros, which are as valid, where a message is not a positive table.
function _cut_messages(g::FactorGraph, s::MessageStore, p::_BudgetProblem, i::Int)
    t = p.tables
    out = [zeros(t.card[v]) for v in t.scopes[i]]
    for ei in g.edges_of_factor[p.factor_ids[i]]
        j = findfirst(==(g.edges[ei].variable), t.scopes[i])
        b = _belief(s.to_variable, ei)
        j !== nothing && b isa LenticulumCore.CategoricalBelief && length(b.logp) == length(out[j]) && (out[j] .+= Float64.(_primal.(b.logp)))
    end
    return all(u -> all(isfinite, u), out) ? out : [zeros(t.card[v]) for v in t.scopes[i]]
end

function _run_cut(g, p, plan, @nospecialize(ps), @nospecialize(st), sweeps)
    t = p.tables::_LogTables
    _, report, _, s = infer!(g, flooding_schedule(g), ps, st; maxsweeps = sweeps)
    D0 = _table_ranges(t)
    D = copy(D0)
    us = [[zeros(t.card[v]) for v in scope] for scope in t.scopes]
    for (f, scope) in enumerate(t.scopes)
        length(scope) >= 2 && isfinite(D0[f]) || continue
        u = _cut_messages(g, s, p, f)
        R = copy(t.logs[f])
        for (v, uv) in zip(scope, u)
            _add_table!(R, t.card, scope, [v], -uv)
        end
        _range(R) < D0[f] && ((D[f], us[f]) = (_range(R), u))
    end
    cuts = (_cut(t, D), (first(_cut(t, D0)), 0.0))
    total(cut) = sum(f -> D[f], cut; init = 0.0)
    cut = total(first(cuts[1])) <= total(first(cuts[2])) ? first(cuts[1]) : first(cuts[2])
    logs = t.logs[[f for f in eachindex(t.logs) if !(f in cut)]]
    for f in cut
        append!(logs, us[f])
    end
    rounding = _log_rounding(p.unit, 3_log_range(t), _elimination_terms(t) + sum(length, t.scopes; init = 0))
    err = tanh(total(cut) / 4) + rounding
    out, ops = _by_elimination(p, _cut_scopes(t, cut), logs)
    check = _check(:error_bound, :verified, :cut_bound, "$(length(cut)) factors cut with the messages of $(report.sweeps) sweeps";
        tolerance = err, evidence = :messages, assumptions = property_check(plan, :error_bound).assumptions)
    return out, err, ops + report.sweeps * p.messages + 2sum(length, t.logs; init = 0), check
end

# The error of solving with the precisions of the joint, in total variation: a hand argument from the
# backward error of Cholesky (`budgeted.md`, "Conditioning"). `Inf` when it says nothing.
function _solve_error(jt::_ClusterJoint, chol, b::FrozenClusterBelief, nf::Int)
    T = eltype(jt.H)
    T <: AbstractFloat || return Inf, 0.0
    u, n = Float64(eps(T)) / 2, size(jt.H, 1)
    n == 0 && return Inf, 0.0
    γ = (3n + 1) * u / (1 - (3n + 1) * u)
    worst, ε, logdets = Inf, zeros(length(jt.J)), zeros(length(jt.J))
    for κ in eachindex(jt.J)
        C = chol[(:CJ, κ)]
        C isa _Flat && return Inf, 0.0
        J = Float64.(Matrix(jt.J[κ]))
        d = sqrt.(LinearAlgebra.diag(J))
        λ = minimum(LinearAlgebra.eigvals(LinearAlgebra.Symmetric(J ./ (d .* d')))) - 4n^2 * eps(Float64)
        λ > 0 || return Inf, 0.0
        worst = min(worst, λ)
        ε[κ] = 4n * γ / (1 - γ) / λ                     # 4: the solve, and the inverse that is reported
        ε[κ] < 0.5 || return Inf, worst
        logdets[κ] = abs(Float64(_psd_logdet(C)))
    end
    weight, inside = 0.0, 0.0
    for (a, κ) in enumerate(jt.class)
        q = max(0.0, Float64(sum(jt.H[:, a] .* b.M[:, a])))
        r = ε[κ] / (1 - ε[κ])
        weight = max(weight, r * (q / 2 + n) + 8u * (nf + n + 4) * (1 + abs(Float64(jt.c[a])) + q + logdets[κ]))
        inside += Float64(b.q[a]) * r * sqrt(n + q) / 2
    end
    length(jt.class) == 1 && (weight = 0.0)
    return weight + length(jt.class) * 3u + inside, worst
end

function _run_cluster(g, p, c::ClusterFactor, plan, @nospecialize(ps))
    names = Tuple(v for v in c.boundary if haskey(p.observed, g.variable_index[v]))
    msgs = NamedTuple{names}(Tuple(LenticulumCore.DiracBelief(p.observed[g.variable_index[v]]) for v in names))
    ks = Tuple(_unique_keys(c))
    jt = _cluster_joint(c, msgs, NamedTuple{ks}(Tuple(_subtree(ps, k) for k in ks)), nothing)
    chol = Dict{Any,Any}()
    b = _joint_belief(jt, chol)
    out = Any[haskey(p.observed, q) ? LenticulumCore.DiracBelief(p.observed[q]) : _joint_marginal(c, jt, chol, b, g.variables[q].name) for q in p.query]
    isfinite(plan.error) && return out, plan.error, plan.cost, property_check(plan, :error_bound)
    err, λ = _solve_error(jt, chol, b, length(c.factors))
    check = isfinite(err) ?
        _check(:error_bound, :verified, :conditioning, "smallest eigenvalue $λ of the joint precision scaled to diagonal 1"; tolerance = err, evidence = :joint_precision,
               assumptions = "the joint precision and the linear terms are taken as they were computed; backward error of Cholesky (budgeted.md, \"Conditioning\")") :
        _check(:error_bound, :unknown, :conditioning, "the joint precision is singular, or too badly conditioned for a bound"; evidence = :joint_precision)
    return out, err, plan.cost, check
end

function _run_sampling(g, p, plan, @nospecialize(ps), @nospecialize(st), samples, rng)
    free = [v.name for v in g.variables if !haskey(p.observed, v.id)]
    sampler = GibbsSampler(g, free; schedule = flooding_schedule(g))
    state, st = gibbs_init(sampler, ps, st; rng)
    counts = [zeros(Int, g.variables[q].space) for q in p.query]
    burn = samples ÷ 10
    for i in 1:samples
        st = gibbs_sweep!(state, sampler, ps, st; rng)
        i > burn || continue
        for (q, n) in zip(p.query, counts)
            haskey(p.observed, q) || (n[state.store.pins[q]] += 1)
        end
    end
    out = Any[haskey(p.observed, q) ? LenticulumCore.DiracBelief(p.observed[q]) : LenticulumCore.CategoricalBelief(n ./ sum(n)) for (q, n) in zip(p.query, counts)]
    return out, Inf, plan.cost, property_check(plan, :error_bound)
end

# --- The choice ------------------------------------------------------------------------------------

_usable(m::InferenceMethod) = property_status(m, :applicable) !== :violated
_fits(m::InferenceMethod, b::InferenceBudget) = m.cost <= b.cost && m.memory <= b.memory
# Whether running the method can lead to a bound below the one known before. At most one method of a
# graph can: cut loops need a graph of tables, and a cluster's bound comes from its run only without one.
_bound_by_run(m::InferenceMethod, tables::Bool) = m.method === (tables ? :cut_messages : :cluster)

# Those that no other beats in cost and memory, the cheapest first.
function _smallest_budgets(ms::Vector{InferenceMethod})
    out = InferenceMethod[]
    for m in sort(ms; by = m -> (m.cost, m.memory))
        all(k -> m.memory < k.memory, out) && push!(out, m)
    end
    return out
end

_budget_checks(m::InferenceMethod, b::InferenceBudget) = PropertyCheck[
    _check(:within_cost, m.cost <= b.cost ? :verified : :violated, :prediction, "predicted $(m.cost) operations"; tolerance = b.cost, evidence = :graph_structure),
    _check(:within_memory, m.memory <= b.memory ? :verified : :violated, :prediction, "predicted $(m.memory) bytes"; tolerance = b.memory, evidence = :graph_structure)]

# Why a method was not used.
function _refusal_check(m::InferenceMethod, b::InferenceBudget, ran::Dict{Symbol,Float64})
    app = property_check(m, :applicable)
    app.status === :violated && return _check(m.method, :inapplicable, app.method, app.reason; evidence = app.evidence)
    haskey(ran, m.method) && return _check(m.method, :violated, :run, "it ran, and its bound $(ran[m.method]) is above the requested error"; tolerance = b.error, evidence = :run)
    bound = property_check(m, :error_bound)
    _fits(m, b) || return _check(m.method, :violated, :prediction, "it needs $(m.cost) operations and $(m.memory) bytes"; evidence = :graph_structure)
    bound.status === :verified && return _check(m.method, :violated, bound.method, "its bound $(m.error) is above the requested error"; tolerance = b.error, evidence = bound.evidence)
    return _check(m.method, :unknown, bound.method, bound.reason; evidence = bound.evidence)
end

# A method that ran and failed is not named again.
function _refuse(budget, ms, sufficient, possible, ran::Dict{Symbol,Float64}, all_)
    would = InferenceMethod[m for m in sufficient if !haskey(ran, m.method)]
    return InferenceRefusal(budget, [_refusal_check(m, budget, ran) for m in ms], _smallest_budgets(would), possible, all_)
end

"""
    budgeted_infer(g, query, ps, st, budget::InferenceBudget = InferenceBudget();
                   methods = nothing, sweeps = 50, samples = 1000, rng) -> InferenceAnswer or InferenceRefusal

The marginals of the variables `query` by one of the [`inference_methods`](@ref), within `budget`.

1. If methods have a proved bound of at most `budget.error` before they run and fit into the budget, the cheapest of them runs.
2. Otherwise, with `certified = true`, a method whose bound is found by running it (`:cut_messages` on tables, `:cluster` with
   continuous variables) is tried if it fits, and its answer accepted if the bound is at most `budget.error`. If not,
   the result is an [`InferenceRefusal`](@ref), which names the smallest budgets that would do.
3. With `certified = false` the first method that fits runs, in the order `:elimination`, `:tree_messages`, `:cluster`,
   `:cut_messages`, `:messages`, `:sampling`, and `property_status(answer, :error_bound)` says whether the requested error is certified.
   Without one that fits the result is a refusal too.

Whether the budget suffices is decided by the predicted cost and memory, not measured during the run.
`methods` restricts the choice to the names given. The bounds are for each variable by itself, not for the joint law of several.
"""
function budgeted_infer(g::FactorGraph, query, ps, st, budget::InferenceBudget = InferenceBudget(); methods = nothing,
                        sweeps::Int = 50, samples::Int = 1000, rng::AbstractRNG = Random.default_rng())
    _check_counts(sweeps, samples)
    allowed = methods === nothing ? collect(_BUDGET_METHODS) : methods isa Symbol ? [methods] : collect(Symbol, methods)
    issubset(allowed, _BUDGET_METHODS) || throw(ArgumentError("budgeted_infer: methods are $(_BUDGET_METHODS); got $allowed"))
    p = _budget_problem(g, query, ps, st)
    c, why = _whole_cluster(g)
    all_ = _inference_methods(g, p, c, why, ps, sweeps, samples)
    ms = InferenceMethod[m for m in all_ if m.method in allowed]
    function run(m::InferenceMethod)
        m.method === :elimination && return _run_elimination(p, m)
        m.method === :tree_messages && return _run_tree(g, p, m, ps, st)
        m.method === :cluster && c !== nothing && return _run_cluster(g, p, c, m, ps)
        m.method === :cut_messages && return _run_cut(g, p, m, ps, st, sweeps)
        m.method === :messages && return _run_messages(g, p, ps, st, sweeps)
        return _run_sampling(g, p, m, ps, st, samples, rng)
    end
    function answer(m::InferenceMethod, (out, err, ops, check))
        ok = err <= budget.error
        reason = check.status === :verified ? "the error is at most $err ($(check.reason))" : check.reason
        bound = PropertyCheck(:error_bound, ok ? :verified : :unknown, check.method, budget.error, check.evidence, check.assumptions, reason)
        names = Tuple(g.variables[q].name for q in p.query)
        return InferenceAnswer(NamedTuple{names}(Tuple(out)), m.method, err, m.cost, Float64(ops), [bound; _budget_checks(m, budget)], all_)
    end
    good = InferenceMethod[m for m in ms if _usable(m) && m.error <= budget.error && isfinite(m.cost)]
    fitting = _smallest_budgets(InferenceMethod[m for m in good if _fits(m, budget)])
    ran = Dict{Symbol,Float64}()
    if !isempty(fitting)
        m = first(fitting)
        r = run(m)
        r[2] <= budget.error || !budget.certified || return _refuse(budget, ms, good, InferenceMethod[], Dict(m.method => r[2]), all_)
        return answer(m, r)
    end
    later = InferenceMethod[m for m in ms if _usable(m) && !(m in good) && _bound_by_run(m, p.tables !== nothing)]
    if budget.certified
        for m in later
            _fits(m, budget) || continue
            r = run(m)
            r[2] <= budget.error && return answer(m, r)
            ran[m.method] = r[2]
        end
    else
        for m in ms
            _usable(m) && _fits(m, budget) && return answer(m, run(m))
        end
    end
    possible = budget.certified ? InferenceMethod[m for m in later if !haskey(ran, m.method)] : InferenceMethod[]
    sufficient = budget.certified ? good : InferenceMethod[m for m in ms if _usable(m) && isfinite(m.cost)]
    return _refuse(budget, ms, sufficient, possible, ran, all_)
end
