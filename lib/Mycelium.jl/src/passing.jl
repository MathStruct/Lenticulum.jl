# ---------------------------------------------------------------------------
# Executing a schedule.
#
# The one identity worth remembering:
#
#     a factor -> variable message IS an inversion c'_π
#
# The polarity is determined by which channel is the target; the prior π is the excluded
# marginal at the target variable; the observation y is the pooled incoming messages.
#
# See `passing.md` and `Messages are Inversions.md`.
# ---------------------------------------------------------------------------

"""
    factor_message(factor, target::Symbol, polarity, inputs::NamedTuple, prior, ps, st)
        -> (belief, st)

Compute the outgoing belief on channel `target`.

The generic implementation is `assemble(factor, polarity, ps, st)` followed by
`invert(lens, prior, inputs, ps, st)` — i.e. the composite of `LenticulumCore`'s two
interface functions. Structural factors (`DataFactor`, `LossFactor`, …) implement this
directly instead, because for them the "lens" is trivial and building one would be
ceremony.

`inputs` is a `NamedTuple` of the incoming beliefs keyed by channel, and `prior` is the
excluded marginal at the target variable — the ``\\pi`` of ``c'_\\pi``.
"""
function factor_message(factor, target::Symbol, polarity, inputs, prior, ps, st)
    lens, st = LenticulumCore.assemble(factor, polarity, ps, st)
    return LenticulumCore.likelihood_message(lens, prior, inputs, ps, st)
end

"""
    factor_messages(factors, target, polarity, inputs, priors, ps, st) -> (beliefs, st)

The factor → variable messages to channel `target` of several tied replicas at once: `factors[i]`
is replica `i`'s factor (all of one type, with shared parameters `ps`; their other fields, such
as data, may differ), and `inputs[i]` and `priors[i]` are what [`factor_message`](@ref) receives
for it. `beliefs[i]` must be what `factor_message` returns. A plate sweep
([`PlateSchedule`](@ref)) calls this for a group of tied replicas. The default calls
`factor_message` for each in turn, threading `st`; a factor type overrides it (dispatching on
the element type of `factors`) to share the work that depends only on the parameters.
"""
function factor_messages(factors::AbstractVector, target, polarity, inputs::AbstractVector, priors::AbstractVector, ps, st)
    beliefs = Vector{Any}(undef, length(inputs))
    for i in eachindex(factors, inputs, priors)
        beliefs[i], st = factor_message(factors[i], target, polarity, inputs[i], priors[i], ps, st)
    end
    return beliefs, st
end

# Block inputs (a plate sweep on message blocks, `blocks.jl`): `inputs` is a NamedTuple of
# `BeliefBlock`s and the result one block. The default takes each replica's column and calls the
# method above, so a factor type opts in to block arithmetic by adding a method of this form.
function factor_messages(factors::AbstractVector, target, polarity, inputs::NamedTuple, priors::AbstractVector, ps, st)
    cols = [NamedTuple{keys(inputs)}(map(b -> replica(b, i), values(inputs))) for i in eachindex(factors)]
    beliefs, st = factor_messages(factors, target, polarity, cols, priors, ps, st)
    return belief_block(beliefs), st
end

# The factor -> variable message of a cavity-reading node under its rule (`passing.md`). An
# expectation-propagation node returns `nothing` for an update it skips.
_rule_message(::AbstractMessageRule, factor, target, pol, inputs, prior, ps, st) =
    factor_message(factor, target, pol, inputs, prior, ps, st)

function _rule_message(::ExpectationPropagationRule, factor, target, pol, inputs, prior, ps, st)
    any(_indefinite, values(inputs)) && return nothing, st
    m, st = factor_message(factor, target, pol, inputs, prior, ps, st)
    return ep_message(m, prior), st
end

function _rule_message(r::MixtureReduction, factor, target, pol, inputs, prior, ps, st)
    m, st = any(b -> b isa LenticulumCore.MixtureBelief, values(inputs)) ?
        mixture_message(factor, target, pol, inputs, prior, ps, st) :
        factor_message(factor, target, pol, inputs, prior, ps, st)
    return reduce_message(m, r.maxcomponents), st
end

# A cavity with a negative direction, which an expectation-propagation site can leave behind;
# a factor cannot take it as an input. `gaussian.jl` has the Gaussian method.
_indefinite(b) = false

"""
    ep_message(message, cavity) -> belief or nothing

The [`ExpectationPropagationRule`](@ref) message from the belief-propagation `message` to a target
whose cavity (excluded marginal) is `cavity`. A message that is not a `MixtureBelief` is in its
family and is returned as it is. A mixture is multiplied by the cavity (the tilted belief),
projected ([`ep_project`](@ref)) and divided by the cavity ([`ep_divide`](@ref)); an
uninformative cavity leaves the mixture itself as the tilted belief, and a point cavity (a
pinned variable) makes the message irrelevant, so it is returned unchanged. Returns `nothing`
when the update cannot be made: a Gaussian cavity that is not proper, or a tilted belief that
[`ep_project`](@ref) cannot normalise.
"""
ep_message(m, cavity) = m
function ep_message(m::LenticulumCore.MixtureBelief, cavity)
    cavity isa LenticulumCore.DiracBelief && return m
    if LenticulumCore.isuninformative(cavity)
        tilted = m
    else
        cavity isa GaussianBelief && !LenticulumCore.isproper(cavity) && return nothing
        tilted = combine(cavity, m)
    end
    p = ep_project(tilted)
    p === nothing && return nothing
    return ep_divide(p, cavity)
end

"""
    ep_project(tilted) -> belief or nothing

The projection step of expectation propagation: the member of the target's family closest to
`tilted` in ``\\mathrm{KL}(\\text{tilted} \\,\\|\\, q)``, i.e. the one with the same moments. Mycelium
implements it for a mixture of Gaussians (the total mean and covariance), returning `nothing`
when a component is not proper, and for a Gaussian (itself). A belief type opts in by adding a
method.
"""
ep_project(b::GaussianBelief) = b
ep_project(b) = throw(ArgumentError(
    "no expectation-propagation projection for $(typeof(b)): implement `Mycelium.ep_project` for it"))

"""
    ep_divide(p, cavity) -> belief

``p / \\pi``: the site that, combined with the cavity, gives `p`. Gaussians subtract canonical
parameters; the result may be improper, even indefinite, and is declared improper unless its
precision is positive definite. Dividing by an uninformative belief returns `p`.
"""
function ep_divide(p, cavity)
    LenticulumCore.isuninformative(cavity) && return p
    throw(ArgumentError("no expectation-propagation division of $(typeof(p)) by $(typeof(cavity))"))
end

"""
    mixture_message(factor, target::Symbol, polarity, inputs::NamedTuple, prior, ps, st) -> (belief, st)

The factor → variable message when some `inputs` are `MixtureBelief`s, computed exactly: each
mixture input is expanded into its components, the message of every combination of components
is weighted by the components' weights and by the evidence the combination gives, and the result
is one mixture. [`factor_message`](@ref) collapses such inputs to their moments instead.
[`MixtureReduction`](@ref) nodes call it. No generic implementation, since the evidence needs the
factor's form; Lenticulum implements it for `LinearConstraintFactor` and
`SwitchingConstraintFactor`.
"""
function mixture_message(factor, target, polarity, inputs, prior, ps, st)
    throw(ArgumentError(
        "$(nameof(typeof(factor))) has no `Mycelium.mixture_message`, so a MixtureReduction() node cannot take \
         its mixture inputs exactly; implement it, or use BeliefPropagation(), which collapses them"))
end

"""
    reduce_message(belief, maxcomponents) -> belief

A message reduced to at most `maxcomponents` mixture components, for [`MixtureReduction`](@ref) nodes. A
belief that is not a mixture, or has few enough components, is returned unchanged; a reduction
to one component returns the component. Mixtures of Gaussians are reduced by Runnalls' merge
([`reduce_mixture`](@ref), `gaussian.jl`); anything else is refused.
"""
reduce_message(b, maxcomponents::Integer) = b
function reduce_message(m::LenticulumCore.MixtureBelief, maxcomponents::Integer)
    length(m.components) <= maxcomponents && return m
    throw(ArgumentError(
        "no mixture reduction for $(typeof(m)): implement `Mycelium.reduce_message` for it"))
end

"""
    mean_field_message(factor, target::Symbol, polarity, beliefs::NamedTuple, ps, st)
        -> (belief, st)

The outgoing message of a [`MeanField`](@ref) node on channel `target`:
``\\exp \\mathbb E_{\\prod_{i \\ne t} q_i}[\\log f(x)]`` as a function of ``x_t``, where `beliefs` holds the
current marginals ``q_i`` of the other channels' variables (not their cavity messages).

There is no generic implementation, because the expectation needs the factor's form; factors
opt in by adding a method. Lenticulum implements it for `LinearConstraintFactor` and
`SwitchingConstraintFactor`.
"""
function mean_field_message(factor, target, polarity, beliefs, ps, st)
    throw(ArgumentError(
        "$(nameof(typeof(factor))) has no mean-field message: implement `Mycelium.mean_field_message` \
         for it, or leave its node on BeliefPropagation()"))
end

"""
    mean_field_energy(factor, marginals::NamedTuple, ps, st) -> (𝐅, st)

A [`MeanField`](@ref) node's term in the graph free energy: the average energy
``\\mathbb E_{\\prod_i q_i}[-\\log f]`` under the product of its variables' current marginals
`marginals` (keyed by channel), graded like [`local_free_energy`](@ref), with **no entropy of its
own** (Riegler et al. 2013, eq. 17; the variables' entropies are counted at the variables,
[`counting_number`](@ref)). Its parameter derivative at fixed marginals is the node's part of the
graph gradient.

No generic implementation; a factor with a [`mean_field_message`](@ref) should add one, and
Lenticulum does for `LinearConstraintFactor` and `SwitchingConstraintFactor`.
"""
function mean_field_energy(factor, marginals, ps, st)
    throw(ArgumentError(
        "$(nameof(typeof(factor))) has no `Mycelium.mean_field_energy`, so a graph with it on a \
         MeanField() node has no free energy; implement it, or leave the node on BeliefPropagation()"))
end

# The other channels' current marginals, for a mean-field node: informative ones only, so that
# the rest resolve to Latent() exactly as uninformative cavities do for belief propagation.
function _marginal_inputs(s::AbstractMessageStore, g::FactorGraph, fid::Int, skip::Int)
    chans, vals = Symbol[], Any[]
    for ei in g.edges_of_factor[fid]
        ei == skip && continue
        b = marginal(s, g, g.edges[ei].variable)
        LenticulumCore.isuninformative(b) && continue
        push!(chans, g.edges[ei].channel); push!(vals, b)
    end
    return NamedTuple{Tuple(chans)}(Tuple(vals))
end

"""
    available_channels(store, g, fid; skip = 0) -> Tuple{Vararg{Symbol}}

Channels of factor `fid` that currently have an informative incoming (variable → factor)
message, optionally excluding one edge. Channels holding `nothing` or an uninformative belief
(`TrivialBelief()` or `uninformative(n)`) are excluded so they resolve to `Latent()`.
"""
function available_channels(s::AbstractMessageStore, g::FactorGraph, fid::Int; skip::Int = 0)
    out = Symbol[]
    for ei in g.edges_of_factor[fid]
        ei == skip && continue
        if has_to_factor(s, ei) && !LenticulumCore.isuninformative(_belief(s.to_factor, ei))
            push!(out, g.edges[ei].channel)
        end
    end
    return Tuple(out)
end

function _inputs(s::AbstractMessageStore, g::FactorGraph, fid::Int, chans)
    vals = map(chans) do c
        ei = findfirst(e -> g.edges[e].channel === c, g.edges_of_factor[fid])
        _belief(s.to_factor, g.edges_of_factor[fid][ei])
    end
    return NamedTuple{chans}(vals)
end

"""
    step!(store, g, task, ps, st; damping = 0.0, commit = true) -> (belief, residual, st)

Execute one [`MessageTask`](@ref).

`ps` and `st` are the graph-wide parameter and state trees, keyed by [`parameter_key`](@ref) (the factor name unless tied) — the same
nested `NamedTuple` shape `LuxCore.setup` produces.

Returns the new belief, the [`belief_distance`](@ref) to the message it replaces (the
*residual*, used for convergence and for [`ResidualSchedule`](@ref)), and the updated state.
With `commit = false` the message is computed but not stored, which is what
[`FloodingSchedule`](@ref) needs for double buffering. A skipped update (an
expectation-propagation node without a proper cavity) returns the edge's current message
(`TrivialBelief()` if it has none) and stores nothing, with either `commit`.
"""
step!(s::MessageStore, g::FactorGraph, t::MessageTask, @nospecialize(ps), @nospecialize(st); kwargs...) = Base.front(_step!(s, g, t, ps, st; kwargs...))

# `step!` and whether the update was skipped: the schedules that compute without committing
# (flooding, residual) must not store or select a skipped update.
#
# `ps` and `st` are the graph-wide trees, read only through `_subtree` by the node's key. They are
# not specialised on: their type changes with every new graph structure (a key per node), and
# inferring this body for a tree of a few hundred keys took 6.9 of the 9.1 s a new structure
# spent compiling its sweeps (`passing.md`, "Compilation per structure"). The factor's methods
# still specialise on its own subtree.
function _step!(s::MessageStore, g::FactorGraph, t::MessageTask, @nospecialize(ps), @nospecialize(st);
               damping::Real = 0.0, commit::Bool = true)
    0 <= damping < 1 || throw(ArgumentError("damping must be in [0, 1); got $damping"))
    e = g.edges[t.edge]
    if t.kind === :to_factor
        can_absorb(g, t.edge) || throw(PolarityError(
            factornode(g, e.factor).name, e.channel,
            "edge is Emitting; a variable -> factor message is not legal here"))
        belief = excluded_marginal(s, g, e.variable, t.edge)
        belief = e.detach ? LenticulumCore.stop_gradient(belief) : belief
        res = _residual(_belief(s.to_factor, t.edge), belief)
        if commit
            _put!(s.to_factor, t.edge, belief, s.iteration)
        end
        return belief, res, st, false
    else
        can_emit(g, t.edge) || throw(PolarityError(
            factornode(g, e.factor).name, e.channel,
            "edge is Absorbing; a factor -> variable message is not legal here"))
        fn = factornode(g, e.factor)
        psf = _factor_parameters(fn, _subtree(ps, fn.params))
        stf0 = _stored(st, fn.params); stf = something(stf0, NamedTuple())
        # EXCLUSION, factor side: the target channel's own incoming message must not be
        # used to compute the outgoing message on that same channel. Without this the
        # target would be resolved as both Observed and Unobserved, and even if it were
        # not, the factor would be feeding its own previous claim back to itself.
        # A mean-field node reads the other variables' full marginals instead (`passing.md`).
        if fn.rule isa MeanField
            inputs = _marginal_inputs(s, g, e.factor, t.edge)
            pol = resolve_polarity(g, e.factor, e.channel, keys(inputs))
            check_legal(g, e.factor, pol)
            belief, stf = mean_field_message(fn.factor, e.channel, pol, inputs, psf, stf)
        else
            # The polarity, its legality and the input edges depend only on the graph, the edge and
            # which inputs are informative, so they are planned once per such key (`_EmitPlan`).
            plan = _emit_plan(s, g, e.factor, t.edge)
            if plan === nothing
                @warn "factor :$(fn.name) has no informative inputs when emitting on :$(e.channel); sending TrivialBelief()" maxlog = 1
                belief = LenticulumCore.TrivialBelief()
            else
                belief, stf = _emit(plan, s, g, t.edge, psf, stf)
            end
        end
        old = _belief(s.to_variable, t.edge)
        if belief === nothing
            # An expectation-propagation update without a proper cavity is skipped: the edge keeps
            # its message (none yet: an uninformative one, not stored).
            @warn "factor :$(fn.name) skipped an expectation-propagation update on :$(e.channel): the cavity \
                   or the tilted belief is not a proper Gaussian; the edge keeps its previous message" maxlog = 1
            # Its residual is that of the message it keeps: `Inf` without one, and otherwise the
            # distance of the message to itself, 0 unless it holds a NaN or has no distance (LP-132).
            old === nothing && return LenticulumCore.TrivialBelief(), Inf, _writeback(st, fn.params, stf0, stf), true
            return old, _primal(_residual(old, old)), _writeback(st, fn.params, stf0, stf), true
        end
        if old !== nothing && damping > 0
            belief = damp(belief, old, 1 - damping)
        end
        belief = e.detach ? LenticulumCore.stop_gradient(belief) : belief
        res = _residual(old, belief)
        if commit
            _put!(s.to_variable, t.edge, belief, s.iteration)
        end
        return belief, res, _writeback(st, fn.params, stf0, stf), false
    end
end

# --- Planned factor -> variable messages (I18; `polarity_resolution.md`, difficulty 3) ----------
#
# A belief-propagation message's polarity, its legality (`check_legal`) and the edges its inputs
# come from depend only on the graph, the edge and the set of informative inputs. The graph and its
# factors are immutable, so `_EmitPlan` holds them, checked, with the factor, the rule, the
# polarity and the input names in its type; `_emit` then calls the rule without a dynamic dispatch
# on any of these. The plans are kept in the graph by (edge, bit mask of the factor's edges with an
# informative input); a factor with more than 64 edges plans each message afresh. A plan of
# `nothing` is a message with no informative inputs that the factor does not support
# (`TrivialBelief()` is sent). Only a legal plan is stored: an illegal key throws on every call.

struct _EmitPlan{C,F,R,P,N}
    factor::F
    rule::R
    polarity::P
    target::Symbol
    variable::Int
    edges::NTuple{N,Int}   # the input edges, in the order of the names `C`
end
_EmitPlan{C}(factor::F, rule::R, pol::P, target::Symbol, variable::Int, edges::NTuple{N,Int}) where {C,F,R,P,N} =
    _EmitPlan{C,F,R,P,N}(factor, rule, pol, target, variable, edges)

# The factor's edges (by position in `edges_of_factor`) with an informative incoming message, other
# than `skip`: the mask form of `available_channels`; `nothing` past 64 edges.
function _available_mask(s::AbstractMessageStore, g::FactorGraph, fid::Int, skip::Int)
    eofs = g.edges_of_factor[fid]
    length(eofs) > 64 && return nothing
    m = UInt64(0)
    for (i, ei) in enumerate(eofs)
        ei == skip && continue
        if has_to_factor(s, ei) && !LenticulumCore.isuninformative(_belief(s.to_factor, ei))
            m |= UInt64(1) << (i - 1)
        end
    end
    return m
end

function _emit_plan(s::AbstractMessageStore, g::FactorGraph, fid::Int, ei::Int)
    mask = _available_mask(s, g, fid, ei)
    mask === nothing && return _make_plan(g, fid, ei, available_channels(s, g, fid; skip = ei))
    return @lock g.polarity_lock get!(g.emit_plans, (ei, mask)) do
        eofs = g.edges_of_factor[fid]
        _make_plan(g, fid, ei, Tuple(g.edges[eofs[i]].channel for i in eachindex(eofs) if isodd(mask >> (i - 1))))
    end
end

function _make_plan(g::FactorGraph, fid::Int, ei::Int, chans::Tuple{Vararg{Symbol}})
    fn = factornode(g, fid)
    e = g.edges[ei]
    pol = resolve_polarity(g, fid, e.channel, chans)
    isempty(chans) && !issink(fn.factor) && !LenticulumCore.supports_polarity(fn.factor, pol) && return nothing
    check_legal(g, fid, pol)
    eofs = g.edges_of_factor[fid]
    edges = map(c -> eofs[findfirst(x -> g.edges[x].channel === c, eofs)], chans)   # as `_inputs` reads them
    return _EmitPlan{chans}(fn.factor, fn.rule, pol, e.channel, e.variable, edges)
end

function _emit(plan::_EmitPlan{C}, s::AbstractMessageStore, g::FactorGraph, ei::Int, psf, stf) where {C}
    inputs = NamedTuple{C}(map(i -> _belief(s.to_factor, i), plan.edges))
    prior = excluded_marginal(s, g, plan.variable, ei)
    return _rule_message(plan.rule, plan.factor, plan.target, plan.polarity, inputs, prior, psf, stf)
end

_subtree(nt::NamedTuple, name::Symbol) = haskey(nt, name) ? getfield(nt, name) : NamedTuple()
_subtree(::Nothing, ::Symbol) = NamedTuple()
_setsubtree(nt::NamedTuple, name::Symbol, v) = merge(nt, NamedTuple{(name,)}((v,)))
_setsubtree(::Nothing, ::Symbol, v) = NamedTuple()

# Write a node's state back only if its factor changed it. `old` is what the caller read with
# `_stored`: the stored state, or `nothing` for a missing key, which is never `===` a returned state,
# so a missing key is added as before (callers read `st[name]` directly). Every stateless factor
# hands back the empty `NamedTuple` it was given, and `merge` copies all keys of the tree, so
# writing it back on every message cost O(keys) per message (LP-024; `passing.md`, "The state
# tree").
_stored(nt::NamedTuple, name::Symbol) = haskey(nt, name) ? getfield(nt, name) : nothing
_stored(::Nothing, ::Symbol) = nothing
_writeback(st, name::Symbol, old, new) = new === old ? st : _setsubtree(st, name, new)

# --- The trees by position (I5; `passing.md`, "The trees by position") ------------------------
#
# A lookup in a `NamedTuple` by a run-time `Symbol` scans its names, O(keys), and a sweep or a free
# energy does one or two per factor: quadratic in the graph. A loop over the factors therefore
# builds a `Dict` of the tree's key positions once (O(keys)) and reads `getfield(tree, i)` by
# position. Users still pass and receive `NamedTuple`s; these types never leave the package.

_keypositions(tree::NamedTuple) = (d = Dict{Symbol,Int}(); for (i, k) in enumerate(keys(tree)); d[k] = i; end; d)

# Indexed parameters or state. A functional write returns a new tree.
struct _IndexedTree
    tree::NamedTuple
    pos::Dict{Symbol,Int}
end
_indexed(tree::NamedTuple) = _IndexedTree(tree, _keypositions(tree))
_indexed(x) = x                       # `nothing`, or a tree already indexed or buffered
_stored(d::AbstractDict, name::Symbol) = get(d, name, nothing)   # an optimiser state given as a `Dict` (Mistral's I5 review)
_slot(t::_IndexedTree, name::Symbol) = get(t.pos, name, 0)
_subtree(t::_IndexedTree, name::Symbol) = (i = _slot(t, name); i == 0 ? NamedTuple() : getfield(t.tree, i))
_stored(t::_IndexedTree, name::Symbol) = (i = _slot(t, name); i == 0 ? nothing : getfield(t.tree, i))

# Functional state write-back for the scalar plate energy. Existing keys keep their positions.
function _writeback(t::_IndexedTree, name::Symbol, old, new)
    new === old && return t
    tree = _setsubtree(t.tree, name, new)
    return _IndexedTree(tree, _slot(t, name) == 0 ? _keypositions(tree) : t.pos)
end
_tree(t::_IndexedTree) = t.tree

# Each node's parameter subtree, `nodes[j]`'s at `j`, read in one pass (I16). What reverse-mode AD
# differentiates instead of one `_subtree` per node: Zygote's pullback of a read from a `NamedTuple`
# builds a cotangent with an entry for every key, and the reads' cotangents are added up, so one read
# per node made the backward pass O(nodes × keys). The `rrule` (`MyceliumChainRulesCoreExt`) adds the
# nodes' cotangents per key and builds the tree's cotangent once: O(nodes + keys).
_subtrees(@nospecialize(ps::NamedTuple), nodes) = (psi = _indexed(ps); Any[_subtree(psi, f.params) for f in nodes])
_subtrees(@nospecialize(ps), nodes) = map(f -> _subtree(ps, f.params), nodes)   # no rule: `map` (`free_energy.jl`, `_local_messages`)
# I30, step 4: the same reads on a boxed tree (`LenticulumCore._Erased`), whose type does not
# depend on the structure. The ChainRulesCore extension has the rules; under ForwardDiff and
# reference differences the box is a plain struct and the body below is the primal.
_subtrees(ps::LenticulumCore._Erased, nodes) = _subtrees(ps.tree, nodes)
# The same for the state: each node's stored state, `nothing` for a missing key (`_stored`).
_states(@nospecialize(st::NamedTuple), nodes, absent = nothing) =
    (sti = _indexed(st); Any[(i = _slot(sti, f.params); i == 0 ? absent : getfield(st, i)) for f in nodes])
_states(@nospecialize(st), nodes) = map(f -> _stored(st, f.params), nodes)
_states(::Nothing, nodes, absent) = map(Returns(absent), nodes)
_states(st::LenticulumCore._Erased, nodes) = _states(st.tree, nodes)
_states(st::LenticulumCore._Erased, nodes, absent) = _states(st.tree, nodes, absent)

# The state a sweep threads, written in place. The values are copied out of the tree at the first
# write only, so a stateless sweep returns the tree it was given (`===`); a missing key is
# appended, as `merge` appended it. Not for code differentiated by Zygote (it mutates).
mutable struct _StateBuffer
    tree::NamedTuple
    pos::Dict{Symbol,Int}
    keys::Vector{Symbol}
    vals::Union{Nothing,Vector{Any}}
end
_statebuffer(st::NamedTuple) = _StateBuffer(st, _keypositions(st), Symbol[], nothing)
_statebuffer(x) = x
function _stored(b::_StateBuffer, name::Symbol)
    i = get(b.pos, name, 0)
    i == 0 && return nothing
    vals = b.vals                    # read once, so the check narrows it (JET, I38)
    return vals === nothing ? getfield(b.tree, i) : vals[i]
end
_subtree(b::_StateBuffer, name::Symbol) = (i = get(b.pos, name, 0); i == 0 ? NamedTuple() : _stored(b, name))
function _writeback(b::_StateBuffer, name::Symbol, old, new)
    new === old && return b
    if b.vals === nothing
        b.keys = collect(Symbol, keys(b.tree))
        b.vals = collect(Any, values(b.tree))
    end
    i = get(b.pos, name, 0)
    if i == 0
        push!(b.keys, name); push!(b.vals, new); b.pos[name] = length(b.vals)
    else
        b.vals[i] = new
    end
    return b
end
_tree(b::_StateBuffer) = b.vals === nothing ? b.tree : NamedTuple{Tuple(b.keys)}(Tuple(b.vals))
_tree(x) = x

# A buffer read but not written: the residual schedule's probes compute updates they discard.
struct _ReadOnlyState
    b::_StateBuffer
end
_readonly(b::_StateBuffer) = _ReadOnlyState(b)
_readonly(x) = x
_stored(r::_ReadOnlyState, name::Symbol) = _stored(r.b, name)
_subtree(r::_ReadOnlyState, name::Symbol) = _subtree(r.b, name)
_writeback(r::_ReadOnlyState, ::Symbol, old, new) = r

"""
    sweep!(store, g, sched, ps, st; damping = 0.0) -> (maxresidual, st)

One pass of the schedule.

`SequentialSchedule`, `TreeSchedule` and `ForwardBackwardSchedule` execute **in place**, so
later tasks see earlier results in the same sweep. `FloodingSchedule` is **double
buffered**: every task is computed against the previous sweep's messages and all results are
committed together.
"""
function sweep! end

function sweep!(s::MessageStore, g::FactorGraph, sched::AbstractSchedule, @nospecialize(ps), @nospecialize(st);
                damping::Real = 0.0)
    s.iteration += 1
    maxres = 0.0
    ps, st = _indexed(ps), _statebuffer(st)
    for t in tasks(sched)
        _, res, st = step!(s, g, t, ps, st; damping)
        maxres = max(maxres, res)
    end
    return maxres, _tree(st)
end

# Capture factor state writes from a sweep-start snapshot without changing the state tree.
struct _FloodingState{S}
    read::S
end
_stored(st::_FloodingState, name::Symbol) = _stored(st.read, name)
_writeback(::_FloodingState, name::Symbol, old, new) = (name, new)

_empty_flooding_state(st) = st === nothing ? NamedTuple() : st

function _flooding_serial!(results, skipped, s, g, ts, @nospecialize(ps), @nospecialize(st), damping)
    maxres = 0.0
    for (i, t) in enumerate(ts)
        results[i], res, st, skipped[i] = _step!(s, g, t, ps, st; damping, commit = false)
        maxres = max(maxres, res)
    end
    return maxres, st
end

function _flooding_threaded!(results, skipped, s, g, ts, @nospecialize(ps), @nospecialize(st), damping, scheduler)
    snapshot = _FloodingState(_readonly(st))
    residuals = Vector{Any}(undef, length(ts))
    updates = Vector{Union{Nothing,Tuple{Symbol,Any}}}(undef, length(ts))
    tforeach(eachindex(ts); scheduler) do i
        t = ts[i]
        try
            results[i], residuals[i], update, skipped[i] = _step!(s, g, t, ps, snapshot; damping, commit = false)
            updates[i] = t.kind === :to_factor ? nothing : update
        catch err
            # A probe can throw on the snapshot if an earlier state update would have made it legal.
            # Join all workers before replaying or propagating an interrupt.
            residuals[i] = Some(err)
        end
        return nothing
    end

    for res in residuals
        res isa Some && something(res) isa InterruptException && throw(something(res))
    end
    maxres = 0.0
    for i in eachindex(ts)
        res = residuals[i]
        res isa Some && return nothing
        update = updates[i]
        if update !== nothing
            key, new = update
            old = _stored(snapshot, key)
            _empty_flooding_state(new) === _empty_flooding_state(old) || return nothing
        end
        maxres = max(maxres, res)
    end

    # Empty states can still add keys. Apply writebacks against the current tree in task order.
    for update in updates
        if update !== nothing
            key, new = update
            st = _writeback(st, key, _stored(st, key), new)
        end
    end
    return maxres, st
end

function sweep!(s::MessageStore, g::FactorGraph, sched::FloodingSchedule, @nospecialize(ps), @nospecialize(st);
                damping::Real = 0.0)
    s.iteration += 1
    ts = tasks(sched)
    results = Vector{Any}(undef, length(ts))
    ps, st = _indexed(ps), _statebuffer(st)
    threaded = !(sched.scheduler isa SerialScheduler) && !isempty(ts) && _repeatable_graph_messages(g)
    skipped = threaded ? Vector{Bool}(undef, length(ts)) : falses(length(ts))
    computed = threaded ? _flooding_threaded!(results, skipped, s, g, ts, ps, st, damping, sched.scheduler) : nothing
    maxres, st = computed === nothing ? _flooding_serial!(results, skipped, s, g, ts, ps, st, damping) : computed
    for (i, t) in enumerate(ts)
        skipped[i] && continue              # a skipped update keeps the edge as it is (no message stays none)
        if t.kind === :to_factor
            _put!(s.to_factor, t.edge, results[i], s.iteration)
        else
            _put!(s.to_variable, t.edge, results[i], s.iteration)
        end
    end
    return maxres, _tree(st)
end

function _task_age(s::MessageStore, t::MessageTask)
    return _iteration(t.kind === :to_factor ? s.to_factor : s.to_variable, t.edge)
end

# --- The residual schedule's priority queue (I4; `passing.md`, "The residual schedule's queue") ---
#
# A fresh queue probes every task once, then commits the task of largest residual, the oldest message
# among equal residuals, the first task in `all_tasks` order among equal ages (the order the full
# scan chose by), and re-probes only the tasks whose message reads the committed one. The residuals
# are then those a full scan would compute, so the commits are the same, at O(degree) evaluations
# per commit instead of O(tasks).

# An indexed binary max-heap over task indices. A skipped update has a negative key and a NaN sorts
# with the skipped updates, so neither can be chosen. Both can still forbid convergence, so the heap
# counts the NaNs and the skipped updates of infinite residual (`_queue_key`). The keys are `Float64`,
# or `Real` when a residual of another type appears (a `BigFloat`, say): converting it would merge
# residuals the scan tells apart, or round one to 0 (LP-072 F2).
function _TaskHeap(res::AbstractVector, age::Vector{Int})
    n = length(res)
    keys = all(r -> r isa Float64, res) ? Vector{Float64}(res) : Vector{Real}(res)
    h = _TaskHeap(keys, age, collect(1:n), collect(1:n), count(isnan, keys), count(==(-Inf), keys))
    for i in n ÷ 2:-1:1; _sift_down!(h, i); end
    return h
end
@inline _queue_rank(r) = ifelse(isnan(r), -1.0, r)
@inline function _before(h::_TaskHeap, i::Int, j::Int)
    a, b = _queue_rank(h.res[i]), _queue_rank(h.res[j])
    return a > b || (a == b && (h.age[i] < h.age[j] || (h.age[i] == h.age[j] && i < j)))
end
@inline function _swap!(h::_TaskHeap, a::Int, b::Int)
    i, j = h.heap[a], h.heap[b]
    h.heap[a], h.heap[b] = j, i
    h.pos[i], h.pos[j] = b, a
    return nothing
end
function _sift_up!(h::_TaskHeap, k::Int)
    while k > 1 && _before(h, h.heap[k], h.heap[k ÷ 2])
        _swap!(h, k, k ÷ 2); k ÷= 2
    end
    return k
end
function _sift_down!(h::_TaskHeap, k::Int)
    n = length(h.heap)
    while true
        l = 2k; l > n && return
        c = (l < n && _before(h, h.heap[l+1], h.heap[l])) ? l + 1 : l
        _before(h, h.heap[c], h.heap[k]) || return
        _swap!(h, k, c); k = c
    end
end
# Sets task i's key and age; returns the heap, widened to `Real` keys if the key is no `Float64`.
function _update!(h::_TaskHeap, i::Int, res::Real, age::Int)
    h isa _TaskHeap{Float64} && !(res isa Float64) &&
        (h = _TaskHeap{Real}(Vector{Real}(h.res), h.age, h.heap, h.pos, h.nans, h.blocked))
    h.nans += isnan(res) - isnan(h.res[i])
    h.blocked += (res == -Inf) - (h.res[i] == -Inf)
    h.res[i] = res; h.age[i] = age
    _sift_down!(h, _sift_up!(h, h.pos[i]))
    return h
end

# The key of a probe: its primal residual (a dual breaks ties by its partials, and the tangents must
# not choose the order of the updates, LP-053 F1). A skipped update cannot be committed: -1 if the edge
# keeps a message at residual 0, -Inf if its residual is infinite (the edge has no message), NaN if it is NaN.
function _queue_key(res, skip::Bool)
    r = _primal(res)
    skip || return r
    return isnan(r) ? NaN : r > 0 ? -Inf : -1.0
end

# A sweep's residual: the largest committed one, unless a task that cannot be committed has a
# nonfinite residual, which the other schedules report through their maximum (LP-132).
_with_uncommitted(maxres, nans::Bool, blocked::Bool) =
    nans ? oftype(maxres, NaN) : blocked ? oftype(maxres, Inf) : maxres

# Whether a factor's messages may read the target's cavity (the `prior` of `factor_message`): every
# rule but belief propagation and mixture reduction does, and under those a factor's messages are
# taken not to only where it declares `exact_messages` (an exact sum-product message does not depend
# on the target's cavity) and not `message_uses_cavity`. `message_uses_cavity` alone is no guarantee:
# it defaults to `false`, and factors that read `prior` without declaring it exist (`DEQFactor`,
# `DiffusionFactor`, `passing.md`, GH-15). A wrong `true` costs probes; a wrong `false` would change
# the commits.
_reads_cavity(fn) = !(fn.rule isa BeliefPropagation || fn.rule isa MixtureReduction) ||
                    message_uses_cavity(fn.factor) || !exact_messages(fn.factor)

# The tasks whose message reads the message of `t` (indices into `all_tasks(g)`, by `vix`/`fix`, the
# index of each edge's `:to_variable`/`:to_factor` task or 0), pushed onto `out`:
# - a message to factor f on edge e is an input of f's messages on its other edges;
# - a message to variable v on edge e is in v's cavity on its other edges, which the messages to
#   their factors read, and the messages from those factors that read the target's cavity; and it
#   is in v's marginal, which a mean-field node next to v reads for its messages on its edges other
#   than one to v.
function _dependents!(out::Vector{Int}, s::MessageStore, g::FactorGraph, t::MessageTask, vix::Vector{Int}, fix::Vector{Int})
    e = g.edges[t.edge]
    if t.kind === :to_factor
        g.factors[e.factor].rule isa MeanField && return out     # reads marginals, not these messages
        for ej in g.edges_of_factor[e.factor]
            ej == t.edge || vix[ej] == 0 || push!(out, vix[ej])
        end
    else
        v = e.variable
        _pin(s, v) === nothing || return out       # a pinned variable's cavity and marginal are the pin
        for ej in g.edges_of_variable[v]
            ej == t.edge && continue
            fix[ej] == 0 || push!(out, fix[ej])
            fn = g.factors[g.edges[ej].factor]
            vix[ej] != 0 && _reads_cavity(fn) && push!(out, vix[ej])
        end
        for ej in g.edges_of_variable[v]
            fid = g.edges[ej].factor
            g.factors[fid].rule isa MeanField || continue
            for ek in g.edges_of_factor[fid]
                vix[ek] == 0 && continue
                any(el -> el != ek && g.edges[el].variable == v, g.edges_of_factor[fid]) && push!(out, vix[ek])
            end
        end
    end
    return out
end

function _residual_task_indices(g, ts)
    vix, fix = zeros(Int, nedges(g)), zeros(Int, nedges(g))
    for (i, t) in enumerate(ts)
        t.kind === :to_factor ? (fix[t.edge] = i) : (vix[t.edge] = i)
    end
    return vix, fix
end

function _repeatable_graph_messages(g::FactorGraph)
    return lock(g.polarity_lock) do
        if g.repeatable[] === nothing
            g.repeatable[] = all(fn -> repeatable_messages(fn.factor), g.factors)
        end
        g.repeatable[]::Bool
    end
end

# Reading a block-backed edge constructs a new message. Its stored row message is the
# reference shared by the edges of that block until the row is replaced or materialised.
function _message_changed(m::EdgeMessages, snap::_EdgeSnapshot, e::Int)
    r = m.row[e]
    if r != 0 && (m.blocks[r] !== nothing || snap.blocks[r] !== nothing)
        return m.blocks[r] !== snap.blocks[r]
    end
    return m.beliefs[e] !== snap.beliefs[e] || m.iterations[e] != snap.iterations[e]
end

# Clear the snapshot before mutating the heap, so a throwing sweep cannot leave a stale cache.
# Keep the weak key to avoid registering a new finalizer for the store on every sweep.
function _take_residual_memory!(sched, s, g, @nospecialize(ps), @nospecialize(st), damping)
    mem = get(sched.memory, s, nothing)
    mem === nothing && return nothing
    sched.memory[s] = nothing
    return mem.graph === g && mem.ps === ps && mem.st === st && mem.damping === damping &&
           mem.relative_tol === _RELATIVE_TOL[] && mem.maxtasks == sched.maxtasks &&
           isequal(mem.pins, s.pins) ? mem : nothing
end

function _save_residual_memory!(sched, s, g, @nospecialize(ps), @nospecialize(st), damping, h, dirty)
    tv = _EdgeSnapshot(s.to_variable)
    tf = _EdgeSnapshot(s.to_factor)
    sched.memory[s] = _ResidualMemory(g, ps, st, damping, _RELATIVE_TOL[], sched.maxtasks,
                                    deepcopy(s.pins), tv, tf, h, dirty)
    return nothing
end

# Even an exact message builds its target cavity. A product of compatible ordinary Gaussians
# is total, while other combinations can throw (for example contradictory hard clamps, LP-072
# F4). At a sweep boundary, re-probe affected exact tasks where the old initial scan could throw.
# Within a sweep use I4's original dependencies and probe order.
function _residual_cavity_probes!(dirty, s, g, vid, vix)
    edges = g.edges_of_variable[vid]
    length(edges) >= 3 && _pin(s, vid) === nothing || return
    count = 0
    dim = 0
    gaussian = true
    for e in edges
        b = _belief(s.to_variable, e)
        (b === nothing || b isa LenticulumCore.TrivialBelief) && continue
        count += 1
        if b isa GaussianBelief
            d = dimension(b)
            gaussian &= count == 1 || d == dim
            dim = d
        else
            gaussian = false
        end
    end
    count >= 2 && !gaussian || return
    for e in edges
        i = vix[e]
        i == 0 || _reads_cavity(g.factors[g.edges[e].factor]) || push!(dirty, i)
    end
    return nothing
end

function _external_residual_writes!(dirty, mem, s, g, vix, fix)
    changed_variables = BitSet()
    for e in eachindex(g.edges)
        if _message_changed(s.to_variable, mem.to_variable, e)
            vix[e] == 0 || push!(dirty, vix[e])
            _dependents!(dirty, s, g, to_variable_task(e), vix, fix)
            push!(changed_variables, g.edges[e].variable)
        end
        if _message_changed(s.to_factor, mem.to_factor, e)
            fix[e] == 0 || push!(dirty, fix[e])
            _dependents!(dirty, s, g, to_factor_task(e), vix, fix)
        end
    end
    for vid in changed_variables
        _residual_cavity_probes!(dirty, s, g, vid, vix)
    end
    return dirty
end

function _repair_residual_heap(h, dirty, s, ts, probe)
    # These probes replace a fresh sweep's initial scan, so visit them in task order.
    for i in sort!(unique!(dirty))
        h = _update!(h, i, probe(ts[i]), _task_age(s, ts[i]))
    end
    empty!(dirty)
    return h
end

function sweep!(s::MessageStore, g::FactorGraph, sched::ResidualSchedule, @nospecialize(ps), @nospecialize(st);
                damping::Real = 0.0, record = nothing)
    s.iteration += 1
    mem = sched.reuse ? _take_residual_memory!(sched, s, g, ps, st, damping) : nothing
    ts = all_tasks(g)
    isempty(ts) && return 0.0, st
    nsteps = min(sched.maxtasks, length(ts))
    reuse = sched.reuse && _repeatable_graph_messages(g)
    parameters = ps
    ps, st = _indexed(ps), _statebuffer(st)
    vix, fix = _residual_task_indices(g, ts)
    probe(t) = (r = _step!(s, g, t, ps, _readonly(st); damping, commit = false); _queue_key(r[2], r[4]))
    deps = mem === nothing ? Int[] : mem.dirty
    h = if mem === nothing
        _TaskHeap([probe(t) for t in ts], [_task_age(s, t) for t in ts])
    else
        _external_residual_writes!(deps, mem, s, g, vix, fix)
        _repair_residual_heap(mem.heap, deps, s, ts, probe)
    end
    maxres = 0.0
    changed_variables = reuse ? BitSet() : nothing
    bykey = nothing                       # factors by parameter key, built at the first state change
    for step in 1:nsteps
        i = h.heap[1]
        _queue_rank(h.res[i]) < 0 && break # nothing can be committed
        best_res = h.res[i]
        t = ts[i]
        record === nothing || push!(record, t)
        key = t.kind === :to_variable ? g.factors[g.edges[t.edge].factor].params : nothing
        before = key === nothing ? nothing : _stored(st, key)
        b, res, st = step!(s, g, t, ps, st; damping, commit = true)
        if changed_variables !== nothing && t.kind === :to_variable
            push!(changed_variables, g.edges[t.edge].variable)
        end
        maxres = max(maxres, res)
        last_commit = best_res == 0.0 || step == nsteps
        last_commit && !reuse && break
        empty!(deps)
        _dependents!(deps, s, g, t, vix, fix)
        # A damped message reads its own previous value, so it is probed again after its commit.
        damping > 0 && t.kind === :to_variable && push!(deps, i)
        # A changed state can change every message of the factors that share the key.
        if key !== nothing && _stored(st, key) !== before
            bykey === nothing && (bykey = Dict{Symbol,Vector{Int}}();
                for (fid, fn) in enumerate(g.factors); push!(get!(bykey, fn.params, Int[]), fid); end)
            for fid in bykey[key], ej in g.edges_of_factor[fid]
                vix[ej] == 0 || push!(deps, vix[ej])
            end
        end
        if last_commit
            # LP-072 F3: a post-budget probe can throw. Refresh these keys only when the
            # next sweep or the pending-residual check needs them.
            push!(deps, i)
            break
        end
        # Without either, the message is a function of messages it does not read: probed again, it
        # would equal the committed one `b`, at the distance of `b` to itself (not always 0: `Inf`
        # for a belief without a distance, NaN for one with a NaN; LP-072 F1).
        i in deps || (h = _update!(h, i, _queue_key(_residual(b, b), false), _task_age(s, t)))
        for j in unique!(deps)
            h = _update!(h, j, probe(ts[j]), _task_age(s, ts[j]))
        end
        empty!(deps)
    end
    result = _tree(st)
    if changed_variables !== nothing
        for vid in changed_variables
            _residual_cavity_probes!(deps, s, g, vid, vix)
        end
        _save_residual_memory!(sched, s, g, parameters, result, damping, h, deps)
    end
    return _with_uncommitted(maxres, h.nans > 0, h.blocked > 0), result
end

# The full scan the queue replaced: every task probed before each commit, O(tasks²) evaluations per
# sweep. Kept as the reference the queue's order is tested against (`test/residual_queue.jl`).
function _residual_sweep_scan!(s::MessageStore, g::FactorGraph, sched::ResidualSchedule, @nospecialize(ps), @nospecialize(st);
                               damping::Real = 0.0, record = nothing)
    s.iteration += 1
    ts = all_tasks(g)
    isempty(ts) && return 0.0, st
    nsteps = min(sched.maxtasks, length(ts))
    maxres = 0.0
    nans = blocked = false  # whether the last scan met a NaN, or a skipped update of infinite residual (`_queue_key`)
    ps, st = _indexed(ps), _statebuffer(st)
    for _ in 1:nsteps
        nans = blocked = false
        best_idx = 0
        best_res = -1.0
        best_age = typemax(Int)
        for (i, t) in enumerate(ts)
            _, res, _, skip = _step!(s, g, t, ps, _readonly(st); damping, commit = false)
            # chosen on the primal value: a dual breaks ties by its partials, and the
            # tangents must not choose the order of the updates (LP-053 F1)
            res = _primal(res)
            nans |= isnan(res)
            blocked |= skip && res == Inf
            skip && continue                # cannot be committed: never the best task
            age = _task_age(s, t)
            if res > best_res || (res == best_res && age < best_age)
                best_idx = i
                best_res = res
                best_age = age
            end
        end
        best_idx == 0 && break
        record === nothing || push!(record, ts[best_idx])
        _, res, st = step!(s, g, ts[best_idx], ps, st; damping, commit = true)
        maxres = max(maxres, res)
        best_res == 0.0 && break
    end
    return _with_uncommitted(maxres, nans, blocked), _tree(st)
end

"""
    ConvergenceReport(converged, sweeps, residual, reason, exact = false, checks = ...)

What [`propagate!`](@ref) reports. `converged == false` is not an error — on a loopy graph it
is the expected outcome, and callers must decide whether to trust the marginals.

`exact` says that the marginals are the model's exact marginals, not only a fixed point. Only a
tree schedule's single sweep on a tree claims it, and only when nothing on the way approximated
(P13, [`exact_messages`](@ref)); `reason` then says "one sweep is exact", and otherwise names what
approximated. An iterated schedule never claims it. It allows for rounding by an estimate, not a bound:
a variance or precision that a message itself has lost, below about `16n·eps` of its largest one, goes
unnoticed, and so do two relations blind to directions that close (`rounding.md`, "What it does not do").

`checks` (`Vector{PropertyCheck}`, Q63) records what was checked and with which method, tolerance,
evidence source, assumptions and reason, for `:fixed_point` and `:exact_marginals`. Read them
with [`property_checks`](@ref), [`property_check`](@ref), [`property_status`](@ref),
[`all_verified`](@ref), [`has_violations`](@ref) and [`properties_with_status`](@ref). On an
inexact fixed point (a collapsed mixture, `MixtureReduction`, an undeclared factor, or a
converged iterated schedule), `:fixed_point` is `:verified` while `:exact_marginals` stays
`:unknown`. When `residual` is nonfinite (for example no `belief_distance` method, or an edge whose
expectation-propagation update is skipped and that has no message) or `maxsweeps == 0`, `:fixed_point`
stays `:unknown`. It is also `:unknown`, with `converged` true, when a run has settled but a message is
missing or not finite, or an update is skipped and its edge keeps an old message: `reason` then says how
many, and names one.

`residual` is a `Float64`. Under ForwardDiff the sweeps' residuals are dual numbers; the report
holds their primal value, and convergence is decided on it (I23).
"""
struct ConvergenceReport
    converged::Bool
    sweeps::Int
    residual::Float64
    reason::String
    exact::Bool
    checks::Vector{PropertyCheck}
    # The residual is a diagnostic, not a value to differentiate: under ForwardDiff the sweeps'
    # residuals are dual numbers, and the report keeps their primal value (I23).
    function ConvergenceReport(converged, sweeps, residual, reason, exact = false,
                               checks::Union{Nothing,Vector{PropertyCheck}} = nothing)
        conv = Bool(converged)
        ex = Bool(exact)
        res = Float64(_primal(residual))
        rsn = String(reason)
        cs = checks === nothing ? _default_convergence_checks(conv, res, rsn, ex) : checks
        return new(conv, Int(sweeps), res, rsn, ex, cs)
    end
end

Base.:(==)(a::ConvergenceReport, b::ConvergenceReport) =
    a.converged == b.converged && a.sweeps == b.sweeps && isequal(a.residual, b.residual) &&
    a.reason == b.reason && a.exact == b.exact && a.checks == b.checks
Base.hash(r::ConvergenceReport, h::UInt) =
    hash(r.checks, hash(r.exact, hash(r.reason, hash(r.residual, hash(r.sweeps,
        hash(r.converged, hash(:ConvergenceReport, h)))))))

LenticulumCore.property_checks(r::ConvergenceReport) = r.checks

function _default_convergence_checks(converged::Bool, res::Float64, reason::String, exact::Bool)
    contradictory_res = converged && !isfinite(res)
    fp_status = contradictory_res ? :unknown : (converged ? :verified : (isfinite(res) ? :violated : :unknown))
    fp_reason = if contradictory_res
        "manual report claims converged with nonfinite residual ($res); fixed point is unknown"
    elseif !isempty(reason)
        reason
    elseif converged
        "manual report marked converged"
    elseif isfinite(res)
        "manual report marked not converged (residual = $res)"
    else
        "manual report has nonfinite residual ($res); convergence unknown"
    end
    ex_status = (exact && converged && isfinite(res)) ? :verified : :unknown
    ex_reason = if ex_status === :verified
        "manual report marked exact"
    elseif exact && !converged
        "manual report claims exact while not converged; marginal exactness is unknown"
    elseif exact && !isfinite(res)
        "manual report claims exact with nonfinite residual ($res); marginal exactness is unknown"
    else
        "marginal exactness not verified by manual report"
    end
    return PropertyCheck[
        PropertyCheck(:fixed_point, fp_status; method = :manual_report, tolerance = nothing,
                      evidence = :caller_report,
                      assumptions = "status taken from caller-constructed ConvergenceReport",
                      reason = fp_reason),
        PropertyCheck(:exact_marginals, ex_status; method = :manual_report, tolerance = nothing,
                      evidence = :caller_report,
                      assumptions = "exact flag taken from caller-constructed ConvergenceReport",
                      reason = ex_reason),
    ]
end

Base.show(io::IO, r::ConvergenceReport) = print(io,
    "ConvergenceReport(", r.converged ? "converged" : "NOT converged",
    " after ", r.sweeps, " sweep(s), residual ", r.residual, "; ", r.reason, ")")

function Base.show(io::IO, ::MIME"text/plain", r::ConvergenceReport)
    show(io, r)
    for c in r.checks
        println(io)
        _show_check_line(io, c)
    end
    return nothing
end

# One tree sweep is a fixed point when every message depends on upstream messages only: belief
# propagation and MixtureReduction() nodes whose messages do not read the target's cavity.
# Expectation-propagation and mean-field messages also read the target side (the cavity, the
# marginals), so those graphs are iterated like any other. (A fixed point, not exactness:
# `_inexact_reasons` decides that.)
"""
    message_uses_cavity(factor) -> Bool

Whether the factor's variable-bound messages read the target's cavity — the `prior` argument of
[`factor_message`](@ref), the other messages into the target channel. `false` by default; a
belief-propagation message that linearises at the cavity (a `NonlinearFactor` going backwards,
say) declares `true`.

A message independent of the target cavity makes one tree sweep a fixed point
([`propagate!`](@ref)); a message that reads the cavity need not be, and such a tree is iterated
and checked like any other graph.
"""
message_uses_cavity(factor) = false

_tree_exact(g::FactorGraph) =
    all(f -> (f.rule isa BeliefPropagation || f.rule isa MixtureReduction) && !message_uses_cavity(f.factor), g.factors)

"""
    exact_messages(f) -> Bool

Whether `f`'s belief-propagation messages are the exact sum-product messages for every input it
takes without collapsing it: point, categorical and Gaussian (also flat) messages. `false` by
default, so a factor type is called exact only where it declares so (and has a test against a
closed form); a mixture input is checked separately, at run time. [`propagate!`](@ref) reads it to
decide whether a tree sweep is exact (P13, `Bethe Free Energy.md`, "What exact requires").
"""
exact_messages(f) = false

"""
    repeatable_messages(f) -> Bool

Whether probing `factor_message` and the factor's other variable-bound message methods with
the same inputs, parameters and state returns the same value bit for bit and mutates nothing
a later probe reads. A method returning updated state without mutating its inputs can qualify.
Any user functions called during a probe must be pure. This excludes consuming RNG draws and
mutating parameters, state or a cache that affects a later probe. `false` by default.
[`ResidualSchedule`](@ref) can keep its queue between sweeps and [`FloodingSchedule`](@ref)
can compute messages in parallel only when every factor opts in. Opted-in methods must be
safe to call concurrently with the same factor data, parameters and state.
"""
repeatable_messages(f) = false

# Why one tree sweep, a fixed point, does not give the exact marginals; empty when it does. Read
# from the store after the sweep: a factor counts if it sends a message (an edge that emits), and a
# mixture it receives on one edge counts if it sends on another (the message rules collapse a
# mixture input to its moments, or project it). Mixtures that meet at a variable are multiplied
# exactly and are not a reason.
function _inexact_reasons(s::MessageStore, g::FactorGraph)
    why = String[]
    for (fid, node) in enumerate(g.factors)
        es = g.edges_of_factor[fid]
        emitting = [e for e in es if emits(g.edges[e].direction)]
        isempty(emitting) && continue
        if node.rule isa MixtureReduction
            push!(why, "node :$(node.name) reduces mixtures (MixtureReduction)")
            continue
        end
        exact_messages(node.factor) ||
            push!(why, "node :$(node.name) ($(nameof(typeof(node.factor)))) does not declare exact messages")
        for e in es
            has_to_factor(s, e) || continue
            _belief(s.to_factor, e) isa LenticulumCore.MixtureBelief || continue
            any(!=(e), emitting) || continue
            push!(why, "node :$(node.name) receives a mixture on :$(g.edges[e].channel) and collapses it")
        end
    end
    return why
end

"""
    propagate!(store, g, sched, ps, st; maxsweeps = 100, tol = 1e-8, damping = 0.0,
               criterion = _default_criterion(sched))
        -> (ConvergenceReport, st)

Run the schedule to convergence, or to `maxsweeps`.

For a [`TreeSchedule`](@ref) (or [`ChainSchedule`](@ref) / grouped tree schedule) without
damping, on an acyclic graph (tree or forest) whose schedule covers every legal task in valid
dependency order and whose nodes use [`BeliefPropagation`](@ref) or [`MixtureReduction`](@ref)
without reading the target's cavity ([`message_uses_cavity`](@ref)), one sweep is enough: it is
the fixed point (provided every stored message is finite), and the loop stops after one. A
hand-built `TreeSchedule` on a loopy graph, or one that omits tasks or orders them against
dependencies, is iterated and checked instead. The report calls it **exact** (`report.exact`)
only when nothing approximated: every node that sends a message declares [`exact_messages`](@ref),
none is a `MixtureReduction` node, no factor received a mixture on one edge and sent on
another (it collapses the mixture to its moments), and rounding is estimated to have moved no Gaussian
mean by more than $(_ROUNDING_TOL) of its standard deviations and no covariance by more than that
fraction; otherwise `reason` names each of these. A message whose rounding is not estimated (neither
Gaussian, categorical nor a small mixture) also leaves exactness unknown. Lost digits also give a warning, once per graph. That
matters when a noise is very small beside other uncertainty or beside the values themselves
(`rounding.md`); [`kalman_smoother`](@ref) or a wider number type helps there.
[`ExpectationPropagationRule`](@ref) and [`MeanField`](@ref) messages also depend on the target's
side, so such graphs are iterated. With damping a tree schedule is iterated and checked like any
other, since a damped sweep keeps part of each previously stored message. For loopy graphs there
is no guarantee: see `Loopy Message Passing.md`.

`damping ∈ [0,1)` mixes each new message with the previous one
(`0` = none, higher = more inertia), the standard remedy for oscillation. Damping only
applies where [`can_damp`](@ref) is true; elsewhere it is a no-op. Callers can inspect
`can_damp`; the convergence report does not automatically record unsupported damping.

`criterion` is what must change by at most `tol` between sweeps: `:messages` (the largest
[`belief_distance`](@ref) of a sweep's messages to the ones they replace) or `:marginals` (the
largest change of a variable's marginal, compared by moments: means and covariances, and the
weights of a mixture or a categorical). `:marginals` needs two sweeps in a row within the bound:
a marginal reads only the messages to its variable, and a sweep can change messages to factors
alone (flooding from an empty store does on its second sweep), which reach the marginals one sweep
later (I22). A `ResidualSchedule` that covers only part of the tasks per sweep (`maxtasks`) also
needs, under `:marginals`, every pending message residual within the bound when it stops (I24).
Messages of mixtures with very narrow components have a rounding floor in natural parameters that their moments do not, so hybrid graphs default to
`:marginals` ([`hybrid_schedule`](@ref)).

`rtol > 0` makes the criterion relative (P9): a message, or a marginal, has converged when each
group of its parameters changed by at most `tol + rtol·s`, with `s` the size of that group
([`relative_residual`](@ref): ``\\eta`` and ``\\Lambda`` of a Gaussian message, means and
covariances of a marginal, each against its own largest entry). The absolute bound alone is not
scale-free: a precision of ``10^8`` carries rounding of about ``10^{-8}`` and never meets the
default `tol`, and beliefs whose parameters are all about ``10^{-6}`` meet it while still moving
by a percent. With `rtol > 0` the sweeps (the residual schedule's priorities too) and the report
give the residual in units of that bound, and convergence is a residual of at most 1; `tol` is
then the floor for parameters near zero, and `tol = 0` makes the criterion purely relative.
`rtol = 0`, the default, keeps the absolute criterion.
"""
# The keyword checks of `propagate!`, shared with `init(::InferenceProblem, ...)` (C3: a cache is
# checked when it is made, not at its first solve).
function _check_propagate(tol, rtol, damping, criterion)
    d = _primal(damping)
    isfinite(d) && 0 <= d < 1 || throw(ArgumentError("damping must be in [0, 1); got $damping"))
    criterion in (:messages, :marginals) || throw(ArgumentError("criterion must be :messages or :marginals"))
    # Reject NaN / +Inf tolerances and negative rtol. Negative absolute tol with rtol == 0 is
    # kept for callers forcing a fixed sweep count (e.g. parallel_flooding.jl), and produces
    # `:fixed_point => :unknown` rather than claiming convergence or a bound violation.
    t = _primal(tol)
    rt = _primal(rtol)
    isfinite(rt) && rt >= 0 || throw(ArgumentError("rtol must be finite and non-negative; got $rtol"))
    (isnan(t) || t == Inf) && throw(ArgumentError("tol must not be NaN or Inf; got $tol"))
    rt > 0 && !(isfinite(t) && t >= 0) && throw(ArgumentError("with rtol > 0, tol must be finite and non-negative; got $tol"))
    return nothing
end

# An undirected bipartite graph is a forest (acyclic) iff |V| + |F| - |E| == number of components.
function _is_acyclic(g::FactorGraph)
    nv, nf = nvariables(g), nfactors(g)
    nv + nf == 0 && return true
    seen = falses(nv + nf)
    comps = 0
    queue = Int[]
    for start in 1:(nv + nf)
        seen[start] && continue
        comps += 1
        seen[start] = true
        empty!(queue)
        push!(queue, start)
        qi = 1
        while qi <= length(queue)
            u = queue[qi]; qi += 1
            if u <= nv
                for ei in g.edges_of_variable[u]
                    w = nv + g.edges[ei].factor
                    if !seen[w]; seen[w] = true; push!(queue, w); end
                end
            else
                for ei in g.edges_of_factor[u - nv]
                    w = g.edges[ei].variable
                    if !seen[w]; seen[w] = true; push!(queue, w); end
                end
            end
        end
    end
    return nv + nf - nedges(g) == comps
end

# Whether `sched` is a valid one-sweep tree schedule on `g`: `g` is acyclic, every task is legal,
# every task runs only after all other legal incoming messages to its source node, and every legal
# task of `g` is executed.
function _valid_tree_schedule(sched::AbstractSchedule, g::FactorGraph)
    _is_acyclic(g) || return false
    ne = nedges(g)
    sent_tv = falses(ne)
    sent_tf = falses(ne)
    for t in tasks(sched)
        (1 <= t.edge <= ne && islegal(g, t)) || return false
        e = g.edges[t.edge]
        if t.kind === :to_factor
            for e2 in g.edges_of_variable[e.variable]
                e2 == t.edge && continue
                emits(g.edges[e2].direction) && !sent_tv[e2] && return false
            end
            sent_tf[t.edge] = true
        else
            for e2 in g.edges_of_factor[e.factor]
                e2 == t.edge && continue
                absorbs(g.edges[e2].direction) && !sent_tf[e2] && return false
            end
            sent_tv[t.edge] = true
        end
    end
    for ei in 1:ne
        d = g.edges[ei].direction
        emits(d) && !sent_tv[ei] && return false
        absorbs(d) && !sent_tf[ei] && return false
    end
    return true
end

# Whether a schedule updates every message of `g` that something reads. A mean-field node reads marginals, not
# the messages sent to it (`_dependents!`), so those may be left out, as `hybrid_schedule` does. Every schedule is
# asked for its `tasks`, whatever its type, since each can be built by hand; one without a method is not known to
# cover the graph. A ResidualSchedule draws from all tasks (`_max_pending` checks a partial one). This decides
# what `:fixed_point` can claim, not `converged`: a hand-written sweep may leave out messages that an earlier
# sweep has set, such as those of the data (L-013).
_covers_all_tasks(::ResidualSchedule, ::FactorGraph) = true
function _covers_all_tasks(sched::AbstractSchedule, g::FactorGraph)
    applicable(tasks, sched) || return false
    ne = nedges(g)
    seen_tv = falses(ne)
    seen_tf = falses(ne)
    for t in tasks(sched)
        (1 <= t.edge <= ne && islegal(g, t)) || continue
        t.kind === :to_variable ? (seen_tv[t.edge] = true) : (seen_tf[t.edge] = true)
    end
    for ei in 1:ne
        d = g.edges[ei].direction
        emits(d) && !seen_tv[ei] && return false
        absorbs(d) && !seen_tf[ei] && !(g.factors[g.edges[ei].factor].rule isa MeanField) && return false
    end
    return true
end

# Whether a stored belief is known to be finite, asked before a report verifies anything: `true`, `false`, or `missing`
# for a type that has no method here, whose numbers nobody has looked at (LP-132). A package that defines a belief type
# adds a method. Zero-probability categorical entries and zero-weight mixture components legitimately have logp = -Inf,
# so log-space vectors allow -Inf as long as no entry is NaN/+Inf and at least one entry is finite.
_valid_logp(v) = !isempty(v) &&
    all(x -> (p = _primal(x); !isnan(p) && p != Inf), v) &&
    any(x -> isfinite(_primal(x)), v)
_belief_finite(_) = missing
_belief_finite(::LenticulumCore.TrivialBelief) = true
_belief_finite(b::LenticulumCore.GaussianBelief) = _entries_finite(b.η) && _entries_finite(b.Λ)
_belief_finite(b::LenticulumCore.DiracBelief) = _entries_finite(b.value)
# The constructor checks the weights, but the belief keeps the caller's vector, which can change.
function _belief_finite(b::LenticulumCore.SampleBelief)
    w = b.weights
    w === nothing || (_entries_finite(w) === true && all(x -> _primal(x) >= 0, w) && any(x -> _primal(x) > 0, w)) || return false
    return _entries_finite(b.samples)
end
_belief_finite(b::LenticulumCore.CategoricalBelief) = _valid_logp(b.logp)
_belief_finite(b::LenticulumCore.ExtendedGaussian) =
    _entries_finite(b.μ) && _entries_finite(b.Σ) && _entries_finite(b.D)
_belief_finite(b::LenticulumCore.MixtureBelief) = _valid_logp(b.logw) && all(_belief_finite, b.components)

# The same for a value: numbers, the containers of them, and labels. `all` over values that are `missing` is `missing`
# unless one is `false`.
_entries_finite(_) = missing
_entries_finite(x::Number) = isfinite(_primal(x))
_entries_finite(::Union{Symbol,AbstractString,AbstractChar,Enum,Nothing}) = true
_entries_finite(x::AbstractArray{<:Number}) = all(y -> isfinite(_primal(y)), x)
_entries_finite(x::Union{AbstractArray,Tuple}) = all(_entries_finite, x)
_entries_finite(x::NamedTuple) = all(_entries_finite, values(x))

_edge_name(g::FactorGraph, ei::Int) = "factor :$(factornode(g, g.edges[ei].factor).name) on :$(g.edges[ei].channel)"

# The worst that stands against the stored messages, as `(kind, a sentence)`, or `nothing`: `:missing`, a required message
# that is not there; `:nonfinite`; `:unread`, one that is not known to be finite. Every path of `propagate!` asks it before
# it verifies anything (LP-132). Required is every legal message except those to a mean-field node, which reads marginals;
# with `required = false` only those present are looked at (incremental inference).
function _message_defect(s::MessageStore, g::FactorGraph; required::Bool = true)
    unread = nothing
    for ei in 1:nedges(g)
        d = g.edges[ei].direction
        for (msgs, legal, way) in ((s.to_variable, emits(d), "from"), (s.to_factor, absorbs(d), "to"))
            b = _belief(msgs, ei)
            if b === nothing
                (required && legal) || continue
                way == "to" && g.factors[g.edges[ei].factor].rule isa MeanField && continue
                return :missing, "the message $way $(_edge_name(g, ei)) is missing"
            end
            known = _belief_finite(b)
            known === false && return :nonfinite, "the message $way $(_edge_name(g, ei)) is not finite"
            known === true || unread !== nothing ||
                (unread = "the message $way $(_edge_name(g, ei)) is a $(nameof(typeof(b))), which is not known to be finite")
        end
    end
    return unread === nothing ? nothing : (:unread, unread)
end

# The edges whose message to the variable may be one that a skipped update kept: those of a rule that
# skips, and those that the last sweep did not commit (a factor of any rule that returned `nothing`).
_maybe_skipped(s::MessageStore, g::FactorGraph, sched) =
    [ei for ei in 1:nedges(g) if emits(g.edges[ei].direction) &&
        (g.factors[g.edges[ei].factor].rule isa ExpectationPropagationRule || _iteration(s.to_variable, ei) != s.iteration)]
# A residual sweep also leaves settled messages uncommitted. A queue kept from it tells them apart:
# the key of a skipped update is negative, and the keys in `dirty` are out of date.
function _maybe_skipped(s::MessageStore, g::FactorGraph, sched::ResidualSchedule)
    mem = get(sched.memory, s, nothing)
    mem === nothing && return invoke(_maybe_skipped, Tuple{MessageStore,FactorGraph,Any}, s, g, sched)
    dirty = BitSet(mem.dirty)
    return [t.edge for (i, t) in enumerate(all_tasks(g)) if t.kind === :to_variable && (mem.heap.res[i] < 0 || i in dirty)]
end

# The updates that are skipped at the store as it stands, as a sentence, or `nothing`. A kept message
# is unchanged by a sweep, but it is not what its factor would send, so no fixed point is verified
# (LP-132). Asked once, when a run has settled, by probing without a commit every edge whose update can
# have been skipped (`_maybe_skipped`), so a graph without such edges is not evaluated again. An update that the last sweep
# left out and that now gives a message (its factor's state has changed) counts too, unless the message is within `bound`.
function _skipped_updates(s::MessageStore, g::FactorGraph, @nospecialize(ps), @nospecialize(st), sched, damping, bound::Real)
    count, example, moved = 0, 0, 0
    ips, ist = _indexed(ps), _readonly(_statebuffer(st))
    for ei in _maybe_skipped(s, g, sched)
        res, skipped = try
            r = _step!(s, g, to_variable_task(ei), ips, ist; damping, commit = false)
            _primal(r[2]), r[4]
        catch err
            err isa InterruptException && rethrow()
            return "the update of $(_edge_name(g, ei)) cannot be computed from the stored messages ($(nameof(typeof(err))))"
        end
        if skipped
            count += 1
            example == 0 && (example = ei)
        elseif moved == 0 && _iteration(s.to_variable, ei) != s.iteration && !(res <= bound)
            moved = ei
        end
    end
    count == 0 || return "$count update$(count == 1 ? " is" : "s are") skipped and the edge keeps an old message, for example $(_edge_name(g, example))"
    moved == 0 && return nothing
    return "the last sweep left out the update of $(_edge_name(g, moved)), which would now change the message"
end

function propagate!(s::MessageStore, g::FactorGraph, sched::AbstractSchedule, ps, st;
                    maxsweeps::Int = 100, tol::Real = 1e-8, rtol::Real = 0.0, damping::Real = 0.0,
                    record = nothing, criterion::Symbol = _default_criterion(sched))
    _check_propagate(tol, rtol, damping, criterion)
    _check_parameter_keys(g, ps)
    # Undamped, one tree sweep is exact when the graph is acyclic, the schedule covers every legal
    # task in valid dependency order, and no message reads the target's cavity. Damping keeps part
    # of each stored message, and an incomplete, misordered or loopy TreeSchedule has no one-sweep
    # guarantee: iterate and check like any schedule.
    if _one_sweep(sched) && iszero(damping) && _tree_exact(g) && _valid_tree_schedule(sched, g)
        lost = Threads.Atomic{Bool}(false)               # set by a sweep that saw its own digits go (`_chain_warn`)
        _, st = Base.ScopedValues.with(() -> sweep!(s, g, sched, ps, st; damping), _SWEEP_LOST => lost)
        sname = nameof(typeof(sched))
        defect = _message_defect(s, g)
        if defect !== nothing && defect[1] !== :unread
            kind, which = defect
            missed = kind === :missing
            fp = PropertyCheck(:fixed_point, :unknown; method = :tree_sweep, tolerance = 0.0,
                evidence = :message_store,
                assumptions = "acyclic tree graph, undamped one-sweep schedule ($sname); every message must be stored and finite",
                reason = "after one tree sweep $which; fixed point cannot be verified")
            ex = PropertyCheck(:exact_marginals, :unknown; method = :exact_messages_audit,
                tolerance = nothing, evidence = :graph_and_store,
                assumptions = "tree exactness requires every message, and finite ones",
                reason = "after one tree sweep $which; marginal exactness is unknown")
            return ConvergenceReport(false, 1, missed ? Inf : NaN,
                "tree schedule: after one sweep $which", false,
                PropertyCheck[fp, ex]), st
        end
        why = _inexact_reasons(s, g)
        # exact in exact arithmetic is not enough (LP-130)
        rounding = _rounding_reason(s, g, lost[], _chain_edges(sched))
        rounding === nothing || push!(why, rounding)
        skips = defect === nothing ? _skipped_updates(s, g, ps, st, sched, damping, 0.0) : defect[2]
        skips === nothing || push!(why, skips)
        fp = PropertyCheck(:fixed_point, skips === nothing ? :verified : :unknown; method = :tree_sweep, tolerance = 0.0,
            evidence = :graph_structure,
            assumptions = "acyclic graph, complete dependency-ordered undamped schedule ($sname), BeliefPropagation/MixtureReduction without cavity-reading messages, finite messages",
            reason = skips === nothing ? "one undamped tree sweep reaches the message fixed point" :
                "one undamped tree sweep has settled, but $skips")
        if isempty(why)
            ex = PropertyCheck(:exact_marginals, :verified; method = :exact_messages_audit,
                tolerance = _ROUNDING_TOL, evidence = :graph_and_store,
                assumptions = "acyclic topology, valid one-sweep schedule, undamped BeliefPropagation, all emitting factors declare exact_messages, no collapsed MixtureBelief; assumes declared factors are exact on encountered input beliefs; the tolerance bounds the estimated rounding (a mean in its standard deviations, a covariance relative), which does not see what a message itself has dropped as zero",
                reason = "tree schedule: one sweep is exact")
            return ConvergenceReport(true, 1, 0.0, "tree schedule: one sweep is exact", true,
                PropertyCheck[fp, ex]), st
        end
        joined = join(why, "; ")
        ex = PropertyCheck(:exact_marginals, :unknown; method = rounding === nothing ? :exact_messages_audit : :rounding_estimate,
            tolerance = rounding === nothing ? nothing : _ROUNDING_TOL, evidence = :graph_and_store,
            assumptions = "tree exactness requires exact_messages on every emitting factor, no MixtureReduction, no collapsed MixtureBelief, and an estimated rounding below the tolerance",
            reason = (skips === nothing ? "one sweep is a fixed point, but exact" : "exact") * " marginals are not verified: " * joined)
        return ConvergenceReport(true, 1, 0.0,
            (skips === nothing ? "tree schedule: one sweep is the fixed point, not exact: " :
                "tree schedule: one sweep has settled, not exact: ") * joined, false,
            PropertyCheck[fp, ex]), st
    end
    rtol > 0 || return _iterate!(s, g, sched, ps, st, maxsweeps, tol, nothing, damping, record, criterion)
    t = (Float64(_primal(tol)), Float64(_primal(rtol)))
    return Base.ScopedValues.with(_RELATIVE_TOL => t) do
        _iterate!(s, g, sched, ps, st, maxsweeps, tol, t, damping, record, criterion)
    end
end

# The sweeps of `propagate!` until the residual meets the bound: `tol` (absolute), or 1 when `rel`
# is `(tol, rtol)` and the sweeps report residuals in units of their bounds (`_RELATIVE_TOL`).
function _iterate!(s, g, sched, ps, st, maxsweeps, tol, rel, damping, record, criterion)
    res = pending = Inf
    margs = criterion === :marginals ? _all_marginals(s, g) : nothing
    quiet = 0           # consecutive sweeps whose residual met the bound (I22)
    bound = rel === nothing ? _primal(tol) : 1.0
    sweeps_budget = max(0, maxsweeps)
    # A residual sweep with `maxtasks` below the number of tasks commits only part of the
    # messages, possibly only messages to factors, so quiet marginals say nothing about the rest
    # (I24, LP-052). Under `:marginals` it must also leave every pending message residual within
    # the bound, which makes the stop a fixed point of the messages as well. The sweep's residual
    # is at least its first update, the largest pending residual at its start: a cheap filter.
    # The sweep's own updates can raise residuals after that (LP-054 F1), so the stop is checked
    # against the queue's current top or with one scan of every task.
    partial = criterion === :marginals && sched isa ResidualSchedule && sched.maxtasks < length(all_tasks(g))
    for i in 1:sweeps_budget
        res, st = sched isa ResidualSchedule ?
            sweep!(s, g, sched, ps, st; damping, record) : sweep!(s, g, sched, ps, st; damping)
        pending = _primal(res)
        if criterion === :marginals
            new = _all_marginals(s, g)
            res = rel === nothing ?
                maximum(v -> _moment_distance(margs[v], new[v]), eachindex(new); init = 0.0) :
                maximum(v -> _moment_residual(margs[v], new[v], rel[1], rel[2]), eachindex(new); init = 0.0)
            margs = new
        end
        # Convergence is decided on the primal value: a dual's comparisons break ties by its
        # partials, and the report holds a Float64 (I23). Nonfinite residuals never converge.
        res = _primal(res)
        partial && (res = max(res, pending))
        quiet = (isfinite(res) && isfinite(bound) && bound >= 0 && res <= bound) ? quiet + 1 : 0
        # A marginal reads only the messages to its variable. A sweep can change messages to
        # factors and leave every marginal as it was (flooding's second sweep from an empty store:
        # the priors have reached the variables, but not yet the factors that pass them on); the
        # change reaches the marginals one sweep later. So `:marginals` needs two quiet sweeps in
        # a row (I22); `:messages` sees every message and needs one.
        if quiet >= (criterion === :marginals ? 2 : 1)
            if partial
                p = _max_pending(s, g, ps, st, damping, sched)
                res = max(res, p)
                (isfinite(p) && p <= bound) || continue
            end
            defect = _message_defect(s, g)
            if criterion === :messages && defect !== nothing && defect[1] === :nonfinite
                res, quiet = NaN, 0         # two equal infinite points are at distance 0, and not converged
                continue
            end
            what = !partial ? (criterion === :marginals ? "marginals changed, in two sweeps in a row, by less than " : "residual below ") :
                "marginals changed, in two sweeps in a row, and every pending message residual (partial residual sweeps), by less than "
            reason = what * (rel === nothing ? "tol" : "tol + rtol·scale (residual in units of that bound)")
            doubt = defect === nothing ? _unsettled(s, g, ps, st, sched, damping, pending, bound) : defect[2]
            checks = _iterated_checks(true, i, sweeps_budget, res, bound, quiet, reason, sched, tol, rel, damping, criterion, partial, g, doubt)
            return ConvergenceReport(true, i, res, reason, false, checks), st
        end
    end
    reason = if sweeps_budget == 0
        "maxsweeps is $maxsweeps: no sweeps ran, so convergence cannot be verified"
    elseif rel === nothing && _primal(tol) < 0
        "negative tolerance ($(Float64(_primal(tol)))) disables the stopping check; ran $sweeps_budget sweep(s)"
    elseif isfinite(res)
        (criterion === :marginals && quiet == 1 && res <= bound) ?
            "hit maxsweeps after 1 quiet marginal sweep; two consecutive quiet sweeps are required" :
            "hit maxsweeps"
    else
        "residual is $res: convergence cannot be verified (no `belief_distance` method, nonfinite belief, or an edge whose update is skipped and that has no message; see messages.md). Ran to maxsweeps rather than claim success."
    end
    checks = _iterated_checks(false, sweeps_budget, sweeps_budget, res, bound, quiet, reason, sched, tol, rel, damping, criterion, partial, g, nothing)
    return ConvergenceReport(false, sweeps_budget, res, reason, false, checks), st
end

# What keeps a settled run whose messages are all there and finite from a verified fixed point, as a sentence, or
# `nothing` (LP-132).
function _unsettled(s, g, @nospecialize(ps), @nospecialize(st), sched, damping, pending::Real, bound::Real)
    # `:marginals` alone leaves one: a message that is new, or has no distance, and moved no marginal.
    isfinite(pending) || return "the last sweep's message residual is $pending"
    return _skipped_updates(s, g, ps, st, sched, damping, bound)
end

function _iterated_checks(converged::Bool, sweeps::Int, maxsweeps::Int, res::Real, bound::Real, quiet::Int,
                          reason::String, sched::AbstractSchedule, tol, rel, damping, criterion::Symbol,
                          partial::Bool, g::FactorGraph, doubt::Union{Nothing,String})
    sname = nameof(typeof(sched))
    check_tol = rel === nothing ? Float64(_primal(tol)) : (atol = rel[1], rtol = rel[2])
    fp_method = partial ? :iterated_partial_residual :
        (criterion === :marginals ? :iterated_marginal_residual : :iterated_message_residual)
    fp_evidence = partial ? :marginal_and_pending_residual :
        (criterion === :marginals ? :marginal_diff : :message_residual)
    bound_desc = rel === nothing ? "absolute tol = $(Float64(_primal(tol)))" :
        "relative tol = (atol = $(rel[1]), rtol = $(rel[2]))"
    damp_val = Float64(_primal(damping))
    damp_desc = iszero(damp_val) ? "undamped" : "damping = $damp_val (undamped step res / (1 - damping) checked)"
    crit_desc = partial ? "two consecutive quiet marginal sweeps plus pending residual queue check" :
        (criterion === :marginals ? "two consecutive quiet marginal sweeps" : "message residual per sweep")
    fp_assumptions = "iterated schedule ($sname, $damp_desc) checked by $crit_desc with $bound_desc"
    rval = Float64(_primal(res))
    bval = Float64(_primal(bound))
    fp = if maxsweeps == 0
        PropertyCheck(:fixed_point, :unknown; method = :none, tolerance = check_tol,
                      evidence = :none, assumptions = fp_assumptions, reason = reason)
    elseif rel === nothing && _primal(tol) < 0
        PropertyCheck(:fixed_point, :unknown; method = :none, tolerance = check_tol,
                      evidence = :none, assumptions = fp_assumptions, reason = reason)
    elseif !isfinite(rval)
        PropertyCheck(:fixed_point, :unknown; method = fp_method, tolerance = check_tol,
                      evidence = fp_evidence, assumptions = fp_assumptions, reason = reason)
    elseif converged
        undamped = iszero(damp_val) ? rval : rval / (1.0 - damp_val)
        if !iszero(damp_val) && !(undamped <= bval)
            PropertyCheck(:fixed_point, :unknown; method = fp_method, tolerance = check_tol,
                          evidence = fp_evidence, assumptions = fp_assumptions,
                          reason = "damped residual ($rval) met bound, but implied undamped change ($undamped) exceeds bound ($bval) under damping = $damp_val")
        elseif !_covers_all_tasks(sched, g)
            PropertyCheck(:fixed_point, :unknown; method = fp_method, tolerance = check_tol,
                          evidence = fp_evidence, assumptions = fp_assumptions,
                          reason = "$reason, but the schedule leaves out messages that others read, and these were not checked")
        elseif doubt !== nothing
            PropertyCheck(:fixed_point, :unknown; method = fp_method, tolerance = check_tol,
                          evidence = fp_evidence, assumptions = fp_assumptions,
                          reason = "$reason, but $doubt")
        else
            PropertyCheck(:fixed_point, :verified; method = fp_method, tolerance = check_tol,
                          evidence = fp_evidence, assumptions = fp_assumptions,
                          reason = "$reason (sweeps = $sweeps, residual = $rval)")
        end
    elseif criterion === :marginals && quiet == 1 && rval <= bval
        PropertyCheck(:fixed_point, :unknown; method = fp_method, tolerance = check_tol,
                      evidence = fp_evidence, assumptions = fp_assumptions,
                      reason = "hit maxsweeps = $maxsweeps after 1 quiet marginal sweep (residual = $rval <= $bval); two consecutive quiet sweeps are required to verify convergence")
    else
        PropertyCheck(:fixed_point, :violated; method = fp_method, tolerance = check_tol,
                      evidence = fp_evidence, assumptions = fp_assumptions,
                      reason = "hit maxsweeps = $maxsweeps with residual = $rval above stopping bound ($bval)")
    end
    ex_reason = converged ?
        "iterated schedule ($sname) settled, but marginal exactness is unchecked" :
        "propagation did not converge; marginal exactness is unchecked"
    ex = PropertyCheck(:exact_marginals, :unknown; method = :none, tolerance = nothing,
                       evidence = :none,
                       assumptions = "iterated schedules check only fixed-point residual, not marginal exactness",
                       reason = ex_reason)
    return PropertyCheck[fp, ex]
end

# The largest residual of a task that could be committed now, without committing it (I24).
function _max_pending(s::MessageStore, g::FactorGraph, @nospecialize(ps), @nospecialize(st), damping,
                      sched::ResidualSchedule)
    mem = sched.reuse ? _take_residual_memory!(sched, s, g, ps, st, damping) : nothing
    if mem !== nothing
        ts = all_tasks(g)
        vix, fix = _residual_task_indices(g, ts)
        ips, ist = _indexed(ps), _readonly(_statebuffer(st))
        probe(t) = (r = _step!(s, g, t, ips, ist; damping, commit = false); _queue_key(r[2], r[4]))
        dirty = _external_residual_writes!(mem.dirty, mem, s, g, vix, fix)
        h = _repair_residual_heap(mem.heap, dirty, s, ts, probe)
        _save_residual_memory!(sched, s, g, ps, st, damping, h, dirty)
        # The old pending scan propagates NaNs even though the queue cannot select them.
        h.nans == 0 && return h.blocked > 0 ? Inf : max(0.0, h.res[first(h.heap)])
    end
    return _max_pending(s, g, ps, st, damping)
end

function _max_pending(s::MessageStore, g::FactorGraph, ps, st, damping)
    m = 0.0
    ps, st = _indexed(ps), _statebuffer(st)
    for t in all_tasks(g)
        res = _step!(s, g, t, ps, _readonly(st); damping, commit = false)[2]
        m = max(m, _primal(res))            # a skipped update counts with the residual of what its edge holds
    end
    return m
end

"""
    infer!(g, sched, ps, st; kwargs...) -> (marginals::NamedTuple, report, st, store)

Convenience: fresh store, propagate, read out every variable's marginal. The store is returned
for the free energy and the gradients. It is [`solve`](@ref) on an [`InferenceProblem`](@ref):
`infer!(g, sched, ps, st; kw...) = solve(InferenceProblem(g, ps, st), sched; kw...)`, with the
same return value. Reverse-mode replay supports sequential, tree, forward-backward, flooding
and residual schedules. A plate, hybrid or grouped schedule raises `ArgumentError`. For an envelope
gradient at converged beliefs use `free_energy_gradient` without a schedule.
"""
infer!(g::FactorGraph, sched::AbstractSchedule, ps, st; kwargs...) =
    solve(InferenceProblem(g, ps, st), sched; kwargs...)

# --- The problem/cache form of inference (Q11c, C8) -------------------------

# What a schedule keeps per store, dropped by `reinit!(cache; reset = true)` (Codex's review of
# Q11c, finding 6). Only `AndersonSchedule` keeps anything (its method is in `anderson.jl`).
_forget!(::AbstractSchedule, store) = nothing
_forget!(sched::ResidualSchedule, store) = (delete!(sched.memory, store); nothing)
#
# `init`, `solve!`, `solve` and `step!` are CommonSolve's verbs (not re-exported); the problem
# and cache types are ours. `init` builds the message store and holds the keywords `solve!`
# passes to `propagate!`; `solve!` is today's `propagate!` on the cache's store, so its results
# are bitwise the same. `reinit!` is the only way to change the cache's `ps`/`st`: it clears the
# messages (keeping the pins) with `reset = true`, or keeps them as a warm start with
# `reset = false`.

"""
    InferenceProblem(g, ps, st)

Message passing on `g` with parameters `ps` and states `st`, run to a fixed point by a
schedule: the problem [`init`](@ref) and [`solve!`](@ref) take, with the schedule as the
algorithm. `solve(InferenceProblem(g, ps, st), sched; kw...)` is [`infer!`](@ref).
"""
struct InferenceProblem{G,P,S}
    g::G
    ps::P
    st::S
end

"""
    InferenceCache

The cache `init(InferenceProblem(g, ps, st), sched; kw...)` builds: the [`MessageStore`](@ref)
(a fresh one), the schedule, the keywords `solve!` passes to [`propagate!`](@ref), and the
current `ps`/`st`. `solve!(cache)` runs the propagation on the cache's store — the store is
mutated in place, so a caller that keeps its messages copies them; `marginals(cache)` reads
every variable's marginal; `reinit!(cache; ps, st, reset)` replaces the data.

Not safe to use from several tasks at once; give each task its own.
"""
mutable struct InferenceCache{G,SCH}
    g::G
    sched::SCH
    store::MessageStore
    ps
    st
    maxsweeps::Int
    tol::Real
    rtol::Real
    damping::Real
    criterion::Symbol
    record
end

"""
    init(problem::InferenceProblem, sched::AbstractSchedule; maxsweeps = 100, tol = 1e-8,
         rtol = 0.0, damping = 0.0, record = nothing, criterion = _default_criterion(sched))
        -> InferenceCache

Build the cache for `problem` run by `sched`: a fresh `MessageStore(g)` and the keywords, with
the same defaults as [`propagate!`](@ref), checked here as `propagate!` checks them.
"""
function init(prob::InferenceProblem, sched::AbstractSchedule;
              maxsweeps::Int = 100, tol::Real = 1e-8, rtol::Real = 0.0, damping::Real = 0.0,
              record = nothing, criterion::Symbol = _default_criterion(sched))
    _check_propagate(tol, rtol, damping, criterion)
    return InferenceCache(prob.g, sched, MessageStore(prob.g), prob.ps, prob.st,
        maxsweeps, tol, rtol, damping, criterion, record)
end

"""
    solve!(cache::InferenceCache) -> (ConvergenceReport, st)

Run the cache's schedule to convergence, or to `maxsweeps`: today's [`propagate!`](@ref) on the
cache's store, with the cache's `ps`/`st` and keywords. The store is mutated in place, and the
returned states replace the cache's `st`.
"""
function solve!(cache::InferenceCache)
    report, st = propagate!(cache.store, cache.g, cache.sched, cache.ps, cache.st;
        maxsweeps = cache.maxsweeps, tol = cache.tol, rtol = cache.rtol,
        damping = cache.damping, record = cache.record, criterion = cache.criterion)
    cache.st = st          # the states thread through: the next solve! starts from them
    return report, st
end

"""
    marginals(cache::InferenceCache) -> NamedTuple

Every variable's marginal, keyed by name, read off the cache's store exactly as [`infer!`](@ref)
builds its return value.
"""
function marginals(cache::InferenceCache)
    g = cache.g
    names = Tuple(v.name for v in g.variables)
    vals = Tuple(marginal(cache.store, g, v.id) for v in g.variables)
    return NamedTuple{names}(vals)
end

"""
    reinit!(cache::InferenceCache; ps = cache.ps, st = cache.st, reset::Bool = true) -> cache

Replace the cache's data for another run of the same graph. `reset = true` (the default) calls
[`reset!`](@ref) on the store — the messages are cleared, the pins ([`pin!`](@ref)) are kept — and
drops what the schedule keeps for this store (an [`AndersonSchedule`](@ref)'s memory and restart
count), so the next `solve!` equals one on a fresh cache with the same pins;
`reset = false` keeps the messages as a warm start, as `fit_em` does with its store.
"""
function reinit!(cache::InferenceCache; ps = cache.ps, st = cache.st, reset::Bool = true)
    reset && (reset!(cache.store); _forget!(cache.sched, cache.store))
    cache.ps = ps
    cache.st = st
    return cache
end

"""
    solve(problem::InferenceProblem, sched::AbstractSchedule; kwargs...)
        -> (marginals::NamedTuple, report, st, store)

`init` a fresh cache, `solve!` it and read the marginals: the problem/cache form of
[`infer!`](@ref), with the same return value.
"""
function solve(prob::InferenceProblem, sched::AbstractSchedule; kwargs...)
    cache = init(prob, sched; kwargs...)
    report, st = solve!(cache)
    return marginals(cache), report, st, cache.store
end
