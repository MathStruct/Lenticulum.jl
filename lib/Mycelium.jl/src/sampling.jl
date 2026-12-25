# ---------------------------------------------------------------------------
# Passing points instead of beliefs: a Rao-Blackwellised Gibbs sampler, and a buffer that keeps
# the samples, weighs them by a filter, forgets old ones, and averages energies and gradients.
#
# The sampled variables (typically the discrete switches) are drawn one at a time from their
# exact conditional; the other variables are never sampled but integrated out by belief
# propagation with the sampled ones pinned (`pin!`). With every sampled variable pinned and the
# rest a tree with closed-form messages, the pinned graph's Bethe free energy is
# −log p(data, pins), so averaging its gradient over posterior samples is Monte Carlo EM.
#
# The averages obey the requirement of `Extending Mycelium.md` §6b: energies are scalarised per
# sample and averaged per graded component, and every factor's residual keeps its mean and full
# covariance (law of total covariance across samples).
#
# See `sampling.md`.
# ---------------------------------------------------------------------------

"""
    sample_belief(rng, belief)

One draw from a belief: the value of a `DiracBelief`, a state (its label, or its index) of a
`CategoricalBelief`, a vector from a proper `GaussianBelief`, and from a `MixtureBelief` a component
by its weight, then a draw from it.
"""
sample_belief(rng, b::LenticulumCore.DiracBelief) = b.value
function sample_belief(rng, b::LenticulumCore.CategoricalBelief)
    p = LenticulumCore.probabilities(b)
    k = min(searchsortedfirst(cumsum(p), rand(rng) * sum(p)), length(p))
    return b.labels === nothing ? k : b.labels[k]
end
function sample_belief(rng, b::GaussianBelief)
    isproper(b) || throw(ArgumentError("cannot sample an improper Gaussian belief"))
    μ, Σ = LenticulumCore.belief_mean(b), LenticulumCore.belief_cov(b)
    device = _first_device((μ, Σ))
    z = _on_device(device, randn(rng, eltype(μ), length(μ)))
    Σ isa LinearAlgebra.Diagonal && return μ .+ sqrt.(Σ.diag) .* z
    C = _symmetric_cholesky(Σ)
    L = device === nothing ? C.L : LenticulumCore._lower_matrix(C)
    return μ + L * z
end
function sample_belief(rng, m::LenticulumCore.MixtureBelief)
    w = LenticulumCore.mixture_weights(m)
    k = min(searchsortedfirst(cumsum(w), rand(rng) * sum(w)), length(w))
    return sample_belief(rng, m.components[k])
end
sample_belief(rng, b) = throw(ArgumentError("no sampler for a $(typeof(b)); a sampled variable needs a \
    Dirac, categorical, proper Gaussian or mixture marginal"))

# --- the sampler -------------------------------------------------------------------------------

"""
    GibbsSampler(g, sampled; schedule = tree_schedule(g), incremental = nothing)

A Gibbs sampler over the variables named in `sampled`. Each update draws one of them from its
conditional given the others: the others are pinned, belief propagation runs over the graph, and
the variable's marginal is that conditional. Variables not in `sampled` are integrated out
(Rao-Blackwellisation), which is exact when the graph without the pinned variables is a tree with
closed-form messages, e.g. a conditional-Gaussian graph with its discrete variables sampled.

**Incremental updates (I38).** On a tree whose one sweep is the fixed point, an update needs only the
messages towards the variable drawn, and of those only the ones a changed pin made stale. With
`incremental = true` the sampler computes just these, on demand, and keeps every other message of
the sweep; a sweep over a chain then costs ``O(T)`` messages instead of ``O(T^2)``. Each message is
the same function of the same inputs as in a full rerun, so the conditionals, and the draws from
one random stream, are those of a full rerun. It requires a [`TreeSchedule`](@ref) over every legal
message of a tree, belief-propagation or mixture-reduction nodes whose messages do not read the
target's cavity, and factors that declare [`repeatable_messages`](@ref). `nothing` (the default)
uses it when these hold. Each pass with nonempty factor state runs in full to preserve the state updates; `false` reruns `schedule` in full for every update.

Blocks of variables are sampled jointly by making them one variable: in a graph of switching
factors, one factor with ``2^B`` outcomes for a block of ``B`` switches. Use [`gibbs_init`](@ref), then
[`gibbs_sweep!`](@ref); keep the samples in a [`SampleBuffer`](@ref).
"""
struct GibbsSampler{G<:FactorGraph,S<:AbstractSchedule}
    graph::G
    sampled::Vector{Int}
    schedule::S
    incremental::Bool
end
GibbsSampler(g::FactorGraph, sampled::Vector{Int}, schedule::AbstractSchedule) =
    GibbsSampler(g, sampled, schedule, _incremental_refusal(g, schedule) === nothing)
function GibbsSampler(g::FactorGraph, sampled; schedule::AbstractSchedule = tree_schedule(g),
                      incremental::Union{Nothing,Bool} = nothing)
    ids = Int[g.variable_index[v] for v in sampled]
    allunique(ids) || throw(ArgumentError("a variable is listed twice in `sampled`"))
    why = _incremental_refusal(g, schedule)
    incremental === true && why !== nothing &&
        throw(ArgumentError("incremental Gibbs updates need a tree whose one sweep is exact: $why"))
    return GibbsSampler(g, ids, schedule, incremental === nothing ? why === nothing : incremental)
end

# Why the incremental updates would not be the full rerun's; `nothing` when they are.
function _incremental_refusal(g::FactorGraph, sched::AbstractSchedule)
    sched isa TreeSchedule || return "the schedule is a $(nameof(typeof(sched))), not a TreeSchedule"
    istree(g) || return "the graph is not a tree"
    _tree_exact(g) ||
        return "a node's rule is not BeliefPropagation or MixtureReduction, or its messages read the target's cavity"
    _repeatable_graph_messages(g) || return "a factor does not declare `repeatable_messages`"
    _tree_order(g, tasks(sched)) || return "the schedule does not compute every legal message once, each after its inputs"
    return nothing
end

# Whether `ts` holds every legal message of the tree exactly once, each after the legal messages it
# is computed from (a variable's other incoming messages, a factor's other inputs), as
# `tree_schedule` orders them: then one in-place sweep is what `_demand!` computes (LP-107).
function _tree_order(g::FactorGraph, ts::AbstractVector{MessageTask})
    legal = all_tasks(g)
    length(ts) == length(legal) || return false
    pos = Dict{MessageTask,Int}()
    for (i, t) in enumerate(ts)
        islegal(g, t) && !haskey(pos, t) || return false
        pos[t] = i
    end
    for (i, t) in enumerate(ts)
        e = g.edges[t.edge]
        if t.kind === :to_factor
            for e2 in g.edges_of_variable[e.variable]
                e2 != t.edge && can_emit(g, e2) && pos[to_variable_task(e2)] > i && return false
            end
        else
            for e2 in g.edges_of_factor[e.factor]
                e2 != t.edge && can_absorb(g, e2) && pos[to_factor_task(e2)] > i && return false
            end
        end
    end
    return true
end

"""
    GibbsState

The sampler's state: a `MessageStore` whose pins are the current points of the sampled variables,
and the number of sweeps so far. [`gibbs_points`](@ref) reads the points by name.

After an incremental sweep the store holds only messages that are current for the pins (the others
are cleared), not a complete run; [`record!`](@ref) reruns inference before it reads the store.

Not safe to use from several tasks at once; give each task its own.
"""
mutable struct GibbsState
    store::MessageStore
    sweeps::Int
end

"The current points of the sampled variables, as a `NamedTuple` keyed by variable name."
gibbs_points(state::GibbsState, sampler::GibbsSampler) =
    NamedTuple{Tuple(sampler.graph.variables[v].name for v in sampler.sampled)}(
        Tuple(state.store.pins[v] for v in sampler.sampled))

# The conditional of one sampled variable given the pins of the others, by a full rerun.
function _conditional!(s::MessageStore, sampler::GibbsSampler, vid::Int, ps, st)
    delete!(s.pins, vid)
    reset!(s)
    _, st = propagate!(s, sampler.graph, sampler.schedule, ps, st)
    return marginal(s, sampler.graph, vid), st
end

# --- incremental updates (I38; `sampling.md`, "Incremental updates") -----------------------------
#
# On a tree, the directed message on an edge depends only on the messages behind it: a variable's
# message to a factor on the pin of the variable, or else on the messages into the variable from its
# other factors; a factor's message to a variable on the messages into the factor on its other edges.
# The store is kept so that a message is present exactly when it is current for the pins: a pin that
# changes clears the messages the variable sent and everything downstream of them, and the messages
# an update needs are computed on demand, behind-first. A cleared message's dependents are cleared
# too, so the clearing stops at the first message already cleared. Stack entries: `+e` the message to
# the variable on edge `e`, `-e` the message to the factor.

# Clear what depends on the pin of `vid`.
function _invalidate_from!(s::MessageStore, g::FactorGraph, vid::Int, stack::Vector{Int})
    for e in g.edges_of_variable[vid]
        has_to_factor(s, e) && push!(stack, -e)
    end
    while !isempty(stack)
        k = pop!(stack)
        if k < 0
            e = -k
            has_to_factor(s, e) || continue
            _put!(s.to_factor, e, nothing, 0)
            for e2 in g.edges_of_factor[g.edges[e].factor]
                e2 != e && has_to_variable(s, e2) && push!(stack, e2)
            end
        else
            e = k
            has_to_variable(s, e) || continue
            _put!(s.to_variable, e, nothing, 0)
            v = g.edges[e].variable
            _pin(s, v) === nothing || continue          # a pinned variable sends its point, whatever it receives
            for e2 in g.edges_of_variable[v]
                e2 != e && has_to_factor(s, e2) && push!(stack, -e2)
            end
        end
    end
    return s
end

# Compute the missing messages into `vid`, and the missing ones behind them. Each message is
# computed by `_step!` from inputs that are all present, as a full tree sweep computes it.
function _demand!(s::MessageStore, g::FactorGraph, vid::Int, ps, st, stack::Vector{Int})
    for e in g.edges_of_variable[vid]
        can_emit(g, e) && !has_to_variable(s, e) && push!(stack, e)
    end
    while !isempty(stack)
        k = stack[end]
        ready = true
        if k > 0
            e = k
            if has_to_variable(s, e)
                pop!(stack); continue
            end
            for e2 in g.edges_of_factor[g.edges[e].factor]
                if e2 != e && can_absorb(g, e2) && !has_to_factor(s, e2)
                    push!(stack, -e2); ready = false
                end
            end
            ready || continue
            pop!(stack)
            _, _, st, _ = _step!(s, g, to_variable_task(e), ps, st)
            has_to_variable(s, e) || _unset_message(g, e)
        else
            e = -k
            if has_to_factor(s, e)
                pop!(stack); continue
            end
            v = g.edges[e].variable
            if _pin(s, v) === nothing
                for e2 in g.edges_of_variable[v]
                    if e2 != e && can_emit(g, e2) && !has_to_variable(s, e2)
                        push!(stack, e2); ready = false
                    end
                end
            end
            ready || continue
            pop!(stack)
            _, _, st, _ = _step!(s, g, to_factor_task(e), ps, st)
        end
    end
    return st
end
# A step that stores nothing (only an expectation-propagation skip does, which the sampler's check
# excludes) would leave the message missing and the loop above waiting for it.
_unset_message(g, e) = throw(ErrorException(
    "incremental Gibbs update: the message of :$(factornode(g, g.edges[e].factor).name) on edge $e was not stored"))

# One pass over the sampled variables, each drawn from its conditional given the current points of
# the others (the later ones still free in `gibbs_init`). The incremental pass starts from an empty
# store, since `ps` and `st` may have changed since the last call, and stamps its messages as the
# one sweep of a full rerun does.
function _gibbs_pass!(s::MessageStore, sampler::GibbsSampler, ps, st, rng::AbstractRNG)
    if !sampler.incremental || !_only_data(sampler.graph, st)
        for vid in sampler.sampled
            b, st = _conditional!(s, sampler, vid, ps, st)
            s.pins[vid] = sample_belief(rng, b)
        end
        return st
    end
    g = sampler.graph
    reset!(s)
    s.iteration = 1
    psi, stb = _indexed(ps), _statebuffer(st)
    stack = Int[]
    for vid in sampler.sampled
        # The messages into `vid` do not depend on its own pin, so it is released without clearing.
        old = pop!(s.pins, vid, nothing)
        stb = _demand!(s, g, vid, psi, stb, stack)
        new = sample_belief(rng, marginal(s, g, vid))
        s.pins[vid] = new
        old !== nothing && isequal(old, new) || _invalidate_from!(s, g, vid, stack)
    end
    return _tree(stb)
end

"""
    gibbs_init(sampler, ps, st; rng) -> (GibbsState, st)

A first point for every sampled variable, drawn in order, each from its marginal with the earlier
ones pinned and the later ones still free. For the later ones that marginal is the approximate
one belief propagation gives on a graph with mixtures; it only starts the chain.
"""
function gibbs_init(sampler::GibbsSampler, ps, st; rng::AbstractRNG = Random.default_rng())
    s = MessageStore(sampler.graph)
    st = _gibbs_pass!(s, sampler, ps, st, rng)
    return GibbsState(s, 0), st
end

"""
    gibbs_sweep!(state, sampler, ps, st; rng) -> st

One sweep: every sampled variable in turn, drawn from its exact conditional given the current
points of the others.
"""
function gibbs_sweep!(state::GibbsState, sampler::GibbsSampler, ps, st; rng::AbstractRNG = Random.default_rng())
    st = _gibbs_pass!(state.store, sampler, ps, st, rng)
    state.sweeps += 1
    return st
end

# --- residual moments: the hook factors implement ------------------------------------------------

"""
    factor_residual_moments(factor, msgs, ps) -> (mean, cov) or nothing

The mean and covariance of the factor's residual vector under its own belief (the factor's
potential times the incoming messages `msgs`). The default is `nothing` (no residual vector).
Lenticulum's `LinearConstraintFactor` and `SwitchingConstraintFactor` implement it. A
[`SampleBuffer`](@ref) combines the per-sample moments across samples.
"""
factor_residual_moments(factor, msgs, ps) = nothing

# --- the buffer ----------------------------------------------------------------------------------

"""
    AbstractSampleFilter

How a [`SampleBuffer`](@ref) weighs its samples: [`WindowFilter`](@ref) or [`DecayFilter`](@ref).
"""
abstract type AbstractSampleFilter end

"""
    WindowFilter(n)

The last `n` samples, with equal weights; older samples are dropped.
"""
struct WindowFilter <: AbstractSampleFilter
    n::Int
    WindowFilter(n::Integer) = n > 0 ? new(n) : throw(ArgumentError("a window needs at least one sample"))
end

"""
    DecayFilter(λ; cutoff = 1e-8)

Weight ``\\lambda^a`` for a sample ``a`` draws old, normalised; samples whose weight falls below
`cutoff` are dropped. With ``\\lambda`` moved towards 1 over the course of learning this is
stochastic-approximation EM (Delyon, Lavielle & Moulines 1999).
"""
struct DecayFilter <: AbstractSampleFilter
    λ::Float64
    cutoff::Float64
    function DecayFilter(λ::Real; cutoff::Real = 1e-8)
        0 < λ <= 1 || throw(ArgumentError("the decay must be in (0, 1]; got $λ"))
        return new(float(λ), float(cutoff))
    end
end

_age_weight(f::WindowFilter, age) = age < f.n ? 1.0 : 0.0
_age_weight(f::DecayFilter, age) = f.λ^age
_keep(f::WindowFilter, age) = age < f.n
_keep(f::DecayFilter, age) = f.λ^age >= f.cutoff

"""
    SampleBuffer(filter; horizon = typemax(Int))

Keeps samples: each one's pinned points, its graded local free energies, its total (the pinned
graph's scalar free energy), the residual moments of every factor that has them, an optional
weight, and the parameter step at which it was drawn. The `filter` weighs the samples by age;
samples drawn more than `horizon` parameter steps ago are forgotten ([`advance!`](@ref)).

Queries: [`sample_weights`](@ref), [`energy_moments`](@ref), [`residual_moments`](@ref),
[`free_energy_mean`](@ref), `MyceliumLearning.sample_gradient`.

Not safe to use from several tasks at once; give each task its own.
"""
mutable struct SampleBuffer{F<:AbstractSampleFilter}
    filter::F
    horizon::Int
    entries::Vector{Any}
    step::Int
end
SampleBuffer(filter::AbstractSampleFilter; horizon::Integer = typemax(Int)) =
    horizon >= 0 ? SampleBuffer(filter, Int(horizon), Any[], 0) :
    throw(ArgumentError("the horizon must be nonnegative"))

Base.length(b::SampleBuffer) = length(b.entries)

function _prune!(b::SampleBuffer)
    n = length(b.entries)
    keep = [b.step - e.step <= b.horizon && _keep(b.filter, n - i) for (i, e) in enumerate(b.entries)]
    b.entries = b.entries[keep]
    return b
end

"""
    advance!(buffer) -> buffer

Count one parameter step: samples drawn more than `horizon` steps ago are forgotten. Call it after
every parameter update.
"""
advance!(b::SampleBuffer) = (b.step += 1; _prune!(b))

# A plain record of a (graded) energy: nested NamedTuples of numbers, so it can be averaged.
_energy_record(e::LenticulumCore.GradedEnergy) = map(_energy_record, e.parts)
_energy_record(e::Real) = float(e)
_energy_record(e::AbstractArray{<:Real}) = float.(collect(e))
_energy_record(e) = throw(ArgumentError("cannot record an energy of type $(typeof(e))"))

function _record!(b::SampleBuffer, s::MessageStore, g::FactorGraph, ps, st, weight)
    weight >= 0 || throw(ArgumentError("sample weights must be nonnegative"))
    _check_energy_edges(g; mean_field = false, what = "recording residual moments from samples")
    _refuse_weights(g, "recording samples")
    F, st = factor_free_energies(s, g, ps, st)
    V = variable_corrections(s, g)
    total = sum(g.factors; init = false) do f
        LenticulumCore.scalarise(LenticulumCore.scalarisation(f.factor), getproperty(F.parts, f.name))
    end
    total += sum(values(V.parts); init = false)
    names = Tuple(f.name for f in g.factors)
    moments = NamedTuple{names}(Tuple(
        factor_residual_moments(f.factor, messages_into(s, g, f.id), _factor_parameters(f, _subtree(ps, f.params)))
        for f in g.factors))
    push!(b.entries, (pins = copy(s.pins), step = b.step, weight = float(weight), total = float(total),
                      energies = (factors = _energy_record(F), variables = _energy_record(V)), moments))
    _prune!(b)
    return st
end

"""
    record!(buffer, state, sampler, ps, st; weight = 1) -> st
    record!(buffer, sampler, points::NamedTuple, ps, st; weight = 1) -> st

Add a sample: the sampler's current points, or the given points of the sampled variables. All
sampled variables are pinned, belief propagation runs once, and the graph's graded local free
energies, its total and the factors' residual moments are stored with the current parameter
step. The second form, with `weight`, lets a buffer hold a weighted set of configurations, e.g.
every configuration at its exact posterior weight.
"""
function record!(b::SampleBuffer, state::GibbsState, sampler::GibbsSampler, ps, st; weight::Real = 1.0)
    reset!(state.store)
    _, st = propagate!(state.store, sampler.graph, sampler.schedule, ps, st)
    return _record!(b, state.store, sampler.graph, ps, st, weight)
end
function record!(b::SampleBuffer, sampler::GibbsSampler, points::NamedTuple, ps, st; weight::Real = 1.0)
    g = sampler.graph
    s = MessageStore(g)
    all(k -> haskey(g.variable_index, k), keys(points)) &&
        Set(g.variable_index[k] for k in keys(points)) == Set(sampler.sampled) ||
        throw(ArgumentError("give a point for every sampled variable, and only for those"))
    for (k, v) in pairs(points)
        pin!(s, g, k, v)
    end
    _, st = propagate!(s, g, sampler.schedule, ps, st)
    return _record!(b, s, g, ps, st, weight)
end

"""
    sample_weights(buffer) -> Vector

The normalised weights of the stored samples: the filter's weight by age times each sample's own
weight.
"""
function sample_weights(b::SampleBuffer)
    n = length(b.entries)
    n == 0 && throw(ArgumentError("the sample buffer is empty"))
    w = [_age_weight(b.filter, n - i) * e.weight for (i, e) in enumerate(b.entries)]
    sum(w) > 0 || throw(ArgumentError("every stored sample has weight zero"))
    return w ./ sum(w)
end

_wmean(xs, w) = sum(wi .* x for (x, wi) in zip(xs, w))
_wmap(f, xs::AbstractVector{<:NamedTuple}) = NamedTuple{keys(first(xs))}(Tuple(f([getfield(x, k) for x in xs]) for k in keys(first(xs))))

# weighted mean and variance of every leaf of a nested record
_leaf_moments(xs::AbstractVector{<:NamedTuple}, w) = _wmap(ys -> _leaf_moments(ys, w), xs)
function _leaf_moments(xs::AbstractVector, w)
    m = _wmean(xs, w)
    return (mean = m, var = _wmean([(x .- m) .^ 2 for x in xs], w))
end

"""
    energy_moments(buffer) -> NamedTuple

The weighted mean and variance, across the stored samples, of every graded component of every
factor's local free energy and of every variable's correction, keyed as
`(factors = (name = (fit = (mean, var), …), …), variables = …)`. Each sample's energies are
already scalarised per component, so nothing is averaged before its scalarisation.
"""
energy_moments(b::SampleBuffer) = _leaf_moments([e.energies for e in b.entries], sample_weights(b))

"""
    free_energy_mean(buffer) -> Real

The weighted mean of the samples' totals. With every sampled variable pinned and the rest a tree,
each total is ``-\\log p(\\text{data}, \\text{pins})``.
"""
free_energy_mean(b::SampleBuffer) = _wmean([e.total for e in b.entries], sample_weights(b))

"""
    residual_moments(buffer, factor::Symbol) -> (mean, cov)

The mean and the **full** covariance of the factor's residual vector across the stored samples, by
the law of total covariance: the weighted mean of the within-sample covariances plus the weighted
covariance of the within-sample means. For a squared-norm scalarisation these two are exact
sufficient statistics of the expected energy, ``\\mathbb E\\lVert r\\rVert_W^2 = \\lVert \\bar r\\rVert_W^2 + \\operatorname{tr}(W \\operatorname{Cov} r)``.
Throws if the factor reports no residual moments.
"""
function residual_moments(b::SampleBuffer, factor::Symbol)
    w = sample_weights(b)
    ms = [getfield(e.moments, factor) for e in b.entries]
    any(isnothing, ms) && throw(ArgumentError("factor :$factor reports no residual moments (`factor_residual_moments`)"))
    μ = _wmean([first(m) for m in ms], w)
    C = _wmean([last(m) + (first(m) - μ) * (first(m) - μ)' for m in ms], w)
    return μ, C
end
