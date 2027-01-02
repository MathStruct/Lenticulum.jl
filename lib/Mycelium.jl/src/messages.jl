# ---------------------------------------------------------------------------
# Messages and the message store.
#
# A message is an `AbstractBelief` travelling along an edge in one of the two directions.
# The store keeps BOTH directions per edge separately, because belief propagation needs the
# EXCLUSION PRINCIPLE: the message a factor receives from a variable must not contain what
# that same factor told the variable last round.
#
# Keeping both directions is the alternative to "divide out", which is what a
# density-representation would do and which is not available for general beliefs.
#
# See `messages.md`.
# ---------------------------------------------------------------------------

"""
    Message(belief, iteration)

A belief in transit, tagged with the sweep that produced it. The tag is what lets the
scheduler tell a stale message from a fresh one without comparing beliefs.
"""
struct Message{B}
    belief::B
    iteration::Int
end

abstract type AbstractMessageStore end

"""
    MessageStore(g)

Per-edge storage for both message directions. `nothing` means "not yet computed", which is
distinct from "computed and uninformative" (the latter is `TrivialBelief()`).

Not safe to use from several tasks at once; give each task its own.
"""
mutable struct MessageStore <: AbstractMessageStore
    to_variable::EdgeMessages
    to_factor::EdgeMessages
    iteration::Int
    pins::Dict{Int,Any}
    MessageStore(tv::EdgeMessages, tf::EdgeMessages, iteration::Int, pins::Dict{Int,Any}) = new(tv, tf, iteration, pins)
end
MessageStore(to_variable, to_factor, iteration) = MessageStore(to_variable, to_factor, iteration, Dict{Int,Any}())
MessageStore(to_variable::AbstractVector, to_factor::AbstractVector, iteration::Int, pins::Dict{Int,Any}) =
    MessageStore(_edge_messages(to_variable), _edge_messages(to_factor), iteration, pins)
_edge_messages(v::EdgeMessages) = v
_edge_messages(v::AbstractVector) = EdgeMessages(v)
# A graph with plates gets one block row per template edge (`blocks.jl`, L-ADR-0010).
MessageStore(g::FactorGraph) = (rows = _block_rows(g);
    MessageStore(EdgeMessages(nedges(g), rows), EdgeMessages(nedges(g), rows), 0, Dict{Int,Any}()))

"""
    pin!(store, g, variable::Symbol, value) -> store
    unpin!(store, g, variable::Symbol) -> store

Pin a variable to a point, or release it. A pinned variable's marginal, and every message it sends
to a factor, is `DiracBelief(value)`, whatever the factors send it: the variable is observed for
the time being. Pins live in the store, not the graph, so a sampler can move them between sweeps
without rebuilding anything ([`gibbs_sweep!`](@ref)). [`reset!`](@ref) clears messages but keeps
pins; `unpin!` releases one, `empty!(store.pins)` all.
"""
function pin!(s::MessageStore, g::FactorGraph, v::Symbol, value)
    s.pins[g.variable_index[v]] = value
    return s
end
function unpin!(s::MessageStore, g::FactorGraph, v::Symbol)
    delete!(s.pins, g.variable_index[v])
    return s
end
_pin(::AbstractMessageStore, vid::Int) = nothing
_pin(s::MessageStore, vid::Int) = get(s.pins, vid, nothing)

has_to_variable(s::AbstractMessageStore, ei::Int) = _isset(s.to_variable, ei)
has_to_factor(s::AbstractMessageStore, ei::Int) = _isset(s.to_factor, ei)

"""
    reset!(store)

Clear all messages. Used between independent inference problems on the same graph.
"""
function reset!(s::MessageStore)                 # pins are kept (`pin!`)
    fill!(s.to_variable, nothing)
    fill!(s.to_factor, nothing)
    s.iteration = 0
    return s
end

# --- Combining beliefs -----------------------------------------------------

"""
    combine(a::AbstractBelief, b::AbstractBelief) -> AbstractBelief

Pool two beliefs about the same variable — the product of densities, in sum-product terms.

This is **the hardest operation in the package** and is deliberately partial. What is
implemented is what can be done honestly for the belief types `LenticulumCore` currently
provides:

| case | result | why |
|---|---|---|
| `TrivialBelief` with anything | the other one | it is the unit |
| two agreeing `DiracBelief`s | that Dirac | idempotent |
| two disagreeing `DiracBelief`s | **throws** | two hard clamps in contradiction is a modelling error, not a numerical one |
| `DiracBelief` with anything | the Dirac | a hard clamp dominates (`ρ_in = Inf`, per `Channels and Polarity.md`) |
| two Gaussians | Gaussian | add canonical parameters |
| two categoricals on the same support | categorical | normalised pointwise product |
| `SampleBelief` with a density or potential | reweighted samples | importance weighting, no resampling |
| potential with potential | `LogPotentialBelief` | sum the log-potentials |
| Gaussian, categorical, or mixture with a potential | **throws** | arbitrary callables have no exact parametric product rule |
| mixture with other supported beliefs | mixture | component products weighted by overlaps |
| two `SampleBelief`s | **throws** | neither supplies a density |

Everything else throws an informative error. Potential products with categorical beliefs
are also refused: converting labels or state indices into points needs an explicit model.
See `messages.md` §"Implementation difficulties".
"""
function combine end

combine(::LenticulumCore.TrivialBelief, b) = b
combine(a, ::LenticulumCore.TrivialBelief) = a
combine(a::LenticulumCore.TrivialBelief, ::LenticulumCore.TrivialBelief) = a

# The two methods above take an untyped argument, so on a pair of `AbstractBelief`s they are
# no more specific than the catch-all at the bottom of this file and Julia reports an
# ambiguity. These two restate the unit law at the `AbstractBelief` level, which is strictly
# more specific than the catch-all, so the unit always wins.
combine(::LenticulumCore.TrivialBelief, b::LenticulumCore.AbstractBelief) = b
combine(a::LenticulumCore.AbstractBelief, ::LenticulumCore.TrivialBelief) = a

function combine(a::LenticulumCore.DiracBelief, b::LenticulumCore.DiracBelief)
    (a.value == b.value || _same_point(a.value, b.value)) && return a
    va, vb = LenticulumCore.stop_gradient(a.value), LenticulumCore.stop_gradient(b.value)
    (va == vb || _same_point(va, vb)) || throw(ArgumentError(
        "contradictory hard clamps on one variable: $(a.value) vs $(b.value). \
         Two Dirac beliefs disagreeing is a wiring error — soften one of them \
         (a finite Observed precision) if disagreement is expected."))
    LenticulumCore._same_tangents(a.value, b.value) && return a
    throw(ArgumentError(
        "two hard clamps on one variable agree in their value, $va, but not in their derivatives: a small change of \
         what is differentiated makes them contradict each other, so there is no derivative here. Soften one of them \
         (a finite Observed precision), or stop its derivative (`stop_gradient`)."))
end
# Two clamps to one computed value may differ by rounding; that is not a contradiction. For dual numbers `_same_tangents` asks the same of the partials (LP-125, R3).
_same_point(a::T, b::T) where {T<:AbstractFloat} = isapprox(a, b; rtol = sqrt(eps(T)), atol = eps(T))
_same_point(a::AbstractArray{T}, b::AbstractArray{T}) where {T<:AbstractFloat} =
    size(a) == size(b) && isapprox(a, b; rtol = sqrt(eps(T)), atol = eps(T))
_same_point(a, b) = false
combine(a::LenticulumCore.DiracBelief, ::LenticulumCore.AbstractBelief) = a
combine(::LenticulumCore.AbstractBelief, b::LenticulumCore.DiracBelief) = b
combine(a::LenticulumCore.DiracBelief, ::LenticulumCore.TrivialBelief) = a
combine(::LenticulumCore.TrivialBelief, b::LenticulumCore.DiracBelief) = b
# A point and a categorical belief: the point, unless the categorical gives it probability zero,
# a contradiction (zero mass) rather than a clamp (review of 2026-11-04).
function combine(a::LenticulumCore.DiracBelief, b::LenticulumCore.CategoricalBelief)
    # a labelled belief is looked up by the value as it is (labels may be vectors), else unwrapped;
    # an unlabelled one by the state index
    u = a.value isa AbstractArray && length(a.value) == 1 ? _only_entry(a.value) : a.value
    lp = if b.labels === nothing
        k = _primal(u)
        k isa Real && isinteger(k) ? belief_logdensity(b, Int(k)) : -Inf
    else
        max(something(findfirst(isequal(a.value), b.labels), 0) > 0 ? belief_logdensity(b, a.value) : -Inf,
            something(findfirst(isequal(u), b.labels), 0) > 0 ? belief_logdensity(b, u) : -Inf)
    end
    _isimpossible(lp) && throw(ArgumentError(
        "contradictory beliefs: the clamped state $(a.value) has probability zero under the categorical belief"))
    return a
end
combine(a::LenticulumCore.CategoricalBelief, b::LenticulumCore.DiracBelief) = combine(b, a)

# --- categorical: elementwise product, exact and total ---------------------------------
function combine(a::LenticulumCore.CategoricalBelief, b::LenticulumCore.CategoricalBelief)
    _same_support(a, b) || throw(ArgumentError(
        "categorical beliefs over different supports ($(length(a.logp)) vs $(length(b.logp)) states, or different labels)"))
    l = a.logp .+ b.logp
    m = maximum(l)
    _isimpossible(m) && throw(ArgumentError(
        "contradictory categorical beliefs: their supports are disjoint, so the product is zero everywhere"))
    return LenticulumCore.CategoricalBelief(Val(:log), l .- (m + log(sum(exp.(l .- m)))), a.labels)
end
_same_support(a, b) = length(a.logp) == length(b.logp) && a.labels == b.labels

# The catch-all. Specific rules above (and in other packages) win whenever they apply; what
# reaches this method is handled by representation-independent rules where they exist:
#   - a SampleBelief pooled with anything that has a density: importance reweighting;
#   - a MixtureBelief pooled with anything: the product of each component, reweighted by its
#     overlap (needs a `combine_with_overlap` rule for the component types);
# and otherwise refused, informatively.
function combine(a::LenticulumCore.AbstractBelief, b::LenticulumCore.AbstractBelief)
    if a isa LenticulumCore.AbstractPotentialBelief && b isa LenticulumCore.AbstractPotentialBelief
        return LenticulumCore.LogPotentialBelief(x -> belief_logdensity(a, x) + belief_logdensity(b, x))
    end
    if a isa LenticulumCore.SampleBelief && b isa LenticulumCore.SampleBelief
        throw(ArgumentError(
            "cannot pool two sample beliefs: neither has a density to reweight the other by. \
             Project one onto a parametric family first (e.g. a Gaussian by moment matching)."))
    end
    a isa LenticulumCore.SampleBelief && return _reweight(a, b)
    b isa LenticulumCore.SampleBelief && return _reweight(b, a)
    if a isa LenticulumCore.AbstractPotentialBelief || b isa LenticulumCore.AbstractPotentialBelief
        throw(ArgumentError(
            "cannot pool $(typeof(a)) with $(typeof(b)) exactly: an arbitrary log-potential " *
            "has no parametric product rule. Supply explicit particles (SampleBelief) to " *
            "reweight, or implement an exact combine rule for a richer potential type; no resampling is performed."))
    end
    (a isa LenticulumCore.MixtureBelief || b isa LenticulumCore.MixtureBelief) && return _mixture_product(a, b)
    throw(ArgumentError(
        "no `combine` method for $(typeof(a)) and $(typeof(b)). Implement `Mycelium.combine` for \
         this pair, or `belief_logdensity` so that sample beliefs can be reweighted by it."))
end

# --- sample beliefs: importance reweighting by the other belief's density --------------
_points(s::LenticulumCore.SampleBelief) = s.samples isa AbstractMatrix ? collect(eachcol(s.samples)) : s.samples

function _reweight(s::LenticulumCore.SampleBelief, b)
    pts = _points(s)
    hasmethod(belief_logdensity, Tuple{typeof(b),typeof(first(pts))}) || throw(ArgumentError(
        "cannot reweight samples by a $(typeof(b)): it has no `belief_logdensity`"))
    densities = [belief_logdensity(b, x) for x in pts]
    logw0 = s.weights === nothing ? zero.(densities) : log.(s.weights)
    l = logw0 .+ densities
    m = maximum(l)
    _isimpossible(m) && throw(ArgumentError("every sample has zero density under the other belief: disjoint supports"))
    w = exp.(l .- m)
    w = w ./ sum(w)
    ess = 1 / sum(abs2, w)                                    # effective sample size
    ess < max(1.5, min(10, 0.01 * length(w))) && @warn(
        "importance reweighting degenerated: effective sample size $(round(ess; digits = 1)) of $(length(w)) samples. \
         The pooled belief is unreliable; use more samples or a parametric belief.", maxlog = 1)
    return LenticulumCore.SampleBelief(s.samples, w)
end

# --- mixtures: componentwise products, weighted by their overlap -----------------------
"""
    combine_with_overlap(c, d) -> (belief, logZ)

Return the pooled belief and ``\\log Z = \\log \\int p_c\\,p_d``.
For proper beliefs this is the exact log overlap. When `d` is improper,
`logZ` is defined up to an additive constant depending on `d` alone, which
cancels when normalising mixture weights. For Gaussian pairs, `c` must be
proper when `d` is; when both are improper (unnormalised exponentials) the product is exact,
normalised with its mass in `logZ` if it is proper and `logZ = 0` otherwise. For disjoint categorical support, return
`(c, -Inf)` since the pooled distribution is undefined.
Implemented for categorical pairs here and Gaussian pairs in Mycelium's `gaussian.jl`.
"""
function combine_with_overlap end

function combine_with_overlap(c::LenticulumCore.CategoricalBelief, d::LenticulumCore.CategoricalBelief)
    l = c.logp .+ d.logp
    m = maximum(l)
    logZ = _isimpossible(m) ? -Inf : m + log(sum(exp.(l .- m)))
    return (_isimpossible(logZ) ? c : combine(c, d)), logZ
end

# Gaussian pairs re-centre an improper second operand at the reference of the other side.
_pair_overlap(c, d, ref) = combine_with_overlap(c, d)
_pair_overlap(c::LenticulumCore.GaussianBelief, d::LenticulumCore.GaussianBelief, ref) =
    _overlap(c, d, LenticulumCore.isproper(d) ? nothing : ref)

_improper_first(c, d) = false
_improper_first(c::LenticulumCore.GaussianBelief, d::LenticulumCore.GaussianBelief) =
    !LenticulumCore.isproper(c) && LenticulumCore.isproper(d)

_parts(m::LenticulumCore.MixtureBelief) = (m.components, m.logw)
_parts(b) = ([b], [false])

# Re-centring drops ηᵀref − refᵀΛref/2, a constant of the site. It cancels in the weights only
# when every pair shares it, i.e. when the other side is a single improper Gaussian and
# nothing else; with several sites, or proper components beside the site, relative masses
# would change (LP-019 reviews), so then no reference is used. The point is the mean of this
# side's first proper component.
_isimproper(c) = c isa LenticulumCore.GaussianBelief && !LenticulumCore.isproper(c)
function _reference(cs, others)
    (length(others) == 1 && _isimproper(only(others))) || return nothing
    i = findfirst(c -> c isa LenticulumCore.GaussianBelief && LenticulumCore.isproper(c), cs)
    return i === nothing ? nothing : LenticulumCore.belief_mean(cs[i])
end

function _mixture_product(a, b)
    (ca, la), (cb, lb) = _parts(a), _parts(b)
    ra, rb = _reference(ca, cb), _reference(cb, ca)
    comps, logw = Any[], Union{}[]
    for (i, c) in enumerate(ca), (j, d) in enumerate(cb)
        hasmethod(combine_with_overlap, Tuple{typeof(c),typeof(d)}) || throw(ArgumentError(
            "no product rule for mixture components of types $(typeof(c)) and $(typeof(d))"))
        # The Gaussian rule needs a proper first operand; the product itself is symmetric, so
        # put an improper site second whichever side of the product it came from (LP-019).
        cd, logZ = _improper_first(c, d) ? _pair_overlap(d, c, rb) : _pair_overlap(c, d, ra)
        _isimpossible(logZ) && continue                              # disjoint: this pair contributes nothing
        push!(comps, cd)
        w = _entry(la, i) + _entry(lb, j) + logZ
        T = promote_type(eltype(logw), typeof(w))
        T === eltype(logw) || (logw = T[logw...])
        push!(logw, w)
    end
    isempty(comps) && throw(ArgumentError("contradictory beliefs: every component pair has disjoint support"))
    # Subtract the maximum before adding the correction: at |log w| ~ 1e16, m + log Σ… rounds
    # back to m and the weights would not sum to one.
    shifted = logw .- maximum(logw)
    logw = shifted .- log(sum(exp.(shifted)))
    return LenticulumCore.MixtureBelief(Val(:log), [c for c in comps], _on_device(_first_device((a, b)), logw))
end

"""
    belief_logdensity(b::AbstractBelief, x) -> Real

``\\log p_b(x)``. Implemented for categorical beliefs (``x`` a state index or label), mixtures
(the log of the weighted sum of the components' densities), Gaussians, and callable potentials.
Any belief with a density can reweight a `SampleBelief` in [`combine`](@ref).
For `AbstractPotentialBelief` this is a log-potential defined up to an additive constant,
not a normalised probability density. Subtypes provide their own evaluation method.
"""
function belief_logdensity end

belief_logdensity(b::LenticulumCore.LogPotentialBelief, x) = b.logφ(x)

function belief_logdensity(b::LenticulumCore.CategoricalBelief, x)
    if b.labels === nothing
        x isa Integer || throw(ArgumentError("a categorical belief without labels takes a state index"))
        return 1 ≤ x ≤ length(b.logp) ? _entry(b.logp, x) : -Inf
    end
    k = findfirst(==(x), b.labels)
    return k === nothing ? -Inf : _entry(b.logp, k)
end

function belief_logdensity(m::LenticulumCore.MixtureBelief, x)
    densities = [belief_logdensity(c, x) for c in m.components]
    l = m.logw .+ _on_device(_device_leaf(m.logw), densities)
    mx = maximum(l)
    return _isimpossible(mx) ? -Inf : mx + log(sum(exp.(l .- mx)))
end

"""
    belief_distance(a, b) -> Real

A non-negative measure of how much a message changed, used as the convergence criterion in
[`propagate!`](@ref).

Implemented for the cases that can be answered without densities; otherwise returns `Inf`,
which makes the scheduler run to `maxiters` rather than silently declaring convergence it
cannot verify. **Erring towards `Inf` is deliberate**: a false "converged" is much worse
than a wasted sweep.

`LogPotentialBelief` pairs have distance zero only when their wrapped callables are
identical (`===`), and `Inf` otherwise. This assumes captured mutable data is unchanged;
no numerical comparison up to additive constants is attempted. Other potential subtypes
retain the conservative `Inf` fallback.
"""
belief_distance(::Nothing, ::Any) = Inf
belief_distance(::Any, ::Nothing) = Inf
belief_distance(::Nothing, ::Nothing) = Inf
belief_distance(::LenticulumCore.TrivialBelief, ::LenticulumCore.TrivialBelief) = 0.0
# Callable identity certifies only an unchanged evaluator, not equivalence up to a constant.
# Other potential pairs keep the conservative AbstractBelief fallback (Inf).
belief_distance(a::LenticulumCore.LogPotentialBelief, b::LenticulumCore.LogPotentialBelief) =
    a.logφ === b.logφ ? 0.0 : Inf
function belief_distance(a::LenticulumCore.DiracBelief, b::LenticulumCore.DiracBelief)
    # equal infinite values are no settled message: their difference is NaN, as for a Gaussian (LP-132)
    return a.value == b.value && _finite_entries(a.value) ? 0.0 : _numeric_distance(a.value, b.value)
end
# Whether every number in a value is finite; what is not a number (a label) counts as finite.
_finite_entries(x::Number) = isfinite(_primal(x))
_finite_entries(x::AbstractArray) = all(_finite_entries, x)
_finite_entries(_) = true
belief_distance(a::LenticulumCore.CategoricalBelief, b::LenticulumCore.CategoricalBelief) =
    _same_support(a, b) ? sum(abs, exp.(a.logp) .- exp.(b.logp)) / 2 : Inf   # total variation
function belief_distance(a::LenticulumCore.MixtureBelief, b::LenticulumCore.MixtureBelief)
    length(a.components) == length(b.components) || return Inf
    wdist = sum(abs, exp.(a.logw) .- exp.(b.logw)) / 2
    cdist = maximum(k -> belief_distance(a.components[k], b.components[k]), eachindex(a.components); init = 0.0)
    return max(wdist, cdist)
end
function _sample_weights(b::LenticulumCore.SampleBelief)
    n = length(_points(b))
    if b.weights === nothing
        T = typeof(float(zero(mapreduce(_numtype, promote_type, _points(b); init = Bool))))
        return fill(one(T) / n, n)
    end
    w = float.(b.weights)
    m = maximum(w)
    m > 0 || return fill(one(eltype(w)) / n, n)
    w = w ./ m
    return w ./ sum(w)
end
function belief_distance(a::LenticulumCore.SampleBelief, b::LenticulumCore.SampleBelief)
    pa, pb = _points(a), _points(b)
    length(pa) == length(pb) || return Inf
    wa, wb = _sample_weights(a), _sample_weights(b)
    wdist = sum(abs, wa .- wb) / 2
    a.samples == b.samples && _finite_entries(a.samples) && return wdist
    pdist = maximum(i -> _numeric_distance(pa[i], pb[i]), eachindex(pa); init = false)
    return max(wdist, pdist)
end
belief_distance(::LenticulumCore.AbstractBelief, ::LenticulumCore.AbstractBelief) = Inf

_numeric_distance(a::Number, b::Number) = abs(float(a - b))
_numeric_distance(a::AbstractArray, b::AbstractArray) = sqrt(sum(abs2, a .- b))
_numeric_distance(a, b) = a == b ? 0.0 : Inf

# --- Relative residuals (P9) ------------------------------------------------------------------

"""
    relative_residual(a, b, atol, rtol) -> Real

How much a message changed, in units of the bound ``\\mathrm{atol} + \\mathrm{rtol}\\cdot s``: at
most 1 means the change is within it. The change and the scale ``s`` are taken per group of
parameters, and the largest ratio is returned:

- `GaussianBelief`: ``\\eta`` and ``\\Lambda`` separately, each ``\\|\\Delta\\|_\\infty`` against the
  larger ``\\|\\cdot\\|_\\infty`` of the two sides; so a precision of ``10^8`` is compared at its own
  rounding, not at an absolute `tol`.
- `ExtendedGaussian`: ``\\mu``, ``\\Sigma`` the same way, and the flat-direction projector at scale 1.
- `DiracBelief` of numbers or arrays: the Euclidean norm of the difference against the larger norm.
- `MixtureBelief`: the weights' total variation at scale 1, and each component as above.
- every other pair (categoricals, samples, potentials): [`belief_distance`](@ref) at scale 1, so
  `Inf` stays `Inf`.

A zero change is 0 whatever the bound; a positive change against a zero bound is `Inf`.
[`propagate!`](@ref) uses it when given `rtol > 0`.
"""
relative_residual(a, b, atol, rtol) = _ratio(belief_distance(a, b), 1, atol, rtol)
function relative_residual(a::LenticulumCore.DiracBelief, b::LenticulumCore.DiracBelief, atol, rtol)
    a.value == b.value && _finite_entries(a.value) && return 0.0
    return _ratio(_numeric_distance(a.value, b.value),
                  max(_numeric_scale(a.value), _numeric_scale(b.value)), atol, rtol)
end
function relative_residual(a::LenticulumCore.MixtureBelief, b::LenticulumCore.MixtureBelief, atol, rtol)
    length(a.components) == length(b.components) || return Inf
    w = _ratio(sum(abs, exp.(a.logw) .- exp.(b.logw)) / 2, 1, atol, rtol)
    return max(w, maximum(k -> relative_residual(a.components[k], b.components[k], atol, rtol),
                          eachindex(a.components); init = 0.0))
end

# `d` in units of `atol + rtol·s`. Whether `d` is zero is decided on its primal value: a dual
# number's comparisons break ties by the partials (`Dual(0, 1) <= 0` is false), and a zero change
# with a tangent against a zero bound would give 0/0.
_ratio(d, s, atol, rtol) = _primal(d) <= 0 ? zero(d) : d / (atol + rtol * s)
# The value of a number without its tangents (the ForwardDiff extension adds the dual method).
_primal(x) = x
# The change and the scale of one group of parameters (an array, or a number).
_group_ratio(x, y, atol, rtol) = _ratio(maximum(abs, x .- y; init = 0.0),
    max(maximum(abs, x; init = 0.0), maximum(abs, y; init = 0.0)), atol, rtol)
_numeric_scale(x::Number) = abs(float(x))
_numeric_scale(x::AbstractArray) = sqrt(sum(abs2, x))
_numeric_scale(x) = 1.0

# The relative tolerance `(atol, rtol)` of the running `propagate!`, or `nothing` for the
# absolute residual. A scoped value, so every sweep (plates, the residual and Anderson schedules)
# and every task it spawns reads the same one without a keyword threaded through each.
const _RELATIVE_TOL = Base.ScopedValues.ScopedValue{Union{Nothing,NTuple{2,Float64}}}(nothing)

# The residual a sweep reports for one message: `belief_distance`, or under a relative tolerance
# the ratio to its bound.
function _residual(a, b)
    t = _RELATIVE_TOL[]
    return t === nothing ? belief_distance(a, b) : relative_residual(a, b, t[1], t[2])
end

# --- Marginals and the exclusion principle ---------------------------------

"""
    marginal(store, g, vid) -> AbstractBelief

The belief at a variable: the combination of **all** incoming factor → variable messages.

This is what you read out at the end of inference.
"""
function marginal(s::AbstractMessageStore, g::FactorGraph, vid::Int)
    p = _pin(s, vid)
    p === nothing || return LenticulumCore.DiracBelief(p)
    acc = LenticulumCore.TrivialBelief()
    for ei in g.edges_of_variable[vid]
        b = _belief(s.to_variable, ei)
        b === nothing && continue
        acc = combine(acc, g.edges[ei].detach ? LenticulumCore.stop_gradient(b) : b)
    end
    return acc
end

"""
    excluded_marginal(store, g, vid, skip_edge) -> AbstractBelief

The belief at a variable **excluding** the message that arrived along `skip_edge` — the
variable → factor message of belief propagation.

> **This exclusion is not an optimisation; it is what makes BP correct.** Without it a
> factor's own previous message is fed back to it as if it were independent evidence, and
> the belief becomes exponentially over-confident with each sweep. On a tree the exclusion
> is exactly what makes two sweeps give the true marginals.

Note that we *recompute* the product over the other edges rather than dividing the full
marginal by the skipped message. Division requires densities and is numerically fragile;
recomputation costs `O(degree)` per message and is always defined.
"""
function excluded_marginal(s::AbstractMessageStore, g::FactorGraph, vid::Int, skip::Int)
    p = _pin(s, vid)
    p === nothing || return LenticulumCore.DiracBelief(p)
    acc = LenticulumCore.TrivialBelief()
    for ei in g.edges_of_variable[vid]
        ei == skip && continue
        b = _belief(s.to_variable, ei)
        b === nothing && continue
        acc = combine(acc, g.edges[ei].detach ? LenticulumCore.stop_gradient(b) : b)
    end
    return acc
end

"""
    damp(new, old, α) -> belief

``\\alpha \\cdot \\text{new} + (1-\\alpha)\\cdot\\text{old}``, the standard remedy for
oscillating loopy BP.

Defined only where a convex combination of beliefs makes sense. For `DiracBelief` with
numeric payloads this is interpolation of the values; for anything else, damping is a no-op
returning `new`, inspectable through [`can_damp`](@ref). Potentials use this fallback:
without a normalisation contract there is no chosen convex-mixture interpretation.
Schedules do not automatically report unsupported damping.
"""
damp(new, old, α::Real) = can_damp(new, old) ? _damp(new, old, α) : new

"""
    can_damp(new, old) -> Bool

Whether a convex combination of these two beliefs is defined. `false` by default, so
Dirac arrays require numeric elements and matching axes when both payloads are arrays.
Callers can inspect whether [`damp`](@ref) will be a no-op.
"""
can_damp(::Any, ::Any) = false
can_damp(::LenticulumCore.DiracBelief{<:Number}, ::LenticulumCore.DiracBelief{<:Number}) = true
can_damp(a::LenticulumCore.DiracBelief{<:AbstractArray{<:Number}},
         b::LenticulumCore.DiracBelief{<:AbstractArray{<:Number}}) = axes(a.value) == axes(b.value)
can_damp(::LenticulumCore.DiracBelief{<:Number}, ::LenticulumCore.DiracBelief{<:AbstractArray{<:Number}}) = true
can_damp(::LenticulumCore.DiracBelief{<:AbstractArray{<:Number}}, ::LenticulumCore.DiracBelief{<:Number}) = true
function _damp(a::LenticulumCore.DiracBelief, b::LenticulumCore.DiracBelief, α::Real)
    w = _damp_coefficient(a, b, α)
    return LenticulumCore.DiracBelief(w .* a.value .+ (one(w) - w) .* b.value)
end
# The coefficient in the payloads' floating type (LP-114, ML-L7 and Gemini's review of Q41): a
# Float64 α must not widen Float32 points, nor round through Float32 when one side is Float64, and
# integer points damp in floating point. A non-float α (a dual) is kept as it is.
function _damp_coefficient(a::LenticulumCore.DiracBelief, b::LenticulumCore.DiracBelief, α::Real)
    T = float(promote_type(eltype(a.value), eltype(b.value)))
    return α isa Union{Integer,AbstractFloat} ? convert(T, α) : α
end
can_damp(a::LenticulumCore.CategoricalBelief, b::LenticulumCore.CategoricalBelief) = _same_support(a, b)
_damp(a::LenticulumCore.CategoricalBelief, b::LenticulumCore.CategoricalBelief, α::Real) =
    LenticulumCore.CategoricalBelief(α .* exp.(a.logp) .+ (1 - α) .* exp.(b.logp); labels = a.labels)
can_damp(a::LenticulumCore.MixtureBelief, b::LenticulumCore.MixtureBelief) =
    length(a.components) == length(b.components) &&
    all(k -> belief_distance(a.components[k], b.components[k]) == 0, eachindex(a.components))
_damp(a::LenticulumCore.MixtureBelief, b::LenticulumCore.MixtureBelief, α::Real) =
    LenticulumCore.MixtureBelief(a.components, α .* exp.(a.logw) .+ (1 - α) .* exp.(b.logw))
can_damp(a::LenticulumCore.SampleBelief, b::LenticulumCore.SampleBelief) = a.samples == b.samples
_damp(a::LenticulumCore.SampleBelief, b::LenticulumCore.SampleBelief, α::Real) =
    LenticulumCore.SampleBelief(a.samples, α .* _sample_weights(a) .+ (1 - α) .* _sample_weights(b))

# --- Moment distances (convergence on marginals, `propagate!`) ----------------

_all_marginals(s, g) = [marginal(s, g, v) for v in 1:nvariables(g)]

# The largest change between two beliefs of one variable, in moments: means, covariances, and the
# weights of a categorical or a mixture. Natural parameters of very narrow components carry
# rounding of the order of their precision; moments do not. Other pairs use `belief_distance`.
_moment_distance(a, b) = belief_distance(a, b)
function _moment_distance(a::GaussianBelief, b::GaussianBelief)
    (LenticulumCore.isproper(a) && LenticulumCore.isproper(b) && size(a.Λ) == size(b.Λ)) ||
        return belief_distance(a, b)
    return max(maximum(abs, LenticulumCore.belief_mean(a) .- LenticulumCore.belief_mean(b); init = 0.0),
               maximum(abs, LenticulumCore.belief_cov(a) .- LenticulumCore.belief_cov(b); init = 0.0))
end
function _moment_distance(a::LenticulumCore.MixtureBelief, b::LenticulumCore.MixtureBelief)
    length(a.components) == length(b.components) || return Inf
    w = maximum(abs, exp.(a.logw) .- exp.(b.logw); init = 0.0)
    return max(w, maximum(k -> _moment_distance(a.components[k], b.components[k]), eachindex(a.components); init = 0.0))
end

# The same under a relative tolerance: means and covariances as groups of their own (P9).
_moment_residual(a, b, atol, rtol) = relative_residual(a, b, atol, rtol)
function _moment_residual(a::GaussianBelief, b::GaussianBelief, atol, rtol)
    (LenticulumCore.isproper(a) && LenticulumCore.isproper(b) && size(a.Λ) == size(b.Λ)) ||
        return relative_residual(a, b, atol, rtol)
    return max(_group_ratio(LenticulumCore.belief_mean(a), LenticulumCore.belief_mean(b), atol, rtol),
               _group_ratio(LenticulumCore.belief_cov(a), LenticulumCore.belief_cov(b), atol, rtol))
end
function _moment_residual(a::LenticulumCore.MixtureBelief, b::LenticulumCore.MixtureBelief, atol, rtol)
    length(a.components) == length(b.components) || return Inf
    w = _ratio(maximum(abs, exp.(a.logw) .- exp.(b.logw); init = 0.0), 1, atol, rtol)
    return max(w, maximum(k -> _moment_residual(a.components[k], b.components[k], atol, rtol),
                          eachindex(a.components); init = 0.0))
end

Adapt.@adapt_structure Message
Adapt.adapt_structure(to, s::MessageStore) = MessageStore(
    Adapt.adapt(to, s.to_variable), Adapt.adapt(to, s.to_factor), s.iteration,
    Dict{Int,Any}(i => Adapt.adapt(to, x) for (i, x) in s.pins))
