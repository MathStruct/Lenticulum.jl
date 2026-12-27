# Which derivative `free_energy_gradient` returns for given arguments (L5). The rule is that of the drivers (`_uses_coupled_driver`,
# `_mixed_cuts`), asked without computing the gradient. See `gradient_semantics.md`.

"""
    GradientSemantics

What a parameter gradient is the derivative of; made by [`gradient_semantics`](@ref), which explains the fields `kind`, `beliefs`, `nsweeps`, `partial`,
`estimate`, `surrogate` and `held`.
"""
struct GradientSemantics
    kind::Symbol
    beliefs::Symbol
    nsweeps::Union{Nothing,Int}
    partial::Bool
    estimate::Bool
    surrogate::Bool
    held::Vector{Symbol}
end

"""
    gradient_semantics(store, g, ps, st; schedule = nothing, nsweeps = 1, adjoint = :unrolled, kwargs...) -> GradientSemantics

Which derivative [`free_energy_gradient`](@ref LenticulumCore.free_energy_gradient) returns for the same arguments. Nothing is differentiated. Messages are sent, in a store of its
own, only if a replay or the converged fixed point could hold some factor at messages (see `held`).

- `kind`: what is differentiated.
  - `:envelope`: each factor's term at its fixed belief. That is the derivative of the free energy where the beliefs are a fixed point of message passing, which is not checked.
  - `:replay`: the free energy after `nsweeps` sweeps from empty messages, as a function of the parameters. It is the converged free energy's derivative only in the limit.
  - `:implicit`: the free energy at the fixed point the messages converge to, by the implicit function theorem.
- `beliefs`: where these beliefs come from: the `:store` passed in, the messages `:replayed` from empty ones, or those `:converged` from empty ones. In the last two cases the store's messages are not used.
- `nsweeps`: the number of replayed sweeps, `nothing` if there is no replay. A `schedule` given for a graph with diagonal couplings only is not used, and this shows it.
- `partial`: a replay in which some messages that depend on the parameters are held fixed. It is not the derivative of the free energy, even at convergence (LP-021).
- `estimate`: a Monte Carlo estimate, returned as a [`GradientEstimate`](@ref).
- `surrogate`: a replay or an implicit adjoint through a [`StraightThroughFactor`](@ref), whose derivative is not that of its value.
  Not set if one of the factor's edges is cut or carries no parameter: then its derivative is not used.
- `held`: the parameter keys of factors that have no `factor_belief` here and are differentiated at fixed incoming messages, not all of them points. Their part is not the derivative of the
  free energy in general (LP-020). With `beliefs = :replayed` or `:converged` it is asked at those messages, which takes the inference of the
  gradient itself, without its derivative; it is skipped if no factor can be held.

Arguments that `free_energy_gradient` refuses are not all refused here. A score estimate is asked at one draw of a copy of `rng`.
"""
function gradient_semantics(s::MessageStore, g::FactorGraph, ps, st; schedule = nothing, nsweeps = 1, adjoint = :unrolled, damping = 0.0, maxsweeps = 1000, tol = 1e-10,
                            rng = nothing, kwargs...)
    adjoint in (:unrolled, :implicit) || throw(ArgumentError("adjoint must be :unrolled or :implicit"))
    _uses_coupled_driver(g, adjoint, schedule) ||
        return GradientSemantics(:envelope, :store, nothing, false, false, false, _held_factors(s, g, ps, st))
    schedule === nothing && throw(ArgumentError("this gradient runs inference from empty messages and needs a `schedule`"))
    live = any(ei -> !_constant_edge(g, ei) && !_cut_edge(g.edges[ei]), eachindex(g.edges))
    mixed = _mixed_cuts(g)
    # the surrogate enters only where the derivative passes both edges of the factor (LP-124, 74)
    through = any(f -> f.factor isa StraightThroughFactor && all(ei -> !_constant_edge(g, ei) && !_cut_edge(g.edges[ei]), g.edges_of_factor[f.id]), g.factors)
    if adjoint === :implicit
        cut = !mixed                       # the mixed case takes the envelope gradient of the whole graph
        held = _may_hold(g, ps, cut) ? _held_factors(_converged_reference(g, schedule, ps, st; damping, maxsweeps, tol), g, ps, st, cut) : Symbol[]
        return GradientSemantics(live && !mixed ? :implicit : :envelope, :converged, nothing, false, false, live && !mixed && through, held)
    end
    estimate = any(e -> !e.detach && e.coupling isa LenticulumCore.ScoreFunctionCoupling, g.edges)
    held = Symbol[]
    if _may_hold(g, ps, true)
        ts = _realised_tasks(g, schedule, nsweeps, ps, st; damping)
        _, reference, state = _reference_tape(g, ts, ps, st, rng === nothing ? Random.Xoshiro(0) : copy(rng), damping)
        held = _held_factors(reference, g, ps, state, true)
    end
    return GradientSemantics(live || estimate ? :replay : :envelope, :replayed, nsweeps, mixed, estimate, through, held)
end

# Whether a node's term can be differentiated at fixed messages. With `cut` only where all its edges are cut: elsewhere a coupled driver
# differentiates the messages. The envelope gradient takes a mean-field node at its marginals, the coupled drivers take it at messages too.
_can_be_held(g, f, p, cut) = LenticulumCore.islearnable(f.factor) && uses_cavity(f.factor) && (cut ? _all_cut(g, f) : !(f.rule isa MeanField)) &&
    !isempty(_active_indices(f, p))
_may_hold(g, ps, cut) = (psi = _indexed(ps); any(f -> _can_be_held(g, f, _subtree(psi, f.params), cut), g.factors))

# The learnable keys whose term `_gradient_item` (with `cut`: `_frozen_beliefs`) differentiates at fixed messages that leave the belief free to move
function _held_factors(s, g, ps, st, cut = false)
    psi, sti = _indexed(ps), _indexed(st)
    held = Symbol[]
    for f in g.factors
        p = _subtree(psi, f.params)
        _can_be_held(g, f, p, cut) || continue
        msgs = messages_into(s, g, f.id)
        all(_point_message, values(msgs)) && continue
        (cut && !(f.rule isa BeliefPropagation)) || factor_belief(f.factor, msgs, p, _subtree(sti, f.params)) === nothing || continue
        push!(held, f.params)
    end
    return unique!(held)
end

const _SEMANTICS = (envelope = "the factors' terms at fixed beliefs", replay = "the free energy of a finite replay",
                    implicit = "the free energy at the converged fixed point")
const _SEMANTICS_BELIEFS = (store = "beliefs from the store", replayed = "messages replayed from empty ones", converged = "messages converged from empty ones")
function Base.show(io::IO, x::GradientSemantics)
    print(io, "GradientSemantics(:", x.kind, ": derivative of ", _SEMANTICS[x.kind], "; ", _SEMANTICS_BELIEFS[x.beliefs])
    x.nsweeps === nothing || print(io, ", ", x.nsweeps, x.nsweeps == 1 ? " sweep" : " sweeps")
    x.partial && print(io, "; some messages held fixed: not the free-energy gradient")
    x.surrogate && print(io, "; with a surrogate derivative")
    x.estimate && print(io, "; Monte Carlo estimate")
    isempty(x.held) || print(io, "; at fixed messages: ", join(x.held, ", "))
    print(io, ")")
end
