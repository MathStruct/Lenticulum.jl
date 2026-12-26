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

Which derivative [`free_energy_gradient`](@ref LenticulumCore.free_energy_gradient) returns for the same arguments. Nothing is differentiated and no messages are sent.

- `kind`: what is differentiated.
  - `:envelope`: each factor's term at its fixed belief. That is the derivative of the free energy where the beliefs are a fixed point of message passing, which is not checked.
  - `:replay`: the free energy after `nsweeps` sweeps from empty messages, as a function of the parameters. It is the converged free energy's derivative only in the limit.
  - `:implicit`: the free energy at the fixed point the messages converge to, by the implicit function theorem.
- `beliefs`: where these beliefs come from: the `:store` passed in, the messages `:replayed` from empty ones, or those `:converged` from empty ones. In the last two cases the store's messages are not used.
- `nsweeps`: the number of replayed sweeps, `nothing` if there is no replay. A `schedule` given for a graph with diagonal couplings only is not used, and this shows it.
- `partial`: a replay in which some messages that depend on the parameters are held fixed. It is not the derivative of the free energy, even at convergence (LP-021).
- `estimate`: a Monte Carlo estimate, returned as a [`GradientEstimate`](@ref).
- `surrogate`: a replay through a [`StraightThroughFactor`](@ref), whose derivative is not that of its value.
- `held`: the parameter keys of factors that have no `factor_belief` here and are differentiated at fixed incoming messages, not all of them points. Their part is not the derivative of the
  free energy in general (LP-020). Looked for only where `beliefs` is `:store`.

Arguments that `free_energy_gradient` refuses are not all refused here.
"""
function gradient_semantics(s::MessageStore, g::FactorGraph, ps, st; schedule = nothing, nsweeps = 1, adjoint = :unrolled, kwargs...)
    adjoint in (:unrolled, :implicit) || throw(ArgumentError("adjoint must be :unrolled or :implicit"))
    _uses_coupled_driver(g, adjoint, schedule) ||
        return GradientSemantics(:envelope, :store, nothing, false, false, false, _held_factors(s, g, ps, st))
    schedule === nothing && throw(ArgumentError("this gradient runs inference from empty messages and needs a `schedule`"))
    live = any(ei -> !_constant_edge(g, ei) && !_cut_edge(g.edges[ei]), eachindex(g.edges))
    mixed = _mixed_cuts(g)
    if adjoint === :implicit
        return GradientSemantics(live && !mixed ? :implicit : :envelope, :converged, nothing, false, false, false, Symbol[])
    end
    estimate = any(e -> !e.detach && e.coupling isa LenticulumCore.ScoreFunctionCoupling, g.edges)
    surrogate = any(f -> f.factor isa StraightThroughFactor, g.factors)
    return GradientSemantics(live || estimate || surrogate ? :replay : :envelope, :replayed, nsweeps, mixed, estimate, surrogate, Symbol[])
end

# The learnable keys whose term `_gradient_item` differentiates at fixed messages that leave the belief free to move
function _held_factors(s, g, ps, st)
    psi, sti = _indexed(ps), _indexed(st)
    held = Symbol[]
    for f in g.factors
        LenticulumCore.islearnable(f.factor) && uses_cavity(f.factor) && !(f.rule isa MeanField) || continue
        p = _subtree(psi, f.params)
        isempty(_active_indices(f, p)) && continue
        msgs = messages_into(s, g, f.id)
        all(_point_message, values(msgs)) && continue
        factor_belief(f.factor, msgs, p, _subtree(sti, f.params)) === nothing && push!(held, f.params)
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
