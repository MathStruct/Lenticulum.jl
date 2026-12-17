# ---------------------------------------------------------------------------
# The NeuralODE factor:   r(z₀, z₁) = z₁ - Φ_{t₀→t₁}(z₀)
#
# where Φ is the flow of  dz/dt = f_θ(z,t).  Unlike the DEQ, BOTH directions are integrations:
#
#     z₀ observed  →  z₁ = Φ_{t₀→t₁}(z₀)      integrate forwards
#     z₁ observed  →  z₀ = Φ_{t₁→t₀}(z₁)      integrate backwards
#
# The continuous inverse is another flow. Numerical time reversal only inverts the discrete
# map for symmetric methods on matching grids; Euler/RK4 merely approximate that inverse.
#
# See `neuralode.md` and `NeuralODE as an Invertible Factor.md`.
# ---------------------------------------------------------------------------

"""
    NeuralODEFactor(dynamics, dim; tspan = (0.0, 1.0), integrator = RK4Integrator(),
                    channels = (:z0, :z1), input = default_dynamics_input, state_policy=:threaded)

A neural ODE as a **bidirectional** factor: the relation
``\\{(z_0,z_1) : z_1 = \\Phi_{t_0\\to t_1}(z_0)\\}`` where ``\\Phi`` is the flow of
``dz/dt = f_\\theta(z,t)``.

`state_policy=:threaded` advances Lux state at each stage (the default).
Opt-in `:fixed` holds incoming state constant during a solve, then advances it
once by evaluating dynamics at the final endpoint/time. State is not a learnable
coordinate; functional updates are required. Fixed-state logdet is unsupported.

`tspan` must have exactly two real, finite, distinct endpoints; anything else
throws `ArgumentError` (a reversed span `t₁ < t₀` is allowed and integrates
backwards). The default `(0.0, 1.0)` is not a Float64 pair in disguise: at solve
time the default times take the state's element type, so a `Float16`/`Float32`
state gives `Float16`/`Float32` endpoints and logdet. An explicitly given `tspan`
is used as given, so a wider explicit span still promotes the computation through
Julia's promotion, as do explicitly wider times passed to `integrate`.

`dynamics` is any `LuxCore.AbstractLuxLayer` computing ``f_\\theta(z,t)`` — the same object
you would hand to `DiffEqFlux.NeuralODE`. Parameters and state are its own.

```julia
f = NeuralODEFactor(my_net, 4; tspan = (0.0, 1.0), integrator = RK4Integrator(steps = 100))
```

Both channels have dimension `dim` — a flow cannot change the dimension of its state, which is
why this factor takes one `dim` rather than two and why a NeuralODE cannot be used as an
encoder that compresses. Contrast [`DEQFactor`](@ref), whose two channels are independent.

!!! note "Compared to DiffEqFlux.NeuralODE"
    `NeuralODE(model, tspan, Tsit5())` is a Lux layer: `(n)(x, ps, st)` builds an
    `ODEProblem` and returns `(ODESolution, st)`. Direction fixed at construction, output a
    solution object. Wrapping *that* gives you [`LuxFactor`](@ref) and one polarity; this
    factor keeps the flow and gets two.
"""
struct NeuralODEFactor{names,D,I<:AbstractIntegrator,T,F} <:
       LenticulumCore.AbstractLenticulumFactor
    dim::Int
    dynamics::D
    integrator::I
    tspan::T
    default_tspan::Bool
    input::F
    channelnames::NamedTuple{names}
    state_policy::Symbol
end

"""
    default_dynamics_input(z, t) = (z, t)

How the dynamics layer is called: `LuxCore.apply(dynamics, input(z, t), ps, st)`.
"""
default_dynamics_input(z, t) = (z, t)

function NeuralODEFactor(
    dynamics, dim::Int;
    tspan = nothing,
    integrator::AbstractIntegrator = RK4Integrator(),
    channels::Tuple{Symbol,Symbol} = (:z0, :z1),
    input = default_dynamics_input,
    state_policy::Symbol = :threaded,
)
    state_policy in (:threaded, :fixed) || throw(ArgumentError("state_policy must be :threaded or :fixed"))
    dim > 0 || throw(ArgumentError("dim must be positive; got $dim"))
    isdefault = tspan === nothing
    ts = isdefault ? (0.0, 1.0) : _validated_tspan(tspan)
    channels[1] === channels[2] && throw(ArgumentError(
        "start and end channels must differ; got :$(channels[1]) for both"))
    names = NamedTuple{channels}((channels[1], channels[2]))
    return NeuralODEFactor(dim, dynamics, integrator, ts, isdefault, input, names, state_policy)
end

# A time span must have exactly two real, finite, distinct endpoints (IL-M6).
function _validated_tspan(tspan)
    length(tspan) == 2 || throw(ArgumentError(
        "tspan must have exactly two endpoints; got $tspan"))
    all(t -> t isa Real && isfinite(t), tspan) || throw(ArgumentError(
        "tspan endpoints must be real and finite; got $tspan"))
    ts = (float(tspan[1]), float(tspan[2]))
    # distinct after the conversion: (2^53, 2^53 + 1) round to one Float64 (Q44 review, C5)
    ts[1] == ts[2] && throw(ArgumentError(
        "tspan must have distinct endpoints; got $tspan"))
    return ts
end

# The default times take the state's element type (IL-M1-cpu); an explicitly given
# tspan is used as given, so a wider explicit span still promotes.
function _factor_times(f::NeuralODEFactor, u)
    f.default_tspan || return (f.tspan[1], f.tspan[2])
    # The primal float type: the times carry no derivative (a Dual time meets the stiff
    # solvers' own Dual tags) and an integer state still gets float times (Q44 review, C2/G8).
    T = float(typeof(real(LenticulumCore.stop_gradient(zero(eltype(u))))))
    return (convert(T, f.tspan[1]), convert(T, f.tspan[2]))
end

startchannel(f::NeuralODEFactor{names}) where {names} = names[1]
endchannel(f::NeuralODEFactor{names}) where {names} = names[2]

LuxCore.initialparameters(rng::AbstractRNG, f::NeuralODEFactor) =
    LuxCore.initialparameters(rng, f.dynamics)
LuxCore.initialstates(rng::AbstractRNG, f::NeuralODEFactor) =
    LuxCore.initialstates(rng, f.dynamics)
LuxCore.parameterlength(f::NeuralODEFactor) = LuxCore.parameterlength(f.dynamics)
LuxCore.statelength(f::NeuralODEFactor) = LuxCore.statelength(f.dynamics)

LenticulumCore.channels(f::NeuralODEFactor{names}) where {names} =
    (LenticulumCore.Channel(names[1], f.dim), LenticulumCore.Channel(names[2], f.dim))

LenticulumCore.islearnable(::NeuralODEFactor) = true

"""
    LenticulumCore.supported_polarities(f::NeuralODEFactor)

Both endpoint polarities are supported. Each runs the configured integrator with the
appropriate endpoints. Built-in fixed-step methods use equal work in both directions, but
reverse integration need not invert the discrete forward map. Adaptive/implicit solvers may
also require different work. Contracting flows amplify perturbations when inverted.
"""
function LenticulumCore.supported_polarities(f::NeuralODEFactor{names}) where {names}
    O, U = LenticulumCore.Observed(), LenticulumCore.Unobserved()
    return (LenticulumCore.Polarity(NamedTuple{names}((O, U))),
            LenticulumCore.Polarity(NamedTuple{names}((U, O))))
end

function LenticulumCore.supports_polarity(
    f::NeuralODEFactor{names}, p::LenticulumCore.Polarity
) where {names}
    keys(p) == names || return false
    a, b = p[names[1]], p[names[2]]
    return (a isa LenticulumCore.Observed && b isa LenticulumCore.Unobserved) ||
           (a isa LenticulumCore.Unobserved && b isa LenticulumCore.Observed)
end

LenticulumCore.pointwise_energyspace(f::NeuralODEFactor) =
    LenticulumCore.EuclideanEnergySpace(f.dim)
LenticulumCore.pointwise_scalarisation(::NeuralODEFactor) = LenticulumCore.SquaredNorm()

"""
    vectorfield(f, ps, st) -> (vf, stref)

The dynamics as a plain closure `vf(z, t)`, plus the `Ref` accumulating the threaded Lux
state.

The `Ref` is a wart with a cause: `integrate` wants a pure `(u,t) -> du` function, while
LuxCore wants `st` threaded in and out of every call. Something has to hold the state across
the integrator's inner calls, and a `Ref` is the smallest thing that does. See
`neuralode.md` §4.1.
"""
function vectorfield(f::NeuralODEFactor, ps, st)
    stref = Ref(st)
    vf = function (z, t)
        du, s = LuxCore.apply(f.dynamics, f.input(z, t), ps, stref[])
        stref[] = s
        return du
    end
    return (vf, stref)
end

"""
    flow_forward(f, z₀, ps, st) -> (z₁, st)
    flow_reverse(f, z₁, ps, st) -> (z₀, st)

Integrate ``t_0 \\to t_1`` and ``t_1 \\to t_0`` respectively. Same integrator, endpoints
swapped — that is the entire implementation of the reverse direction.
"""
function flow_forward(f::NeuralODEFactor, z₀, ps, st)
    t0, t1 = _factor_times(f, z₀)
    return _flow(f, z₀, ps, st, t0, t1, f.integrator)
end
function flow_reverse(f::NeuralODEFactor, z₁, ps, st)
    t0, t1 = _factor_times(f, z₁)
    return _flow(f, z₁, ps, st, t1, t0, f.integrator)
end
function _flow(f, u, ps, st, t0, t1, itg::Union{EulerIntegrator,RK4Integrator})
    f.state_policy === :fixed && return _fixed_flow(f, u, ps, st, t0, t1, itg)
    t0, t1 = _flow_times(u, t0, t1)
    h = (t1 - t0) / nsteps(itg)
    return _threaded_flow(f, u, ps, st, t0, h, itg)
end
function _threaded_flow(f, u, ps, st, t0, h, itg)
    return foldl(1:nsteps(itg); init = (u, st)) do (z, state), k
        _lux_step(f, z, ps, state, t0 + (k - 1) * h, h, itg)
    end
end
# ChainRules uses this equivalent stage loop: Zygote's foldl rule loses the
# initializer's input cotangent. Keep the original primal for native backends.
function _threaded_flow_reverse(f, u, ps, st, t0, h, itg)
    z, state = u, st
    for k in 1:nsteps(itg)
        z, state = _lux_step(f, z, ps, state, t0 + (k - 1) * h, h, itg)
    end
    return z, state
end
function _fixed_flow(f, u, ps, st, t0, t1, itg)
    t0, t1 = _flow_times(u, t0, t1)
    t0 == t1 && return copy(u), st
    rhs = (z, t) -> first(_rhs(f, z, t, ps, st))
    z = integrate(rhs, u, t0, t1, itg)
    return z, _endpoint_state(f, z, ps, st, t1, Val(:fixed))
end
_rhs(f, z, t, ps, st) = LuxCore.apply(f.dynamics, f.input(z, t), ps, st)
_endpoint_state(f, z, ps, st, t, ::Val{:threaded}) = st
_endpoint_state(f, z, ps, st, t, ::Val{:fixed}) = last(_rhs(f, z, t, ps, st))
function _lux_step(f, z, ps, st, t, h, ::EulerIntegrator)
    k, st = _rhs(f, z, t, ps, st)
    return z .+ h .* k, st
end
function _lux_step(f, z, ps, st, t, h, ::RK4Integrator)
    k1, s1 = _rhs(f, z, t, ps, st)
    k2, s2 = _rhs(f, z .+ (h / 2) .* k1, t + h / 2, ps, s1)
    k3, s3 = _rhs(f, z .+ (h / 2) .* k2, t + h / 2, ps, s2)
    k4, s4 = _rhs(f, z .+ h .* k3, t + h, ps, s3)
    return z .+ (h / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4), s4
end
# Adaptive SciML and divergence paths retain their existing Ref interface.
_empty_flow_state(st::NamedTuple) = all(_empty_flow_state, values(st))
_empty_flow_state(st::Tuple) = all(_empty_flow_state, st)
_empty_flow_state(st) = false

function _flow(f, u, ps, st, t0, t1, itg::AbstractIntegrator)
    itg isa SciMLIntegrator && itg.sensealg !== nothing &&
        Base.get_extension(@__MODULE__, :ImplicitLayersSciMLSensitivityExt) === nothing &&
        throw(ArgumentError("SciMLIntegrator sensealg requires loading SciMLSensitivity"))
    f.state_policy === :fixed && return _fixed_flow(f, u, ps, st, t0, t1, itg)
    vf, stref = vectorfield(f, ps, st)
    z = integrate(vf, u, t0, t1, itg)
    return z, stref[]
end

struct _LogdetField{F,P,S}
    factor::F
    params::P
    state::S
end
function (vf::_LogdetField)(u, t)
    du, vf.state[] = _rhs(vf.factor, u, t, vf.params, vf.state[])
    return du
end
function _value_and_divergence(vf::_LogdetField, u, t)
    state = vf.state[]
    du, next_state = _rhs(vf.factor, u, t, vf.params, state)
    probe(v, t) = first(_rhs(vf.factor, v, t, vf.params, state))
    div = _divergence(probe, u, t; f0 = du)
    vf.state[] = next_state
    return du, div
end
_flow_trace(vf::_LogdetField, u, t) = last(_value_and_divergence(vf, u, t))

"""
    flow_logdet(f, z₀, ps, st) -> (z₁, Δlogdet, st)

Forward flow together with ``\\int \\operatorname{tr}\\partial_z f_\\theta\\,dt``, so that

```math
\\log p(z_1) = \\log p(z_0) - \\Delta\\!\\log\\!\\det
```

the instantaneous change of variables. **This is the piece that would make the factor
transport a density rather than a point**. It is not used for that yet: `GaussianBelief` is
now reachable (in `LenticulumCore`), but a flow needs a non-Gaussian, pushforward belief, which
does not exist. See `neuralode.md` §4.2.
"""
function flow_logdet(f::NeuralODEFactor, z₀, ps, st)
    f.state_policy === :fixed && throw(ArgumentError("flow_logdet does not support state_policy=:fixed"))
    stref = Ref(st)
    vf = _LogdetField(f, ps, stref)
    t0, t1 = _factor_times(f, z₀)
    z₁, Δ = integrate_with_divergence(vf, z₀, t0, t1, f.integrator)
    return (z₁, Δ, stref[])
end

"""
    residual(f::NeuralODEFactor, z₀, z₁, ps, st) -> (r, st)

``r = z_1 - \\Phi_{t_0\\to t_1}(z_0)``, the vector energy.
"""
function residual(f::NeuralODEFactor, z₀, z₁, ps, st)
    ẑ₁, st = flow_forward(f, z₀, ps, st)
    return (z₁ .- ẑ₁, st)
end

LenticulumCore.energy(f::NeuralODEFactor, x, a, y, ps, st) = residual(f, x, y, ps, st)

# --- The open model --------------------------------------------------------

"""
    NeuralODEModel(factor, polarity)

The open model the polarity selects. Both directions integrate the dynamics; the inversion
label depends on the numerical method, time grid and deterministic dynamics assumption.
"""
struct NeuralODEModel{F<:NeuralODEFactor,P} <: LenticulumCore.AbstractOpenModel
    factor::F
    polarity::P
end
LenticulumCore.ispure(::NeuralODEModel) = true
LenticulumCore.latentspace(::NeuralODEModel) = nothing

"""
    LenticulumCore.assemble(f::NeuralODEFactor, p, ps, st)

Select the inversion label with `inversion_kind(f.integrator, f.tspan...)`.
Euler/RK4 and adaptive SciML methods use `SolverInversion(integrator)`: reversing time
approximates the continuous inverse, not the inverse of the discrete residual map.
Symmetric fixed-step SciML methods on matching grids use `ExactInversion`, up to nonlinear
solve tolerance and roundoff. Nonempty Lux state conservatively keeps `SolverInversion`,
since state updates can change the dynamics. See
`neuralode.md` §4.3 for convergence and conditioning limitations.
"""
function LenticulumCore.assemble(f::NeuralODEFactor, p::LenticulumCore.Polarity, ps, st)
    # Conservatively avoid promising an inverse when threaded Lux state may change the RHS.
    # The emptiness test is recursive: a nested all-empty state is as stateless as a flat
    # empty one (IL-M2).
    kind = _empty_flow_state(st) ? inversion_kind(f.integrator, f.tspan...) :
           LenticulumCore.SolverInversion(f.integrator)
    return (LenticulumCore.BayesianLens(NeuralODEModel(f, p), kind), st)
end

const _NeuralODELens = LenticulumCore.BayesianLens{<:NeuralODEModel,
    <:Union{LenticulumCore.ExactInversion,LenticulumCore.SolverInversion}}

LenticulumCore.invert_is_extrinsic(::_NeuralODELens) = true     # a flow of points; `π` is not used
function LenticulumCore.invert(lens::_NeuralODELens, π, inputs, ps, st)
    f, p = lens.model.factor, lens.model.polarity
    target = only(LenticulumCore.unobserved_channels(p))
    return _flow_for(f, target, inputs, ps, st)
end

function _flow_for(f::NeuralODEFactor, target::Symbol, inputs, ps, st)
    s, e = startchannel(f), endchannel(f)
    if target === e
        z₀ = _point(_get(inputs, s))
        z₀ === nothing && return (LenticulumCore.TrivialBelief(), st)
        z₁, st = flow_forward(f, z₀, ps, st)
        return (LenticulumCore.DiracBelief(z₁), st)
    elseif target === s
        z₁ = _point(_get(inputs, e))
        z₁ === nothing && return (LenticulumCore.TrivialBelief(), st)
        z₀, st = flow_reverse(f, z₁, ps, st)
        return (LenticulumCore.DiracBelief(z₀), st)
    end
    throw(ArgumentError("channel :$target is not a channel of this NeuralODEFactor"))
end

"""
    Mycelium.factor_message(f::NeuralODEFactor, target, polarity, inputs, prior, ps, st)

A `DiracBelief` on `target`, obtained by integrating in the appropriate direction.

The `prior` is genuinely unused here — unlike [`DEQFactor`](@ref), where it warm-starts the
solver. A flow has nothing to warm-start.
"""
function Mycelium.factor_message(
    f::NeuralODEFactor{names}, target::Symbol, polarity, inputs, prior, ps, st
) where {names}
    target in names || throw(ArgumentError(
        "channel :$target is not a channel of this NeuralODEFactor (has $names)"))
    return _flow_for(f, target, inputs, ps, st)
end

Mycelium.uses_cavity(::NeuralODEFactor) = true

"""
    Mycelium.local_free_energy(f::NeuralODEFactor, msgs, ps, st)

``\\tfrac12\\|z_1 - \\Phi(z_0)\\|^2`` when both endpoints carry points, else `0.0`.

This is zero when the end point was produced by the same numerical forward map.
Reverse-solved endpoints can have nonzero energy from round-trip error. The energy measures
endpoint consistency with the numerical map; it cannot establish continuous-flow accuracy.
"""
function Mycelium.local_free_energy(f::NeuralODEFactor, msgs, ps, st)
    z₀ = _point(_get(msgs, startchannel(f)))
    z₁ = _point(_get(msgs, endchannel(f)))
    (z₀ === nothing || z₁ === nothing) && return (0.0, st)
    r, st = residual(f, z₀, z₁, ps, st)
    return (sum(abs2, r) / 2, st)
end

# Same fixed channel order as GaussianFactor, independent of inversion polarity.
LenticulumCore.free_energy(f::NeuralODEFactor, π, y, ps, st) =
    Mycelium.local_free_energy(f, _incoming_point_messages(f, π, y), ps, st)
function LenticulumCore.entropy(f::NeuralODEFactor, π, y, ps, st)
    _incoming_point_messages(f, π, y)
    return (0.0, st)
end
