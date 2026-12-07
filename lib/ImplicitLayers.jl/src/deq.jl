# ---------------------------------------------------------------------------
# The DEQ factor:   r(x, z) = z - g_θ(z, x),   and R_θ = { (x,z) : r(x,z) = 0 }
#
# `DeepEquilibriumNetworks.jl` gives you a Lux layer  x ↦ z*(x): the relation is solved in
# ONE direction and the solve is sealed inside a function. This factor keeps the residual and
# lets the polarity decide which channel to solve for — which is the difference between an
# implicit layer and an implicit *learner*.
#
#   x observed, z unobserved  →  solve z = g(z,x) for z     (what SciML's DEQ does)
#   z observed, x unobserved  →  solve z = g(z,x) for x     (what it cannot do)
#
# Same residual, same solver, different polarity. See `deq.md` and `DEQ as a Relation.md`.
# ---------------------------------------------------------------------------

"""
    DEQFactor(cell, dims::NamedTuple; solver = BroydenSolver(), channels = (:x, :z),
              input = default_cell_input, ift = DenseIFT())

A deep equilibrium model as a **relation**: the fixed-point condition
``z = g_\\theta(z, x)`` presented as a residual, solvable for either channel.

`cell` is any `LuxCore.AbstractLuxLayer` computing ``g_\\theta(z,x)`` — including a
`DeepEquilibriumNetworks.jl` cell, which is exactly such a layer. `dims` gives the two
channel dimensions. Parameters and state are the cell's, untouched. `ift=KrylovIFT()` opts into
matrix-free GMRES (ImplicitSolvers') in solved-state AD rules (load DI); dense LU is the default.

```julia
f = DEQFactor(my_cell, (x = 4, z = 4); solver = BroydenSolver(maxiters = 200))
```

!!! warning "The reverse direction needs a square system"
    Solving ``z = g(z,x)`` for `x` is ``\\dim z`` equations in ``\\dim x`` unknowns. Unless
    ``\\dim x = \\dim z`` it is over- or under-determined and the root solve is not asking a
    well-posed question. [`LenticulumCore.supports_polarity`](@ref) refuses that polarity
    rather than solving it badly; see `deq.md` §3.

Contrast [`LuxFactor`](@ref), which wraps an *already assembled* `DeepEquilibriumNetwork` and
gets one polarity — a Lux layer with extra steps.
"""
struct DEQFactor{names,D<:Tuple,C,S<:AbstractRootSolver,F,K<:AbstractIFT} <:
       LenticulumCore.AbstractLenticulumFactor
    dims::NamedTuple{names,D}
    cell::C
    solver::S
    input::F
    ift::K
end

"""
    default_cell_input(z, x) = (z, x)

How a DEQ cell is called: `LuxCore.apply(cell, input(z, x), ps, st)`. Override via the
`input` keyword for cells expecting a different arrangement — the factor deliberately knows
nothing about the cell's internals.
"""
default_cell_input(z, x) = (z, x)

function DEQFactor(
    cell, dims::NamedTuple;
    solver::AbstractRootSolver = BroydenSolver(),
    channels::Tuple{Symbol,Symbol} = (:x, :z),
    input = default_cell_input,
    ift::AbstractIFT = DenseIFT(),
)
    length(dims) == 2 || throw(ArgumentError(
        "a DEQFactor has exactly two channels (input and state); got $(keys(dims))"))
    all(d -> d isa Int && d > 0, values(dims)) ||
        throw(ArgumentError("channel dimensions must be positive Ints; got $dims"))
    keys(dims) == channels || throw(ArgumentError(
        "dims keys $(keys(dims)) must match channels $channels, in order"))
    return DEQFactor(dims, cell, solver, input, ift)
end

inchannel(f::DEQFactor{names}) where {names} = names[1]
statechannel(f::DEQFactor{names}) where {names} = names[2]
indim(f::DEQFactor) = f.dims[inchannel(f)]
statedim(f::DEQFactor) = f.dims[statechannel(f)]

LuxCore.initialparameters(rng::AbstractRNG, f::DEQFactor) =
    LuxCore.initialparameters(rng, f.cell)
LuxCore.initialstates(rng::AbstractRNG, f::DEQFactor) = LuxCore.initialstates(rng, f.cell)
LuxCore.parameterlength(f::DEQFactor) = LuxCore.parameterlength(f.cell)
LuxCore.statelength(f::DEQFactor) = LuxCore.statelength(f.cell)

LenticulumCore.channels(f::DEQFactor{names}) where {names} =
    map((n, d) -> LenticulumCore.Channel(n, d), names, values(f.dims))

LenticulumCore.islearnable(::DEQFactor) = true
# With the state observed, ½‖z − g(z, x)‖² is no density of z and a cell that is the identity in z
# satisfies every pair (LP-022, `vault/Energy-Based/Why Learned Relations Do Not Collapse.md`), so
# `free_energy_gradient` warns. The input alone observed is the usual case and is fine.
Mycelium.learns_unnormalised(f::DEQFactor, observed) = statechannel(f) in observed

"""
    LenticulumCore.supported_polarities(f::DEQFactor)

Both directions when ``\\dim x = \\dim z``; only the forward one otherwise.

**The count is the point.** A `DeepEquilibriumNetwork` has one direction, fixed when you
construct it. This has two whenever the residual is square, and the second one is a genuinely
new capability rather than a re-labelling — it solves the same equation for the other
variable.
"""
function LenticulumCore.supported_polarities(f::DEQFactor{names}) where {names}
    O, U = LenticulumCore.Observed(), LenticulumCore.Unobserved()
    xc, zc = inchannel(f), statechannel(f)
    fwd = LenticulumCore.Polarity(NamedTuple{names}(map(n -> n === zc ? U : O, names)))
    indim(f) == statedim(f) || return (fwd,)
    bwd = LenticulumCore.Polarity(NamedTuple{names}(map(n -> n === xc ? U : O, names)))
    return (fwd, bwd)
end

function LenticulumCore.supports_polarity(
    f::DEQFactor{names}, p::LenticulumCore.Polarity
) where {names}
    keys(p) == names || return false
    u = LenticulumCore.unobserved_channels(p)
    length(u) == 1 || return false
    length(LenticulumCore.observed_channels(p)) == 1 || return false
    only(u) === statechannel(f) && return true
    # the reverse solve is only well posed on a square residual
    return only(u) === inchannel(f) && indim(f) == statedim(f)
end

"""
    LenticulumCore.pointwise_energyspace(::DEQFactor)

``E_c = \\mathbb{R}^{\\dim z}``: the residual itself, as a **vector**.

This is what [[Scalar and Multivariate Energy]] asks for and what
`VariationalDiffusion`'s factor could not provide — here the residual is a genuine
``\\mathbb{R}^n``-valued object and the natural scalarisation is ``\\tfrac12\\|\\cdot\\|^2``.
Keeping it vector-valued is exactly what the implicit function theorem needs, per that note's
§6.3.
"""
LenticulumCore.pointwise_energyspace(f::DEQFactor) =
    LenticulumCore.EuclideanEnergySpace(statedim(f))
LenticulumCore.pointwise_scalarisation(::DEQFactor) = LenticulumCore.SquaredNorm()

"""
    cell_value(f, z, x, ps, st) -> (g, st)

One forward pass of the cell: ``g_\\theta(z, x)``.
"""
cell_value(f::DEQFactor, z, x, ps, st) =
    LuxCore.apply(f.cell, f.input(z, x), ps, st)

"""
    residual(f::DEQFactor, x, z, ps, st) -> (r, st)

``r = z - g_\\theta(z,x)``, the vector energy. Membership of the relation is ``r \\approx 0``,
which is [[README]]'s definition of an implicit learner instantiated exactly.
"""
function residual(f::DEQFactor, x, z, ps, st)
    g, st = cell_value(f, z, x, ps, st)
    return (z .- g, st)
end

LenticulumCore.energy(f::DEQFactor, x, a, y, ps, st) = residual(f, x, y, ps, st)

# --- Solving, in whichever direction --------------------------------------

"""
    solve_state(f, x, ps, st; z₀, ad = nothing) -> (z★, SolveReport, st)

Solve ``z = g_\\theta(z, x)`` for `z`. The forward DEQ pass — what
`DeepEquilibriumNetworks.jl` does.

`z₀` defaults to zeros, which is `SkipDeepEquilibriumNetwork`'s point of departure: a learned
initial guess can improve convergence and is not implemented (`deq.md` §4.4).

The incoming Lux state is fixed throughout the iterations, then advanced once at the
returned root. Supply an ADTypes backend to use the optional IFT solve rules (tested
with ForwardDiff, Zygote, Enzyme and Mooncake; the latter two also need ForwardDiff
loaded). In this AD path a nonconverged solve throws; reports and
returned state are bookkeeping without tangents. `solve_input(...; ad)` supports the
same first-order backends in the other polarity.
"""
function solve_state(f::DEQFactor, x, ps, st; z₀ = _initial_guess(x, statedim(f)), ad = nothing)
    z, rep, state = _solve_state(ad, f, x, ps, st, z₀)
    return z, _public_report(rep), state
end
function _solve_state(::Nothing, f, x, ps, st, z₀)
    _check_deq_input(f, x)
    # A root must be a root of one fixed function. Threading state across iterations
    # would change the equation with the solver trajectory.
    F(z) = first(residual(f, x, z, ps, st))
    z, rep = _solve_root_ift(F, z₀, f)
    _, stnew = residual(f, x, z, ps, st)
    return (z, rep, stnew)
end
_solve_state(ad, f, x, ps, st, z₀) = LenticulumCore._ad_error(ad)

function _check_deq_input(f, x)
    expected, actual = indim(f), length(x)
    actual == expected || throw(DimensionMismatch("DEQ expected input length $expected, got $actual"))
    return nothing
end

Base.@noinline _solve_metadata(x) = x
function _joint_vector(x, θ)
    # Without parameters the input alone decides the element type and the device.
    isempty(θ) && x isa AbstractArray && return vec(float.(x))
    T = isempty(θ) ? float(eltype(x)) : promote_type(eltype(x), eltype(θ))
    u = similar(θ, T, length(x) + length(θ))
    copyto!(u, 1, x, 1, length(x))
    copyto!(u, length(x) + 1, θ, 1, length(θ))
    return u
end
_implicit_backend(ad) = ad

# Primitive shared by the DI, ChainRules and ForwardDiff extensions. Its joint
# variable contains input followed by flattened parameters; only the root is active.
function _implicit_state(ad, f, u, like, offs, st, z₀)
    nx = indim(f)
    x = u[1:nx]
    ps = LenticulumCore._unflatten(u[(nx + 1):end], offs, like)
    z, rep, stnew = _solve_state(nothing, f, x, ps, st, z₀)
    rep.converged || throw(ArgumentError("DEQ AD requires a converged root; residual norm $(rep.residual)"))
    return z, rep, stnew
end
function _joint_residual(u, f, z, like, offs, st)
    nx = indim(f)
    return first(residual(f, u[1:nx], z,
        LenticulumCore._unflatten(u[(nx + 1):end], offs, like), st))
end
function _root_jacobian(ad, f, u, z, like, offs, st)
    nx = indim(f)
    ps = LenticulumCore._unflatten(u[(nx + 1):end], offs, like)
    return LenticulumCore.energy_jacobian(f, u[1:nx], nothing, z, ps, st; wrt = :y, ad)
end

"""
    solve_input(f, z, ps, st; x₀, ad=nothing) -> (x★, SolveReport, st)

Solve ``z = g_\\theta(z, x)`` for **`x`**, holding `z` fixed — the direction a
`DeepEquilibriumNetwork` cannot be asked for.

Requires ``\\dim x = \\dim z``. Even then it is a general nonlinear root-find in `x` with no
contraction structure to lean on, so `Broyden` is the only sensible solver and convergence is
a genuinely open question per call. That is why the `SolveReport` is returned rather than
discarded.

With `ad`, supports the same first-order IFT backends as `solve_state`, requires
convergence, holds incoming Lux state fixed and advances it once at the root.
Without `ad`, retains legacy state threading across residual evaluations.
"""
function solve_input(f::DEQFactor, z, ps, st; x₀ = _initial_guess(z, indim(f)), ad=nothing)
    indim(f) == statedim(f) || throw(ArgumentError(
        "solve_input needs dim($(inchannel(f))) == dim($(statechannel(f))); got \
         $(indim(f)) and $(statedim(f)). The residual is not square, so solving for \
         :$(inchannel(f)) is not a well-posed root-find."))
    p = _InputProblem(f, f.solver, f.ift)
    if ad !== nothing
        # Reuse every backend's solved-state primitive with the other residual
        # coordinate active. The AD equation holds incoming state fixed.
        return _solve_state(ad, p, z, ps, st, x₀)
    end
    _check_deq_input(p, z)
    stref = Ref(st)
    F = function (x)
        r, s = residual(f, x, z, ps, stref[])
        stref[] = s
        return r
    end
    x, rep = solve_root(F, x₀, f.solver)
    return (x, rep, stref[])
end

# Private problem adapter, not a second model or a second set of AD rules.
struct _InputProblem{F,S,K}
    factor::F
    solver::S
    ift::K
end
indim(p::_InputProblem) = statedim(p.factor)
function _solve_state(::Nothing, p::_InputProblem, z, ps, st, x0)
    _check_deq_input(p, z)
    F(x) = first(residual(p.factor, x, z, ps, st))
    x, rep = _solve_root_ift(F, x0, p)
    _, stnew = residual(p.factor, x, z, ps, st)
    return x, rep, stnew
end
function _joint_residual(u, p::_InputProblem, x, like, offs, st)
    n = indim(p)
    return first(residual(p.factor, x, u[1:n],
        LenticulumCore._unflatten(u[(n+1):end], offs, like), st))
end
function _root_jacobian(ad, p::_InputProblem, u, x, like, offs, st)
    n = indim(p)
    ps = LenticulumCore._unflatten(u[(n+1):end], offs, like)
    return LenticulumCore.energy_jacobian(p.factor, x, nothing, u[1:n], ps, st; wrt=:x, ad)
end

"""
    deq_hvp(loss, f, x, ps, st, direction; wrt=:ps, ad, z₀=zeros(statedim(f)))

Dense second-order IFT adjoint for the scalar `loss(z★)`. Returns a flat
Hessian-vector product in core parameter order (`wrt=:ps`), input order (`:x`),
or input followed by parameters (`:joint`). Load ForwardDiff and DI and pass
`ad=AutoForwardDiff()`. Differentiates residuals and loss twice, never solver
iterations. Requires `DenseIFT()`, a converged root, and a nonsingular Jacobian.
CPU real arrays only; loss may depend on x/parameters only through z★.
Arbitrary nesting of the first-order solve rules is unsupported: use this API.
"""
function deq_hvp(loss, f::DEQFactor, x, ps, st, direction;
                 wrt=:ps, ad=nothing, z₀=_initial_guess(x, statedim(f)))
    wrt in (:ps, :x, :joint) || throw(ArgumentError("deq_hvp wrt must be :ps, :x or :joint"))
    f.ift isa DenseIFT || throw(ArgumentError("deq_hvp supports DenseIFT only"))
    return _deq_hvp(ad, loss, f, x, ps, st, direction, wrt, z₀)
end
_deq_hvp(ad, args...) = throw(ArgumentError(
    "deq_hvp supports only the dedicated AutoForwardDiff second-order adjoint; load ForwardDiff and DifferentiationInterface. Backend nestings are unsupported."))

"""
    solve_input_hvp(loss, f, z, ps, st, direction; wrt=:ps, ad, x₀=zeros(indim(f)))

Dense second-order IFT adjoint for `loss(x★)` in the reverse polarity.
`wrt=:z` selects the observed state, `:ps` flattened parameters, and `:joint`
state followed by parameters. Holds incoming Lux state fixed and advances it once
at the root, as `solve_input(...; ad)`. The restrictions of `deq_hvp` apply.
"""
function solve_input_hvp(loss, f::DEQFactor, z, ps, st, direction;
                         wrt=:ps, ad=nothing, x₀=_initial_guess(z, indim(f)))
    indim(f) == statedim(f) || throw(ArgumentError("solve_input_hvp requires a square residual"))
    wrt in (:ps, :z, :joint) || throw(ArgumentError("solve_input_hvp wrt must be :ps, :z or :joint"))
    f.ift isa DenseIFT || throw(ArgumentError("solve_input_hvp supports DenseIFT only"))
    p = _InputProblem(f, f.solver, f.ift)
    return _deq_hvp(ad, loss, p, z, ps, st, direction, wrt === :z ? :x : wrt, x₀)
end

"""
    deq_sensitivity(f, x, z★, ps, st; wrt = :x, ad = nothing)

The dense IFT sensitivity `-(D_z r) \\ D_u r` at a supplied root. `wrt=:x`
selects inputs; `wrt=:ps` selects flattened parameters in the core tree order.
With `ad=nothing`, use central differences; an ADTypes object uses the optional DI extension.
The incoming state is fixed, and the root must have a nonsingular residual Jacobian.
For differentiating a scalar loss through the root itself use `solve_state(...; ad)`;
its weak AD rules avoid differentiating solver iterations.
"""
function deq_sensitivity(f::DEQFactor, x, z★, ps, st; wrt = :x, ad = nothing)
    wrt in (:x, :ps) || throw(ArgumentError("deq_sensitivity wrt must be :x or :ps"))
    ad = _implicit_backend(ad)
    Jz = LenticulumCore.energy_jacobian(f, x, nothing, z★, ps, st; wrt = :y, ad)
    Ju = LenticulumCore.energy_jacobian(f, x, nothing, z★, ps, st; wrt, ad)
    return -(Jz \ Ju)
end

# --- The open model and the solver inversion -------------------------------

"""
    DEQModel(factor, polarity)

The open model the polarity selects: "solve this fixed-point equation for the unobserved
channel". Pure — a deterministic relation with no internal randomness.
"""
struct DEQModel{F<:DEQFactor,P} <: LenticulumCore.AbstractOpenModel
    factor::F
    polarity::P
end
LenticulumCore.ispure(::DEQModel) = true
LenticulumCore.latentspace(::DEQModel) = nothing

LenticulumCore.assemble(f::DEQFactor, p::LenticulumCore.Polarity, ps, st) =
    (LenticulumCore.BayesianLens(DEQModel(f, p), LenticulumCore.SolverInversion(f.solver)), st)

"""
    LenticulumCore.invert(lens, π, inputs, ps, st) -> (DiracBelief, st)

Run the root solve in the direction the polarity chose.

Returns a `DiracBelief`: a root-find produces a point, not a distribution. Propagating
uncertainty would need the linearisation of [`deq_sensitivity`](@ref) *and* a
`GaussianBelief` to put it in. The type is in `LenticulumCore` now; the covariance is not
built yet. See `deq.md` §4.1.
"""
# a point lens: `π` is only the solver's warm start, so `invert` is the extrinsic message
LenticulumCore.invert_is_extrinsic(::LenticulumCore.BayesianLens{<:DEQModel,<:LenticulumCore.SolverInversion}) = true
function LenticulumCore.invert(
    lens::LenticulumCore.BayesianLens{<:DEQModel,<:LenticulumCore.SolverInversion},
    π, inputs, ps, st,
)
    f, p = lens.model.factor, lens.model.polarity
    target = only(LenticulumCore.unobserved_channels(p))
    b, st = _solve_for(f, target, inputs, π, ps, st)
    return (b, st)
end

function _solve_for(f::DEQFactor, target::Symbol, inputs, π, ps, st; ad=nothing)
    xc, zc = inchannel(f), statechannel(f)
    if target === zc
        x = _point(_get(inputs, xc))
        x === nothing && return (LenticulumCore.TrivialBelief(), st)
        _check_message_ad(ad, promote_type(LenticulumCore._eltype(ps), eltype(x)))
        z₀ = something(_point(π), _initial_guess(x, statedim(f)))
        z, _, st = solve_state(f, x, ps, st; z₀ = z₀, ad)
        return (LenticulumCore.DiracBelief(z), st)
    elseif target === xc
        z = _point(_get(inputs, zc))
        z === nothing && return (LenticulumCore.TrivialBelief(), st)
        _check_message_ad(ad, promote_type(LenticulumCore._eltype(ps), eltype(z)))
        x₀ = something(_point(π), _initial_guess(z, indim(f)))
        x, _, st = solve_input(f, z, ps, st; x₀ = x₀, ad)
        return (LenticulumCore.DiracBelief(x), st)
    end
    throw(ArgumentError("channel :$target is not a channel of this DEQFactor"))
end

"""
    Mycelium.factor_message(f::DEQFactor, target, polarity, inputs, prior, ps, st)

The factor → variable message: a `DiracBelief` on `target`, from a root solve.

The incoming `prior` is used as the solver's **initial guess** and nothing else. That is a
genuinely good use for it — warm-starting from the current belief is what makes iterated
message passing over implicit layers cheap — and it is *not* the same as conditioning on it.
This point site does not condition on the prior; see `deq.md` §4.2.
"""
function Mycelium.factor_message(
    f::DEQFactor{names}, target::Symbol, polarity, inputs, prior, ps, st
) where {names}
    target in names || throw(ArgumentError(
        "channel :$target is not a channel of this DEQFactor (has $names)"))
    return _solve_for(f, target, inputs, prior, ps, st)
end

Mycelium.uses_cavity(::DEQFactor) = true

"""
    Mycelium.local_free_energy(f::DEQFactor, msgs, ps, st)

``\\tfrac12\\|r\\|^2`` at the incoming messages' points, or `0.0` when a channel carries no
point.

Note what this is *not*: there is no entropy term, because the inversion returns a Dirac and
a Dirac has none. So this factor contributes energy only, and the Bethe counting correction
of [[Bethe Free Energy]] has nothing to correct here. `deq.md` §4.3.
"""
function Mycelium.local_free_energy(f::DEQFactor, msgs, ps, st)
    x = _point(_get(msgs, inchannel(f)))
    z = _point(_get(msgs, statechannel(f)))
    (x === nothing || z === nothing) && return (0.0, st)
    r, st = residual(f, x, z, ps, st)
    return (sum(abs2, r) / 2, st)
end

# The polarity-free game follows GaussianFactor: π on the first channel (x), y on
# the second (z). It scores incoming points, without running an inversion.
LenticulumCore.free_energy(f::DEQFactor, π, y, ps, st) =
    Mycelium.local_free_energy(f, _incoming_point_messages(f, π, y), ps, st)
function LenticulumCore.entropy(f::DEQFactor, π, y, ps, st)
    _incoming_point_messages(f, π, y) # same supported domain as free_energy
    return (0.0, st) # ScalarEnergySpace; point-belief entropy convention
end

_check_message_ad(ad, T) = nothing
