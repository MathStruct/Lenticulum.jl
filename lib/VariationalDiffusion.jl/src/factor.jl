# ---------------------------------------------------------------------------
# The diffusion factor: a `LenticulumFactor` whose inversion is a RED-Diff prox.
#
# This is where `ImplicitREDDiff.md`'s selection matrices stop being notation. The factor
# owns one space ℝⁿ, carved into named contiguous blocks (the channels). A `Polarity` assigns
# each block Observed / Unobserved / Latent, and each carries a precision ρ, so
#
#     P = ρ_in P_in + ρ_out P_out + ρ_latent P_latent
#
# is *derived from the polarity*, not configured. `LenticulumCore.channels` already ships
# `default_precision(Observed()) = Inf`, so the hard clamp is the default and the soft clamp
# is what you opt into — which is the right way round.
#
# See `factor.md` and `The Diffusion Factor.md`.
# ---------------------------------------------------------------------------

"""
    DiffusionFactor(blocks::NamedTuple, predictor; prox = REDDiff())

A factor whose prior over its own state space is a diffusion model, and whose Bayesian
inversion is a RED-Diff proximal solve.

`blocks` names the channels and their dimensions; they tile one vector space
``\\mathbb{R}^n``, ``n = \\sum_i \\dim_i``, in declaration order. `predictor` is a
[`NoisePredictor`](@ref) over that whole ``\\mathbb{R}^n`` — **one network for the joint
state**, not one per channel, which is what makes this a relation rather than a collection of
conditionals.

```julia
f = DiffusionFactor((obs = 4, hidden = 4), NoisePredictor(unet, VPSDE());
                    prox = REDDiff(λ = 1.0, steps = 300))
```

This is the diffusion family of implicit learners. The `prox` selects RED-Diff's stochastic
solve, deterministic implicit inference, or ProxDM. All use the
[`LenticulumCore.ProximalInversion`](@ref) interface. For a RED-Diff factor,
pass `rng` to a direct inversion, message or energy call for a task-owned stream.
"""
struct DiffusionFactor{names,D<:Tuple,P<:NoisePredictor,C<:Union{REDDiff,ImplicitProx,ProxDM}} <:
       LenticulumCore.AbstractLenticulumFactor
    blocks::NamedTuple{names,D}
    predictor::P
    prox::C
end

function DiffusionFactor(blocks::NamedTuple, predictor::NoisePredictor; prox = REDDiff())
    isempty(blocks) && throw(ArgumentError("a DiffusionFactor needs at least one channel"))
    all(d -> d isa Int && d > 0, values(blocks)) ||
        throw(ArgumentError("channel dimensions must be positive Ints; got $blocks"))
    n = sum(values(blocks))
    if prox isa ProxDM && prox.nodes === nothing            # the free energy's score nodes, fixed
        prox = ProxDM(prox.prox, prox.t, prox.λ, prox.tol, prox.maxiters, prox.linsolve,
                      field_nodes(Random.Xoshiro(0), n; samples = 8))
    end
    if prox isa ImplicitProx && prox.λ === nothing
        prox = _with_lambda(prox, _resolve_lambda(prox, predictor.schedule))
    end
    if prox isa Union{ImplicitProx,ProxDM}
        size(prox.nodes.ε, 1) == n || throw(DimensionMismatch(
            "the $(nameof(typeof(prox))) nodes have dimension $(size(prox.nodes.ε, 1)) but the channels tile ℝ^$n"))
    end
    return DiffusionFactor(blocks, predictor, prox)
end

"""
    statedim(f::DiffusionFactor) -> Int

``n``, the dimension of the joint space the diffusion prior lives on.
"""
statedim(f::DiffusionFactor) = sum(values(f.blocks))

"""
    blockranges(f::DiffusionFactor) -> NamedTuple

The index range of each channel inside ``\\mathbb{R}^n``. These *are* the selection matrices
``P_{in}, P_{out}, P_{latent}`` of `ImplicitREDDiff.md`, stored as ranges because a diagonal
0/1 matrix is a wasteful way to write a range.
"""
function blockranges(f::DiffusionFactor{names}) where {names}
    ds = values(f.blocks)
    rs = map((e, d) -> (e - d + 1):e, cumsum(ds), ds)        # no captured running offset (Q25)
    return NamedTuple{names}(rs)
end

const _ProxDMFactor = DiffusionFactor{N,D,P,<:ProxDM} where {N,D<:Tuple,P<:NoisePredictor}   # the struct's bounds, or it is not more specific

# Parameters and state are the network's, untouched; with a ProxDM inversion there is a second
# model, the prox, and they are `(predictor = …, prox = …)`.
LuxCore.initialparameters(rng::AbstractRNG, f::DiffusionFactor) =
    LuxCore.initialparameters(rng, f.predictor)
LuxCore.initialstates(rng::AbstractRNG, f::DiffusionFactor) =
    LuxCore.initialstates(rng, f.predictor)
LuxCore.parameterlength(f::DiffusionFactor) = LuxCore.parameterlength(f.predictor)
LuxCore.statelength(f::DiffusionFactor) = LuxCore.statelength(f.predictor)
LuxCore.initialparameters(rng::AbstractRNG, f::_ProxDMFactor) =
    (predictor = LuxCore.initialparameters(rng, f.predictor), prox = LuxCore.initialparameters(rng, f.prox.prox))
LuxCore.initialstates(rng::AbstractRNG, f::_ProxDMFactor) =
    (predictor = LuxCore.initialstates(rng, f.predictor), prox = LuxCore.initialstates(rng, f.prox.prox))
LuxCore.parameterlength(f::_ProxDMFactor) =
    LuxCore.parameterlength(f.predictor) + LuxCore.parameterlength(f.prox.prox)
LuxCore.statelength(f::_ProxDMFactor) =
    LuxCore.statelength(f.predictor) + LuxCore.statelength(f.prox.prox)

LenticulumCore.channels(f::DiffusionFactor{names}) where {names} =
    map((n, d) -> LenticulumCore.Channel(n, d), names, values(f.blocks))

"""
    LenticulumCore.supported_polarities(f::DiffusionFactor)

All ``3^n - 2^n`` assignments with at least one unobserved channel, for at most
four channels (65 assignments). The one-target/all-other-observed entries come first,
in channel order; the remainder follows [`LenticulumCore.polarities`](@ref) order.

Above four channels this throws `ArgumentError`: use `supports_polarity` for membership
or `polarities` for lazy traversal. Structural predicates do not enumerate.
"""
function LenticulumCore.supported_polarities(f::DiffusionFactor{names}) where {names}
    length(names) <= 4 || throw(ArgumentError(
        "DiffusionFactor supported_polarities is capped at 4 channels; use supports_polarity or the lazy polarities iterator"))
    O, U = LenticulumCore.Observed(), LenticulumCore.Unobserved()
    leading = map(names) do t
        LenticulumCore.Polarity(NamedTuple{names}(map(n -> n === t ? U : O, names)))
    end
    rest = Iterators.filter(p -> !(p in leading), LenticulumCore.polarities(f))
    return (leading..., rest...)
end

LenticulumCore.hasnopolarity(::DiffusionFactor) = false
LenticulumCore.isunidirectional(f::DiffusionFactor) = length(f.blocks) == 1

function LenticulumCore.supports_polarity(
    f::DiffusionFactor{names}, p::LenticulumCore.Polarity
) where {names}
    keys(p) == names || return false
    return !isempty(LenticulumCore.unobserved_channels(p))
end

LenticulumCore.islearnable(::DiffusionFactor) = true

"""
    LenticulumCore.energyspace(::DiffusionFactor)

``E_c = \\mathbb{R}^2``, graded as `(clamp, score)`:

| summand | is | role |
|---|---|---|
| `clamp` | ``\\tfrac12\\|P(x_0-x)\\|^2`` | the **energy** ``\\mathbf{l}^c`` — data consistency |
| `score` | ``\\mathbb{E}_{t,\\varepsilon}[\\omega(t)\\|\\varepsilon_\\theta - \\varepsilon\\|^2]`` | denoising surrogate for the learned prior |

The score summand is not posterior entropy or a normalised negative ELBO. Use
`free_energy_upper_bound` for the separately specified finite-chain variational bound;
its model and energy accounting differ from this graph surrogate (LP-009).
"""
LenticulumCore.energyspace(::DiffusionFactor) = LenticulumCore.GradedEnergySpace((
    clamp = LenticulumCore.ScalarEnergySpace(),
    score = LenticulumCore.ScalarEnergySpace(),
))
LenticulumCore.scalarisation(::DiffusionFactor) = LenticulumCore.GradedScalarisation((
    clamp = LenticulumCore.IdentityScalarisation(),
    score = LenticulumCore.IdentityScalarisation(),
))

# --- Polarity → the matrix P ----------------------------------------------

"""
    precision_vector(f, p::Polarity) -> (ρ, hardmask)

The diagonal of ``P = \\rho_{in}P_{in} + \\rho_{out}P_{out} + \\rho_{latent}P_{latent}``, as a
vector of length `n`, together with a `BitVector` marking the coordinates whose precision is
infinite. For a zero-channel factor, returns an empty Float64 vector and an empty mask.

Infinite entries are split off rather than stored as `Inf`: they cannot participate in a
gradient, and the honest treatment is projection. `default_precision(Observed()) == Inf`, so
by default every observed channel lands in `hardmask` and is clamped exactly.
"""
function precision_vector(f::DiffusionFactor{names}, p::LenticulumCore.Polarity) where {names}
    isempty(names) && return (Float64[], falses(0))
    n = statedim(f)
    precisions = map(nm -> float(LenticulumCore.channel_precision(p, nm)), names)
    ρ = zeros(promote_type(map(typeof, precisions)...), n)
    hard = falses(n)
    rs = blockranges(f)
    for (nm, w) in zip(names, precisions)
        r = getfield(rs, nm)
        if isinf(w)
            hard[r] .= true
        else
            ρ[r] .= w
        end
    end
    return (ρ, hard)
end

"""
    assemble_state(f, inputs, π) -> x₀

Build the reference configuration ``x_0`` of ``\\tfrac12\\|P(x_0-x)\\|^2`` by laying each
channel's incoming belief into its block.

A `DiracBelief` contributes its value; anything with a mean contributes that; a channel with
no message contributes zeros. The prior `π` fills unobserved blocks without incoming points. For multiple targets,
a point of the concatenated target dimension is split in channel order. Otherwise the
point is reused on each target block (and must match each block's dimension).
A missing point leaves a zero reference. A positive precision then anchors that channel
to zero; a zero precision ignores the reference.
"""
function assemble_state(f::DiffusionFactor{names}, inputs, π,
                        polarity::Union{Nothing,LenticulumCore.Polarity} = nothing) where {names}
    rs = blockranges(f)
    unobs = polarity === nothing ? names : LenticulumCore.unobserved_channels(polarity)
    prior_point = _point(π)
    prior_ranges = _prior_ranges(f, unobs, prior_point)
    points = map(names) do nm
        v = _point(_get(inputs, nm))
        v === nothing && polarity !== nothing && polarity[nm] isa LenticulumCore.Observed && _refuse_pointless(_get(inputs, nm), nm)
        if v === nothing && nm in unobs && prior_point !== nothing
            r = getfield(rs, nm)
            vp = prior_point[getfield(prior_ranges, nm)]
            (polarity !== nothing || length(vp) == length(r)) && return vp
        end
        return v
    end
    T = foldl(promote_type, map(v -> v === nothing ? Union{} : float(eltype(v)), points); init = Union{})
    x₀ = zeros(T === Union{} ? Float64 : T, statedim(f))
    for (nm, v) in zip(names, points)
        r = getfield(rs, nm)
        v === nothing && continue
        length(v) == length(r) || throw(DimensionMismatch(
            "channel :$nm has dimension $(length(r)) but its message carries $(length(v))"))
        x₀[r] .= v
    end
    return x₀
end

# A joint prior uses concatenated target coordinates. Retain the shared-block convention
# for callers supplying one block's point; single-target slicing is unchanged numerically.
function _prior_ranges(f, unobs, point)
    joint = point !== nothing && length(unobs) > 1 &&
            length(point) == sum(n -> getfield(f.blocks, n), unobs; init = 0)
    ds = map(n -> joint ? getfield(f.blocks, n) : (point === nothing ? 0 : length(point)), unobs)
    return NamedTuple{unobs}(map((e, d) -> joint ? ((e - d + 1):e) : (1:d), cumsum(ds), ds))
end

# Keep a single channel as a Symbol, so its original range and belief path are preserved.
function _inversion_target(p)
    targets = LenticulumCore.unobserved_channels(p)
    isempty(targets) && throw(ArgumentError("diffusion inversion needs an unobserved channel"))
    return length(targets) == 1 ? only(targets) : targets
end
_target_ranges(f, target::Symbol) = getfield(blockranges(f), target)
_target_ranges(f, targets::Tuple) = vcat(map(n -> collect(getfield(blockranges(f), n)), targets)...)

# A belief that says something, but has no single point: clamping its channel at 0 would be silent and wrong.
_refuse_pointless(b, nm) = nothing
_refuse_pointless(b::Union{LenticulumCore.MixtureBelief,LenticulumCore.SampleBelief}, nm) = throw(ArgumentError(
    "channel :$nm is observed, but its $(nameof(typeof(b))) has no mean to clamp it at. A mixture can be evidence with " *
    "ImplicitProx(nodes; evidence = :belief, message = :mixture)"))

_get(inputs, k) = (inputs isa NamedTuple && haskey(inputs, k)) ? getfield(inputs, k) : nothing
_point(::Nothing) = nothing
_point(b::LenticulumCore.DiracBelief) = _vec(b.value)
_point(::LenticulumCore.TrivialBelief) = nothing
_point(::LenticulumCore.SampleBelief) = nothing   # a particle set has no single point
_point(b) = hasproperty(b, :η) ? _mean_or_nothing(b) : nothing
_mean_or_nothing(b) = try
    LenticulumCore.belief_mean(b)
catch
    nothing
end
_vec(v::AbstractVector) = float.(v)
_vec(v::Real) = [float(v)]

# --- The open model and the proximal inversion -----------------------------

"""
    DiffusionModel(factor, polarity)

The open model the polarity selects: an implicit relation on ``\\mathbb{R}^n``, restricted to
predicting the unobserved block from the observed ones.

**Not pure.** The unobserved *and* latent blocks are both reconstructed by the prox, and the
latent ones are exactly AutoBayes' ``\\llbracket c \\rrbracket`` — internal coordinates the
inversion has to fill in and nobody reads.
"""
struct DiffusionModel{F<:DiffusionFactor,P} <: LenticulumCore.AbstractOpenModel
    factor::F
    polarity::P
end
LenticulumCore.ispure(::DiffusionModel) = false
LenticulumCore.latentspace(m::DiffusionModel) =
    LenticulumCore.latent_channels(m.polarity)

LenticulumCore.assemble(f::DiffusionFactor, p::LenticulumCore.Polarity, ps, st) =
    (LenticulumCore.BayesianLens(DiffusionModel(f, p), LenticulumCore.ProximalInversion(f.prox)), st)

"""
    LenticulumCore.likelihood_message(lens, π, inputs, ps, st) -> (belief, st)

A joint message on the concatenated unobserved blocks in channel order. Uses the same
construction as `invert`; for implicit Gaussian/mixture messages, divides out the product
of diagonal target anchors. The diffusion prior remains. An improper mixture component
throws because normalized weights would be undefined; improper Gaussians are allowed.
"""
function LenticulumCore.likelihood_message(
    lens::LenticulumCore.BayesianLens{<:DiffusionModel,<:LenticulumCore.ProximalInversion},
    π, inputs, ps, st; rng = nothing,
)
    f = lens.model.factor
    p = lens.model.polarity
    target = _inversion_target(p)
    return _target_belief(f.prox, f, p, inputs, π, ps, st, target; likelihood = true, rng)
end

"""
    LenticulumCore.invert(lens, π, inputs, ps, st) -> (belief, st)

Run the prox and return a joint belief on the concatenated unobserved blocks in channel
order. Point messages return a `DiracBelief`; `ImplicitProx` can instead return a joint
Gaussian or mixture. `likelihood_message` removes the diagonal anchor on those same
coordinates, retaining the diffusion prior. Mixture anchor removal throws if any component
becomes improper, because normalized weights would be undefined. `factor_message` remains
per-target.

The default return type is a `DiracBelief`; the implicit solver also offers
`message = :gaussian` and `message = :mixture`. For RED-Diff that is faithful rather than lazy: RED-Diff's
variational family is ``q = \\mathcal{N}(\\mu, \\sigma^2 I)`` with ``\\sigma \\to 0``, so the
posterior it computes *is* a point mass. The consequence is recorded in `factor.md` §5 —
a Dirac message dominates every `combine` it meets, so a diffusion factor in a graph
overrides its neighbours rather than negotiating with them.
"""
function LenticulumCore.invert(
    lens::LenticulumCore.BayesianLens{<:DiffusionModel,<:LenticulumCore.ProximalInversion},
    π, inputs, ps, st; rng = nothing,
)
    f = lens.model.factor
    p = lens.model.polarity
    target = _inversion_target(p)
    return _target_belief(f.prox, f, p, inputs, π, ps, st, target; likelihood = false, rng)
end

# the inversion is chosen by the type of `f.prox`: RED-Diff, or the deterministic implicit solver
_run_prox(f::DiffusionFactor, p::LenticulumCore.Polarity, inputs, π, ps, st; rng = nothing) =
    _run_prox(f.prox, f, p, inputs, π, ps, st; rng)

function _run_prox(::ImplicitProx, f::DiffusionFactor, p::LenticulumCore.Polarity, inputs, π, ps, st; rng = nothing)
    # with the polarity's precisions, which `local_free_energy` compares the answer with
    z₀, ρ = _polarity_problem(f, p, inputs, π)
    sol, st = _factor_solve(f.prox, f, z₀, ρ, ps, st)
    return (sol.z, st)
end

function _run_prox(::REDDiff, f::DiffusionFactor, p::LenticulumCore.Polarity, inputs, π, ps, st; rng = nothing)
    x₀ = assemble_state(f, inputs, π, p)
    ρ, hard = precision_vector(f, p)
    ρ² = ρ .^ 2
    datagrad(x) = ρ² .* (x .- x₀)
    return reddiff_solve(f.predictor, f.prox, x₀, datagrad, (hard, x₀), ps, st; rng)
end

"""
    Mycelium.factor_message(f::DiffusionFactor, target, polarity, inputs, prior, ps, st)

The factor → variable message: a `DiracBelief` on `target`, from a RED-Diff prox over the
joint space, or, for `ImplicitProx(…; message = :gaussian)`, a `GaussianBelief` with the target's
own anchor divided out (see [`ImplicitProx`](@ref)).

> [!warning] This is the posterior, not the likelihood
> Every other factor in this project returns a *likelihood* here, with the prior divided out,
> because a variable of degree `d` would otherwise count the prior `d` times
> (`gaussian.jl`'s `invert` docstring). **A diffusion factor cannot divide its prior out** —
> the prior is a neural network and there is no subtraction available in canonical form.
>
> So on a graph where the target variable has degree > 1, this message double-counts. It is
> correct for a degree-1 target (the usual inverse-problem setting: one prior, one
> measurement) and approximate otherwise. `factor.md` §5.
"""
function Mycelium.factor_message(
    f::DiffusionFactor, target::Symbol, polarity, inputs, prior, ps, st; rng = nothing
)
    haskey(f.blocks, target) || throw(ArgumentError(
        "channel :$target is not a channel of this DiffusionFactor (has $(keys(f.blocks)))"))
    p = polarity isa LenticulumCore.Polarity ? polarity : _default_polarity(f, target, inputs)
    return _target_belief(f.prox, f, p, inputs, prior, ps, st, target; likelihood = true, rng)
end

# The belief on selected target blocks: a point, unless the implicit solver is asked for
# Gaussians (`ImplicitProx(…; message = :gaussian)`, in `implicit_factor.jl`).
function _target_belief(prox, f::DiffusionFactor, p, inputs, π, ps, st, target; likelihood::Bool, rng = nothing)
    x, st = _run_prox(f, p, inputs, π, ps, st; rng)
    r = _target_ranges(f, target)
    return (LenticulumCore.DiracBelief(x[r]), st)
end

function _default_polarity(f::DiffusionFactor{names}, target::Symbol, inputs) where {names}
    O, U, L = LenticulumCore.Observed(), LenticulumCore.Unobserved(), LenticulumCore.Latent()
    vals = map(names) do n
        n === target ? U : (_is_evidence(f.prox, _get(inputs, n)) ? O : L)
    end
    return LenticulumCore.Polarity(NamedTuple{names}(vals))
end

# What a channel must carry to be observed when no polarity is given: a point. A mixture is evidence too, and a solver that cannot use it says so. With
# `evidence = :belief` a Gaussian that is flat only in some directions counts as well.
_is_evidence(prox, b) = _point(b) !== nothing
_is_evidence(prox, ::LenticulumCore.MixtureBelief) = true

# --- Energy and the Bethe contribution -------------------------------------

# the score summand: one Monte-Carlo sample for RED-Diff, the fixed-node quadrature for the
# implicit solver (so that the free energy of an ImplicitProx factor is deterministic)
function _score_term(prox::REDDiff, pred, x, ps, st; rng = nothing)
    t, ε = _reddiff_draw(prox, rng) do r
        (sample_time(r, pred.schedule), randn(r, eltype(x), size(x)))
    end
    sc, st = denoising_loss(pred, x, t, ε, ps, st)
    return (reddiff_weight(prox, pred.schedule, t) * sc, st)
end
function _score_term(prox::ImplicitProx, pred, x, ps, st; rng = nothing)
    return _node_score(prox.nodes, _resolve_lambda(prox, pred.schedule), pred, x, ps, st)
end
# ProxDM: the same quadrature at weight λ = 1 (its λ is the splitting's coupling), on the prior's
# own parameter tree
function _score_term(prox::ProxDM, pred, x, ps, st; rng = nothing)
    sc, stp = _node_score(prox.nodes, one(prox.λ), pred, x, ps.predictor, st.predictor)
    return (sc, merge(st, (predictor = stp,)))
end
function _node_score(nodes, λ, pred, x, ps, st)
    acc = zero(float(eltype(x)))
    for k in eachindex(nodes.t)
        t = nodes.t[k]
        sc, st = denoising_loss(pred, x, t, nodes.ε[:, k], ps, st)
        acc += nodes.w[k] * λ * sigma(pred.schedule, t) / alpha(pred.schedule, t) * sc
    end
    return (acc, st)
end

"""
    LenticulumCore.energy(f::DiffusionFactor, x, a, y, ps, st)

The graded energy at a point: `(clamp = ½‖P(x₀-x)‖², score = one MC sample of the
score-matching loss)`. A hard coordinate contributes zero when its state equals
its reference value, and `Inf` otherwise.

`x` is the full state vector, `y` the reference ``x_0``, and `a` the polarity (the slot
AutoBayes reserves for ``\\llbracket c \\rrbracket``, used here to carry the thing that
determines ``P``). That reuse is ugly and is discussed in `factor.md` §4.
"""
function LenticulumCore.energy(f::DiffusionFactor, x, a::LenticulumCore.Polarity, y, ps, st; rng = nothing)
    ρ, hard = precision_vector(f, a)
    d = ρ .* (y .- x)
    clamp_term = any(i -> hard[i] && x[i] != y[i], eachindex(hard)) ? Inf : sum(abs2, d) / 2
    sc, st = _score_term(f.prox, f.predictor, x, ps, st; rng)
    return (LenticulumCore.GradedEnergy((clamp = clamp_term, score = sc)), st)
end

Mycelium.uses_cavity(::DiffusionFactor) = true

"""
    Mycelium.local_free_energy(f::DiffusionFactor, msgs, ps, st)

The factor's Bethe contribution, evaluated at the prox's own solution — i.e. at the point the
inversion actually returned, which is the only point where the two summands are comparable.

When all channels carry points, each point is a soft anchor at the default `Unobserved`
precision. Otherwise, channels with points are hard-clamped. Channels without points are
`Latent` with zero precision. This holds for either `evidence` of an [`ImplicitProx`](@ref).

This is a denoising surrogate, not a normalised Bethe/game free energy: a continuous Dirac
posterior has no finite Lebesgue differential entropy, and `score` does not supply it.
REDDiff samples the score term; fixed-node solvers evaluate a deterministic quadrature.
The separately typed finite-chain ELBO bound is available through `free_energy_upper_bound`.
"""
function Mycelium.local_free_energy(f::DiffusionFactor{names}, msgs, ps, st; rng = nothing) where {names}
    any(n -> _get(msgs, n) isa LenticulumCore.MixtureBelief, names) && throw(ArgumentError(
        "local_free_energy: a mixture has no single point at which this surrogate could be evaluated"))
    has_point = map(n -> _point(_get(msgs, n)) !== nothing, names)
    O, U, L = LenticulumCore.Observed(), LenticulumCore.Unobserved(), LenticulumCore.Latent()
    anchored = all(has_point) ? U : O
    vals = map(present -> present ? anchored : L, has_point)
    ρ = map(present -> present ? LenticulumCore.default_precision(anchored) : 0.0, has_point)
    p = LenticulumCore.Polarity(NamedTuple{names}(vals), NamedTuple{names}(ρ))
    x, st = _run_prox(f, p, msgs, LenticulumCore.TrivialBelief(), ps, st; rng)
    x₀ = assemble_state(f, msgs, LenticulumCore.TrivialBelief(), p)
    return LenticulumCore.energy(f, x, p, x₀, ps, st; rng)
end
