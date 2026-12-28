# ---------------------------------------------------------------------------
# The discriminator, read as what it actually is: a DENSITY RATIO ESTIMATOR.
#
# Mohamed & Lakshminarayanan's central identity (arXiv:1610.03483 §3). Train a classifier to
# separate p (label 1) from q (label 0) with equal class priors. At the optimum
#
#     D*(x) = p(x) / (p(x) + q(x))        ⟹        logit D*(x) = log p(x) - log q(x)
#
# **The logit of the optimal discriminator is the log density ratio.** That one line is why
# GANs work, and it is why this file matters to Lenticulum for a reason that has nothing to do
# with generating images:
#
# A log ratio is also a likelihood potential. RatioFactor emits that potential; Mycelium
# applies it once when pooling with particles. `invert` and `reweight` return the posterior.
# ---------------------------------------------------------------------------

"""
    RatioFactor(net, dim; channel = :x, input = identity)

A **density-ratio factor**: a unary factor on `channel` whose potential is an estimated
``\\log r(x) = \\log p(x) - \\log q(x)``.

`net` is any `LuxCore.AbstractLuxLayer` mapping a sample to a **logit** (a real number, or a
length-1 vector). It is the GAN discriminator, and it is read as a ratio estimator rather than
as a classifier — the two are the same object under the identity above.

```julia
d = RatioFactor(my_critic, 2)          # a unary factor on :x
```

!!! note "The energy is estimated, not computed"
    ``\\mathbf{l}^c(x) = -\\log r(x)``, so ``\\mathbb{E}_{q}[-\\log r] = \\mathrm{KL}(q\\,\\|\\,p)``
    — the factor's energy is the integrand of a KL divergence. But ``\\log r`` comes from a
    *fitted network*, so unlike every other factor in this project the energy itself is an
    **estimate**.

    `Bayesian Lens.md` licenses inexact *inversions*. This is a different thing: an inexact
    **energy**, and the free energy has no term that accounts for it. See `ratio.md` §5.
"""
struct RatioFactor{N,F} <: LenticulumCore.AbstractLenticulumFactor
    channel::Symbol
    dim::Int
    net::N
    input::F
end

function RatioFactor(net, dim::Int; channel::Symbol = :x, input = identity)
    dim > 0 || throw(ArgumentError("dim must be positive; got $dim"))
    return RatioFactor(channel, dim, net, input)
end

LuxCore.initialparameters(rng::AbstractRNG, f::RatioFactor) =
    LuxCore.initialparameters(rng, f.net)
LuxCore.initialstates(rng::AbstractRNG, f::RatioFactor) = LuxCore.initialstates(rng, f.net)
LuxCore.parameterlength(f::RatioFactor) = LuxCore.parameterlength(f.net)
LuxCore.statelength(f::RatioFactor) = LuxCore.statelength(f.net)

LenticulumCore.channels(f::RatioFactor) = (LenticulumCore.Channel(f.channel, f.dim),)
LenticulumCore.supported_polarities(f::RatioFactor) =
    (LenticulumCore.Polarity(NamedTuple{(f.channel,)}((LenticulumCore.Unobserved(),))),)
LenticulumCore.supports_polarity(f::RatioFactor, p::LenticulumCore.Polarity) =
    keys(p) == (f.channel,) && p[f.channel] isa LenticulumCore.Unobserved
LenticulumCore.islearnable(::RatioFactor) = true

LenticulumCore.energyspace(::RatioFactor) = LenticulumCore.ScalarEnergySpace()

"""
    logratio(f::RatioFactor, x, ps, st) -> (Real, st)

``\\log r(x) = \\log p(x) - \\log q(x)``, i.e. the discriminator's logit.
"""
function logratio(f::RatioFactor, x, ps, st)
    ℓ, st = LuxCore.apply(f.net, f.input(x), ps, st)
    return (_scalar(ℓ), st)
end

_scalar(v::Real) = float(v)
# A one-element array is read through the core's device-safe single-entry helper, so a
# device logit costs no scalar indexing (Q44, ADV-M6).
_scalar(v::AbstractArray) = (length(v) == 1 ? float(LenticulumCore._only_entry(v)) :
    throw(DimensionMismatch("a RatioFactor's net must return one logit; got $(size(v))")))

"""
    discriminator(f::RatioFactor, x, ps, st) -> (Real, st)

``D(x) = \\sigma(\\log r(x)) = p(x)/(p(x)+q(x))`` — the classifier reading of the same number.

Provided so the identity is visible in code: `discriminator` and [`logratio`](@ref) are the
logistic transform of one another, and which one you call is a matter of which paper you are
reading.
"""
function discriminator(f::RatioFactor, x, ps, st)
    ℓ, st = logratio(f, x, ps, st)
    return (_sigmoid(ℓ), st)
end
_sigmoid(t) = t >= 0 ? 1 / (1 + exp(-t)) : exp(t) / (1 + exp(t))

# Energy: -log r. Minimising E_q[-log r] over q's parameters is minimising KL(q‖p).
function LenticulumCore.energy(f::RatioFactor, x, a, y, ps, st)
    ℓ, st = logratio(f, x, ps, st)
    return (-ℓ, st)
end

# --- Reweighting: what the ratio is FOR ------------------------------------

"""
    reweight(f::RatioFactor, b::SampleBelief, ps, st) -> (SampleBelief, st)

Importance-reweight a particle set by the estimated ratio:
``w_i \\propto w_i^{\\text{old}}\\, r(x_i)``.

If `b`'s particles are drawn from ``q`` and ``r = p/q``, the result is a weighted particle
approximation of ``p``. This explicit posterior operation consumes the cavity; it is
not the outgoing likelihood message. `Mycelium.combine(b, potential)` performs the same
weight update for a potential emitted by this factor, with an ESS warning if it degenerates.

Weights are normalised and computed in log space (a shift by the maximum before
exponentiating), because raw ratios overflow for any interesting `p`/`q` pair.

> [!warning] Reweighting concentrates
> The variance of the weights grows with the divergence between `p` and `q`, and the particle
> set silently collapses onto a handful of samples. Check [`effective_sample_size`](@ref);
> it is the diagnostic that says whether the answer means anything.
"""
function reweight(f::RatioFactor, b::LenticulumCore.SampleBelief, ps, st)
    logits, st = _particle_logits(f, b, ps, st)
    logw = b.weights === nothing ? logits : logits .+ log.(float.(b.weights))
    return (LenticulumCore.SampleBelief(b.samples, _normalise_logweights(logw)), st)
end

function _particle_logits(f, b, ps, st)
    scores = accumulate(_points(b); init = (nothing, st)) do (_, state), point
        logratio(f, _vec(point), ps, state)   # each sample normalised as the Dirac route
    end
    return [first(score) for score in scores], last(last(scores))
end

function _normalise_logweights(logw::AbstractVector)
    all(w -> !isnan(w) && !(isinf(w) && w > 0), logw) || throw(ArgumentError(
        "the log weights are invalid (NaN or +Inf): importance log weights must be \
         finite, or -Inf for zero posterior mass"))
    m = maximum(logw)
    isfinite(m) || throw(ArgumentError(
        "all importance weights underflowed to zero; the ratio estimator and the particle \
         set have disjoint support"))
    w = exp.(logw .- m)
    s = sum(w)
    s > 0 || throw(ArgumentError(
        "all importance weights underflowed to zero; the ratio estimator and the particle \
         set have disjoint support"))
    return w ./ s
end

"""
    effective_sample_size(b::SampleBelief) -> Real

``\\mathrm{ESS} = 1/\\sum_i w_i^2`` for normalised weights; `length(samples)` when unweighted.

Ranges from 1 (one particle carries everything — the answer is a point estimate wearing a
distribution's clothes) to `n` (uniform). **Report it or the reweighting means nothing**, and
`Mycelium.combine` reports a warning on severe weight concentration; explicit `reweight`
callers can inspect this diagnostic themselves.
"""
function effective_sample_size(b::LenticulumCore.SampleBelief)
    b.weights === nothing && return float(length(_points(b)))
    w = float.(b.weights)
    m = maximum(w)
    m > 0 || return zero(m)                 # the degenerate fallback keeps the weights' type
    w = w ./ m
    s = sum(w)
    w = w ./ s
    return 1 / sum(abs2, w)
end

"""
    weighted_mean(b::SampleBelief)
    weighted_cov(b::SampleBelief)

Self-normalised importance-sampling estimates of the first two moments.

The same as LenticulumCore's `belief_mean` and `belief_cov` of a `SampleBelief`, kept under
these names; the test suite checks reweighting against a Gaussian closed form through them.
"""
# LenticulumCore's `belief_mean` and `belief_cov` of a `SampleBelief` (P18: they were defined
# here, type piracy, and moved beside the type)
weighted_mean(b::LenticulumCore.SampleBelief) = LenticulumCore.belief_mean(b)
weighted_cov(b::LenticulumCore.SampleBelief) = LenticulumCore.belief_cov(b)
_weights(b::LenticulumCore.SampleBelief) = LenticulumCore._moment_weights(b)

# --- The factor interface --------------------------------------------------

"""
    RatioModel(factor)

The open model of a unary evidence factor. There is no forward map — a ratio factor does not
*produce* an `x`, it *scores* one — so the inversion is where all the content is.
"""
struct RatioModel{F<:RatioFactor} <: LenticulumCore.AbstractOpenModel
    factor::F
end
LenticulumCore.ispure(::RatioModel) = true
LenticulumCore.latentspace(::RatioModel) = nothing

LenticulumCore.assemble(f::RatioFactor, p::LenticulumCore.Polarity, ps, st) =
    (LenticulumCore.BayesianLens(RatioModel(f), LenticulumCore.AmortisedInversion(f.net)), st)

"""
    LenticulumCore.invert(lens, π, inputs, ps, st)

Reweight the prior `π` by the estimated ratio.

`AmortisedInversion` is the right label: the inversion *is* a learned network with its own
parameters, which `lens.md` says is the structural reason a factor cannot be a Lux layer. A
`RatioFactor` is the first factor in the project where that description is literally true —
the discriminator is trained separately from whatever produced the samples.

The prior is consumed, so this operation returns a posterior. `likelihood_message` instead
returns the ratio potential without consuming the prior or a target-channel input.
"""
function LenticulumCore.invert(
    lens::LenticulumCore.BayesianLens{<:RatioModel,<:LenticulumCore.AmortisedInversion},
    π, inputs, ps, st,
)
    return _score(lens.model.factor, π, ps, st)
end

_score(f::RatioFactor, b::LenticulumCore.SampleBelief, ps, st) = reweight(f, b, ps, st)
_score(::RatioFactor, b::LenticulumCore.DiracBelief, ps, st) = (b, st)   # a clamp dominates
_score(::RatioFactor, ::LenticulumCore.TrivialBelief, ps, st) =
    (LenticulumCore.TrivialBelief(), st)
_score(::RatioFactor, ::Nothing, ps, st) = (LenticulumCore.TrivialBelief(), st)
_score(f::RatioFactor, b, ps, st) = throw(ArgumentError(
    "a RatioFactor can only reweight a SampleBelief (or pass a DiracBelief through); got \
     $(typeof(b)). Reweighting a parametric belief would need to resample it first."))

"""
    Mycelium.factor_message(f::RatioFactor, target, polarity, inputs, prior, ps, st)

The likelihood potential `x ↦ r(x)`, represented by `LogPotentialBelief`.
Neither `prior` nor `inputs` is read. Network parameters and state are captured for
independent log-density evaluations; returned evaluation states are discarded, so message
construction does not run the network or update its state. Use inference-mode network state
when evaluation must be deterministic.
"""
function Mycelium.factor_message(
    f::RatioFactor, target::Symbol, polarity, inputs, prior, ps, st
)
    target === f.channel || throw(ArgumentError(
        "channel :$target is not the channel of this RatioFactor (has :$(f.channel))"))
    return (_ratio_potential(f, ps, st), st)
end

_ratio_potential(f::RatioFactor, ps, st) =
    LenticulumCore.LogPotentialBelief(x -> first(logratio(f, _vec(x), ps, st)))

function LenticulumCore.likelihood_message(
    lens::LenticulumCore.BayesianLens{<:RatioModel,<:LenticulumCore.AmortisedInversion},
    π, inputs, ps, st,
)
    return (_ratio_potential(lens.model.factor, ps, st), st)
end

Mycelium.uses_cavity(::RatioFactor) = true

"""
    Mycelium.local_free_energy(f::RatioFactor, msgs, ps, st)

The energy contribution ``\\mathbb{E}_{b_f}[-\\log r(x)]``, where
``b_f \\propto r\\,\\mu`` and `msgs` contains incoming variable → factor cavity messages `μ`.
For particles this is a self-normalised importance estimate under the reweighted cavity,
not an expectation under the original proposal `q` and hence not generally `KL(q || p)`.

No particle entropy is subtracted: a finite cloud has no Lebesgue density (LP-006).
This is the Bethe energy contribution only, not a complete continuous Bethe free energy
or the Definition 20 particle game free energy. Point priors retain the zero-entropy
convention. An absent or trivial cavity contributes zero; other representations are refused.
"""
function Mycelium.local_free_energy(f::RatioFactor, msgs, ps, st)
    b = _get(msgs, f.channel)
    if b isa LenticulumCore.DiracBelief
        ℓ, st = logratio(f, _vec(b.value), ps, st)
        return (-ℓ, st)
    end
    (b === nothing || b isa LenticulumCore.TrivialBelief) && return (0.0, st)
    b isa LenticulumCore.SampleBelief || throw(ArgumentError(
        "RatioFactor local energy requires a DiracBelief or SampleBelief cavity; got $(typeof(b))"))
    # Reuse the same logits for normalisation and energy; do not score a second time
    # with a changed network state. Zero posterior mass contributes zero, even at log r=-Inf.
    logits, st = _particle_logits(f, b, ps, st)
    w = _normalise_logweights(log.(_weights(b)) .+ logits)
    acc = sum(iszero(wi) ? zero(wi) : -wi * ℓ for (wi, ℓ) in zip(w, logits))
    return (acc, st)
end

# Point priors retain the zero-entropy convention. For particles the local energy
# expectation exists, but a Definition 20 entropy needs an explicit reference measure.
# The factor is unary: y names an observation on a channel it does not have, and a supplied
# one is refused rather than silently ignored (Q44, ADV-L1-point-y).
function _unary_y(f::RatioFactor, y)
    (y === nothing || y isa LenticulumCore.TrivialBelief) || throw(ArgumentError(
        "a RatioFactor is unary on :$(f.channel); an observation y has no contribution to \
         its game (pass nothing or TrivialBelief); got $(typeof(y))"))
    return y
end

function LenticulumCore.free_energy(f::RatioFactor, π::LenticulumCore.DiracBelief, y, ps, st)
    _unary_y(f, y)
    return Mycelium.local_free_energy(f, NamedTuple{(f.channel,)}((π,)), ps, st)
end
function LenticulumCore.entropy(f::RatioFactor, π::LenticulumCore.DiracBelief, y, ps, st)
    _unary_y(f, y)
    return (0.0, st)
end
for op in (:free_energy, :entropy)
    @eval LenticulumCore.$op(::RatioFactor, π, y, ps, st) = throw(ArgumentError(
        "RatioFactor game quantities require a Dirac prior; particle entropy needs an explicit reference measure (LP-006)"))
end
