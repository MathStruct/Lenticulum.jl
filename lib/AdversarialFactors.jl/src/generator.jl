# ---------------------------------------------------------------------------
# The implicit generative model of Mohamed & Lakshminarayanan (arXiv:1610.03483):
#
#     z ~ q(z),   x = G_θ(z)
#
# You can SAMPLE x. You cannot EVALUATE p_θ(x). That is the paper's definition of implicit,
# and it is a different sense from the one `README.md` means — see `Three Senses of Implicit.md`.
#
# For this project the operational content is one line:
#
#     this is the first factor that produces a `SampleBelief`.
#
# `LenticulumCore` has declared `SampleBelief` since the beginning and nothing has ever
# constructed one. A generator is what it was for.
#
# See `generator.md` and `Implicit Generative Models.md`.
# ---------------------------------------------------------------------------

"""
    NoiseSource(channel, dim; nsamples = 64, rng = Random.default_rng(), dist = _std_normal)

The latent prior ``q(z)`` as an emitting factor: draws `nsamples` particles and hands them on
as a [`LenticulumCore.SampleBelief`](@ref).

This is the ``p(z)`` node of every GAN diagram, and it is a factor rather than a property of
the variable because of [[Everything is a Factor]] — a variable is a wire and has no content
of its own. Non-learnable, arity one, emitting only, exactly like `Mycelium.DataFactor`; the
difference is that a `DataFactor` clamps a point and this scatters a cloud.

`dist(rng, dim, n)` may be replaced to sample from something other than a standard normal;
the default `_std_normal` draws `n` independent `dim`-vectors from ``N(0,I)``. Only the
default supplies an exact density: its unconditional entropy is `dim*(1+log(2π))/2` and its
free energy the negative, and a custom `dist` has no entropy law, so the game quantities
that need one throw.

A stored explicit `rng` (any `AbstractRNG`, e.g. a seeded `Xoshiro`) belongs to the factor
and is **serialised**: every draw is taken under the source's lock, so tasks drawing from
the same source concurrently lose no draw and duplicate none, at the price of one stream
whose interleaving order is the scheduler's. The default `Random.default_rng()` is
task-local and takes no lock. Use a call-site or task-local RNG where independent
reproducible per-task streams are wanted.
"""
struct NoiseSource{R<:AbstractRNG,D} <: LenticulumCore.AbstractLenticulumFactor
    channel::Symbol
    dim::Int
    nsamples::Int
    rng::R
    dist::D
    rng_lock::ReentrantLock
end

_std_normal(rng, d, n) = [randn(rng, d) for _ in 1:n]

function NoiseSource(channel::Symbol, dim::Int; nsamples::Int = 64,
                     rng::AbstractRNG = Random.default_rng(), dist = _std_normal)
    dim > 0 || throw(ArgumentError("dim must be positive; got $dim"))
    nsamples > 0 || throw(ArgumentError("nsamples must be positive; got $nsamples"))
    return NoiseSource(channel, dim, nsamples, rng, dist, ReentrantLock())
end

# The lock guards the stored stream; it is not part of the source's value (LP-111's REDDiff
# pattern). The stream compares by identity, as the default `==` did before the lock existed.
const _NOISE_VALUE_FIELDS = (:channel, :dim, :nsamples, :dist)
Base.:(==)(a::NoiseSource, b::NoiseSource) =
    a.rng === b.rng && all(n -> getfield(a, n) == getfield(b, n), _NOISE_VALUE_FIELDS)
Base.isequal(a::NoiseSource, b::NoiseSource) =
    a.rng === b.rng && all(n -> isequal(getfield(a, n), getfield(b, n)), _NOISE_VALUE_FIELDS)
Base.hash(a::NoiseSource, h::UInt) =
    hash(objectid(a.rng), foldr((n, k) -> hash(getfield(a, n), k), _NOISE_VALUE_FIELDS;
                                init = hash(NoiseSource, h)))

# One draw from the configured stream. An explicit stored RNG is shared state: concurrent
# tasks serialise on it. The task-local default needs no lock and takes none.
function _draw(f::NoiseSource)
    f.rng isa Random.TaskLocalRNG && return f.dist(f.rng, f.dim, f.nsamples)
    return lock(() -> f.dist(f.rng, f.dim, f.nsamples), f.rng_lock)
end

LenticulumCore.channels(f::NoiseSource) = (LenticulumCore.Channel(f.channel, f.dim),)
LenticulumCore.supported_polarities(f::NoiseSource) =
    (LenticulumCore.Polarity(NamedTuple{(f.channel,)}((LenticulumCore.Unobserved(),))),)
LenticulumCore.supports_polarity(f::NoiseSource, p::LenticulumCore.Polarity) =
    keys(p) == (f.channel,) && p[f.channel] isa LenticulumCore.Unobserved
LenticulumCore.islearnable(::NoiseSource) = false
LuxCore.initialparameters(::AbstractRNG, ::NoiseSource) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::NoiseSource) = NamedTuple()
LenticulumCore.energyspace(::NoiseSource) = LenticulumCore.ScalarEnergySpace()
LenticulumCore.energy(::NoiseSource, x, a, y, ps, st) = (0.0, st)

struct NoiseSourceModel{F<:NoiseSource} <: LenticulumCore.AbstractOpenModel
    factor::F
end
LenticulumCore.ispure(::NoiseSourceModel) = true
LenticulumCore.latentspace(::NoiseSourceModel) = nothing

LenticulumCore.assemble(f::NoiseSource, p::LenticulumCore.Polarity, ps, st) =
    (LenticulumCore.BayesianLens(NoiseSourceModel(f), LenticulumCore.TrivialInversion()), st)

function LenticulumCore.invert(
    lens::LenticulumCore.BayesianLens{<:NoiseSourceModel,LenticulumCore.TrivialInversion},
    π, inputs, ps, st,
)
    f = lens.model.factor
    return (LenticulumCore.SampleBelief(_draw(f)), st)
end

function Mycelium.factor_message(f::NoiseSource, target::Symbol, _, _, _, ps, st)
    target === f.channel || throw(ArgumentError(
        "channel :$target is not a channel of this NoiseSource (has :$(f.channel))"))
    return (LenticulumCore.SampleBelief(_draw(f)), st)
end

# Keep the known unconditional entropy constant; point/particle contributions retain
# their conditional forward-accounting convention.
function Mycelium.local_free_energy(f::NoiseSource, msgs, ps, st)
    b = _get(msgs,f.channel)
    (b === nothing || b isa LenticulumCore.TrivialBelief) && f.dist === _std_normal &&
        return LenticulumCore.free_energy(f,LenticulumCore.TrivialBelief(),nothing,ps,st)
    return 0.0, st
end

# =========================================================================== #

"""
    GeneratorFactor(net, dims::NamedTuple; channels = (:z, :x), input = identity)

``x = G_\\theta(z)`` — an **implicit generative model**: samples come out, densities do not.

`net` is any `LuxCore.AbstractLuxLayer` mapping a latent to a sample. `dims` names the two
channels and their dimensions. Parameters and state are the net's, untouched. The factor
samples nothing itself: the particle count is whatever the incoming belief has, and the
stream belongs to the [`NoiseSource`](@ref) that owns the prior cloud.

```julia
g = GeneratorFactor(my_decoder, (z = 8, x = 2))
```

!!! warning "Unidirectional, and honestly so"
    `supported_polarities` returns **one** element. Inverting ``G_\\theta`` — recovering the
    latent that produced a given sample — is the "GAN inversion" problem and is generally
    intractable; there is no residual to solve, because a generator is a *function* with no
    relation behind it. Contrast `ImplicitLayers.DEQFactor`, which has two.

    That is not a limitation of this wrapper. It is what "implicit" means in Mohamed &
    Lakshminarayanan's sense as opposed to `README.md`'s sense — see
    `Three Senses of Implicit.md`.

!!! note "It emits particles, not a point"
    The message is a [`LenticulumCore.SampleBelief`](@ref) — the first one anything in this project has ever
    produced. And `Mycelium.combine` throws on two of those, which is `messages.md` §1's
    recorded main gap. [`RatioFactor`](@ref) is the route around it.

!!! warning "Deprecated keywords"
    The `nsamples` and `rng` keywords of earlier versions were stored and never read, and
    the fields are gone. Both are still accepted, with a deprecation warning, and `nsamples`
    keeps its positive-value check; pass them to the [`NoiseSource`](@ref) instead.
"""
struct GeneratorFactor{names,D<:Tuple,N,F} <:
       LenticulumCore.AbstractLenticulumFactor
    dims::NamedTuple{names,D}
    net::N
    input::F
end

function GeneratorFactor(
    net, dims::NamedTuple;
    nsamples::Int = 64,
    rng::AbstractRNG = Random.default_rng(),
    channels::Tuple{Symbol,Symbol} = (:z, :x),
    input = identity,
)
    length(dims) == 2 || throw(ArgumentError(
        "a GeneratorFactor has exactly two channels (latent and sample); got $(keys(dims))"))
    keys(dims) == channels || throw(ArgumentError(
        "dims keys $(keys(dims)) must match channels $channels, in order"))
    all(d -> d isa Int && d > 0, values(dims)) ||
        throw(ArgumentError("channel dimensions must be positive Ints; got $dims"))
    nsamples > 0 || throw(ArgumentError("nsamples must be positive; got $nsamples"))
    if nsamples != 64 || rng !== Random.default_rng()
        Base.depwarn("GeneratorFactor's nsamples and rng keywords are deprecated and ignored: \
                      the sample count and the stream belong to the NoiseSource. They will \
                      be removed.", :GeneratorFactor)
    end
    return GeneratorFactor(dims, net, input)
end

latentchannel(f::GeneratorFactor{names}) where {names} = names[1]
samplechannel(f::GeneratorFactor{names}) where {names} = names[2]
latentdim(f::GeneratorFactor) = f.dims[latentchannel(f)]
sampledim(f::GeneratorFactor) = f.dims[samplechannel(f)]

LuxCore.initialparameters(rng::AbstractRNG, f::GeneratorFactor) =
    LuxCore.initialparameters(rng, f.net)
LuxCore.initialstates(rng::AbstractRNG, f::GeneratorFactor) =
    LuxCore.initialstates(rng, f.net)
LuxCore.parameterlength(f::GeneratorFactor) = LuxCore.parameterlength(f.net)
LuxCore.statelength(f::GeneratorFactor) = LuxCore.statelength(f.net)

LenticulumCore.channels(f::GeneratorFactor{names}) where {names} =
    map((n, d) -> LenticulumCore.Channel(n, d), names, values(f.dims))
LenticulumCore.islearnable(::GeneratorFactor) = true

LenticulumCore.supported_polarities(f::GeneratorFactor{names}) where {names} = (
    LenticulumCore.Polarity(NamedTuple{names}(
        (LenticulumCore.Observed(), LenticulumCore.Unobserved()))),
)
function LenticulumCore.supports_polarity(
    f::GeneratorFactor{names}, p::LenticulumCore.Polarity
) where {names}
    keys(p) == names || return false
    return p[latentchannel(f)] isa LenticulumCore.Observed &&
           p[samplechannel(f)] isa LenticulumCore.Unobserved
end

# A generator has no residual: it is a function, and every (z, G(z)) pair satisfies it
# exactly. The energy that matters lives on the RatioFactor, which is the whole point of
# `Implicit Generative Models.md` — learning by comparison rather than by likelihood.
LenticulumCore.energyspace(::GeneratorFactor) = LenticulumCore.ScalarEnergySpace()
LenticulumCore.energy(::GeneratorFactor, x, a, y, ps, st) = (0.0, st)

"""
    generate(f::GeneratorFactor, z, ps, st) -> (x, st)

One forward pass: ``G_\\theta(z)`` for a single latent.
"""
generate(f::GeneratorFactor, z, ps, st) = LuxCore.apply(f.net, f.input(z), ps, st)

"""
    LenticulumCore.pushforward(f::GeneratorFactor, belief, ps, st) -> (belief, st)
    LenticulumCore.pushforward(m::GeneratorModel, belief, ps, st) -> (belief, st)

Push a belief on the latent channel through ``G_\\theta`` — AutoBayes' ``c_*\\pi``.

> [!note] This is the first implementation of `pushforward` in the project
> `LenticulumCore` has declared `forward`, `logdensity` and `pushforward` since the beginning
> and nothing has implemented the last one. A generator is the case where it is *easy*: the
> map is deterministic, so pushing a particle set forward is mapping over it, with no
> marginalisation integral at all. `open_model.md` warns that `pushforward` is "one of the two
> expensive operations"; for a sampler it is the cheap one, which is the whole appeal of
> implicit generative models.

| in | out | why |
|---|---|---|
| `DiracBelief` | `DiracBelief` | a function of a point is a point |
| `SampleBelief` | `SampleBelief` | map each particle; **weights are carried through unchanged** |
| `TrivialBelief` | `TrivialBelief` | no latent, no samples |

The middle row is the interesting one and the weight-preservation is not a detail: pushing a
*weighted* particle set through a deterministic map leaves the weights alone, because the map
is a bijection on particle indices. That is why importance weights survive a generator and why
[`RatioFactor`](@ref) can be applied downstream of one.
"""
function LenticulumCore.pushforward(f::GeneratorFactor, b::LenticulumCore.SampleBelief, ps, st)
    ys, st = _push_particles(f, _points(b), ps, st)
    return (LenticulumCore.SampleBelief(collect(ys), b.weights), st)
end

# State-threaded particle map. The Lux state flows through the particles in order, as the
# Dirac route's single pass does. A single `accumulate` scan (the same shape `_particle_logits`
# in ratio.jl uses, which `test/lp113.jl` already differentiates under Zygote) mutates no
# buffer — Zygote differentiates this path — infers its output element type, and wraps every
# sample with `_vec` as the Dirac route does, so a scalar sample reaches a vector-only layer
# as a one-coordinate vector (Q44, ADV-M4). A recursion over a tuple accumulator keeps the
# types concrete too but compiles per particle count: it did not finish 4000 particles.
function _push_particles(f, pts, ps, st)
    pairs = accumulate(pts; init = (nothing, st)) do (_, state), point
        generate(f, _vec(point), ps, state)
    end
    ys = [y for (y, _) in pairs]
    return ys, last(pairs)[2]
end
function LenticulumCore.pushforward(f::GeneratorFactor, b::LenticulumCore.DiracBelief, ps, st)
    y, st = generate(f, _vec(b.value), ps, st)
    return (LenticulumCore.DiracBelief(y), st)
end
LenticulumCore.pushforward(::GeneratorFactor, ::LenticulumCore.TrivialBelief, ps, st) =
    (LenticulumCore.TrivialBelief(), st)
LenticulumCore.pushforward(::GeneratorFactor, ::Nothing, ps, st) =
    (LenticulumCore.TrivialBelief(), st)

"""
    GeneratorModel(factor)

The open model: a deterministic map with the latent as its input. Pure — a generator hides
nothing *given* `z`; what it hides is the density of its own output, and that is not what
``\\llbracket c\\rrbracket`` means.
"""
struct GeneratorModel{F<:GeneratorFactor} <: LenticulumCore.AbstractOpenModel
    factor::F
end
LenticulumCore.ispure(::GeneratorModel) = true
LenticulumCore.latentspace(::GeneratorModel) = nothing

# The canonical interface signature, `pushforward(model, π, ps, st)`.
LenticulumCore.pushforward(m::GeneratorModel, π, ps, st) =
    LenticulumCore.pushforward(m.factor, π, ps, st)
# Deterministic map, exact particle transport — no approximation anywhere.
LenticulumCore.isexact(::GeneratorModel) = true

# `TrivialInversion` for the same reason `LuxFactor` gets it: there is nothing to invert.
LenticulumCore.assemble(f::GeneratorFactor, p::LenticulumCore.Polarity, ps, st) =
    (LenticulumCore.BayesianLens(GeneratorModel(f), LenticulumCore.TrivialInversion()), st)

function LenticulumCore.invert(
    lens::LenticulumCore.BayesianLens{<:GeneratorModel,LenticulumCore.TrivialInversion},
    π, inputs, ps, st,
)
    f = lens.model.factor
    return LenticulumCore.pushforward(f, _get(inputs, latentchannel(f)), ps, st)
end

"""
    Mycelium.factor_message(f::GeneratorFactor, target, polarity, inputs, prior, ps, st)

The pushforward of the latent belief. Asking for a message on the **latent** channel throws:
that is GAN inversion, and this factor cannot do it.
"""
function Mycelium.factor_message(
    f::GeneratorFactor{names}, target::Symbol, polarity, inputs, prior, ps, st
) where {names}
    if target === latentchannel(f)
        throw(ArgumentError(
            "a GeneratorFactor cannot emit on its latent channel :$(latentchannel(f)) — \
             inverting G_θ is the GAN-inversion problem and there is no residual to solve. \
             See `Three Senses of Implicit.md`."))
    end
    target === samplechannel(f) || throw(ArgumentError(
        "channel :$target is not a channel of this GeneratorFactor (has $names)"))
    return LenticulumCore.pushforward(f, _get(inputs, latentchannel(f)), ps, st)
end

function Mycelium.local_free_energy(f::GeneratorFactor, msgs, ps, st)
    source = _get(msgs,latentchannel(f))
    if source isa LenticulumCore.GaussianBelief
        output = _get(msgs,samplechannel(f))
        return LenticulumCore.free_energy(f,output,source,ps,st)
    end
    return 0.0, st
end

# Conditional point games. Exact affine Gaussian games are implemented in transport.jl;
# particle differential entropy cannot be recovered from samples.
function LenticulumCore.free_energy(::GeneratorFactor, π, y::LenticulumCore.DiracBelief, ps, st)
    return (0.0, st)
end
LenticulumCore.entropy(f::GeneratorFactor, π, y::LenticulumCore.DiracBelief, ps, st) =
    LenticulumCore.free_energy(f, π, y, ps, st)
# A fixed draw is a point game; this neither samples nor claims the source density's entropy.
function LenticulumCore.free_energy(f::NoiseSource, π::LenticulumCore.DiracBelief, y, ps, st)
    f.nsamples == 1 || throw(ArgumentError(
        "NoiseSource point-game quantities require nsamples = 1; a particle cloud has no supplied entropy"))
    return (0.0, st)
end
LenticulumCore.entropy(f::NoiseSource, π::LenticulumCore.DiracBelief, y, ps, st) =
    LenticulumCore.free_energy(f, π, y, ps, st)
for op in (:free_energy, :entropy)
    @eval begin
        LenticulumCore.$op(::GeneratorFactor, π, y, ps, st) = throw(ArgumentError(
            "GeneratorFactor game quantities require a fixed Dirac latent observation or the certified affine Gaussian law; particle differential entropy is unavailable"))
        LenticulumCore.$op(::NoiseSource, π, y, ps, st) = throw(ArgumentError(
            "NoiseSource games require a fixed Dirac draw, or the unconditional built-in standard-normal law; custom samplers supply no density"))
    end
end
