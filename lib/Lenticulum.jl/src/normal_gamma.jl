# ---------------------------------------------------------------------------
# A mean and a variance shared by many observations (backlog U4): the conjugate belief over (μ, λ = 1/σ²), its prior, the factor of one
# observation, and a constructor for the plate. See `normal_gamma.md`.
# ---------------------------------------------------------------------------

"""
    NormalGammaBelief(mean, count, shape, rate)

A belief over ``d`` independent pairs of a mean ``\\mu`` and a precision ``\\lambda = 1/\\sigma^2``: ``\\lambda \\sim \\mathrm{Gamma}(\\text{shape}, \\text{rate})``, ``\\mu \\mid \\lambda \\sim \\mathcal N(\\text{mean}, 1/(\\text{count}\\,\\lambda))``.
All four arguments are vectors of length ``d``. `count` says how many observations the knowledge of the mean is worth.

Its density is ``\\prod_i \\lambda_i^{\\nu_i} \\exp(-\\lambda_i(\\kappa_i(\\mu_i - m_i)^2 + S_i)/2)`` up to a constant, with the fields `ν`, `κ`, `m`, `S`; the message from one observation ``x`` is
``(\\tfrac12, 1, x, 0)``. Combining two adds `ν`, `κ`, `S` and the squares between the two means, without subtracting large sums, so that `Float32` keeps its digits when a mean is large
against the spread. The field `e` is what rounding took from the mean `m`, which is then ``m + e``. A message need not have a finite integral ([`isproper`](@ref)).

[`belief_mean`](@ref) gives the mean of ``\\mu``, which exists for shapes above 1/2 only, [`predictive`](@ref) the distribution of a new observation, [`shared_moments`](@ref) the posterior means of ``\\mu`` and ``\\sigma^2``.
"""
struct NormalGammaBelief{V<:AbstractVector} <: LenticulumCore.AbstractBelief
    ν::V
    κ::V
    m::V
    S::V
    e::V
    # Two methods, not a default `e::V = zero(m)`: with it Julia 1.13.4 compiled a caller to an "Unreachable reached" crash (the `Dual` cases of `eltypes.jl`)
    NormalGammaBelief(::Val{:centred}, ν::V, κ::V, m::V, S::V, e::V) where {V<:AbstractVector} = new{V}(ν, κ, m, S, e)
    NormalGammaBelief(::Val{:centred}, ν::V, κ::V, m::V, S::V) where {V<:AbstractVector} = new{V}(ν, κ, m, S, zero(m))
end
function NormalGammaBelief(mean::AbstractVector, count::AbstractVector, shape::AbstractVector, rate::AbstractVector)
    length(mean) == length(count) == length(shape) == length(rate) || throw(DimensionMismatch("NormalGammaBelief: mean, count, shape and rate need one length"))
    all(>(0), count) && all(>(0), shape) && all(>(0), rate) || throw(ArgumentError("NormalGammaBelief: count, shape and rate must be positive"))
    T = float(promote_type(eltype(mean), eltype(count), eltype(shape), eltype(rate))); m, κ, a, b = map(v -> T.(v), (mean, count, shape, rate))
    all(a -> a - T(0.5) > -T(0.5), a) || throw(ArgumentError("NormalGammaBelief: a shape of $(minimum(a)) is zero after rounding, since $T holds the shape minus 1/2; use a larger shape or a wider type"))
    return NormalGammaBelief(Val(:centred), a .- T(0.5), κ, m, 2 .* b)
end
_ng(ν, κ, m, S, e = zero(m)) = NormalGammaBelief(Val(:centred), ν, κ, m, S, e)
_ng_fields(b::NormalGammaBelief) = (b.ν, b.κ, b.m, b.S, b.e)
_ng_apart(a::NormalGammaBelief, b::NormalGammaBelief) = (a.m .- b.m) .+ (a.e .- b.e)          # the distance of two means, to the last digit where they are close
# mean, count, shape, rate
_ng_moments(b::NormalGammaBelief) = (b.m, b.κ, b.ν .+ eltype(b.ν)(0.5), b.S ./ 2)

LenticulumCore.dimension(b::NormalGammaBelief) = length(b.ν)
LenticulumCore._device_leaf(b::NormalGammaBelief) = _device_leaf(b.ν)
Adapt.adapt_structure(to, b::NormalGammaBelief) = _ng(map(v -> Adapt.adapt(to, v), _ng_fields(b))...)
LenticulumCore.isuninformative(b::NormalGammaBelief) = all(v -> all(iszero, v), _ng_fields(b))
LenticulumCore.isproper(b::NormalGammaBelief) = all(>(0), b.κ) && ((_, _, a, r) = _ng_moments(b); all(>(0), a) && all(>(0), r))
_ng_proper(b, who) = isproper(b) ? _ng_moments(b) : throw(ArgumentError("$who: the NormalGammaBelief is improper; give the shared mean and variance a prior, or more observations"))
function LenticulumCore.belief_mean(b::NormalGammaBelief)
    m, _, a, _ = _ng_proper(b, "belief_mean")
    all(>(eltype(a)(0.5)), a) || throw(ArgumentError("belief_mean: a NormalGammaBelief with a shape of 1/2 or less has no mean; `predictive` gives its location"))
    return m
end
Base.show(io::IO, b::NormalGammaBelief) = isproper(b) ? ((m, κ, a, r) = _ng_moments(b); print(io, "NormalGammaBelief(mean = $m, count = $κ, shape = $a, rate = $r)")) :
    print(io, "NormalGammaBelief(improper, dimension $(length(b.ν)))")

function Mycelium.combine(a::NormalGammaBelief, b::NormalGammaBelief)
    length(a.ν) == length(b.ν) || throw(DimensionMismatch("NormalGammaBeliefs of dimensions $(length(a.ν)) and $(length(b.ν))"))
    device = _first_device((a, b)); a, b = _ng_on(device, a), _ng_on(device, b)
    κ = a.κ .+ b.κ; w = b.κ ./ ifelse.(iszero.(κ), one(eltype(κ)), κ); Δ = _ng_apart(b, a)
    # The rounded mean alone would put an error into every later distance, which counts where the spread is near the rounding error of the mean (LP-124, 61)
    t = a.e .+ w .* Δ; m = a.m .+ t; back = m .- a.m
    return _ng(a.ν .+ b.ν, κ, m, a.S .+ b.S .+ a.κ .* w .* Δ .^ 2, (a.m .- (m .- back)) .+ (t .- back))
end
_ng_on(device, b) = device === nothing ? b : _ng(map(v -> _on_device(device, v), _ng_fields(b))...)
# the density to a power
_ng_power(b::NormalGammaBelief, α) = _ng(α .* b.ν, α .* b.κ, one(α) .* b.m, α .* b.S, one(α) .* b.e)
Mycelium.belief_distance(a::NormalGammaBelief, b::NormalGammaBelief) = length(a.ν) == length(b.ν) ?
    max(maximum(abs, _ng_apart(a, b); init = 0.0), maximum(((x, y),) -> maximum(abs, x .- y; init = 0.0), ((a.ν, b.ν), (a.κ, b.κ), (a.S, b.S)))) : Inf
Mycelium._belief_finite(b::NormalGammaBelief) = all(Mycelium._entries_finite, _ng_fields(b))
Mycelium.relative_residual(a::NormalGammaBelief, b::NormalGammaBelief, atol, rtol) = length(a.ν) == length(b.ν) ?
    max(Mycelium._ratio(maximum(abs, _ng_apart(a, b); init = 0.0), max(maximum(abs, a.m; init = 0.0), maximum(abs, b.m; init = 0.0)), atol, rtol),
        maximum(((x, y),) -> Mycelium._group_ratio(x, y, atol, rtol), ((a.ν, b.ν), (a.κ, b.κ), (a.S, b.S)))) : Inf
Mycelium.can_damp(a::NormalGammaBelief, b::NormalGammaBelief) = length(a.ν) == length(b.ν)
Mycelium._damp(a::NormalGammaBelief, b::NormalGammaBelief, α::Real) = Mycelium.combine(_ng_power(a, α), _ng_power(b, 1 - α))

# log ∫ of the unnormalised density
function _ng_logintegral(b::NormalGammaBelief)
    _, κ, a, r = _ng_proper(b, "the free energy")
    T = eltype(κ)
    return sum(@. (T(log(2π)) - log(κ)) / 2 + SpecialFunctions.loggamma(a) - a * log(r))
end
# E_b[log m], for m's unnormalised density
function _ng_expected_log(m::NormalGammaBelief, b::NormalGammaBelief)
    m = _ng_on(_device_leaf(b), m)
    _, κ, a, r = _ng_proper(b, "the free energy"); Δ = _ng_apart(b, m)
    Eλ = a ./ r                                             # E λ(μ − c)² = E λ · (E μ − c)² + 1/κ
    return sum(@. m.ν * (SpecialFunctions.digamma(a) - log(r)) - (m.κ * (Eλ * Δ^2 + inv(κ)) + m.S * Eλ) / 2)
end
# E_b[log m] for b = m ⊗ o: the distance of the two means from the messages, not from b's rounded mean (LP-124, 18)
function _ng_expected_log_with(m::NormalGammaBelief, o::NormalGammaBelief)
    b = Mycelium.combine(m, o); m, o = _ng_on(_device_leaf(b), m), _ng_on(_device_leaf(b), o)
    _, κ, a, r = _ng_proper(b, "the free energy"); Eλ = a ./ r; Δ = _ng_apart(o, m)
    return sum(@. m.ν * (SpecialFunctions.digamma(a) - log(r)) - (m.κ * (Eλ * (o.κ / κ * Δ)^2 + inv(κ)) + m.S * Eλ) / 2)
end
Mycelium.variable_entropy(b::NormalGammaBelief) = _ng_logintegral(b) - _ng_expected_log(b, b)
"""
    belief_logdensity(b::NormalGammaBelief, (μ, λ))

The log density of the means and precisions, two vectors.
"""
function Mycelium.belief_logdensity(b::NormalGammaBelief, (μ, λ)::Tuple{AbstractVector,AbstractVector})
    length(μ) == length(λ) == length(b.ν) || throw(DimensionMismatch("belief_logdensity: $(length(μ)) means and $(length(λ)) precisions for a NormalGammaBelief of dimension $(length(b.ν))"))
    return sum(@. b.ν * log(λ) - λ * (b.κ * ((μ - b.m) - b.e)^2 + b.S) / 2) - _ng_logintegral(b)
end

"""
    shared_moments(b::NormalGammaBelief) -> (; mean, variance)

The posterior means of ``\\mu`` and of ``\\sigma^2`` (`Inf` for a shape of at most 1; the mean of ``\\mu`` is `NaN` for one of at most 1/2): what batch normalisation keeps as running averages.
"""
function shared_moments(b::NormalGammaBelief)
    μ, _, a, r = _ng_proper(b, "shared_moments")
    return (; mean = map((m, a) -> a > oftype(a, 0.5) ? m : oftype(m, NaN), μ, a), variance = map((a, r) -> a > 1 ? r / (a - 1) : oftype(r, Inf), a, r))
end

"""
    predictive(b::NormalGammaBelief) -> (; location, scale, dof)

A new observation ``x`` given the belief: independent Student-t distributions, ``(x - \\text{location})/\\text{scale}`` with `dof` degrees of freedom.
"""
function predictive(b::NormalGammaBelief)
    μ, κ, a, r = _ng_proper(b, "predictive")
    return (; location = μ, scale = sqrt.(r .* (κ .+ 1) ./ (κ .* a)), dof = 2 .* a)
end

"""
    NormalGammaPrior(channel::Symbol, mean, count, shape, rate)

The prior of a mean and a variance shared by other factors, a [`NormalGammaBelief`](@ref) with these arguments. No parameters.
"""
struct NormalGammaPrior{B<:NormalGammaBelief} <: LenticulumCore.AbstractLenticulumFactor
    channel::Symbol
    belief::B
end
NormalGammaPrior(channel::Symbol, mean::AbstractVector, count::AbstractVector, shape::AbstractVector, rate::AbstractVector) =
    NormalGammaPrior(channel, NormalGammaBelief(mean, count, shape, rate))

"""
    SharedNormalFactor(dim; channels = (:x, :shared))

One observation ``x_i \\sim \\mathcal N(\\mu_i, \\sigma_i^2)``, ``i = 1 … \\text{dim}``, whose mean and variance are a variable: the channel `:shared` carries a [`NormalGammaBelief`](@ref). No parameters.

``x`` must be observed or unknown. An observed ``x`` gives `:shared` its exact message. An unknown ``x`` says nothing about `:shared` and receives the mean and the variance of its predictive Student-t
distribution as a Gaussian; exact are the mean and the variance, not the shape, and it needs a shape above 1 ([`predictive`](@ref) has the distribution itself). A Gaussian message on ``x`` has no conjugate answer and throws.
"""
struct SharedNormalFactor <: LenticulumCore.AbstractLenticulumFactor
    dim::Int
    channels::NTuple{2,Symbol}
    function SharedNormalFactor(dim::Integer; channels::NTuple{2,Symbol} = (:x, :shared))
        dim >= 1 || throw(ArgumentError("SharedNormalFactor: dim must be positive; got $dim"))
        allunique(channels) || throw(ArgumentError("SharedNormalFactor: the channels must differ"))
        return new(dim, channels)
    end
end

function _shared_observation(f::SharedNormalFactor, x::LenticulumCore.DiracBelief, like)
    v = _vec(x.value); length(v) == f.dim || throw(DimensionMismatch("SharedNormalFactor of dimension $(f.dim) observes a value of length $(length(v))"))
    T = like isa NormalGammaBelief ? promote_type(float(eltype(v)), eltype(like.ν)) : float(eltype(v)); v = T.(v)
    return _ng(zero.(v) .+ T(0.5), zero.(v) .+ one(T), v, zero.(v))
end
_shared_observation(f::SharedNormalFactor, x, like) = _no_information(x) ? nothing : throw(ArgumentError(
    "SharedNormalFactor: :$(f.channels[1]) must be observed or unknown; a $(nameof(typeof(x))) on it has no conjugate message to the shared mean and variance"))

Mycelium.factor_message(f::NormalGammaPrior, ::Symbol, polarity, inputs, prior, ps, st) = (_ng_on(_first_device((prior,)), f.belief), st)
function Mycelium.factor_message(f::SharedNormalFactor, target::Symbol, polarity, inputs, prior, ps, st)
    x, shared = f.channels
    if target === shared
        m = _shared_observation(f, _get(inputs, x), prior)
        return (m === nothing ? LenticulumCore.TrivialBelief() : m), st
    end
    target === x || throw(ArgumentError("channel :$target is not a channel of this SharedNormalFactor"))
    b = _get(inputs, shared)
    (_no_information(b) || !isproper(b)) && return LenticulumCore.TrivialBelief(), st
    v = shared_moments(b).variance; κ = b.κ
    all(isfinite, v) || return LenticulumCore.TrivialBelief(), st
    return Gaussian(b.m, _eye(v, eltype(v), f.dim) .* (v .* (1 .+ inv.(κ)))), st
end

# −log ∫ of the factor times the incoming message, plus the expected log of the message: ⟨−log f⟩ − H at the factor's belief
function Mycelium.local_free_energy(f::NormalGammaPrior, msgs, ps, st)
    m = _get(msgs, f.channel); own = _ng_logintegral(f.belief)
    _no_information(m) && return zero(own), st
    b = Mycelium.combine(f.belief, m)
    return own - _ng_logintegral(b) + _ng_expected_log_with(m, f.belief), st
end
function Mycelium.local_free_energy(f::SharedNormalFactor, msgs, ps, st)
    x, shared = f.channels; m = _get(msgs, shared); o = _shared_observation(f, _get(msgs, x), m)
    _no_information(m) && throw(ArgumentError("local_free_energy: no belief on :$shared; give the shared mean and variance a prior"))
    o === nothing && return -Mycelium.variable_entropy(m), st                 # an unknown x integrates to one
    b = Mycelium.combine(m, o); T = eltype(b.ν)
    return -_ng_logintegral(b) + _ng_expected_log_with(m, o) + f.dim * T(log(2π)) / 2, st
end

const _SharedNormal = Union{NormalGammaPrior,SharedNormalFactor}
LuxCore.initialparameters(::AbstractRNG, ::_SharedNormal) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::_SharedNormal) = NamedTuple()
LuxCore.parameterlength(::_SharedNormal) = 0
LenticulumCore.islearnable(::_SharedNormal) = false
Mycelium.repeatable_messages(::_SharedNormal) = true
LenticulumCore.channels(f::NormalGammaPrior) = (LenticulumCore.Channel(f.channel, dimension(f.belief)),)
LenticulumCore.channels(f::SharedNormalFactor) = map(n -> LenticulumCore.Channel(n, f.dim), f.channels)
_shared_names(f::NormalGammaPrior) = (f.channel,)
_shared_names(f::SharedNormalFactor) = f.channels
LenticulumCore.supported_polarities(f::_SharedNormal) = _one_unobserved_polarities(_shared_names(f))
LenticulumCore.supports_polarity(f::_SharedNormal, p::LenticulumCore.Polarity) = (names = _shared_names(f);
    Set(keys(p)) == Set(names) && length(LenticulumCore.unobserved_channels(p)) == 1 &&
    all(n -> p[n] isa Union{LenticulumCore.Unobserved,LenticulumCore.Observed,LenticulumCore.Latent}, names))
LenticulumCore.energyspace(::_SharedNormal) = LenticulumCore.energyspace(GaussianFactor(1 => 1))
LenticulumCore.scalarisation(::_SharedNormal) = LenticulumCore.IdentityScalarisation()

"""
    shared_normal_plate!(b::GraphBuilder, name::Symbol, X::AbstractMatrix; prior = (mean = 0, count = 1, shape = 1, rate = 1)) -> Plate

Add the variable `name` (one mean and one variance per row of `X`) with a [`NormalGammaPrior`](@ref) called `<name>_prior`, and a plate `<name>_plate` with a replica per column: the
observed variable `<name>_x`, its [`SharedNormalFactor`](@ref) `<name>_obs` and its data. The entries of `prior` are numbers or vectors.

After [`infer!`](@ref) the marginal of `name` is the exact posterior. A later observation is one more `SharedNormalFactor` on `name`, in this plate's graph or in another plate.
"""
function shared_normal_plate!(b::Mycelium.GraphBuilder, name::Symbol, X::AbstractMatrix; prior = NamedTuple())
    d, n = size(X); T = float(eltype(X)); p = merge((mean = 0, count = 1, shape = 1, rate = 1), prior)
    keys(p) == (:mean, :count, :shape, :rate) || throw(ArgumentError("shared_normal_plate!: prior has the entries mean, count, shape and rate; got $(keys(prior))"))
    d >= 1 && n >= 1 || throw(ArgumentError("shared_normal_plate!: X needs a row and a column; got size $(size(X))"))     # before the builder is changed
    full(v) = v isa Number ? fill(T(v), d) : T.(v)
    at(s) = Symbol(name, s); x, obs, data = at("_x"), at("_obs"), at("_data")
    own = NormalGammaPrior(name, map(full, values(p))...); dimension(own.belief) == d || throw(DimensionMismatch("shared_normal_plate!: a prior of dimension $(dimension(own.belief)) for $d rows"))
    Mycelium.variable!(b, name, d); Mycelium.factor!(b, at("_prior"), own)
    Mycelium.connect!(b, at("_prior"), name, name; direction = Mycelium.Bidirectional())
    return Mycelium.plate!(b, at("_plate"), n) do q, i
        Mycelium.variable!(q, x, d); Mycelium.factor!(q, obs, SharedNormalFactor(d)); Mycelium.factor!(q, data, Mycelium.DataFactor(x, X[:, i]))
        Mycelium.connect!(q, obs, :x, x; direction = Mycelium.Bidirectional()); Mycelium.connect!(q, obs, :shared, name; direction = Mycelium.Bidirectional())
        Mycelium.connect!(q, data, x, x; direction = Mycelium.Emitting())
    end
end
Adapt.@adapt_structure NormalGammaPrior
