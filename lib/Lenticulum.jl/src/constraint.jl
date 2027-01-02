# ---------------------------------------------------------------------------
# The acausal linear constraint:   0 = Σᵢ Aᵢ xᵢ − c + ε,   ε ~ N(0, Q)
#
# This is ModelingToolkit's `0 ~ ...` equation with a noise term bolted on, and it is the
# n-ary, direction-free generalisation of `GaussianFactor`:
#
#     GaussianFactor(A, b)  ==  LinearConstraintFactor with A_x = −A, A_y = I, c = b
#
# and the messages agree on the nose (asserted in the test suite). The difference is not the
# arithmetic — it is that a `GaussianFactor` has two channels named `in` and `out` and admits
# two polarities, whereas this factor has n channels, none of them distinguished, and admits
# one polarity per channel. That is what "acausal" means, and it is what README.md's
# "Symmetry handling: no distinguished input/output" row asks for.
#
# The categorical content: Gaussian RELATIONS (as opposed to Gaussian maps) form a hypergraph
# category, and an improper belief — Λ singular — is what makes that true. `beliefs.jl`
# already represents those, so this factor costs no new belief machinery.
#
# See `constraint.md`, `ModelingToolkit as an Acausal Relation.md` and
# `Acausal Composition is a Hypergraph Category.md`.
# ---------------------------------------------------------------------------

"""
    LinearConstraintFactor(dims::NamedTuple, m::Int; noise = 0.1, output = nothing, output_coeff = I,
                           init_coeff, init_constant)

The soft linear relation ``0 = \\sum_i A_i x_i - c + \\varepsilon``, ``\\varepsilon \\sim
\\mathcal{N}(0, Q)`` — equivalently the density

```math
f(x_1,\\ldots,x_n) \\;\\propto\\; \\exp\\Bigl(-\\tfrac12 \\bigl\\|\\textstyle\\sum_i A_i x_i - c\\bigr\\|^2_{Q^{-1}}\\Bigr)
```

`dims` names the channels and their dimensions, `m` is the dimension of the residual (the
number of scalar equations). `Q` is a fixed hyperparameter, exactly as in
[`GaussianFactor`](@ref); parameters are `(A, c)`, with `A` a `NamedTuple` keyed by channel.

**Acausal**: no channel is privileged. Every channel can be solved for — "solve this
equation for `x_t`, given the others" — and every one of these messages is exact; the others
may also be latent (`supported_polarities`). As ``Q \\to 0`` the factor becomes the hard relation
``\\{x : \\sum_i A_i x_i = c\\}``; a finite `Q` is the *soft* relation, which is what makes
it a statistical game rather than a set.

```julia
# Kirchhoff's current law at a three-way node: i₁ + i₂ + i₃ = 0
f  = LinearConstraintFactor((i1 = 1, i2 = 1, i3 = 1), 1; noise = 1e-8)
ps = (A = (i1 = ones(1,1), i2 = ones(1,1), i3 = ones(1,1)), c = [0.0])
```

**Output channel** (LP-022). The factor is normalised in its residual, not in its channels, so
with every coefficient learnable it is not a density of any of them: ``A = 0, c = 0`` puts every point on
the relation, and scaling ``A`` and the noise together lowers ``-\\log f`` without bound. With
`output = :y` (`dims[:y] == m`) the coefficient of `y` is fixed at `output_coeff` (the identity, or
an invertible `m × m` matrix) and is not a parameter (`ps.A` omits it): the factor is then the
normalised conditional density of `y` given the other channels, up to the constant
``|\\det A_y|``. Declare it whenever `y` carries data and the other coefficients are learned.

See `constraint.md` for the message algebra and the honest list of what is missing.
"""
struct LinearConstraintFactor{names,D<:Tuple,Q<:AbstractMatrix,W,B,C} <:
       LenticulumCore.AbstractLenticulumFactor
    dims::NamedTuple{names,D}
    m::Int
    Q::Q
    init_coeff::W
    init_constant::B
    output::Union{Symbol,Nothing}
    output_coeff::C
end

function LinearConstraintFactor(
    dims::NamedTuple,
    m::Int;
    noise = 0.1,
    init_coeff = (rng, m, n) -> randn(rng, m, n) ./ sqrt(n),
    init_constant = (rng, m) -> zeros(m),
    output::Union{Symbol,Nothing} = nothing,
    output_coeff = LinearAlgebra.I,
)
    isempty(dims) && throw(ArgumentError("a constraint needs at least one channel"))
    all(d -> d isa Int && d > 0, values(dims)) ||
        throw(ArgumentError("channel dimensions must be positive Ints; got $(dims)"))
    m > 0 || throw(ArgumentError("the residual dimension m must be positive; got $m"))
    Q = _as_cov(noise, m)
    size(Q) == (m, m) || throw(ArgumentError("noise covariance must have size ($m, $m), matching the residual dimension"))
    # Exact `issymmetric` rejects J S Jᵀ, which rounds asymmetrically (LP-019 follow-up).
    LenticulumCore._nearly_symmetric(Q) || throw(ArgumentError("noise covariance must be symmetric"))
    Q = _matrix(LenticulumCore._symmetric_part(Q))   # one consistent matrix from here on
    (_device_leaf(Q) === nothing ? isposdef(Symmetric(Q)) : LenticulumCore._precision_isproper(Q)) ||
        throw(ArgumentError("noise covariance Q must be positive definite"))
    C = output === nothing ? nothing : _output_coeff(dims, m, output, output_coeff, _output_eltype(output_coeff, Q))
    return LinearConstraintFactor(dims, m, Q, init_coeff, init_constant, output, C)
end

# --- A declared output channel (LP-022) ---------------------------------------------

# The fixed coefficient of the output channel, checked: an invertible m × m matrix.
function _output_coeff(dims, m, output, C, ::Type{T}) where {T}
    output === nothing && return nothing
    output in keys(dims) || throw(ArgumentError("output :$output is not a continuous channel (has $(keys(dims)))"))
    dims[output] == m || throw(ArgumentError(
        "output :$output has dimension $(dims[output]); a fixed output coefficient needs the residual dimension $m"))
    A = C isa LinearAlgebra.UniformScaling ? Matrix{T}(C, m, m) : _matrix(T, C)
    size(A) == (m, m) || throw(DimensionMismatch("output_coeff must be $m × $m; got $(size(A))"))
    _host_spectral(LinearAlgebra.rank, A) == m || throw(ArgumentError("output_coeff must be invertible"))
    return A
end

# The number type in which the fixed coefficient is stored. A Boolean one (`I`, the default) stays Boolean
# and takes the parameters' working type at use (`_fixed_at`, `_param_eltype`: the parameters' floating
# promotion, the stored noise's float type when they hold no float), so neither the constructor's `noise`
# nor a Float64 default decides it, and an integer parameter does not widen a Float32 call (P34, LP-094
# finding 6); 0 and 1 are exact in every number type, so two coefficients equal when stored
# (the M-step signature) stay equal at use. Other integers would round in Float32 (16777217), so they keep
# the rule before P34 (the noise's type for `2I`, Float64 for an integer matrix); a floating coefficient
# keeps its own type, and promotion decides.
_output_eltype(C::LinearAlgebra.UniformScaling{Bool}, Q) = Bool
_output_eltype(C::LinearAlgebra.UniformScaling{<:Integer}, Q) = float(promote_type(eltype(Q), typeof(C.λ)))
_output_eltype(C::LinearAlgebra.UniformScaling, Q) = float(typeof(C.λ))
_output_eltype(C, Q) = eltype(C) === Bool ? Bool : float(eltype(C))

# the fixed coefficient at use: a Boolean one in the floating type of the parameters, any other as stored
_fixed_at(::Nothing, f, ps) = nothing
_fixed_at(C::AbstractArray{Bool}, f, ps) = _matrix(_param_eltype(f, ps), C)
_fixed_at(C, f, ps) = C
# the working type of the parameters: their floating promotion, defaulting to the stored noise's
# float type when the parameters hold no float of their own — an integer parameter does not widen
# a Float32 call to Float64 (LP-094 finding 6)
_param_eltype(f, ps) = _compute_eltype(float(eltype(f.Q)), ps)

# The coefficients of every channel: the parameters `_coeffs(f, ps)` with a declared output channel's fixed
# coefficient merged in. Every method of the constraint factors reads `A` through this.
_coeffs(f, ps) = _merge_output(f.output, _fixed_output(f, ps), ps.A)
_fixed_output(f, ps) = _fixed_at(f.output_coeff, f, ps)
_merge_output(::Nothing, _, A) = A
function _merge_output(out::Symbol, C, A)
    haskey(A, out) && throw(ArgumentError(
        "the coefficient of the output channel :$out is fixed (`output`), not a parameter; drop A.$out"))
    return merge(A, NamedTuple{(out,)}((C,)))
end
# Two tied replicas are one relation when they share the noise, the channels and the fixed output
# coefficient: a plate template may set `output_coeff` per replica while the parameters are shared,
# so the batch kernels, which read the coefficients of the first replica, test this (LP-114, LT-M10).
# The types are compared first: equal values in Float32 and Float64 round differently, and `isequal`
# of a host and a device array indexes the device one element by element (review of Q39).
_same_value(a, b) = a === b || (typeof(a) === typeof(b) && isequal(a, b))
_same_relation(h, f) = h === f || (_same_value(h.Q, f.Q) && h.dims == f.dims && h.output === f.output &&
                                   _same_value(h.output_coeff, f.output_coeff))
_check_same_relations(fs) = _same_relations(fs) || throw(ArgumentError(
    "frozen beliefs of tied replicas are evaluated with one relation, but these replicas differ in noise, channels or fixed output coefficient"))
_same_relations(fs) = (f = first(fs); all(h -> _same_relation(h, f), fs))
# the channels whose coefficients are parameters
_learned(f) = Tuple(n for n in keys(f.dims) if n !== f.output)

LuxCore.initialparameters(rng::AbstractRNG, f::LinearConstraintFactor) = (
    A = NamedTuple{_learned(f)}(map(n -> f.init_coeff(rng, f.m, f.dims[n]), _learned(f))),
    c = f.init_constant(rng, f.m),
)
LuxCore.initialstates(::AbstractRNG, ::LinearConstraintFactor) = NamedTuple()
LuxCore.parameterlength(f::LinearConstraintFactor) = f.m * sum(f.dims[n] for n in _learned(f); init = 0) + f.m

LenticulumCore.channels(f::LinearConstraintFactor{names}) where {names} =
    map((n, d) -> LenticulumCore.Channel(n, d), names, values(f.dims))

# The polarities of a relation: one channel `Unobserved()`, each other `Observed()` or `Latent()`.
# Each assignment is its own `Polarity` type, so the list is capped, as for exposed factors.
const _CONSTRAINT_ENUMERATION_CAP = 6
function _one_unobserved_polarities(names::Tuple)
    n = length(names)
    n <= _CONSTRAINT_ENUMERATION_CAP || throw(ArgumentError(
        "a relation with $n channels has $(n * 2^(n - 1)) polarities; use `supports_polarity` \
         or the lazy `LenticulumCore.polarities` instead of listing them"))
    O, U, L = LenticulumCore.Observed(), LenticulumCore.Unobserved(), LenticulumCore.Latent()
    pols = LenticulumCore.Polarity[]
    for t in names, mask in 0:(2^(n - 1) - 1)
        others = Tuple(c for c in names if c !== t)
        role(c) = c === t ? U : (mask >> (findfirst(==(c), others) - 1)) & 1 == 1 ? L : O
        push!(pols, LenticulumCore.Polarity(NamedTuple{names}(map(role, names))))
    end
    return Tuple(pols)
end

"""
    LenticulumCore.supported_polarities(f::LinearConstraintFactor)

Every assignment with exactly one `Unobserved()` channel and each other channel `Observed()` or
`Latent()`: ``n \\cdot 2^{n-1}`` of them, the set [`supports_polarity`](@ref LenticulumCore.supports_polarity) accepts (L-SPEC-001).
The ``n`` with every other channel observed are the ones that matter most: one per channel, and
**none of them is the factor's "real" direction**. The equation was never written in a
direction. This is the enumerated form of "a relation, not a function".

Contrast [`GaussianFactor`](@ref), which has exactly two regardless of anything. Above
$(_CONSTRAINT_ENUMERATION_CAP) channels the list throws, as the contract permits;
`hasnopolarity` and `isunidirectional` answer without it.
"""
LenticulumCore.supported_polarities(f::LinearConstraintFactor{names}) where {names} =
    _one_unobserved_polarities(names)
LenticulumCore.hasnopolarity(::LinearConstraintFactor) = false
LenticulumCore.isunidirectional(::LinearConstraintFactor{names}) where {names} = length(names) == 1

"""
    LenticulumCore.supports_polarity(f::LinearConstraintFactor, p)

Any polarity over exactly this channel set, in any order, with **exactly one** `Unobserved()`
channel.

A `Latent()` channel is integrated out under a flat prior (see
[`Mycelium.factor_message`](@ref) below): the message keeps what the equation says in the
directions that channel cannot reach, and is uninformative when its `A` has full row rank.
A latent channel is a legal modelling choice, and "this equation tells you nothing more about
``x_t`` once ``x_j`` is free" is a correct answer, not an error.
"""
function LenticulumCore.supports_polarity(
    f::LinearConstraintFactor{names}, p::LenticulumCore.Polarity
) where {names}
    Set(keys(p)) == Set(names) || return false
    return length(LenticulumCore.unobserved_channels(p)) == 1
end

LenticulumCore.islearnable(::LinearConstraintFactor) = true

# The grading is the same (fit, complexity, negentropy) as `GaussianFactor`: same model
# class, same decomposition, and `IdentityScalarisation` on each summand keeps it linear and
# therefore composition strict.
LenticulumCore.energyspace(::LinearConstraintFactor) = LenticulumCore.GradedEnergySpace((
    fit = LenticulumCore.ScalarEnergySpace(),
    complexity = LenticulumCore.ScalarEnergySpace(),
    negentropy = LenticulumCore.ScalarEnergySpace(),
))
LenticulumCore.scalarisation(::LinearConstraintFactor) = LenticulumCore.GradedScalarisation((
    fit = LenticulumCore.IdentityScalarisation(),
    complexity = LenticulumCore.IdentityScalarisation(),
    negentropy = LenticulumCore.IdentityScalarisation(),
))

"""
    residual(f::LinearConstraintFactor, vals::NamedTuple, ps) -> Vector

``r = \\sum_i A_i x_i - c``, the pointwise vector energy, in the space where the equation's
own noise lives.

Note the signature: a `NamedTuple` of **all** channel values, with no input/output split,
because the factor has none. See `constraint.md` §3 for why `LenticulumCore.energy`'s
`(x, a, y)` signature cannot express this directly.
"""
function residual(f::LinearConstraintFactor{names}, vals::NamedTuple, ps) where {names}
    r = -convert.(_compute_eltype(float(eltype(ps.c)), ps, vals), ps.c)
    A = _coeffs(f, ps)
    for n in names
        haskey(vals, n) || throw(ArgumentError(
            "residual needs a value for every channel; :$n is missing (have $(keys(vals)))"))
        r = r .+ A[n] * _vec(vals[n])
    end
    return r
end

LenticulumCore.energy(f::LinearConstraintFactor, x, a, y, ps, st) =
    (residual(f, _channel_values(x, y), ps), st)

# The pointwise energy is the residual, scalarised by SquaredNorm(Q⁻¹), as for GaussianFactor;
# the graded spaces above are those of the free energy. The equation has no direction, so
# neither depends on the polarity.
LenticulumCore.pointwise_energyspace(f::LinearConstraintFactor) =
    LenticulumCore.EuclideanEnergySpace(size(f.Q, 1))
LenticulumCore.pointwise_scalarisation(f::LinearConstraintFactor) =
    LenticulumCore.SquaredNorm(_symmetric_inv(f.Q); check = false)

_channel_values(x::NamedTuple, y::NamedTuple) = merge(x, y)
_channel_values(x::NamedTuple, ::Nothing) = x
_channel_values(::Nothing, y::NamedTuple) = y
_channel_values(x, y) = throw(ArgumentError(
    "a LinearConstraintFactor has no input/output split, so `energy` wants NamedTuples of \
     channel values; got $(typeof(x)) and $(typeof(y)). Call `residual(f, vals, ps)` \
     directly with all channels."))

# --- The open model and its exact inversion --------------------------------

"""
    LinearConstraintModel(factor, polarity)

The open model the polarity selects: "solve this equation for the unobserved channel". Pure
— a linear relation with additive Gaussian noise hides nothing.
"""
struct LinearConstraintModel{P,F<:LinearConstraintFactor} <: LenticulumCore.AbstractOpenModel
    factor::F
    polarity::P
end
LenticulumCore.ispure(::LinearConstraintModel) = true
LenticulumCore.latentspace(::LinearConstraintModel) = nothing

LenticulumCore.assemble(f::LinearConstraintFactor, p::LenticulumCore.Polarity, ps, st) =
    (LenticulumCore.BayesianLens(LinearConstraintModel(f, p), LenticulumCore.ExactInversion()), st)

function LenticulumCore.likelihood_message(
    lens::LenticulumCore.BayesianLens{<:LinearConstraintModel,LenticulumCore.ExactInversion},
    π, inputs, ps, st,
)
    f = lens.model.factor
    target = only(LenticulumCore.unobserved_channels(lens.model.polarity))
    return _message(f, target, inputs, ps, st)
end

function LenticulumCore.invert(
    lens::LenticulumCore.BayesianLens{<:LinearConstraintModel,LenticulumCore.ExactInversion},
    π, inputs, ps, st,
)
    msg, st = LenticulumCore.likelihood_message(lens, π, inputs, ps, st)
    return Mycelium.combine(π, msg), st
end

# --- Messages --------------------------------------------------------------

"""
    Mycelium.factor_message(f::LinearConstraintFactor, target, polarity, inputs, prior, ps, st)

The factor → variable message, in canonical form. Writing
``d = c - \\sum_{i \\ne t} A_i m_i`` and ``R = Q + \\sum_{i \\ne t} A_i S_i A_i^\\top`` for
incoming ``\\mathcal{N}(m_i, S_i)``:

```math
\\mu_{c\\to t} \\;=\\; \\mathcal{N}^{-1}\\bigl(A_t^\\top R^{-1} d,\\ A_t^\\top R^{-1} A_t\\bigr)
```

One formula for every direction — the target channel appears only as "which ``A_i`` is
``A_t``". Specialising to two channels with ``A_x = -A``, ``A_y = I``, ``c = b`` reproduces
both of [`GaussianFactor`](@ref)'s messages exactly, forward and backward.

The message is **improper** whenever ``A_t`` is not full column rank — an equation
constrains only the directions it can see, and with fewer equations than unknowns
(``m < \\dim x_t``) that is the normal case, not an edge case. Such a message is an
[`ExtendedGaussian`](@ref), flat along the directions the equation cannot see; a message that is
not flat anywhere is a `GaussianBelief`.

A non-target channel that carries no information (no message, `TrivialBelief()`, a
`Latent()` channel) is integrated out under a flat prior, the limit ``\\tau \\to \\infty`` of
``\\mathcal N(0, \\tau \\Sigma_0)``: ``R^{-1}`` becomes ``R^{-1} - R^{-1} G (G^\\top R^{-1} G)^{+} G^\\top R^{-1}``,
with ``G`` stacking those channels' ``A``'s, the same limit for every ``\\Sigma_0 \\succ 0``. An
improper Gaussian input splits into a proper part on the range of its precision, which enters
``d`` and ``R``, and a flat part on its null space ``N``, which adds ``A_i N`` to ``G``. The
equation then still constrains the directions ``G`` cannot reach. The message is
`TrivialBelief()` when nothing is left, as when ``G`` has full row rank, and an `ExtendedGaussian`
whenever the (projected) ``A_t`` is rank-deficient (under ForwardDiff a declared-improper
`GaussianBelief(η, Λ, true)` instead)
(`constraint.md` §4.1). Under ForwardDiff the flat case is differentiable: when only ``c``, the
inputs' information vectors or means are dual, the flat directions do not move (a flagged input is
then split on its precision's values, `gaussian.md`, "Dual inputs on the flat path"); when they
move (dual coefficients, or a flat input whose precision is dual) the derivative is taken at
constant rank, and a tangent that changes the number of flat directions is an `ArgumentError`
(`gaussian.md`, "Flat directions that move").
"""
Mycelium.factor_message(
    f::LinearConstraintFactor, target::Symbol, polarity, inputs, prior, ps, st
) = _message(f, target, inputs, ps, st)

function _message(f::LinearConstraintFactor{names}, target::Symbol, inputs, ps, st) where {names}
    target in names || throw(ArgumentError(
        "channel :$target is not a channel of this LinearConstraintFactor (has $names)"))
    Q = _covariance_at(f.Q, ps, inputs)
    parts = _input_parts(_split_moments, Val(names), target, inputs, f.dims, eltype(Q))
    return _linear_message(_coeffs(f, ps), _offset_at(ps.c, Q), Q, target, parts, st)
end

# The message to `target` from Σᵢ Aᵢxᵢ = c + ε, the other channels given as `parts`.
function _linear_message(A, c, Q, target, parts, st)
    s, R, G = _accumulate(A, Q, parts)
    d = c .- s
    At = A[target]
    if isempty(G)
        Ri = _spd_inv(R, "Q + Σ AᵢSᵢAᵢᵀ")
        improper = _column_deficient(At)          # rank(L⁻¹Aₜ) = rank(Aₜ)
        return (_likelihood_message(At' * (Ri * d), At' * Ri * At, improper), st)
    end
    T, Li = _residual_metric(R, G, "Q + Σ AᵢSᵢAᵢᵀ")
    Ta = T * At
    rt = _projected_rank(Ta, Li * At)
    rt == 0 && return (LenticulumCore.TrivialBelief(), st)
    return (_likelihood_message(Ta' * (T * d), Ta' * Ta, rt < size(At, 2)), st)
end

"""
    Mycelium.factor_messages(fs::AbstractVector{<:LinearConstraintFactor}, target, polarity, inputs, priors, ps, st)

The messages of tied replicas (a plate). When the replicas have one noise covariance and every
replica's inputs have the same covariances and flat directions (points, or Gaussians of one
covariance, as with data and a shared prior), the metric, its factorisation and the rank test
depend on the parameters only and are computed once; each replica then costs one
matrix-vector product. The messages are those of `factor_message`, term for term. Otherwise each
replica is computed on its own.
"""
function Mycelium.factor_messages(fs::AbstractVector{<:LinearConstraintFactor{names}}, target::Symbol, polarity,
                                  inputs::AbstractVector, priors::AbstractVector, ps, st) where {names}
    target in names || throw(ArgumentError(
        "channel :$target is not a channel of this LinearConstraintFactor (has $names)"))
    return _replica_messages(fs, Val(names), Val(target), inputs, ps, st)
end

function _replica_messages(fs, names, target, inputs, ps, st)
    f = first(fs)
    others = _other_channels(names, target)
    covariances = [_covariance_at(h.Q, ps, inp) for (h, inp) in zip(fs, inputs)]
    Q = first(covariances)
    partss = [map(n -> (n, _split_moments(_get(inp, n), h.dims[n], eltype(Qi))), others)
              for (h, inp, Qi) in zip(fs, inputs, covariances)]
    A = _coeffs(fs[1], ps)
    return _replica_messages(A, f, fs, target, Q, covariances, partss, ps, st)
end

# Specialize the message loop on the merged coefficients and the collected parts.
function _replica_messages(A, f, fs, ::Val{target}, Q, covariances, partss, ps, st) where {target}
    offset = ps.c
    p1 = first(partss)
    same(a, b) = isequal(a[2][2], b[2][2]) && isequal(a[2][3], b[2][3])
    c = _offset_at(offset, Q)
    if !_same_relations(fs) ||
       !all(Qi -> eltype(Qi) === eltype(Q), covariances) ||
       !all(p -> all(splat(same), zip(p, p1)), partss)
        beliefs = Vector{Any}(undef, length(partss))
        for (i, p) in enumerate(partss)
            # each replica's offset in its own covariance's type: the replicas may differ in
            # element type, and rounding the offset to replica 1's type would move it (LP-094 finding 3)
            Qi = covariances[i]
            # each replica's own coefficients: its fixed output coefficient may differ (LT-M10)
            Ai = fs[i] === f ? A : _coeffs(fs[i], ps)
            beliefs[i], st = _linear_message(Ai, _offset_at(offset, Qi), Qi, target, p, st)
        end
        return beliefs, st
    end
    At = A[target]
    _, R, G = _accumulate(A, Q, p1)
    if isempty(G)
        Ri = _spd_inv(R, "Q + Σ AᵢSᵢAᵢᵀ")
        improper = _column_deficient(At)
        K, Λ = At' * Ri, At' * Ri * At
    else
        T, Li = _residual_metric(R, G, "Q + Σ AᵢSᵢAᵢᵀ")
        Ta = T * At
        rt = _projected_rank(Ta, Li * At)
        rt == 0 && return Any[LenticulumCore.TrivialBelief() for _ in partss], st
        K, Λ, improper = Ta' * T, Ta' * Ta, rt < size(At, 2)
    end
    # every replica at once: H = K (c 1ᵀ − Σₙ Aₙ Mₙ), with Mₙ the stacked input means; one precision
    # shared by all the messages (beliefs are not mutated in place)
    Mc = repeat(c, 1, length(partss))
    for (k, (n, _)) in enumerate(p1)
        Mc = Mc .- A[n] * reduce(hcat, [p[k][2][1] for p in partss])
    end
    H = K * Mc
    improper && return _shared_improper_messages(H, Λ), st
    return Any[GaussianBelief(H[:, i], Λ, improper) for i in axes(H, 2)], st
end

# The means Λ⁺ηᵢ, one factor of the split at a time as in the single message, not `Σ * H` (LP-130).
_shared_means(Λ, H) = ((V, K, _) = LenticulumCore._psd_split(Λ, "a flat precision");
    first(LenticulumCore._split_moments(V, K, H)))

# The improper messages of replicas that share Λ, each the `_likelihood_message` that
# `factor_message` returns (an `ExtendedGaussian` for floats; a `GaussianBelief` declared improper
# was returned here before, LP-113, LT-H9). Λ is split once (Σ = Λ⁺, N its null space), with a zero
# information vector: every ηᵢ = K dᵢ lies in the range of Λ = K Aₜ by construction, and checking it
# again per replica refused rounding of the stacked product that the single message does not make
# (review of Q31). Replica i's mean is Λ⁺ηᵢ, projected off N.
function _shared_improper_messages(H, Λ)
    T = eltype(H)
    T <: AbstractFloat && eltype(Λ) <: AbstractFloat ||
        return [_likelihood_message(H[:, i], Λ, true) for i in axes(H, 2)]
    split = LenticulumCore.extended(GaussianBelief(_zeros_like(H, T, size(H, 1)), Λ, true))
    S, N = split.Σ, split.D
    eltype(S) === T || return [_likelihood_message(H[:, i], Λ, true) for i in axes(H, 2)]
    M = _shared_means(Λ, H)
    M = M .- N * (N' * M)
    return [LenticulumCore.ExtendedGaussian(Val(:normalised), M[:, i], S, N) for i in axes(H, 2)]
end

"""
    Mycelium.factor_messages(fs::AbstractVector{<:LinearConstraintFactor}, target, polarity, inputs::NamedTuple, priors, ps, st)

The same messages from message blocks (a plate sweep on blocks, L-ADR-0010): `inputs` holds one
`BeliefBlock` per channel. When the replicas share the noise covariance and each input block is
points, trivial, or proper Gaussians with one shared precision, the shared work is done once
and a full-rank target gives one `GaussianBlock` with a shared precision: ``H = K(c\\,\\mathbf 1^\\top - \\sum_n A_n M_n)``,
with ``M_n`` the input means as columns. Rank-deficient floating-point messages hold
`ExtendedGaussian` replicas in a `VectorBlock`. Explicit `nothing` denotes an absent channel.
"""
function Mycelium.factor_messages(fs::AbstractVector{<:LinearConstraintFactor{names}}, target::Symbol, polarity,
                                  inputs::NamedTuple, priors::AbstractVector, ps, st) where {names}
    target in names || throw(ArgumentError(
        "channel :$target is not a channel of this LinearConstraintFactor (has $names)"))
    # a function barrier: the other channels (`target` is a value) and the coefficients (`output`
    # is a value) are known only at run time; the kernel below is compiled for both (T3, JET)
    return _block_messages(fs, Val(names), Val(target), _coeffs(first(fs), ps),
                           polarity, inputs, priors, ps, st)
end
_block_replica(::Nothing, i) = nothing
_block_replica(b, i) = Mycelium.replica(b, i)

function _block_messages(fs, names, key::Val{target}, A, polarity, inputs, priors, ps, st) where {target}
    f, n = first(fs), length(fs)
    others = _other_channels(names, key)
    Q = _covariance_at(f.Q, map(_block_numbers, inputs), ps)
    parts = map(c -> (c, _block_parts(_get(inputs, c), f.dims[c], n, eltype(Q))), others)
    same = _same_relations(fs)
    shared = !any(p -> p[2] === nothing, parts)
    if same && !shared && _plain_batch_arrays(A, ps.c, Q, inputs)
        # inputs with a precision per replica (EP sites, L-SPEC-006 §8.4): one loop, no belief objects
        out = _linear_block_each(A, _offset_at(ps.c, Q), Q, target, others, inputs, f.dims, n)
        out === nothing || return out, st
    elseif same && !shared
        out = _linear_block_stack(A, _offset_at(ps.c, Q), Q, target, others, inputs, f.dims, n, parts)     # on a device (I33)
        out === nothing || return out, st
    end
    if !same || !shared
        cols = [NamedTuple{keys(inputs)}(map(b -> _block_replica(b, i), values(inputs))) for i in 1:n]
        return Mycelium.belief_block(first(Mycelium.factor_messages(fs, target, polarity, cols, priors, ps, st))), st
    end
    return _shared_block_message(A, _offset_at(ps.c, Q), Q, key,
                                 map(p -> (p[1], something(p[2])), parts), n, st)
end

function _shared_block_message(A, c, Q, ::Val{target}, parts, n, st) where {target}
    device = _device_leaf(Q)
    A = _on_device(device, A)
    parts = _parts_on_device(device, parts)
    At = A[target]
    _, R, G = _accumulate(A, Q, map(((ch, (M, S, N)),) -> (ch, (M[:, 1], S, N)), parts))
    K, Λ, improper = if isempty(G)
        Ri = _spd_inv(R, "Q + Σ AᵢSᵢAᵢᵀ")
        deficient = _column_deficient(At)
        At' * Ri, At' * Ri * At, deficient
    else
        T, Li = _residual_metric(R, G, "Q + Σ AᵢSᵢAᵢᵀ")
        Ta = T * At
        rt = _projected_rank(Ta, Li * At)
        rt == 0 && return Mycelium.TrivialBlock(n), st
        Ta' * T, Ta' * Ta, rt < size(At, 2)
    end
    # H = K(c 1ᵀ − Σₙ Aₙ Mₙ), as Kc − Σₙ (K Aₙ) Mₙ: small products first, one n-column temporary
    H = foldl((acc, (ch, (M, _, _))) -> acc .+ (K * A[ch]) * M, parts; init = _zeros_like(K, eltype(K), size(K, 1), n))
    H = (K * c) .- H
    if improper && eltype(H) <: AbstractFloat && eltype(Λ) <: AbstractFloat
        return Mycelium.VectorBlock(_shared_improper_messages(H, Λ)), st
    end
    return Mycelium.GaussianBlock(H, Λ, fill(improper, n)), st
end

# The batched per-replica kernel uses dense host coefficients, constants and accumulators
# (`_linear_block_each` and friends), so it runs only when every array it touches is a plain host
# float array (GH-20). Dual coefficients — an AD parameter — or device arrays take the per-replica
# path below instead, which preserves their scalar types.
_plain_batch_arrays(A, c, Q, inputs) =
    _plain_floats(A) && _plain_floats(c) && _plain_floats(Q) && all(_plain_block, values(inputs))
_plain_floats(x::AbstractArray) = x isa Array && eltype(x) <: AbstractFloat
_plain_floats(x::AbstractArray{<:AbstractArray}) = x isa Array && all(_plain_floats, x)   # per-replica precisions
_plain_floats(x::NamedTuple) = all(_plain_floats, values(x))
_plain_floats(x::Tuple) = all(_plain_floats, x)
_plain_floats(x) = false
_plain_block(b::Mycelium.PointBlock) = _plain_floats(b.X)
_plain_block(b::Mycelium.GaussianBlock) = _plain_floats(b.η) && _plain_floats(b.Λ)
_plain_block(b) = true                    # TrivialBlock and friends: no array to convert

# The messages of tied replicas whose inputs have a precision per replica: points, and proper
# Gaussian blocks with a shared or a per-replica precision; no flat directions (those take the
# per-replica path). Replica i: Rᵢ = Q + Σₙ Aₙ Sₙ,ᵢ Aₙᵀ, the message N⁻¹(Aₜᵀ Rᵢ⁻¹ dᵢ, Aₜᵀ Rᵢ⁻¹ Aₜ) with
# dᵢ = c − Σₙ Aₙ mₙ,ᵢ, as `_linear_message` without flat inputs, term for term. `nothing` otherwise.
function _linear_block_each(A, c, Q, target, others, inputs, dims, n)
    At = convert(Matrix, A[target])     # keep the parameter object for the rank memo
    _column_deficient(At) && return nothing
    parts = _linear_block_parts(others, inputs, dims, n)
    parts === nothing && return nothing
    means, covs = map(first, parts), map(last, parts)
    D = c .- (isempty(others) ? _zeros_like(c, eltype(c), length(c), n) : reduce(+, [A[ch] * M for (ch, M) in zip(others, means)]))
    gauss = [(Matrix(A[ch]), S) for (ch, S) in zip(others, covs) if S !== nothing]
    return _linear_block_loop(At, Matrix(LinearAlgebra.Symmetric(Matrix(Q))), gauss, D, n)
end

# The same on a device, where a loop over the replicas costs kernels and reads for each of them: one call per step
# for all n, whose number does not depend on n (I33). With Λ = L Lᵀ and W = L⁻¹Aₙᵀ, AₙSₙAₙᵀ = WᵀW and Aₙmₙ = WᵀL⁻¹η;
# with Rᵢ = L Lᵀ and V = L⁻¹Aₜ the message is N⁻¹(VᵀL⁻¹dᵢ, VᵀV), as `grouped_schedule` computes it. `nothing`, and
# with it the path per replica and its errors, for host arrays, element types other than one float type, flat
# directions, precisions that are no `MatrixStack`, and a matrix that is not symmetric or not positive definite.
# `parts`: what `_block_parts` gives for each channel; the moments of a shared precision are taken from there.
function _linear_block_stack(A, c, Q, target, others, inputs, dims, n, parts)
    device = _device_leaf(Q)
    device === nothing && return nothing
    T = eltype(Q)
    T <: AbstractFloat || return nothing
    takes(x) = eltype(x) === T && _device_leaf(x) !== nothing
    for ch in others
        b = _get(inputs, ch)
        (b isa Mycelium.PointBlock && size(b.X, 1) == dims[ch] && takes(b.X)) ||
            (b isa Mycelium.GaussianBlock && size(b.η, 1) == dims[ch] && !any(b.improper) && takes(b.η) &&
             (b.Λ isa Mycelium.MatrixStack ? takes(b.Λ.A) && size(b.Λ.A, 1) == size(b.Λ.A, 2) == dims[ch] :
              b.Λ isa AbstractMatrix && takes(b.Λ))) || return nothing
    end
    all(ch -> eltype(A[ch]) === T, (target, others...)) && eltype(c) === T || return nothing
    _column_deficient(A[target]) && return nothing
    A = _on_device(device, A)
    m = size(Q, 1)
    R, D = reshape(_matrix(Q), m, m, 1), reshape(c, m, 1, 1)
    for (ch, part) in parts
        b, An = _get(inputs, ch), _matrix(A[ch])
        if b isa Mycelium.PointBlock
            D = D .- reshape(An * b.X, m, 1, n)
        elseif b.Λ isa AbstractMatrix
            part === nothing && return nothing
            M, C, flat = part
            flat === nothing || return nothing
            D = D .- reshape(An * M, m, 1, n)
            R = R .+ reshape(An * C * An', m, m, 1)
        else
            S = LenticulumCore._stack_symmetrised(b.Λ.A)
            S === nothing && return nothing
            L = LenticulumCore._stack_cholesky(S)
            L === nothing && return nothing
            W, r = _stack_solve_both(L, permutedims(An), b.η)
            R = R .+ LenticulumCore._stack_tmul(W, W)
            D = D .- LenticulumCore._stack_tmul(W, r)
        end
    end
    size(R, 3) == n || return nothing                # every precision is shared: the path above has one factorisation
    R = LenticulumCore._stack_symmetrised(R)                                    # Q need not be symmetric to the last bit
    R === nothing && return nothing
    L = LenticulumCore._stack_cholesky(R)
    L === nothing && return nothing
    V, r = _stack_solve_both(L, _matrix(A[target]), size(D, 3) == n ? reshape(D, m, n) : repeat(reshape(D, m, 1), 1, n))
    return Mycelium.GaussianBlock(reshape(LenticulumCore._stack_tmul(V, r), :, n),
                                  Mycelium.MatrixStack(LenticulumCore._stack_tmul(V, V)), fill(false, n))
end
# L⁻¹B for one matrix B and every L of the stack, and L⁻¹x for the columns x of X, in one solve.
function _stack_solve_both(L, B, X)
    d, k, n = size(B, 1), size(B, 2), size(L, 3)
    Y = LenticulumCore._stack_solve(L, hcat(LenticulumCore._stack_repeat(B, n), reshape(X, d, 1, n)))
    return Y[:, 1:k, :], Y[:, (k + 1):(k + 1), :]
end

_linear_block_parts(::Tuple{}, inputs, dims, n) = ()
function _linear_block_parts(others, inputs, dims, n)
    ch = first(others)
    b = _get(inputs, ch)
    if b isa Mycelium.PointBlock && size(b.X, 1) == dims[ch]
        part = (b.X, nothing)
    elseif b isa Mycelium.GaussianBlock && size(b.η, 1) == dims[ch] && !any(b.improper)
        part = _block_moments_each(b, n)
        part === nothing && return nothing
    else
        return nothing
    end
    rest = _linear_block_parts(Base.tail(others), inputs, dims, n)
    rest === nothing && return nothing
    return (part, rest...)
end

# Means and covariances of a proper Gaussian block, one per replica; `nothing` if one is not proper.
function _block_moments_each(b, n)
    d = size(b.η, 1)
    T = float(promote_type(eltype(b.η), b.Λ isa AbstractMatrix ? eltype(b.Λ) : mapreduce(eltype, promote_type, b.Λ)))
    M = Matrix{T}(undef, d, n); S = Vector{Matrix{T}}(undef, n)
    W = Matrix{T}(undef, d, d)
    for i in 1:n
        copyto!(W, b.Λ isa AbstractMatrix ? b.Λ : b.Λ[i])
        C = LenticulumCore._small_cholesky!(W; check = false)
        LinearAlgebra.issuccess(C) || return nothing
        M[:, i] .= C \ view(b.η, :, i)
        S[i] = inv(C)
    end
    return M, S
end

# Rᵢ = Q + Σ AₙSₙ,ᵢAₙᵀ, then Aₜᵀ Rᵢ⁻¹ dᵢ and Aₜᵀ Rᵢ⁻¹ Aₜ, with buffers: d and n are small and large.
function _linear_block_loop(At, Q, gauss, D, n)
    m, dt = size(At)
    # the covariances' type from their container (one per channel), not by splatting every replica
    TS = isempty(gauss) ? Bool : mapreduce(g -> eltype(eltype(last(g))), promote_type, gauss)
    Tval = float(promote_type(eltype(At), eltype(Q), eltype(D), TS))
    η = _zeros_like(Q, Tval, dt, n)
    Λs = Vector{Matrix{Tval}}(undef, n)
    R = similar(Q, Tval); T = similar(Q, Tval); AS = [_zeros_like(An, Tval, m, size(An, 2)) for (An, _) in gauss]
    Rd = _zeros_like(Q, Tval, m); RA = _zeros_like(Q, Tval, m, dt)
    for i in 1:n
        copyto!(R, Q)
        for (k, (An, S)) in enumerate(gauss)
            LinearAlgebra.mul!(AS[k], An, S[i])
            LinearAlgebra.mul!(R, AS[k], An', true, true)
        end
        copyto!(T, R)
        C = LenticulumCore._small_cholesky!(T; check = false)
        LinearAlgebra.issuccess(C) || throw(ArgumentError("Q + Σ AᵢSᵢAᵢᵀ is not positive definite: $R"))
        Rd .= view(D, :, i); LinearAlgebra.ldiv!(C, Rd)
        LinearAlgebra.mul!(view(η, :, i), At', Rd)
        copyto!(RA, At); LinearAlgebra.ldiv!(C, RA)
        Λs[i] = At' * RA
    end
    return Mycelium.GaussianBlock(η, Λs, fill(false, n))
end

# A channel's block as (M, S, N): the means as columns, one covariance S and one flat basis N
# for every replica (as `_split_moments`), or `nothing` when the replicas differ in S or N, or a
# precision is improper but not zero.
# An offset in the working type of a call whose covariance is `Q`: `float.` widened an integer
# offset to Float64 in a Float32 call (LP-091 finding 3). A copy, as `float.` made one.
_offset_at(c, Q) = _on_device(_device_leaf(Q), convert.(float(promote_type(eltype(c), eltype(Q))), c))

# Numeric storage of a plate input, for the same promotion as a single message.
_block_numbers(b) = b
_block_numbers(b::Mycelium.PointBlock) = b.X
_block_numbers(b::Mycelium.GaussianBlock) = (b.η, b.Λ isa Mycelium.MatrixStack ? b.Λ.A : b.Λ)
_block_numbers(b::Mycelium.CategoricalBlock) = b.logp
_block_numbers(b::Mycelium.MixtureBlock) = (b.η, b.Λ, b.logw)
_block_numbers(b::Mycelium.ComponentMixtureBlock) = (b.η, b.Λs, b.logw)
_block_numbers(b::Mycelium.VectorBlock) = b.beliefs

_block_parts(::Mycelium.TrivialBlock, d, n, T = Float64) = (fp = _flat_part(d, T); (zeros(T, d, n), fp[2], fp[3]))
_block_parts(::Nothing, d, n, T = Float64) = _block_parts(Mycelium.TrivialBlock(n), d, n, T)
_block_parts(b::Mycelium.PointBlock, d, n, T = Float64) = size(b.X, 1) == d ? (b.X, _zeros_like(b.X, float(eltype(b.X)), d, d), nothing) : nothing
function _block_parts(b::Mycelium.GaussianBlock, d, n, T = float(eltype(b.η)))
    b.Λ isa AbstractMatrix && size(b.Λ, 1) == d || return nothing
    if _device_leaf(b.Λ) !== nothing && !any(b.improper)
        P = LenticulumCore._proper_factor(b.Λ)            # one factorisation instead of three (Q26)
        P === nothing || return (LenticulumCore._precision_solve(P, b.η), inv(P), nothing)
    end
    all(iszero, b.Λ) && return all(iszero, b.η) ? _block_parts(Mycelium.TrivialBlock(n), d, n, float(promote_type(T, eltype(b.η), eltype(b.Λ)))) : nothing
    b1 = Mycelium.replica(b, 1)
    all(==(b.improper[1]), b.improper) && isproper(b1) || return nothing
    C = LenticulumCore._improper_check(b1, "a block input")      # the factorisation of `belief_mean`
    return (LenticulumCore._precision_solve(C, b.η), belief_cov(b1), nothing)
end
_block_parts(b, d, n, T = Float64) = nothing

# Absent channels give host placeholders (`_block_parts` of a trivial block); on a device they move
# to the factor's storage, so a broadcast never mixes host and device arrays (Q20, found on CUDA).
_parts_on_device(::Nothing, parts) = parts
_parts_on_device(device, parts) = map(parts) do (c, p)
    (c, p === nothing ? nothing : map(x -> x === nothing ? nothing : _on_device(device, x), p))
end

# The channels other than the target, as a tuple known to the compiler.
@generated _other_channels(::Val{names}, ::Val{target}) where {names,target} =
    Tuple(n for n in names if n !== target)

# The non-target channels' parts, `(n, split(input, dim, T))` for each, as a tuple over all the
# channels in which the target's entry is `(target, nothing)`, skipped by `_accumulate` (Q27). A
# comprehension filtered by the run-time `target` was collected into a vector whose element type
# Julia widened at run time (`grow_to!`, static parameters computed at run time): a third of a Gibbs
# sweep. The tuple's length does not depend on `target`, so no call dispatches on it (a tuple over
# `_other_channels(Val(names), Val(target))` would, and JET counted that on typed inputs).
_input_parts(split::F, ::Val{names}, target::Symbol, inputs, dims, T) where {F,names} =
    map(n -> n === target ? (n, nothing) : (n, split(_get(inputs, n), dims[n], T)), names)

# The non-target channels, each as (n, (m, S, N)): a Gaussian part with mean m and covariance S
# (`nothing`: a point), flat along the columns of N (`nothing`: nowhere). A part `nothing` is skipped. Returns Σ Aₙmₙ,
# R = Q + Σ AₙSₙAₙᵀ, and the coefficients AₙNₙ of the flat directions.
function _accumulate(A, Q, parts)
    device = _device_leaf(Q)
    s = _zeros_like(Q, float(eltype(Q)), size(Q, 1))
    R = float.(Q)
    G = ()                      # a tuple, rebound rather than pushed to: Zygote (P4, as P23)
    for (n, p) in parts
        p === nothing && continue           # the target's entry (`_input_parts`)
        m, S, N = p
        An = _on_device(device, A[n])
        s = s .+ An * _on_device(device, m)
        S === nothing || (R = R .+ An * _on_device(device, S) * An')
        N === nothing || (G = (G..., An * _on_device(device, N)))
    end
    return s, R, G
end

# The residual metric with the flat directions integrated out, as a factor T with TᵀT the metric.
# For R = LLᵀ and G the stacked coefficients of the flat directions, a prior N(0, τΣ₀) along them
# gives (R + τGΣ₀Gᵀ)⁻¹ → R⁻¹ − R⁻¹G(GᵀR⁻¹G)⁺GᵀR⁻¹ as τ → ∞, for every Σ₀ ≻ 0: the R⁻¹-orthogonal
# projection that removes range(G). So T = U⊥ᵀL⁻¹, with U⊥ an orthonormal basis of the
# complement of range(L⁻¹G); it has no rows when G has full row rank. The normaliser that
# diverges with τ is the same for every value of the target, and for every outcome of a
# switching factor. Also returns L⁻¹, the scale for `_projected_rank`.
function _residual_metric(R, G, what)
    Li = _triangular_inverse(_chol(R, what))
    isempty(G) && return Li, Li
    W, _ = _range_complement(Li * reduce(hcat, G))
    return W' * Li, Li
end

# An orthonormal basis W of the complement of range(B), and the log pseudo-determinant of BᵀB
# (twice the sum of the logs of B's nonzero singular values). The rank is decided by `_range_svd`.
# Only W Wᵀ is used downstream (the metric TᵀT), so any orthonormal basis will do. Under ForwardDiff
# (B of duals, when coefficients, covariances or a flat input's directions carry a derivative)
# `LenticulumForwardDiffExt` gives the constant-rank derivative (P25). Under Zygote the same
# derivative comes from the tangent Δ = B − stop_gradient(B), zero in value (P4; the SVD is of
# values, `_range_svd` not differentiated): W = W₀ − (B⁺)ᵀΔᵀW₀, d log pdet(BᵀB) = 2 tr(B⁺Δ). With
# floats outside Zygote Δ is exactly zero. A rank change at first order is not detected there.
function _range_complement(B::AbstractMatrix{<:Union{LinearAlgebra.BlasFloat,BigFloat}})
    T = eltype(B)
    # BigFloat's SVD lives in GenericLinearAlgebra; without it the widened signature would surface
    # a bare MethodError from `svd!`, so check first and give the fallback's error with the remedy
    # (LP-094 finding 2).
    if !(T <: LinearAlgebra.BlasFloat) && !hasmethod(LinearAlgebra.svd!, Tuple{Matrix{T}})
        throw(ArgumentError(
            "the flat path's residual metric needs floats, or first-order ForwardDiff duals of floats \
             (P25); it has $T; load GenericLinearAlgebra.jl for BigFloat"))
    end
    F, r = _range_svd(B)
    S, W0 = F.S[1:r], F.U[:, (r + 1):end]
    Δ = LenticulumCore._tangent(B)
    Bp = F.V[:, 1:r] * (F.U[:, 1:r]' ./ S)      # B⁺ at the value
    return W0 .- Bp' * (Δ' * W0), 2 * LenticulumCore._logsum(S) + 2 * sum(Bp' .* Δ)
end
_range_complement(B) = throw(ArgumentError(
    "the flat path's residual metric needs floats, or first-order ForwardDiff duals of floats \
     (P25); it has $(eltype(B))"))
function _range_svd(B)
    F = _host_spectral(B) do X
        G = LinearAlgebra.svd(X; full = true)   # not `F`: that would box the outer `F` (LP-092)
        (G.U, G.S, G.V)
    end
    F = (U = F[1], S = F[2], V = F[3])
    tol = maximum(size(B)) * _eps_eltype(eltype(F.S)) * maximum(F.S; init = zero(eltype(F.S)))
    return F, count(>(tol), F.S)
end

# The rank of the projected coefficient T Aₜ. Rounding in the projection leaves singular values
# of order eps·‖L⁻¹Aₜ‖ in the directions it removed, so those count as zero. A rank has no
# derivative, so it is computed on values (`stop_gradient` strips ForwardDiff duals).
# `LiAt === Ta` (no flat directions, `T === Li`) reuses the one SVD (Q27).
function _projected_rank(Ta, LiAt)
    s = _value_svdvals(Ta)
    isempty(s) && return 0
    scale = LiAt === Ta ? maximum(s) : maximum(_value_svdvals(LiAt))
    # the projection `Li * At` promotes to the wider of the two element types, so its rounding is
    # at that type's eps (GH-17)
    T = promote_type(eltype(s), eltype(LiAt))
    return count(>(maximum(size(LiAt)) * _eps_eltype(T) * scale), s)
end

# Whether Aₜ is not of full column rank, as `_projected_rank(At, At) < size(At, 2)` decides it (Q27):
# with one SVD instead of two, and none when Aₜ has fewer rows than columns. A plain host matrix
# takes `_rank_deficient`'s memo (`gaussian.jl`, I18), whose threshold is the same for it: Aₜ is a
# parameter, the same array on every message of a run. Other element types (duals, whose threshold
# here is at the promoted type's eps) and device arrays are tested every time.
_column_deficient(At) = size(At, 1) < size(At, 2) || _projected_rank(At, At) < size(At, 2)
_column_deficient(At::Matrix{<:Union{Float32,Float64}}) = _rank_deficient(At)

"""
    Mycelium.mean_field_message(f::LinearConstraintFactor, target, polarity, beliefs, ps, st)

The message of a `MeanField()` node: ``\\exp \\mathbb E_q[\\log f]`` as a function of ``x_t``, over the other
channels' current marginals ``q_i``. ``\\log f`` is quadratic, so only their means enter, and the
message is ``\\mathcal N^{-1}(A_t^\\top Q^{-1} \\bar d, A_t^\\top Q^{-1} A_t)`` with ``\\bar d = c - \\sum_{i \\ne t} A_i\\, \\mathbb E_q[x_i]``:
the belief-propagation message with every input replaced by a point mass at its mean. A mixture
marginal enters by its mean. A channel without a marginal yet is integrated out under a flat
prior, as in `factor_message`, and so is an improper marginal along the directions where it is
flat; its mean elsewhere enters as usual.
"""
function Mycelium.mean_field_message(f::LinearConstraintFactor{names}, target::Symbol, polarity, beliefs, ps, st) where {names}
    target in names || throw(ArgumentError(
        "channel :$target is not a channel of this LinearConstraintFactor (has $names)"))
    Q = _covariance_at(f.Q, ps, beliefs)
    parts = _input_parts(_mf_split, Val(names), target, beliefs, f.dims, eltype(Q))
    return _linear_message(_coeffs(f, ps), _offset_at(ps.c, Q), Q, target, parts, st)
end

# A marginal as the mean-field rule reads it: (mean, nothing, N), flat along the columns of N.
_mf_split(b, n, T = Float64) = (zeros(T, n), nothing, Matrix{T}(I, n, n))
_mf_split(b::LenticulumCore.DiracBelief, n, T = Float64) = (_vec(b.value), nothing, nothing)
_mf_split(b::GaussianBelief, n, T = Float64) = ((m, _, N) = _split_moments(b, n, T); (m, nothing, N))
_mf_split(b::LenticulumCore.ExtendedGaussian, n, T = Float64) = ((m, _, N) = _split_moments(b, n, T); (m, nothing, N))
_mf_split(b::LenticulumCore.MixtureBelief{<:Union{GaussianBelief,LenticulumCore.ExtendedGaussian}}, n, T = Float64) =
    all(_has_moments, b.components) ? (belief_mean(moment_match(b)), nothing, nothing) : _mf_split(nothing, n, T)
_has_moments(c::GaussianBelief) = isproper(c)
_has_moments(c::LenticulumCore.ExtendedGaussian) = size(c.D, 2) == 0

# --- The Bethe contribution ------------------------------------------------

"""
    residual_statistics(f::LinearConstraintFactor, msgs, ps) -> (r̄, Cov_r, H)

Mean and covariance of ``r = \\sum_i A_i x_i - c`` under the factor's own belief
``b_c \\propto f_c \\prod_i \\mu_{i\\to c}``, plus that belief's entropy.

Dirac channels are **substituted out** rather than represented: a clamped channel moves its
contribution into the constant, ``c \\mapsto c - A_j v_j``, and drops out of the joint. That
is what keeps the joint precision finite, and it is the n-ary version of the three hand-written
cases in `gaussian.jl`. With every channel clamped the residual is deterministic and the
entropy is zero, which falls out of the same code rather than needing its own branch.

A Gaussian-mixture message is collapsed to its moments first, as `factor_message` collapses it,
so the belief is the one the outgoing messages were computed from (assumed-density filtering),
not the exact mixture belief.
"""
function residual_statistics(f::LinearConstraintFactor, msgs, ps)
    return _linear_residual_statistics(f, msgs, ps, _coeffs(f, ps))
end

function _linear_residual_statistics(f::LinearConstraintFactor{names}, msgs, ps, A) where {names}
    G, c_eff, canon = _reduced_relation(A, ps.c, msgs, f.dims, names)
    return _reduced_residual_statistics(G, c_eff, canon, _covariance_at(f.Q, ps, msgs))
end

# The relation Σᵢ Aᵢxᵢ = c over the channels `names`, its incoming messages substituted where they
# are exact: a point moves into the constant (c ↦ c − Aⱼvⱼ), and an extended Gaussian with hard
# directions is written x = x0 + U s along its other directions (`LenticulumCore._hard_reduction`),
# moving A x0 into the constant and leaving A U as the channel's block. Returns the stacked
# blocks G (over the coordinates left), the constant, and each block's message in canonical form.
# A mixture is collapsed to its moments (gaussian.md, "Mixture inputs").
function _reduced_relation(A, c, msgs, dims, names)
    T = _compute_eltype(float(eltype(c)), A, c, msgs)
    device = _first_device((A, c, msgs))
    c0 = _on_device(device, _at_eltype(T, c))
    # Fold the channel tuple in order, keeping the reduction differentiable (P23).
    c_eff, Gs, canon = foldl(names; init = (c0, (), ())) do (c_shift, G_parts, potentials), n
        b = _collapse(_get(msgs, n))
        An = _on_device(device, _at_eltype(T, getfield(A, n)))
        if b isa LenticulumCore.DiracBelief
            return c_shift .- An * _vec(b.value), G_parts, potentials
        elseif _is_hard(b)
            _check_dim(b, dims[n])
            x0, U, ηs, Λs = LenticulumCore._hard_reduction(b)
            c_next = c_shift .- An * x0
            size(U, 2) == 0 && return c_next, G_parts, potentials
            return c_next, (G_parts..., An * U), (potentials..., (ηs, Λs))
        else
            part = _on_device(device, _canon(b, dims[n], float(promote_type(eltype(An), eltype(c_shift)))))
            return c_shift, (G_parts..., An), (potentials..., part)
        end
    end
    G = isempty(Gs) ? _zeros_like(c_eff, eltype(c_eff), length(c_eff), 0) : reduce(hcat, Gs)
    return G, c_eff, isempty(canon) ? Any[] : collect(canon)
end
_is_hard(b) = false
_is_hard(b::LenticulumCore.ExtendedGaussian) = size(LenticulumCore.hard_directions(b), 2) > 0

# Mean and covariance of the residual G s − c' under the factor belief ∝ N(G s; c', Q) ∏ messages,
# and that belief's entropy (in the reduced coordinates, which are orthonormal, so the entropy is
# relative to Lebesgue measure on the belief's support). With every coordinate substituted the
# residual is deterministic and the entropy zero.
# A flat factor belief (an improper posterior) has no free energy. Decided by the relative
# tolerance `_eig_tol`, as the hard relation decides it: a rank-deficient Λ often comes out with
# an eigenvalue of 1e-16 rather than 0, which `GaussianBelief` and `_chol` took for proper, and its
# entropy was then a finite number made of rounding (review of P5, F1; the switching and frozen
# beliefs, LP-113, LT-H8). On values; Λ may be on a device.
function _check_not_flat(Λ)
    λ = _eigvals(Symmetric(LenticulumCore.stop_gradient((Λ + Λ') / 2)))
    minimum(λ) > LenticulumCore._eig_tol(λ) || throw(ArgumentError(
        "the factor belief is flat in some direction (its precision has the eigenvalue \
         $(minimum(λ)) of $(maximum(λ))): an improper posterior has no free energy"))
    return nothing
end

function _reduced_residual_statistics(G, c_eff, canon, Q)
    m = length(c_eff)
    size(G, 2) == 0 && return (-c_eff, _zeros_like(c_eff, eltype(c_eff), m, m), false)
    Qi = _spd_inv(Q, "Q")
    Λ = G' * Qi * G + _blockdiag(map(last, canon))
    η = G' * (Qi * c_eff) + reduce(vcat, map(first, canon))
    _check_not_flat(Λ)
    bel = GaussianBelief(η, Λ)
    mb, Σ = belief_mean(bel), belief_cov(bel)
    return (G * mb .- c_eff, G * Σ * G', Mycelium.variable_entropy(bel))
end

# n-ary block diagonal. `gaussian.jl`'s `_blockdiag` takes exactly two blocks.
# Built by `cat`, not by writing into a zero matrix: Zygote cannot differentiate the writes (P23),
# and the element type follows the blocks (a dual block under ForwardDiff).
function _blockdiag(blocks::AbstractVector{<:AbstractMatrix})
    isempty(blocks) && return zeros(Bool, 0, 0)
    return _matrix(cat(blocks...; dims = (1, 2)))
end

Mycelium.uses_cavity(::LinearConstraintFactor) = true

"""
    Mycelium.factor_residual_moments(f::LinearConstraintFactor, msgs, ps) -> (mean, cov)

The mean and full covariance of the residual under the factor's belief, from
[`residual_statistics`](@ref). Mixture messages are collapsed to their moments first. Used by
Mycelium's `SampleBuffer`.
"""
function Mycelium.factor_residual_moments(f::LinearConstraintFactor, msgs, ps)
    r̄, C, _ = residual_statistics(f, map(_collapse, msgs), ps)
    return r̄, C
end

"""
    Mycelium.local_free_energy(f::LinearConstraintFactor, msgs, ps, st)

``F_c = U_c - H(b_c)``, graded as `(fit, complexity, negentropy)` — the same decomposition
as [`GaussianFactor`](@ref), computed from [`residual_statistics`](@ref).
"""
function Mycelium.local_free_energy(f::LinearConstraintFactor, msgs, ps, st)
    r̄, Cr, H = residual_statistics(f, msgs, ps)
    Q = _covariance_at(f.Q, ps, msgs)
    Qi = _spd_inv(Q, "Q")
    fit = (r̄' * (Qi * r̄) + _trace(Qi * Cr)) / 2
    complexity = _gaussian_log_normaliser(Q, "Q")
    return LenticulumCore.GradedEnergy((fit = fit, complexity = complexity, negentropy = _negentropy(H))), st
end

"""
    Mycelium.factor_belief(f::LinearConstraintFactor, msgs, ps, st) -> FrozenGaussianBelief
    Mycelium.belief_free_energy(f::LinearConstraintFactor, b, ps, st)

The factor belief, and the local free energy at a fixed one, with ``r = \\sum_i A_i x_i - c``
averaged under `b`; it agrees with `local_free_energy` at the belief it was evaluated at. Its
parameter derivative is the graph gradient's (LP-020). See [`FrozenGaussianBelief`](@ref).
"""
Mycelium.factor_belief(f::LinearConstraintFactor, msgs, ps, st) =
    _affine_gaussian_belief(_coeffs(f, ps), -ps.c, _spd_inv(_covariance_at(f.Q, ps, msgs), "Q"), msgs, f.dims)
function Mycelium.belief_free_energy(f::LinearConstraintFactor, b::FrozenGaussianBelief, ps, st)
    r̄, Cr = _frozen_residual(_coeffs(f, ps), -ps.c, b)
    Q = _covariance_at(f.Q, ps, r̄, Cr, b.H)
    Qi = _symmetric_inv(Q)                                   # not inv(::Cholesky): Zygote has no rule
    fit = (r̄' * (Qi * r̄) + _trace(Qi * Cr)) / 2
    complexity = _gaussian_log_normaliser(Q, "Q")
    return LenticulumCore.GradedEnergy((fit = fit, complexity = complexity, negentropy = _negentropy(b.H))), st
end

# Tied replicas with one noise covariance, from message blocks (a plate).
function Mycelium.factor_beliefs(fs::AbstractVector{<:LinearConstraintFactor}, msgs::NamedTuple, ps, st)
    f = first(fs)
    _same_relations(fs) ||
        return invoke(Mycelium.factor_beliefs, Tuple{AbstractVector,NamedTuple,Any,Any}, fs, msgs, ps, st)
    return _affine_gaussian_beliefs(_coeffs(fs[1], ps), -ps.c, _spd_inv(_covariance_at(f.Q, ps, map(_block_numbers, msgs)), "Q"), msgs, f.dims, length(fs))
end
function Mycelium.belief_free_energies(fs::AbstractVector{<:LinearConstraintFactor}, b::FrozenGaussianBeliefs, ps, st)
    f = first(fs)
    _check_same_relations(fs)              # the beliefs came from `factor_beliefs` of one relation (LT-M10)
    R, Cr = _frozen_residuals(_coeffs(fs[1], ps), -ps.c, b)
    Q = _covariance_at(f.Q, ps, R, Cr, b.H)
    Qi = _symmetric_inv(Q)                                   # not inv(::Cholesky): Zygote has no rule
    complexity = _gaussian_log_normaliser(Q, "Q")
    fit = _column_fits(R, Qi, Cr)
    return [LenticulumCore.GradedEnergy((fit = fi, complexity = complexity, negentropy = _negentropy(b.H))) for fi in LenticulumCore._host_values(fit)], st
end
function Mycelium.local_free_energies(fs::AbstractVector{<:LinearConstraintFactor}, msgs::NamedTuple, ps, st)
    b = Mycelium.factor_beliefs(fs, msgs, ps, st)
    b isa FrozenGaussianBeliefs ||
        return invoke(Mycelium.local_free_energies, Tuple{AbstractVector,NamedTuple,Any,Any}, fs, msgs, ps, st)
    return Mycelium.belief_free_energies(fs, b, ps, st)
end

# --- The mean-field node's average energy (Riegler et al. 2013, eq. 17) --------------------

# The product of the marginals as a frozen belief with no entropy. A mean-field node's term is
# the factor free energy at it with the entropy left out. Point marginals are substituted, as in
# `_affine_gaussian_belief`; a mixture is collapsed to its moments, which is exact here because
# the energy is quadratic in each channel. `K` columns of the mean for a switching factor.
# Built from the marginals alone, so it is held fixed under differentiation (the ChainRulesCore
# extension marks it non-differentiable).
function _product_belief(names, dims, marginals; K = nothing, q = nothing)
    points = Pair{Symbol,AbstractVector}[]
    free = Symbol[]
    means = AbstractVector[]
    covs = AbstractMatrix[]
    for n in names
        b = _collapse(_get(marginals, n))
        if b isa LenticulumCore.DiracBelief
            push!(points, n => _vec(b.value))
        elseif (b isa GaussianBelief && isproper(b)) ||
               (b isa LenticulumCore.ExtendedGaussian && isempty(LenticulumCore.flat_directions(b)))
            # An extended Gaussian flat nowhere (hard directions only, I28) has a mean and a
            # covariance singular along its hard directions, which is all this quadratic energy
            # reads: the residual's covariance A Σ Aᵀ, no inverse of Σ.
            LenticulumCore.dimension(b) == dims[n] || throw(DimensionMismatch(
                "the marginal on :$n has dimension $(LenticulumCore.dimension(b)), the channel $(dims[n])"))
            push!(free, n)
            push!(means, LenticulumCore.belief_mean(b))
            push!(covs, _matrix(LenticulumCore.belief_cov(b)))
        else
            throw(ArgumentError(
                "a MeanField() node's energy needs a point, a proper Gaussian or an extended Gaussian \
                 flat nowhere as the marginal on :$n, got $(nameof(typeof(b))); run inference until \
                 every variable has one"))
        end
    end
    cols = K === nothing ? 1 : K
    m = isempty(free) ? zeros(Bool, 0) : reduce(vcat, means)
    M = K === nothing ? m : repeat(m, 1, cols)
    Σ = isempty(free) ? zeros(Bool, 0, 0) : _blockdiag(covs)
    return FrozenGaussianBelief(points, free, isempty(free) && K !== nothing ? zeros(Bool, 0, cols) : M, Σ, false, q)
end

# A mean-field node contributes an average energy and no entropy of its own.
_without_entropy(F) = LenticulumCore.GradedEnergy(
    (fit = F[:fit], complexity = F[:complexity], negentropy = zero(F[:fit])))

"""
    Mycelium.mean_field_energy(f::LinearConstraintFactor, marginals, ps, st)

The average energy of a `MeanField()` node, ``\\mathbb E_{\\prod_i q_i}[-\\log f]`` with
``r = \\sum_i A_i x_i - c`` under independent marginals: `fit` is
``\\tfrac12(\\bar r^\\top Q^{-1}\\bar r + \\operatorname{tr}(Q^{-1}\\sum_i A_i \\Sigma_i A_i^\\top))``,
`complexity` the normaliser, and `negentropy` zero, since the variables' entropies are counted
at the variables. Marginals must be points, proper Gaussians or extended Gaussians without flat
directions (hard directions have variance zero; I28), mixtures by their moments, which is exact
for this quadratic energy.
"""
function Mycelium.mean_field_energy(f::LinearConstraintFactor{names}, marginals, ps, st) where {names}
    b = _product_belief(names, f.dims, marginals)
    F, st = Mycelium.belief_free_energy(f, b, ps, st)
    return _without_entropy(F), st
end

function LenticulumCore.free_energy(f::LinearConstraintFactor{names}, π, y::NamedTuple, ps, st) where {names}
    missing_chans = setdiff(names, keys(y))
    msgs = length(missing_chans) == 1 ? merge(NamedTuple{(only(missing_chans),)}((π,)), y) : y
    return Mycelium.local_free_energy(f, msgs, ps, st)
end

function LenticulumCore.entropy(f::LinearConstraintFactor, π, y::NamedTuple, ps, st)
    F, st = LenticulumCore.free_energy(f, π, y, ps, st)
    return LenticulumCore.GradedEnergy((fit = false, complexity = false, negentropy = _negentropy(F[:negentropy]))), st
end

Adapt.@adapt_structure LinearConstraintFactor
Adapt.@adapt_structure LinearConstraintModel
