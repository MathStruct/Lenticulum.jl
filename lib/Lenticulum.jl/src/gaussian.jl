# ---------------------------------------------------------------------------
# The linear-Gaussian factor:  p(y | x) = N(y; Ax + b, Q)
#
# The workhorse conditional — Kalman filters, linear regression, factor analysis and GP
# regression are all built from it — and the first factor in this project that implements the
# WHOLE statistical-game interface with nothing stubbed:
#
#   * a real open model (the kernel),
#   * an EXACT Bayesian inversion (conjugacy),
#   * a genuine vector energy and entropy,
#   * bidirectional polarity (it is a relation, not a function),
#   * learnable parameters (A, b), with opt-in noise covariance.
#
# Its purpose is to be a test oracle: everything it computes has a closed form, so the
# framework's claims can be checked against arithmetic rather than against itself.
#
# See `gaussian.md` and `Scalar and Multivariate Energy.md`.
# ---------------------------------------------------------------------------

"""
    GaussianFactor(nin => nout; noise = 0.1, learn_noise = false,
                   noise_prior = nothing, eigenvalue_floor = 1e-6,
                   channels = (:x, :y), init_weight, init_bias)

The linear-Gaussian conditional ``p(y \\mid x) = \\mathcal{N}(y;\\ Ax + b,\\ Q)``.

`noise` is the initial covariance `Q`: a matrix, a vector of variances, or a scalar
variance. By default it is fixed and parameters are `(A, b)`. With `learn_noise=true`
(or `:full`), `ps.noise` stores a precision Cholesky's `log_diagonal` and packed strict
`lower` entries; `:diagonal` stores only `log_precision`, one per dimension, and `:isotropic` a single one for
all dimensions. The initial covariance must have that form. Use [`noise_covariance`](@ref) to read the current value.

Train noise with `free_energy` / `local_free_energy`, which include the Gaussian
normaliser. The residual `energy` and its quadratic `scalar_energy` omit it: minimising
those alone inflates noise without bound. An optional [`WishartPrecisionPrior`](@ref)
(full) or [`LogNormalVariancePrior`](@ref) (diagonal) adds its negative log density to
free energy. Otherwise covariance eigenvalues are clipped at `eigenvalue_floor`.
The hard floor is continuous with a kink; its derivative is zero in saturated directions.
See `noise.md` and `gaussian.md` for density coordinates and prior multiplicity.

Parameters are produced by `initialparameters` exactly as a Lux layer's are:
the factor is a *description*, `ps` is an *inhabitant*.

**Bidirectional**: both `(x observed, y unobserved)` and `(x unobserved, y observed)` are
supported, and each is exact. That is what makes it a relation rather than a function, and it
is the smallest non-trivial witness that `assemble` — the operation with no Lux counterpart —
does real work.
"""
struct GaussianFactor{Q<:AbstractMatrix,W,B,N} <: LenticulumCore.AbstractLenticulumFactor
    nin::Int
    nout::Int
    in_channel::Symbol
    out_channel::Symbol
    Q::Q
    init_weight::W
    init_bias::B
    noise_learning::N
end

# Preserve the fixed-noise constructor used by nonlinear Gaussian local models.
GaussianFactor(nin::Int, nout::Int, input::Symbol, output::Symbol, Q::AbstractMatrix, iw, ib) =
    GaussianFactor(nin, nout, input, output, Q, iw, ib, nothing)

function GaussianFactor(
    dims::Pair{Int,Int};
    noise = 0.1,
    learn_noise = false,
    noise_prior = nothing,
    eigenvalue_floor = one(float(eltype(noise))) / 1000000,
    channels::Tuple{Symbol,Symbol} = (:x, :y),
    init_weight = (rng, o, i) -> randn(rng, o, i) ./ sqrt(i),
    init_bias = (rng, o) -> zeros(o),
)
    nin, nout = dims
    Q = _as_cov(noise, nout)
    size(Q) == (nout, nout) || throw(DimensionMismatch("noise must have size ($nout, $nout)"))
    # symmetric up to rounding: a product such as B Q Bᵀ is not exactly symmetric
    LenticulumCore._nearly_symmetric(Q) || throw(ArgumentError("noise covariance must be symmetric"))
    Q = _matrix(LenticulumCore._symmetric_part(Q))
    LenticulumCore._precision_isproper(Q) || throw(ArgumentError("noise covariance Q must be positive definite"))
    learning = _noise_learning(Q, learn_noise, noise_prior, eigenvalue_floor)
    return GaussianFactor(nin, nout, channels[1], channels[2], Q, init_weight, init_bias, learning)
end

_as_cov(q::AbstractMatrix, n) = _matrix(float.(q))
_as_cov(q::AbstractVector, n) = _matrix(Diagonal(float.(q)))
_as_cov(q::Real, n) = Matrix(float(q) * I, n, n)

function _covariance_at(Q, inputs::Vararg{Any,N}) where {N}   # N forces specialisation (LP-092)
    T = _compute_eltype(float(eltype(Q)), inputs...)
    # A constant covariance must stay constant for a Hessian of an offset.
    # Tagging it with nested duals would send a static flat subspace through
    # the first-order-only moving-subspace rule.
    LenticulumCore._has_nested_duals(T) && return Q
    return _on_device(_first_device(inputs), _at_eltype(T, Q))
end
_gaussian_covariance(f, ps, inputs...) = _covariance_at(noise_covariance(f, ps), ps, inputs...)

function LuxCore.initialparameters(rng::AbstractRNG, f::GaussianFactor)
    base = (A = f.init_weight(rng, f.nout, f.nin), b = f.init_bias(rng, f.nout))
    return merge(base, _noise_parameters(f.noise_learning, f.Q))
end
LuxCore.initialstates(::AbstractRNG, ::GaussianFactor) = NamedTuple()
LuxCore.parameterlength(f::GaussianFactor) = f.nout * f.nin + f.nout + _noise_parameterlength(f.noise_learning, f.nout)

LenticulumCore.channels(f::GaussianFactor) = (
    LenticulumCore.Channel(f.in_channel, f.nin),
    LenticulumCore.Channel(f.out_channel, f.nout),
)
# The third polarity, x `Latent()` and y the target, is the forward message with no input on x:
# x integrated out under a flat prior, which still fixes y off range(A) (P3; gaussian.md, "No input
# on x"). Its mirror (y latent, x the target) is not supported: that message is always
# `TrivialBelief()`, which Mycelium sends for an unsupported polarity anyway.
function LenticulumCore.supported_polarities(f::GaussianFactor)
    O, U, L = LenticulumCore.Observed(), LenticulumCore.Unobserved(), LenticulumCore.Latent()
    ks = (f.in_channel, f.out_channel)
    return (LenticulumCore.Polarity(NamedTuple{ks}((O, U))),
            LenticulumCore.Polarity(NamedTuple{ks}((U, O))),
            LenticulumCore.Polarity(NamedTuple{ks}((L, U))))
end
function LenticulumCore.supports_polarity(f::GaussianFactor, p::LenticulumCore.Polarity)
    keys(p) == (f.in_channel, f.out_channel) || return false
    pi_, po = p[f.in_channel], p[f.out_channel]
    return (pi_ isa LenticulumCore.Observed && po isa LenticulumCore.Unobserved) ||
           (pi_ isa LenticulumCore.Unobserved && po isa LenticulumCore.Observed) ||
           (pi_ isa LenticulumCore.Latent && po isa LenticulumCore.Unobserved)
end
LenticulumCore.islearnable(::GaussianFactor) = true

"""
    energyspace(f::GaussianFactor)

``E_c = \\mathbb{R}^3``, graded as `(fit, complexity, negentropy)`:

| summand | is | role |
|---|---|---|
| `fit` | ``\\mathbb{E}_{b_c}[\\tfrac12 r^\\top Q^{-1} r]`` | how badly the residual misses |
| `complexity` | ``\\tfrac12\\log\\det(2\\pi Q)`` | the log-normaliser; penalises variance inflation |
| `negentropy` | ``-H(b_c)`` | the entropy term of the free energy |

The grading is not decoration: it is the fit/complexity/entropy decomposition every Gaussian
model has, made visible for free by ``E_G = \\bigoplus_f E_f``. Summing it recovers the exact
free energy, so the scalarisation is `IdentityScalarisation` on each summand and is therefore
**linear** — hence composition is *strict*, per `Scalar and Multivariate Energy.md` §5.

This is the space of the **free energy**. The pointwise `energy`
is the residual, in its own space: see `pointwise_energyspace` below.

The alternative grading — keep the residual ``r`` as a vector with
`SquaredNorm(Q⁻¹)` — is **lax**, and by exactly ``\\tfrac12\\operatorname{tr}(Q^{-1}\\operatorname{Cov}(r))``.
[`residual_statistics`](@ref) exposes both sides of that identity; see `gaussian.md` §2.
"""
LenticulumCore.energyspace(::GaussianFactor) = LenticulumCore.GradedEnergySpace((
    fit = LenticulumCore.ScalarEnergySpace(),
    complexity = LenticulumCore.ScalarEnergySpace(),
    negentropy = LenticulumCore.ScalarEnergySpace(),
))
LenticulumCore.scalarisation(::GaussianFactor) = LenticulumCore.GradedScalarisation((
    fit = LenticulumCore.IdentityScalarisation(),
    complexity = LenticulumCore.IdentityScalarisation(),
    negentropy = LenticulumCore.IdentityScalarisation(),
))

"""
    residual(f, x, y, ps) -> Vector

``r = y - Ax - b``: the **pointwise vector energy** of
`Scalar and Multivariate Energy.md`, in the residual space where the observation noise lives
(`Algebraic versus Geometric Distance.md` §"what the energy space is").

`Q⁻¹` is the noise precision, hence the natural scalarisation's metric — derived, not chosen.
"""
function residual(f::GaussianFactor, x, y, ps)
    device = _first_device((ps, x, y, f.Q))
    A, b, xv, yv = _on_device(device, (ps.A, ps.b, x, y))
    return yv .- A * xv .- b
end

LenticulumCore.energy(f::GaussianFactor, x, a, y, ps, st) = (residual(f, x, y, ps), st)

"""
    pointwise_energyspace(f::GaussianFactor), pointwise_scalarisation(f::GaussianFactor)

The pointwise energy is the residual ``r \\in \\mathbb{R}^{n_{out}}``, signed, scalarised by
`SquaredNorm(Q⁻¹)`: ``\\tfrac12 r^\\top Q^{-1} r``, zero at a perfect fit. Its expectation under
the factor belief is the `fit` summand of the free energy (the graded
`energyspace` above); the `complexity`
``\\tfrac12\\log\\det(2\\pi Q)`` is the normaliser it leaves out, a constant while `Q` is fixed.
The residual is the same in both polarities, so neither depends on one.
"""
LenticulumCore.pointwise_energyspace(f::GaussianFactor) = LenticulumCore.EuclideanEnergySpace(f.nout)
LenticulumCore.pointwise_scalarisation(f::GaussianFactor) =
    f.noise_learning === nothing ? LenticulumCore.SquaredNorm(_symmetric_inv(f.Q); check = false) :
    LearnedPrecisionNorm()

# --- The open model and its exact inversion --------------------------------

"""
    LinearGaussianModel(factor, polarity)

The open model ``c : X \\nrightarrow Y`` of AutoBayes Definition 1, in the direction the
polarity selects. Pure (``\\llbracket c \\rrbracket \\cong 1``): a linear-Gaussian conditional
hides nothing.
"""
struct LinearGaussianModel{P,F<:GaussianFactor} <: LenticulumCore.AbstractOpenModel
    factor::F
    polarity::P
end
LenticulumCore.ispure(::LinearGaussianModel) = true
LenticulumCore.latentspace(::LinearGaussianModel) = nothing

LenticulumCore.assemble(f::GaussianFactor, p::LenticulumCore.Polarity, ps, st) =
    (LenticulumCore.BayesianLens(LinearGaussianModel(f, p), LenticulumCore.ExactInversion()), st)

"""
    LenticulumCore.invert(lens, π, inputs, ps, st) -> (belief, st)

The **exact** Bayesian inversion ``c^\\dagger_\\pi(y)`` of AutoBayes Definition 10 — the
posterior, *including* the prior.

> [!warning] This is not the belief-propagation message
> ``c^\\dagger_\\pi(y)`` is the posterior; a BP message is the **likelihood**, with the prior
> divided out. If a factor sent the posterior, a variable of degree ``d`` would count the prior
> ``d`` times. In canonical form the two differ by one subtraction, and
> [`Mycelium.factor_message`](@ref) returns the likelihood while this returns the posterior.
>
> The relation between them is exactly `combine(π, message) == posterior`, which is asserted in
> the test suite. On a chain (every variable of degree 2) the distinction is invisible, which is
> why it does not appear in the paper. See `gaussian.md` §4.
"""
function LenticulumCore.likelihood_message(
    lens::LenticulumCore.BayesianLens{<:LinearGaussianModel,LenticulumCore.ExactInversion},
    π, inputs, ps, st,
)
    f = lens.model.factor
    target = only(LenticulumCore.unobserved_channels(lens.model.polarity))
    return _message(f, target, inputs, ps, st)
end

function LenticulumCore.invert(
    lens::LenticulumCore.BayesianLens{<:LinearGaussianModel,LenticulumCore.ExactInversion},
    π, inputs, ps, st,
)
    msg, st = LenticulumCore.likelihood_message(lens, π, inputs, ps, st)
    return Mycelium.combine(π, msg), st
end

# --- Messages (BP semantics: likelihoods, not posteriors) ------------------

"""
    Mycelium.factor_message(f::GaussianFactor, target, polarity, inputs, prior, ps, st)

The factor → variable message: the **likelihood** contribution, in canonical form.

Forward (``x`` observed, target ``y``), for an incoming ``\\mathcal{N}(m, S)`` on ``x``:

```math
\\mu_{c\\to y} = \\mathcal{N}\\bigl(Am + b,\\ ASA^\\top + Q\\bigr)
```

Backward (``y`` observed, target ``x``), for an incoming ``\\mathcal{N}(m_y, S_y)`` on ``y``,
writing ``R = Q + S_y``:

```math
\\mu_{c\\to x} = \\mathcal{N}^{-1}\\bigl(A^\\top R^{-1}(m_y - b),\\ A^\\top R^{-1}A\\bigr)
```

Note the backward message is generally **improper** — ``A^\\top R^{-1} A`` is rank-deficient
whenever `A` is not full column rank, because a likelihood constrains only the directions the
model can see. It is then an [`ExtendedGaussian`](@ref), flat along ``\\operatorname{null}(A)``
(a declared-improper `GaussianBelief` under ForwardDiff); otherwise a `GaussianBelief`.

The `prior` argument is *deliberately unused*: including it would double-count. See
[`LenticulumCore.invert`](@ref) above.
"""
Mycelium.factor_message(f::GaussianFactor, target::Symbol, polarity, inputs, prior, ps, st) =
    _message(f, target, inputs, ps, st)

function _message(f::GaussianFactor, target::Symbol, inputs, ps, st)
    device = _first_device((ps, inputs, f.Q))
    A, b = _on_device(device, (ps.A, ps.b))
    if target === f.out_channel
        src = _get(inputs, f.in_channel)
        _partly_flat(src) && return _flat_message(f, target, f.in_channel, f.nin, src, ps, st)
        m, S = _moments(src, f.nin)
        m === nothing && return _no_input_forward(f, src, ps, st)
        m, S = _on_device(device, (m, S))
        Σ = A * S * A' + _gaussian_covariance(f, ps, src)
        _graded(src) && _unresolved(Σ) &&
            return _flat_message(f, target, f.in_channel, f.nin, LenticulumCore.extended(src), ps, st)
        Λ = _spd_inv(Σ, "ASAᵀ + Q")
        return (GaussianBelief(Λ * (A * m .+ b), Λ), st)
    elseif target === f.in_channel
        src = _get(inputs, f.out_channel)
        _partly_flat(src) && return _flat_message(f, target, f.out_channel, f.nout, src, ps, st)
        m, S = _moments(src, f.nout)
        m === nothing && return (LenticulumCore.TrivialBelief(), st)
        m, S = _on_device(device, (m, S))
        R = _gaussian_covariance(f, ps, src) + S
        Ri = _spd_inv(R, "Q + Sᵧ")
        return (_likelihood_message(A' * (Ri * (m .- b)), A' * Ri * A, _rank_deficient(A)), st)
    end
    throw(ArgumentError("channel :$target is not a channel of this GaussianFactor"))
end

# The backward precision AᵀR⁻¹A has the rank of A. When that is below the input dimension the
# message is a likelihood that is flat in some directions, and it is returned as such (an extended
# Gaussian, `_likelihood_message`), decided by this rank test and not by rounding: left to
# rounding, a Cholesky factorisation of such a precision sometimes succeeds, and the next factor
# then computes with a covariance of order 1/eps (wrong marginals on a tree, without an error).
# One SVD, with the threshold of `_projected_rank` (constraint.jl); that function computes the
# singular values twice, which made this test half the cost of a backward message.
_rank_deficient(A) = _rank_deficient_svd(A)

# The test depends on `A` alone, and `A` is the same array on every sweep of an inference, so the
# answer is kept per array (I18; gaussian.md, "What the checks cost"). An entry is found by `objectid` and used
# only if its weak reference still points to this very array and its copy still equals it, so an
# id reused after a collection, or a change in place, recomputes. The weak reference does not
# keep a parameter alive; the memo is emptied when it reaches `_RANK_MEMO_MAX` entries. Only for
# CPU `Float32` and `Float64` matrices: dual numbers and device arrays are tested every time.
const _RANK_MEMO = Dict{UInt,Tuple{WeakRef,Union{Matrix{Float32},Matrix{Float64}},Bool}}()
const _RANK_MEMO_LOCK = ReentrantLock()
const _RANK_MEMO_MAX = 4096
function _rank_deficient(A::Matrix{T}) where {T<:Union{Float32,Float64}}
    id = objectid(A)
    hit = @lock _RANK_MEMO_LOCK get(_RANK_MEMO, id, nothing)
    hit !== nothing && hit[1].value === A && isequal(hit[2], A) && return hit[3]
    r = _rank_deficient_svd(A)
    @lock _RANK_MEMO_LOCK begin
        length(_RANK_MEMO) >= _RANK_MEMO_MAX && empty!(_RANK_MEMO)
        _RANK_MEMO[id] = (WeakRef(A), copy(A), r)
    end
    return r
end

function _rank_deficient_svd(A)
    size(A, 1) < size(A, 2) && return true
    s = _value_svdvals(A)
    isempty(s) && return false
    return count(>(maximum(size(A)) * _eps_eltype(eltype(s)) * _entry(s, 1)), s) < size(A, 2)
end

# The singular spectrum of a row or column has just its Euclidean norm.
# This covers scalar rank checks with generic arithmetic. Larger decompositions
# still use LinearAlgebra's SVD.
# The values decide a rank on the host, so they stay there (Q26).
_host_svdvals(::Nothing, V) = LinearAlgebra.svdvals(V)
_host_svdvals(_, V) = LinearAlgebra.svdvals(LenticulumCore._host_values(_matrix(V)))
function _value_svdvals(A)
    V = LenticulumCore.stop_gradient(A)
    return !(eltype(V) <: LinearAlgebra.BlasFloat) && min(size(V)...) == 1 ?
        [LinearAlgebra.norm(V)] : _host_svdvals(_device_leaf(V), V)
end

function _scalar_or_eigen(S)
    T = eltype(S)
    if !(T <: LinearAlgebra.BlasFloat) && size(S) == (1, 1)
        return (values = [S[1, 1]], vectors = fill(one(T), 1, 1))
    end
    return _eigen(S)
end

# eps of a decomposition's element type: a Float32 map has Float32 rounding, so its singular
# values are only trustworthy to eps(Float32) (GH-17); duals and anything else keep Float64.
_eps_eltype(::Type{T}) where {T<:AbstractFloat} = eps(T)
_eps_eltype(::Type) = eps(Float64)

# An input that is informative in some directions and flat in others: a declared-improper or
# singular Gaussian. (Zero precision is "no input", handled by the callers.)
_partly_flat(b) = false
_partly_flat(b::GaussianBelief) = !all(iszero, b.Λ) && !isproper(b)
# An extended Gaussian with any flat direction takes the flat path, also when it is flat
# everywhere: with nin < nout the exact forward message still fixes y off range(A) (gaussian.md,
# "Extended Gaussian inputs"). Inputs with no information of other forms reach the same path
# through `_no_input_forward` (P3).
_partly_flat(b::LenticulumCore.ExtendedGaussian) = size(b.D, 2) > 0

# A proper input whose precisions are further apart than the rank tolerance (a sensor of noise 1e-6 beside a prior, in Float32;
# `Mycelium._graded_conjoin`). Where the relation adds little noise, the covariance of the message holds the large variance
# beside the small one in the same entries and loses the small one. The weak direction is then taken for flat, its extended form.
_graded(b) = false
_graded(b::GaussianBelief) = eltype(b.Λ) <: AbstractFloat && eltype(b.η) <: AbstractFloat && _graded_precision(b.Λ)
function _graded_precision(Λ)
    d = LinearAlgebra.diag(Λ)
    isempty(d) && return false
    return minimum(d) < 16 * length(d) * eps(float(eltype(d))) * maximum(d)
end
_unresolved(R) = (λ = _eigvals(Symmetric(LenticulumCore.stop_gradient((R + R') / 2))); minimum(λ) <= LenticulumCore._eig_tol(λ))

# The message for a partly flat input, through the relation −A x + y = b + ε and the
# flat-direction limit of the constraint factors (`constraint.md` §4.1): the flat directions are
# integrated out under a prior that widens without bound.
#
# The relation is written with the fixed channel names `:i` and `:o` rather than the factor's own
# (`_gaussian_blocks`): the factor's names are values, not type parameters, so a NamedTuple keyed
# by them is built at run time and `_linear_message` was dispatched dynamically (T3, found by JET).
function _flat_message(f::GaussianFactor, target, other, dim, src, ps, st)
    Q = _gaussian_covariance(f, ps, src)
    A = (i = -ps.A, o = _eye(ps.A, eltype(ps.A), f.nout))
    t, s = target === f.out_channel ? (:o, :i) : (:i, :o)
    m, S, N = _split_moments(src, dim, eltype(Q))
    return _flat_parts_message(A, _offset_at(ps.b, Q), Q, t, s, m, S, N, st)
end
# `N` is a small union (flat directions or none), which a call splits statically and a tuple
# holding it would not
_flat_parts_message(A, c, Q, t, s, m, S, N, st) = _linear_message(A, c, Q, t, ((s, (m, S, N)),), st)

# The forward message when x carries no information (no message, `TrivialBelief()`, zero
# precision, an everywhere-flat input): x is integrated out under a flat prior, so y is flat along
# range(A) and still fixed off it, up to the noise (P3; gaussian.md, "No input on x"). The flat path
# computes that; it gives `TrivialBelief()` when A has full row rank. A square A of full rank is
# answered without it, by the memoised rank test. The backward message with no input on y is
# `TrivialBelief()` exactly (A's columns are all reachable), so it keeps the shortcut.
function _no_input_forward(f::GaussianFactor, src, ps, st)
    A = ps.A
    size(A, 1) == size(A, 2) && !_rank_deficient(A) && return (LenticulumCore.TrivialBelief(), st)
    return _flat_message(f, f.out_channel, f.in_channel, f.nin, src, ps, st)
end

_get(inputs, k) = haskey(inputs, k) ? getfield(inputs, k) : nothing

# A likelihood message in canonical form. When the rank test says it is flat in some directions it
# is returned as an `ExtendedGaussian`, flat along null(Λ) (gaussian.md, "Improper messages as
# extended Gaussians"); otherwise as a `GaussianBelief`. With dual numbers (ForwardDiff) it stays
# a declared-improper `GaussianBelief`: the extended form needs an eigendecomposition, which has
# no method for them. Both element types are tested: differentiating by `b`, `c` or an input's
# mean makes only η dual, and the extended form of that threw (P1, `test/forms_crossing.jl`).
_likelihood_message(η, Λ, improper::Bool) = improper && eltype(Λ) <: AbstractFloat && eltype(η) <: AbstractFloat ?
    LenticulumCore.extended(GaussianBelief(η, Λ, true)) : GaussianBelief(η, Λ, improper)

# Functional schedule AD avoids the mutating inverse-of-Cholesky implementation.
# Ordinary message passing retains its established arithmetic.
function MyceliumLearning._gradient_message(ad, f::GaussianFactor, target::Symbol, pol, inputs, prior, ps, st)
    forward = target === f.out_channel
    src = _get(inputs, forward ? f.in_channel : f.out_channel)
    _partly_flat(src) && return _message(f, target, inputs, ps, st)
    (forward || target === f.in_channel) || throw(ArgumentError("unknown Gaussian target :$target"))
    m, S = _moments(src, forward ? f.nin : f.nout)
    if m === nothing
        return forward ? _no_input_forward(f, src, ps, st) : (LenticulumCore.TrivialBelief(), st)
    end
    Q = _covariance_at(noise_covariance(f, ps), m, S, ps)
    A, b, m, S = _on_device(_device_leaf(Q), (ps.A, ps.b, m, S))
    if forward
        Λ = _symmetric_inv(A*S*A' + Q)
        return GaussianBelief(Λ*(A*m + b), Λ), st
    end
    Ri = _symmetric_inv(Q + S)
    return GaussianBelief(A'*(Ri*(m - b)), A'*Ri*A, _rank_deficient(A)), st
end

# (mean, covariance) of an incoming message; `nothing` means "carries no information".
function _moments(b::LenticulumCore.DiracBelief, n)
    x = _vec(b.value)
    return x, _zeros_like(x, eltype(x), n, n)
end
_moments(::LenticulumCore.TrivialBelief, n) = (nothing, nothing)
_moments(::Nothing, n) = (nothing, nothing)
function _moments(b::GaussianBelief, n)
    all(iszero, b.Λ) && return (nothing, nothing)
    return LenticulumCore._mean_cov(b)
end
# A Gaussian mixture is collapsed to its total mean and covariance (`moment_match`, the projection
# step of assumed-density filtering). The message is then exact for the collapsed input, not for
# the mixture: an approximation, documented in `gaussian.md` §"Mixture inputs".
# A mixture whose every component carries no information (zero precision, flat everywhere) is no
# input, whatever its weights; `moment_match` refuses such components (LP-048 F1).
_moments(b::LenticulumCore.MixtureBelief{<:GaussianBelief}, n) =
    all(c -> all(iszero, c.Λ), b.components) ? (nothing, nothing) : _moments(moment_match(b), n)
_moments(b::LenticulumCore.MixtureBelief{<:LenticulumCore.ExtendedGaussian}, n) =
    all(c -> (_check_dim(c, n); size(c.D, 2) == n), b.components) ? (nothing, nothing) : _moments(moment_match(b), n)
# An extended Gaussian without flat directions is its moments (Σ singular along its hard
# directions, which the noise of every relation factor covers); everywhere flat it carries no
# information. Partly flat ones go through `_split_moments` (callers test `_partly_flat` first).
function _moments(b::LenticulumCore.ExtendedGaussian, n)
    _check_dim(b, n)
    k = size(b.D, 2)
    k == 0 && return (b.μ, b.Σ)
    k == n && return (nothing, nothing)
    throw(ArgumentError("an extended Gaussian with flat directions has no moments; this path \
        needs a proper input or the flat-direction path of the relation factors"))
end
_check_dim(b::LenticulumCore.ExtendedGaussian, n) = length(b.μ) == n ||
    throw(DimensionMismatch("an extended Gaussian of dimension $(length(b.μ)) on a channel of dimension $n"))

# An input as a Gaussian part and a flat part, for the relation factors (`constraint.md` §4.1):
# (mean, covariance, N), the input flat along the columns of N (`nothing`: nowhere).
_split_moments(b, n, T = Float64) = (r = _moments(b, n); r[1] === nothing ? _flat_part(n, T) : (r[1], r[2], nothing))
_flat_part(n, T = Float64) = (zeros(T, n), zeros(T, n, n), Matrix{T}(I, n, n))
function _split_moments(b::LenticulumCore.ExtendedGaussian, n, T = eltype(b.μ))
    _check_dim(b, n)
    return (b.μ, b.Σ, size(b.D, 2) == 0 ? nothing : b.D)
end
function _split_moments(b::GaussianBelief, n, T = float(promote_type(eltype(b.η), eltype(b.Λ))))
    all(iszero, b.Λ) && return _flat_part(n, float(promote_type(T, eltype(b.η), eltype(b.Λ))))
    if isproper(b)
        μ, Σ = LenticulumCore._mean_cov(b)
        return (μ, Σ, nothing)
    end
    return _improper_split(b)
end

# The proper part of an improper input lives on range(Λ): mean Λ⁺η, covariance Λ⁺. Along null(Λ)
# the input is flat, the limit of a prior that widens there. This is the input as an extended
# Gaussian (`LenticulumCore.extended`, with its tolerances and refusals: Λ positive semidefinite
# to rounding, η in range(Λ)); N is an orthonormal basis of its flat directions.
#
# Under ForwardDiff the precision of a flagged input often carries no derivative: a derivative by
# `b`, `c` or an observation moves only η (`_likelihood_message`). The split then needs only Λ's
# values, so it is taken on them and the duals pass through the mean Λ⁺η; null(Λ) and Λ⁺ do not
# move (P21). A Λ whose partials are nonzero moves its flat directions, and the split refuses it:
# its derivative would need the derivative of an eigenbasis through every SVD of the flat path.
function _improper_split(b::GaussianBelief)
    eltype(b.Λ) <: AbstractFloat && eltype(b.η) <: AbstractFloat || return _improper_split_dual(b)
    e = LenticulumCore.extended(b)
    size(e.D, 2) == 0 && return (belief_mean(GaussianBelief(b.η, b.Λ)), belief_cov(GaussianBelief(b.η, b.Λ)), nothing)
    return (e.μ, e.Σ, e.D)
end
function _improper_split_dual(b::GaussianBelief)
    Λv = LenticulumCore.stop_gradient(b.Λ)
    # stop_gradient strips every dual layer (LP-113 LC-H2), so nested duals are refused by name
    (eltype(Λv) <: AbstractFloat && !LenticulumCore._has_nested_duals(eltype(b.Λ))) || throw(ArgumentError(
        "a flat input's precision has a flat-path message for floats and first-order ForwardDiff \
         duals of floats (P25); it has $(eltype(b.Λ))"))
    μ, Σ, N = Λv === b.Λ || all(iszero, b.Λ .- Λv) ? LenticulumCore._flat_split(b.η, Λv) :
              _moving_flat_split(b.η, b.Λ)
    return (μ, Σ, size(N, 2) == 0 ? nothing : N)
end

# The split of an input whose precision carries a derivative: its flat directions move. Under
# ForwardDiff `LenticulumForwardDiffExt` gives the constant-rank derivative (P25); a derivative
# that changes the number of flat directions, and nested duals, are refused there.
_moving_flat_split(η, Λ) = throw(ArgumentError(
    "a flat input whose precision carries a derivative (its flat directions move) has a \
     flat-path message only under first-order ForwardDiff of floats (P25)"))
_vec(v::AbstractVector) = float.(v)
_vec(v::Real) = [float(v)]

# --- The Bethe contribution ------------------------------------------------

"""
    residual_statistics(f, msgs, ps) -> (r̄, Cov_r)

The mean and covariance of the residual ``r = y - Ax - b`` under the factor's own belief
``b_c \\propto f_c \\prod_i \\mu_{i\\to c}``.

These are what make the **two energies** comparable on this factor:

```math
\\underbrace{\\mathbb{E}\\bigl[\\tfrac12 r^\\top Q^{-1} r\\bigr]}_{\\text{scalar (exact)}}
\\;-\\;
\\underbrace{\\tfrac12 \\bar r^\\top Q^{-1}\\bar r}_{\\text{multivariate (lax)}}
\\;=\\;
\\tfrac12\\operatorname{tr}\\bigl(Q^{-1}\\operatorname{Cov}(r)\\bigr)
```

which is precisely the Jensen gap ``\\tfrac12\\operatorname{tr}\\operatorname{Cov}`` of
`Scalar and Multivariate Energy.md` §5, here in closed form on a real model. Asserted in the
test suite.
"""
function residual_statistics(f::GaussianFactor, msgs, ps)
    Q = _gaussian_covariance(f, ps, msgs)
    device = _device_leaf(Q)
    A, b = _on_device(device, (ps.A, ps.b))
    mx = _get(msgs, f.in_channel)
    my = _get(msgs, f.out_channel)
    xd, yd = mx isa LenticulumCore.DiracBelief, my isa LenticulumCore.DiracBelief
    if xd && yd
        r = _on_device(device, _vec(my.value)) .- A * _on_device(device, _vec(mx.value)) .- b
        return r, _zeros_like(r, eltype(r), f.nout, f.nout), false
    elseif yd
        ηx, Λx = _on_device(device, _canon(mx, f.nin, float(promote_type(eltype(A), eltype(b), eltype(Q)))))
        y0 = _on_device(device, _vec(my.value))
        Λ = A' * _symmetric_solve(Q, A) + Λx
        η = A' * _symmetric_solve(Q, y0 .- b) + ηx
        m, Σ, H = _posterior_statistics(f.noise_learning, η, Λ)
        return (y0 .- A * m .- b), A * Σ * A', H
    elseif xd
        ηy, Λy = _on_device(device, _canon(my, f.nout, float(promote_type(eltype(A), eltype(b), eltype(Q)))))
        x0 = _on_device(device, _vec(mx.value))
        ŷ = A * x0 .+ b
        Λ = _symmetric_inv(Q) + Λy
        η = _symmetric_solve(Q, ŷ) + ηy
        m, Σ, H = _posterior_statistics(f.noise_learning, η, Λ)
        return (m .- ŷ), Σ, H
    else
        ηx, Λx = _on_device(device, _canon(mx, f.nin, float(promote_type(eltype(A), eltype(b), eltype(Q)))))
        ηy, Λy = _on_device(device, _canon(my, f.nout, float(promote_type(eltype(A), eltype(b), eltype(Q)))))
        return _eliminated_statistics(f.noise_learning, -A, I, I, b, _symmetric_inv(Q), ηx, Λx, ηy, Λy)
    end
end

# Mean and covariance of the residual r = Gx + My − c, and the entropy of the belief ∝ N(r; 0, Q) exp(ηxᵀx − xᵀΛx x/2 + ηyᵀy −
# yᵀΛy y/2), with y eliminated first; `Mi` is M⁻¹. The joint precision holds 1/q beside Λx, which is then rounded at the size
# of eps/q: with q = 1e-6 in Float32 by 0.06, and the evidence of a chain was off by as much per step. Here 1/q is never
# added to Λx (`gaussian.md`, "The free energy with small noise"):
#     P = MᵀQ⁻¹M + Λy,   K = P⁻¹ΛyM⁻¹,   R = Q⁻¹MK = (Q + MΛy⁻¹Mᵀ)⁻¹,   S = Λx + GᵀRG,   det Λ = det P · det S.
# R is a product, not the difference Q⁻¹ − Q⁻¹MP⁻¹MᵀQ⁻¹.
function _eliminated_statistics(learning, G, M, Mi, c, Qi, ηx, Λx, ηy, Λy; check = nothing)
    _, Pi, Hy = _posterior_statistics(learning, ηy, M' * Qi * M + Λy)
    K = Pi * (Λy * Mi)
    R = Qi * (M * K)
    Rs = (R + R') / 2
    S = Λx + G' * Rs * G
    check === nothing || check(S)
    m, Σ, Hx = _posterior_statistics(learning, ηx + G' * (Rs * c - Qi * (M * (Pi * ηy))), S)
    J = M * (K * G)
    return M * (Pi * (ηy - Λy * (Mi * (c - G * m)))), M * Pi * M' + J * Σ * J', Hx + Hy
end

# Negating a Bool produces an Int; keep the exact zero used for a point entropy.
_negentropy(H) = H === false ? false : -H

_canon(b::GaussianBelief, n, T = Float64) = (b.η, b.Λ)
_canon(::LenticulumCore.TrivialBelief, n, T = Float64) = (zeros(T, n), zeros(T, n, n))
_canon(::Nothing, n, T = Float64) = (zeros(T, n), zeros(T, n, n))
# Flat directions are zero precision (an improper Gaussian); hard ones have no canonical form,
# and `GaussianBelief(::ExtendedGaussian)` refuses them (the entropy row of the Feature Backlog).
_canon(b::LenticulumCore.ExtendedGaussian, n, T = Float64) = (_check_dim(b, n); _canon(GaussianBelief(b), n))
# A mixture has no canonical form, and the belief of a `GaussianPrior` or a `GaussianFactor` that hears
# one is a mixture, whose entropy has no closed form (LP-130). The relations that do take one collapse
# it before they come here, as their messages do.
_canon(::LenticulumCore.MixtureBelief, n, T = Float64) = throw(ArgumentError(
    "the free energy of a GaussianPrior or a GaussianFactor does not take a mixture message: the factor's belief \
     is then a mixture, whose entropy has no closed form. Join the factor and the switching factors that send \
     the mixture in one cluster node (`cluster`), whose free energy enumerates the outcomes"))

function _blockdiag(A1, A2)
    n1, n2 = size(A1, 1), size(A2, 1)
    T = promote_type(eltype(A1), eltype(A2))
    return vcat(hcat(A1, _zeros_like(A1, T, n1, n2)),hcat(_zeros_like(A2, T, n2, n1),A2))
end

# Retain fixed-noise arithmetic, while avoiding inverse-of-Cholesky mutation in AD.
function _posterior_statistics(::Nothing, η, Λ)
    bel = GaussianBelief(η, Λ)
    return belief_mean(bel), belief_cov(bel), Mycelium.variable_entropy(bel)
end
function _posterior_statistics(::NoiseLearning, η, Λ)
    C = _chol(Λ, "factor posterior precision")
    Σ = _dense_inv(_matrix(Λ))
    return C \ η, Σ, (length(η) * (1 + LenticulumCore._log2π(eltype(Λ))) - _symmetric_logdet(_matrix(Λ))) / 2
end

Mycelium.uses_cavity(::GaussianFactor) = true

"""
    Mycelium.local_free_energy(f::GaussianFactor, msgs, ps, st)

The factor's Bethe contribution ``F_c = U_c - H(b_c)``, as a graded energy
`(fit, complexity, negentropy)`, where

```math
b_c(x,y) \\;\\propto\\; \\mathcal{N}(y;\\,Ax+b,\\,Q)\\ \\mu_{x\\to c}(x)\\ \\mu_{y\\to c}(y)
```

Note `msgs` are the **incoming messages** ``\\mu_{i\\to c}``, not the variable marginals. That
is what the Bethe formula asks for, and getting it wrong is the bug recorded in
`free_energy.md` §7.
"""
function Mycelium.local_free_energy(f::GaussianFactor, msgs, ps, st)
    any(_is_hard, values(msgs)) && return _hard_input_free_energy(f, msgs, ps), st
    r̄, Cr, H = residual_statistics(f, msgs, ps)
    Q = _covariance_at(f.Q, ps, msgs)
    Qi, logdetQ = _noise_metrics(f.noise_learning, Q, ps)
    return _graded_free_energy(f, r̄, Cr, H, Qi, logdetQ), st
end

# A message with hard directions (from a `HardConstraintFactor`): the relation −Ax + y = b + ε
# with those directions substituted out (`_reduced_relation`, constraint.jl), the entropy relative
# to the support of the factor belief (gaussian.md, "Free energy with hard inputs").
function _hard_input_free_energy(f::GaussianFactor, msgs, ps)
    f.noise_learning === nothing || throw(ArgumentError(
        "a GaussianFactor with a learned noise does not take hard messages in its free energy"))
    names = (f.in_channel, f.out_channel)
    blocks = NamedTuple{names}((-ps.A, _eye(ps.A, eltype(ps.A), f.nout)))
    G, c, canon = _reduced_relation(blocks, ps.b, msgs, NamedTuple{names}((f.nin, f.nout)), names)
    Q = _covariance_at(f.Q, ps, msgs)
    r̄, Cr, H = _reduced_residual_statistics(G, c, canon, Q)
    return _graded_free_energy(f, r̄, Cr, H, _spd_inv(Q, "Q"), nothing)
end

# Factor the original covariance to avoid overflow or underflow from scaling it.
_gaussian_log_normaliser(Q, name) =
    (size(Q, 1) * LenticulumCore._log2π(eltype(Q)) + logdet(_chol(Q, name))) / 2

# (fit, complexity, negentropy) from the residual's mean and covariance under the factor
# belief and that belief's entropy; shared with the exposed-parameter rules (`exposure.jl`).
function _graded_free_energy(f::GaussianFactor, r̄, Cr, H, Qi, logdetQ)
    fit = (r̄' * (Qi * r̄) + _trace(Qi * Cr)) / 2
    Q = _covariance_at(f.Q, fit, H, Qi)
    complexity = f.noise_learning === nothing ? _gaussian_log_normaliser(Q, "Q") :
        (f.nout * LenticulumCore._log2π(typeof(logdetQ)) + logdetQ) / 2 + _noise_penalty(f.noise_learning.prior, Qi, logdetQ)
    return LenticulumCore.GradedEnergy((fit = fit, complexity = complexity, negentropy = _negentropy(H)))
end

function _game_messages(f, π, y)
    by = y isa NamedTuple ? _get(y, f.out_channel) :
         y isa LenticulumCore.AbstractBelief ? y :
         y === nothing ? nothing : LenticulumCore.DiracBelief(y)
    return NamedTuple{(f.in_channel, f.out_channel)}((π, by))
end

function LenticulumCore.free_energy(f::GaussianFactor, π, y, ps, st)
    return Mycelium.local_free_energy(f, _game_messages(f, π, y), ps, st)
end

function LenticulumCore.entropy(f::GaussianFactor, π, y, ps, st)
    F, st = LenticulumCore.free_energy(f, π, y, ps, st)
    return LenticulumCore.GradedEnergy((fit = false, complexity = false, negentropy = _negentropy(F[:negentropy]))), st
end

# =========================================================================== #
# A Gaussian prior — AutoBayes Remark 24, exactly
# =========================================================================== #

"""
    GaussianPrior(channel, μ, Σ; learn_noise = false, noise_prior = nothing, eigenvalue_floor = 1e-6)

The prior factor ``\\pi : 1 \\multimap X`` of AutoBayes Remark 24: emits
``\\mathcal{N}(\\mu,\\Sigma)`` and charges energy ``-\\log p_\\pi(x)``. Its game-level entropy is
the entropy of the factor belief after pooling with incoming information (zero for a point
observation).

Without it the composite free energy is an **open** free energy, missing the
``-\\log p_\\pi(x)`` term. With it, ``F^{c\\pi}(\\ast, y) = \\mathrm{VFE}(c,c')(\\pi,y)``, and
when the inversion is exact that equals ``-\\log p_{c_*\\pi}(y)`` on the nose. That identity
is the project's main correctness test.

The mean `μ` stays fixed. Covariance learning is opt-in with the same `learn_noise`,
`noise_prior` and `eigenvalue_floor` options as [`GaussianFactor`](@ref). As a prior of weights that are a variable of the graph, a learned
covariance is chosen by the evidence: `:isotropic` learns one regularisation strength, `:diagonal` one per weight
(`m_steps.md`, "Hyperparameters by the evidence"). Its existing
pointwise energy is the normalised negative log-density, including the normaliser for
both fixed and learned covariance. A noise hyperprior is charged only in free energy. Both fixed and learned covariances must
match the mean's dimension, with `DimensionMismatch` on a shape mismatch.
"""
struct GaussianPrior{V<:AbstractVector,M<:AbstractMatrix,N} <: LenticulumCore.AbstractLenticulumFactor
    channel::Symbol
    μ::V
    Σ::M
    noise_learning::N
end
function GaussianPrior(channel::Symbol, μ::AbstractVector, Σ::AbstractMatrix;
                       learn_noise = false, noise_prior = nothing, eigenvalue_floor = one(float(eltype(Σ))) / 1000000)
    size(Σ) == (length(μ), length(μ)) || throw(DimensionMismatch("prior covariance size"))
    if learn_noise === false
        noise_prior === nothing || throw(ArgumentError("noise_prior requires learn_noise"))
        return GaussianPrior(channel, μ, Σ, nothing)
    end
    Q = _as_cov(Σ, length(μ))
    issymmetric(Q) && (_device_leaf(Q) === nothing ? isposdef(Symmetric(Q)) : LenticulumCore._precision_isproper(Q)) ||
        throw(ArgumentError("Σ must be symmetric positive definite"))
    return GaussianPrior(channel, float.(μ), Q, _noise_learning(Q, learn_noise, noise_prior, eigenvalue_floor))
end
GaussianPrior(channel::Symbol, μ::Real, σ²::Real; kwargs...) =
    GaussianPrior(channel, [float(μ)], fill(float(σ²), 1, 1); kwargs...)

LenticulumCore.channels(f::GaussianPrior) = (LenticulumCore.Channel(f.channel, length(f.μ)),)
LenticulumCore.supported_polarities(f::GaussianPrior) =
    (LenticulumCore.Polarity(NamedTuple{(f.channel,)}((LenticulumCore.Unobserved(),))),)
LenticulumCore.supports_polarity(f::GaussianPrior, p::LenticulumCore.Polarity) =
    keys(p) == (f.channel,) && p[f.channel] isa LenticulumCore.Unobserved
LenticulumCore.islearnable(f::GaussianPrior) = f.noise_learning !== nothing
LenticulumCore.energyspace(::GaussianPrior) = LenticulumCore.energyspace(GaussianFactor(1 => 1))
LenticulumCore.scalarisation(::GaussianPrior) = LenticulumCore.GradedScalarisation((
    fit = LenticulumCore.IdentityScalarisation(),
    complexity = LenticulumCore.IdentityScalarisation(),
    negentropy = LenticulumCore.IdentityScalarisation(),
))

LuxCore.initialparameters(::AbstractRNG, f::GaussianPrior) = _noise_parameters(f.noise_learning, f.Σ)
LuxCore.parameterlength(f::GaussianPrior) = _noise_parameterlength(f.noise_learning, length(f.μ))

# The source factor's pointwise energy includes its normalizer, in the same grading as F.
function LenticulumCore.energy(f::GaussianPrior, x, a, y, ps, st)
    # a stored mean that carries a derivative enters the working type (LP-094 finding 4b)
    Q = _covariance_at(f.Σ, ps, y, _derivative_carrier(f.μ))
    device = _device_leaf(Q)
    d = _on_device(device, _vec(y)) .- _on_device(device, _at_eltype(eltype(Q), f.μ))
    if f.noise_learning === nothing
        C = _chol(Q, "Σ")
        fit = (d' * (C \ d)) / 2
        complexity = (length(d) * LenticulumCore._log2π(eltype(Q)) + logdet(C)) / 2
    else
        P, logdetQ = _noise_metrics(f.noise_learning, Q, ps)   # Q: LP-091 finding 2
        fit = (device === nothing ? d' * P * d : d' * (P * d)) / 2
        complexity = (length(d) * LenticulumCore._log2π(typeof(logdetQ)) + logdetQ) / 2
    end
    return LenticulumCore.GradedEnergy((fit = fit, complexity = complexity, negentropy = false)), st
end

struct GaussianPriorModel{F<:GaussianPrior} <: LenticulumCore.AbstractOpenModel
    factor::F
end
LenticulumCore.ispure(::GaussianPriorModel) = true
LenticulumCore.latentspace(::GaussianPriorModel) = nothing
LenticulumCore.assemble(f::GaussianPrior, p::LenticulumCore.Polarity, ps, st) =
    (LenticulumCore.BayesianLens(GaussianPriorModel(f), LenticulumCore.ExactInversion()), st)

function LenticulumCore.likelihood_message(
    lens::LenticulumCore.BayesianLens{<:GaussianPriorModel,LenticulumCore.ExactInversion},
    π, inputs, ps, st,
)
    f = lens.model.factor
    Σ = noise_covariance(f, ps)
    return (Gaussian(_prior_mean(f, Σ), Σ), st)
end

function LenticulumCore.invert(
    lens::LenticulumCore.BayesianLens{<:GaussianPriorModel,LenticulumCore.ExactInversion},
    π, inputs, ps, st,
)
    msg, st = LenticulumCore.likelihood_message(lens, π, inputs, ps, st)
    return (Mycelium.combine(π, msg), st)
end

# The stored mean in the working type: with a learned covariance that is the parameters' type
# (LP-091 finding 1); with a fixed one there is no numeric input, and the stored types stay.
_prior_mean(f::GaussianPrior, Σ) = f.noise_learning === nothing ? f.μ : _at_eltype(eltype(Σ), f.μ)

function Mycelium.factor_message(f::GaussianPrior, ::Symbol, _, _, prior, ps, st)
    Σ = _on_device(_first_device((prior, ps)), noise_covariance(f, ps))
    return (Gaussian(_prior_mean(f, Σ), Σ), st)
end

# Tied replicas (a plate): one conversion to canonical form when they share mean and covariance,
# the same message for every replica (beliefs are not mutated in place, so it is shared).
function Mycelium.factor_messages(fs::AbstractVector{<:GaussianPrior}, target::Symbol, polarity,
                                  inputs::AbstractVector, priors::AbstractVector, ps, st)
    f = first(fs)
    Σ = noise_covariance(f, ps)
    all(h -> h === f || (isequal(h.μ, f.μ) && isequal(noise_covariance(h, ps), Σ)), fs) ||
        return Any[first(Mycelium.factor_message(h, target, polarity, nothing, nothing, ps, st)) for h in fs], st
    b = Gaussian(_prior_mean(f, Σ), Σ)
    return Any[b for _ in fs], st
end
# On blocks: the shared message as one block with a shared precision.
function Mycelium.factor_messages(fs::AbstractVector{<:GaussianPrior}, target::Symbol, polarity,
                                  inputs::NamedTuple, priors::AbstractVector, ps, st)
    f, n = first(fs), length(fs)
    Σ = noise_covariance(f, ps)
    all(h -> h === f || (isequal(h.μ, f.μ) && isequal(noise_covariance(h, ps), Σ)), fs) ||
        return Mycelium.belief_block([first(Mycelium.factor_message(h, target, polarity, nothing, nothing, ps, st)) for h in fs]), st
    b = Gaussian(_prior_mean(f, Σ), Σ)
    η = similar(b.η, length(b.η), n)
    η .= b.η
    return Mycelium.GaussianBlock(η, b.Λ, fill(b.improper, n)), st
end
function MyceliumLearning._gradient_message(ad, f::GaussianPrior, ::Symbol, _, _, _, ps, st)
    Σ=noise_covariance(f,ps)
    P=_symmetric_inv(Σ)
    return GaussianBelief(P*_prior_mean(f,Σ),P),st
end

Mycelium.uses_cavity(::GaussianPrior) = true
_prior_precision(Σ) = _spd_inv(Σ, "Σ")

function Mycelium.local_free_energy(f::GaussianPrior, msgs, ps, st)
    incoming = _get(msgs, f.channel)
    # a stored mean that carries a derivative enters the working type (LP-094 finding 4b)
    Q = _covariance_at(f.Σ, ps, incoming, _derivative_carrier(f.μ))
    μ = _on_device(_device_leaf(Q), _at_eltype(eltype(Q), f.μ))
    Λ0, logdetQ = f.noise_learning === nothing ?
        (_prior_precision(Q), zero(eltype(Q))) : _noise_metrics(f.noise_learning, Q, ps)
    complexity = f.noise_learning === nothing ? _gaussian_log_normaliser(Q, "Σ") :
        (length(f.μ) * LenticulumCore._log2π(typeof(logdetQ)) + logdetQ) / 2 + _noise_penalty(f.noise_learning.prior, Λ0, logdetQ)
    if _is_hard(incoming)                          # gaussian.md, "Free energy with hard inputs"
        f.noise_learning === nothing || throw(ArgumentError(
            "a GaussianPrior with a learned covariance does not take hard messages in its free energy"))
        G, c, canon = _reduced_relation(NamedTuple{(f.channel,)}((_eye(Q, eltype(Q), length(f.μ)),)),
                                        μ, msgs, NamedTuple{(f.channel,)}((length(f.μ),)), (f.channel,))
        r̄, Cr, H = _reduced_residual_statistics(G, c, canon, Q)
        fit = (r̄' * (Λ0 * r̄) + _trace(Λ0 * Cr)) / 2
        return LenticulumCore.GradedEnergy((fit = fit, complexity = complexity, negentropy = _negentropy(H))), st
    end
    if incoming isa LenticulumCore.DiracBelief
        d = _on_device(_device_leaf(Q), _vec(incoming.value)) .- μ
        fit = (d' * (Λ0 * d)) / 2
        return LenticulumCore.GradedEnergy((fit = fit, complexity = complexity, negentropy = false)), st
    end
    ηi, Λi = _on_device(_device_leaf(Q), _canon(incoming, length(f.μ), float(promote_type(eltype(f.μ), eltype(Λ0)))))
    m, Σb, H = _posterior_statistics(f.noise_learning, Λ0 * μ + ηi, Λ0 + Λi)
    d = m .- μ
    fit = (d' * (Λ0 * d) + _trace(Λ0 * Σb)) / 2
    return LenticulumCore.GradedEnergy((fit = fit, complexity = complexity, negentropy = _negentropy(H))), st
end

function LenticulumCore.free_energy(f::GaussianPrior, π, y, ps, st)
    by = y isa NamedTuple ? _get(y, f.channel) :
         y isa LenticulumCore.AbstractBelief ? y :
         y === nothing ? π : LenticulumCore.DiracBelief(y)
    return Mycelium.local_free_energy(f, NamedTuple{(f.channel,)}((by,)), ps, st)
end

function LenticulumCore.entropy(f::GaussianPrior, π, y, ps, st)
    F, st = LenticulumCore.free_energy(f, π, y, ps, st)
    return LenticulumCore.GradedEnergy((fit = false, complexity = false, negentropy = _negentropy(F[:negentropy]))), st
end

"""
    noise_covariance(f::Union{GaussianFactor,GaussianPrior}, ps)

Current covariance reconstructed from opt-in precision parameters (including the
eigenvalue floor when no noise prior is supplied). Fixed-noise factors return their
original covariance. The initial covariance on the struct is never updated.
"""
noise_covariance(f::GaussianFactor, ps) = f.noise_learning === nothing ? f.Q :
    _symmetric_inv(first(_noise_metrics(f.noise_learning, _covariance_at(f.Q, ps), ps)))
noise_covariance(f::GaussianPrior, ps) = f.noise_learning === nothing ? f.Σ :
    _symmetric_inv(first(_noise_metrics(f.noise_learning, _covariance_at(f.Σ, ps), ps)))

# --- The factor belief, held fixed for the parameter gradient (LP-020) ------------------

"""
    FrozenGaussianBelief

A Gaussian-family factor's own belief ``b_c``, evaluated once and then held fixed while the
parameters move: the point channels by value, the others as one joint Gaussian (mean `m`,
covariance `Σ`, in the order of `free`) with entropy `H`. For the switching factor `m` has one
column per outcome and `q` holds the outcome posterior; otherwise `q` is `nothing`.

Returned by `Mycelium.factor_belief` and read by `Mycelium.belief_free_energy`, whose parameter
derivative at a fixed `b` is the envelope gradient of the Bethe free energy.
"""
struct FrozenGaussianBelief{P,M,S,H,Q}
    points::P
    free::Vector{Symbol}
    m::M
    Σ::S
    H::H
    q::Q
end

# The belief of a factor whose residual is affine, r = Σ_i R_i x_i + r0, with weight W:
# b ∝ exp(-½ rᵀ W r) ∏ μ_i. Point channels move into r0. `r0` may have K columns (one per
# outcome of a switching factor), giving K means and one shared covariance.
#
# A message with hard directions (an extended Gaussian from a `HardConstraintFactor`, P2) is
# substituted as in `_reduced_relation`: x = x0 + U s, with U orthonormal along its other
# directions. The belief is solved in s, its entropy taken there (relative to Lebesgue measure on
# its support, as `local_free_energy` takes it), and its mean and covariance lifted back to x
# (x0 + U m_s, U Σ_s Uᵀ, singular along the hard directions), so that `_frozen_residual` reads it
# unchanged. A channel hard in every direction is held as the point x0.
function _affine_gaussian_belief(blocks, r0, W, msgs, dims; q = nothing)
    device = _first_device((msgs, r0, W, blocks))
    blocks, r0, W = _on_device(device, (blocks, r0, W))
    points = Pair{Symbol,AbstractVector}[]
    free = Symbol[]
    Gs, canon, lifts = Any[], Any[], Any[]
    for n in keys(blocks)
        b = _collapse(_get(msgs, n))
        if b isa LenticulumCore.DiracBelief
            v = _on_device(device, _vec(b.value))
            push!(points, n => v)
            r0 = r0 .+ blocks[n] * v
        elseif _is_hard(b)
            _check_dim(b, dims[n])
            x0, U, ηs, Λs = _on_device(device, LenticulumCore._hard_reduction(b))
            r0 = r0 .+ blocks[n] * x0
            if size(U, 2) == 0
                push!(points, n => copy(x0))
            else
                push!(free, n); push!(Gs, blocks[n] * U); push!(canon, (ηs, Λs)); push!(lifts, (x0, U))
            end
        else
            # a message without information gives host zeros; on the device of the blocks (LP-113,
            # found while probing ML-H10: a device `FrozenGaussianBelief` failed here)
            cn = _canon(b, dims[n], float(promote_type(eltype(blocks[n]), eltype(r0), eltype(W))))
            push!(free, n); push!(Gs, blocks[n]); push!(canon, map(x -> _on_device(device, x), cn)); push!(lifts, nothing)
        end
    end
    isempty(free) && return FrozenGaussianBelief(points, free, _zeros_like(r0, eltype(r0), 0, size(r0, 2)), _zeros_like(r0, eltype(r0), 0, 0), false, q)
    G = reduce(hcat, Gs)
    Λ = G' * W * G + _blockdiag(map(last, canon))
    η = reduce(vcat, map(first, canon)) .- G' * (W * r0)
    _check_not_flat(Λ)
    CΛ = _chol(Λ, "factor belief precision")
    Σ = inv(CΛ)
    H = Mycelium.variable_entropy(GaussianBelief(_zeros_like(Λ, eltype(Λ), size(Λ, 1)), Λ))
    M = CΛ \ η
    all(isnothing, lifts) && return FrozenGaussianBelief(points, free, M, Σ, H, q)
    x0 = reduce(vcat, [l === nothing ? _zeros_like(M, eltype(M), dims[n]) : l[1] for (n, l) in zip(free, lifts)])
    L = _blockdiag([l === nothing ? _eye(M, eltype(M), dims[n]) : _on_device(_device_leaf(M), _matrix(l[2])) for (n, l) in zip(free, lifts)])
    Σx = L * Σ * L'
    return FrozenGaussianBelief(points, free, x0 .+ L * M, (Σx + Σx') / 2, H, q)
end

# Mean (K columns if r0 has them) and covariance of the residual under a frozen belief,
# at the current parameters `blocks` and `r0`.
function _frozen_residual(blocks, r0, b::FrozenGaussianBelief)
    r = r0
    for (n, v) in b.points
        r = r .+ blocks[n] * v
    end
    isempty(b.free) && return r, _zeros_like(r, eltype(r), size(r, 1), size(r, 1))
    G = reduce(hcat, (blocks[n] for n in b.free))
    return r .+ G * b.m, G * b.Σ * G'
end

# --- Batched factor beliefs (a plate, L-ADR-0010) -----------------------------------

"""
    FrozenGaussianBeliefs

The factor beliefs of `n` tied replicas held fixed, as [`FrozenGaussianBelief`](@ref) column for
column: the point channels as `d × n` matrices, the free channels' joint means as the columns
of `M`, and one covariance `Σ` and entropy `H` shared by every replica. Built from message
blocks whose Gaussian inputs share one precision, which is what makes `Σ` shared.
"""
struct FrozenGaussianBeliefs{P,M,S,H<:Real}
    points::P
    free::Vector{Symbol}
    M::M
    Σ::S
    H::H                       # a Real, not Float64: the free energy at blocks is differentiable in ps
end

# `_affine_gaussian_belief` for blocks: every point channel a `PointBlock`, every other channel a
# `GaussianBlock` with a shared precision, a `TrivialBlock` or no message. `nothing` otherwise.
function _affine_gaussian_beliefs(blocks, r0::AbstractVector, W, msgs::NamedTuple, dims, n)
    points = Pair{Symbol,AbstractMatrix}[]
    free = Symbol[]
    R0 = r0 .+ _zeros_like(r0, eltype(r0), length(r0), n)
    for c in keys(blocks)
        b = _get(msgs, c)
        if b isa Mycelium.PointBlock
            push!(points, c => _matrix(b.X))
            R0 = R0 .+ blocks[c] * b.X
        elseif b === nothing || b isa Mycelium.TrivialBlock || (b isa Mycelium.GaussianBlock && b.Λ isa AbstractMatrix)
            push!(free, c)
        else
            return nothing
        end
    end
    isempty(free) && return FrozenGaussianBeliefs(points, free, _zeros_like(R0, eltype(R0), 0, n), _zeros_like(R0, eltype(R0), 0, 0), false)
    G = reduce(hcat, (blocks[c] for c in free))
    canon = map(free) do c
        b = _get(msgs, c)
        b isa Mycelium.GaussianBlock ? (b.η, b.Λ) : (_zeros_like(G, eltype(G), dims[c], n), _zeros_like(G, eltype(G), dims[c], dims[c]))
    end
    Λ = G' * W * G + _blockdiag(map(last, canon))
    η = reduce(vcat, map(first, canon)) .- G' * (W * R0)
    _check_not_flat(Λ)
    CΛ = _chol(Λ, "factor belief precision")
    H = Mycelium.variable_entropy(GaussianBelief(_zeros_like(Λ, eltype(Λ), size(Λ, 1)), Λ))
    return FrozenGaussianBeliefs(points, free, CΛ \ η, inv(CΛ), H)
end

# The residual means (one column per replica) and the shared residual covariance.
function _frozen_residuals(blocks, r0, b::FrozenGaussianBeliefs)
    R = r0 .+ _zeros_like(r0, eltype(r0), length(r0), size(b.M, 2))
    for (c, X) in b.points
        R = R .+ blocks[c] * X
    end
    isempty(b.free) && return R, _zeros_like(R, eltype(R), size(R, 1), size(R, 1))
    G = reduce(hcat, (blocks[c] for c in b.free))
    return R .+ G * b.M, G * b.Σ * G'
end

# ½(rᵢᵀ W rᵢ + tr(W C)) for every column rᵢ of R.
_column_fits(R, W, C) = (vec(sum(R .* (W * R); dims = 1)) .+ _trace(W * C)) ./ 2

_gaussian_blocks(f::GaussianFactor, ps) = NamedTuple{(f.in_channel, f.out_channel)}(
    (-ps.A, _eye(ps.A, eltype(ps.A), f.nout)))
_gaussian_dims(f::GaussianFactor) = NamedTuple{(f.in_channel, f.out_channel)}((f.nin, f.nout))

"""
    Mycelium.factor_belief(f::GaussianFactor, msgs, ps, st) -> FrozenGaussianBelief
    Mycelium.belief_free_energy(f::GaussianFactor, b, ps, st)

The factor belief, and the local free energy at a fixed one: `(fit, complexity, negentropy)` with
the residual ``r = y - Ax - b`` averaged under the frozen `b`, so `fit` and `complexity` move with
the parameters and `negentropy` does not. Agrees with `local_free_energy` at the belief it was
evaluated at. See [`FrozenGaussianBelief`](@ref).
"""
function Mycelium.factor_belief(f::GaussianFactor, msgs, ps, st)
    f.noise_learning === nothing || !any(_is_hard, values(msgs)) || throw(ArgumentError(
        "a GaussianFactor with a learned noise does not take hard messages in its free energy"))
    Qi, _ = _noise_metrics(f.noise_learning, _covariance_at(f.Q, ps, msgs), ps)
    return _affine_gaussian_belief(_gaussian_blocks(f, ps), -ps.b, Qi, msgs, _gaussian_dims(f))
end
function Mycelium.belief_free_energy(f::GaussianFactor, b::FrozenGaussianBelief, ps, st)
    r̄, Cr = _frozen_residual(_gaussian_blocks(f, ps), -ps.b, b)
    Qi, logdetQ = _noise_metrics(f.noise_learning, _covariance_at(f.Q, ps, r̄, Cr, b.H), ps)
    return _graded_free_energy(f, r̄, Cr, b.H, Qi, logdetQ), st
end

# A stored number enters the working type of a call only when it carries a derivative (a dual
# built into the factor); plain stored configuration, float or integer, is converted to the type
# the inputs give (Q4). `nothing` contributes nothing to `_compute_eltype` (LP-094 finding 4).
_derivative_carrier(x) = LenticulumCore.stop_gradient(zero(eltype(x))) isa eltype(x) ? nothing : x

# Identity relation x − μ in the working type of its covariance, promoted with a stored mean that
# carries a derivative (LP-094 findings 1 and 4a: a dual μ keeps its derivative, an integer or
# plain float μ does not widen the call).
function _prior_relation(f::GaussianPrior, Q)
    T = eltype(Q)
    n = length(f.μ)
    S = _derivative_carrier(f.μ) === nothing ? T : promote_type(T, eltype(f.μ))
    return NamedTuple{(f.channel,)}((_eye(Q, S, n),)), -_on_device(_device_leaf(Q), _at_eltype(S, f.μ))
end

"""
    Mycelium.factor_belief(f::GaussianPrior, msgs, ps, st) -> FrozenGaussianBelief
    Mycelium.belief_free_energy(f::GaussianPrior, b, ps, st)

As for [`GaussianFactor`](@ref), with residual ``x - \\mu``; only a learnable noise moves.
"""
function Mycelium.factor_belief(f::GaussianPrior, msgs, ps, st)
    f.noise_learning === nothing || !_is_hard(_get(msgs, f.channel)) || throw(ArgumentError(
        "a GaussianPrior with a learned covariance does not take hard messages in its free energy"))
    Q = _covariance_at(f.Σ, ps, msgs)
    Λ0 = f.noise_learning === nothing ? _prior_precision(Q) : first(_noise_metrics(f.noise_learning, Q, ps))
    Λ0 = _device_leaf(Λ0) === nothing ? Λ0 : _matrix(Λ0)
    n = length(f.μ)
    A, r0 = _prior_relation(f, Q)
    return _affine_gaussian_belief(A, r0, Λ0, msgs, NamedTuple{(f.channel,)}((n,)))
end
# Tied priors with one mean and covariance, from message blocks.
function Mycelium.factor_beliefs(fs::AbstractVector{<:GaussianPrior}, msgs::NamedTuple, ps, st)
    f = first(fs)
    all(h -> h === f || (isequal(h.μ, f.μ) && isequal(h.Σ, f.Σ) && h.channel === f.channel &&
                         isequal(h.noise_learning, f.noise_learning)), fs) ||
        return invoke(Mycelium.factor_beliefs, Tuple{AbstractVector,NamedTuple,Any,Any}, fs, msgs, ps, st)
    Q = _covariance_at(f.Σ, ps, map(_block_numbers, msgs))
    Λ0 = f.noise_learning === nothing ? _prior_precision(Q) : first(_noise_metrics(f.noise_learning, Q, ps))
    Λ0 = _device_leaf(Λ0) === nothing ? Λ0 : _matrix(Λ0)
    n = length(f.μ)
    A, r0 = _prior_relation(f, Q)
    return _affine_gaussian_beliefs(A, r0, Λ0, msgs, NamedTuple{(f.channel,)}((n,)), length(fs))
end
function Mycelium.belief_free_energies(fs::AbstractVector{<:GaussianPrior}, b::FrozenGaussianBeliefs, ps, st)
    f = first(fs)
    n = length(f.μ)
    Q = _covariance_at(f.Σ, ps, b.M, b.Σ, b.H)
    A, r0 = _prior_relation(f, Q)
    R, Cr = _frozen_residuals(A, r0, b)
    Λ0, logdetQ = f.noise_learning === nothing ?
        (_prior_precision(Q), zero(eltype(Q))) : _noise_metrics(f.noise_learning, Q, ps)
    complexity = f.noise_learning === nothing ? _gaussian_log_normaliser(Q, "Σ") :
        (n * LenticulumCore._log2π(typeof(logdetQ)) + logdetQ) / 2 + _noise_penalty(f.noise_learning.prior, Λ0, logdetQ)
    W = _device_leaf(Λ0) === nothing ? Λ0 : _matrix(Λ0)
    fit = _column_fits(R, W, Cr)
    return [LenticulumCore.GradedEnergy((fit = fi, complexity = complexity, negentropy = _negentropy(b.H))) for fi in LenticulumCore._host_values(fit)], st
end
function Mycelium.local_free_energies(fs::AbstractVector{<:GaussianPrior}, msgs::NamedTuple, ps, st)
    b = Mycelium.factor_beliefs(fs, msgs, ps, st)
    b isa FrozenGaussianBeliefs ||
        return invoke(Mycelium.local_free_energies, Tuple{AbstractVector,NamedTuple,Any,Any}, fs, msgs, ps, st)
    return Mycelium.belief_free_energies(fs, b, ps, st)
end

function Mycelium.belief_free_energy(f::GaussianPrior, b::FrozenGaussianBelief, ps, st)
    n = length(f.μ)
    Q = _covariance_at(f.Σ, ps, b.m, b.Σ, b.H)
    A, r0 = _prior_relation(f, Q)
    r̄, Cr = _frozen_residual(A, r0, b)
    Λ0, logdetQ = f.noise_learning === nothing ?
        (_prior_precision(Q), zero(eltype(Q))) : _noise_metrics(f.noise_learning, Q, ps)
    complexity = f.noise_learning === nothing ? _gaussian_log_normaliser(Q, "Σ") :
        (n * LenticulumCore._log2π(typeof(logdetQ)) + logdetQ) / 2 + _noise_penalty(f.noise_learning.prior, Λ0, logdetQ)
    W = _device_leaf(Λ0) === nothing ? Λ0 : _matrix(Λ0)
    fit = (r̄' * (W * r̄) + _trace(W * Cr)) / 2
    return LenticulumCore.GradedEnergy((fit = fit, complexity = complexity, negentropy = _negentropy(b.H))), st
end

Adapt.@adapt_structure GaussianFactor
Adapt.@adapt_structure LinearGaussianModel
Adapt.@adapt_structure GaussianPrior
Adapt.@adapt_structure GaussianPriorModel
Adapt.adapt_structure(to, b::FrozenGaussianBelief) = FrozenGaussianBelief(
    Adapt.adapt(to, b.points), b.free, Adapt.adapt(to, b.m), Adapt.adapt(to, b.Σ), b.H, Adapt.adapt(to, b.q))
Adapt.adapt_structure(to, b::FrozenGaussianBeliefs) = FrozenGaussianBeliefs(
    Adapt.adapt(to, b.points), b.free, Adapt.adapt(to, b.M), Adapt.adapt(to, b.Σ), b.H)
