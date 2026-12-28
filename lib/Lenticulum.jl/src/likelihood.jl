# ---------------------------------------------------------------------------
# A latent Gaussian observed through a non-Gaussian likelihood:  p(y | x) = L(y | Ax + b)
#
# Counts, ordered categories, binary outcomes: y is not Gaussian, and its likelihood is not a
# Gaussian in x, so the message to x is approximated by a Gaussian. Both rules work on the
# cavity (the other messages into x) and on the linear predictor z = Ax + b, which is where the
# likelihood lives:
#
#   Laplace()                  the mode and curvature of cavity × likelihood          (Laplace)
#   ExpectationPropagation()   its mean and covariance, by adaptive Gauss–Hermite      (EP)
#
# and the message is the Gaussian site "approximate posterior ÷ cavity". Forwards, the factor
# pushes a Gaussian belief on x through the likelihood into a CategoricalBelief over a grid of
# outcomes (the predictive distribution).
#
# See `likelihood.md` and `Belief Algebra.md` §4.
# ---------------------------------------------------------------------------

# --- Likelihoods ----------------------------------------------------------------------

"""
    AbstractLikelihood

A likelihood ``L(y \\mid z)`` of an observation `y` (a vector of length [`obsdim`](@ref)) given
a linear predictor `z` (a vector of length [`npredictors`](@ref)). A new likelihood defines

- `npredictors(L)`, `obsdim(L)`;
- `loglikelihood(L, y, z)`;
- optionally `loglikelihood_derivatives(L, y, z) -> (ℓ, ∇ℓ, ∇²ℓ)` in `z` (default: central
  differences of `loglikelihood`);
- for the predictive (the forward message), `outcomes(L)`, the finite list of values of `y`,
  and optionally `outcome_logprobs(L, z)`, their log-probabilities given `z` (default:
  `loglikelihood` at each outcome).

Every factor rule then works for it: see [`LikelihoodFactor`](@ref).
"""
abstract type AbstractLikelihood end

"""
    npredictors(L) -> Int

The length of the linear predictor `z` the likelihood reads.
"""
function npredictors end

"""
    obsdim(L) -> Int

The length of an observation `y`.
"""
function obsdim end

"""
    loglikelihood(L, y, z) -> Real

``\\log L(y \\mid z)``.
"""
function loglikelihood end

"""
    loglikelihood_derivatives(L, y, z) -> (ℓ, g, H)

``\\ell = \\log L(y \\mid z)``, its gradient ``g`` and Hessian ``H`` in `z`. The default uses central
differences of [`loglikelihood`](@ref), including direct second differences for Hessian entries.
With device inputs the default evaluates the stencil on the host and returns the gradient
and Hessian on the working device. The likelihoods here give derivatives in closed form.
"""
function loglikelihood_derivatives(L::AbstractLikelihood, y, z)
    device = _first_device((z, y))
    ℓ, g, H = _likelihood_differences(L, LenticulumCore._host_values(y), LenticulumCore._host_values(z))
    return ℓ, _on_device(device, g), _on_device(device, H)
end

function _likelihood_differences(L, y, z)
    ℓ = loglikelihood(L, y, z)
    primal = LenticulumCore.stop_gradient(z)
    T = typeof(float(LenticulumCore.stop_gradient(zero(eltype(z)))))
    scale = 1 .+ abs.(primal)
    h₁ = cbrt(eps(T)) .* scale
    h₂ = sqrt(sqrt(eps(T))) .* scale
    perturbations(h) = [[i == j ? h[i] : zero(eltype(h)) for j in eachindex(z)] for i in eachindex(z)]
    e₁, e₂ = perturbations(h₁), perturbations(h₂)
    value(x) = loglikelihood(L, y, x)
    g = [(value(z .+ e₁[i]) - value(z .- e₁[i])) / (2h₁[i]) for i in eachindex(z)]
    function second(i, j)
        i > j && return zero(eltype(g))
        ei, ej = e₂[i], e₂[j]
        if i == j
            return ((value(z .+ ei) - ℓ) + (value(z .- ei) - ℓ)) / h₂[i]^2
        end
        upper = value(z .+ ei .+ ej) - value(z .+ ei .- ej)
        lower = value(z .- ei .+ ej) - value(z .- ei .- ej)
        return (upper - lower) / (4h₂[i]*h₂[j])
    end
    H = [second(i, j) for i in eachindex(z), j in eachindex(z)]
    return ℓ, g, _matrix(Symmetric(H))
end

"""
    outcomes(L) -> Vector

The values of `y` the predictive is a distribution over, in order. For count likelihoods the
largest value of each coordinate stands for "that many or more", so the predictive keeps the
whole mass.
"""
function outcomes end

"""
    outcome_logprobs(L, z) -> Vector

``\\log P(y = o \\mid z)`` for each `o` in [`outcomes`](@ref)`(L)`.
"""
outcome_logprobs(L::AbstractLikelihood, z) = [loglikelihood(L, o, z) for o in outcomes(L)]

_logfact(n) = SpecialFunctions.logfactorial(n)
_logfact(n, z) = oftype(z, _logfact(n))
_count(y) = (isinteger(y) && y ≥ 0) ? Int(y) :
    throw(ArgumentError("a count must be a non-negative integer, got $y"))
_mul_count(k::Integer, z::Real) = k == 0 ? zero(float(z)) : k * z

# log P(Y = j) for j = 0 … N-1 and log P(Y ≥ N), Y ~ Poisson(e^z)
function _poisson_upper_tail(λ::T, λ0::T, N) where {T}
    return SpecialFunctions.gamma_inc(oftype(λ0, N), λ0)[1]
end
function _poisson_upper_tail(λ, λ0, N)
    p = SpecialFunctions.gamma_inc(oftype(λ0, N), λ0)[1]
    # For a fixed integer shape, the derivative of the lower regularised
    # gamma function with respect to its argument is the Poisson mass at N−1.
    slope = iszero(λ0) ? oftype(λ0, N == 1) :
        exp((N - 1) * log(λ0) - λ0 - _logfact(N - 1, λ0))
    return p + slope * (λ - λ0)
end

function _poisson_lumped(z, N)
    λ = exp(z)
    lp = [_mul_count(j, z) - λ - _logfact(j, z) for j in 0:(N - 1)]
    tail = 1 - sum(exp, lp; init = false)
    # the upper tail directly when it is small, so it is not lost to cancellation
    λ0 = LenticulumCore.stop_gradient(λ)
    t = tail > oftype(tail, 1e-3) ? log(tail) : log(max(_poisson_upper_tail(λ, λ0, N), oftype(λ, floatmin(typeof(λ0)))))
    return vcat(lp, t)
end

"""
    PoissonLikelihood(k = 1; maxcount = 20)

``k`` independent counts, ``y_j \\sim \\mathrm{Poisson}(e^{z_j})``: the log link, one predictor per
count. Log-concave in `z`, so its Laplace and EP messages always have a positive semidefinite
precision. The predictive is over ``\\{0, \\dots, \\texttt{maxcount}\\}^k``, the top value meaning
"`maxcount` or more".
"""
struct PoissonLikelihood <: AbstractLikelihood
    k::Int
    maxcount::Int
end
function PoissonLikelihood(k::Integer = 1; maxcount::Integer = 20)
    k ≥ 1 || throw(ArgumentError("need at least one count"))
    maxcount ≥ 1 || throw(ArgumentError("maxcount must be at least 1"))
    return PoissonLikelihood(k, maxcount)
end
npredictors(L::PoissonLikelihood) = L.k
obsdim(L::PoissonLikelihood) = L.k
function loglikelihood(L::PoissonLikelihood, y, z)
    return sum(1:L.k) do j
        n, x = _count(_entry(y, j)), _entry(z, j)
        _mul_count(n, x) - exp(x) - _logfact(n, x)
    end
end
# The counts are observed data: they are validated and their log-factorials taken on the
# host (one transfer of y for a device array), then moved to z's array type. `_count`'s
# error message cannot compile into a device kernel (LP-092). `_logfact(n, z)` depends on
# z only through its type, so the CPU values are those of the former `_logfact.(n, z)`.
function loglikelihood_derivatives(L::PoissonLikelihood, y, z)
    λ = exp.(z)
    nh = _count.(_device_leaf(y) === nothing ? y : Array(y))
    lf = _logfact.(nh, zero(eltype(z)))
    dev = _device_leaf(z)
    n = _on_device(dev, nh)
    return sum(_mul_count.(n, z) .- λ .- _on_device(dev, lf)), n .- λ, _matrix(Diagonal(-λ))
end
outcomes(L::PoissonLikelihood) =
    vec([collect(float.(Tuple(c)) .- 1) for c in CartesianIndices(ntuple(_ -> L.maxcount + 1, L.k))])
function outcome_logprobs(L::PoissonLikelihood, z)
    per = [_poisson_lumped(_entry(z, j), L.maxcount) for j in 1:L.k]
    return vec([sum(per[j][c[j]] for j in 1:L.k) for c in CartesianIndices(ntuple(_ -> L.maxcount + 1, L.k))])
end

"""
    BivariatePoissonLikelihood(; maxcount = 20)

Two dependent counts by a common shock: ``y_1 = w_1 + w_3``, ``y_2 = w_2 + w_3`` with
``w_i \\sim \\mathrm{Poisson}(\\lambda_i)`` independent, so ``\\operatorname{Cov}(y_1, y_2) = \\lambda_3``. The predictor is
``z = (\\log\\lambda_1, \\log\\lambda_2, \\log\\lambda_3)``. Derivatives are exact, through the posterior of
the shared part ``w_3`` given ``y``. Not log-concave in general, so a message's precision can be
indefinite. The predictive is over ``\\{0, \\dots, \\texttt{maxcount}\\}^2``, the top value meaning "or
more".
"""
struct BivariatePoissonLikelihood <: AbstractLikelihood
    maxcount::Int
end
function BivariatePoissonLikelihood(; maxcount::Integer = 20)
    maxcount ≥ 1 || throw(ArgumentError("maxcount must be at least 1"))
    return BivariatePoissonLikelihood(maxcount)
end
npredictors(::BivariatePoissonLikelihood) = 3
obsdim(::BivariatePoissonLikelihood) = 2

# log-weights of w₃ = j given y, without the common factor e^{-(λ₁+λ₂+λ₃)}
function _bp_terms(n1, n2, z)
    z1, z2, z3 = _entry(z, 1), _entry(z, 2), _entry(z, 3)
    return [_mul_count(n1 - j, z1) + _mul_count(n2 - j, z2) + _mul_count(j, z3) -
            _logfact(n1 - j, z1) - _logfact(n2 - j, z2) - _logfact(j, z3) for j in 0:min(n1, n2)]
end

_logaddexp(a, b) = (m = max(a, b); _isimpossible(m) ? m : m + log1p(exp(min(a, b) - m)))

function _logsumexp(v)
    m = maximum(v)
    return m + log(sum(x -> exp(x - m), v))
end

loglikelihood(::BivariatePoissonLikelihood, y, z) =
    _logsumexp(_bp_terms(_count(_entry(y, 1)), _count(_entry(y, 2)), z)) - sum(exp, z)
function loglikelihood_derivatives(::BivariatePoissonLikelihood, y, z)
    n1, n2 = _count(_entry(y, 1)), _count(_entry(y, 2))
    t = _bp_terms(n1, n2, z)
    lse = _logsumexp(t)
    p = exp.(t .- lse)                          # posterior of w₃ = 0 … min(y)
    j = 0:min(n1, n2)
    e3 = sum(p .* j)
    v = sum(p .* (j .- e3) .^ 2)
    λ = exp.(z)
    Ew = [n1 - e3, n2 - e3, e3]                 # E[w | y]; ∂ℓ/∂zᵢ = E[wᵢ | y] - λᵢ
    s = [-1, -1, 1]                       # w = (n1, n2, 0) + s·w₃, so Cov(w | y) = v s sᵀ
    return lse - sum(λ), _on_device(_device_leaf(z), Ew) .- λ, _on_device(_device_leaf(z), v .* (s * s')) .- Diagonal(λ)
end
outcomes(L::BivariatePoissonLikelihood) =
    vec([[float(c[1] - 1), float(c[2] - 1)] for c in CartesianIndices((L.maxcount + 1, L.maxcount + 1))])
function outcome_logprobs(L::BivariatePoissonLikelihood, z)
    N = L.maxcount
    P = [exp(loglikelihood(L, (i, j), z)) for i in 0:(N - 1), j in 0:(N - 1)]
    # y₁ ~ Poisson(λ₁ + λ₃): its log-rate without forming e^{z₁} + e^{z₃}, which overflows to
    # Inf (and then NaN) in Float32 at z₁ ≈ 89 (LT-C2, LP-113)
    m1 = exp.(_poisson_lumped(_logaddexp(_entry(z, 1), _entry(z, 3)), N))
    m2 = exp.(_poisson_lumped(_logaddexp(_entry(z, 2), _entry(z, 3)), N))
    Q = _zeros_like(P, eltype(P), N + 1, N + 1)
    Q[1:N, 1:N] .= P
    Q[1:N, N + 1] .= max.(m1[1:N] .- vec(sum(P; dims = 2)), false)   # y₁ = i, y₂ ≥ N
    Q[N + 1, 1:N] .= max.(m2[1:N] .- vec(sum(P; dims = 1)), false)   # y₁ ≥ N, y₂ = j
    Q[N + 1, N + 1] = max(1 - sum(Q), false)
    return vec(log.(Q))
end

"""
    OrdinalProbitLikelihood(cutpoints; scale = 1)

An ordered category ``y \\in \\{1, \\dots, K\\}`` from one predictor: ``y = k`` when
``z + \\varepsilon \\in (c_{k-1}, c_k]``, ``\\varepsilon \\sim \\mathcal N(0, \\sigma^2)``, with ``c_0 = -\\infty`` and
``c_K = +\\infty``:

```math
P(y = k \\mid z) = \\Phi\\Bigl(\\frac{c_k - z}{\\sigma}\\Bigr) - \\Phi\\Bigl(\\frac{c_{k-1} - z}{\\sigma}\\Bigr).
```

`cutpoints` are ``c_1 < \\dots < c_{K-1}``; one cutpoint is binary probit. Log-concave. The EP moments
and the predictive are in closed form.
"""
struct OrdinalProbitLikelihood{C<:AbstractVector,S<:Real} <: AbstractLikelihood
    cutpoints::C
    scale::S
end
function OrdinalProbitLikelihood(cutpoints::AbstractVector{<:Real}; scale::Real = one(float(eltype(cutpoints))))
    isempty(cutpoints) && throw(ArgumentError("need at least one cutpoint"))
    issorted(LenticulumCore._host_values(cutpoints); lt = ≤) || throw(ArgumentError("cutpoints must be strictly increasing"))
    scale > 0 || throw(ArgumentError("scale must be positive"))
    return OrdinalProbitLikelihood(_on_device(_device_leaf(cutpoints), collect(float.(LenticulumCore._host_values(cutpoints)))), float(scale))
end
npredictors(::OrdinalProbitLikelihood) = 1
obsdim(::OrdinalProbitLikelihood) = 1
outcomes(L::OrdinalProbitLikelihood) = [[float(k)] for k in 1:(length(L.cutpoints) + 1)]

function _category(L::OrdinalProbitLikelihood, y)
    k = _entry(y, 1)
    K = length(L.cutpoints) + 1
    (isinteger(k) && 1 ≤ k ≤ K) || throw(ArgumentError("an ordinal observation must be one of 1, …, $K, got $k"))
    return Int(k)
end
_upper(L::OrdinalProbitLikelihood, k, z) =
    k > length(L.cutpoints) ? oftype(z, Inf) : oftype(z, _entry(L.cutpoints, k))
_lower(L::OrdinalProbitLikelihood, k, z) =
    k == 1 ? oftype(z, -Inf) : oftype(z, _entry(L.cutpoints, k - 1))

const _SQRT2 = sqrt(2.0)
_logϕ(u) = -u^2 / 2 - LenticulumCore._log2π(typeof(u)) / 2
_logΦ(u) = u > 0 ? log1p(-SpecialFunctions.erfc(u / oftype(u, _SQRT2)) / 2) :
    u < -5 ? log(SpecialFunctions.erfcx(-u / oftype(u, _SQRT2)) / 2) - u^2 / 2 :
    log(SpecialFunctions.erfc(-u / oftype(u, _SQRT2)) / 2)

# Laplace's continued fraction for the inverse Mills ratio: r = x + d.
# The tail variance is -d′, obtained by differentiating each denominator.
function _normal_tail_excess(x)
    d = v = zero(x)
    for k in 48:-1:1
        invden = inv(x + d)
        d = k * invden
        v = d * invden * (1 - v)
    end
    return d, v
end

function _normal_lower_stats(a)
    isinf(a) && a > 0 && return zero(a), zero(a), zero(a), one(a)       # not `== Inf`, which a dual with partials is not
    if a <= -3.5
        d, v = _normal_tail_excess(-a)
        r = d - a
        return _logϕ(a) - log(r), -r, v-1, v
    end
    lZ = _logΦ(a)
    r = exp(_logϕ(a) - lZ)
    h = -r*(r+a)
    return lZ, -r, h, 1+h
end

# Eight-point Gauss–Legendre on a finite interval with a small log-density
# variation. Integrate the central variance in coordinates scaled by its width.
const _NORMAL_INTERVAL_NODES = (
    (0.1834346424956498, 0.3626837833783620),
    (0.5255324099163290, 0.3137066458778873),
    (0.7966664774136267, 0.2223810344533745),
    (0.9602898564975363, 0.1012285362903763),
)
function _normal_local_interval(m, width)
    half = width/2
    z = first_moment = zero(m)
    for (node, weight) in _NORMAL_INTERVAL_NODES, sign in (-1, 1)
        t = oftype(m, sign * node)
        u = half*t
        p = oftype(m, weight) * exp(-u*(m+u/2))
        z += p
        first_moment += p*t
    end
    center = first_moment/z
    v = zero(m)
    for (node, weight) in _NORMAL_INTERVAL_NODES, sign in (-1, 1)
        t = oftype(m, sign * node)
        u = half*t
        v += oftype(m, weight) * exp(-u*(m+u/2)) * (t-center)^2
    end
    v = half^2 * (v/z)
    return _logϕ(m) + log(width) + log(z/2), m + half*center, v-1, v
end

# Remove the far tail from the near one, taking both moments about the
# near endpoint. The ratio of tail probabilities uses the original width.
function _normal_tail_interval(x, width)
    d, v = _normal_tail_excess(x)
    e, w = _normal_tail_excess(x + width)
    r = x + d
    logq = -width*(x+width/2) + log(r/(x+width+e))
    q = exp(logq)
    mass = -expm1(logq)
    fraction = q/mass
    gap = width + e - d
    g = x + (d - fraction*gap)
    # Apply the far-tail weight before squaring the gap, which can be huge.
    variance = v + fraction*(v-w) - (fraction*gap/mass)*gap
    return _logϕ(x) - log(r) + log(mass), g, variance-1, variance
end

# Stored likelihood parameters carry their derivative into the calculation
# while plain stored constants follow the predictor's working precision.
_ordinal_scale(L, x) = _derivative_carrier(L.scale) === nothing ? oftype(x, L.scale) : L.scale

# Statistics of the standard normal truncated to the category: log mass,
# mean, log curvature, variance. Compute width before centring the interval.
function _ordinal_stats(L, k, μ, σ)
    C = _derivative_carrier(L.cutpoints) === nothing ? typeof(μ) : eltype(L.cutpoints)
    μ = convert(promote_type(typeof(μ), typeof(σ), C), μ)
    lo, hi = _lower(L, k, μ), _upper(L, k, μ)
    if isinf(lo)
        return _normal_lower_stats((hi-μ)/σ)
    elseif isinf(hi)
        lZ, g, h, v = _normal_lower_stats((μ-lo)/σ)
        return lZ, -g, h, v
    end
    m, width = (lo/2+hi/2-μ)/σ, (hi-lo)/σ
    width*(abs(m)+width/2) <= 2 && return _normal_local_interval(m, width)
    a, b = (hi-μ)/σ, (lo-μ)/σ
    # An endpoint or a width that overflows is infinitely far away: the category is half-infinite.
    if isinf(b) || (isinf(width) && a <= -b)
        return _normal_lower_stats(a)
    elseif isinf(a) || isinf(width)
        lZ, g, h, v = _normal_lower_stats(-b)
        return lZ, -g, h, v
    end
    if b >= 3.5
        return _normal_tail_interval(b, width)
    elseif a <= -3.5
        lZ, g, h, v = _normal_tail_interval(-a, width)
        return lZ, -g, h, v
    end
    lZ = if a <= 0
        near = _logΦ(a)
        near + log(-expm1(_logΦ(b)-near))
    elseif b >= 0
        near = _logΦ(-b)
        near + log(-expm1(_logΦ(-a)-near))
    else
        log((SpecialFunctions.erf(a / oftype(a, _SQRT2)) -
             SpecialFunctions.erf(b / oftype(b, _SQRT2))) / 2)
    end
    ra, rb = exp(_logϕ(a) - lZ), exp(_logϕ(b) - lZ)
    g = rb - ra
    h = b*rb - a*ra - g^2
    return lZ, g, h, 1+h
end

_ordinal_logprob(L, k, μ, σ) = first(_ordinal_stats(L, k, μ, σ))

function loglikelihood(L::OrdinalProbitLikelihood, y, z)
    k = _category(L, y)
    x = _entry(z, 1)
    return _ordinal_logprob(L, k, x, _ordinal_scale(L, x))
end
function loglikelihood_derivatives(L::OrdinalProbitLikelihood, y, z)
    k = _category(L, y)
    x = _entry(z, 1)
    σ = _ordinal_scale(L, x)
    lZ, g, h, _ = _ordinal_stats(L, k, x, σ)
    return lZ, [g / σ], fill(h / σ^2, 1, 1)
end
outcome_logprobs(L::OrdinalProbitLikelihood, z) = (x = _entry(z, 1); _ordinal_logprobs(L, x, _ordinal_scale(L, x)))
_ordinal_logprobs(L, μ, t) =
    [_ordinal_logprob(L, k, μ, t) for k in 1:(length(L.cutpoints) + 1)]

# --- The approximation methods --------------------------------------------------------

"""
    Laplace(; iterations = 100, tol = 1e-10)

Approximate the posterior ``\\propto`` cavity × likelihood by the Gaussian at its mode with the
curvature there (Newton's method, at most `iterations` steps). It stops when the accepted step
is below `tol` or at working-precision rounding scale, or when backtracking cannot accept a step. The message is that Gaussian divided by the cavity: precision ``-A^\\top\\nabla^2\\ell\\,A`` at the
mode. Works for any predictor dimension.
"""
Base.@kwdef struct Laplace
    iterations::Int = 100
    tol::Float64 = 1e-10
end

"""
    ExpectationPropagation(; order = 20, iterations = 100, tol = 1e-10)

Approximate the posterior ``\\propto`` cavity × likelihood by the Gaussian with its mean and
covariance (moment matching: the minimiser of ``\\mathrm{KL}(p \\Vert q)``, the projection step of EP).
The moments are computed by adaptive Gauss–Hermite quadrature, `order` points per predictor
dimension, centred and scaled at the Laplace approximation (found as for [`Laplace`](@ref)
with `iterations` and `tol`); in closed form for [`OrdinalProbitLikelihood`](@ref). The tensor grid has
``\\texttt{order}^k`` points, so this is for few predictors (``k \\le 4``).
"""
Base.@kwdef struct ExpectationPropagation
    order::Int = 20
    iterations::Int = 100
    tol::Float64 = 1e-10
end

# probabilists' Gauss–Hermite: nodes and weights for E f(ξ), ξ ~ N(0, 1) (Golub–Welsch)
function _gauss_hermite(n::Integer, ::Type{T} = Float64) where {T}
    n == 1 && return [zero(T)], [one(T)]
    J = LinearAlgebra.SymTridiagonal(zeros(T, n), sqrt.(T(1):T(n - 1)))
    E = LinearAlgebra.eigen(J)
    return E.values, E.vectors[1, :] .^ 2
end

# tensor grid in r dimensions: (r × N nodes, N weights)
function _gh_grid(order, r, ::Type{T} = Float64) where {T}
    order^r ≤ 10^6 || throw(ArgumentError("a Gauss–Hermite grid of $order^$r points is too large; " *
                                         "use Laplace(), or a smaller order"))
    # The nodes and weights do not depend on the differentiable inputs.
    V = typeof(LenticulumCore.stop_gradient(zero(T)))
    ξ, w = _gauss_hermite(order, V)
    idx = vec(collect(CartesianIndices(ntuple(_ -> order, r))))
    X = T[ξ[c[i]] for i in 1:r, c in idx]
    W = T[prod((w[c[i]] for i in 1:r); init = one(V)) for c in idx]
    return X, W
end

# --- The factor ---------------------------------------------------------------------

"""
    LikelihoodFactor(lik, nin; A = nothing, b = nothing, channels = (:x, :y),
                     method = Laplace(), x0 = nothing)

A Gaussian latent ``x \\in \\mathbb R^{n}`` observed through a non-Gaussian likelihood of the linear
predictor:

```math
p(y \\mid x) = L(y \\mid Ax + b),
```

`lik` an [`AbstractLikelihood`](@ref) ([`PoissonLikelihood`](@ref), [`BivariatePoissonLikelihood`](@ref),
[`OrdinalProbitLikelihood`](@ref), or one of your own). `A` is `npredictors(lik) × nin` (default
the identity when the sizes agree) and `b` the offset (default zero); both fixed.

- **Backwards** (target ``x``, ``y`` observed as a `DiracBelief`): the Gaussian message
  ``q / \\text{cavity}``, where the cavity is the `prior` argument (the other messages into ``x``)
  and ``q`` its product with the likelihood, approximated by `method`: [`Laplace`](@ref) or
  [`ExpectationPropagation`](@ref). With no proper cavity, the second-order expansion of
  ``\\log L`` at `x0` (one Newton step from there), or an uninformative message without `x0`.
- **Forwards** (target ``y``): the predictive ``P(y) = \\mathbb E[L(y \\mid Ax+b)]`` under the belief on
  ``x``, a `CategoricalBelief` over [`outcomes`](@ref)`(lik)` (labelled by them), by Gauss–Hermite
  quadrature (`method.order` points per dimension for EP, 20 for Laplace).

No parameters (`A`, `b` are fixed). See `likelihood.md`.
"""
struct LikelihoodFactor{L<:AbstractLikelihood,M,X,A<:AbstractMatrix,B<:AbstractVector} <: LenticulumCore.AbstractLenticulumFactor
    lik::L
    nin::Int
    A::A
    b::B
    in_channel::Symbol
    out_channel::Symbol
    method::M
    x0::X
end

function LikelihoodFactor(lik::AbstractLikelihood, nin::Integer; A = nothing, b = nothing,
                          channels::Tuple{Symbol,Symbol} = (:x, :y), method = Laplace(), x0 = nothing)
    k = npredictors(lik)
    if A === nothing
        nin == k || throw(ArgumentError("give A ($k × $nin): the likelihood reads $k predictors from $nin latents"))
        Am = _eye(b, b === nothing ? Bool : float(eltype(_vec(b))), k)
    else
        Am = A isa Real ? fill(float(A), 1, 1) : float.(_matrix(A))
    end
    size(Am) == (k, nin) || throw(DimensionMismatch("A must be $k × $nin, got $(size(Am))"))
    bv = b === nothing ? _zeros_like(Am, eltype(Am), k) : _vec(b)
    length(bv) == k || throw(DimensionMismatch("b must have length $k"))
    method isa Union{Laplace,ExpectationPropagation} ||
        throw(ArgumentError("method must be Laplace() or ExpectationPropagation(), got $(typeof(method))"))
    x0 === nothing || length(x0) == nin || throw(DimensionMismatch("x0 must have length $nin"))
    return LikelihoodFactor(lik, Int(nin), Am, bv, channels[1], channels[2], method,
                            x0 === nothing ? nothing : _vec(x0))
end

LuxCore.initialparameters(::AbstractRNG, ::LikelihoodFactor) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::LikelihoodFactor) = NamedTuple()
LuxCore.parameterlength(::LikelihoodFactor) = 0

LenticulumCore.channels(f::LikelihoodFactor) = (
    LenticulumCore.Channel(f.in_channel, f.nin),
    LenticulumCore.Channel(f.out_channel, obsdim(f.lik)),
)
function LenticulumCore.supported_polarities(f::LikelihoodFactor)
    O, U = LenticulumCore.Observed(), LenticulumCore.Unobserved()
    ks = (f.in_channel, f.out_channel)
    return (LenticulumCore.Polarity(NamedTuple{ks}((O, U))),
            LenticulumCore.Polarity(NamedTuple{ks}((U, O))))
end
function LenticulumCore.supports_polarity(f::LikelihoodFactor, p::LenticulumCore.Polarity)
    keys(p) == (f.in_channel, f.out_channel) || return false
    pi_, po = p[f.in_channel], p[f.out_channel]
    return (pi_ isa LenticulumCore.Observed && po isa LenticulumCore.Unobserved) ||
           (pi_ isa LenticulumCore.Unobserved && po isa LenticulumCore.Observed)
end
LenticulumCore.islearnable(::LikelihoodFactor) = false
LenticulumCore.energyspace(::LikelihoodFactor) = LenticulumCore.energyspace(GaussianFactor(1 => 1))
LenticulumCore.scalarisation(::LikelihoodFactor) = LenticulumCore.scalarisation(GaussianFactor(1 => 1))

_predictor_parameter(T, value::AbstractArray{Bool}) = value
_predictor_parameter(T, value) = _at_eltype(T, value)

# The working type of the predictor: the input's type, widened when a stored A or b carries a
# derivative — a dual must propagate, and `Float64(::Dual)` would throw (LP-094 finding 9).
# `stop_gradient(zero(E)) isa E` tells a plain float from a dual-like type. A plain float or
# integer A still converts to the input's type, as a stored constant does (Q4).
function _predictor_eltype(::Type{T}, f::LikelihoodFactor) where {T}
    for x in (f.A, f.b)
        E = eltype(x)
        LenticulumCore.stop_gradient(zero(E)) isa E || return promote_type(T, E)
    end
    return T
end

function _predictor(f::LikelihoodFactor, x)
    v = _vec(x)
    T = _predictor_eltype(eltype(v), f)
    device = _first_device((v, f.A, f.b))
    return _on_device(device, _predictor_parameter(T, f.A)) * _on_device(device, v) .+
           _on_device(device, _predictor_parameter(T, f.b))
end

"""
    LenticulumCore.energy(f::LikelihoodFactor, x, a, y, ps, st)

The negative log-likelihood ``-\\log L(y \\mid Ax + b)``, as a one-element vector.
"""
function LenticulumCore.energy(f::LikelihoodFactor, x, a, y, ps, st)
    z = _predictor(f, x)
    return _on_device(_device_leaf(z), [-loglikelihood(f.lik, _vec(y), z)]), st
end
# pointwise: that one-element vector, summed as it is (the likelihood is normalised in y, so there
# is no separate complexity); its expectation is the `fit` summand of the free energy
LenticulumCore.pointwise_energyspace(::LikelihoodFactor) = LenticulumCore.EuclideanEnergySpace(1)
LenticulumCore.pointwise_scalarisation(::LikelihoodFactor) = LenticulumCore.WeightedSum([true])

# The quadrature rule is data independent. Build it on the host, and place
# the nodes and weights on the predictor backend before use.
_quadrature(order, rank, prototype) =
    _on_device(_device_leaf(prototype), _gh_grid(order, rank, eltype(prototype)))

# --- The tilted distribution in the predictor's coordinates -------------------------------
#
# The cavity N(m, S) on x gives z = Ax + b ~ N(μz, Σz), Σz = A S Aᵀ, possibly singular. On the
# range of Σz, z = μz + U ζ with ζ ~ N(0, D); the likelihood depends on x only through ζ, so the
# exact tilted distribution is the cavity's conditional x | ζ times a tilted distribution of ζ,
# and a Gaussian approximation of the latter, written as a site s(ζ) with cavity × s = q, is
# the Gaussian approximation of the whole. The message on x is s(Uᵀ(Ax + b - μz)).

struct _Tilted{M<:AbstractVector,U<:AbstractMatrix,D<:AbstractVector}
    μz::M
    U::U
    D::D
end

function _tilted(f::LikelihoodFactor, m, S)
    μz = _predictor(f, m)
    # The predictor mean can be active while its covariance is fixed. In
    # particular a repeated, constant spectrum has no eigenvector tangent.
    device = _device_leaf(μz)
    A = _on_device(device, _predictor_parameter(_predictor_eltype(eltype(S), f), f.A))
    Σz = Symmetric(A * _on_device(device, S) * A')
    E = _scalar_or_eigen(Σz)
    values = LenticulumCore.stop_gradient(E.values)
    V = eltype(values)
    rank_tol = V === Float64 ? 1e-12 : max(V(1e-12), length(values)*eps(V))
    threshold = rank_tol * max(maximum(values; init = zero(V)), floatmin(V))
    # Eigenvalues are sorted. The rank reduction gives a host range for the
    # gather, including backends without device boolean-indexing support.
    r = count(>(threshold), values)
    keep = (length(values) - r + 1):length(values)
    return _Tilted(μz, E.vectors[:, keep], E.values[keep])
end

# log N(ζ; 0, D) + ℓ(y, z(ζ)), with its gradient and Hessian in ζ
function _tilted_derivatives(f, t::_Tilted, y, ζ)
    ℓ, g, H = loglikelihood_derivatives(f.lik, y, t.μz .+ t.U * ζ)
    device = _device_leaf(ζ)
    g, H = _on_device(device, g), _on_device(device, H)
    lp = -sum(ζ .^ 2 ./ t.D) / 2 - sum(log, (2 * eltype(t.D)(π)) .* t.D) / 2
    return lp + ℓ, t.U' * g .- ζ ./ t.D, t.U' * H * t.U .- Diagonal(1 ./ t.D)
end

# its value alone: one `loglikelihood` call (EP's quadrature reads only this, LP-113, LT-H2)
function _tilted_logdensity(f, t::_Tilted, y, ζ)
    lp = -sum(ζ .^ 2 ./ t.D) / 2 - sum(log, (2 * eltype(t.D)(π)) .* t.D) / 2
    return lp + loglikelihood(f.lik, y, t.μz .+ t.U * ζ)
end

_lik_posdef(C) = _device_leaf(C) === nothing ? isposdef(C) : LenticulumCore._precision_isproper(_matrix(C))

_tilted_accepts(φ, g, H, threshold) =
    isfinite(φ) && all(isfinite, g) && all(isfinite, H) && φ >= threshold

# Newton's method with backtracking for the mode of the tilted density in ζ
function _tilted_mode(f, t::_Tilted, y, iterations, tol)
    ζ = _zeros_like(t.μz, promote_type(eltype(t.D), eltype(t.μz)), length(t.D))
    φ, g, H = _tilted_derivatives(f, t, y, ζ)
    rounding = eps(typeof(LenticulumCore.stop_gradient(one(eltype(ζ)))))
    slack = max(oftype(φ, 1e-12), rounding)
    for _ in 1:iterations
        C = -Symmetric(H)
        all(isfinite, C) || break
        δ = zero(eltype(ζ))
        cmax = maximum(abs, C; init = zero(eltype(C)))
        while !_lik_posdef(C + δ * I)                 # Levenberg damping where the density is not log-concave
            δ = max(2δ, oftype(δ, 1e-8) * (1 + cmax))
            isfinite(δ) || break
        end
        isfinite(δ) || break
        Δ = _symmetric_solve(C + δ * I, g)
        s = one(eltype(ζ))
        threshold = φ - slack * abs(φ)
        trial = ζ .+ Δ
        φn, gn, Hn = _tilted_derivatives(f, t, y, trial)
        while !_tilted_accepts(φn, gn, Hn, threshold) && s > oftype(s, 1e-10)
            s /= 2
            trial = ζ .+ s .* Δ
            φn, gn, Hn = _tilted_derivatives(f, t, y, trial)
        end
        _tilted_accepts(φn, gn, Hn, threshold) || break
        ζ = trial
        φ, g, H = φn, gn, Hn
        step = s * maximum(abs, Δ; init = zero(eltype(Δ)))
        step < oftype(s, tol) && break
        step <= rounding * maximum(abs, ζ; init = zero(eltype(ζ))) && break
    end
    _lik_posdef(-Symmetric(H)) || throw(ArgumentError(
        "Laplace: the cavity × likelihood has no strict local maximum (its Hessian is not negative definite)"))
    return ζ, φ, _matrix(-Symmetric(H))
end

# the Gaussian approximation of the tilted ζ-distribution: (mean, covariance, log normaliser)
function _approximate(::Laplace, f, t, y)
    ζ̂, φ, C = _tilted_mode(f, t, y, f.method.iterations, f.method.tol)
    r = length(ζ̂)
    return ζ̂, _spd_inv(C, "the Laplace curvature"), φ + r * LenticulumCore._log2π(eltype(t.D)) / 2 - logdet(_chol(C, "C")) / 2
end

function _approximate(ep::ExpectationPropagation, f, t, y)
    f.lik isa OrdinalProbitLikelihood && length(t.D) == 1 && return _ordinal_moments(f.lik, t, y)
    ζ̂, _, C = _tilted_mode(f, t, y, ep.iterations, ep.tol)
    r = length(ζ̂)
    F = _symmetric_cholesky(_spd_inv(C, "the Laplace curvature"))
    Lc = F.L
    X, W = _quadrature(ep.order, r, t.D)
    Z = ζ̂ .+ Lc * X
    logv = _on_device(_device_leaf(Z), [_tilted_logdensity(f, t, y, Z[:, i]) + sum(abs2, X[:, i]) / 2 + log(_entry(W, i)) for i in axes(Z, 2)])
    lse = _logsumexp(logv)
    w = exp.(logv .- lse)
    μ = Z * w
    D = Z .- μ
    Σ = (D .* w') * D'
    logZ = lse + (_device_leaf(Z) === nothing ? logdet(Lc) : logdet(F) / 2) + r * LenticulumCore._log2π(eltype(t.D)) / 2
    return μ, _matrix(Symmetric(Σ)), logZ
end

# closed-form tilted moments of N(z; μ, s²) × [Φ((c_k - z)/σ) - Φ((c_{k-1} - z)/σ)]
function _ordinal_moments(L::OrdinalProbitLikelihood, t::_Tilted, y)
    k = _category(L, y)
    device = _device_leaf(t.D)
    μ, s², u = _entry(t.μz, 1), _entry(t.D, 1), _entry(t.U, 1)          # z = μ + u ζ, u = ±1
    σ² = _ordinal_scale(L, s²)^2
    τ² = σ² + s²
    τ = sqrt(τ²)
    lZ, g, _, v = _ordinal_stats(L, k, μ, τ)
    shift = s² / τ * g / u
    vz = s² * ((σ² + s²*v) / τ²)
    return _on_device(device, [shift]), _on_device(device, fill(vz, 1, 1)), lZ
end

# the site s(ζ) = q(ζ) / N(ζ; 0, D), mapped to x through ζ = Uᵀ(Ax + b - μz)
function _site_message(f, t::_Tilted, μζ, Σζ)
    Λq = _spd_inv(_matrix(Symmetric(Σζ)), "the approximate posterior covariance")
    Λs = Λq .- Diagonal(1 ./ t.D)
    ηs = Λq * μζ
    device = _device_leaf(t.μz)
    B = t.U' * _on_device(device, _predictor_parameter(_predictor_eltype(eltype(t.μz), f), f.A))
    c = t.U' * (_on_device(device, _predictor_parameter(_predictor_eltype(eltype(t.μz), f), f.b)) .- t.μz)
    Λ = B' * Λs * B
    return GaussianBelief(B' * (ηs .- Λs * c), _matrix(Symmetric(Λ)))
end

# with no cavity: the second-order expansion of ℓ at z₀ = A x₀ + b
function _expansion_message(f, y, x0)
    z0 = _predictor(f, x0)
    _, g, H = loglikelihood_derivatives(f.lik, y, z0)
    device = _device_leaf(z0)
    Λz = -_on_device(device, H)
    ηz = _on_device(device, g) .+ Λz * z0
    A, b = map(x -> _on_device(device, _predictor_parameter(_predictor_eltype(eltype(z0), f), x)), (f.A, f.b))
    return GaussianBelief(A' * (ηz .- Λz * b), _matrix(Symmetric(A' * Λz * A)))
end

_observation(::Nothing, f) = nothing
_observation(::LenticulumCore.TrivialBelief, f) = nothing
_observation(b::LenticulumCore.DiracBelief, f) = _vec(b.value)
_observation(b, f) = throw(ArgumentError(
    "LikelihoodFactor: the observation :$(f.out_channel) must be a DiracBelief, got $(typeof(b))"))

# --- Messages -----------------------------------------------------------------------

"""
    Mycelium.factor_message(f::LikelihoodFactor, target, polarity, inputs, prior, ps, st)

Backwards (target ``x``): the Gaussian site of [`LikelihoodFactor`](@ref)'s `method` at the cavity
`prior`. The cavity is used to place the approximation, never multiplied in, so nothing is
counted twice. Forwards (target ``y``): the predictive `CategoricalBelief`.
"""
Mycelium.factor_message(f::LikelihoodFactor, target::Symbol, polarity, inputs, prior, ps, st) =
    (_lik_message(f, target, inputs, prior), st)

function _lik_message(f::LikelihoodFactor, target::Symbol, inputs, prior)
    if target === f.in_channel
        y = _observation(_get(inputs, f.out_channel), f)
        y === nothing && return LenticulumCore.TrivialBelief()
        m, S = _cavity_moments(prior, f.nin)
        if m === nothing
            f.x0 === nothing && return LenticulumCore.TrivialBelief()
            return _expansion_message(f, y, f.x0)
        end
        t = _tilted(f, m, S)
        isempty(t.D) && return _uninformative_like(t.μz, f.nin)     # the cavity fixes z: y says nothing more about x
        μζ, Σζ, _ = _approximate(f.method, f, t, y)
        return _site_message(f, t, μζ, Σζ)
    elseif target === f.out_channel
        m, S = _moments(_get(inputs, f.in_channel), f.nin)
        m === nothing && return LenticulumCore.TrivialBelief()
        return predictive(f, _gaussian_or_point(m, S))
    end
    throw(ArgumentError("channel :$target is not a channel of this LikelihoodFactor"))
end

_gaussian_or_point(m, S) = all(iszero, S) ? LenticulumCore.DiracBelief(m) : Gaussian(m, S)

# a cavity is usable when it is proper; an improper or absent one counts as none, a partly flat
# extended Gaussian too (LP-113, LT-H7)
function _cavity_moments(b, n)
    b isa GaussianBelief && !isproper(b) && return (nothing, nothing)
    b isa LenticulumCore.ExtendedGaussian && size(b.D, 2) > 0 && return (nothing, nothing)
    return _moments(b, n)
end

"""
    predictive(f::LikelihoodFactor, belief) -> CategoricalBelief

``P(y = o) = \\mathbb E\\,L(o \\mid Ax + b)`` for each `o` in `outcomes(f.lik)`, under a `GaussianBelief`
or a `DiracBelief` on ``x``, labelled by the outcomes. Gauss–Hermite quadrature over the range of
``\\operatorname{Cov}(Ax+b)``; in closed form for [`OrdinalProbitLikelihood`](@ref) and for a point.
"""
function predictive(f::LikelihoodFactor, belief)
    m, S = _moments(belief, f.nin)
    m === nothing && throw(ArgumentError("predictive: the belief on x carries no information"))
    labels = outcomes(f.lik)
    t = _tilted(f, m, S)
    if isempty(t.D)
        lp = outcome_logprobs(f.lik, t.μz)
    elseif f.lik isa OrdinalProbitLikelihood
        lp = _ordinal_logprobs(f.lik, _entry(t.μz, 1), sqrt(_ordinal_scale(f.lik, _entry(t.D, 1))^2 + _entry(t.D, 1)))
    else
        order = f.method isa ExpectationPropagation ? f.method.order : 20
        X, W = _quadrature(order, length(t.D), t.D)
        Zs = t.μz .+ t.U * (sqrt.(t.D) .* X)
        LP = reduce(hcat, (_on_device(_device_leaf(Zs), outcome_logprobs(f.lik, Zs[:, i])) for i in axes(Zs, 2)))
        lp = [_logsumexp(LP[j, :] .+ log.(W)) for j in axes(LP, 1)]
    end
    return LenticulumCore.CategoricalBelief(Val(:log), _on_device(_device_leaf(t.μz), lp .- _logsumexp(lp)), labels)
end

"""
    log_evidence(f::LikelihoodFactor, cavity, y) -> Real

``\\log \\int \\text{cavity}(x)\\, L(y \\mid Ax+b)\\, dx``, the log normaliser of the tilted
distribution, as the factor's `method` approximates it (the Laplace evidence, or the quadrature
of EP). The quantity whose gradient fits hyperparameters by evidence.
"""
function log_evidence(f::LikelihoodFactor, cavity, y)
    m, S = _cavity_moments(cavity, f.nin)
    m === nothing && throw(ArgumentError("log_evidence needs a proper cavity belief"))
    t = _tilted(f, m, S)
    isempty(t.D) && return loglikelihood(f.lik, _vec(y), t.μz)
    return _approximate(f.method, f, t, _vec(y))[3]
end

# --- The lens and the Bethe contribution -----------------------------------------------

"""
    LikelihoodModel(factor, polarity)

The open model of a [`LikelihoodFactor`](@ref) in the direction the polarity selects. Pure.
"""
struct LikelihoodModel{F<:LikelihoodFactor,P} <: LenticulumCore.AbstractOpenModel
    factor::F
    polarity::P
end
LenticulumCore.ispure(::LikelihoodModel) = true
LenticulumCore.latentspace(::LikelihoodModel) = nothing

LenticulumCore.assemble(f::LikelihoodFactor, p::LenticulumCore.Polarity, ps, st) =
    (LenticulumCore.BayesianLens(LikelihoodModel(f, p), LenticulumCore.SolverInversion(f.method)), st)

"""
    LenticulumCore.invert(lens, π, inputs, ps, st) -> (belief, st)

The approximate posterior ``\\pi \\cdot \\mu_{c\\to\\text{target}}``: backwards, the Laplace or EP
approximation of ``\\pi(x) L(y \\mid Ax+b)``; forwards, the predictive pooled with ``\\pi``.
"""
function LenticulumCore.likelihood_message(
    lens::LenticulumCore.BayesianLens{<:LikelihoodModel,<:LenticulumCore.SolverInversion},
    π, inputs, ps, st,
)
    f = lens.model.factor
    target = only(LenticulumCore.unobserved_channels(lens.model.polarity))
    return (_lik_message(f, target, inputs, π), st)
end

function LenticulumCore.invert(
    lens::LenticulumCore.BayesianLens{<:LikelihoodModel,<:LenticulumCore.SolverInversion},
    π, inputs, ps, st,
)
    msg, st = LenticulumCore.likelihood_message(lens, π, inputs, ps, st)
    return (Mycelium.combine(π, msg), st)
end

# The conditional entropy H(Y | z) of a likelihood, for predictive free energy. Not from the
# predictive grid: the count likelihoods lump their tail into "maxcount or more", which is not
# their support. Counts are summed over the whole support instead, until the probability left
# out is below `_ENTROPY_TAIL` (their entropy then agrees with the infinite sum to ~1e-12).
_conditional_entropy(L::AbstractLikelihood, z) = throw(ArgumentError(
    "conditional entropy is not implemented for $(typeof(L))"))

const _ENTROPY_TAIL = 1e-14

# Past the mode p(n+k) ≤ p(n)r^k, r = λ/(n+1) < 1. For p(n) ≤ 1/e,
# -p log p is increasing, so the geometric series bounds its entropy too.
function _poisson_tail_bounds(p, λ, n)
    r = λ / (n + 1)
    r < 1 && p < oftype(p, exp(-1)) || return (oftype(p, Inf), oftype(p, Inf))
    iszero(p) && return (zero(p), zero(p))
    mass = p / (1 - r)
    entropy = -mass * log(p) - p * log(r) * r / (1 - r)^2
    return mass, entropy
end

# Mode-centred relative pmfs avoid both exp(-λ) underflow and logfactorial cancellation.
# Normalise only after summing; termination never uses the rounded accumulated mass.
function _poisson_entropy(z; maxterms::Int = 1_000_000)
    λ = exp(z)
    iszero(λ) && return zero(λ)
    isfinite(λ) && λ < maxterms || error("Poisson entropy exceeded maxterms=$maxterms")
    mode = floor(Int, λ)
    terms = [one(λ)]
    q = one(λ)
    for n in mode:-1:1
        q *= n / λ
        push!(terms, q)
    end
    q = one(λ)
    for n in (mode + 1):(maxterms - 1)
        q *= λ / n
        push!(terms, q)
        mass, entropy = _poisson_tail_bounds(q, λ, n)
        if mass < oftype(λ, _ENTROPY_TAIL / 10) && entropy < oftype(λ, _ENTROPY_TAIL / 10)
            Z = sum(terms)
            return log(Z) - sum(LenticulumCore._plogp, terms) / Z
        end
    end
    error("Poisson entropy exceeded maxterms=$maxterms")
end
_conditional_entropy(L::PoissonLikelihood, z) = sum(_poisson_entropy(_entry(z, j)) for j in 1:L.k)

# Choose each marginal support by a geometric tail bound, never 1 - rounded mass.
# Also bound the joint grid's size before allocating or evaluating it.
function _poisson_support(λ; maxterms::Int)
    isfinite(λ) && λ < maxterms || error("Poisson support exceeded maxterms=$maxterms")
    iszero(λ) && return 1
    for n in (floor(Int, λ) + 1):(maxterms - 1)
        p = exp(n * log(λ) - λ - _logfact(n, λ))
        mass, entropy = _poisson_tail_bounds(p, λ, n)
        mass < oftype(λ, _ENTROPY_TAIL / 100) && entropy < oftype(λ, _ENTROPY_TAIL / 100) && return n + 1
    end
    error("Poisson support exceeded maxterms=$maxterms")
end
# An uninformative Gaussian on the array type of `x` (LP-092: `uninformative` allocates on the host).
function _uninformative_like(x, n)
    b = uninformative(eltype(x), n)
    dev = _device_leaf(x)
    return dev === nothing ? b : GaussianBelief(_on_device(dev, b.η), _on_device(dev, b.Λ), b.improper)
end

function _conditional_entropy(L::BivariatePoissonLikelihood, z;
                              maxterms::Int = 1_000_000, maxcells::Int = 4_000_000)
    λ = exp.(_device_leaf(z) === nothing ? z : Array(z))   # the support sizes are control: read on the host (LP-092)
    N1 = _poisson_support(λ[1] + λ[3]; maxterms)
    N2 = _poisson_support(λ[2] + λ[3]; maxterms)
    N1 ≤ maxcells ÷ N2 || error("Bivariate Poisson entropy exceeded maxcells=$maxcells")
    return -sum(begin
        l = loglikelihood(L, (i, j), z)
        _isimpossible(l) ? zero(l) : exp(l) * l
    end for i in 0:(N1 - 1), j in 0:(N2 - 1))
end
function _conditional_entropy(L::OrdinalProbitLikelihood, z)
    lp = outcome_logprobs(L, z)
    return -sum(_isimpossible(l) ? zero(l) : exp(l) * l for l in lp)
end

Mycelium.uses_cavity(::LikelihoodFactor) = true

"""
    Mycelium.local_free_energy(f::LikelihoodFactor, msgs, ps, st)

The factor's Bethe contribution, graded `(fit, complexity, negentropy)`, with the factor belief
replaced by its Gaussian approximation ``q`` (cavity = the incoming message on ``x``, times the
site): `fit` is ``\\mathbb E_q[-\\log L(y \\mid Ax+b)]`` by Gauss–Hermite quadrature, `negentropy` is
``-H(q)``, `complexity` is 0 (the likelihood is normalised in ``y``). For a point ``x`` it is
``-\\log L(y \\mid Ax+b)`` exactly. Approximate as the messages are.

With `y` unobserved, `fit = E_x[H(L(⋅|Ax+b))]` and
`negentropy = -fit - H(x)`. The conditional entropy sums all ordinal categories exactly;
its expectation over a Gaussian input uses Gauss–Hermite quadrature (an approximation,
`method.order` for EP, 20 for Laplace). The count likelihoods truncate their support (not the
lumped predictive grid) with geometric tail bounds and hard work limits that throw. Likelihoods without a
`_conditional_entropy` method throw.
"""
function Mycelium.local_free_energy(f::LikelihoodFactor, msgs, ps, st)
    mx = _get(msgs, f.in_channel)
    y = _observation(_get(msgs, f.out_channel), f)
    if y === nothing
        m, S = _moments(mx, f.nin)
        m === nothing && throw(ArgumentError(
            "predictive local_free_energy needs a proper belief on :$(f.in_channel)"))
        t = _tilted(f, m, S)
        if isempty(t.D)
            fit = _conditional_entropy(f.lik, t.μz)
        else
            order = f.method isa ExpectationPropagation ? f.method.order : 20
            X, W = _quadrature(order, length(t.D), t.D)
            fit = sum(_entry(W, i) * _conditional_entropy(f.lik,
                      t.μz .+ t.U * (sqrt.(t.D) .* X[:, i])) for i in eachindex(W))
        end
        Hx = Mycelium.variable_entropy(mx)
        return LenticulumCore.GradedEnergy((fit = fit, complexity = false, negentropy = -fit - Hx)), st
    end
    if mx isa LenticulumCore.DiracBelief
        fit = -loglikelihood(f.lik, y, _predictor(f, mx.value))
        return LenticulumCore.GradedEnergy((fit = fit, complexity = false, negentropy = false)), st
    end
    q = Mycelium.combine(mx, _lik_message(f, f.in_channel, msgs, mx))
    # a proper extended Gaussian (no flat, no hard direction) is a Gaussian (LP-113, LT-H7)
    q isa LenticulumCore.ExtendedGaussian && size(q.D, 2) == 0 &&
        size(LenticulumCore.hard_directions(q), 2) == 0 && (q = GaussianBelief(q))
    q isa GaussianBelief && isproper(q) ||
        throw(ArgumentError("local_free_energy: no proper belief on :$(f.in_channel) to evaluate at"))
    m, S = belief_mean(q), belief_cov(q)
    t = _tilted(f, m, S)
    order = f.method isa ExpectationPropagation ? f.method.order : 20
    X, W = _quadrature(order, length(t.D), t.D)
    fit = -sum(_entry(W, i) * loglikelihood(f.lik, y, t.μz .+ t.U * (sqrt.(t.D) .* X[:, i])) for i in eachindex(W))
    H = Mycelium.variable_entropy(q)
    return LenticulumCore.GradedEnergy((fit = fit, complexity = false, negentropy = -H)), st
end

function LenticulumCore.free_energy(f::LikelihoodFactor, π, y, ps, st)
    return Mycelium.local_free_energy(f, _game_messages(f, π, y), ps, st)
end

function LenticulumCore.entropy(f::LikelihoodFactor, π, y, ps, st)
    F, st = LenticulumCore.free_energy(f, π, y, ps, st)
    return LenticulumCore.GradedEnergy((fit = false, complexity = false, negentropy = _negentropy(F[:negentropy]))), st
end

Adapt.@adapt_structure OrdinalProbitLikelihood
Adapt.@adapt_structure LikelihoodFactor
Adapt.@adapt_structure _Tilted
Adapt.@adapt_structure LikelihoodModel
