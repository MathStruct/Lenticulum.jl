# ---------------------------------------------------------------------------
# Closed-form noise predictors: the oracles.
#
# For a Gaussian-mixture data distribution  p₀ = (1/J) Σ_j N(μ_j, s² I)  the optimal noise
# predictor is available exactly:
#
#     p_t(x)    = (1/J) Σ_j N(x; α_t μ_j, v_t I),       v_t = α_t² s² + σ_t²
#     ε*(x, t)  = -σ_t ∇log p_t(x) = σ_t Σ_j γ_j(x) u_j,  u_j = (x - α_t μ_j)/v_t
#
# with responsibilities γ_j(x) ∝ exp(-‖x - α_t μ_j‖²/(2v_t)). A mixture of narrow components
# placed along a curve is a *relation* with an exact score — a ring of components is the unit
# circle — so inference, its Jacobian and the backward pass can all be checked against
# arithmetic. The means μ are the parameters, so the backward pass has something to train.
#
# See `analytic.md` and `Implicit Diffusion Learners.md`.
# ---------------------------------------------------------------------------

"""
    GaussianMixtureEps(schedule, μ₀::AbstractMatrix; s = 0.05, weights = nothing)

The exact noise predictor ``\\varepsilon^\\ast`` of the data distribution
``\\sum_j w_j\\,\\mathcal N(\\mu_j, s^2 I)`` under `schedule`, with equal weights ``w_j = 1/J`` unless
`weights` (non-negative, normalised internally) is given. Columns of `μ₀` (an ``n\\times J``
matrix) are the initial component means; they are the layer's **parameters**
(`ps.μ`), so a mixture can be moved by gradient descent. The component width `s` is fixed.

Wrap it in a [`NoisePredictor`](@ref) with the same schedule. Its input Jacobian
([`epsilon_jacobian`](@ref)) and parameter VJP ([`epsilon_vjp_params`](@ref)) are exact.
The default width has the floating-point element type of `μ₀`. An explicit width keeps its type.
"""
struct GaussianMixtureEps{S<:AbstractNoiseSchedule,M<:AbstractMatrix,T<:Real,V<:AbstractVector} <: LuxCore.AbstractLuxLayer
    schedule::S
    μ₀::M
    s::T
    logw::V                                           # normalised log weights, one per component
end
function GaussianMixtureEps(schedule::AbstractNoiseSchedule, μ₀::AbstractMatrix; s = oftype(float(zero(eltype(μ₀))), 0.05), weights = nothing)
    J = size(μ₀, 2)
    w = weights === nothing ? fill(one(float(eltype(μ₀))), J) : float.(collect(weights))   # in μ₀'s type (Q24)
    length(w) == J || throw(ArgumentError("need one weight per component: $(length(w)) for $J"))
    all(isfinite, w) && all(≥(0), w) && maximum(w) > 0 || throw(ArgumentError("weights must be finite, non-negative and not all zero"))
    w ./= maximum(w)
    return GaussianMixtureEps(schedule, float.(μ₀), float(s), log.(w ./ sum(w)))
end

LuxCore.initialparameters(::AbstractRNG, l::GaussianMixtureEps) = (μ = copy(l.μ₀),)
LuxCore.initialstates(::AbstractRNG, ::GaussianMixtureEps) = NamedTuple()

# u_j, γ_j and v_t at (x, t): the three quantities every formula below is built from. `t` is a
# number, or a vector with one time per coordinate (noise blocks): then α, σ and v are vectors
# and every formula holds coordinate by coordinate, p_t(x) = Σ_j w_j N(x; α ⊙ μ_j, diag(v)).
function _mixture_parts(l::GaussianMixtureEps, x, t, μ)
    a = t isa Number ? alpha(l.schedule, t) : alpha.(Ref(l.schedule), t)
    sg = t isa Number ? sigma(l.schedule, t) : sigma.(Ref(l.schedule), t)
    v = a .^ 2 .* l.s^2 .+ sg .^ 2
    D = x .- a .* μ                                   # n × J
    ℓ = vec(-sum(abs2.(D) ./ v; dims = 1)) ./ 2 .+ l.logw  # log of w_j N(x; α μ_j, diag v), up to a constant
    γ = exp.(ℓ .- maximum(ℓ))
    γ ./= sum(γ)
    return (U = D ./ v, γ = γ, v = v, a = a, sg = sg, ℓ = ℓ)
end

function (l::GaussianMixtureEps)(inp, ps, st)
    x, t = inp
    return (_mixture_epsilon(l, x, t, ps.μ), st)
end

_mixture_column_time(t, b) = t
_mixture_column_time(t::AbstractMatrix, b) = view(t, :, size(t, 2) == 1 ? firstindex(t, 2) : b)

function _mixture_epsilon(l, x, t, μ)
    p = _mixture_parts(l, x, _mixture_column_time(t, 1), μ)
    return p.sg .* (p.U * p.γ)
end

# a time matrix has one column, shared by every point, or one column per point
function _check_time_columns(t, B)
    t isa AbstractMatrix && size(t, 2) ∉ (1, B) && throw(DimensionMismatch(
        "a time matrix needs 1 or $B columns for $B points; got $(size(t, 2))"))
    return nothing
end

function _mixture_epsilon(l, X::AbstractMatrix, t, μ)
    _check_time_columns(t, size(X, 2))
    size(X, 2) == 0 && return similar(X, float(promote_type(eltype(X), eltype(μ), eltype(t))))
    return stack(axes(X, 2), eachcol(X)) do b, x
        _mixture_epsilon(l, x, _mixture_column_time(t, b), μ)
    end
end

# a mixture's time per coordinate for column b: the predictor's blocks spread over coordinates
_ctimes(pred::NoisePredictor, t, b = 1) =
    pred.blocks === nothing ? _mixture_column_time(t, b) : t[pred.blocks.owner, b]
_apply(ad, p::NoisePredictor{<:GaussianMixtureEps}, x, t, ps, st) =
    LuxCore.apply(p.model, p.input(x, p.blocks === nothing ? t : _ctimes(p, t)), ps, st)

function _apply(ad, p::NoisePredictor{<:GaussianMixtureEps}, X::AbstractMatrix, t, ps, st)
    times = p.blocks === nothing ? t : t[p.blocks.owner, :]
    return LuxCore.apply(p.model, p.input(X, times), ps, st)
end
_vec(a, n) = a isa Number ? fill(a, n) : a

"""
    mixture_logdensity(l::GaussianMixtureEps, x, t, ps) -> Real

``\\log p_t(x)`` of the mixture. Used to check that the deterministic RED-Diff field is the
gradient of a smoothed log-density (`Implicit Diffusion Learners.md` §3).
"""
function mixture_logdensity(l::GaussianMixtureEps, x, t, ps)
    p = _mixture_parts(l, x, t, ps.μ)
    m = maximum(p.ℓ)
    twoπ = oftype(m, 2π)
    return m + log(sum(exp.(p.ℓ .- m))) - sum(log.(twoπ .* _vec(p.v, length(x)))) / 2   # the weights are in ℓ
end

# --- the two derivatives the backward pass needs, in closed form -----------------

# Retain the Float64 increment used by the existing difference oracles.
_fd_relative_step(::Type{Float64}) = 1e-6
_fd_relative_step(::Type{T}) where {T} = cbrt(eps(T))

function _fd_step(scale, ::Type{T}) where {T}
    R = typeof(ImplicitSolvers.primal(zero(T)))
    return _fd_relative_step(R) * (one(R) + ImplicitSolvers.primal(scale))
end

# The perturbation uses the input type and the matrix uses the difference type.
function _fd_columns(column, indices, ::Type{T}) where {T}
    n = length(indices)
    n == 0 && return zeros(T, 0, 0)
    first_column = column(first(indices))
    J = Matrix{eltype(first_column)}(undef, length(first_column), n)
    J[:, 1] = first_column
    for (i, j) in enumerate(Iterators.drop(indices, 1))
        J[:, i + 1] = column(j)
    end
    return J
end

"""
    epsilon_jacobian(pred::NoisePredictor, x, t, ps, st) -> Matrix

``\\partial\\varepsilon_\\theta/\\partial x`` at ``(x, t)``. The generic method uses central finite
differences (``O(n)`` forward passes; fine for small ``n``), or the predictor's AD backend when it
has one (`ad = …`); closed-form predictors override it.
For an exact score the matrix is **symmetric** — it is ``-\\sigma_t`` times a Hessian of
``\\log p_t`` — and the backward pass does not assume that, because a learned network's is not.
"""
function epsilon_jacobian(pred::NoisePredictor, x, t, ps, st)
    t = _times(pred, x, t)
    _ondevice(pred) && return _back(pred, epsilon_jacobian(_local(pred), _to(pred, x), _to(pred, t), ps, st))
    pred.ad === nothing || return _ad_jacobian(pred.ad, pred, x, t, ps, st)
    n = length(x)
    T = float(eltype(x))
    return _fd_columns(1:n, T) do i
        h = _fd_step(abs(x[i]), T)
        e = zeros(T, n)
        e[i] = h
        fp, _ = epsilon(pred, x .+ e, t, ps, st)
        fm, _ = epsilon(pred, x .- e, t, ps, st)
        return vec(fp .- fm) ./ (2h)
    end
end

# exact:  ∂ε/∂x = σ_t [ I/v_t - Σ_j γ_j u_j (u_j - ū)ᵀ ],  ū = Σ_j γ_j u_j   (symmetric for one
# noise level; with noise blocks σ and v are per coordinate, σ scales the rows)
function epsilon_jacobian(pred::NoisePredictor{<:GaussianMixtureEps}, x, t, ps, st)
    p = _mixture_parts(pred.model, x, _ctimes(pred, _times(pred, x, t)), ps.μ)
    ū = p.U * p.γ
    n = length(x)
    return p.sg .* (Matrix(Diagonal(1 ./ _vec(p.v, n))) .- (p.U .* p.γ') * (p.U .- ū)')
end

"""
    epsilon_jacobian_block(pred::NoisePredictor, X, t, ps, st, idx, w) -> Matrix

The block ``\\sum_b w_b\\,\\partial\\varepsilon_\\theta(x_b, t)_{I}/\\partial x_{b,I}`` of the input
Jacobian on the coordinates ``I`` = `idx`, summed over the columns ``x_b`` of `X` (a vector is
one column) with weights `w`. This is what the implicit solver needs: the Jacobian of the field
on the **free** coordinates only, for all nodes of one noise level at once.

The cost grows with `length(idx)`, not with the dimension: central differences along `idx`
(``2|I|`` batched forward passes) without a backend; one AD Jacobian of a map
``\\mathbb R^{|I|}\\to\\mathbb R^{|I|}`` with one (``|I|`` JVPs or VJPs, whichever the backend does);
closed form for [`GaussianMixtureEps`](@ref); ``|I|`` Hessian-vector products for an
[`EnergyNetwork`](@ref).
"""
function epsilon_jacobian_block(pred::NoisePredictor, X, t, ps, st, idx, w)
    t = _times(pred, X, t)
    _ondevice(pred) && return _back(pred, epsilon_jacobian_block(_local(pred), _to(pred, X), _to(pred, t), ps, st, idx, _to(pred, w)))
    pred.ad === nothing || return _ad_jacobian_block(pred.ad, pred, X, t, ps, st, idx, w)
    n = size(X, 1)
    T = float(eltype(X))
    f(Y) = (reshape(first(epsilon(pred, Y, t, ps, st)), n, :) * w)[idx]
    return _fd_columns(idx, T) do j
        h = _fd_step(maximum(abs, view(X, j, :)), T)
        Xp = float.(copy(X)); Xm = float.(copy(X))
        Xp[j, :] .+= h; Xm[j, :] .-= h
        return (f(Xp) .- f(Xm)) ./ (2h)
    end
end

_ad_jacobian_block(ad, pred, X, t, ps, st, idx, w) = throw(ArgumentError(
    "ad = $(ad) given, but no extension implements it: load DifferentiationInterface (and the backend package)."))

# exact, column by column:  σ_t [ I/v_t - (U_I .* γ')(U_I .- ū_I)ᵀ ]
function epsilon_jacobian_block(pred::NoisePredictor{<:GaussianMixtureEps}, X, t, ps, st, idx, w)
    k, n = length(idx), size(X, 1)
    J = zeros(eltype(float(X)), k, k)
    t = _times(pred, X, t)
    for (b, x) in enumerate(eachcol(reshape(X, n, :)))
        p = _mixture_parts(pred.model, x, _ctimes(pred, t, b), ps.μ)
        UI = p.U[idx, :]
        ūI = UI * p.γ
        J .+= w[b] .* _vec(p.sg, n)[idx] .* (Matrix(Diagonal(1 ./ _vec(p.v, n)[idx])) .- (UI .* p.γ') * (UI .- ūI)')
    end
    return J
end

"""
    epsilon_vjp_input(pred::NoisePredictor, X, t, ps, st, W) -> X̄

The input vector–Jacobian product ``\\bar x_b = (\\partial\\varepsilon_\\theta(x_b,t)/\\partial x_b)^\\top W_b``,
column by column, shaped like `X`. The adjoint needs it once per noise level for the cotangent
of the clamped inputs ([`prior_vjp`](@ref)). Through the predictor's AD backend when it has one,
in closed form for [`GaussianMixtureEps`](@ref), and from the finite-difference Jacobian otherwise.
"""
function epsilon_vjp_input(pred::NoisePredictor, X, t, ps, st, W)
    t = _times(pred, X, t)
    _ondevice(pred) && return _back(pred, epsilon_vjp_input(_local(pred), _to(pred, X), _to(pred, t), ps, st, _to(pred, W)))
    pred.ad === nothing || return _ad_vjp_input(pred.ad, pred, X, t, ps, st, W)
    X̄ = similar(X, float(promote_type(eltype(X), eltype(W))))
    for (b, (x̄, x, w)) in enumerate(zip(eachcol(reshape(X̄, size(X, 1), :)), eachcol(reshape(X, size(X, 1), :)),
                         eachcol(reshape(W, size(X, 1), :))))
        x̄ .= epsilon_jacobian(pred, collect(x), _column_time(t, b), ps, st)' * w
    end
    return X̄
end

# Preserve block times as a single column; unblocked scalar times stay scalar.
_column_time(t::Number, b) = t
_column_time(t::AbstractVector, b) = t
_column_time(t::AbstractMatrix, b) = t[:, b:b]

_ad_vjp_input(ad, pred, X, t, ps, st, W) = throw(ArgumentError(
    "ad = $(ad) given, but no extension implements it: load DifferentiationInterface (and the backend package)."))

# exact:  Jᵀw = (σ ⊙ w)/v - (U .- ū)(γ .* Uᵀ(σ ⊙ w))
function epsilon_vjp_input(pred::NoisePredictor{<:GaussianMixtureEps}, X, t, ps, st, W)
    X̄ = similar(X, float(promote_type(eltype(X), eltype(W))))
    t = _times(pred, X, t)
    for (b, (x̄, x, w)) in enumerate(zip(eachcol(reshape(X̄, size(X, 1), :)), eachcol(reshape(X, size(X, 1), :)),
                                         eachcol(reshape(W, size(X, 1), :))))
        p = _mixture_parts(pred.model, x, _ctimes(pred, t, b), ps.μ)
        sw = p.sg .* w
        x̄ .= sw ./ p.v .- (p.U .- p.U * p.γ) * (p.γ .* (p.U' * sw))
    end
    return X̄
end

# exact:  J v = σ ⊙ [ v/v_t - U (γ .* (U .- ū)ᵀ v) ]
function epsilon_jvp_input(pred::NoisePredictor{<:GaussianMixtureEps}, X, t, ps, st, V)
    Ẋ = similar(X, float(promote_type(eltype(X), eltype(V))))
    t = _times(pred, X, t)
    for (b, (ẋ, x, v)) in enumerate(zip(eachcol(reshape(Ẋ, size(X, 1), :)), eachcol(reshape(X, size(X, 1), :)),
                                        eachcol(reshape(V, size(X, 1), :))))
        p = _mixture_parts(pred.model, x, _ctimes(pred, t, b), ps.μ)
        ẋ .= p.sg .* (v ./ p.v .- p.U * (p.γ .* ((p.U .- p.U * p.γ)' * v)))
    end
    return Ẋ
end

"""
    epsilon_jvp_input(pred::NoisePredictor, X, t, ps, st, V) -> Ẋ

The input Jacobian-vector product ``\\dot x_b = (\\partial\\varepsilon_\\theta(x_b,t)/\\partial x_b)\\,V_b``,
column by column, shaped like `X`. The matrix-free solver ([`KrylovSolve`](@ref)) needs one per
noise level and Krylov step ([`prior_jvp`](@ref)). In forward mode through the predictor's AD
backend when it has one; in closed form for [`GaussianMixtureEps`](@ref) and an
[`EnergyNetwork`](@ref); otherwise, and for reverse-only
backends such as Zygote, by one central difference along `V` (two batched forward passes,
accurate to about ``10^{-8}`` relative).
"""
function epsilon_jvp_input(pred::NoisePredictor, X, t, ps, st, V)
    t = _times(pred, X, t)
    _ondevice(pred) && return _back(pred, epsilon_jvp_input(_local(pred), _to(pred, X), _to(pred, t), ps, st, _to(pred, V)))
    pred.ad === nothing || return _ad_jvp_input(pred.ad, pred, X, t, ps, st, V)
    return _fd_jvp_input(pred, X, t, ps, st, V)
end

# backends with no forward mode, or no extension for it: a directional difference
_ad_jvp_input(ad, pred, X, t, ps, st, V) = _fd_jvp_input(pred, X, t, ps, st, V)

function _fd_jvp_input(pred, X, t, ps, st, V)
    T = float(promote_type(eltype(X), eltype(V)))
    nv = ImplicitSolvers.primal(maximum(abs, V))
    iszero(nv) && all(iszero, V) && return zero(T.(X))
    h = _fd_step(maximum(abs, X), T) / (iszero(nv) ? one(nv) : nv)
    fp, _ = epsilon(pred, X .+ h .* reshape(V, size(X)), t, ps, st)
    fm, _ = epsilon(pred, X .- h .* reshape(V, size(X)), t, ps, st)
    return reshape((fp .- fm) ./ (2h), size(X))
end


"""
    epsilon_vjp_params(pred::NoisePredictor, x, t, ps, st, w) -> ps̄

The vector–Jacobian product ``w^\\top\\,\\partial\\varepsilon_\\theta(x,t)/\\partial\\theta``, shaped
like `ps`. This is the one place the backward pass needs a derivative *with respect to the
network's parameters*.

- Closed-form predictors define it directly (e.g. [`GaussianMixtureEps`](@ref)).
- Any other model gets it from an **AD backend chosen by the user**: build the predictor with
  `NoisePredictor(model, schedule; ad = AutoZygote())` (or `AutoEnzyme()`, `AutoMooncake()`,
  `AutoForwardDiff()`, … — any `ADTypes` backend) and load `DifferentiationInterface` together
  with the backend package. This package itself depends on none of them.

Without either, it throws.
"""
function epsilon_vjp_params(pred::NoisePredictor, x, t, ps, st, w)
    t = _times(pred, x, t)
    _ondevice(pred) && return epsilon_vjp_params(_local(pred), _to(pred, x), _to(pred, t), ps, st, _to(pred, w))
    return _ad_vjp_params(pred.ad, pred, x, t, ps, st, w)
end

_ad_vjp_params(::Nothing, pred, x, t, ps, st, w) = throw(ArgumentError(
    "epsilon_vjp_params needs w'∂ε/∂θ for $(typeof(pred.model)). Construct the predictor with an AD " *
    "backend, e.g. NoisePredictor(model, schedule; ad = AutoZygote()), and load DifferentiationInterface " *
    "and the backend package."))
_ad_vjp_params(ad, pred, x, t, ps, st, w) = throw(ArgumentError(
    "ad = $(ad) given, but no extension implements it: load DifferentiationInterface (and the backend package)."))

# input Jacobian through the chosen AD backend; the extension adds the method
_ad_jacobian(ad, pred, x, t, ps, st) = throw(ArgumentError(
    "ad = $(ad) given, but no extension implements it: load DifferentiationInterface (and the backend package)."))

# exact:  (∂ε/∂μ_j)ᵀ w = α ⊙ γ_j [ -(σ ⊙ w)/v + u_j (u_j - ū)ᵀ (σ ⊙ w) ]
function epsilon_vjp_params(pred::NoisePredictor{<:GaussianMixtureEps}, x, t, ps, st, w)
    return (μ = _mixture_vjp(pred.model, x, _ctimes(pred, _times(pred, x, t)), ps.μ, vec(w)),)
end

function epsilon_vjp_params(pred::NoisePredictor{<:GaussianMixtureEps}, X::AbstractMatrix, t, ps, st, W)
    t = _times(pred, X, t)
    _check_time_columns(t, size(X, 2))
    size(X, 2) == 0 && return (μ = fill!(similar(ps.μ, float(promote_type(eltype(X), eltype(ps.μ), eltype(t), eltype(W)))), 0),)
    ws = eachcol(reshape(W, size(X)))
    G = sum(zip(axes(X, 2), eachcol(X), ws)) do (b, x, w)
        _mixture_vjp(pred.model, x, _ctimes(pred, t, b), ps.μ, w)
    end
    return (μ = G,)
end

function _mixture_vjp(l, x, t, μ, w)
    p = _mixture_parts(l, x, t, μ)
    ū = p.U * p.γ
    sw = p.sg .* w
    c = (p.U .- ū)' * sw                              # (u_j - ū)ᵀ (σ ⊙ w), one per component
    return p.a .* ((.-sw ./ p.v) .* p.γ' .+ p.U .* (p.γ .* c)')
end
