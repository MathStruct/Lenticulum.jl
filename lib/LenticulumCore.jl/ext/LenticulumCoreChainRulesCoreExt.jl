module LenticulumCoreChainRulesCoreExt
using LenticulumCore: LenticulumCore, GaussianBelief, SmallCholesky, belief_cov, belief_mean, stop_gradient
using ChainRulesCore: ChainRulesCore, AbstractZero, HasReverseMode, NoTangent, ProjectTo, RuleConfig, Tangent, ZeroTangent,
    rrule_via_ad, unthunk
using LinearAlgebra: LinearAlgebra, Adjoint, Diagonal, PosDefException, Symmetric, Transpose, UpperTriangular, diag, issuccess, logdet, tril, triu
ChainRulesCore.@non_differentiable LenticulumCore._trainable_indices(ps, freeze)
ChainRulesCore.@non_differentiable LenticulumCore.offset_tree(ps)
ChainRulesCore.@non_differentiable LenticulumCore._flatlen(ps)
ChainRulesCore.@non_differentiable LenticulumCore._nearly_symmetric(M)
ChainRulesCore.@non_differentiable LenticulumCore.isproper(b)
ChainRulesCore.@non_differentiable LenticulumCore._precision_isproper(M)
ChainRulesCore.@non_differentiable LenticulumCore._small_isposdef(A)
ChainRulesCore.@non_differentiable LenticulumCore._well_conditioned_cholesky(C, A)
ChainRulesCore.@non_differentiable LenticulumCore._compute_eltype(default, inputs...)
ChainRulesCore.@non_differentiable LenticulumCore._zeros_like(x, T, dims...)
ChainRulesCore.@non_differentiable LenticulumCore._identity(prototype, T, n)
# The decompositions of an extended Gaussian are of values: their outputs are constants of the
# constant-rank formulas, which carry the derivative (`extended_gaussian.jl`, P4; before P4 the
# basis `_complement` was held fixed, P23).
ChainRulesCore.@non_differentiable LenticulumCore._values(X)
ChainRulesCore.@non_differentiable LenticulumCore._value_eigen(S)
ChainRulesCore.@non_differentiable LenticulumCore._value_svd(M)
ChainRulesCore.@non_differentiable LenticulumCore._check_psd(S, what)
ChainRulesCore.@non_differentiable LenticulumCore._scale(λ)
ChainRulesCore.@non_differentiable LenticulumCore._logsum(λ)
ChainRulesCore.@non_differentiable LenticulumCore._check_constant_rank(X, Δ, scale, what)
# d(M⁻¹) = -M⁻¹ dM M⁻¹ (P23: `inv(::Cholesky)` has no Zygote rule). `_chol` factors (M + Mᵀ)/2, so
# only the symmetric part of the tangent reaches the result.
function ChainRulesCore.rrule(::typeof(LenticulumCore._spd_inv), M, name)
    P = LenticulumCore._spd_inv(M, name)
    function spd_inv_pullback(dP)
        D = unthunk(dP)
        D isa AbstractZero && return NoTangent(), ZeroTangent(), NoTangent()
        G = -(P' * D * P')
        return NoTangent(), (G + G') / 2, NoTangent()
    end
    return P, spd_inv_pullback
end
# Gathering arrays into a stack: the cotangent of each is its slice. On CUDA the gathering is a kernel over pointers, which no reverse mode can read (I33).
function ChainRulesCore.rrule(::typeof(LenticulumCore._stack_gather), xs::AbstractVector{<:AbstractArray})
    sizes = ntuple(_ -> Colon(), ndims(first(xs)))
    gather_pullback(Δ) = (S = unthunk(Δ); (NoTangent(), S isa AbstractZero ? S : [S[sizes..., i] for i in eachindex(xs)]))
    return LenticulumCore._stack_gather(xs), gather_pullback
end

function ChainRulesCore.rrule(::typeof(LenticulumCore._normalised_logweights), weights)
    y = LenticulumCore._normalised_logweights(weights)
    function back(dy)
        D = unthunk(dy)
        D isa AbstractZero && return NoTangent(), ZeroTangent()
        all(>(0),weights) || throw(ArgumentError(
            "normalised log-weight derivatives require strictly positive weights; support-boundary derivatives are undefined"))
        # ∂ log(wᵢ/Σw)/∂wⱼ = δᵢⱼ/wᵢ − 1/Σw, so the pullback is (Dⱼ − pⱼ ΣD)/wⱼ with p = w/Σw.
        # Form the cancelling numerator first: ΣD/Σw overflows for tiny w (LP-019 item 7).
        # Where pⱼ underflows (wⱼ ≪ max w) that loses 1/Σw, so use Dⱼ/wⱼ − ΣD/Σw there, which
        # is then safe because Σw ≥ max w is not small (LP-019 review).
        # The rule is linear in D: scale D by its largest entry so that ΣD cannot overflow,
        # and multiply back at the end (LP-019 third review).
        Dm = maximum(abs, D)
        iszero(Dm) && return NoTangent(), zero(D) ./ weights
        Ds = D ./ Dm
        m = maximum(weights)
        s = sum(weights ./ m)
        p = (weights ./ m) ./ s
        SD = sum(Ds)
        tiny = p .< floatmin(float(eltype(weights)))
        return NoTangent(), Dm .* ifelse.(tiny, Ds ./ weights .- (SD / m) / s, (Ds .- p .* SD) ./ weights)
    end
    return y, back
end
# θ rebuilt into the parameter tree (I1): the cotangent of each leaf is added into its slice of
# one vector. Zygote through `_rebuild` mapped over the tree's tuples with its generic adjoints,
# compiled for every tree type (a graph-wide tree changes type with every structure: 3.7 s of the
# 7.4 s that a Zygote replay compiled on a new 31-factor chain). On the top-level call only: a rule
# on `_rebuild` would apply at every level and give a cotangent as long as θ per subtree.
function ChainRulesCore.rrule(::typeof(LenticulumCore._unflatten), θ, offs, like)
    y = LenticulumCore._unflatten(θ, offs, like)
    function unflatten_pullback(Δ)
        Δ = unthunk(Δ)
        Δ isa AbstractZero && return NoTangent(), ZeroTangent(), NoTangent(), NoTangent()
        # The element type the plain pullbacks give: θ's promoted with the cotangents' (review of
        # I1, Codex finding 3).
        T = _cotangent_type(eltype(θ), offs, Δ)
        dθ = fill!(similar(θ, T), 0)
        _scatter!(dθ, offs, Δ)
        return NoTangent(), dθ, NoTangent(), NoTangent()
    end
    return y, unflatten_pullback
end
# The other direction (Q57): each leaf gets its slice of the vector's cotangent, instead of generic
# adjoints for every level of the tree. For host trees; a tree with a device leaf keeps those.
function ChainRulesCore.rrule(::typeof(LenticulumCore._flatten_active_tree), leaf::Union{Nothing,Number,Array}, x)
    y = LenticulumCore._flatten_active_tree(leaf, x)
    function flatten_pullback(Δ)
        Δ = unthunk(Δ)
        Δ isa AbstractZero && return NoTangent(), NoTangent(), ZeroTangent()
        length(Δ) == length(y) || throw(DimensionMismatch("a cotangent of length $(length(Δ)) for a flat vector of length $(length(y))"))
        return NoTangent(), NoTangent(), _slice_cotangent(Δ, LenticulumCore.offset_tree(x), x)
    end
    return y, flatten_pullback
end
_slice_cotangent(Δ, o::Int, x::Number) = ProjectTo(x)(Δ[o])
_slice_cotangent(Δ, o::Int, x::AbstractArray) =
    isempty(x) ? ZeroTangent() : ProjectTo(x)(reshape(Δ[o:(o + length(x) - 1)], size(x)))
function _slice_cotangent(Δ, o::Union{NamedTuple,Tuple}, x)
    isempty(x) && return NoTangent()
    d = map((oi, xi) -> _slice_cotangent(Δ, oi, xi), values(o), values(x))
    return x isa NamedTuple ? Tangent{typeof(x)}(; NamedTuple{keys(x)}(d)...) : Tangent{typeof(x)}(d...)
end
# I30, step 2: the same rebuild, boxed. The pullback unboxes the cotangent of the box (a
# `Tangent{_Erased}`, a `NamedTuple` `(tree = Δ,)`, or a zero) and calls `_unflatten`'s rule above.
# The call goes through a barrier so that the pullback closure's captures are inferred as `Any`,
# not as the tree's type: the rule is compiled once for all structures.
function ChainRulesCore.rrule(::typeof(LenticulumCore._unflatten_erased), θ, offs::LenticulumCore._Erased, like::LenticulumCore._Erased)
    y, back = _unflatten_barrier(θ, offs.tree, like.tree)
    function unflatten_erased_pullback(Δ)
        Δ = unthunk(Δ)
        Δ isa AbstractZero && return NoTangent(), ZeroTangent(), NoTangent(), NoTangent()
        d = _erased_cotangent(Δ, like)
        return NoTangent(), back(d)[2], NoTangent(), NoTangent()
    end
    return LenticulumCore._Erased(y), LenticulumCore._ErasedPullback(unflatten_erased_pullback)
end
@noinline function _unflatten_barrier(θ, @nospecialize(offs), @nospecialize(like))
    return ChainRulesCore.rrule(LenticulumCore._unflatten, θ, offs, like)
end
# The cotangent of a box: `Tangent{_Erased}`, a `NamedTuple` `(tree = Δ,)`, or the tree's own
# cotangent when the caller handed it over directly. A direct cotangent of a primal that is
# itself a one-field NamedTuple named `tree` has the same shape as the box: unwrap only
# when the primal is not of that shape, or when the cotangent nests one `tree` level deeper
# than the primal (LC-L3).
function _erased_cotangent(@nospecialize(Δ), @nospecialize(like))
    Δ = unthunk(Δ)
    Δ isa AbstractZero && return Δ
    Δ isa Tangent && (Δ = ChainRulesCore.backing(Δ))
    primal = like isa LenticulumCore._Erased ? like.tree : like
    if Δ isa NamedTuple && length(Δ) == 1 && haskey(Δ, :tree)
        (!_is_tree_field(primal) || _tree_levels(Δ) > _tree_levels(primal)) && return unthunk(Δ.tree)
    end
    return Δ
end
_is_tree_field(@nospecialize(x)) = x isa NamedTuple && length(x) == 1 && haskey(x, :tree)
function _tree_levels(@nospecialize(x))
    x = _tree_backing(unthunk(x))
    return _is_tree_field(x) ? 1 + _tree_levels(x.tree) : 0
end
_tree_backing(@nospecialize(x)) = x isa Tangent ? ChainRulesCore.backing(x) : x
# `@nospecialize`: the walks are compiled once, not per tree type.
function _cotangent_type(T, @nospecialize(o), @nospecialize(Δ))
    Δ = unthunk(Δ)
    (Δ === nothing || Δ isa AbstractZero) && return T
    o isa Int && return promote_type(T, eltype(Δ))
    d = _backing(Δ)
    for i in 1:length(o)
        T = _cotangent_type(T, o[i], _component(d, o, i))
    end
    return T
end
function _scatter!(dθ, @nospecialize(o), @nospecialize(Δ))
    Δ = unthunk(Δ)
    (Δ === nothing || Δ isa AbstractZero) && return nothing
    if o isa Int
        view(dθ, o:(o + length(Δ) - 1)) .+= (Δ isa Number ? Δ : vec(Δ))
        return nothing
    end
    d = _backing(Δ)
    for i in 1:length(o)
        _scatter!(dθ, o[i], _component(d, o, i))
    end
    return nothing
end
_backing(@nospecialize(Δ)) = Δ isa Tangent ? ChainRulesCore.backing(Δ) : Δ
# The cotangent of field `i`: by position when the cotangent has the tree's fields in order (the
# usual case, so that a wide tree is not searched by name per field: review of I1, Codex finding 5),
# by name when it has some fields only (a `Tangent` built with keywords).
function _component(@nospecialize(d), @nospecialize(o), i)
    o isa NamedTuple || return d[i]
    d isa NamedTuple && length(d) == length(o) && keys(d)[i] === keys(o)[i] && return d[i]
    k = keys(o)[i]
    return hasproperty(d, k) ? getproperty(d, k) : nothing
end
ChainRulesCore.rrule(::typeof(stop_gradient), x) =
    (x, _ -> (NoTangent(), ZeroTangent()))
function ChainRulesCore.rrule(::typeof(belief_cov), b::GaussianBelief)
    C = belief_cov(b)
    function back(dC)
        dC = unthunk(dC)
        dC isa AbstractZero && return NoTangent(), ZeroTangent()
        # Forward evaluation inverts the symmetric part of Λ, so its cotangent is symmetric too.
        G = -(C' * dC * C')
        return NoTangent(), Tangent{typeof(b)}(;η=ZeroTangent(),Λ=(G + G') / 2)
    end
    return C, back
end
# The fused `_mean_cov` differentiates as its two parts would (I18).
function ChainRulesCore.rrule(config::RuleConfig{>:HasReverseMode},
                             ::typeof(LenticulumCore._mean_cov), b::GaussianBelief)
    μ, back_μ = rrule_via_ad(config, belief_mean, b)
    Σ, back_Σ = rrule_via_ad(config, belief_cov, b)
    function back(dy)
        dy = unthunk(dy)
        dy isa AbstractZero && return NoTangent(), ZeroTangent()
        dμ, dΣ = unthunk(dy[1]), unthunk(dy[2])
        gμ = dμ isa AbstractZero ? ZeroTangent() : back_μ(dμ)[2]
        gΣ = dΣ isa AbstractZero ? ZeroTangent() : back_Σ(dΣ)[2]
        return NoTangent(), gμ + gΣ
    end
    return (μ, Σ), back
end
function ChainRulesCore.rrule(config::RuleConfig{>:HasReverseMode},
                             ::typeof(LenticulumCore.straight_through), f, s, x)
    _, back = rrule_via_ad(config, s, x)
    return f(x), dy -> (NoTangent(), NoTangent(), NoTangent(), back(dy)[2])
end

# ---------------------------------------------------------------------------
# Reverse-mode rules for `SmallCholesky` (Q28).
# ---------------------------------------------------------------------------

# Given upper Cholesky factor U (U'U = S, S symmetric) and cotangent dU (only upper triangle
# active), return the symmetric cotangent G = ∂ℓ/∂S = U⁻¹ Q U⁻ᵀ where Q_ij = P_ij/2 (i<j),
# Q_ii = P_ii/2 for P = triu(dU) * U'.
function _small_cholesky_sym_grad(U::Matrix{T}, dU) where {T<:Union{Float32,Float64}}
    n = size(U, 1)
    n == 0 && return zeros(T, 0, 0)
    Uu = UpperTriangular(U)
    P = triu(Matrix(dU)) * Uu'
    Q = zeros(promote_type(T, eltype(P)), n, n)
    @inbounds for j in 1:n
        Q[j, j] = P[j, j] / 2
        for i in 1:j-1
            v = P[i, j] / 2
            Q[i, j] = v
            Q[j, i] = v
        end
    end
    Y = Uu \ Q
    G = Uu \ Y'
    return (G + G') / 2
end

function _extract_small_chol_factors(dC)
    dC = unthunk(dC)
    dC isa AbstractZero && return nothing
    b = dC isa Tangent ? ChainRulesCore.backing(dC) : dC
    f = hasproperty(b, :factors) ? unthunk(getproperty(b, :factors)) : ZeroTangent()
    return f isa AbstractZero ? nothing : f
end

function _upper_triangle_grad(G::AbstractMatrix)
    n = size(G, 1)
    M = zeros(eltype(G), n, n)
    @inbounds for j in 1:n
        M[j, j] = G[j, j]
        for i in 1:j-1
            M[i, j] = G[i, j] + G[j, i]
        end
    end
    return M
end

function _lower_triangle_grad(G::AbstractMatrix)
    n = size(G, 1)
    M = zeros(eltype(G), n, n)
    @inbounds for j in 1:n
        M[j, j] = G[j, j]
        for i in j+1:n
            M[i, j] = G[i, j] + G[j, i]
        end
    end
    return M
end

function _dense_cotangent(D)
    D = unthunk(D)
    D isa AbstractZero && return nothing
    if D isa Tangent
        b = ChainRulesCore.backing(D)
        isempty(b) && return nothing
        if hasproperty(b, :data)
            return _dense_cotangent(getproperty(b, :data))
        elseif hasproperty(b, :parent)
            inner = _dense_cotangent(getproperty(b, :parent))
            inner === nothing && return nothing
            D isa Tangent{<:Adjoint} && return Matrix(inner')
            D isa Tangent{<:Transpose} && return Matrix(transpose(inner))
            return inner
        end
    end
    return Matrix(D)
end

function ChainRulesCore.rrule(::typeof(LenticulumCore._small_cholesky_sym), M::Matrix{T}; check::Bool = true) where {T<:Union{Float32,Float64}}
    C = LenticulumCore._small_cholesky_sym(M; check)
    U = getfield(C, :factors)
    function back(dC)
        dU = _extract_small_chol_factors(dC)
        dU === nothing && return NoTangent(), ZeroTangent()
        issuccess(C) || throw(PosDefException(getfield(C, :info)))
        return NoTangent(), _small_cholesky_sym_grad(U, dU)
    end
    return C, back
end

function ChainRulesCore.rrule(::typeof(LenticulumCore._small_cholesky), A::Matrix{T}; check::Bool = true) where {T<:Union{Float32,Float64}}
    C = LenticulumCore._small_cholesky(A; check)
    U = getfield(C, :factors)
    function back(dC)
        dU = _extract_small_chol_factors(dC)
        dU === nothing && return NoTangent(), ZeroTangent()
        issuccess(C) || throw(PosDefException(getfield(C, :info)))
        return NoTangent(), _upper_triangle_grad(_small_cholesky_sym_grad(U, dU))
    end
    return C, back
end

function ChainRulesCore.rrule(::typeof(LenticulumCore._small_cholesky), A::Symmetric{T,<:Matrix{T}}; check::Bool = true) where {T<:Union{Float32,Float64}}
    C = LenticulumCore._small_cholesky(A; check)
    U = getfield(C, :factors)
    uplo = A.uplo
    function back(dC)
        dU = _extract_small_chol_factors(dC)
        dU === nothing && return NoTangent(), ZeroTangent()
        issuccess(C) || throw(PosDefException(getfield(C, :info)))
        G = _small_cholesky_sym_grad(U, dU)
        ddata = uplo == 'U' ? _upper_triangle_grad(G) : _lower_triangle_grad(G)
        return NoTangent(), Tangent{typeof(A)}(; data = ddata, uplo = NoTangent())
    end
    return C, back
end

function ChainRulesCore.rrule(::typeof(\), C::SmallCholesky, b::AbstractVector)
    x = C \ b
    proj_b = ProjectTo(b)
    function back(dx)
        D = unthunk(dx)
        D isa AbstractZero && return NoTangent(), ZeroTangent(), ZeroTangent()
        w = C \ D
        dU = -triu(UpperTriangular(getfield(C, :factors)) * (x * w' + w * x'))
        return NoTangent(), Tangent{typeof(C)}(; factors = dU, info = NoTangent()), proj_b(w)
    end
    return x, back
end

function ChainRulesCore.rrule(::typeof(\), C::SmallCholesky, B::AbstractMatrix)
    X = C \ B
    proj_B = ProjectTo(B)
    function back(dX)
        D = unthunk(dX)
        D isa AbstractZero && return NoTangent(), ZeroTangent(), ZeroTangent()
        W = C \ D
        dU = -triu(UpperTriangular(getfield(C, :factors)) * (X * W' + W * X'))
        return NoTangent(), Tangent{typeof(C)}(; factors = dU, info = NoTangent()), proj_B(W)
    end
    return X, back
end

function ChainRulesCore.rrule(::typeof(inv), C::SmallCholesky)
    P = inv(C)
    function back(dP)
        D = unthunk(dP)
        D isa AbstractZero && return NoTangent(), ZeroTangent()
        G = P * (D + D') * P
        dU = -triu(UpperTriangular(getfield(C, :factors)) * G)
        return NoTangent(), Tangent{typeof(C)}(; factors = dU, info = NoTangent())
    end
    return P, back
end

function ChainRulesCore.rrule(::typeof(logdet), C::SmallCholesky)
    y = logdet(C)
    U = getfield(C, :factors)
    function back(dy)
        d = unthunk(dy)
        d isa AbstractZero && return NoTangent(), ZeroTangent()
        dU = Matrix(Diagonal((2 * d) ./ diag(U)))
        return NoTangent(), Tangent{typeof(C)}(; factors = dU, info = NoTangent())
    end
    return y, back
end

function ChainRulesCore.rrule(::typeof(LenticulumCore._triangular_inverse), C::SmallCholesky)
    Li = LenticulumCore._triangular_inverse(C)
    Lm = Matrix(Li)
    function back(dLi)
        D = _dense_cotangent(dLi)
        D === nothing && return NoTangent(), ZeroTangent()
        dU = -triu(Lm * tril(D)' * Lm)
        return NoTangent(), Tangent{typeof(C)}(; factors = dU, info = NoTangent())
    end
    return Li, back
end

function ChainRulesCore.rrule(::typeof(LenticulumCore._lower_matrix), C::SmallCholesky)
    L = LenticulumCore._lower_matrix(C)
    function back(dL)
        D = _dense_cotangent(dL)
        D === nothing && return NoTangent(), ZeroTangent()
        return NoTangent(), Tangent{typeof(C)}(; factors = triu(D'), info = NoTangent())
    end
    return L, back
end

function ChainRulesCore.rrule(::typeof(LenticulumCore._cholesky_pivots), C::SmallCholesky)
    d = LenticulumCore._cholesky_pivots(C)
    function back(dd)
        D = unthunk(dd)
        D isa AbstractZero && return NoTangent(), ZeroTangent()
        return NoTangent(), Tangent{typeof(C)}(; factors = Matrix(Diagonal(D)), info = NoTangent())
    end
    return d, back
end

function ChainRulesCore.rrule(::typeof(Base.getproperty), C::SmallCholesky, s::Symbol)
    y = getproperty(C, s)
    function back(dy)
        if s === :U
            D = _dense_cotangent(dy)
            D === nothing && return NoTangent(), ZeroTangent(), NoTangent()
            return NoTangent(), Tangent{typeof(C)}(; factors = triu(D), info = NoTangent()), NoTangent()
        elseif s === :L
            D = _dense_cotangent(dy)
            D === nothing && return NoTangent(), ZeroTangent(), NoTangent()
            return NoTangent(), Tangent{typeof(C)}(; factors = triu(D'), info = NoTangent()), NoTangent()
        elseif s === :factors
            D = _dense_cotangent(dy)
            D === nothing && return NoTangent(), ZeroTangent(), NoTangent()
            return NoTangent(), Tangent{typeof(C)}(; factors = triu(D), info = NoTangent()), NoTangent()
        else
            return NoTangent(), ZeroTangent(), NoTangent()
        end
    end
    return y, back
end
end
