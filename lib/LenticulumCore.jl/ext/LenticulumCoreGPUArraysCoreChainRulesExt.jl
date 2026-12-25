module LenticulumCoreGPUArraysCoreChainRulesExt
using LenticulumCore: LenticulumCore as LC
using GPUArraysCore: AbstractGPUArray
using ChainRulesCore: ChainRulesCore, AbstractZero, NoTangent, ProjectTo, Tangent, ZeroTangent, unthunk
using LinearAlgebra: Diagonal, PosDefException, Symmetric, diag, issuccess, logdet

function ChainRulesCore.rrule(::typeof(LC._on_device), prototype::AbstractGPUArray, x::AbstractArray)
    y = LC._on_device(prototype, x)
    project = LC._device_leaf(x) === nothing ? ProjectTo(x) : nothing
    function back(dy)
        Δ = unthunk(dy)
        Δ isa AbstractZero && return NoTangent(), NoTangent(), Δ
        leaf = LC._device_leaf(x)
        dx = if leaf !== nothing
            LC._on_device(leaf, Δ)
        else
            project(LC._host_values(Δ))
        end
        return NoTangent(), NoTangent(), dx
    end
    return y, back
end

function ChainRulesCore.rrule(::typeof(LC._on_device), prototype::AbstractGPUArray, x::Diagonal)
    y = LC._on_device(prototype, x)
    _, back = ChainRulesCore.rrule(LC._on_device, prototype, x.diag)
    function diagonal_back(dy)
        Δ = unthunk(dy)
        Δ isa AbstractZero && return NoTangent(), NoTangent(), Δ
        _, _, dx = back(Δ isa Tangent ? unthunk(Δ.diag) : LC._device_diag(Δ))
        return NoTangent(), NoTangent(), Tangent{typeof(x)}(; diag = dx)
    end
    return y, diagonal_back
end

function ChainRulesCore.rrule(::typeof(LC._matrix), x::Diagonal{T,<:AbstractGPUArray}) where {T}
    y = LC._matrix(x)
    function matrix_diag_back(dy)
        Δ = unthunk(dy)
        Δ isa AbstractZero && return NoTangent(), Δ
        return NoTangent(), Tangent{typeof(x)}(; diag = LC._device_diag(Δ))
    end
    return y, matrix_diag_back
end

# Device diagonal moments must return a structural diagonal cotangent, consistent
# with the elementwise mean/logdet paths and direct diagonal field reads.
function ChainRulesCore.rrule(::typeof(LC.belief_cov),
        b::LC.GaussianBelief{<:AbstractGPUArray,<:Diagonal{T,<:AbstractGPUArray}}) where {T}
    C = LC.belief_cov(b)
    function back(dC)
        dC = unthunk(dC)
        dC isa AbstractZero && return NoTangent(), ZeroTangent()
        d = dC isa Tangent ? unthunk(dC.diag) : diag(dC)
        return NoTangent(), Tangent{typeof(b)}(;η=ZeroTangent(),
            Λ=Tangent{typeof(b.Λ)}(;diag=.-d ./ abs2.(b.Λ.diag)))
    end
    return C, back
end

# --- The device Cholesky factorisation --------------------------------------------------------
# The factorisation and its solves write into arrays (or call cuSOLVER), which Zygote cannot follow. As for the
# `SmallCholesky` of the host (LenticulumCoreChainRulesCoreExt), the cotangent of a factorisation is that of its
# factor, here the lower one: A = L Lᵀ. All operations are device kernels and device products.
_lower(A) = (n = size(A, 1); ifelse.((1:n) .>= reshape(1:n, 1, n), A, zero(eltype(A))))
_half_lower(A) = (n = size(A, 1); r = 1:n; c = reshape(r, 1, n); ifelse.(r .> c, A, ifelse.(r .== c, A ./ 2, zero(eltype(A)))))
# A symmetric cotangent G on the triangle that was read: both entries of a pair fall on it.
function _on_triangle(G, uplo)
    n = size(G, 1); r = 1:n; c = reshape(r, 1, n)
    inside = uplo == 'U' ? (<) : (>)
    return ifelse.(inside.(r, c), G .+ transpose(G), ifelse.(r .== c, G, zero(eltype(G))))
end
_factor_tangent(C, dL) = Tangent{typeof(C)}(; L = dL, info = NoTangent())
function _factor_cotangent(dC)
    dC = unthunk(dC)
    dC isa AbstractZero && return nothing
    b = dC isa Tangent ? ChainRulesCore.backing(dC) : dC
    dL = hasproperty(b, :L) ? unthunk(b.L) : nothing
    return dL isa AbstractZero ? nothing : dL
end

# Ā = sym(L⁻ᵀ Φ(Lᵀ L̄) L⁻¹), Φ the lower triangle with half its diagonal.
function ChainRulesCore.rrule(::typeof(LC._symmetric_cholesky), A::AbstractGPUArray{T,2}; check = true) where {T}
    C = LC._symmetric_cholesky(A; check)
    function back(dC)
        dL = _factor_cotangent(dC)
        dL === nothing && return NoTangent(), ZeroTangent()
        issuccess(C) || throw(PosDefException(C.info))
        L = C.L
        X = LC._device_triangular_solve(L, _half_lower(transpose(L) * _lower(dL)), true)     # L⁻ᵀ Φ
        G = LC._device_triangular_solve(L, copy(transpose(X)), true)                         # (L⁻ᵀ Φ L⁻¹)ᵀ
        return NoTangent(), _on_triangle((G .+ transpose(G)) ./ 2, 'U')
    end
    return C, back
end
function ChainRulesCore.rrule(::typeof(\), C::LC.DeviceCholesky, B::AbstractVecOrMat)
    X = C \ B
    function back(dX)
        D = unthunk(dX)
        D isa AbstractZero && return NoTangent(), ZeroTangent(), ZeroTangent()
        W = C \ D
        # a right-hand side from the host gets its cotangent there
        dB = LC._device_leaf(B) === nothing ? ProjectTo(B)(LC._host_values(W)) : W
        return NoTangent(), _factor_tangent(C, .-_lower((X * transpose(W) .+ W * transpose(X)) * C.L)), dB
    end
    return X, back
end
function ChainRulesCore.rrule(::typeof(inv), C::LC.DeviceCholesky)
    P = inv(C)
    function back(dP)
        D = unthunk(dP)
        D isa AbstractZero && return NoTangent(), ZeroTangent()
        S = LC._matrix(D)
        return NoTangent(), _factor_tangent(C, .-_lower(P * (S .+ transpose(S)) * P * C.L))
    end
    return P, back
end
function ChainRulesCore.rrule(::typeof(logdet), C::LC.DeviceCholesky)
    y = logdet(C)
    function back(dy)
        d = unthunk(dy)
        d isa AbstractZero && return NoTangent(), ZeroTangent()
        return NoTangent(), _factor_tangent(C, LC._matrix(Diagonal(eltype(C)(2d) ./ LC._device_diag(C.L))))
    end
    return y, back
end
function ChainRulesCore.rrule(::typeof(LC._triangular_inverse), C::LC.DeviceCholesky)
    Li = LC._triangular_inverse(C)
    function back(dLi)
        D = unthunk(dLi)
        D isa AbstractZero && return NoTangent(), ZeroTangent()
        return NoTangent(), _factor_tangent(C, .-_lower(transpose(Li) * _lower(LC._matrix(D)) * transpose(Li)))
    end
    return Li, back
end

# The reads of a triangle and of a diagonal, whose generic adjoints index elementwise.
function ChainRulesCore.rrule(::typeof(LC._matrix), x::Symmetric{T,<:AbstractGPUArray{T,2}}) where {T}
    function back(dy)
        Δ = unthunk(dy)
        Δ isa AbstractZero && return NoTangent(), Δ
        G = LC._matrix(Δ)
        return NoTangent(), Tangent{typeof(x)}(; data = _on_triangle((G .+ transpose(G)) ./ 2, x.uplo), uplo = NoTangent())
    end
    return LC._matrix(x), back
end
function ChainRulesCore.rrule(::typeof(LC._device_diag), A::AbstractGPUArray{T,2}) where {T}
    function back(dy)
        d = unthunk(dy)
        d isa AbstractZero && return NoTangent(), d
        m, n = size(A)
        m == n || throw(DimensionMismatch("the reverse rule of a device diagonal needs a square matrix"))
        return NoTangent(), LC._matrix(Diagonal(d))
    end
    return LC._device_diag(A), back
end
end
