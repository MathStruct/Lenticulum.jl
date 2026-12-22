# ---------------------------------------------------------------------------
# Small dense Cholesky kernels in plain Julia (Q28).
#
# OpenBLAS's small LAPACK calls (`potrf!`, `potrs!`, `potri!`, `trtri!`) serialise across
# Julia threads even with `BLAS.set_num_threads(1)`, capping threaded sweeps near 2× on
# eight threads (`bench/lapack_contention.jl`, `bench/parallel_flooding.jl`). For CPU
# `Float32`/`Float64` matrices up to `_SMALL_CHOLESKY_MAX`, plain Julia loops over an
# upper-triangular factor `U` (stride-1 column-major inner loops) avoid OpenBLAS completely,
# beat LAPACK on one thread as well, and scale cleanly across threads.
#
# `SmallCholesky{T}` is returned for every CPU `Matrix{T}` (`T <: BlasReal`) regardless of
# dimension so the return type stays concrete (no `Union{SmallCholesky, Cholesky}`). Above
# `_SMALL_CHOLESKY_MAX`, factorisation calls `LAPACK.potrf!` into the same `factors` buffer
# and operations delegate through a zero-copy `Cholesky(C.factors, 'U', C.info)` wrapper.
# Non-`BlasReal` CPU types (ForwardDiff duals, `BigFloat`, ...) stay on `LinearAlgebra.cholesky`;
# device arrays stay on `LenticulumCoreGPUArraysCoreExt` / `LenticulumCoreCUDAExt`.
# ---------------------------------------------------------------------------

const _SMALL_CHOLESKY_MAX = 24

"""
    SmallCholesky{T<:Union{Float32,Float64}}

Upper-triangular Cholesky factor ``U`` (``U^\\top U = A``) stored in the upper triangle of
`factors::Matrix{T}`, with `info == 0` on success or the 1-based index of the first
nonpositive (or NaN) pivot. Internal factor type for CPU `Float32`/`Float64` SPD operations
(Q28): plain Julia kernels run up to `_SMALL_CHOLESKY_MAX` and LAPACK handles larger sizes,
with one concrete return type throughout. Only the upper triangle of `factors` is defined;
the strict lower triangle is unspecified internal storage (use `C.U` and `C.L` for the
mathematical factors).
"""
struct SmallCholesky{T<:_SmallFloat}
    factors::Matrix{T}
    info::Int
end

LinearAlgebra.issuccess(C::SmallCholesky) = iszero(getfield(C, :info))
LinearAlgebra.isposdef(C::SmallCholesky) = iszero(getfield(C, :info))
Base.eltype(::Type{SmallCholesky{T}}) where {T} = T
Base.eltype(C::SmallCholesky) = eltype(typeof(C))
Base.size(C::SmallCholesky) = size(getfield(C, :factors))
Base.size(C::SmallCholesky, d::Int) = size(getfield(C, :factors), d)

function Base.getproperty(C::SmallCholesky, s::Symbol)
    if s === :U
        return LinearAlgebra.UpperTriangular(getfield(C, :factors))
    elseif s === :L
        return LinearAlgebra.UpperTriangular(getfield(C, :factors))'
    end
    return getfield(C, s)
end

@inline function _as_cholesky(C::SmallCholesky)
    if C isa SmallCholesky{Float64}
        return LinearAlgebra.Cholesky{Float64,Matrix{Float64}}(getfield(C, :factors), 'U', getfield(C, :info))
    else
        C32 = C::SmallCholesky{Float32}
        return LinearAlgebra.Cholesky{Float32,Matrix{Float32}}(getfield(C32, :factors), 'U', getfield(C32, :info))
    end
end

# Upper Cholesky in place on the upper triangle of `A`. Returns `info` (0 on success, or
# the first nonpositive / NaN pivot index). Strict lower triangle is untouched.
function _small_potrf_u!(A::Matrix{T}) where {T<:_SmallFloat}
    n = LinearAlgebra.checksquare(A)
    n == 0 && return 0
    if n == 1
        @inbounds begin
            a = A[1, 1]
            a > zero(T) || return 1
            A[1, 1] = sqrt(a)
        end
        return 0
    elseif n == 2
        @inbounds begin
            a11 = A[1, 1]
            a11 > zero(T) || return 1
            u11 = sqrt(a11)
            u12 = A[1, 2] / u11
            s22 = A[2, 2] - u12 * u12
            s22 > zero(T) || return 2
            A[1, 1] = u11
            A[1, 2] = u12
            A[2, 2] = sqrt(s22)
        end
        return 0
    elseif n <= _SMALL_CHOLESKY_MAX
        @inbounds for j in 1:n
            s = A[j, j]
            @simd for k in 1:j-1
                s -= A[k, j] * A[k, j]
            end
            s > zero(T) || return j
            r = sqrt(s)
            A[j, j] = r
            for i in j+1:n
                t = A[j, i]
                @simd for k in 1:j-1
                    t -= A[k, j] * A[k, i]
                end
                A[j, i] = t / r
            end
        end
        return 0
    else
        info = Int(cholesky!(Symmetric(A); check = false).info)
        limit = iszero(info) ? n : info - 1
        @inbounds for i in 1:limit
            A[i, i] > zero(T) || return i
        end
        return info
    end
end

# Scale-invariant near-singularity check: true when `C` succeeded and every pivot satisfies
# `U[i, i] > sqrt(4n * eps(T)) * sqrt(A[i, i])`, i.e., no diagonal lost almost all its digits
# to cancellation. Invariant to diagonal rescaling (so `Diagonal([1f-4, 1f4])` stays on the
# fast path) while sending exactly rank-deficient matrices (`fill(2.0, 2, 2)` or scaled
# `v * v'`) to the general fallback in `_symmetric_inv`/`_symmetric_solve`/`_symmetric_logdet`.
function _well_conditioned_cholesky(C::SmallCholesky{T}, A::AbstractMatrix) where {T}
    issuccess(C) || return false
    U = getfield(C, :factors)
    n = size(U, 1)
    n <= 1 && return true
    tol = sqrt(T(4 * n) * eps(T))
    @inbounds for i in 1:n
        aii = A[i, i]
        (aii > zero(T) && U[i, i] > tol * sqrt(aii)) || return false
    end
    return true
end

# Copy the symmetric part `(M + M') / 2` into the upper triangle of a fresh `Matrix{T}`,
# keeping equal subnormals exact and avoiding overflow for both same-sign and opposite-sign
# extreme entries.
function _symmetrise_upper(M::Matrix{T}) where {T<:_SmallFloat}
    n = LinearAlgebra.checksquare(M)
    S = Matrix{T}(undef, n, n)
    two = T(2)
    z = zero(T)
    @inbounds for j in 1:n
        for i in 1:j-1
            a = M[i, j]
            b = M[j, i]
            S[i, j] = (a < z) == (b < z) ? a + (b - a) / two : (a + b) / two
        end
        S[j, j] = M[j, j]
    end
    return S
end

# Copy the active triangle of a CPU `BlasReal` matrix into the upper triangle of a fresh `Matrix{T}`
# (matching `cholesky(Symmetric(A))`, which reads the upper triangle unless `A` is `Symmetric(..., :L)`).
_copy_upper(A::Matrix{T}) where {T<:_SmallFloat} = copy(A)
function _copy_upper(A::Symmetric{T,<:Matrix{T}}) where {T<:_SmallFloat}
    P = parent(A)
    A.uplo == 'U' && return copy(P)
    n = LinearAlgebra.checksquare(P)
    S = Matrix{T}(undef, n, n)
    @inbounds for j in 1:n
        for i in 1:j
            S[i, j] = P[j, i]
        end
    end
    return S
end

function _small_cholesky!(A::Matrix{T}; check::Bool = true) where {T<:_SmallFloat}
    info = _small_potrf_u!(A)
    check && !iszero(info) && throw(LinearAlgebra.PosDefException(info))
    return SmallCholesky{T}(A, info)
end
_small_cholesky!(A::AbstractMatrix; check::Bool = true) = cholesky!(Symmetric(A); check)

function _small_cholesky(A::Union{Matrix{T},Symmetric{T,<:Matrix{T}}}; check::Bool = true) where {T<:_SmallFloat}
    return _small_cholesky!(_copy_upper(A); check)
end

function _small_cholesky_sym(M::Matrix{T}; check::Bool = true) where {T<:_SmallFloat}
    return _small_cholesky!(_symmetrise_upper(M); check)
end

# Zero-allocation positive-definiteness check for 1×1 and 2×2 CPU matrices; avoids OpenBLAS
# up to `_SMALL_CHOLESKY_MAX`. Reads the upper triangle (matching `isposdef(Symmetric(A))`).
function _small_isposdef(A::Matrix{T}) where {T<:_SmallFloat}
    n, m = size(A)
    n == m || return false
    n == 0 && return true
    @inbounds if n == 1
        return A[1, 1] > zero(T)
    elseif n == 2
        a11 = A[1, 1]
        a11 > zero(T) || return false
        u12 = A[1, 2] / sqrt(a11)
        return A[2, 2] - u12 * u12 > zero(T)
    end
    return iszero(_small_potrf_u!(copy(A)))
end
function _small_isposdef(A::Symmetric{T,<:Matrix{T}}) where {T<:_SmallFloat}
    P = parent(A)
    n, m = size(P)
    n == m || return false
    n == 0 && return true
    @inbounds if n == 1
        return P[1, 1] > zero(T)
    elseif n == 2
        a11 = P[1, 1]
        a11 > zero(T) || return false
        a12 = A.uplo == 'U' ? P[1, 2] : P[2, 1]
        u12 = a12 / sqrt(a11)
        return P[2, 2] - u12 * u12 > zero(T)
    end
    return iszero(_small_potrf_u!(_copy_upper(A)))
end
_small_isposdef(A) = isposdef(Symmetric(A))

# In-place solve U' U x = b for a vector `b`.
function _small_potrs_vec!(U::Matrix{T}, b::AbstractVector{S}) where {T<:_SmallFloat,S}
    n = size(U, 1)
    n == 0 && return b
    R = promote_type(T, S)
    @inbounds if n == 1
        u = U[1, 1]
        b[1] = (R(b[1]) / u) / u
        return b
    end
    @inbounds begin
        for j in 1:n
            s = R(b[j])
            @simd for k in 1:j-1
                s -= U[k, j] * b[k]
            end
            b[j] = s / U[j, j]
        end
        for j in n:-1:1
            xj = R(b[j]) / U[j, j]
            b[j] = xj
            @simd for k in 1:j-1
                b[k] -= U[k, j] * xj
            end
        end
    end
    return b
end

# Out-of-place solve U' U x = b for a vector `b` (supports wider RHS element types such as Dual).
function _small_potrs_vec(U::Matrix{T}, b::AbstractVector{S}) where {T<:_SmallFloat,S}
    R = float(promote_type(T, S))
    n = size(U, 1)
    x = Vector{R}(undef, n)
    n == 0 && return x
    @inbounds if n == 1
        u = U[1, 1]
        x[1] = (R(b[1]) / u) / u
        return x
    end
    @inbounds begin
        for j in 1:n
            s = R(b[j])
            @simd for k in 1:j-1
                s -= U[k, j] * x[k]
            end
            x[j] = s / U[j, j]
        end
        for j in n:-1:1
            xj = x[j] / U[j, j]
            x[j] = xj
            @simd for k in 1:j-1
                x[k] -= U[k, j] * xj
            end
        end
    end
    return x
end

# In-place solve U' U X = B for a matrix `B`.
function _small_potrs_mat!(U::Matrix{T}, B::AbstractMatrix{S}) where {T<:_SmallFloat,S}
    n = size(U, 1)
    m = size(B, 2)
    (n == 0 || m == 0) && return B
    R = promote_type(T, S)
    @inbounds if n == 1
        u = U[1, 1]
        for col in 1:m
            B[1, col] = (R(B[1, col]) / u) / u
        end
        return B
    end
    @inbounds for col in 1:m
        for j in 1:n
            s = R(B[j, col])
            @simd for k in 1:j-1
                s -= U[k, j] * B[k, col]
            end
            B[j, col] = s / U[j, j]
        end
        for j in n:-1:1
            xj = R(B[j, col]) / U[j, j]
            B[j, col] = xj
            @simd for k in 1:j-1
                B[k, col] -= U[k, j] * xj
            end
        end
    end
    return B
end

# Out-of-place solve U' U X = B for a matrix `B`.
function _small_potrs_mat(U::Matrix{T}, B::AbstractMatrix{S}) where {T<:_SmallFloat,S}
    R = float(promote_type(T, S))
    n = size(U, 1)
    m = size(B, 2)
    X = Matrix{R}(undef, n, m)
    (n == 0 || m == 0) && return X
    @inbounds if n == 1
        u = U[1, 1]
        for col in 1:m
            X[1, col] = (R(B[1, col]) / u) / u
        end
        return X
    end
    @inbounds for col in 1:m
        for j in 1:n
            s = R(B[j, col])
            @simd for k in 1:j-1
                s -= U[k, j] * X[k, col]
            end
            X[j, col] = s / U[j, j]
        end
        for j in n:-1:1
            xj = X[j, col] / U[j, j]
            X[j, col] = xj
            @simd for k in 1:j-1
                X[k, col] -= U[k, j] * xj
            end
        end
    end
    return X
end

# Check whether `x` aliases `A`'s backing storage (public `parent` unwrapping plus byte-range
# overlap for `DenseArray`s such as `vec(A)` or `reshape(A, ...)` on Julia 1.13).
function _shares_storage(A::Matrix, x::AbstractArray)
    p = x
    while true
        p === A && return true
        next = parent(p)
        next === p && break
        p = next
    end
    if p isa DenseArray && !isempty(A) && !isempty(p)
        pa = UInt(pointer(A))
        pp = UInt(pointer(p))
        return pa < pp + UInt(sizeof(p)) && pp < pa + UInt(sizeof(A))
    end
    return false
end

function LinearAlgebra.ldiv!(C::SmallCholesky{T}, b::AbstractVector) where {T}
    issuccess(C) || throw(LinearAlgebra.PosDefException(getfield(C, :info)))
    _device_leaf(b) === nothing || throw(ArgumentError(
        "cannot solve a CPU SmallCholesky factor against a device right-hand side; adapt the matrix to the device first"))
    _shares_storage(getfield(C, :factors), b) && throw(ArgumentError(
        "ldiv!(C::SmallCholesky, b): right-hand side must not alias the Cholesky factor"))
    n = size(C, 1)
    length(b) == n || throw(DimensionMismatch("Cholesky factor has size ($n, $n) but RHS has length $(length(b))"))
    if n <= _SMALL_CHOLESKY_MAX
        Base.require_one_based_indexing(b)
        return _small_potrs_vec!(getfield(C, :factors), b)
    end
    return LinearAlgebra.ldiv!(_as_cholesky(C), b)
end

function LinearAlgebra.ldiv!(C::SmallCholesky{T}, B::AbstractMatrix) where {T}
    issuccess(C) || throw(LinearAlgebra.PosDefException(getfield(C, :info)))
    _device_leaf(B) === nothing || throw(ArgumentError(
        "cannot solve a CPU SmallCholesky factor against a device right-hand side; adapt the matrix to the device first"))
    _shares_storage(getfield(C, :factors), B) && throw(ArgumentError(
        "ldiv!(C::SmallCholesky, B): right-hand side must not alias the Cholesky factor"))
    n = size(C, 1)
    size(B, 1) == n || throw(DimensionMismatch("Cholesky factor has size ($n, $n) but RHS has size $(size(B))"))
    m = size(B, 2)
    if n <= 4 || (n <= _SMALL_CHOLESKY_MAX && m <= _SMALL_CHOLESKY_MAX)
        Base.require_one_based_indexing(B)
        return _small_potrs_mat!(getfield(C, :factors), B)
    end
    return LinearAlgebra.ldiv!(_as_cholesky(C), B)
end

function Base.:\(C::SmallCholesky{T}, b::AbstractVector) where {T}
    issuccess(C) || throw(LinearAlgebra.PosDefException(getfield(C, :info)))
    _device_leaf(b) === nothing || throw(ArgumentError(
        "cannot solve a CPU SmallCholesky factor against a device right-hand side; adapt the matrix to the device first"))
    n = size(C, 1)
    length(b) == n || throw(DimensionMismatch("Cholesky factor has size ($n, $n) but RHS has length $(length(b))"))
    if n <= _SMALL_CHOLESKY_MAX
        Base.require_one_based_indexing(b)
        return _small_potrs_vec(getfield(C, :factors), b)
    end
    return _as_cholesky(C) \ b
end

function Base.:\(C::SmallCholesky{T}, B::AbstractMatrix) where {T}
    issuccess(C) || throw(LinearAlgebra.PosDefException(getfield(C, :info)))
    _device_leaf(B) === nothing || throw(ArgumentError(
        "cannot solve a CPU SmallCholesky factor against a device right-hand side; adapt the matrix to the device first"))
    n = size(C, 1)
    size(B, 1) == n || throw(DimensionMismatch("Cholesky factor has size ($n, $n) but RHS has size $(size(B))"))
    m = size(B, 2)
    if n <= 4 || (n <= _SMALL_CHOLESKY_MAX && m <= _SMALL_CHOLESKY_MAX)
        Base.require_one_based_indexing(B)
        return _small_potrs_mat(getfield(C, :factors), B)
    end
    return _as_cholesky(C) \ B
end

# Single-buffer SPD inverse `(U'U)⁻¹ = U⁻¹ (U⁻¹)'`: computes `U⁻¹` in the upper triangle of
# `M`, forms `M * M'` in place in the upper triangle (column `j` reads columns `j:n` before
# overwriting column `j`), then mirrors to the lower triangle for exact symmetry.
function _small_potri_u(U::Matrix{T}) where {T<:_SmallFloat}
    n = size(U, 1)
    M = Matrix{T}(undef, n, n)
    n == 0 && return M
    @inbounds if n == 1
        inv_u = inv(U[1, 1])
        M[1, 1] = inv_u * inv_u
        return M
    elseif n == 2
        i11 = inv(U[1, 1])
        i22 = inv(U[2, 2])
        i12 = -(U[1, 2] * i11) * i22
        M[1, 1] = i11 * i11 + i12 * i12
        M[1, 2] = i12 * i22
        M[2, 1] = M[1, 2]
        M[2, 2] = i22 * i22
        return M
    end
    @inbounds for j in 1:n
        inv_ujj = inv(U[j, j])
        M[j, j] = inv_ujj
        @simd for i in 1:j-1
            M[i, j] = zero(T)
        end
        for k in 1:j-1
            ukj = U[k, j]
            @simd for i in 1:k
                M[i, j] -= M[i, k] * ukj
            end
        end
        @simd for i in 1:j-1
            M[i, j] *= inv_ujj
        end
    end
    @inbounds for j in 1:n
        mjj = M[j, j]
        @simd for i in 1:j
            M[i, j] *= mjj
        end
        for k in j+1:n
            mjk = M[j, k]
            @simd for i in 1:j
                M[i, j] += M[i, k] * mjk
            end
        end
    end
    @inbounds for j in 1:n
        for i in 1:j-1
            M[j, i] = M[i, j]
        end
    end
    return M
end

@inline function _inv_concrete(C::SmallCholesky{T}) where {T}
    issuccess(C) || throw(LinearAlgebra.PosDefException(getfield(C, :info)))
    n = size(C, 1)
    return n <= _SMALL_CHOLESKY_MAX ? _small_potri_u(getfield(C, :factors)) : inv(_as_cholesky(C))
end
function Base.inv(C::SmallCholesky)
    return C isa SmallCholesky{Float64} ? _inv_concrete(C) : _inv_concrete(C::SmallCholesky{Float32})
end

function LinearAlgebra.logdet(C::SmallCholesky{T}) where {T}
    issuccess(C) || throw(LinearAlgebra.PosDefException(getfield(C, :info)))
    U = getfield(C, :factors)
    n = size(U, 1)
    s = zero(T)
    @inbounds for i in 1:n
        s += log(U[i, i])
    end
    return T(2) * s
end

# Inverse of `L = U'` in plain Julia, returned as `LowerTriangular{T,Matrix{T}}` matching `inv(C.L)`.
function _small_trtri_l(U::Matrix{T}) where {T<:_SmallFloat}
    n = size(U, 1)
    Li = zeros(T, n, n)
    @inbounds for i in 1:n
        Li[i, i] = inv(U[i, i])
        for j in i+1:n
            s = zero(T)
            @simd for k in i:j-1
                s += U[k, j] * Li[k, i]
            end
            Li[j, i] = -s / U[j, j]
        end
    end
    return LinearAlgebra.LowerTriangular(Li)
end

function _triangular_inverse(C::SmallCholesky{T}) where {T}
    issuccess(C) || throw(LinearAlgebra.PosDefException(getfield(C, :info)))
    n = size(C, 1)
    return n <= _SMALL_CHOLESKY_MAX ? _small_trtri_l(getfield(C, :factors)) : inv(_as_cholesky(C).L)
end

function _cholesky_pivots(C::SmallCholesky{T}) where {T}
    U = getfield(C, :factors)
    n = size(U, 1)
    d = Vector{T}(undef, n)
    @inbounds for i in 1:n
        d[i] = U[i, i]
    end
    return d
end

function _lower_matrix(C::SmallCholesky{T}) where {T}
    U = getfield(C, :factors)
    n = size(U, 1)
    L = zeros(T, n, n)
    @inbounds for j in 1:n, i in j:n
        L[i, j] = U[j, i]
    end
    return L
end
