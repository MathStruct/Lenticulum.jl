# Dense SPD algebra of CUDA matrices through cuSOLVER and cuBLAS (Q8). The GPUArraysCore
# extension's generic kernels launch one or more kernels per column; for Float32 and Float64
# these replace them by `potrf` and `trsm`, 2–30× faster on an RTX 3080 from n = 2 to 1024
# (`gpu/device_benchmarks.md`). Other element types (dual numbers, integers) keep the generic path.
module LenticulumCoreCUDAExt

using LenticulumCore: LenticulumCore as LC
using CUDA: CUDA, CuArray, CuMatrix, CUBLAS, CUSOLVER
using LinearAlgebra: LinearAlgebra, LowerTriangular, PosDefException, checksquare, triu!

const CuBlasReal = Union{Float32,Float64}

# The upper triangle is read, as the CPU path's `cholesky(Symmetric(A))` does. cuSOLVER reports
# a nonpositive pivot but not a NaN one; the generic kernel does (its test is `!(pivot > 0)`, as
# reference LAPACK's `dpotrf2`), and this keeps the two device paths alike. A NaN anywhere in the
# triangle reaches the diagonal of the factor, and the first NaN on it is the generic kernel's
# pivot. (OpenBLAS's `potrf`, the CPU path, does not flag NaN either: `info = 0`; LP-093.) One reduction and one synchronisation for that check (`findfirst` only on failure),
# about 13 µs of the 45 µs a 2 × 2 factorisation takes; the generic kernel takes 41 µs there, and
# cuSOLVER is faster from n = 8 on.
function LC._symmetric_cholesky(A::CuMatrix{T}; check = true) where {T<:CuBlasReal}
    n = checksquare(A)
    n == 0 && return LC.DeviceCholesky(similar(A, 0, 0), 0)
    U, status = CUSOLVER.potrf!('U', copy(A))
    info = Int(status)
    if info == 0
        d = view(vec(U), 1:(n + 1):(n * n))
        all(>(zero(T)), d) || (info = findfirst(x -> !(x > 0), d))
    end
    check && info != 0 && throw(PosDefException(info))
    return LC.DeviceCholesky(copy(transpose(triu!(U))), info)
end

LC._device_triangular_solve(L::CuMatrix{T}, B::CuMatrix{T}, transposed) where {T<:CuBlasReal} =
    transposed ? LowerTriangular(L)' \ B : LowerTriangular(L) \ B

# --- Stacks of small matrices (I33) -------------------------------------------------
# cuSOLVER's batched `potrf` and cuBLAS's batched `trsm` read one pointer per matrix; the pointers of a stack are
# computed on the device. `_stack_cholesky` is called with symmetric matrices and both paths read the lower triangle.

for (T, potrf, trsm) in ((:Float32, :cusolverDnSpotrfBatched, :cublasStrsmBatched), (:Float64, :cusolverDnDpotrfBatched, :cublasDtrsmBatched))
    @eval function LC._stack_cholesky(S::CuArray{$T,3})
        d, n = size(S, 1), size(S, 3)
        size(S, 2) == d || throw(DimensionMismatch("a stack of square matrices is needed; got $(size(S))"))   # potrf would read beyond the array
        isempty(S) && return copy(S)
        L, info = copy(S), similar(S, Cint, n)
        CUSOLVER.$potrf(CUSOLVER.dense_handle(), 'L', d, CUBLAS.unsafe_strided_batch(L), d, info, n)
        # a NaN is not reported in `info` (see `_symmetric_cholesky`), so the pivots are read too: one transfer for both
        pivots = view(reshape(L, d * d, n), 1:(d + 1):(d * d), :)
        fine = vec(all(p -> isfinite(p) && p > 0, pivots; dims = 1))
        return all(fine .& iszero.(info)) ? L : nothing
    end
    @eval function LC._stack_solve(L::CuArray{$T,3}, B::CuArray{$T,3})
        d, m, n = size(B)
        size(L) == (d, d, n) || throw(DimensionMismatch("stacks of sizes $(size(L)) and $(size(B))"))
        X = copy(B)
        isempty(X) && return X
        CUBLAS.$trsm(CUBLAS.handle(), 'L', 'L', 'N', 'N', d, m, one($T), CUBLAS.unsafe_strided_batch(L), d,
                     CUBLAS.unsafe_strided_batch(X), d, n)
        return X
    end
end

# The arrays' addresses go to the device in one transfer and one kernel reads through them: a copy for each array costs
# about 4 µs of launching, whatever its size. The arrays are kept alive until the kernel is launched; memory freed
# later is reused in the order of the stream.
function LC._stack_gather(xs::AbstractVector{<:CuArray{T,N}}) where {T<:CuBlasReal,N}
    sz, n = size(first(xs)), length(xs)
    all(x -> size(x) == sz, xs) || throw(DimensionMismatch("arrays of different sizes cannot form one stack"))
    len = prod(sz)
    out = similar(first(xs), T, sz..., n)
    len == 0 && return out
    GC.@preserve xs begin
        from = CuArray([reinterpret(Ptr{T}, pointer(x)) for x in xs])
        reshape(out, len, n) .= unsafe_load.(reshape(from, 1, n), 1:len)
    end
    return out
end

# cuBLAS's batched product loses to the broadcasts for the smallest inner dimensions, most clearly in Float64
# (d = 8, n = 10⁴: 1.0 ms against 0.25 ms on an RTX 3080).
_gemm_wins(::Type{T}, inner) where {T} = inner >= (T === Float32 ? 4 : 16)
function LC._stack_mul(A::CuArray{T,3}, B::CuArray{T,3}) where {T<:CuBlasReal}
    _gemm_wins(T, size(A, 2)) && !isempty(A) && !isempty(B) || return invoke(LC._stack_mul, Tuple{Any,Any}, A, B)
    return CUBLAS.gemm_strided_batched('N', 'N', one(T), A, B)
end
function LC._stack_tmul(A::CuArray{T,3}, B::CuArray{T,3}) where {T<:CuBlasReal}
    _gemm_wins(T, size(A, 1)) && !isempty(A) && !isempty(B) || return invoke(LC._stack_tmul, Tuple{Any,Any}, A, B)
    return CUBLAS.gemm_strided_batched('T', 'N', one(T), A, B)
end

end
