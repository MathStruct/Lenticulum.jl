# Linear algebra on stacks of small matrices: a `d × m × n` array holds n matrices, and each routine treats them
# all at once. Here they are broadcasts over the last dimension, whose number grows with d and not with n, for any
# array type; the CUDA extension replaces them by cuSOLVER's and cuBLAS's batched routines for Float32 and Float64
# (I33, `gpu/device_benchmarks.md`). Used by `grouped_schedule` and by plate blocks with a precision per replica.

# A·B and Aᵀ·B, slice by slice
function _stack_mul(A, B)
    C = fill!(similar(A, size(A, 1), size(B, 2), size(A, 3)), false)
    for l in axes(A, 2)
        C .+= view(A, :, l:l, :) .* view(B, l:l, :, :)
    end
    return C
end
function _stack_tmul(A, B)
    C = fill!(similar(A, size(A, 2), size(B, 2), size(A, 3)), false)
    for l in axes(A, 1)
        C .+= reshape(A[l:l, :, :], size(A, 2), 1, :) .* view(B, l:l, :, :)
    end
    return C
end
# The lower Cholesky factors of symmetric matrices (the upper triangles hold rests); `nothing` if one is not positive definite.
function _stack_cholesky(S)
    size(S, 1) == size(S, 2) || throw(DimensionMismatch("a stack of square matrices is needed; got $(size(S))"))
    L = copy(S)
    d, n = size(L, 1), size(L, 3)
    for j in 1:d
        col = L[j:d, j:j, :]
        col ./= sqrt.(max.(col[1:1, :, :], false))     # a pivot that is not positive gives NaN or Inf, found below
        view(L, j:d, j:j, :) .= col
        j == d && break
        low = col[2:end, :, :]
        view(L, (j + 1):d, (j + 1):d, :) .-= low .* reshape(low, 1, d - j, n)
    end
    pivots = view(reshape(L, d * d, n), 1:(d + 1):(d * d), :)
    return all(p -> isfinite(p) && p > 0, pivots) ? L : nothing
end
# X with L X = B
function _stack_solve(L, B)
    X = copy(B)
    for j in axes(L, 1)
        x = X[j:j, :, :] ./ view(L, j:j, j:j, :)
        view(X, j:j, :, :) .= x
        j == size(L, 1) || (view(X, (j + 1):size(X, 1), :, :) .-= view(L, (j + 1):size(L, 1), j:j, :) .* x)
    end
    return X
end

# n arrays of one size and type side by side along a new last dimension. In general a copy each; on CUDA one kernel.
_stack_gather(xs) = reshape(reduce(hcat, [vec(x) for x in xs]), size(first(xs))..., length(xs))

# Vectors as the columns of a matrix, gathered as above where they are equal-sized arrays of one type on a device.
function _gather_vectors(xs)
    x1 = first(xs)
    x1 isa DenseVector && _device_leaf(x1) !== nothing && all(x -> typeof(x) === typeof(x1) && length(x) == length(x1), xs) ||
        return reduce(hcat, xs)
    return _stack_gather(xs)
end

# The same matrix (or transpose) n times.
_stack_repeat(A, n) = repeat(A, 1, 1, n)

# Whether every matrix of a stack passes `_nearly_symmetric`; NaN and Inf do not. One read from a device.
function _stack_nearly_symmetric(S)
    size(S, 1) == size(S, 2) || throw(DimensionMismatch("a stack of square matrices is needed; got $(size(S))"))
    isempty(S) && return true
    apart = maximum(abs, S .- PermutedDimsArray(S, (2, 1, 3)); dims = (1, 2))
    largest = maximum(abs, S; dims = (1, 2))
    tol = convert(eltype(S), sqrt(eps(Float32)))
    return all((apart .<= tol .* largest) .& isfinite.(largest))
end
# The symmetric parts, which is what a factorisation of one matrix takes; `nothing` if a matrix is further from symmetric than `_nearly_symmetric` allows.
_stack_symmetrised(S) = _stack_nearly_symmetric(S) ? S .+ (PermutedDimsArray(S, (2, 1, 3)) .- S) ./ 2 : nothing      # S + Sᵀ could overflow
