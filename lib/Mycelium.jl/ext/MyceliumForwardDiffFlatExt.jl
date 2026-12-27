# ForwardDiff through the diffuse limit of a cluster's joint precision (P26).
#
# A joint precision J with flat directions is split into its range and null space by an
# eigendecomposition, which has no rule for dual numbers. At constant rank the quantities the
# cluster uses (the pseudo-inverse, the pseudo-determinant, the range) are smooth in J, and their
# derivative depends only on J's tangent D, provided D is tangent to the matrices of that rank:
# NᵀDN = 0 (N the null space at the value). Then, with U, Λ the range and its eigenvalues at the
# value, a basis of the range and of the null space to first order are
#
#     U(ε) = U + ε N NᵀD U Λ⁻¹,      N(ε) = N − ε U Λ⁻¹ UᵀD N,
#
# (each moves only into the other, so both stay orthonormal to first order), and UᵀJU = Λ + ε UᵀDU
# on the range, its first-order term unaffected by the motion of U as J N = 0. No derivative of an
# eigenvector is taken, so repeated eigenvalues on the range are no difficulty. A tangent with
# NᵀDN ≠ 0 changes the rank, where the diffuse limit drops a different constant and has no
# derivative: refused (`cluster.md`, "Flat directions under a derivative").
module MyceliumForwardDiffFlatExt
using Mycelium: Mycelium
using LenticulumCore: LenticulumCore
using ForwardDiff: ForwardDiff
using LinearAlgebra: LinearAlgebra, Diagonal

# The primal value of a residual (`_ratio`, P9).
Mycelium._primal(x::ForwardDiff.Dual) = Mycelium._primal(ForwardDiff.value(x))
Mycelium._anderson_scalar(::Type{ForwardDiff.Dual{Tag,V,N}}) where {Tag,V,N} = Mycelium._anderson_scalar(V)

function Mycelium._flat_factor(J::AbstractMatrix{ForwardDiff.Dual{Tg,V,P}}, C) where {Tg,V<:LinearAlgebra.BlasFloat,P}
    J0 = ForwardDiff.value.(J)
    F0 = Mycelium._flat_factor(J0, LenticulumCore._symmetric_cholesky(J0; check = false))
    F0 isa Mycelium._Flat || return C          # the primal's verdict: definite after all (C succeeded)
    U0, λ0, N0 = F0.U, F0.K.diag, F0.N
    T = eltype(J)
    for k in 1:P
        Dk = map(x -> ForwardDiff.partials(x, k), J)
        tol = sqrt(eps(V)) * max(maximum(abs, Dk; init = zero(V)), maximum(abs, λ0; init = zero(V)))
        maximum(abs, N0' * Dk * N0; init = zero(V)) <= tol || throw(ArgumentError(
            "cluster: a derivative that changes the number of flat directions of a joint precision (a parameter " *
            "that makes a flat direction determined): the diffuse limit has no derivative there (P26)"))
    end
    D = J .- J0                                # the tangent, as duals of value zero
    U = U0 .+ N0 * ((N0' * D * U0) ./ transpose(λ0))
    N = N0 .- U0 * ((U0' * D * N0) ./ λ0)
    isempty(λ0) && return Mycelium._Flat(U, Diagonal(similar(J, T, 0)), N)
    K = U0' * J * U0
    return Mycelium._Flat(U, LenticulumCore._symmetric_cholesky((K + K') / 2), N)
end
struct TrajectoryTag end
# Columns are independent, so one pass per coordinate gives that column of every Jacobian; broadcasts of duals also run on a device.
function Mycelium.column_jacobian(f, X::AbstractMatrix{T}) where {T}
    d, n = size(X)
    parts = map(1:d) do i
        e = copyto!(similar(X, T, d, 1), reshape([T(j == i) for j in 1:d], d, 1))
        Y = f(ForwardDiff.Dual{TrajectoryTag}.(X, e))
        eltype(Y) <: ForwardDiff.Dual ? (y -> ForwardDiff.partials(y, 1)).(Y) : fill!(similar(Y), 0)
    end
    m = size(parts[1], 1)
    return reshape(reduce(vcat, parts), m, d, n)
end

# the largest value or partial of a number, at every level of nested duals
_largest_part(x) = abs(x)
_largest_part(x::ForwardDiff.Dual) = max(_largest_part(ForwardDiff.value(x)), maximum(_largest_part, ForwardDiff.partials(x)))

# `kalman_smoother` through rows of zeros (LP-124, 78; `kalman.md`, "Derivatives"). A row that is zero with partials p t is turned onto the first column by the reflection for p, which
# is a constant one and so exact for every t. For partials in several directions there is none, and the smoother is run once per partial.
function Mycelium._reflection_row(v::AbstractArray{ForwardDiff.Dual{G,V,N}}, row) where {G,V,N}
    D = ForwardDiff.Dual{G,V,N}
    ε = 8 * size(row, 3) * eps(V); largest(x) = maximum(y -> abs(Mycelium._primal(y)), x; dims = 3)
    empty_ = largest(v) .<= ε .* largest(row)                                     # what is left of a zero is noise, and dividing by it would spoil the derivative
    any(empty_) || return v
    size(v, 3) == 1 && return ifelse.(empty_, zero(D), v)                         # nothing to drop, no reflection
    V <: ForwardDiff.Dual && any(empty_ .& (maximum(_largest_part, v; dims = 3) .> ε .* maximum(_largest_part, row; dims = 3))) &&
        throw(ArgumentError("kalman_smoother: a second derivative at a row of zeros, such as H = 0 in a step, is not available"))
    part(i) = map(x -> ForwardDiff.partials(x, i), v); len2(p) = sum(abs2, p; dims = 3)
    noise = (ε .* maximum(y -> max(abs(ForwardDiff.value(y)), maximum(abs, ForwardDiff.partials(y))), row; dims = 3)) .^ 2
    parts = map(i -> (q = part(i); ifelse.(len2(q) .<= noise, zero(q), q)), 1:N); p = zero(parts[1])
    for q in parts
        p = ifelse.(len2(p) .== 0, q, p)
    end
    for q in parts                                                                 # what is not along p
        rest = q .- p .* (sum(q .* p; dims = 3) ./ max.(len2(p), floatmin(V)))
        any(empty_ .& (len2(rest) .> max.(noise, (100 * eps(V))^2 .* len2(q)))) && throw(Mycelium._SplitPartials())
    end
    return ifelse.(empty_, D.(p), v)
end
Mycelium._upper(M::Matrix{<:ForwardDiff.Dual}, r = size(M, 2)) = permutedims(Mycelium._btria(reshape(permutedims(M), 1, size(M, 2), size(M, 1)), r)[1, :, :])

function Mycelium._kalman_by_partials(run, arguments, ::Type{D}) where {G,V,N,D<:ForwardDiff.Dual{G,V,N}}
    single(x, i) = x
    single(x::D, i) = ForwardDiff.Dual{G}(ForwardDiff.value(x), ForwardDiff.partials(x, i))
    single(x::AbstractArray{D}, i) = map(e -> ForwardDiff.Dual{G}(ForwardDiff.value(e), ForwardDiff.partials(e, i)), x)
    join(xs...) = D(ForwardDiff.value(xs[1]), ForwardDiff.Partials(map(x -> ForwardDiff.partials(x, 1), xs)))
    outs = ntuple(i -> run(map(x -> single(x, i), arguments)), Val(N))
    return map((xs...) -> xs[1] isa Number ? join(xs...) : map(join, xs...), outs...)
end
end
