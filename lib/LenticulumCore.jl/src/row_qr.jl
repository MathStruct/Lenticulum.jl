# ---------------------------------------------------------------------------
# QR of whitened rows that is kept up to date under edits (I45).
#
# The energy is `cost + ‖R x - d‖² / 2`. The cached data are the triangle `T`, `q` and `ρ` with
#     T'T = R'R,   T'q = R'd,   ‖q‖² + ρ² = ‖d‖²,
# which hold at any rank. The rows stay stored: a removal that the triangle cannot certify, and
# every loss of rank, is decided from them (`row_qr.md`).
# ---------------------------------------------------------------------------

"""
    RowQR(R, d; cost = 0, rtol = nothing)

The energy ``c + \\tfrac12\\|Rx - d\\|^2`` of whitened rows `R` with offsets `d`, with a triangle that
follows edits: [`append_rows!`](@ref LenticulumCore.append_rows!),
[`remove_rows!`](@ref LenticulumCore.remove_rows!),
[`set_offsets!`](@ref LenticulumCore.set_offsets!) and
[`clamp_columns`](@ref LenticulumCore.clamp_columns). Internal (I45), CPU `Float32`/`Float64`.

`LinearAlgebra.rank` gives the numerical rank: singular values above `rtol` times the largest,
at least (and by default) `max(m, n) * eps(T)`. Entries above `sqrt(floatmax(T)) / 2^20` are refused,
so that no product of rows and offsets overflows. Below full column rank the minimiser is not unique and the
Lebesgue integral is infinite, so `solution` and `log_evidence` throw; `free_directions` spans
what is undetermined. `last_update` says how the latest edit was done: `:refactor`, `:append`,
`:downdate` or `:offsets`.
"""
mutable struct RowQR{T<:_SmallFloat}
    rows::Matrix{T}        # Rᵀ, one row of R per column; columns past `m` are spare capacity
    offsets::Vector{T}     # as long as `rows` has columns
    m::Int
    triangle::Matrix{T}    # n × n, strict lower triangle zero
    q::Vector{T}
    ρ::T
    cost::T
    rtol::T                # as asked for; `_rank_rtol` is what applies
    rcond::T               # estimated 1-norm reciprocal condition number of `triangle`
    drift::T               # estimated relative error of T'T since the last refactorisation
    rank::Int
    last_update::Symbol
end

function RowQR(R::AbstractMatrix{T}, d::AbstractVector{T}; cost::Real = zero(T),
               rtol::Real = zero(T)) where {T<:_SmallFloat}
    _check_rows(R, d, size(R, 2))
    isfinite(cost) || throw(ArgumentError("cost must be finite, got $cost"))
    0 <= rtol < 1 || throw(ArgumentError("rtol must be in [0, 1), got $rtol"))
    return _row_qr(R, d, T(cost), T(rtol))
end

function _row_qr(R::AbstractMatrix{T}, d::AbstractVector{T}, cost::T, rtol::T) where {T}
    m, n = size(R)
    S = RowQR{T}(permutedims(R), Vector{T}(d), m, zeros(T, n, n), zeros(T, n), zero(T), cost,
                 rtol, zero(T), zero(T), 0, :refactor)
    return _refactor!(S)
end

function _check_rows(R, d, n)
    size(R, 2) == n || throw(DimensionMismatch("rows have $(size(R, 2)) columns, the system has $n"))
    size(R, 1) == length(d) || throw(DimensionMismatch("$(size(R, 1)) rows but $(length(d)) offsets"))
    _check_entries(R, "rows")
    return _check_entries(d, "offsets")
end

# Also false for NaN.
function _check_entries(x::AbstractArray{T}, what, headroom = 2^20) where {T}
    limit = sqrt(floatmax(T)) / T(headroom)
    all(v -> abs(v) <= limit, x) ||
        throw(ArgumentError("$what must be finite and at most $limit in magnitude"))
    return nothing
end

Base.size(S::RowQR) = (S.m, length(S.q))
Base.size(S::RowQR, k::Integer) = k == 1 ? S.m : k == 2 ? length(S.q) : 1
LinearAlgebra.rank(S::RowQR) = S.rank
_isfullrank(S::RowQR) = S.rank == length(S.q)
_rowst(S::RowQR) = view(S.rows, :, 1:S.m)
_offsets(S::RowQR) = view(S.offsets, 1:S.m)
_upper(S::RowQR) = LinearAlgebra.UpperTriangular(S.triangle)

# QR of the stored rows with the offsets as a last column.
function _refactor!(S::RowQR{T}) where {T}
    m, n = size(S)
    A = zeros(T, max(m, n + 1), n + 1)
    A[1:m, 1:n] .= transpose(_rowst(S))
    A[1:m, n+1] .= _offsets(S)
    F = LinearAlgebra.qr!(A).factors
    @inbounds for j in 1:n, i in 1:n
        S.triangle[i, j] = i <= j ? F[i, j] : zero(T)
    end
    S.q .= view(F, 1:n, n + 1)
    S.ρ = abs(F[n+1, n+1])
    S.drift = zero(T)
    S.last_update = :refactor
    return _update_rank!(S)
end

_triangle_rcond(A::Matrix{T}) where {T} =
    isempty(A) ? one(T) : inv(LinearAlgebra.cond(LinearAlgebra.UpperTriangular(A), 1))

# Full rank is read off the condition estimate where that is far from the threshold; an SVD of the
# triangle decides otherwise.
function _update_rank!(S::RowQR{T}) where {T}
    n = length(S.q)
    S.rcond = _triangle_rcond(S.triangle)
    if _clearly_full(S)
        S.rank = n
    else
        σ = LinearAlgebra.svdvals(S.triangle)
        S.rank = n == 0 || iszero(first(σ)) ? 0 : count(>(_rank_rtol(S) * first(σ)), σ)
    end
    return S
end

_rank_rtol(S::RowQR{T}) where {T} = max(S.rtol, max(S.m, length(S.q)) * eps(T))
_clearly_full(S::RowQR) = S.rcond > 10 * length(S.q) * _rank_rtol(S)

# Removing more than one row in 16 is refactored at once (`bench/row_qr.jl`, part 2).
const _DOWNDATE_SHARE = 16

# May the triangle stand in for the rows in the normal equations (one corrected solve)?
# The squares of the pivots must not underflow either.
_reusable(S::RowQR{T}) where {T} = _isfullrank(S) && S.rcond^2 > 100 * eps(T) &&
    all(i -> abs(S.triangle[i, i]) > sqrt(floatmin(T) / eps(T)), 1:length(S.q))

# Householder reflections that put the p × (n + 1) rows `B` (offsets last) into the triangle.
function _absorb_rows!(S::RowQR{T}, B::Matrix{T}) where {T}
    A, q, n = S.triangle, S.q, length(S.q)
    p = size(B, 1)
    @inbounds for j in 1:n
        b = norm(view(B, :, j))
        iszero(b) && continue                 # the rows do not reach this column
        α = A[j, j]
        β = -copysign(hypot(α, b), α)
        τ = (β - α) / β
        s = α - β                             # not inverted: that overflows for tiny rows
        @simd for i in 1:p
            B[i, j] /= s
        end
        A[j, j] = β
        for k in j+1:n+1
            t = k <= n ? A[j, k] : q[j]
            @simd for i in 1:p
                t += B[i, j] * B[i, k]
            end
            t *= τ
            k <= n ? (A[j, k] -= t) : (q[j] -= t)
            @simd for i in 1:p
                B[i, k] -= t * B[i, j]
            end
        end
    end
    S.ρ = hypot(S.ρ, norm(view(B, :, n + 1)))
    return S
end

"""
    append_rows!(S::RowQR, R, d)

Add rows below the stored ones by retriangularising the old triangle stacked with them,
``O(pn^2)`` for `p` rows. Valid at any rank, so an added anchor can restore full rank.
"""
function append_rows!(S::RowQR{T}, R::AbstractMatrix{T}, d::AbstractVector{T}) where {T}
    m, n = size(S)
    _check_rows(R, d, n)
    p = length(d)
    if m + p > length(S.offsets)
        cap = max(2m, m + p)
        rows, offsets = zeros(T, n, cap), zeros(T, cap)
        rows[:, 1:m] .= _rowst(S)
        offsets[1:m] .= _offsets(S)
        S.rows, S.offsets = rows, offsets
    end
    S.rows[:, m+1:m+p] .= transpose(R)
    S.offsets[m+1:m+p] .= d
    S.m = m + p
    B = Matrix{T}(undef, p, n + 1)
    B[:, 1:n] .= R
    B[:, n+1] .= d
    _absorb_rows!(S, B)
    S.last_update = :append
    return _update_rank!(S)
end

# LINPACK's downdate: the triangle of T'T - w w'. Returns α² = 1 - ‖T⁻ᵀw‖², the factor by which the
# determinant shrinks; the triangle is unchanged when that is not positive.
function _downdate!(A::Matrix{T}, w::Vector{T}, c::Vector{T}) where {T}
    n = length(w)
    LinearAlgebra.ldiv!(LinearAlgebra.UpperTriangular(A)', w)
    α² = one(T) - sum(abs2, w)
    α² > 0 || return α²
    α = sqrt(α²)
    @inbounds for i in n:-1:1
        r = hypot(α, w[i])
        c[i] = α / r
        w[i] /= r
        α = r
    end
    @inbounds for j in 1:n
        h = zero(T)
        for i in j:-1:1
            t = A[i, j]
            A[i, j] = c[i] * t - w[i] * h
            h = c[i] * h + w[i] * t
        end
    end
    return α²
end

"""
    remove_rows!(S::RowQR, inds)

Remove the rows at the distinct indices `inds`; the others keep their order. The triangle is downdated
row by row while the estimated relative error of ``T^\\top T`` stays below `sqrt(eps(T))`, and
recomputed from the remaining rows otherwise. A removal that costs rank always ends there: check
`rank(S)`.
"""
function remove_rows!(S::RowQR{T}, inds) where {T}
    m, n = size(S)
    gone = falses(m)
    for i in inds
        i isa Integer && !(i isa Bool) || throw(ArgumentError("row indices must be integers"))
        1 <= i <= m || throw(BoundsError(1:m, i))
        gone[i] && throw(ArgumentError("row $i is listed twice"))
        gone[i] = true
    end
    p = count(gone)
    p == 0 && return S
    ok = _reusable(S) && m - p >= n && _DOWNDATE_SHARE * p <= m
    drift, rcond = S.drift, S.rcond
    w, c = Vector{T}(undef, n), Vector{T}(undef, n)
    for i in 1:m
        ok && gone[i] || continue
        w .= view(S.rows, :, i)
        # J - ww' ⪰ α² J: a relative error of J grows by at most 1/α², the condition number by 1/α.
        α² = _downdate!(S.triangle, w, c)
        drift = (drift + eps(T) / rcond) / α²
        ok = α² > 0 && drift < sqrt(eps(T))
        ok && (rcond *= sqrt(α²))
    end
    k = 0
    for i in 1:m
        gone[i] && continue
        k += 1
        k == i && continue
        S.rows[:, k] .= view(S.rows, :, i)
        S.offsets[k] = S.offsets[i]
    end
    S.m = k
    ok || return _refactor!(S)
    S.drift = drift
    _update_rank!(S)
    # A rank near the threshold is decided on the rows, not on a downdated triangle.
    _clearly_full(S) && _reusable(S) || return _refactor!(S)
    S.last_update = :downdate
    return _project_offsets!(S)
end

# `q` and `ρ` from the rows and a reusable triangle: a corrected solve of the normal equations.
function _project_offsets!(S::RowQR)
    Rt = _rowst(S)
    s = maximum(abs, _offsets(S); init = zero(eltype(S.q)))
    iszero(s) && (s = one(s))
    d = _offsets(S) ./ s                    # linear in d: scaled, so that R'd does not underflow
    x = _solve_precision(S, Rt * d)
    e = transpose(Rt) * x .- d
    x .-= _solve_triangles(S, Rt * e)
    LinearAlgebra.mul!(e, transpose(Rt), x)
    e .-= d
    LinearAlgebra.mul!(S.q, _upper(S), x)
    S.q .*= s
    S.ρ = norm(e) * s
    return S
end

"""
    set_offsets!(S::RowQR, d)

Replace all offsets and keep the triangle, ``O(mn)``. Refactors when the triangle is too ill
conditioned for the normal equations.
"""
function set_offsets!(S::RowQR{T}, d::AbstractVector{T}) where {T}
    length(d) == S.m || throw(DimensionMismatch("$(S.m) rows but $(length(d)) offsets"))
    _check_entries(d, "offsets", 2^10)      # as for the offsets a clamp derives
    _offsets(S) .= d
    _reusable(S) || return _refactor!(S)
    S.last_update = :offsets
    return _project_offsets!(S)
end

"""
    clamp_columns(S::RowQR, inds, values)

The system of the other coordinates, in their order, with `x[inds] = values`. Built from the ``n``
rows of the triangle, not the ``m`` stored ones, and at any rank of `S`. For new values at the same
coordinates call it again, or `set_offsets!(C, clamped_offsets(S, inds, values))` while `S` is
unchanged.
"""
function clamp_columns(S::RowQR{T}, inds::AbstractVector{<:Integer}, values::AbstractVector{T}) where {T}
    n = length(S.q)
    allunique(inds) && all(in(1:n), inds) ||
        throw(ArgumentError("clamped columns must be distinct and in 1:$n, got $inds"))
    clamped_offsets(S, inds, values)   # refuses before anything changes
    S.drift > 0 && _refactor!(S)       # the clamped system keeps only the triangle, so start exact
    free = setdiff(1:n, inds)
    return _row_qr(S.triangle[:, free], clamped_offsets(S, inds, values),
                   S.cost + S.ρ^2 / 2, _rank_rtol(S))
end

"The offsets of `clamp_columns(S, inds, values)`."
function clamped_offsets(S::RowQR{T}, inds::AbstractVector{<:Integer}, values::AbstractVector{T}) where {T}
    length(inds) == length(values) ||
        throw(DimensionMismatch("$(length(inds)) clamped columns but $(length(values)) values"))
    _check_entries(values, "clamped values")
    d = S.q .- S.triangle[:, inds] * values
    _check_entries(d, "offsets after clamping", 2^10)
    return d
end

function _require_full_rank(S::RowQR, what)
    _isfullrank(S) || throw(ArgumentError(
        "$what needs full column rank: the $(S.m) rows have numerical rank $(S.rank) of $(length(S.q))"))
    return nothing
end

_solve_triangles(S::RowQR, b) = (y = _upper(S)' \ b; LinearAlgebra.ldiv!(_upper(S), y))

# J x without an m × m product.
_apply_precision(Rt, x::AbstractVector) = Rt * (transpose(Rt) * x)
_apply_precision(Rt, x::AbstractMatrix) = (Rt * transpose(Rt)) * x

# J x = b, corrected once with the rows where the triangle allows it.
function _solve_precision(S::RowQR, b)
    x = _solve_triangles(S, b)
    _reusable(S) || return x
    Rt = _rowst(S)
    x .+= _solve_triangles(S, b .- _apply_precision(Rt, x))
    return x
end

"The unique minimiser; throws below full column rank."
function solution(S::RowQR)
    _require_full_rank(S, "a unique minimiser")
    return _upper(S) \ S.q
end

"""
    log_evidence(S::RowQR)

``\\log\\int e^{-c-\\|Rx-d\\|^2/2}\\,dx`` over the free coordinates; throws below full column rank, where
the integral is infinite.
"""
function log_evidence(S::RowQR{T}) where {T}
    _require_full_rank(S, "a finite Lebesgue integral")
    n = length(S.q)
    logabs = sum(i -> log(abs(S.triangle[i, i])), 1:n; init = zero(T))
    return -S.cost - S.ρ^2 / 2 + n * log(T(2π)) / 2 - logabs
end

"An orthonormal basis of the directions the rows leave free, one per column; empty at full rank."
function free_directions(S::RowQR)
    V = svd(S.triangle).V
    return V[:, S.rank+1:end]
end

function _finite_adjoint(rows, offsets)
    all(isfinite, rows) && all(isfinite, offsets) ||
        throw(ArgumentError("the adjoint overflows: the rows are too small for this element type"))
    return (; rows, offsets)
end

"""
    solution_adjoint(S::RowQR, x̄)

Gradients `(; rows, offsets)` of a scalar loss whose gradient at `solution(S)` is `x̄`.
"""
function solution_adjoint(S::RowQR{T}, x̄::AbstractVector{T}) where {T}
    _require_full_rank(S, "the adjoint of the minimiser")
    length(x̄) == length(S.q) || throw(DimensionMismatch("$(length(S.q)) coordinates but $(length(x̄)) in x̄"))
    x, Rt = solution(S), _rowst(S)
    w = _solve_precision(S, x̄)
    Rw = transpose(Rt) * w
    e = transpose(Rt) * x .- _offsets(S)
    return _finite_adjoint(.-(e .* w') .- Rw .* x', Rw)
end

"Gradients `(; rows, offsets)` of `log_evidence(S)`."
function log_evidence_adjoint(S::RowQR)
    _require_full_rank(S, "the adjoint of the evidence")
    x, Rt = solution(S), _rowst(S)
    e = transpose(Rt) * x .- _offsets(S)
    RJ⁻¹ = transpose(_solve_precision(S, Matrix(Rt)))
    return _finite_adjoint(.-(e .* x') .- RJ⁻¹, e)
end
