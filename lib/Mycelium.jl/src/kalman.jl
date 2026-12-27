# I50: the smoother of a linear-Gaussian state-space model by a parallel scan over square roots of the covariances, or one step after the other in covariance form; see `kalman.md`.
# Batched matrices have the batch as their first axis, (n, i, j); n = 1 stands for all. Vectors are (n, i, 1).

_bt(A) = permutedims(A, (1, 3, 2))
function _bmul(A, B)
    C = fill!(similar(A, promote_type(eltype(A), eltype(B)), max(size(A, 1), size(B, 1)), size(A, 2), size(B, 3)), 0)
    for k in axes(A, 3)
        @views C .+= A[:, :, k:k] .* B[:, k:k, :]
    end
    return C
end
_bsym(A) = (A .+ _bt(A)) ./ 2
_beye(like, T, d) = copyto!(similar(like, T, 1, d, d), reshape(Matrix{T}(LinearAlgebra.I, d, d), 1, d, d))
# M⁻¹B and log det M for positive definite M, by Gauss–Jordan elimination, which needs no pivoting for these
function _bsolve(M, B)
    d = size(M, 2); n = max(size(M, 1), size(B, 1)); T = promote_type(eltype(M), eltype(B))
    W = similar(M, T, n, d, d + size(B, 3)); @views W[:, :, 1:d] .= M; @views W[:, :, d+1:end] .= B
    ld = fill!(similar(M, T, n), 0)
    for k in 1:d
        p = W[:, k, k]; minimum(p) > 0 || _kalman_indefinite()
        ld .+= log.(p)
        row = W[:, k:k, :] ./ p; col = W[:, :, k:k]
        W .-= col .* row; @views W[:, k:k, :] .= row
    end
    return W[:, :, d+1:end], ld
end
_expand(A, n) = size(A, 1) == n ? A : repeat(A, n, 1, 1)
_bzero(x, n, i, j) = fill!(similar(x, n, i, j), 0)
_wide(xs...) = (n = maximum(x -> size(x, 1), xs); cat(map(x -> _expand(x, n), xs)...; dims = 3))
_tall(xs...) = (n = maximum(x -> size(x, 1), xs); cat(map(x -> _expand(x, n), xs)...; dims = 2))

# The first r columns of A Θ for the orthogonal Θ that makes the first r rows lower triangular (Householder reflections). With r rows the result L has LLᵀ = AAᵀ:
# a sum of covariances from their roots. Rows of zeros are allowed.
function _btria(A, r = size(A, 2))
    m = size(A, 3); W = copy(A); least = floatmin(eltype(A))
    for k in 1:min(r, m)
        v = W[:, k:k, k:m]; v ./= max.(maximum(abs, v; dims = 3), least)
        len = map(x -> x > 0 ? sqrt(x) : zero(x), sum(abs2, v; dims = 3))              # the root of zero has no derivative
        @views v[:, :, 1:1] .+= ifelse.(v[:, :, 1:1] .>= 0, len, .-len)
        scale = map(x -> x > 0 ? 2 / x : zero(x), sum(abs2, v; dims = 3))
        w = @view W[:, k:end, k:m]; w .-= (sum(w .* v; dims = 3) .* scale) .* v
        k < m && (@views W[:, k:k, k+1:m] .= 0)
    end
    return m >= r ? W[:, :, 1:r] : cat(W, _bzero(W, size(W, 1), size(W, 2), r - m); dims = 3)
end
# X = B L⁻¹ and X = B L⁻ᵀ for an invertible lower triangular L
function _bdiv(B, L)
    d = size(L, 2); X = copy(_expand(B, max(size(B, 1), size(L, 1))))
    for k in d:-1:1
        X[:, :, k:k] ./= L[:, k:k, k:k]
        k > 1 && (@views X[:, :, 1:k-1] .-= X[:, :, k:k] .* L[:, k:k, 1:k-1])
    end
    return X
end
function _bdivt(B, L)
    d = size(L, 2); X = copy(_expand(B, max(size(B, 1), size(L, 1))))
    for k in 1:d
        X[:, :, k:k] ./= L[:, k:k, k:k]
        k < d && (@views X[:, :, k+1:d] .-= X[:, :, k:k] .* _bt(L[:, k+1:d, k:k]))
    end
    return X
end
# G with M = GGᵀ for a positive semidefinite matrix on the host, by Cholesky's elimination with diagonal pivoting. M may have been rounded to Float32 before: what is
# left when no pivot dominates its column any more is rounding if it is that small, and else M is indefinite.
function _kalman_root(M::AbstractMatrix, definite)
    d = size(M, 1); A = (M .+ M') ./ 2; G = fill!(similar(A), 0); size_ = maximum(abs, LinearAlgebra.diag(A)); rank = 0
    for k in 1:d
        q, j = findmax(LinearAlgebra.diag(A)); q > 8d * eps(eltype(A)) * size_ && maximum(abs, A[:, j]) <= q || break
        G[:, k] .= A[:, j] ./ sqrt(q); A .-= G[:, k] .* G[:, k]'; A[:, j] .= 0; A[j, :] .= 0; rank = k
    end
    maximum(abs, A) <= 8d * eps(Float32) * size_ && (rank == d || !definite) || _kalman_indefinite()
    return G
end
# the same in the precision T with the steps first, on the device of `like`; computed in Float64 for narrower types
function _kalman_root(::Type{T}, M::AbstractArray, like; definite = false) where {T}
    host = Array(M); W = eltype(host) <: Union{Integer,Float16,Float32} ? Float64 : eltype(host)
    G = host isa AbstractMatrix ? reshape(_kalman_root(W.(host), definite), 1, size(host)...) : stack(C -> _kalman_root(W.(C), definite), eachslice(host; dims = 3); dims = 1)
    return copyto!(similar(like, T, size(G)), T.(G))
end

# Condition N(m, UUᵀ) on observations Hx + N(0, RRᵀ) = y: mean, root of the covariance, gain, the root Y of the predicted covariance of y, w = Y⁻¹(y − Hm), log p(y)
function _bcondition(m, U, H, R, y)
    p, d = size(H, 2), size(U, 2)
    F = _btria(_tall(_wide(_bmul(H, U), R), _wide(U, _bzero(U, 1, d, p))))
    Y = F[:, 1:p, 1:p]; minimum(k -> minimum(abs, Y[:, k, k]), 1:p) > 0 || _kalman_indefinite()
    KY = F[:, p+1:p+d, 1:p]; wt = _bdivt(_bt(y .- _bmul(H, m)), Y)
    l = .-(dropdims(sum(abs2, wt; dims = (2, 3)); dims = (2, 3)) .+ 2 .* sum(k -> log.(abs.(Y[:, k, k])), 1:p) .+ eltype(F)(p * log(2π))) ./ 2
    return m .+ _bmul(KY, _bt(wt)), F[:, p+1:p+d, p+1:p+d], _bdiv(KY, Y), Y, wt, l
end

# Filtering elements (Yaghoobi et al., Table 3): x_k | x_{k−1} ~ N(A x + b, UUᵀ), and the likelihood exp(−½|Zᵀx − s|²) of x_{k−1}. They carry η = Zs; s goes
# through the reflections as one more row, so that no large numbers are subtracted.
function _join_filter(i, j)
    d = size(i.U, 2); W, u, rest, D = _bupdate(i.b, i.U, j.Z, j.st)
    V = _btria(_tall(_wide(_bmul(_bt(i.A), rest[:, 1:d, :]), i.Z), _wide(rest[:, d+1:d+1, :], i.st)), d)
    return (A = _bmul(j.A, D(i.A)), b = _bmul(j.A, i.b .+ _bmul(W, u)) .+ j.b, U = _btria(_wide(_bmul(j.A, W), j.U)), st = V[:, d+1:d+1, :], Z = V[:, 1:d, :])
end
# N(m, UUᵀ) times exp(−½|Zᵀx − s|²) is N(m + Wu, WWᵀ). `rest` is what is left as a likelihood of m, Z above s, and D(A) = (I + UUᵀZZᵀ)⁻¹A. Nothing is
# divided by a covariance: the only triangle to invert has LLᵀ = I + UᵀZZᵀU.
function _bupdate(m, U, Z, st)
    d = size(U, 2); first_, second = 1:d, d+1:2d
    X = _btria(_tall(_wide(_bmul(_bt(U), Z), _beye(U, eltype(U), d)), _wide(Z, _bzero(Z, 1, d, d)), _wide(st .- _bmul(_bt(m), Z), _bzero(Z, 1, 1, d))), 2d)
    W = _bdivt(U, X[:, first_, first_]); L = _bt(X[:, second, first_])
    return W, _bt(X[:, 2d+1:2d+1, first_]), X[:, d+1:2d+1, second], A -> A .- _bmul(W, _bmul(L, A))
end

# all prefixes a₁, a₁⊗a₂, …, in 2 log₂ n steps
function _bscan(join, a)
    n = size(first(a), 1); n == 1 && return a
    at(x, r) = map(v -> v[r, :, :], x)
    s = _bscan(join, join(at(a, 1:2:2(n ÷ 2)), at(a, 2:2:n)))                  # the prefixes of even length
    odd = n == 2 ? at(s, 1:0) : join(at(s, 1:(n - 1) ÷ 2), at(a, 3:2:n))
    return map(a, s, odd) do x, even, o
        y = similar(x); @views begin; y[1:1, :, :] .= x[1:1, :, :]; y[2:2:n, :, :] .= even; y[3:2:n, :, :] .= o; end; y
    end
end
_brev(x) = map(v -> reverse(v; dims = 1), x)

_kalman_indefinite() = throw(ArgumentError("kalman_smoother: a covariance is not positive definite. R must be, and Q and P0 positive semidefinite; if they are, rounding is the \
    cause: use Float64"))

"""
    kalman_smoother(; A, Q, H, R, y, m0, P0, b = nothing, method = :auto, refine = nothing) -> (; mean, cov, cross, logZ, filtered_mean, filtered_cov)

The marginals of ``x_{k+1} = A x_k + b + \\mathcal N(0, Q)``, ``y_k = H x_k + \\mathcal N(0, R)``, ``x_1 \\sim \\mathcal N(m_0, P_0)`` given all of `y` (p, N), and given `y` up
to each time. `A` (d, d), `Q` (d, d), `b` (d) and `H` (p, d), `R` (p, p) may have a last axis for coefficients that change: N−1 for the first three (step ``k → k+1``), N for the others.
A step without an observation has `H = 0` in it, and any `R`; its density of `y` then counts in `logZ`.

`cross` holds ``\\mathrm{Cov}(x_k, x_{k+1})`` and `logZ` is ``\\log p(y)``. `method = :scan` takes ``O(\\log N)`` batched steps, `:sequential` one after the other on the host;
`:auto` is `:scan` for device arrays. All arrays must be on the same device. `Q` and `P0` may be singular; `R` must be positive definite. The scan carries triangular square roots of the
covariances, so noise far below `P0` keeps its accuracy in `Float32`, where [`smooth_chain`](@ref) loses digits. The roots of `Q`, `R` and `P0` are taken on the host, in `Float64` for
narrower types.

`refine` repeats the smoother that many times on what is left after subtracting the means found (``x = \\hat x + δ`` obeys the same model with `y`, `b` and `m0` replaced
by their residuals). That removes rounding errors of the means, which matter where a decaying state has little noise, and costs one more run each. By default the scan does it once in `Float32` and
warns if it moved a mean by more than a tenth of its standard deviation. In `Float64`, or with `refine = 0`, there is no such check.
`:sequential` computes in `Float64` for `Float32` inputs and returns `Float32`; it does not refine by default.
"""
function kalman_smoother(; A, Q, H, R, y::AbstractMatrix, m0::AbstractVector, P0::AbstractMatrix, b = nothing, method::Symbol = :auto,
                         refine::Union{Nothing,Integer} = nothing)
    p, N = size(y); d = length(m0)
    N >= 1 && d >= 1 && p >= 1 || throw(ArgumentError("kalman_smoother: y must have at least one row and one column, m0 at least one entry"))
    method in (:auto, :scan, :sequential) || throw(ArgumentError("kalman_smoother: method must be :auto, :scan or :sequential; got :$method"))
    for (name, M, s, n) in ((:A, A, (d, d), N - 1), (:Q, Q, (d, d), N - 1), (:H, H, (p, d), N), (:R, R, (p, p), N), (:P0, P0, (d, d), 0), (:b, b, (d,), N - 1))
        M === nothing && continue
        size(M) == s || size(M) == (s..., n) || throw(DimensionMismatch("kalman_smoother: $name has size $(size(M)); needs $s or $((s..., n))"))
    end
    T = float(promote_type(map(eltype, (A, Q, H, R, y, m0, P0))..., b === nothing ? Bool : eltype(b)))
    b === nothing && (b = fill!(similar(m0, T), 0))
    device = any(x -> _device_leaf(x) !== nothing, (A, Q, H, R, y, m0, P0, b))
    device && method === :sequential && throw(ArgumentError("kalman_smoother: :sequential runs on the host only"))
    scan = device || method === :scan
    refine === nothing && (refine = scan && eps(T) > 1e-10 ? 1 : 0)
    refine >= 0 || throw(ArgumentError("kalman_smoother: refine must not be negative"))
    W = T <: Union{Float16,Float32} ? Float64 : T            # the sequential recursion's own precision
    V, like = scan ? (T, m0) : (W, zeros(W, 0)); roots = (_kalman_root(V, Q, like), _kalman_root(V, R, like; definite = true), _kalman_root(V, P0, like))
    run(b, y, m0) = scan ? _kalman_scan(T, A, b, H, y, m0, roots) : map(v -> T.(v), _kalman_sequential(W, A, b, H, y, m0, roots))
    out = run(b, y, m0); moved = zero(T)
    for _ in 1:refine
        x = out.mean
        rest = N == 1 ? b : (_kalman_apply(A, x[:, 1:N-1]) .+ b) .- x[:, 2:N]
        δ = run(rest, y .- _kalman_apply(H, x), m0 .- x[:, 1])
        out = merge(δ, (mean = x .+ δ.mean, filtered_mean = x .+ δ.filtered_mean))
        moved = maximum(abs.(δ.mean) ./ sqrt.(max.(_columns_diag(δ.cov), floatmin(T))))
    end
    moved <= T(0.1) || @warn "kalman_smoother: rounding in $T moved a mean by $(round(moved; sigdigits = 2)) of its standard deviations; the means may be wrong. \
        Use Float64, or method = :sequential on the host" maxlog = 10
    return out
end

_kalman_apply(M::AbstractMatrix, x) = M * x
_kalman_apply(M, x) = permutedims(_bmul(permutedims(M, (3, 1, 2)), reshape(permutedims(x), size(x, 2), size(x, 1), 1))[:, :, 1])

# the diagonals of (d, d, n) as (d, n)
_columns_diag(C) = (d = size(C, 1); reshape(C, d * d, size(C, 3))[1:d+1:d*d, :])

function _kalman_scan(::Type{T}, A, b, H, y, m0, (Q, R, P0)) where {T}
    N = size(y, 2); d = length(m0); p = size(y, 1)
    mat(M) = T.(ndims(M) == 3 ? permutedims(M, (3, 1, 2)) : reshape(M, 1, size(M)...))
    vecs(v) = T.(ndims(v) == 2 ? reshape(permutedims(v), size(v, 2), size(v, 1), 1) : reshape(v, 1, :, 1))
    at(M, r) = size(M, 1) == 1 ? M : M[r, :, :]
    A, H, b, y, m0 = mat(A), mat(H), vecs(b), vecs(y), vecs(m0)
    out(M) = permutedims(M, (2, 3, 1)); outv(v) = permutedims(v[:, :, 1]); square(U) = _bsym(_bmul(U, _bt(U)))
    m1, U1, _, _, _, l1 = _bcondition(m0, P0, at(H, 1:1), at(R, 1:1), y[1:1, :, :])
    N == 1 && (P1 = out(square(U1)); return (mean = outv(m1), cov = P1, cross = P1[:, :, 1:0], logZ = sum(l1), filtered_mean = outv(m1), filtered_cov = P1))
    H2, R2, y2 = at(H, 2:N), at(R, 2:N), y[2:N, :, :]
    m, U, K, Y, w, _ = _bcondition(b, Q, H2, R2, y2)
    HA = _bmul(H2, A); Z = _tall(_bdivt(_bt(HA), Y), w)                      # J = ZZᵀ with Z = (HA)ᵀY⁻ᵀ, and s below it
    Z = p > d ? _btria(Z, d) : _wide(Z, _bzero(Z, 1, d + 1, d - p))
    top(first_, rest) = cat(first_, _expand(rest, N - 1); dims = 1); z(n) = _bzero(m0, 1, n, d)
    elements = (A = top(z(d), A .- _bmul(K, HA)), b = top(m1, m), U = top(U1, U), st = top(z(1), Z[:, d+1:d+1, :]), Z = top(z(d), Z[:, 1:d, :]))
    f = _bscan(_join_filter, elements)
    # log p(y_k | y_1 … y_{k−1}) from the predictions
    a, G = f.b[1:N-1, :, :], f.U[1:N-1, :, :]; pm = _bmul(A, a) .+ b
    logZ = sum(l1) + sum(last(_bcondition(pm, _btria(_wide(_bmul(A, G), Q)), H2, R2, y2)))
    # The likelihood of x_k by all later observations: the same scan from the end. The gain of the backward recursion divides by the covariance of the
    # prediction, which loses the past where that is nearly singular; this does not.
    later = _brev(_bscan((j, i) -> _join_filter(i, j), _brev(map(v -> v[2:N, :, :], elements))))
    none(v) = cat(v, _bzero(v, 1, size(v, 2), size(v, 3)); dims = 1); Z, st = none(later.Z), none(later.st)
    W, u, _, _ = _bupdate(f.b, f.U, Z, st); cov = square(W)
    # x_{k+1} given x_k and all observations is linear in x_k with the matrix D(A) of the step's element
    _, _, _, D = _bupdate(at(elements.b, 2:N), elements.U[2:N, :, :], Z[2:N, :, :], st[2:N, :, :])
    return (mean = outv(f.b .+ _bmul(W, u)), cov = out(cov), cross = out(_bmul(cov[1:N-1, :, :], _bt(D(elements.A[2:N, :, :])))), logZ, filtered_mean = outv(f.b),
            filtered_cov = out(square(f.U)))
end

# One step after the other, with LAPACK's QR of small matrices: a filter forwards, the likelihood exp(−½|Zx − s|²) of the later observations backwards, and their product.
# Written apart from the scan, so that each checks the other.
function _kalman_sequential(::Type{T}, A, b, H, y, m0, (Q, R, P0)) where {T}
    p, N = size(y); d = length(m0)
    at(M, k) = T.(ndims(M) == 3 ? M[:, :, k] : M); atv(v, k) = T.(ndims(v) == 2 ? v[:, k] : v); root(M, k) = M[size(M, 1) == 1 ? 1 : k, :, :]
    upper(M) = LinearAlgebra.qr(M).R; tri(M) = LinearAlgebra.UpperTriangular(M)
    fm, m, fP, P = zeros(T, d, N), zeros(T, d, N), zeros(T, d, d, N), zeros(T, d, d, N); cross = zeros(T, d, d, N - 1); G = Vector{Matrix{T}}(undef, N)
    pm, pG = T.(m0), root(P0, 1); logZ = zero(T); one_, o, d1, d2 = Matrix{T}(LinearAlgebra.I, d, d), zeros(T, p, d), 1:d, d+1:2d
    for k in 1:N
        Hk = at(H, k); F = upper([(Hk * pG)' pG'; root(R, k)' o]); Y = tri(F[1:p, 1:p])                 # YᵀY is the covariance of y_k given the past
        all(!iszero, LinearAlgebra.diag(Y)) || _kalman_indefinite()
        w = Y' \ (atv(y, k) - Hk * pm); logZ -= sum(abs2, w) / 2 + sum(log ∘ abs, LinearAlgebra.diag(Y)) + T(p * log(2π)) / 2
        fm[:, k] = pm + F[1:p, p+1:p+d]' * w; G[k] = permutedims(F[p+1:p+d, p+1:p+d]); fP[:, :, k] = G[k] * G[k]'
        k < N && (Ak = at(A, k); pm = Ak * fm[:, k] + atv(b, k); pG = permutedims(upper([(Ak * G[k])'; root(Q, k)'])))
    end
    Z, s = zeros(T, d, d), zeros(T, d)
    for k in N:-1:1
        F = upper([one_ zeros(T, d); Z*G[k] s-Z*fm[:, k]]); W = G[k] / tri(F[d1, d1])
        m[:, k] = fm[:, k] + W * F[d1, d+1]; P[:, :, k] = W * W'
        k < N && (cross[:, :, k] = P[:, :, k] * cross[:, :, k]')                                          # held D(A)
        k == 1 && break
        Rk, Ak, Qk = LinearAlgebra.lu(root(R, k)), at(A, k - 1), root(Q, k - 1)
        V = [Rk \ at(H, k); Z]; F = upper([one_ zeros(T, d, d) zeros(T, d); V*Qk V*Ak [Rk \ atv(y, k); s]-V*atv(b, k - 1)])       # x_k = A x_{k−1} + b + Qη, η integrated out
        Z, s = F[d2, d2], F[d2, 2d+1]; cross[:, :, k-1] = Ak - Qk * (tri(F[d1, d1]) \ F[d1, d2])          # x_k given x_{k−1} and all observations
    end
    return (mean = m, cov = P, cross, logZ, filtered_mean = fm, filtered_cov = fP)
end
