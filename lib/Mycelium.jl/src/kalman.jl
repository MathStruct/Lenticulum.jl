# I50: the smoother of a linear-Gaussian state-space model in covariance form, by a parallel scan or one step after the other; see `kalman.md`.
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
# G with J = GGᵀ for positive semidefinite J; a pivot at the level of rounding counts as zero
function _broot(J)
    d = size(J, 2); T = eltype(J); A = copy(J); G = fill!(similar(J), 0)
    tol, least = 8d * eps(T), floatmin(T)                                       # outside: a device closure cannot hold a type
    for k in 1:d
        s = map((p, q) -> p > max(tol * q, least) ? inv(sqrt(p)) : zero(p), A[:, k, k], J[:, k, k])
        c = A[:, k:d, k:k] .* s; @views G[:, k:d, k:k] .= c
        @views A[:, k:d, k:d] .-= c .* _bt(c)
    end
    return G
end

# Condition N(m, C) on observations Hx + N(0, R) = y: gain, new covariance in Joseph's form, log det S and the residual solved
function _bcondition(m, C, H, R, y)
    CH = _bmul(C, _bt(H)); S = _bsym(_bmul(H, CH) .+ R); e = y .- _bmul(H, m); p = size(H, 2)
    n = max(size(S, 1), size(e, 1))
    X, ld = _bsolve(S, cat(_expand(_bt(CH), n), _expand(e, n); dims = 3))
    K, w = _bt(X[:, :, 1:end-1]), X[:, :, end:end]
    IKH = _beye(C, eltype(X), size(C, 2)) .- _bmul(K, H)
    return m .+ _bmul(CH, w), _bsym(_bmul(_bmul(IKH, C), _bt(IKH)) .+ _bmul(_bmul(K, R), _bt(K))), IKH, w, -(ld .+ dropdims(sum(e .* w; dims = (2, 3)); dims = (2, 3)) .+ eltype(X)(p * log(2π))) ./ 2
end
_expand(A, n) = size(A, 1) == n ? A : repeat(A, n, 1, 1)

# Filtering elements (Särkkä & García-Fernández 2021, Lemma 8): x_k | x_{k−1} ~ N(A x + b, C), and the likelihood exp(ηᵀx − ½xᵀJx) of x_{k−1}.
function _join_filter(i, j)
    G = _broot(j.J); CG = _bmul(i.C, G); d = size(G, 2)
    M = _bsym(_bmul(_bt(G), CG)) .+ _beye(G, eltype(G), d)                    # ≥ I, so its factorisation is safe
    X, _ = _bsolve(M, cat(_bt(CG), _bt(G); dims = 3))
    W, V = _bt(X[:, :, 1:d]), X[:, :, d+1:2d]                                  # C G M⁻¹ and M⁻¹Gᵀ
    D = _beye(G, eltype(G), d) .- _bmul(W, _bt(G))                             # (I + C J)⁻¹
    AD = _bmul(j.A, D); AW = _bmul(j.A, W); GA = _bmul(_bt(G), i.A)
    r = j.η .- _bmul(j.J, i.b)
    return (A = _bmul(AD, i.A), b = _bmul(AD, i.b .+ _bmul(i.C, j.η)) .+ j.b,
            C = _bsym(_bmul(_bmul(AD, i.C), _bt(AD)) .+ _bmul(AW, _bt(AW)) .+ j.C),
            η = _bmul(_bt(i.A), _bmul(_bt(D), r)) .+ i.η, J = _bsym(_bmul(_bt(GA), _bmul(V, i.A)) .+ i.J))
end
# Smoothing elements: x_k | x_{k+1} ~ N(E x + g, L). `later` comes first, since the scan runs from the end.
_join_smooth(later, i) = (E = _bmul(i.E, later.E), g = _bmul(i.E, later.g) .+ i.g, L = _bsym(_bmul(_bmul(i.E, later.L), _bt(i.E)) .+ i.L))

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
    cause: in Float32 the scan fails where the noise is very small against P0 (use Float64, or method = :sequential on the host)"))

"""
    kalman_smoother(; A, Q, H, R, y, m0, P0, b = nothing, method = :auto, refine = nothing) -> (; mean, cov, cross, logZ, filtered_mean, filtered_cov)

The marginals of ``x_{k+1} = A x_k + b + \\mathcal N(0, Q)``, ``y_k = H x_k + \\mathcal N(0, R)``, ``x_1 \\sim \\mathcal N(m_0, P_0)`` given all of `y` (p, N), and given `y` up
to each time. `A` (d, d), `Q` (d, d), `b` (d) and `H` (p, d), `R` (p, p) may have a last axis for coefficients that change: N−1 for the first three (step ``k → k+1``), N for the others.
A step without an observation has `H = 0` in it, and any `R`; its density of `y` then counts in `logZ`.

`cross` holds ``\\mathrm{Cov}(x_k, x_{k+1})`` and `logZ` is ``\\log p(y)``. `method = :scan` takes ``O(\\log N)`` batched steps, `:sequential` one after the other on the host;
`:auto` is `:scan` for device arrays. All arrays must be on the same device. The recursions carry covariances, so `Q` and `P0` may be singular and very small noise keeps its accuracy
in `Float32`, where [`smooth_chain`](@ref) loses digits. `R` must be positive definite.

`refine` repeats the smoother that many times on what is left after subtracting the means found (``x = \\hat x + δ`` obeys the same model with `y`, `b` and `m0` replaced
by their residuals). That removes rounding errors of the means where a few precise observations shrink a large uncertainty, and costs one more run each. By default the scan does it once in `Float32` and
warns if it moved a mean by more than a tenth of its standard deviation: then the covariances and `logZ` may be wrong too. In `Float64`, or with `refine = 0`, there is no such check.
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
    run(b, y, m0; check = false) = scan ? _kalman_scan(T, A, b, Q, H, R, y, m0, P0; check) : (map(v -> T.(v), _kalman_sequential(W, A, b, Q, H, R, y, m0, P0)), zero(T))
    out, lost = run(b, y, m0; check = eps(T) > 1e-10); moved = zero(T)
    for _ in 1:refine
        x = out.mean
        rest = N == 1 ? b : (_kalman_apply(A, x[:, 1:N-1]) .+ b) .- x[:, 2:N]
        δ, _ = run(rest, y .- _kalman_apply(H, x), m0 .- x[:, 1])
        out = merge(δ, (mean = x .+ δ.mean, filtered_mean = x .+ δ.filtered_mean))
        moved = maximum(abs.(δ.mean) ./ sqrt.(max.(_columns_diag(δ.cov), floatmin(T))))
    end
    moved <= T(0.1) || @warn "kalman_smoother: rounding in $T moved a mean by $(round(moved; sigdigits = 2)) of its standard deviations; the means, covariances and logZ may be wrong. \
        The noise is very small against P0: use Float64, or method = :sequential on the host" maxlog = 10
    lost <= T(0.1) || @warn "kalman_smoother: rounding in $T hides a nearly singular direction of the predicted covariance from the scan; smoothed covariances may be too \
        large and means off. Use Float64, or method = :sequential on the host" maxlog = 10
    return out
end

_kalman_apply(M::AbstractMatrix, x) = M * x
_kalman_apply(M, x) = permutedims(_bmul(permutedims(M, (3, 1, 2)), reshape(permutedims(x), size(x, 2), size(x, 1), 1))[:, :, 1])

# the diagonals of (d, d, n) as (d, n)
_columns_diag(C) = (d = size(C, 1); reshape(C, d * d, size(C, 3))[1:d+1:d*d, :])

# The moments, and with `check` the largest share of a smoothed variance that the gain has lost
function _kalman_scan(::Type{T}, A, b, Q, H, R, y, m0, P0; check = false) where {T}
    N = size(y, 2); d = length(m0)
    mat(M) = T.(ndims(M) == 3 ? permutedims(M, (3, 1, 2)) : reshape(M, 1, size(M)...))
    vecs(v) = T.(ndims(v) == 2 ? reshape(permutedims(v), size(v, 2), size(v, 1), 1) : reshape(v, 1, :, 1))
    at(M, r) = size(M, 1) == 1 ? M : M[r, :, :]
    A, Q, H, R, P0, b, y, m0 = mat(A), mat(Q), mat(H), mat(R), mat(P0), vecs(b), vecs(y), vecs(m0)
    m1, P1, _, _, l1 = _bcondition(m0, P0, at(H, 1:1), at(R, 1:1), y[1:1, :, :])
    out(M) = permutedims(M, (2, 3, 1)); outv(v) = permutedims(v[:, :, 1])
    N == 1 && return ((mean = outv(m1), cov = out(P1), cross = out(P1)[:, :, 1:0], logZ = sum(l1), filtered_mean = outv(m1), filtered_cov = out(P1)), zero(T))
    H2, R2, y2 = at(H, 2:N), at(R, 2:N), y[2:N, :, :]
    m, C, IKH, w, _ = _bcondition(b, Q, H2, R2, y2)
    HA = _bmul(H2, A); S = _bsym(_bmul(H2, _bmul(Q, _bt(H2))) .+ R2)
    SHA, _ = _bsolve(S, HA)
    top(first_, rest) = cat(first_, _expand(rest, N - 1); dims = 1); z(x) = fill!(similar(x, T, 1, size(x, 2), size(x, 3)), 0)
    AA = _bmul(IKH, A); η = _bmul(_bt(HA), w); J = _bsym(_bmul(_bt(HA), SHA))
    f = _bscan(_join_filter, (A = top(z(AA), AA), b = top(m1, m), C = top(P1, C), η = top(z(η), η), J = top(z(J), J)))
    fm, fP = f.b, f.C
    # log p(y_k | y_1 … y_{k−1}) from the predictions
    a, P = fm[1:N-1, :, :], fP[1:N-1, :, :]
    AP = _bmul(A, P); pm = _bmul(A, a) .+ b; pP = _bsym(_bmul(AP, _bt(A)) .+ Q)
    logZ = sum(l1) + sum(_bcondition(pm, pP, H2, R2, y2)[5])
    # The gain E = P Aᵀ (A P Aᵀ + Q)⁻¹ through a root of the prediction's covariance if Q leaves it singular
    E = _bt(_bgain(pP, AP)); IEA = _beye(P, T, d) .- _bmul(E, A)
    given(E, IEA) = _bsym(_bmul(_bmul(IEA, P), _bt(IEA)) .+ _bmul(_bmul(E, Q), _bt(E)))
    L = given(E, IEA)
    bottom(rest, last_) = cat(rest, last_; dims = 1)
    s = _brev(_bscan(_join_smooth, _brev((E = bottom(E, z(E)), g = bottom(a .- _bmul(E, pm), fm[N:N, :, :]), L = bottom(L, fP[N:N, :, :])))))
    out_ = (mean = outv(s.g), cov = out(s.L), cross = out(_bmul(E, s.L[2:N, :, :])), logZ, filtered_mean = outv(fm), filtered_cov = out(fP))
    check || return out_, zero(T)
    # A variance given the next state that a sharper gain lowers is information the gain above has lost (LP-124, 15)
    E2 = _bgain_root(A, P, Q); D = out(L .- given(E2, _beye(P, T, d) .- _bmul(E2, A)))
    return out_, maximum(_columns_diag(D) ./ max.(_columns_diag(out_.cov)[:, 1:N-1], floatmin(T)))
end
# M⁺B for positive semidefinite M with the columns of B in its range: eliminate, skipping pivots at the level of rounding
function _bgain(M, B)
    d = size(M, 2); T = eltype(M); W = cat(M, B; dims = 3)
    tol, least = 8d * eps(T), floatmin(T)
    for k in 1:d
        s = map((p, q) -> p > max(tol * q, least) ? inv(p) : zero(p), W[:, k, k], M[:, k, k])
        row = W[:, k:k, :] .* s; col = W[:, :, k:k]
        W .-= col .* row; @views W[:, k:k, :] .= row
    end
    return W[:, :, d+1:end]
end
# The same gain from roots P = GGᵀ and Q = UUᵀ: Eᵀ solves [AG U]ᵀ Eᵀ = [G 0]ᵀ in the least-squares sense, by Gram–Schmidt on both sides together. It
# sees a pivot of 10⁻⁶ of the prediction's covariance as 10⁻³ in the root. The scan uses it only to notice what `_bgain` has lost: the large gains it finds
# multiply the scan's rounding errors, and the results were worse with it (`kalman.md`).
function _bgain_root(A, P, Q)
    G = _broot(P); d = size(G, 2); T = eltype(G)
    V = _bt(_bmul(A, G)); n = size(V, 1)
    W = cat(cat(V, _expand(_bt(_broot(Q)), n); dims = 2), cat(_expand(_bt(G), n), fill!(similar(G, T, n, d, d), 0); dims = 2); dims = 3)
    tol, least = (8d * eps(T))^2, floatmin(T)
    size0 = sum(abs2, W[:, :, 1:d]; dims = 2)
    X = fill!(similar(W, T, n, d, 2d), 0)                                      # the coefficients of the columns to the right in each direction
    for k in 1:d
        q = W[:, :, k:k]
        s = map((p, p0) -> p > max(tol * p0, least) ? inv(p) : zero(p), sum(abs2, q; dims = 2), size0[:, :, k:k])
        c = sum(q .* W[:, :, k+1:2d]; dims = 2) .* s
        @views W[:, :, k+1:2d] .-= q .* c; @views X[:, k:k, k+1:2d] .= c
    end
    Et = X[:, :, d+1:2d]
    for k in d-1:-1:1
        @views Et[:, k:k, :] .-= _bmul(X[:, k:k, k+1:d], Et[:, k+1:d, :])
    end
    return _bt(Et)
end

function _kalman_sequential(::Type{T}, A, b, Q, H, R, y, m0, P0) where {T}
    p, N = size(y); d = length(m0)
    at(M, k) = T.(ndims(M) == 3 ? M[:, :, k] : M); atv(v, k) = T.(ndims(v) == 2 ? v[:, k] : v)
    sym(M) = (M .+ M') ./ 2
    fm, fP, m, P = zeros(T, d, N), zeros(T, d, d, N), zeros(T, d, N), zeros(T, d, d, N); cross = zeros(T, d, d, N - 1)
    pm, pP = T.(m0), T.(Matrix(P0)); logZ = zero(T); E = Vector{Matrix{T}}(undef, N - 1); L = Vector{Matrix{T}}(undef, N - 1); g = Vector{Vector{T}}(undef, N - 1)
    for k in 1:N
        Hk, Rk = at(H, k), at(R, k); PH = pP * Hk'; S = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(sym(Hk * PH + Rk)); check = false)
        LinearAlgebra.issuccess(S) || _kalman_indefinite()
        e = atv(y, k) - Hk * pm; w = S \ e; K = (S \ PH')'; IKH = LinearAlgebra.I - K * Hk
        logZ -= (logdet(S) + LinearAlgebra.dot(e, w) + T(p * log(2π))) / 2
        fm[:, k] = pm + PH * w; fP[:, :, k] = sym(IKH * pP * IKH' + K * Rk * K')
        k == N && break
        Ak, Qk, Pk = at(A, k), at(Q, k), fP[:, :, k]
        a = pm + PH * w; AP = Ak * Pk; pm = Ak * a + atv(b, k); pP = sym(AP * Ak' + Qk)
        E[k] = permutedims(_bgain(reshape(pP, 1, d, d), reshape(AP, 1, d, d))[1, :, :]); IEA = LinearAlgebra.I - E[k] * Ak
        L[k] = sym(IEA * Pk * IEA' + E[k] * Qk * E[k]'); g[k] = a - E[k] * pm
    end
    m[:, N] = fm[:, N]; P[:, :, N] = fP[:, :, N]
    for k in N-1:-1:1
        m[:, k] = E[k] * m[:, k+1] + g[k]; cross[:, :, k] = E[k] * P[:, :, k+1]; P[:, :, k] = sym(cross[:, :, k] * E[k]' + L[k])
    end
    return (mean = m, cov = P, cross, logZ, filtered_mean = fm, filtered_cov = fP)
end
