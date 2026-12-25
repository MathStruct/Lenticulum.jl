# ---------------------------------------------------------------------------
# Closed-form M-steps for the constraint factors (`MyceliumLearning.m_step`, `lib/Mycelium.jl/src/em.jl`).
#
# A constraint factor's residual is r = W φ with φ = [x; e_k] (x its continuous channels stacked,
# e_k the outcome's indicator) and W = [A, −B]: E_b[−log f] = ½ tr(Q⁻¹ W S_φ Wᵀ) + const, with
# S_φ = Σ_k [S_k m_k e_kᵀ; e_k m_kᵀ n_k e_k e_kᵀ] from the moment statistics. Minimising over the
# learned columns L of W with the others F fixed (a declared output, frozen paths) is weighted
# least squares, W_L = −W_F S_FL S_LL⁺, the same for every Q; directions S_LL does not see keep
# their old values. With nothing fixed the minimiser is W = 0 (LP-022), which is refused. The
# outcome weights are the masses n_k; `RegimeFactor` solves per outcome and, with learned noise,
# sets Q_k = W_k S_φ,k W_kᵀ / n_k.
#
# See `m_steps.md`.
# ---------------------------------------------------------------------------

# whether `path` (or a prefix of it) is frozen
_frozen_path(frozen, path::Symbol...) = frozen === :all || any(p -> length(p) <= length(path) && Tuple(p) == path[1:length(p)], frozen)

# W_L = −W_F S_FL S_LL⁺ + W_L (I − S_LL S_LL⁺), in place
function _solve_blocks!(W::AbstractMatrix, S::AbstractMatrix, learned::AbstractVector{Bool}, name)
    any(learned) || return W
    fixed = .!learned
    any(fixed) || throw(ArgumentError(
        "m_step: every coefficient of $name is learned, and the M-step of a relation normalised in its residual is A = 0 " *
        "(LP-022); declare an `output` channel or freeze a coefficient"))
    _device_leaf(W) === nothing || return _solve_device_blocks!(W, S, learned, fixed)
    SLL = Symmetric(Matrix(S[learned, learned]))
    P = LinearAlgebra.pinv(Matrix(SLL))
    W[:, learned] = -W[:, fixed] * S[fixed, learned] * P + W[:, learned] * (I - SLL * P)
    return W
end

# Keep the host spectral round trip out of the CPU solve's inference path.
function _solve_device_blocks!(W, S, learned, fixed)
    li, fi = findall(learned), findall(fixed)
    SLL, P = _host_spectral(S[li, li]) do block
        symmetric = Matrix(Symmetric(block))
        return symmetric, LinearAlgebra.pinv(symmetric)
    end
    W[:, li] .= -W[:, fi] * S[fi, li] * P + W[:, li] * (_eye(W, eltype(W), length(li)) - SLL * P)
    return W
end

function _normalised_logw(n)
    t = sum(n)
    floor = oftype(float(t), floatmin(typeof(float(LenticulumCore.stop_gradient(t)))))
    # log of the quotient where it is a normal number (accurate near log 1 = 0); a difference of logs
    # where it underflows, as floor / t does at large t (LP-113, LT-H5; the difference alone lost
    # the weights near 1, review of Q31)
    tf = max(t, floor)
    lt = log(tf)
    logw(ni) = (r = max(ni, floor) / tf; r >= floor ? log(r) : log(max(ni, floor)) - lt)
    return logw.(n)
end

# the column ranges of each channel in x
_channel_cols(dims) = (o = cumsum([0; dims]); [(o[j] + 1):o[j + 1] for j in eachindex(dims)])

function _learned_columns(f, st, frozen, K, outcome_name)
    d = sum(st.dims; init = 0)
    learned = falses(d + K)
    for (j, r) in enumerate(_channel_cols(st.dims))
        c = st.channels[j]
        (c === f.output || _frozen_path(frozen, :A, c)) || (learned[r] .= true)
    end
    _frozen_path(frozen, outcome_name) || (learned[(d + 1):end] .= true)
    return learned
end

function MyceliumLearning.m_step(f::Union{LinearConstraintFactor,SwitchingConstraintFactor}, st::MyceliumLearning.MomentStats, ps, frozen)
    A = _coeffs(f, ps)
    sw = f isa SwitchingConstraintFactor
    device = _first_device((st.S, ps))
    C = sw ? _matrix(_on_device(device, ps.b)) : reshape(_on_device(device, ps.c), :, 1)
    name = sw ? :b : :c
    K = size(C, 2)
    length(st.n) == K || throw(DimensionMismatch("m_step: $(length(st.n)) outcomes in the statistics, $K in the factor"))
    # not `dropdims`: on Julia 1.12 it throws for a static array
    Sxx = reshape(sum(st.S; dims = 3), size(st.S, 1), size(st.S, 2))
    Sφ = if device === nothing
        [Sxx st.m; st.m' Diagonal(st.n)]
    else
        m = _on_device(device, st.m)
        n = _on_device(device, st.n)
        vcat(hcat(_on_device(device, Sxx), m), hcat(_matrix(m'), _matrix(Diagonal(n))))
    end
    W = hcat((_matrix(_on_device(device, A[c])) for c in st.channels)..., -C) .* one(eltype(Sφ))
    _solve_blocks!(W, Sφ, _learned_columns(f, st, frozen, K, name), nameof(typeof(f)))
    cols = _channel_cols(st.dims)
    d = sum(st.dims; init = 0)
    newA = NamedTuple{keys(ps.A)}(map(c -> W[:, cols[findfirst(==(c), st.channels)]], keys(ps.A)))
    Cn = -W[:, (d + 1):end]
    out = merge(ps, (A = newA,), sw ? (b = Cn,) : (c = vec(Cn),))
    sw && !_frozen_path(frozen, :logw) && (out = merge(out, (logw = _normalised_logw(_on_device(device, st.n)),)))
    return out
end

function MyceliumLearning.m_step(f::RegimeFactor, st::MyceliumLearning.MomentStats, ps, frozen)
    A = _coeffs(f, ps)
    K = f.K
    length(st.n) == K || throw(DimensionMismatch("m_step: $(length(st.n)) outcomes in the statistics, $K in the factor"))
    learned = _learned_columns(f, st, frozen, 1, :b)
    cols = _channel_cols(st.dims)
    d = sum(st.dims; init = 0)
    T = promote_type(eltype(ps.b), eltype(st.S), eltype(st.m), eltype(st.n), f.learn_noise ? eltype(ps.L) : Bool, map(eltype, values(A))...)
    device = _first_device((st.S, ps))
    cast(x) = device === nothing ? Array{T}(x) : _on_device(device, T.(x))
    newA = map(c -> cast(A[c]), NamedTuple{keys(ps.A)}(keys(ps.A)))
    b = cast(ps.b)
    L = f.learn_noise ? cast(ps.L) : nothing
    learn_noise = f.learn_noise && !_frozen_path(frozen, :L)
    for k in 1:K
        n = _entry(st.n, k)
        n > 0 || continue
        Sφ = _on_device(device, _moment_gram(st, k, n))
        W = hcat((_matrix(_on_device(device, A[c][:, :, k])) for c in st.channels)..., -b[:, k])
        _solve_blocks!(W, Sφ, learned, :RegimeFactor)
        for c in keys(ps.A)
            newA[c][:, :, k] .= W[:, cols[findfirst(==(c), st.channels)]]
        end
        b[:, k] .= -W[:, d + 1]
        if learn_noise
            Q = W * Sφ * W' ./ n
            Cq = _symmetric_cholesky(Q; check = false)
            LinearAlgebra.issuccess(Cq) || continue          # a degenerate outcome keeps its noise
            Lk = LenticulumCore._lower_matrix(Cq)
            L[:, :, k] .= LinearAlgebra.tril(Lk, -1) + _matrix(Diagonal(log.(_device_diag(Lk))))
        end
    end
    out = merge(ps, (A = newA, b = b))
    _frozen_path(frozen, :logw) || (out = merge(out, (logw = _normalised_logw(_on_device(device, st.n)),)))
    learn_noise && (out = merge(out, (L = L,)))
    return out
end

# What of a factor besides its parameters enters its m_step's minimiser, so that tied factors pool
# their statistics only when these agree: the fixed output coefficient enters the minimiser (W_F),
# and so does the fixed noise — a common noise precision cancels within one factor's regression but
# not across tied factors with different ones, where the pooled objective is a different weighted
# least squares (GH-16). A learned noise is a parameter, tied through `ps` already, so only the fixed
# one is listed.
MyceliumLearning.m_step_signature(f::Union{LinearConstraintFactor,SwitchingConstraintFactor}) = (f.output, f.output_coeff, f.Q)
MyceliumLearning.m_step_signature(f::RegimeFactor) =
    f.learn_noise ? (f.output, f.output_coeff) : (f.output, f.output_coeff, f.Q)
MyceliumLearning.m_step_signature(f::GaussianFactor) = f.noise_learning === nothing ? f.Q : _noise_signature(f.noise_learning)
# The covariance is taken about the fixed mean, so priors with different means cannot pool one second moment.
MyceliumLearning.m_step_signature(f::GaussianPrior) = f.noise_learning === nothing ? nothing : (f.μ, _noise_signature(f.noise_learning))
_noise_signature(c) = (c.diagonal, c.isotropic, c.floor, _prior_signature(c.prior))
_prior_signature(::Nothing) = nothing
_prior_signature(p::WishartPrecisionPrior) = (p.df, p.scale)
_prior_signature(p::LogNormalVariancePrior) = (p.logmean, p.logstd)

# --- The Gaussian factors ---------------------------------------------------------------------

# Learned noise from a covariance estimate: the eigenvalue floor applied as `_noise_metrics` does
# (covariance eigenvalues at least `floor`), then the factor's own coordinates.
function _noise_from_cov(c, Q)
    Q = _matrix(Q)
    c.prior === nothing || return _map_noise(c, c.prior, Q)
    primal = LenticulumCore.stop_gradient(zero(eltype(Q)))
    floor = oftype(primal, LenticulumCore.stop_gradient(c.floor))
    # one variance for all dimensions: their mean is the maximiser
    c.isotropic && return (noise = (log_precision = -log.(max.(_mean_entry(_device_diag(Q)), floor)),),)
    c.diagonal && return (noise = (log_precision = -log.(max.(_device_diag(Q), floor)),),)
    E = _eigen(Symmetric(Q))
    return _noise_parameters(c, _matrix(Symmetric(E.vectors * Diagonal(max.(E.values, floor)) * E.vectors')))
end
_learns_noise(f, frozen) = f.noise_learning !== nothing && !_frozen_path(frozen, :noise)

# MAP noise (L2): the minimiser of ½ (log|Q| + tr Q⁻¹S) − log p(Q), the prior counted once per node as in the
# free energy. No floor, as in `_noise_metrics`.
function _map_noise(c, p::WishartPrecisionPrior, S)
    T, d = eltype(S), size(S, 1)
    ν = T(p.df)
    ν > d || throw(ArgumentError("m_step: with a Wishart prior of df = $(p.df) ≤ dimension $d on every node the free energy has no " *
        "minimum in the noise (the covariance grows without bound); raise df, or freeze :noise"))
    Vi = _symmetric_inv(_on_device(_device_leaf(S), _at_eltype(T, p.scale)))
    return _noise_parameters(c, _matrix(Symmetric((S .+ Vi) ./ (ν - d))))
end
# Per variance v = eᵘ: ½ (u + s e⁻ᵘ) + u + (u − m)²/2σ² has the root u = m − 3σ²/2 + W(½ σ² s e^{3σ²/2 − m}), W Lambert's function.
function _map_noise(c, p::LogNormalVariancePrior, S)
    T, device = eltype(S), _device_leaf(S)
    on(x) = x isa Real ? T(x) : _on_device(device, T.(x))
    m, v = on(p.logmean), on(p.logstd) .^ 2
    tiny = floatmin(typeof(float(LenticulumCore.stop_gradient(zero(T)))))
    low = m .- 3 .* v ./ 2
    logz = log.(max.(_device_diag(S), tiny)) .+ log.(v ./ 2) .- low
    return (noise = (log_precision = .-(low .+ _lambertw_exp.(logz)),),)
end
# W(eˡ), the root of w + log w = l: Newton's steps rise to it from the second on, and eight reach rounding error from this start.
function _lambertw_exp(l)
    l = max(l, oftype(l, log(floatmin(typeof(LenticulumCore.stop_gradient(l))))))
    w = l > 1 ? l - log(l) : exp(l) / (1 + exp(l))
    for _ in 1:8
        w = w * (1 + l - log(w)) / (1 + w)
    end
    return w
end

# y = Ax + b + ε: weighted least squares in A and b with the coefficient of y fixed (identity), and
# with learned noise the residual covariance, or its MAP value under a noise prior.
function MyceliumLearning.m_step(f::GaussianFactor, st::MyceliumLearning.MomentStats, ps, frozen)
    cols = _channel_cols(st.dims)
    ix = findfirst(==(f.in_channel), st.channels); iy = findfirst(==(f.out_channel), st.channels)
    d = sum(st.dims)
    n = _only_entry(st.n)
    Sφ = _moment_gram(st, 1, n)
    device = _first_device((Sφ, ps))
    Sφ = _on_device(device, Sφ)
    T = promote_type(eltype(ps.A), eltype(ps.b), eltype(Sφ))
    W = _zeros_like(Sφ, T, f.nout, d + 1)
    W[:, cols[ix]] .= -_on_device(device, ps.A)
    W[:, cols[iy]] .= _eye(W, T, f.nout)
    W[:, d + 1] .= -_on_device(device, ps.b)
    learned = falses(d + 1)
    _frozen_path(frozen, :A) || (learned[cols[ix]] .= true)
    _frozen_path(frozen, :b) || (learned[d + 1] = true)
    _solve_blocks!(W, Sφ, learned, :GaussianFactor)
    out = merge(ps, (A = -W[:, cols[ix]], b = -W[:, d + 1]))
    _learns_noise(f, frozen) && n > 0 && (out = merge(out, _noise_from_cov(f.noise_learning, W * Sφ * W' ./ n)))
    return out
end

# A Gaussian prior's mean is fixed; with learned noise its covariance is E[(x − μ)(x − μ)ᵀ], or the MAP value.
function MyceliumLearning.m_step(f::GaussianPrior, st::MyceliumLearning.MomentStats, ps, frozen)
    _learns_noise(f, frozen) || return nothing
    n = _only_entry(st.n)
    n > 0 || return nothing
    device = _first_device((st.S, ps, f.μ))
    μ = _on_device(device, float.(f.μ)); m = _on_device(device, st.m[:, 1])
    Q = (_on_device(device, st.S[:, :, 1]) .- m * μ' .- μ * m' .+ n .* (μ * μ')) ./ n
    return merge(ps, _noise_from_cov(f.noise_learning, Q))
end


function _moment_gram(st, k, n)
    m = st.m[:, k]
    v = _on_device(_device_leaf(m), fill(n, 1, 1))
    return _device_leaf(m) === nothing ? [st.S[:, :, k] m; m' n] :
           vcat(hcat(st.S[:, :, k], m), hcat(_matrix(m'), v))
end

# --- Offsets alone, for `collapsed_em_step` (S3) ---------------------------------------------------

const _OffsetFactor = Union{LinearConstraintFactor,SwitchingConstraintFactor,RegimeFactor,GaussianFactor}
_offset_name(::LinearConstraintFactor) = :c
_offset_name(::Union{SwitchingConstraintFactor,RegimeFactor,GaussianFactor}) = :b
MyceliumLearning.learns_offsets(f::_OffsetFactor, frozen) = !_frozen_path(frozen, _offset_name(f))

function MyceliumLearning.offset_parameters(f::_OffsetFactor, ps, C, n, frozen)
    name = _offset_name(f)
    old = getfield(ps, name)
    device = _first_device(ps)
    new = NamedTuple{(name,)}((_on_device(device, old isa AbstractVector ? vec(C) : _matrix(C)),))
    out = _frozen_path(frozen, name) ? ps : merge(ps, new)
    haskey(ps, :logw) && !_frozen_path(frozen, :logw) && (out = merge(out, (logw = _normalised_logw(_on_device(device, n)),)))
    return out
end

function MyceliumLearning.learns_only_offsets(f::Union{LinearConstraintFactor,SwitchingConstraintFactor}, frozen)
    return all(c -> c === f.output || _frozen_path(frozen, :A, c), keys(f.dims))
end
function MyceliumLearning.learns_only_offsets(f::RegimeFactor, frozen)
    return all(c -> c === f.output || _frozen_path(frozen, :A, c), keys(f.dims)) && !(f.learn_noise && !_frozen_path(frozen, :L))
end
MyceliumLearning.learns_only_offsets(f::GaussianFactor, frozen) = _frozen_path(frozen, :A) && !_learns_noise(f, frozen)
MyceliumLearning.learns_only_offsets(f::GaussianPrior, frozen) = !_learns_noise(f, frozen)
