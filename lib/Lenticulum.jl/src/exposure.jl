# ---------------------------------------------------------------------------
# The linear-Gaussian factor with exposed weight and/or bias (L-SPEC-003 §1.2).
#
# With a point input x0, the residual r = y - A x0 - b is linear in (vec A, b, y) jointly:
# A x0 = (x0ᵀ ⊗ I) vec A. So the factor is linear-Gaussian in whichever of those blocks carry
# beliefs, and its messages and Bethe term are exact closed forms. A belief on x as well
# would make it bilinear (x times A), which is not implemented.
#
# The generic wrapper is Mycelium's `expose`; see `exposure.md` beside this file.
# ---------------------------------------------------------------------------

function Mycelium.supports_parameter_polarity(f::GaussianFactor, p::LenticulumCore.Polarity)
    _shadows_blocks(f) && return false
    ks = keys(p)
    all(k -> k in (f.in_channel, f.out_channel, :A, :b), ks) || return false
    any(k -> k in (:A, :b), ks) || return false
    p[f.in_channel] isa LenticulumCore.Observed || return false   # a point input is required
    us = Tuple(k for k in ks if p[k] isa LenticulumCore.Unobserved)
    return length(us) == 1 && only(us) !== f.in_channel
end

# The blocks of r = y - A x0 - b as (key, coefficient in r, belief). A block that is not
# exposed is the point `ps.A` or `ps.b`; an exposed block without a message is `nothing`.
# The belief path keys blocks :A and :b beside the channels, so channels with those names
# would be ambiguous (a channel named :noise, say, is fine).
_shadows_blocks(f::GaussianFactor) = f.in_channel in (:A, :b) || f.out_channel in (:A, :b)

function _exposed_blocks(f::GaussianFactor, msgs, ps, Q)
    _shadows_blocks(f) && throw(ArgumentError(
        "a GaussianFactor with a channel named :A or :b can expose parameters only as points; rename the channel"))
    xb = _get(msgs, f.in_channel)
    xb isa LenticulumCore.DiracBelief || throw(ArgumentError(
        "a GaussianFactor with exposed parameters needs a point input on :$(f.in_channel); \
         with beliefs on both x and A the factor is bilinear (L-SPEC-003 §1.2), which is not implemented"))
    device = _device_leaf(Q)
    x0 = _on_device(device, _vec(xb.value))
    Im = _eye(Q, eltype(Q), f.nout)
    K = device === nothing ? kron(x0', Im) :
        reshape(reshape(Im, f.nout, f.nout, 1) .* reshape(x0, 1, 1, :), f.nout, :)
    A = haskey(ps, :A) ? LenticulumCore.DiracBelief(vec(ps.A)) : _get(msgs, :A)
    b = haskey(ps, :b) ? LenticulumCore.DiracBelief(ps.b) : _get(msgs, :b)
    return ((f.out_channel, Im, _get(msgs, f.out_channel)), (:A, -K, A), (:b, -Im, b))
end

# Mean and covariance of C z under a block's belief: only the directions C sees need to be
# proper. A canonical belief with singular Λ is fine when the rows of C lie in its range
# (C Λ⁺ Λ = C); `nothing` when the belief carries no information at all.
function _projected_moments(bel, C, key)
    (bel === nothing || bel isa LenticulumCore.TrivialBelief) && return nothing, nothing
    device = _first_device((bel, C))
    if bel isa LenticulumCore.DiracBelief
        z = _on_device(device, _vec(bel.value))
        T = promote_type(eltype(C), eltype(z))
        return _on_device(device, C) * z, _zeros_like(z, T, size(C, 1), size(C, 1))
    end
    bel isa GaussianBelief || throw(ArgumentError("unsupported belief $(typeof(bel)) on :$key"))
    # η ≠ 0 with Λ = 0 is a linear site exp(ηᵀz), not "no information".
    LenticulumCore.isuninformative(bel) && return nothing, nothing
    if isproper(bel)
        m = _on_device(device, belief_mean(bel))
        S = _on_device(device, belief_cov(bel))
        C = _on_device(device, C)
        return C * m, C * S * C'
    end
    η, Λ = LenticulumCore._host_values(bel.η), LenticulumCore._host_values(bel.Λ)
    return _on_device(device, _projected_improper_moments(η, Λ, LenticulumCore._host_values(C), key))
end

function _projected_improper_moments(η, precision, C, key)
    # In the belief precision: eigenvectors with eigenvalue ≤ n·eps·λmax are
    # the flat directions, and C must not see them beyond rounding (64·eps·‖C‖). Anything C
    # sees at all in a flat direction makes Cz improper, so the test is deliberately tight.
    # Equilibrate first, z = D z̃ with D = diag(Λᵢᵢ^{-1/2}) (1 where Λᵢᵢ = 0), so that the
    # flatness cut-off does not depend on the units of other coordinates (LP-019 fifth review).
    T = promote_type(eltype(C), eltype(η), eltype(precision))
    Λ = Matrix{T}(LenticulumCore._symmetric_part(precision))
    d = [λ > 0 ? 1 / sqrt(λ) : one(λ) for λ in LinearAlgebra.diag(Λ)]
    E = LinearAlgebra.eigen(LinearAlgebra.Symmetric(d .* Λ .* d'))
    λmax = maximum(abs, E.values)
    tolerance = size(C, 2) * eps(typeof(LenticulumCore.stop_gradient(zero(T)))) * λmax
    minimum(E.values) < -tolerance && throw(ArgumentError("the belief on :$key has indefinite precision"))
    flat = E.values .<= tolerance
    Cf = Matrix(C) .* d'                                  # C̃ = C D
    maximum(abs, Cf * E.vectors[:, flat]; init = false) <= 64 * eps(eltype(Λ)) * maximum(abs, Cf) ||
        throw(ArgumentError("the belief on :$key is improper in directions this factor sees; put a prior on it"))
    V = E.vectors[:, .!flat]
    P = V * LinearAlgebra.Diagonal(1 ./ E.values[.!flat]) * V'   # Λ̃⁺ on the proper directions
    return Cf * (P * (d .* η)), Cf * P * Cf'
end

"""
    Mycelium.parameter_message(f::GaussianFactor, target, polarity, msgs, ps, st)

The exact likelihood message to `target` ∈ (`:A`, `:b`, the output channel) when `A` and/or
`b` are exposed, for a point input ``x_0``. Writing ``r = \\sum_k C_k z_k`` over the blocks
``z = (y, \\operatorname{vec}A, b)`` with ``C = (I, -x_0^\\top \\otimes I, -I)``, the other
blocks' means and covariances give ``s = \\sum_{k \\ne t} C_k m_k`` and
``V = Q + \\sum_{k \\ne t} C_k S_k C_k^\\top``, and the message is
``\\mathcal N^{-1}(-C_t^\\top V^{-1} s,\\ C_t^\\top V^{-1} C_t)``. To `:A` it has rank
`nout` when ``x_0 \\ne 0`` (improper unless `nin = 1`) and rank 0 when ``x_0 = 0``; to the
output it is the predictive
``\\mathcal N(\\bar A x_0 + \\bar b,\\ K S_A K^\\top + S_b + Q)``.

A block without information, whose coefficient has full row rank, leaves the residual
unconstrained, so the message is `TrivialBelief()`; this is exact, not a fallback. An improper
belief with positive semidefinite precision is used where the factor sees only its proper
directions. Indefinite precision beyond the spectral rounding tolerance raises `ArgumentError`.
"""
function Mycelium.parameter_message(f::GaussianFactor, target::Symbol, polarity, msgs, ps, st)
    target === f.in_channel && throw(ArgumentError(
        "a GaussianFactor with exposed parameters cannot send to its input :$target while a \
         parameter carries a belief: the factor is bilinear there (L-SPEC-003 §1.2)"))
    Q = _covariance_at(noise_covariance(f, ps), msgs, ps)
    s = _zeros_like(Q, eltype(Q), f.nout)
    V = _matrix(Q)
    Ct = nothing
    for (k, C, bel) in _exposed_blocks(f, msgs, ps, Q)
        if k === target
            Ct = C
            continue
        end
        Cm, CSC = _projected_moments(bel, C, k)
        if Cm === nothing
            iszero(C) && continue                    # x0 = 0: A does not enter
            return (LenticulumCore.TrivialBelief(), st)
        end
        s += Cm
        V += CSC
    end
    Ct === nothing && throw(ArgumentError("channel :$target is not exposed on this GaussianFactor"))
    Vi = _spd_inv(V, "Q plus the propagated covariances")
    return (GaussianBelief(-(Ct' * (Vi * s)), Ct' * Vi * Ct), st)
end

"""
    Mycelium.parameter_free_energy(f::GaussianFactor, msgs, ps, st)

The Bethe term ``U_c - H(b_c)`` with the factor belief over every block that carries a
belief: ``b_c(z) \\propto \\mathcal N(r(z); 0, Q) \\prod_k \\mu_{k \\to c}(z_k)``, Gaussian in
``z``. Same grading and entropy convention as `local_free_energy` (points carry no
entropy; Gaussians relative to Lebesgue measure).
"""
function Mycelium.parameter_free_energy(f::GaussianFactor, msgs, ps, st)
    Q = _covariance_at(f.Q, msgs, ps)
    device = _device_leaf(Q)
    Qi, logdetQ = _noise_metrics(f.noise_learning, Q, ps)
    c = _zeros_like(Q, eltype(Q), f.nout)
    Cs, ηs, Λs = (), (), ()
    for (_, C, bel) in _exposed_blocks(f, msgs, ps, Q)
        if bel isa LenticulumCore.DiracBelief
            c += C * _on_device(device, _vec(bel.value))
        else
            η, Λ = _on_device(device, _canon(bel, size(C, 2), eltype(Q)))
            Cs, ηs, Λs = (Cs..., C), (ηs..., η), (Λs..., Λ)
        end
    end
    isempty(Cs) && return _graded_free_energy(f, c, _zeros_like(Q, eltype(Q), f.nout, f.nout), false, Qi, logdetQ), st
    G = reduce(hcat, Cs)
    Λ = G' * Qi * G + reduce(_blockdiag, Λs)
    η = reduce(vcat, ηs) - G' * (Qi * c)
    m, Σ, H = _posterior_statistics(f.noise_learning, η, Λ)
    return _graded_free_energy(f, G * m + c, G * Σ * G', H, Qi, logdetQ), st
end
