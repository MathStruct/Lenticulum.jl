# ---------------------------------------------------------------------------
# Conditional samples from a learned relation: the reverse diffusion with the clamped
# coordinates replaced at every step.
#
# Root finding returns modes of the smoothed density; a query "draw a 3" wants samples of
# p(z_F | z_C). This file runs the predictor's own reverse process (DDPM's ancestral step, exact
# for every Gaussian step of the VP-SDE) on all coordinates, and after every step overwrites the
# clamped ones by a fresh forward sample of the clamp at the new time (the replacement method).
# Replacement ignores how the clamp should bend the free coordinates' history; RePaint's
# resampling (`resample`) re-noises and repeats each step to let them catch up.
#
# Optional corrector steps (Langevin or MALA) at every noise level move the chains towards the
# level's own marginal; a product of relations needs them, because the sum of the factors'
# scores is not the score of the noised product (T9). Uses the predictors only, not the field's
# nodes. See `sampler.md` and `product.md` §5.
# ---------------------------------------------------------------------------

"""
    implicit_sample(m, z₀, ρ, ps, st; n = 1, steps = 100, resample = 0, corrector = :none,
                    corrector_steps = 1, corrector_step = 0.1, T = one(schedule.tmin), twisted = false,
                    likelihood = nothing, rng = Random.default_rng()) -> (Z, st)

`n` samples of the free coordinates given the hard-clamped ones, as the columns of `Z`
(``\\dim z\\times n``): the conditional ``p(z_F \\mid z_C = z_{0,C})`` of the model's data
distribution, where the root finders return its modes. `ρ` marks the polarity as everywhere
else: `Inf` is clamped to `z₀`, `0` is free. Soft evidence (finite, positive `ρ`) needs `twisted = true`. `m` is an
[`ImplicitDiffusion`](@ref) or a [`ProductRelation`](@ref) whose relations share one noise schedule.

The sampler is the reverse VP-SDE discretised by DDPM's ancestral step on a grid from `T` to
the schedule's `tmin`, uniform in log-SNR (`steps` steps), using the predictors of `m` only (not
their nodes). After every step the clamped coordinates are replaced by ``\\alpha_s z_{0,C} + \\sigma_s\\xi``, the
clamp's forward marginal at the new time, and the last step returns Tweedie's denoised estimate
with the clamps set exactly. With `resample = r` each step is repeated `r` more times after
re-noising back to the previous time (RePaint's harmonisation), which corrects the free
coordinates' lag behind the clamp at `r + 1` times the cost. On the circle a few resamplings
are needed: without them the conditional samples are biased towards the centre (`sampler.md` §3).

**Corrector steps.** With `corrector = :langevin` or `:mala`, every step is followed by
`corrector_steps` Markov chain steps on the free coordinates that target the model's density at
the new noise level (for a product, ``\\prod_i p_{i,u}^{\\beta_i}``): a Langevin step
``x \\leftarrow x + \\eta\\,s(x) + \\sqrt{2\\eta}\\,\\xi`` with ``\\eta = `` `corrector_step` ``\\cdot\\,\\sigma_u^2``, and
with `:mala` a Metropolis–Hastings test that makes the step exact for that density. `:mala`
needs log-densities: closed-form mixtures and energy networks, or products of them. For a
single model the corrector refines a sampler that is already consistent; for a product it is
what makes the samples right, because the summed scores of the factors are not the scores of
the noised product (Du et al. 2023; `product.md` §5).

**Reweighting.** Corrector steps fix the shape of each mode but cannot move mass between modes
that a low noise level separates. With `smc = true` the chains are also weighted, as a sequential
Monte Carlo sampler for the sequence of densities ``\\pi_u \\propto \\prod_i p_{i,u}^{\\beta_i}`` (for a single
model, ``p_u``): each ancestral step is a proposal, and the chain's weight is multiplied by
``\\pi_u(x_u)\\,q(x_t \\mid x_u) / (\\pi_t(x_t)\\,r(x_u \\mid x_t))``, with ``q`` the forward noising and ``r`` the ancestral
step; the chains are resampled (systematically) when the effective sample size falls below
`n/2`, and once more at the end, so `Z` holds unweighted draws. All-`-Inf` log weights
or any `NaN` log weight raise an `ArgumentError` before weighting or resampling.
The reweighting is consistent as `n` grows,
whatever the mismatch between summed scores and the noised product (Skreta et al. 2025's
Feynman–Kac correctors are this construction in continuous time). It needs log-densities, like
`:mala`. With clamps, the clamped coordinates follow ``\\alpha_u z_{0,C}`` without noise, so that the
targets are the conditionals ``\\pi_u(x_F \\mid x_C = \\alpha_u z_{0,C})``. The moves between reweightings must
leave each level's density invariant, so `smc` takes `corrector = :none` or `:mala`, and no `resample`.
The branches then have the weights of the **energy**. An `EnergyNetwork` trained by denoising can have wrong weights for separate
branches at low noise, although its field is right (`examples/energy_shares.md`); for a single such model use `resample`.

**Held clamps and guidance.** For a predictor with noise blocks, `clamp_level = tmin` (or another
level) holds every fully clamped block at that level instead of replacing it.
The VP interval is `[0, 1]`. Values outside it raise an `ArgumentError`. The network sees
the clamp clean, at every step, as in training with independent block times (UniDiffuser), and
the reverse diffusion of the free coordinates follows the conditional score
``\\nabla\\log p_t(x_F \\mid z_C)``. Blocks that are only partly clamped are still replaced. With
`guidance = w > 0` the noise prediction is
``(1 + w)\\,\\hat\\varepsilon(x, z_C) - w\\,\\hat\\varepsilon(x, \\varnothing)``, the unconditional prediction taken
with the held blocks at level 1, where they are noise (classifier-free guidance, Ho & Salimans
2022): it sharpens the conditional towards the clamp. Not combined with correctors or `smc`.

**Soft evidence.** With `twisted = true` the draws follow the model's reverse process times the likelihood
``\\mathcal N(z_{0,i};\\ z_i,\\ \\rho_i^{-2})`` of every coordinate with ``\\rho_i > 0`` (the twisted diffusion sampler, Wu et al. 2023): each chain is
steered by the gradient of a guess of that likelihood, and weights correct the guess, so that it is consistent as `n` grows. It
needs no energy, only the noise prediction and its derivative by the input (an `ad` backend for a network). Hard clamps (`ρ = Inf`) may stand beside it or alone. A
[`ProductRelation`](@ref) works too, also without any evidence: the weights then also correct the summed scores, without an energy. That needs scores that each belong to one forward diffusion (`product.md` §5). An error is thrown if the product at `T` is not noise (shifts below 0.1 standard deviations pass), if the steps are too few, and, from `n = 30` chains on, if a relation is narrower than the noise at `tmin` or the weights leave no normalisable law where the chains are. The weights should be of order one.
Also from `n = 30` on, it throws an `ArgumentError` when a strong separator cancels more than
a fifth of the evidence precision after counting the other relations, within the checks of
`product.md` §5. With fewer draws, or if they count as fewer than 20 independent states after resampling (`twisted.md`), a warning says that a separator on a free coordinate was not checked; draw 60 or more at once to have it checked. This empirical limit guards against draws with too little variance. It also refuses some products whose draws are right (`twisted.md`).
Soft evidence takes none of the options above. Very sharp evidence leaves few effective chains.

**A likelihood as a function.** With `twisted = true`, `likelihood = f` multiplies the law by ``g(z) = \\exp f(z, 0)``, for any `m`, beside soft evidence and clamps or alone (`ρ = 0`).
`f(Z, v)` takes clean states as the columns of a matrix (``\\dim z\\times n``, clamps filled in) and a number ``v \\ge 0``. It returns the `n` log-likelihoods as a vector `l`, each up to the same
constant, or a tuple `(l, G)` with the gradients by `Z` as the columns of `G`.
- At `v = 0` it must be the log-likelihood itself; `-Inf` is allowed. It is evaluated on the draws, so the law depends on nothing else, and the gradient is not used.
- At `v > 0` it is a guess for a state that is known only up to noise of about the variance `v`, ideally ``\\log\\mathbb E\\,g(Z + \\sqrt v\\,\\xi)``. Any finite value is corrected by the
  weights as `n` grows, and so is a gradient that is wrong or missing (then nothing steers the chains, they are only weighted). But a bad guess costs effective chains, and if few are left the draws are
  wrong without an error. So widen a sharp likelihood: if ``-\\log g`` has curvatures up to `κ`, divide `f(Z, 0)` and its gradient by `1 + κ * v`, which is exact for an isotropic Gaussian.
For a product the checks at the end also evaluate `f(Z, 0)` beside the draws, to measure its curvature. For a function they only warn if they find nothing that makes the law normalisable. With few steps the shares of far, sharp peaks can be wrong by 0.2 and more, without an error (`sampler.md` §6).
``g`` times the model must have a finite integral, which is not checked. A result of the wrong size, `NaN`, `Inf`, or `-Inf` at `v > 0` raises an `ArgumentError`, and so do draws that all have ``g = 0`` (`sampler.md` §6).

With `m.batched` all `n` chains go through the network in one call per step; otherwise one call
per chain. The log-SNR grid requires `steps >= 1` and
`0 < schedule.tmin < T`.
"""
function implicit_sample(m::AbstractImplicitRelation, z₀, ρ, ps, st; n::Integer = 1, steps::Integer = 100,
                         resample::Integer = 0, corrector::Symbol = :none, corrector_steps::Integer = 1,
                         corrector_step::Real = oftype(_schedule(m).tmin, 0.1), smc::Bool = false,
                         T = one(_schedule(m).tmin), clamp_level = nothing,
                         guidance::Real = 0.0, twisted::Bool = false, likelihood = nothing, rng::AbstractRNG = Random.default_rng())
    steps >= 1 || throw(ArgumentError("implicit_sample needs steps ≥ 1; got $steps"))
    s = _schedule(m)
    s.tmin > 0 || throw(ArgumentError("implicit_sample needs tmin > 0; got $(s.tmin)"))
    T > s.tmin || throw(ArgumentError("implicit_sample needs T > tmin ($(s.tmin)); got T = $T"))
    if twisted
        (resample == 0 && corrector === :none && !smc && clamp_level === nothing && guidance == 0) ||
            throw(ArgumentError("twisted = true does not combine with resample, correctors, smc, clamp_level or guidance"))
        return _sample_twisted(m, z₀, ρ, ps, st, float(promote_type(eltype(z₀), _precision_eltype(ρ), typeof(s.tmin), typeof(T)));
                               n, steps, start = T, rng, likelihood)
    end
    likelihood === nothing || throw(ArgumentError("a likelihood given as a function needs twisted = true"))
    all(r -> r == 0 || isinf(r), ρ) || throw(ArgumentError(
        "implicit_sample takes hard clamps (ρ = Inf) and free coordinates (ρ = 0); soft evidence needs twisted = true"))
    if clamp_level !== nothing
        0 <= clamp_level <= 1 || throw(ArgumentError("clamp_level must lie in the schedule interval [0, 1]"))
        (m isa ImplicitDiffusion && m.predictor.blocks !== nothing) || throw(ArgumentError(
            "clamp_level needs an ImplicitDiffusion whose predictor has noise blocks"))
        (corrector === :none && !smc) || throw(ArgumentError("clamp_level does not combine with correctors or smc"))
        return _sample_held(m, z₀, ρ, ps, st; n, steps, resample, T, level = float(clamp_level), w = float(guidance), rng)
    end
    guidance == 0 || throw(ArgumentError("guidance needs clamp_level (and noise blocks)"))
    corrector in (:none, :langevin, :mala) ||
        throw(ArgumentError("corrector must be :none, :langevin or :mala, got :$corrector"))
    (corrector === :mala || smc) && !_has_energy(m) && throw(ArgumentError(
        "corrector = :mala and smc = true need log-densities: a closed-form mixture, an energy network, or a product of them"))
    smc && resample > 0 && throw(ArgumentError("smc = true does not combine with resample"))
    smc && corrector === :langevin && throw(ArgumentError(
        "smc = true needs moves that leave each level's density invariant: corrector = :mala or :none"))
    C = isinf.(ρ)
    F = .!C
    d = length(z₀)
    Fdraw = float(promote_type(eltype(z₀), _precision_eltype(ρ), typeof(s.tmin), typeof(T)))
    ts = _logsnr_grid(s, Fdraw(T), Fdraw(s.tmin), steps)
    X = randn(rng, Fdraw, d, n)
    if smc
        X[C, :] .= alpha(s, ts[1]) .* z₀[C]
        L, st = _logdensity_columns(m, X, ts[1], ps, st)
        logw = L .+ vec(sum(abs2, X[F, :]; dims = 1)) ./ 2      # π_T against the start N(0, I)
    else
        _replace!(X, C, z₀, s, ts[1], rng)
    end
    for k in 1:steps
        t, u = ts[k], ts[k + 1]
        if smc
            M, sd, st = _ancestral_parts(m, X, t, u, ps, st)
            Y = copy(X)
            Y[F, :] .= M[F, :] .+ sd .* randn(rng, eltype(X), count(F), n)
            Y[C, :] .= alpha(s, u) .* z₀[C]
            Lu, st = _logdensity_columns(m, Y, u, ps, st)
            a = alpha(s, t) / alpha(s, u)
            v = _transition_variance(s, t, u)                 # q(x_t | x_u) = N(a x_u, v I)
            logw .+= Lu .- L .- vec(sum(abs2, X[F, :] .- a .* Y[F, :]; dims = 1)) ./ (2v) .+
                     vec(sum(abs2, Y[F, :] .- M[F, :]; dims = 1)) ./ (2sd^2)
            X, L = Y, Lu
            if _ess(logw) < n / 2
                idx = _systematic(rng, logw)
                X, L = X[:, idx], L[idx]
                logw .= 0
            end
        else
            for r in 0:resample
                X, st = _ancestral(m, X, t, u, ps, st, rng)
                _replace!(X, C, z₀, s, u, rng)
                r < resample && (X = _renoise(s, X, u, t, rng))
            end
        end
        if corrector !== :none
            X, _, L, st = _correct(m, X, F, u, ps, st, rng; mala = corrector === :mala, steps = corrector_steps,
                                   η = corrector_step * sigma(s, u)^2, L = smc ? L : nothing)
        end
    end
    smc && (X = X[:, _systematic(rng, logw)])
    X̂, st = _denoise_columns(m, X, last(ts), ps, st)
    X̂[C, :] .= z₀[C]
    return (X̂, st)
end

_schedule(m::ImplicitDiffusion) = m.predictor.schedule

# The reverse diffusion with the fully clamped blocks held at `level` (and, for guidance, at 1).
function _sample_held(m::ImplicitDiffusion, z₀, ρ, ps, st; n, steps, resample, T, level, w, rng)
    s = _schedule(m)
    blocks = m.predictor.blocks
    C = isinf.(ρ)
    held = [all(C[b]) for b in blocks.blocks]
    any(held) || throw(ArgumentError("clamp_level: no block is fully clamped"))
    H = held[blocks.owner]                            # coordinates of held blocks
    R = C .& .!H                                      # clamped coordinates of annealed blocks: replaced
    d = length(z₀)
    W = iszero(w) ? Union{} : typeof(w)
    Fdraw = float(promote_type(eltype(z₀), _precision_eltype(ρ), typeof(s.tmin), typeof(T), typeof(level), W))
    held_time = Fdraw(level)
    τ(t, l) = [h ? l : t for h in held]
    function hold(X, l)
        Xh = copy(X)
        Xh[H, :] .= alpha(s, l) .* z₀[H] .+ sigma(s, l) .* randn(rng, eltype(X), count(H), size(X, 2))
        return Xh
    end
    function guided(X, t, st)
        E, st = _eps_columns(m, hold(X, held_time), τ(t, held_time), ps, st)
        w == 0 && return (E, st)
        Eu, st = _eps_columns(m, hold(X, one(t)), τ(t, one(t)), ps, st)
        return ((1 + w) .* E .- w .* Eu, st)
    end
    ts = _logsnr_grid(s, Fdraw(T), Fdraw(s.tmin), steps)
    X = randn(rng, Fdraw, d, n)
    _replace!(X, R, z₀, s, ts[1], rng)
    for k in 1:steps
        t, u = ts[k], ts[k + 1]
        for r in 0:resample
            E, st = guided(X, t, st)
            X̂ = (X .- sigma(s, t) .* E) ./ alpha(s, t)
            a = alpha(s, t) / alpha(s, u)
            σt², σu² = sigma(s, t)^2, sigma(s, u)^2
            σtu² = _transition_variance(s, t, u)
            X = (a * σu² / σt²) .* X .+ (alpha(s, u) * σtu² / σt²) .* X̂ .+ sqrt(σtu² * σu² / σt²) .* randn(rng, eltype(X), d, n)
            _replace!(X, R, z₀, s, u, rng)
            r < resample && (X = _renoise(s, X, u, t, rng))
        end
    end
    tl = last(ts)
    El, st = guided(X, tl, st)
    X̂ = (X .- sigma(s, tl) .* El) ./ alpha(s, tl)
    X̂[C, :] .= z₀[C]
    return (X̂, st)
end

# the effective sample size of log-weights, and systematic resampling by them
function _relative_weights(logw)
    peak = maximum(logw)
    (LenticulumCore._isimpossible(peak) || isnan(peak)) && throw(ArgumentError("particle log weights cannot be normalised"))
    return exp.(logw .- peak)
end

function _ess(logw)
    w = _relative_weights(logw)
    return sum(w)^2 / sum(abs2, w)
end
_systematic(rng, logw) = _systematic_indices(logw, _uniform(rng, float(eltype(logw))))
function _systematic_indices(logw, uniform)
    w = _relative_weights(logw)
    c = cumsum(w)
    top = something(findlast(>(0), w))
    T = float(eltype(w))
    n = length(w)
    u0 = uniform / n
    # the first particle whose cumulative weight exceeds the point, so that one of weight zero is never drawn
    return [min(searchsortedlast(c, (u0 + T(k - 1) / n) * c[end]) + 1, top) for k in 1:n]
end

# `steps` Langevin steps on the free rows F of X at level u, with a Metropolis–Hastings test when
# `mala`; returns the chains, the acceptance rate, their log-densities (when `L`, the incoming
# ones, is given or `mala`) and the state
function _correct(m, X, F, u, ps, st, rng; mala::Bool, steps::Integer, η::Real, L = nothing)
    σ = sigma(_schedule(m), u)
    E, st = _eps_columns(m, X, u, ps, st)
    S = -E ./ σ
    track = L !== nothing
    mala && L === nothing && ((L, st) = _logdensity_columns(m, X, u, ps, st))
    accepted = 0
    for _ in 1:steps
        M = X[F, :] .+ η .* S[F, :]
        Y = copy(X)
        Y[F, :] .= M .+ sqrt(2η) .* randn(rng, eltype(X), count(F), size(X, 2))
        Ey, st = _eps_columns(m, Y, u, ps, st)
        Sy = -Ey ./ σ
        if !mala
            X, S = Y, Sy
            accepted += size(X, 2)
            continue
        end
        Ly, st = _logdensity_columns(m, Y, u, ps, st)
        fwd = vec(sum(abs2, Y[F, :] .- M; dims = 1))                       # log q(y | x) = -fwd/(4η)
        bwd = vec(sum(abs2, X[F, :] .- Y[F, :] .- η .* Sy[F, :]; dims = 1))   # log q(x | y) = -bwd/(4η)
        acc = log.(rand(rng, eltype(X), size(X, 2))) .< Ly .- L .+ (fwd .- bwd) ./ (4η)
        X[:, acc] .= Y[:, acc]; S[:, acc] .= Sy[:, acc]; L[acc] .= Ly[acc]
        accepted += count(acc)
    end
    track && !mala && ((L, st) = _logdensity_columns(m, X, u, ps, st))
    return (X, accepted / (steps * size(X, 2)), L, st)
end

# log p_u of every column, up to a constant per level: closed form for a mixture, -E for an
# energy network (its energy is -log p_u up to a constant in x)
_logdensity_columns(m::ImplicitDiffusion{<:NoisePredictor{<:GaussianMixtureEps}}, X, t, ps, st) =
    ([mixture_logdensity(m.predictor.model, x, t, ps) for x in eachcol(X)], st)
function _logdensity_columns(m::ImplicitDiffusion{<:NoisePredictor{<:EnergyNetwork}}, X, t, ps, st)
    if m.batched
        E, st = energy_columns(m.predictor, X, t, ps, st)
        return (-E, st)
    end
    L = similar(float.(X), size(X, 2))
    for b in axes(X, 2)
        E, st = energy(m.predictor, X[:, b], t, ps, st)
        L[b] = -E
    end
    return (L, st)
end

# Times from T down to tmin, uniform in log(α/σ) = ½log(power SNR): the steps crowd at low noise, where the
# density has its fine structure (a uniform grid in t gives too narrow samples there)
function _logsnr_grid(s, T, tmin, steps)
    ℓ(t) = log(alpha(s, t) / sigma(s, t))
    function time_of(l)                               # ℓ decreases in t; bisection
        lo, hi = tmin, T
        for _ in 1:100
            mid = (lo + hi) / 2
            ℓ(mid) > l ? (lo = mid) : (hi = mid)
        end
        return (lo + hi) / 2
    end
    ls = range(ℓ(T), ℓ(tmin); length = steps + 1)
    ts = [T; [time_of(l) for l in ls[2:(end - 1)]]; tmin]
    all(k -> ts[k] > ts[k + 1] && ℓ(ts[k]) < ℓ(ts[k + 1]), 1:steps) || throw(ArgumentError("$steps steps between T = $T and tmin = $tmin repeat a time or a noise level in $(typeof(tmin)); take fewer steps or a larger T"))
    return ts
end

# the clamp's forward marginal at time t
function _replace!(X, C, z₀, s, t, rng)
    any(C) || return X
    X[C, :] .= alpha(s, t) .* z₀[C] .+ sigma(s, t) .* randn(rng, eltype(X), count(C), size(X, 2))
    return X
end

# ε̂ for every column: one call when batched, one per column otherwise
function _eps_columns(m::ImplicitDiffusion, X, t, ps, st)
    if m.batched
        E, st = epsilon(m.predictor, X, t, ps, st)
        return (reshape(E, size(X)), st)
    end
    E = similar(X)
    for b in axes(X, 2)
        e, st = epsilon(m.predictor, X[:, b], t, ps, st)
        E[:, b] .= vec(e)
    end
    return (E, st)
end

function _denoise_columns(m, X, t, ps, st)
    s = _schedule(m)
    E, st = _eps_columns(m, X, t, ps, st)
    return ((X .- sigma(s, t) .* E) ./ alpha(s, t), st)
end

# DDPM's ancestral step t → u < t: the Gaussian posterior q(x_u | x_t, x̂₀) with Tweedie's x̂₀,
# as its mean and standard deviation, and as a draw
function _ancestral_parts(m, X, t, u, ps, st)
    s = _schedule(m)
    X̂, st = _denoise_columns(m, X, t, ps, st)
    a = alpha(s, t) / alpha(s, u)                    # x_t = a x_u + σ_{t|u} ξ
    σt², σu² = sigma(s, t)^2, sigma(s, u)^2
    σtu² = _transition_variance(s, t, u)
    mean = (a * σu² / σt²) .* X .+ (alpha(s, u) * σtu² / σt²) .* X̂
    return (mean, sqrt(σtu² * σu² / σt²), st)
end

function _ancestral(m, X, t, u, ps, st, rng)
    M, sd, st = _ancestral_parts(m, X, t, u, ps, st)
    return (M .+ sd .* randn(rng, eltype(X), size(X)...), st)
end

# Factor the difference B(t) - B(u) for the affine VP rate before exponentiating.
_transition_variance(s::VPSDE, t, u) =
    -expm1(-(t - u) * (s.βmin + (s.βmax - s.βmin) * (t + u) / 2))

# Retain the marginal-kernel formula for other schedules.
_transition_variance(s, t, u) =
    sigma(s, t)^2 - (alpha(s, t) / alpha(s, u))^2 * sigma(s, u)^2

# forward from u back to t > u: x_t = a x_u + σ_{t|u} ξ
function _renoise(s, X, u, t, rng)
    a = alpha(s, t) / alpha(s, u)
    return a .* X .+ sqrt(_transition_variance(s, t, u)) .* randn(rng, eltype(X), size(X)...)
end
