# ---------------------------------------------------------------------------
# Samples under soft evidence: the twisted diffusion sampler of Wu et al. 2023 (arXiv:2306.17775).
#
# The reverse process of the model, with chains X, is steered by a guess of how likely the evidence is from a chain's
# present state, g_t(x) = N(z₀; x̂₀(x), 1/ρ² + σ²), with Tweedie's estimate x̂₀. The guess is only a proposal: the
# weights correct it, and at the last step g is the likelihood itself. So the draws follow the model's own reverse process times
# the likelihood as n grows, whatever the guess. A hard clamp (ρ = Inf) is the limit 1/ρ² = 0; at the last level its coordinates are set to
# the clamp and the chain is weighted by the density of the ancestral step there. Needs the noise prediction and its vector-Jacobian product, no energy. See `sampler.md` §6.
# ---------------------------------------------------------------------------

# log g of every column and its gradient in x. `r²` is the variance of the estimate x̂₀, 0 at the last level.
function _twist(m, X, t, z₀, D, r², ps, st)
    s = _schedule(m)
    a, σ = alpha(s, t), sigma(s, t)
    E, st = _eps_columns(m, X, t, ps, st)
    W = 1 ./ (1 ./ D .+ r²)                                    # 0 on free coordinates (D = 0), 1/r² on hard clamps (D = Inf)
    δ = z₀ .- (X .- σ .* E) ./ a
    V = W .* δ
    L = vec(sum(δ .* V; dims = 1)) ./ (-2)
    G = (V .- σ .* reshape(epsilon_vjp_input(m.predictor, X, t, ps, st, V), size(X))) ./ a
    return (L, G, E, st)
end

function _sample_twisted(m::ImplicitDiffusion, z₀, ρ, ps, st, ::Type{T}; n, steps, start, rng) where {T}
    s = _schedule(m)
    z, D = T.(z₀), T.(ρ) .^ 2
    ts = _logsnr_grid(s, T(start), T(s.tmin), steps)
    X0 = randn(rng, T, length(z), n)
    first_ = _twist(m, X0, ts[1], z, D, T(sigma(s, ts[1]))^2, ps, st)
    state = (X = X0, L = first_[1], G = first_[2], E = first_[3], st = first_[4], logw = first_[1])
    for k in 1:steps
        state = _twisted_step(m, state, ts[k], ts[k + 1], k == steps, z, D, ps, rng)
    end
    i = _systematic(rng, state.logw)
    a, σ = T(alpha(s, last(ts))), T(sigma(s, last(ts)))
    return (ifelse.(isinf.(D), z, (state.X[:, i] .- σ .* state.E[:, i]) ./ a), state.st)
end

function _twisted_step(m, c, t, u, final, z, D, ps, rng)
    T = eltype(c.X)
    s = _schedule(m)
    M, sd = _ancestral_mean(s, c.X, c.E, t, u)
    noise = randn(rng, T, size(c.X)...)
    H = final .& isinf.(D)                                     # the coordinates set to their clamp in this step
    Y = ifelse.(H, T(alpha(s, u)) .* z, M .+ sd^2 .* c.G .+ sd .* noise)
    r² = final ? zero(T) : T(sigma(s, u))^2
    L, G, E, st = _twist(m, Y, u, z, ifelse.(H, zero(T), D), r², ps, c.st)
    # log N(Y; M, sd²) - log N(Y; M + sd² G, sd²), without the second term where Y was set
    correction = vec(sum(abs2, .!H .* noise; dims = 1) .- sum(abs2, (Y .- M) ./ sd; dims = 1)) ./ 2
    logw = c.logw .+ L .- c.L .+ correction
    if !final && _ess(logw) < size(Y, 2) / 2
        i = _systematic(rng, logw)
        return (X = Y[:, i], L = L[i], G = G[:, i], E = E[:, i], st = st, logw = zero(logw))
    end
    return (X = Y, L = L, G = G, E = E, st = st, logw = logw)
end

# the mean and deviation of the ancestral step t → u from a noise prediction E at t
function _ancestral_mean(s, X, E, t, u)
    a, σt², σu² = alpha(s, t) / alpha(s, u), sigma(s, t)^2, sigma(s, u)^2
    v = _transition_variance(s, t, u)
    X̂ = (X .- sigma(s, t) .* E) ./ alpha(s, t)
    return ((a * σu² / σt²) .* X .+ (alpha(s, u) * v / σt²) .* X̂, sqrt(v * σu² / σt²))
end
