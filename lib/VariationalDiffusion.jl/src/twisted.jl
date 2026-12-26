# ---------------------------------------------------------------------------
# Samples under soft evidence: the twisted diffusion sampler of Wu et al. 2023 (arXiv:2306.17775).
#
# The reverse process of the model, with chains X, is steered by a guess of how likely the evidence is from a chain's
# present state, g_t(x) = N(z₀; x̂₀(x), 1/ρ² + σ²), with Tweedie's estimate x̂₀. The guess is only a proposal: the
# weights correct it, and at the last step g is the likelihood itself. So the draws follow the model's own reverse process times
# the likelihood as n grows, whatever the guess. A hard clamp (ρ = Inf) is the limit 1/ρ² = 0; at the last level its coordinates are set to
# the clamp and the chain is weighted by the density of the ancestral step there. Needs the noise prediction and its vector-Jacobian product, no energy. See `sampler.md` §6.
#
# A product Π pᵢ^βᵢ (F56). Its summed noise prediction E = Σ βᵢεᵢ is the score of Πᵢ pᵢ,ₜ^βᵢ at every level, but the reverse process with this score does not
# pass through these densities. A chain's log weight must grow by (|E|² - Σ βᵢ|εᵢ|²) dℓ, with ℓ = log α/σ (Skreta et al. 2025, arXiv:2503.02819; `product.md` §5).
# For a single relation this is 0. It needs no energy. The B = Σ βᵢ noise kernels that a coordinate sees multiply to one of variance σ²/B, so its estimate is
# x̂₀ = (x - σE/B)/α, the average of the relations' estimates.
# ---------------------------------------------------------------------------

# The noise prediction of every column and `excess` = |E|² - Σ βᵢ|εᵢ|² over the single relations of a product
function _eps_and_excess(m, X, t, ps, st)
    E, squares, st = _eps_and_squares(m, X, t, ps, st)
    return (E, _column_squares(E) .- squares, st)
end
function _eps_and_squares(m::ImplicitDiffusion, X, t, ps, st)
    E, st = _eps_columns(m, X, t, ps, st)
    return (E, _column_squares(E), st)
end
function _eps_and_squares(m::ProductRelation, X, t, ps, st)
    _check_tuple(m, ps, "ps"); _check_tuple(m, st, "st")
    E, squares = zero(X), zeros(eltype(X), size(X, 2))
    sts = map(eachindex(m.relations)) do i
        c, β = m.coords[i], eltype(X)(m.weights[i])
        Ei, si, sti = _eps_and_squares(m.relations[i], X[c, :], t, ps[i], st[i])
        E[c, :] .+= β .* Ei
        squares .+= β .* si
        sti
    end
    return (E, squares, Tuple(sts))
end
_column_squares(E) = vec(sum(abs2, E; dims = 1))
# the vector-Jacobian product of the noise prediction, column by column
_eps_vjp_columns(m::ImplicitDiffusion, X, t, ps, st, V) = reshape(epsilon_vjp_input(m.predictor, X, t, ps, st, V), size(X))
function _eps_vjp_columns(m::ProductRelation, X, t, ps, st, V)
    G = zero(X)
    for i in eachindex(m.relations)
        c = m.coords[i]
        G[c, :] .+= eltype(X)(m.weights[i]) .* _eps_vjp_columns(m.relations[i], X[c, :], t, ps[i], st[i], V[c, :])
    end
    return G
end
# At t = 1 a relation is N(0, I), so a product has the precision Σ βᵢ over the relations that see a coordinate
_start_precision(m::ImplicitDiffusion, d) = ones(d)
function _start_precision(m::ProductRelation, d)
    B = zeros(d)
    for i in eachindex(m.relations)
        B[m.coords[i]] .+= m.weights[i] .* _start_precision(m.relations[i], length(m.coords[i]))
    end
    return B
end

# log g of every column and its gradient in x. `r²` is 0 at the last level and σ² before. The noise still ahead of a chain has the variance
# γσ²/α² (`_proposal`), so the guess has γr².
function _twist(m, X, t, z₀, D, r², ps, st)
    s = _schedule(m)
    a, σ = alpha(s, t), sigma(s, t)
    E, excess, st = _eps_and_excess(m, X, t, ps, st)
    T = eltype(X)
    B = T.(_start_precision(m, size(X, 1)))
    W = 1 ./ (1 ./ D .+ T(_churn(m)) * r²)                                    # 0 on free coordinates (D = 0), 1/r² on hard clamps (D = Inf)
    δ = z₀ .- (X .- σ .* E ./ B) ./ a
    V = W .* δ
    L = vec(sum(δ .* V; dims = 1)) ./ (-2)
    G = (V .- σ .* _eps_vjp_columns(m, X, t, ps, st, V ./ B)) ./ a
    return (L, G, E, st, excess)
end

function _sample_twisted(m, z₀, ρ, ps, st, ::Type{T}; n, steps, start, rng) where {T}
    s = _schedule(m)
    z, D = T.(z₀), T.(ρ) .^ 2
    ts = _logsnr_grid(s, T(start), T(s.tmin), steps)
    B = T.(_start_precision(m, length(z)))
    X0 = randn(rng, T, length(z), n) ./ sqrt.(B)
    first_ = _twist(m, X0, ts[1], z, D, T(sigma(s, ts[1]))^2, ps, st)
    state = (X = X0, L = first_[1], G = first_[2], E = first_[3], st = first_[4], excess = first_[5], logw = first_[1])
    for k in 1:steps
        state = _twisted_step(m, state, ts[k], ts[k + 1], k == steps, z, D, ps, rng)
    end
    i = _systematic(rng, state.logw)
    a, σ = T(alpha(s, last(ts))), T(sigma(s, last(ts)))
    return (ifelse.(isinf.(D), z, (state.X[:, i] .- σ .* state.E[:, i] ./ B) ./ a), state.st)
end

function _twisted_step(m, c, t, u, final, z, D, ps, rng)
    T = eltype(c.X)
    s = _schedule(m)
    H = final .& isinf.(D)                                     # the coordinates set to their clamp in this step
    Y, correction, st = _proposal(m, s, c, t, u, H, T(alpha(s, u)) .* z, ps, rng)
    r² = final ? zero(T) : T(sigma(s, u))^2
    L, G, E, st, excess = _twist(m, Y, u, z, ifelse.(H, zero(T), D), r², ps, st)
    Δℓ = log(T(alpha(s, u) / sigma(s, u))) - log(T(alpha(s, t) / sigma(s, t)))
    logw = c.logw .+ L .- c.L .+ correction .+ _capped((Δℓ / 2) .* (c.excess .+ excess), c.logw)
    if !final && _ess(logw) < size(Y, 2) / 2
        i = _systematic(rng, logw)
        return (X = Y[:, i], L = L[i], G = G[:, i], E = E[:, i], st = st, excess = excess[i], logw = zero(logw))
    end
    return (X = Y, L = L, G = G, E = E, st = st, excess = excess, logw = logw)
end

# At the edge between two answers the rate `excess` can be 50 to 100, but the score then takes a chain away in a fraction of a step. Charged for the whole step, single
# chains would get absurd weights. So the growth above the mean over the chains is capped; the cap has no effect in the limit of many steps.
function _capped(growth, logw)
    p = exp.(logw .- maximum(logw))
    return min.(growth, sum(p .* growth) / sum(p) + eltype(growth)(0.3))
end
# A draw from N(M + sd² G, sd²), or `clamp` where H, and the log of N(Y; M, sd²) / N(Y; M + sd² G, sd²), without the second term where Y was set
function _guided_draw(rng, M, sd, G, H, clamp)
    noise = randn(rng, eltype(M), size(M)...)
    Y = ifelse.(H, clamp, M .+ sd .^ 2 .* G .+ sd .* noise)
    return (Y, (_column_squares(.!H .* noise) .- _column_squares((Y .- M) ./ sd)) ./ 2)
end
# One step of the reverse process, guided by c.G. For one relation it is the ancestral step.
function _proposal(m::ImplicitDiffusion, s, c, t, u, H, clamp, ps, rng)
    M, sd = _ancestral_mean(s, c.X, c.E, t, u)
    Y, correction = _guided_draw(rng, M, sd, c.G, H, clamp)
    return (Y, correction, c.st)
end
# For a product the noise may be √γ times stronger if the drift along the score is (1 + γ)/2 times stronger; the weights stay the same. With γ = 1 the chains
# around a point have the variance σ²/(2B - 1) instead of σ²/B, and the weights heavy tails; a larger γ brings them closer. In units y = x/α:
# dy = -k (y - x̂₀(y)) dℓ + √(2γ) (σ/α) dW with k = (1 + γ)B. The step is symmetric, so its error is of second order: half of the noise, the drift
# (exponential trapezoidal rule), the other half.
function _proposal(m::ProductRelation, s, c, t, u, H, clamp, ps, rng)
    T = eltype(c.X)
    B, γ = T.(_start_precision(m, size(c.X, 1))), T(_churn(m))
    a, b = T(alpha(s, t)), T(alpha(s, u))
    r, q = T(sigma(s, t)) / a, T(sigma(s, u)) / b
    Δ, k = log(r / q), (1 + γ) .* B
    X, first_ = _guided_draw(rng, c.X, a * sqrt(γ * (r^2 - r * q)), c.G, falses(length(B)), clamp)
    E, st = _eps_columns(m, X, t, ps, c.st)
    x̂ = X ./ a .- r .* E ./ B
    y = x̂ .+ exp.(-k .* Δ) .* (X ./ a .- x̂)
    E, st = _eps_columns(m, b .* y, u, ps, st)
    y = y .+ (1 .+ expm1.(-k .* Δ) ./ (k .* Δ)) .* (y .- q .* E ./ B .- x̂)
    Y, second = _guided_draw(rng, b .* y, b * sqrt(γ * (r * q - q^2)), c.G, H, clamp)
    return (Y, first_ .+ second, st)
end
# measured with 1 to 8: less scatters more, more needs more steps (`product.md` §5)
_churn(::ProductRelation) = 4
_churn(::ImplicitDiffusion) = 1
# the mean and deviation of the ancestral step t → u from a noise prediction E at t
function _ancestral_mean(s, X, E, t, u)
    a, σt², σu² = alpha(s, t) / alpha(s, u), sigma(s, t)^2, sigma(s, u)^2
    v = _transition_variance(s, t, u)
    X̂ = (X .- sigma(s, t) .* E) ./ alpha(s, t)
    return ((a * σu² / σt²) .* X .+ (alpha(s, u) * v / σt²) .* X̂, sqrt(v * σu² / σt²))
end
