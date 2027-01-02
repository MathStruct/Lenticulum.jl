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
#
# A likelihood given as a function f(Z, v) (F60) is one more factor of g: exp f(x̂₀, v) before the last level, exp f(Z, 0) of the draws Z themselves at the last.
# So only f(⋅, 0) decides the law; its guesses at v > 0 and its gradients are corrected by the same weights.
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
# In Float64 or the finer type S of the chains, so that weights in BigFloat keep their digits
_start_precision(::ImplicitDiffusion, d, ::Type{S}) where {S} = ones(promote_type(Float64, S), d)
function _start_precision(m::ProductRelation, d, ::Type{S}) where {S}
    B = zeros(promote_type(Float64, S), d)
    for i in eachindex(m.relations)
        B[m.coords[i]] .+= m.weights[i] .* _start_precision(m.relations[i], length(m.coords[i]), S)
    end
    all(>(0), B) || throw(ArgumentError("twisted = true starts at the noise of the product, whose precision must be positive; the weights of nested products give $B"))
    return B
end

# log g of every column and its gradient in x. `r²` is 0 at the last level and σ² before. The noise still ahead of a chain has the variance
# γσ²/α² (`_proposal`), so the callers pass γσ² for a product. `C` marks the hard clamps: the function `f` sees their values, not an estimate of them.
function _twist(m, X, t, z₀, D, r², ps, st, f = nothing, C = isinf.(D))
    s = _schedule(m)
    a, σ = alpha(s, t), sigma(s, t)
    E, excess, st = _eps_and_excess(m, X, t, ps, st)
    T = eltype(X)
    B = T.(_start_precision(m, size(X, 1), T))
    W = 1 ./ (1 ./ D .+ r²)                                    # 0 on free coordinates (D = 0), 1/r² on hard clamps (D = Inf)
    x̂ = (X .- σ .* E ./ B) ./ a
    δ = z₀ .- x̂
    V = W .* δ
    L = vec(sum(δ .* V; dims = 1)) ./ (-2)
    L, V = _add_likelihood(f, L, V, x̂, z₀, C, r²)
    G = (V .- σ .* _eps_vjp_columns(m, X, t, ps, st, V ./ B)) ./ a
    return (L, G, E, st, excess)
end

# Adds the log-likelihood `f(Z, v)` of the clean states Z and its gradient, if it gives one, to L and V. At v = 0 no step follows, so the gradient is not used.
_add_likelihood(::Nothing, L, V, x̂, z₀, C, v) = (L, V)
function _add_likelihood(f, L, V, x̂, z₀, C, v)
    l, G = _loglikelihood(f(ifelse.(C, z₀, x̂), v))
    l isa AbstractVector{<:Real} && length(l) == length(L) || throw(ArgumentError("the likelihood must return a vector with one log-likelihood per column, $(length(L)) here, or a tuple of it and the gradient"))
    iszero(v) || all(isfinite, l) || throw(ArgumentError("the likelihood returned a value that is not finite at v = $v. Only at v = 0 may it be -Inf: a chain that is excluded earlier cannot come back"))
    any(x -> isnan(x) || x == Inf, l) && throw(ArgumentError("the likelihood returned NaN or Inf at v = 0"))
    L = L .+ eltype(L).(l)
    (G === nothing || iszero(v)) && return (L, V)
    G isa AbstractMatrix{<:Real} && size(G) == size(V) || throw(ArgumentError("the gradient of the likelihood must be a matrix of the size of the states, $(size(V))"))
    all(isfinite, G) || throw(ArgumentError("the gradient of the likelihood is not finite at v = $v"))
    return (L, V .+ .!C .* eltype(V).(G))
end
_loglikelihood(l) = (l, nothing)
_loglikelihood(l::Tuple{Any,Any}) = l

function _sample_twisted(m, z₀, ρ, ps, st, ::Type{T}; n, steps, start, rng, likelihood = nothing) where {T}
    s = _schedule(m)
    z, D = T.(z₀), T.(ρ) .^ 2
    C = isinf.(D)
    if all(C)                                                           # nothing is asked, unless the likelihood excludes the clamp
        Z = repeat(z, 1, n)
        L, = _add_likelihood(likelihood, zeros(T, n), zero(Z), Z, z, C, zero(T))
        n > 0 && _relative_weights(L)
        return (Z, st)
    end
    ts = _logsnr_grid(s, T(start), T(s.tmin), steps)
    B = T.(_start_precision(m, length(z), T))
    X0 = randn(rng, T, length(z), n) ./ sqrt.(B)
    γ = _churn(m, log(T(alpha(s, ts[end]) / sigma(s, ts[end]))) - log(T(alpha(s, ts[1]) / sigma(s, ts[1]))), steps, B)
    first_ = _twist(m, X0, ts[1], z, D, γ * T(sigma(s, ts[1]))^2, ps, st, likelihood, C)
    _check_start(m, X0, first_[3], B, T(sigma(s, ts[1])))
    state = (X = X0, L = first_[1], G = first_[2], E = first_[3], st = first_[4], excess = first_[5], logw = first_[1])
    for k in 1:steps
        state = _twisted_step(m, state, ts[k], ts[k + 1], k == steps, z, D, γ, ps, rng, likelihood)
    end
    i = _systematic(rng, state.logw)
    a, σ = T(alpha(s, last(ts))), T(sigma(s, last(ts)))
    Z = ifelse.(C, z, (state.X[:, i] .- σ .* state.E[:, i] ./ B) ./ a)
    _check_end(m, Z, state.X[:, i], i, last(ts), D, B, a, σ, ps, state.st, rng, likelihood)
    return (Z, state.st)
end

# The chains of a product start at N(0, 1/B), which is its law at T only if the noise there covers the data. The difference of the two scores, E/σ against Bx,
# measures the error in standard deviations of the start: for a law shifted by δ it is δ√B.
_check_start(::ImplicitDiffusion, X, E, B, σ) = nothing
function _check_start(::ProductRelation, X, E, B, σ)
    off = maximum(sqrt.(sum(abs2, B .* X .- E ./ σ; dims = 2) ./ (size(X, 2) .* B)))
    off <= 0.1 || throw(ArgumentError("twisted = true: at the start T the product is $(round(off; sigdigits = 2)) standard deviations away from noise in some coordinate (at most 0.1). " *
        "Use a schedule with more noise at T, a larger T, or data of unit scale"))
    return nothing
end
# Do the draws have the width of the product, and has it a normalisable law at all? Both are read off the curvature of every single relation at the last chains. If the
# local law of a relation has the precision λᵢ, then its prediction at `tmin` has the slope lᵢ = σ ∂εᵢ/∂x = λᵢ/(λᵢ + α²/σ²). So the clean product has the precision Σ βᵢλᵢ, with
# λᵢ = (α²/σ²) lᵢ/(1 - lᵢ), but the chains follow the product of the *noised* relations, with α²/σ² Σ βᵢlᵢ, and the denoised estimate narrows them once more, by
# 1 - Σ βᵢlᵢ/B. This is harmless where every relation is wider than σ(tmin).
# The average of the curvature over a law, evidence included, is its Fisher information, so it is positive for every normalisable law.
# Per coordinate, with random signs for the diagonal, and only from 30 draws on.
# A likelihood given as a function counts like soft evidence, with its average curvature at the draws. But that average can miss a narrow peak or a wall where no draw is, so it can
# be negative for a valid law. Then nothing is refused: there is a warning if the relations and the soft evidence alone do not hold the law together either.
# The separator check asks for a standard error over independent states. Copies of a chain from resampling are one state, and so are several sets of signs for it (F61, `twisted.md`).
# With 20 states a difference of 3 standard errors has the probability 0.4 % on one side (Student, 19 degrees of freedom), hardly more than with many (0.1 %)
const ENOUGH_STATES = 20
# The coordinates that a relation with a negative weight sees; the weights along a path through nested products multiply, in the arithmetic of `_add_curvatures!`
_separated(::ImplicitDiffusion, d, β) = fill(β < 0, d)
function _separated(m::ProductRelation, d, β)
    seen = falses(d)
    for i in eachindex(m.relations)
        seen[m.coords[i]] .|= _separated(m.relations[i], length(m.coords[i]), β * typeof(β)(m.weights[i]))
    end
    return seen
end
# `origin[j]` is the chain that draw j is a copy of
_check_end(::ImplicitDiffusion, Z, X, origin, t, D, B, a, σ, ps, st, rng, likelihood) = nothing
function _check_end(m::ProductRelation, Z, X, origin, t, D, B, a, σ, ps, st, rng, likelihood)
    T, n = eltype(X), size(X, 2)
    separated = _separated(m, size(X, 1), one(T)) .& isfinite.(D)
    if n < 30
        any(separated) && @warn "twisted = true: the product has a separator, and $n draws are too few to check whether it has a normalisable law and whether the draws are wide enough. " *
            "Draw more at once, n = 60 for example, to have it checked"
        return nothing
    end
    states = _states(origin)                            # their effective number: 1 if one chain gave nearly all draws
    enough = states >= ENOUGH_STATES
    enough || !any(separated .& (likelihood !== nothing .|| D .> 0)) ||
        @warn "twisted = true: the $n draws count as only $(round(states; sigdigits = 2)) independent states, too few to check whether the separators of the product make them too narrow. Draw more at once"
    V = ifelse.(randn(rng, T, size(X)...) .> 0, one(T), -one(T))
    noised, clean = zero(X), zero(X)
    separator = zeros(T, size(X, 1))
    _add_curvatures!(noised, clean, separator, m, X, t, σ, ps, st, V, one(T))
    average(K) = vec(sum(K; dims = 2)) ./ size(K, 2)
    h, hvar, hvar_states, wall = _likelihood_curvature(likelihood, Z, origin, isinf.(D), T(σ / a))
    e = (σ / a)^2 .* D .+ h                                            # the evidence in the same unit α²/σ²; Inf on a hard clamp
    free = isfinite.(e)
    k = average(clean)
    se = sqrt.(average((clean .- k) .^ 2) ./ n .+ hvar)
    # F61: even when the evidence restores positive precision, the chains can miss the tails.
    # Refuse where the separators cancel over a fifth of the evidence even after the other
    # relations are counted. A valley of a positive-weight mixture alone must not trigger this.
    # The cutoff is empirical (product.md §5), independent of the width error at tmin.
    se_states = sqrt.(_variance_over_states(clean, origin) .+ hvar_states)
    strong = enough .& free .& .!wall .& (k .+ e .> 0) .& (e .> 0) .&
        (max.(k, separator) .+ 3 .* se_states .< .-e ./ 5)
    i = findfirst(strong)
    isnothing(i) || throw(ArgumentError("twisted = true: a strong separator in coordinate $i can make the draws too narrow " *
        "even with a normalisable product. Use a smaller separator weight or sharper evidence"))
    held = .!free .| wall .| (k .+ e .+ 3 .* se .> 0)
    known = likelihood === nothing
    known || all(held .| (k .+ e .- h .> 0)) || @warn "twisted = true: the relations of the product have no normalisable law where the chains end, and no curvature of the likelihood was found that makes up for it. If the likelihood does not hold the law together, the draws mean nothing"
    !known || all(held) || throw(ArgumentError("twisted = true: where the chains end, the weighted relations and the evidence have no positive curvature in some coordinate, " *
        "so the product has no normalisable law there. The weights of its separators are too large"))
    l = average(noised)
    v = average((Z .- average(Z)) .^ 2) ./ (σ / a)^2
    drawn = l ./ (1 .- l ./ B) .^ 2 .+ e                                # the local precision of the draws, and that of the product
    ratio = drawn ./ (k .+ e)
    # Draws of different chains that are all equal although the product has a width: then ε takes out all of x, and `drawn` is infinite. Not for a point, or for evidence so precise
    # that its width is lost beside the draws
    width = (σ / a) ./ sqrt.(max.(k .+ e, floatmin(T)))
    point = free .& (v .== 0) .& (k .+ e .> 0) .& (width .> 10 * sqrt(eps(T)) .* max.(σ / a, vec(maximum(abs, Z; dims = 2))))
    states > 1 && any(point) && throw(ArgumentError("twisted = true: the draws have no width in some coordinate although the product has one there. Use a schedule with a smaller tmin"))
    s = min.(1 ./ max.(drawn, floatmin(T)), v)
    if !known
        # The relations are off by the precision drawn - (k + e), whatever the likelihood adds. Times the variance of the draws, which is at least that of their local law, this bounds the
        # relative error, so a small one is no error even if h is wrong. Where the precision is not positive the ratio means nothing, and the width is not checked
        bound = v .* abs.(drawn .- (k .+ e))
        free = free .& (bound .> 0.1) .& (k .+ e .> 0)
    end
    worst = maximum(ifelse.(free .& (v .> 0), s .* abs.(ratio .- 1) ./ (v .+ s .* max.(ratio .- 1, 0)), zero(T)))
    worst <= 0.1 || throw(ArgumentError("twisted = true: a relation of the product is narrower than the noise at tmin = $t in some coordinate, and the draws would have a wrong width. Use a schedule with a smaller tmin"))
    return nothing
end
# The average over the draws of -∂²ᵢ f(⋅, 0) in every coordinate, in the unit 1/δ², with the variance of that average, once over the draws and once over the states they are copies of,
# and whether g vanishes near a draw (a `wall`).
# From second differences at the distance δ = σ/α: finer structure of g does not matter beside the noise at `tmin`. Pairs with a point where g = 0 are left out: the wall holds
# the law together there, but has no curvature. At most 10000 draws over all coordinates, and at least 100 for each.
function _likelihood_curvature(::Nothing, Z, origin, C, δ)
    none() = zeros(eltype(Z), size(Z, 1))
    return (none(), none(), none(), falses(size(Z, 1)))
end
function _likelihood_curvature(f, Z, origin, C, δ)
    T, d = eltype(Z), size(Z, 1)
    h, hvar, hvar_states, wall = zeros(T, d), zeros(T, d), zeros(T, d), falses(d)
    some = unique(round.(Int, range(1, size(Z, 2); length = min(size(Z, 2), max(100, 10_000 ÷ d)))))
    Y, from = Z[:, some], origin[some]
    value(X) = T.(first(_loglikelihood(f(X, zero(T)))))
    l = value(copy(Y))
    for i in 1:d
        C[i] && continue
        up, down = copy(Y), copy(Y)
        up[i, :] .+= δ
        down[i, :] .-= δ
        c = 2 .* l .- value(up) .- value(down)
        inside = isfinite.(c)
        wall[i] = !all(inside)
        n = count(inside)
        n > 1 || continue
        h[i] = sum(c[inside]) / n
        hvar[i] = sum(abs2, c[inside] .- h[i]) / n^2
        hvar_states[i] = only(_variance_over_states(c[inside]', from[inside]))
    end
    return (h, hvar, hvar_states, wall)
end
# The part of the draws that every chain gave
function _shares(origin)
    w = zeros(maximum(origin))
    foreach(j -> w[j] += 1, origin)
    return w ./ length(origin)
end
# The effective number of states, 1 / Σ w² = n² / Σ nⱼ², from the counts nⱼ, so that 20 chains with equally many copies give 20 and not 19.999999999999993
_states(origin) = length(origin)^2 / sum(abs2, round.(Int, _shares(origin) .* length(origin)))
# The variance of the average of the columns of K if only columns of different origin are independent. With the shares w of the chains and the means K̄ of their columns it is
# S/(1 - S) Σ wⱼ (K̄ⱼ - k)², S = Σ wⱼ²: unbiased for equal variances and any shares, Inf for a single chain
function _variance_over_states(K, origin)
    T, w = eltype(K), _shares(origin)
    sums = zeros(T, size(K, 1), length(w))
    for (j, o) in enumerate(origin)
        sums[:, o] .+= view(K, :, j)
    end
    S = T(sum(abs2, w))
    S < 1 || return fill(T(Inf), size(K, 1))
    k = vec(sum(K; dims = 2)) ./ size(K, 2)
    spread = zeros(T, size(K, 1))
    for o in findall(>(0), w)
        spread .+= T(w[o]) .* (view(sums, :, o) ./ T(w[o] * length(origin)) .- k) .^ 2
    end
    return spread .* S ./ (1 - S)
end
# adds β σ V .* (∂ε/∂x)ᵀV of every single relation to `noised`, and the same over 1 - l to `clean`
function _add_curvatures!(noised, clean, separator, m::ImplicitDiffusion, X, t, σ, ps, st, V, β)
    K = σ .* V .* _eps_vjp_columns(m, X, t, ps, st, V)
    l = sum(K; dims = 2) ./ size(K, 2)
    noised .+= β .* K
    denom = max.(1 .- l, eps(eltype(X)))
    clean .+= β .* K ./ denom
    β < 0 && (separator .+= β .* vec(l) ./ vec(denom))
    return nothing
end
function _add_curvatures!(noised, clean, separator, m::ProductRelation, X, t, σ, ps, st, V, β)
    for i in eachindex(m.relations)
        c = m.coords[i]
        _add_curvatures!(view(noised, c, :), view(clean, c, :), view(separator, c), m.relations[i], X[c, :], t, σ, ps[i], st[i], V[c, :], β * eltype(X)(m.weights[i]))
    end
    return nothing
end

function _twisted_step(m, c, t, u, final, z, D, γ, ps, rng, likelihood)
    T = eltype(c.X)
    s = _schedule(m)
    H = final .& isinf.(D)                                     # the coordinates set to their clamp in this step
    Y, correction, st = _proposal(m, s, c, t, u, H, T(alpha(s, u)) .* z, γ, ps, rng, _most(likelihood, T))
    r² = final ? zero(T) : γ * T(sigma(s, u))^2
    L, G, E, st, excess = _twist(m, Y, u, z, ifelse.(H, zero(T), D), r², ps, st, likelihood, isinf.(D))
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
# The guess of a likelihood given as a function may be much too sharp at high noise, and its gradient then throws the chains far away: with `v` ignored at ρ = 100 the mean was
# off by 800 standard deviations in some runs, with every chain equally wrong. The weights are right for any G, so it is limited. Good guesses asked for 0.1 to 4 (`sampler.md` §6).
_most(::Nothing, T) = T(Inf)
_most(likelihood, T) = T(10)
# A draw from N(M + sd² G, sd²), or `z` where H, and the log of N(Y; M, sd²) / N(Y; M + sd² G, sd²), without the second term where Y was set.
# G moves a coordinate by `most` standard deviations of the noise at most
function _guided_draw(rng, M, sd, G, H, z, most)
    G = clamp.(G, -most / sd, most / sd)
    noise = randn(rng, eltype(M), size(M)...)
    Y = ifelse.(H, z, M .+ sd .^ 2 .* G .+ sd .* noise)
    return (Y, (_column_squares(.!H .* noise) .- _column_squares((Y .- M) ./ sd)) ./ 2)
end
# One step of the reverse process, guided by c.G. For one relation it is the ancestral step.
function _proposal(m::ImplicitDiffusion, s, c, t, u, H, clamp, γ, ps, rng, most)
    M, sd = _ancestral_mean(s, c.X, c.E, t, u)
    Y, correction = _guided_draw(rng, M, sd, c.G, H, clamp, most)
    return (Y, correction, c.st)
end
# For a product the noise may be √γ times stronger if the drift along the score is (1 + γ)/2 times stronger; the weights stay the same. With γ = 1 the chains
# around a point have the variance σ²/(2B - 1) instead of σ²/B, and the weights heavy tails; a larger γ brings them closer. In units y = x/α:
# dy = -k (y - x̂₀(y)) dℓ + √(2γ) (σ/α) dW with k = (1 + γ)B. The step is symmetric, so its error is of second order: half of the noise, the drift
# (exponential trapezoidal rule), the other half.
function _proposal(m::ProductRelation, s, c, t, u, H, clamp, γ, ps, rng, most)
    T = eltype(c.X)
    B = T.(_start_precision(m, size(c.X, 1), T))
    a, b = T(alpha(s, t)), T(alpha(s, u))
    r, q = T(sigma(s, t)) / a, T(sigma(s, u)) / b
    Δ, k = log(r / q), (1 + γ) .* B
    X, first_ = _guided_draw(rng, c.X, a * sqrt(γ * (r^2 - r * q)), c.G, falses(length(B)), clamp, most)
    E, st = _eps_columns(m, X, t, ps, c.st)
    x̂ = X ./ a .- r .* E ./ B
    y = x̂ .+ exp.(-k .* Δ) .* (X ./ a .- x̂)
    E, st = _eps_columns(m, b .* y, u, ps, st)
    y = y .+ (1 .+ expm1.(-k .* Δ) ./ (k .* Δ)) .* (y .- q .* E ./ B .- x̂)
    Y, second = _guided_draw(rng, b .* y, b * sqrt(γ * (r * q - q^2)), c.G, H, clamp, most)
    return (Y, first_ .+ second, st)
end
# measured with 1 to 8: less scatters more, more needs more steps (`product.md` §5)
# The step must resolve the drift: γBΔℓ is at most 0.4 (measured: 15 % too much variance at 0.6), and γ ≥ 1. The weights are right for any γ.
function _churn(::ProductRelation, range, steps, B)
    γ = typeof(range)(0.4) * steps / (range * maximum(B))
    γ >= 1 || throw(ArgumentError("twisted = true: weights that sum to $(maximum(B)) on a coordinate need at least $(ceil(range * maximum(B) / 0.4)) steps, got $steps"))
    return min(γ, 4one(range))
end
_churn(::ImplicitDiffusion, range, steps, B) = one(range)
# the mean and deviation of the ancestral step t → u from a noise prediction E at t
function _ancestral_mean(s, X, E, t, u)
    a, σt², σu² = alpha(s, t) / alpha(s, u), sigma(s, t)^2, sigma(s, u)^2
    v = _transition_variance(s, t, u)
    X̂ = (X .- sigma(s, t) .* E) ./ alpha(s, t)
    return ((a * σu² / σt²) .* X .+ (alpha(s, u) * v / σt²) .* X̂, sqrt(v * σu² / σt²))
end
