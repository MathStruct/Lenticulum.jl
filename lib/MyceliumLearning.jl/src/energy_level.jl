# ---------------------------------------------------------------------------
# The absolute level of an energy (L14): log Z = log ∫ exp(−E), by noise-contrastive estimation with the constant as the
# only parameter. E is given and fixed; there are points from its law and points from a reference of known density.
#
#   w(z) = N₁ e^{−E(z) − c} / (N₁ e^{−E(z) − c} + N₀ q(z)),    Σ over x of (1 − w(x)) = Σ over y of w(y)   ⇒   c = log Z
#
# See `energy_level.md`.
# ---------------------------------------------------------------------------

# Fewer confusable points than this, and the standard error is no longer to be trusted (`bench/energy_level.jl`).
const _MIN_CONFUSED = 10
# In standard errors: beyond this the points do not come from exp(−E).
const _MAX_MISMATCH = 5

"""
    energy_level(e_x, r_x, e_y, r_y) -> (; logZ, stderror, overlap, mismatch)
    energy_level(f, reference, points, draws, ps, st) -> (; logZ, stderror, overlap, mismatch)

The constant that an energy `E` lacks: ``\\log Z = \\log\\int e^{-E(z)}\\,dz``, so that `E(z) + logZ` is the negative log-density.
It is estimated by noise-contrastive estimation (Gutmann & Hyvärinen 2010) against a reference of known density `q`.

The first form takes energies computed in any way: `e_x` and `e_y` are `E` at points `x` drawn from ``e^{-E}/Z`` and at points `y`
drawn from the reference; `r_x` and `r_y` are the reference's energy ``-\\log q`` at the same points. The second evaluates the factor
`f` at `points` and `draws`, vectors of `NamedTuple`s with a value on each of its channels, with the energy it has in the graph's
free energy ([`local_free_energy`](@ref Mycelium.local_free_energy)); `reference(p)` is ``-\\log q`` at a point `p`.

- `stderror`: the standard error of `logZ`, for independent points. Correlated ones, from a Markov chain, make it too small.
- `overlap`: ``\\int p\\,q/(s_1 p + s_0 q)`` with the shares ``s_1, s_0`` of the two samples, from 0 (disjoint) to 1 (equal).
- `mismatch`: a check that the points come from ``e^{-E}/Z``, in standard errors; about standard normal if they do.

**It refuses** (an `ArgumentError`) when the samples overlap so little that `stderror` would mean nothing: fewer than $(_MIN_CONFUSED)
points of each sample could be taken for points of the other; and when the energies are so large that their rounding exceeds `stderror`. **It warns** when `mismatch` exceeds $(_MAX_MISMATCH).

**Which points.** Data serve as `x` only as far as the learned energy is that of the data. If it is not, `logZ` is wrong by an amount that `stderror` does not
contain and `mismatch` does not always show; draw `x` from the model then. Take neither from the points that `E` was trained on, and fit the reference to other points too.

**A mode that no point shows.** If ``e^{-E}`` has a mode that neither `x` nor the reference reaches, its mass is missing from `logZ`, and nothing here can
tell: `overlap` is large, `stderror` small and `mismatch` quiet. This happens with points of a Markov chain that has not mixed, and with data when the learned
energy has a mode of its own away from them. A mode that only the reference misses does no harm.

**Too little overlap.** Use a reference closer to the energy, or go in steps. The reference may be any law with points and an energy: if its
own constant is missing too, the result is the difference of both, ``\\log Z_E - \\log Z_r``. Along a chain of laws from a known one, such as the noise levels of a diffusion model,
the differences add up; with new points for every step their squared standard errors do too.
"""
function energy_level(e_x::AbstractVector{<:Real}, r_x::AbstractVector{<:Real}, e_y::AbstractVector{<:Real}, r_y::AbstractVector{<:Real})
    length(e_x) == length(r_x) && length(e_y) == length(r_y) ||
        throw(DimensionMismatch("energy_level needs both energies at every point; got $(length(e_x)) and $(length(r_x)) at the points of the energy, " *
                                "$(length(e_y)) and $(length(r_y)) at those of the reference"))
    (isempty(e_x) || isempty(e_y)) && throw(ArgumentError("energy_level needs points of the energy and of the reference"))
    all(isfinite, e_x) && all(isfinite, r_y) || throw(ArgumentError("a point has no finite energy under the law it was drawn from"))
    all(v -> isfinite(v) || v == Inf, r_x) && all(v -> isfinite(v) || v == Inf, e_y) || throw(ArgumentError("a point has the energy -Inf or NaN"))
    T = float(promote_type(eltype(e_x), eltype(r_x), eltype(e_y), eltype(r_y)))
    # Relative to the lowest energies, so that a large constant in one of them does no further harm.
    e₀, r₀ = T(minimum(e_x)), T(minimum(r_y))
    level = _contrast((T.(r_x) .- r₀) .- (T.(e_x) .- e₀), (T.(r_y) .- r₀) .- (T.(e_y) .- e₀))
    rounding = eps(max(abs(e₀), abs(r₀)))
    rounding <= max(level.stderror, sqrt(eps(T))) || throw(ArgumentError(
        "the energies are too large for $T: near their minimum they are rounded to multiples of $rounding, more than the standard error of the " *
        "estimate. Subtract a constant where they are computed, or compute them in a wider type"))
    level.confused >= _MIN_CONFUSED || throw(ArgumentError(
        "the energy and the reference overlap too little for an estimate with a standard error: about $(round(level.confused; sigdigits = 2)) of the " *
        "$(length(e_x)) and $(length(e_y)) points could belong to the other sample, and at least $_MIN_CONFUSED are needed. " *
        "Use a reference closer to the energy, more points, or a chain of laws between the two (see `energy_level`)"))
    abs(level.mismatch) <= _MAX_MISMATCH || @warn "energy_level: the points do not look like draws of this energy, so its logZ is " *
        "biased by more than the standard error says. Draw them from the model, or train the energy further." mismatch = level.mismatch
    return (; logZ = level.logZ + (r₀ - e₀), level.stderror, level.overlap, level.mismatch)
end

function energy_level(f::LenticulumCore.AbstractLenticulumFactor, reference, points::AbstractVector{<:NamedTuple},
                      draws::AbstractVector{<:NamedTuple}, ps, st)
    names = map(LenticulumCore.channelname, LenticulumCore.channels(f))
    for p in Iterators.flatten((points, draws))
        length(p) == length(names) && all(in(keys(p)), names) || throw(ArgumentError(
            "a point needs one value on each channel $names of the factor; got the channels $(keys(p))"))
    end
    energy(p) = _point_energy(f, p, ps, st)
    return energy_level(map(energy, points), map(reference, points), map(energy, draws), map(reference, draws))
end

# σ(t), and the sum of squares about the mean
_sigmoid(t) = inv(one(t) + exp(-t))
_scatter(v) = sum(abs2, v .- sum(v) / length(v))

# The estimate without the refusal, from a = −E − log q at the points of either sample.
function _contrast(a_x::AbstractVector{T}, a_y::AbstractVector{T}) where {T<:AbstractFloat}
    N₁, N₀ = length(a_x), length(a_y)
    a_x, a_y = a_x .+ T(log(N₁ / N₀)), a_y .+ T(log(N₁ / N₀))                 # now logit w = a − c
    # u = 1 − w at the points of the energy, w at those of the reference. Σu − Σw increases in c, and changes its sign
    # between these two bounds if either sample has a finite a.
    lowest(a) = minimum(v -> isfinite(v) ? v : T(Inf), a)
    highest(a) = maximum(v -> isfinite(v) ? v : T(-Inf), a)
    margin = T(log(N₁ + N₀) + 1)
    lo, hi = min(lowest(a_x), lowest(a_y)) - margin, max(highest(a_x), highest(a_y)) + margin
    lo < hi || return (; logZ = T(NaN), stderror = T(Inf), overlap = zero(T), mismatch = zero(T), confused = zero(T))
    c = lo / 2 + hi / 2                                                        # lo + hi can overflow
    while lo < c < hi                                                          # to the last bit
        sum(_sigmoid.(c .- a_x)) < sum(_sigmoid.(a_y .- c)) ? (lo = c) : (hi = c)
        c = lo / 2 + hi / 2
    end
    u, w = _sigmoid.(c .- a_x), _sigmoid.(a_y .- c)
    confused = min(sum(u), sum(w))                                             # equal, up to rounding
    curvature = sum(u .* (1 .- u)) + sum(w .* (1 .- w))
    curvature > 0 || return (; logZ = c, stderror = T(Inf), overlap = zero(T), mismatch = zero(T), confused)
    stderror = sqrt(_scatter(u) + _scatter(w)) / curvature
    overlap = min(confused * T((N₁ + N₀) / N₁ / N₀), one(T))
    # The residuals (1 − w at x, −w at y) times any function of the point have mean zero if the energy is right. Here the
    # function is w; the part that the fit of c has used up is subtracted.
    used = (sum(u .* (1 .- u) .^ 2) + sum(w .^ 2 .* (1 .- w))) / curvature
    t_x, t_y = u .* (1 .- u .- used), .-w .* (w .- used)
    mismatch = (sum(t_x) + sum(t_y)) / sqrt(_scatter(t_x) + _scatter(t_y) + eps(T) * (N₁ + N₀))   # eps: 0 when p = q
    return (; logZ = c, stderror, overlap, mismatch, confused)
end
