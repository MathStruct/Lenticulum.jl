# ---------------------------------------------------------------------------
# Energy discrepancy (L13): a loss for a learned energy that is no normalised density of its data
# (LP-022), from energies at perturbed data alone: no sampling of the model and no score.
#
#   x data,  y ~ q(·|x),  x'_1 … x'_M ~ q(·|y)  with a symmetric kernel q
#   loss = mean over x of  log( w/M + 1/M Σ_j exp(E(x) − E(x'_j)) )
#
# Schröder et al. 2023 (arXiv:2307.06431), §4. With w = 1 it is the cross-entropy of picking the data
# point out of the M + 1 points x, x'_1 … x'_M, so its minimiser is right for every M.
#
# See `energy_discrepancy.md`.
# ---------------------------------------------------------------------------

"""
    GaussianPerturbation(σ)
    GaussianPerturbation(lo, hi)

The kernel ``\\mathcal N(x, σ^2 I)`` for a real channel of [`perturbed_points`](@ref). With `lo < hi` each data
point draws its own width, log-uniform in `[lo, hi]`: narrow ones for the shape of a mode, wide ones for the weights
of modes that lie apart. Widths far below the distance of two modes leave their relative weight undetermined.
"""
struct GaussianPerturbation{T<:Real}
    lo::T
    hi::T
    function GaussianPerturbation(lo::Real, hi::Real)
        0 < lo <= hi < Inf || throw(ArgumentError("GaussianPerturbation needs widths 0 < lo ≤ hi < Inf; got $lo and $hi"))
        a, b = promote(lo, hi)
        return new{typeof(a)}(a, b)
    end
end
GaussianPerturbation(σ::Real) = GaussianPerturbation(σ, σ)

"""
    LabelPerturbation(labels; probability = 1)

The kernel for a channel with finitely many `labels`: with the given `probability` the label is replaced by one drawn
uniformly from all `labels`. With `probability = 1` nothing of the data point is left in its perturbed points.
"""
struct LabelPerturbation{V<:AbstractVector}
    labels::V
    probability::Float64
    function LabelPerturbation(labels::AbstractVector; probability::Real = 1)
        !isempty(labels) && allunique(labels) || throw(ArgumentError("LabelPerturbation needs unique labels, at least one"))
        0 < probability <= 1 || throw(ArgumentError("LabelPerturbation needs 0 < probability ≤ 1; got $probability"))
        return new{typeof(labels)}(labels, probability)
    end
end

# What one data point draws once and all its steps share. The loss conditions on it, so it need not be integrated out.
_perturbation_scale(rng, k::GaussianPerturbation) = k.lo * (k.hi / k.lo)^rand(rng)
_perturbation_scale(rng, ::LabelPerturbation) = nothing
_perturb(rng, k::GaussianPerturbation, σ, x::Real) = (T = float(typeof(x)); T(x) + T(σ) * randn(rng, T))
_perturb(rng, k::GaussianPerturbation, σ, x::AbstractArray{<:Real}) =
    (T = float(eltype(x)); T.(x) .+ T(σ) .* randn(rng, T, size(x)))
_perturb(rng, k::LabelPerturbation, _, x) = rand(rng) < k.probability ? rand(rng, k.labels) : x
_check_perturbable(::GaussianPerturbation, n, x) = x isa Union{Real,AbstractArray{<:Real}} && all(isfinite, x) ? nothing :
    throw(ArgumentError("a GaussianPerturbation needs finite real numbers on channel :$n"))
_check_perturbable(k::LabelPerturbation, n, x) = any(isequal(x), k.labels) ? nothing :
    throw(ArgumentError("the value $x on channel :$n is not among the labels of its LabelPerturbation"))

"""
    perturbed_points(rng, points, kernels::NamedTuple; M = 16) -> M × N matrix

`M` perturbed points for each of the `N` data `points`, the second argument of [`energy_discrepancy`](@ref).
A point is a `NamedTuple` with one value per channel. `kernels` gives a [`GaussianPerturbation`](@ref) or a
[`LabelPerturbation`](@ref) for the channels to perturb: a data point is perturbed once, and its `M` points are
perturbations of that. The channels without a kernel keep the value of the data point; the loss then trains the energy
as that of the conditional law given them, and leaves a function of them undetermined.

Draw new points for every step of a training loop, and outside the differentiated function.
"""
function perturbed_points(rng::AbstractRNG, points::AbstractVector{<:NamedTuple}, kernels::NamedTuple; M::Int = 16)
    M >= 1 || throw(ArgumentError("perturbed_points needs M ≥ 1"))
    isempty(points) && throw(ArgumentError("perturbed_points needs at least one data point"))
    isempty(kernels) && throw(ArgumentError("perturbed_points needs a kernel for at least one channel"))
    names = keys(kernels)
    for p in points, n in names
        haskey(p, n) || throw(ArgumentError("the data points have no channel :$n"))
        _check_perturbable(kernels[n], n, p[n])
    end
    columns = map(points) do p
        scales = map(k -> _perturbation_scale(rng, k), kernels)
        step(q) = merge(q, NamedTuple{names}(map((k, s, x) -> _perturb(rng, k, s, x), values(kernels), values(scales), values(q[names]))))
        centre = step(p)
        [step(centre) for _ in 1:M]
    end
    return reduce(hcat, columns)
end

"""
    energy_discrepancy(e, E; w = 1) -> Real
    energy_discrepancy(f, points, perturbed, ps, st; w = 1) -> Real

The contrastive estimate of the energy discrepancy (Schröder et al. 2023, §4) of a learned energy from its values `e` at
`N` data points and `E`, `M × N`, at their perturbed points:

```math
\\frac1N \\sum_i \\log\\Bigl(\\frac wM + \\frac1M \\sum_j e^{\\,e_i - E_{ji}}\\Bigr).
```

The first form takes energies computed in any way, such as a network on a whole batch. The second evaluates the factor
`f` at points on all its channels, with the energy it has in the graph's free energy
([`local_free_energy`](@ref Mycelium.local_free_energy)), at fixed state `st`; `perturbed` comes from [`perturbed_points`](@ref).
Both are differentiable: `parameter_gradient(p -> energy_discrepancy(f, points, perturbed, p, st), ps; ad)`.

**What it learns.** The energy up to a constant, or up to a function of the channels that were not perturbed. The loss says
nothing about that constant. With `w = 1`, the default, the expected loss is minimal at the energy of the data for every
`M`; more points lower its variance. The *value* is a biased estimate of the energy discrepancy, by ``O(1/M)``. With another `w` the
minimiser is biased too: `w > 1` gives flatter energies, `w < 1` steeper ones, and `w = 0`, the plain Monte Carlo estimate, has no lower
bound in general.

Energies must be finite, except that a perturbed point may have energy `Inf`: it counts as no point, in the value and in
the derivative. That derivative is right for a point that stays excluded when the parameters move. Where a parameter is just
about to admit the point, as in `-log(p)` at `p = 0`, the slope of the energy is infinite and its effect on the loss is not seen.
"""
function energy_discrepancy(e::AbstractVector{<:Real}, E::AbstractMatrix{<:Real}; w::Real = 1)
    M, N = size(E)
    N == length(e) || throw(DimensionMismatch("$(length(e)) data points, but perturbed points for $N"))
    M >= 1 && N >= 1 || throw(ArgumentError("energy_discrepancy needs data points and perturbed points"))
    0 <= w < Inf || throw(ArgumentError("energy_discrepancy needs a finite w ≥ 0; got $w"))
    all(isfinite, e) || throw(ArgumentError("a data point has an energy that is not finite"))
    # `isinf(x) && x > 0`, not `x == Inf`: a ForwardDiff dual equals a number only if its partials are zero too.
    all(x -> isfinite(x) || (isinf(x) && x > 0), E) || throw(ArgumentError("a perturbed point has the energy -Inf or NaN"))
    T = float(promote_type(eltype(e), eltype(E)))
    logw = LenticulumCore.stop_gradient(T(log(w)))                             # T(w) can be 0 or Inf where log(w) is neither
    D = _energy_difference.(transpose(e), E)
    # The largest term, held constant: its derivative cancels. With w > 0 it is at least log w, so nothing overflows
    # or vanishes, whatever the energies.
    top = LenticulumCore.stop_gradient(max.(maximum(D; dims = 1), logw))
    all(isfinite, top) || _refuse_differences(E, w, T)
    # divided before the sum, which could overflow where the mean does not
    return sum((top .+ log.(exp.(logw .- top) .+ sum(exp.(D .- top); dims = 1))) ./ N) - T(log(M))
end

# An excluded point gets a constant −Inf: an infinite partial of its energy would give 0 · Inf in the derivative of exp.
_energy_difference(e, E) = (d = float(e) - float(E); isinf(E) ? oftype(d, -Inf) : d)

function _refuse_differences(E, w, T)
    iszero(w) && any(all(isinf, E; dims = 1)) &&
        throw(ArgumentError("with w = 0 every data point needs a perturbed point of finite energy"))
    throw(ArgumentError("the energies of a data point and its perturbed points are so far apart that their difference overflows; the energies have the type $T"))
end

function energy_discrepancy(f::LenticulumCore.AbstractLenticulumFactor, points::AbstractVector{<:NamedTuple},
                            perturbed::AbstractMatrix{<:NamedTuple}, ps, st; w::Real = 1)
    names = map(LenticulumCore.channelname, LenticulumCore.channels(f))
    for p in Iterators.flatten((points, perturbed))
        length(p) == length(names) && all(in(keys(p)), names) || throw(ArgumentError(
            "a point needs one value on each channel $names of the factor; got the channels $(keys(p))"))
    end
    e = map(p -> _point_energy(f, p, ps, st), points)
    E = map(p -> _point_energy(f, p, ps, st), perturbed)
    return energy_discrepancy(e, E; w)
end
_point_energy(f, point, ps, st) = _local_scalar(ps, f, map(LenticulumCore.DiracBelief, point), st)
