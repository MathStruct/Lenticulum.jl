# ---------------------------------------------------------------------------
# Beyond one point: every stable answer a query has, and how sharply each is determined.
#
#   implicit_roots    runs `implicit_infer` from several starts (the clamped inputs fixed),
#                     keeps the converged, stable answers, removes duplicates. A multivalued
#                     relation then returns all its branches instead of the one whose basin
#                     the start happened to lie in.
#   implicit_laplace  the Laplace approximation at an answer: the inverse of the symmetric
#                     part of the residual's Jacobian on the free coordinates, which the
#                     solver and the adjoint already compute.
#
# See `implicit.md` §5 and `Open Problems in Implicit Diffusion Learning.md` (T1, I2, I4).
# ---------------------------------------------------------------------------

"""
    implicit_roots(m, z₀, ρ, ps, st; nstarts = 16, spread = 1.0, starts = nothing,
                   rng = Xoshiro(0), unique_tol = 1e-3, generators = (), kwargs...) -> (Vector{ImplicitSolution}, st)

All distinct **stable** answers to a query that a set of starting points reaches. Starts are
`z₀` itself and `nstarts` perturbations of it on the free coordinates (normal, standard
deviation `spread`), or the vectors in `starts`; hard-clamped coordinates stay fixed. Each start
is solved with [`implicit_infer`](@ref) (`kwargs` are passed on); converged, stable solutions
are kept, and two are the same answer if they differ by less than `unique_tol` on the
free coordinates, relative to one plus their norm.

The answers are ordered by the query's energy ``U(z) + \\tfrac12\\lVert P(z - z_0)\\rVert^2`` when the
predictor has an energy, i.e. is an [`EnergyNetwork`](@ref) or a closed-form
[`GaussianMixtureEps`](@ref) (lowest first, i.e. the most plausible answer first),
and otherwise in the order found. There is no guarantee that every stable answer is found;
more starts and a larger `spread` find more.

With `generators`, the known symmetries of the query ([`implicit_infer`](@ref)), two points of one orbit are the same
answer. The orbit may be a closed curve, a torus, a sphere or the poses of a body (`orbits.md` §5). If a solution can also move in a direction that no generator
gives, it throws an `ArgumentError`: a symmetry is missing, or a coordinate is not determined at all.
"""
implicit_roots(m::AbstractImplicitRelation, z₀, ρ, ps, st; kwargs...) = _implicit_roots(m, z₀, ρ, ps, st, (); kwargs...)

# `loose`: rotations that the evidence breaks, perhaps too weakly to be seen in the curvature. A direction they give may be flat (F50).
function _implicit_roots(m, z₀, ρ, ps, st, loose; nstarts::Integer = 16, spread = 1.0,
                         starts = nothing, rng::AbstractRNG = Random.Xoshiro(0), unique_tol = 1e-3, generators = (),
                         linsolve::AbstractLinearSolve = DenseSolve(), kwargs...)
    free = .!isinf.(ρ)
    inits = if starts === nothing
        perturbed() = (z = float.(copy(z₀)); z[free] .+= spread .* randn(rng, count(free)); z)
        [float.(copy(z₀)), (perturbed() for _ in 1:nstarts)...]
    else
        collect(starts)
    end
    found, st = _distinct_roots(m, z₀, ρ, ps, st, inits, unique_tol, generators, loose, linsolve; kwargs...)
    roots = [r for r in found]                                   # concrete element type
    _has_energy(m) && length(roots) > 1 || return (roots, st)
    energies = _root_energies(m, roots, z₀, ρ, ps, st)
    return (roots[sortperm(energies)], st)
end

# barriers, so that the state reassigned across starts is not captured (Q25)
function _distinct_roots(m, z₀, ρ, ps, st, inits, unique_tol, generators, loose, linsolve; kwargs...)
    roots = ImplicitSolution[]
    for z_init in inits
        sol, st = implicit_infer(m, z₀, ρ, ps, st; z_init, generators, linsolve, kwargs...)
        sol.converged && !isempty(generators) && _check_flat(linsolve, m, sol, z₀, ρ, ps, st, generators, loose)
        (sol.converged && sol.stable) || continue
        _known_answer(linsolve, m, roots, sol.z, z₀, ρ, ps, st, generators, unique_tol) == 0 || continue
        push!(roots, sol)
    end
    return (roots, st)
end
# Which of these answers is z: its index, or 0. Compared are the free coordinates: a hard clamp is the same in all answers, and a large one would hide how far
# apart they are (LP-134). But the solver stops at a residual relative to the whole state, so beside a large clamp two runs to one answer can end further apart
# than `unique_tol`. The pairs that only the scale of the whole state would join are therefore compared once more, each after one Newton step.
function _known_answer(linsolve, m, roots, z, z₀, ρ, ps, st, generators, unique_tol)
    free = .!isinf.(ρ)
    y = z[free]
    k = _nearest_answer(m, roots, z, free, ps, generators, unique_tol * (1 + norm(y)))
    k == 0 || return k
    all(free) && return 0
    wide = unique_tol * (1 + norm(z))
    _nearest_answer(m, roots, z, free, ps, generators, wide) == 0 && return 0
    better(x) = _newton_corrected(linsolve, m, x, z₀, ρ, ps, st, generators, wide)
    states = typeof(z)[r.z for r in roots]                       # of one type, since all answer one query
    z′ = better(z)
    return _nearest_answer(m, map(better, states), z′, free, ps, generators, unique_tol * (1 + norm(z′[free])))
end
_state(r::ImplicitSolution) = r.z
_state(z::AbstractVector) = z
# the first answer, given as a solution or as its state, within `tol` of z or of its orbit
# The values alone are compared: with derivatives the norm of a zero difference is NaN, and one answer counted twice.
function _nearest_answer(m, roots, z_, free, ps, generators, tol)
    z = LenticulumCore.stop_gradient(z_)
    y = z[free]
    k = findfirst(r -> norm(LenticulumCore.stop_gradient(_state(r)[free]) .- y) <= tol, roots)
    k === nothing || return k
    isempty(generators) && return 0
    C = _orbit_of(z, free, generators, _orbit_tol(m, z, ps))
    C === nothing && return 0
    k = findfirst(r -> _orbit_distance(C, y, LenticulumCore.stop_gradient(_state(r)[free])) <= tol, roots)
    return k === nothing ? 0 : k
end
# z after one Newton step, across its orbit; unchanged where the step is no small correction
function _newton_corrected(linsolve, m, z, z₀, ρ, ps, st, generators, limit)
    free = .!isinf.(ρ)
    r, = implicit_residual(m, z, z₀, ρ, ps, st)
    δ = if isempty(generators)
        _newton_system(linsolve, m, z, ρ, ps, st).solve(r[free])
    elseif linsolve isa DenseSolve
        J = prior_jacobian(m, z, ps, st; coords = free) .+ Diagonal(ρ[free] .^ 2)
        _lift(J, orbit_tangents(m, z, z₀, ρ, ps, st, generators)) \ r[free]
    else
        zero(r[free])                                            # matrix-free there is no step across an orbit
    end
    norm(LenticulumCore.stop_gradient(δ)) <= limit || return z
    better = copy(z)
    better[free] .-= δ
    return better
end
_root_energies(m, roots, z₀, ρ, ps, st) = [_query_energy(m, r.z, z₀, ρ, ps, st) for r in roots]

# Same multistart search as `_implicit_roots`, also returning `(n_attempted, n_distinct_starts,
# n_converged_distinct)` so `query_report` (Q63) can tell an effective distinct search from
# duplicate starts (`spread = 0`, `starts = [z, z]`) or non-converging starts.
function _implicit_roots_stats(m, z₀, ρ, ps, st; nstarts::Integer = 16, spread = 1.0,
                               starts = nothing, rng::AbstractRNG = Random.Xoshiro(0),
                               unique_tol = 1e-3, generators = (),
                               linsolve::AbstractLinearSolve = DenseSolve(), kwargs...)
    free = .!isinf.(ρ)
    inits = if starts === nothing
        perturbed() = (z = float.(copy(z₀)); z[free] .+= spread .* randn(rng, count(free)); z)
        [float.(copy(z₀)), (perturbed() for _ in 1:nstarts)...]
    else
        collect(starts)
    end
    found, st, n_distinct, n_conv_distinct = _distinct_roots_stats(
        m, z₀, ρ, ps, st, inits, free, unique_tol, generators, linsolve; kwargs...)
    roots = [r for r in found]
    if _has_energy(m) && length(roots) > 1
        energies = _root_energies(m, roots, z₀, ρ, ps, st)
        roots = roots[sortperm(energies)]
    end
    return (roots, st, length(inits), n_distinct, n_conv_distinct)
end

function _distinct_roots_stats(m, z₀, ρ, ps, st, inits, free, unique_tol, generators, linsolve; kwargs...)
    roots = ImplicitSolution[]
    seen_inits = Vector{Vector{Float64}}()
    n_distinct = 0
    n_conv_distinct = 0
    init_tol = sqrt(eps(Float64))
    for z_init in inits
        u = Float64[Float64(LenticulumCore.stop_gradient(z_init[j])) for j in eachindex(free) if free[j]]
        is_new_start = !any(s -> norm(s .- u) ≤ init_tol * (1 + norm(u)), seen_inits)
        if is_new_start
            push!(seen_inits, u)
            n_distinct += 1
        end
        sol, st = implicit_infer(m, z₀, ρ, ps, st; z_init, generators, linsolve, kwargs...)
        sol.converged && !isempty(generators) && _check_flat(linsolve, m, sol, z₀, ρ, ps, st, generators, ())
        (sol.converged && sol.stable) || continue
        is_new_start && (n_conv_distinct += 1)
        _known_answer(linsolve, m, roots, sol.z, z₀, ρ, ps, st, generators, unique_tol) == 0 || continue
        push!(roots, sol)
    end
    return (roots, st, n_distinct, n_conv_distinct)
end

"""
    round_trip(m, sol::ImplicitSolution, z₀, ρ, ps, st; kwargs...) -> (NamedTuple, st)

Is the answer `sol` to the query `(z₀, ρ)` on the relation, or a projection onto it? The query
is reversed: the coordinates it clamped hard (``\\rho_i = \\infty``) are freed, every other one is
clamped hard at the answer, and [`implicit_infer`](@ref) solves back from the answer itself
(`kwargs` are passed on). An answer on the relation is already a root of the reversed query, so
the clamped coordinates do not move; a query off the relation (``x = 1.3`` on the unit circle)
has a root on the smoothed density's ridge, from which the reversed query walks back onto the
relation (``x \\approx 1``).

Returns `(distance, solution)`: `distance` is ``\\lVert z'_C - z_{0,C}\\rVert``, the displacement of
the clamped coordinates ``C``, in data units, and `solution` the reversed query's
[`ImplicitSolution`](@ref). When it did not converge or is not stable, `distance` is `Inf`: no
stable point of the relation was found through the answer. A query without hard clamps has
nothing to send back and returns `distance = 0` and `solution = nothing`.

Soft evidence (``0 < \\rho_i < \\infty``) pulls an answer off the relation towards its targets; the
reversed query clamps those coordinates at the answer, so `distance` then measures how far the
evidence pulled, a conflict between the evidence and the relation, as well as a query off it.

The answer is called on the relation when `distance` is below a tolerance in the data's units,
such as a few noise widths of the data. The smoothing bias of the field moves even an exact
answer a little (``O(\\sigma_t^2\\kappa)``, `implicit.md`), so the tolerance must be above it.
"""
function round_trip(m::AbstractImplicitRelation, sol::ImplicitSolution, z₀, ρ, ps, st; kwargs...)
    hard = isinf.(ρ)
    T = float(eltype(sol.z))                     # not eltype(ρ): a precision vector may be a Vector{Any}
    any(hard) || return ((distance = zero(T), solution = nothing), st)
    ρ′ = map(h -> h ? zero(T) : T(Inf), hard)
    back, st = implicit_infer(m, sol.z, ρ′, ps, st; z_init = sol.z, kwargs...)
    d = (back.converged && back.stable) ? norm(back.z[hard] .- z₀[hard]) : T(Inf)
    return ((distance = float(d), solution = back), st)
end

"""
    ridge_residual(m, z, ps, st; codim) -> (NamedTuple, st)
    ridge_residual(m, sol::ImplicitSolution, ρ, ps, st; codim = count(!isinf, ρ)) -> (NamedTuple, st)

Is the point `z` on the relation, judged by the field at `z` alone? The relation is the ridge of
the smoothed density, of codimension `codim`: across it (``k`` = `codim` directions) the field
pulls back, along it the field may still drift, since the density varies along the relation. Let
``S = \\operatorname{sym}\\,\\partial g/\\partial z`` be the symmetric part of the field's full
Jacobian ([`prior_jacobian`](@ref), all coordinates, clamped ones included), ``V`` its
eigenvectors of the ``k`` largest eigenvalues ``\\Lambda`` (the normal directions) and ``g`` the
field ([`prior_field`](@ref)). Then

```math
\\delta = V\\Lambda^{-1}V^\\top g(z)
```

is a Newton step projected on the normal directions (subspace-constrained mean shift, Ozertem &
Erdogmus 2011, projects the mean-shift vector the same way), and its length is the first-order **distance** to the
ridge, in data units: exact for a Gaussian (an affine field with a symmetric Jacobian), and
unchanged by the field's weight `λ`. The tangential part of ``g`` is dropped, so an answer on the
relation where the density changes along it is not rejected; nor is one where the relation is
parallel to a clamped coordinate, where [`round_trip`](@ref) fails (`calibration.md`, "Remedies").

For an answer `sol` to a query with precisions `ρ`, the codimension is by default the number of
free coordinates: the relation is taken to determine them from the clamped ones.

Returns `(distance, residual, curvature, gap, normal)`:

- `distance` ``\\lVert\\delta\\rVert``; `Inf` when a normal curvature is not positive (``\\Lambda_{\\min} \\le 0``):
  the field does not pull back across in every normal direction, so `z` is on no ridge of this
  codimension;
- `residual` ``\\lVert V^\\top g\\rVert``, the normal component of the field, in the field's units;
- `curvature` ``\\Lambda``, ascending;
- `gap` the smallest normal minus the largest tangential eigenvalue (`Inf` when `codim` is the
  dimension). Where it is small the normal directions are not well determined (a crossing of two
  branches, an isotropic blob), and so neither is `distance`;
- `normal` ``V``, the normal directions as columns.

`codim = 0` gives `distance = 0`. Soft evidence that pulls an answer off the relation shows in
`distance` as it does in the round trip's. The Jacobian is formed in full, one derivative pass per
coordinate and noise level, so this is for states of moderate dimension; there is no matrix-free
version. The answer is called on the relation when `distance` is below a tolerance in data units,
above the smoothing bias (``O(\\sigma_t^2\\kappa)``, `implicit.md`).
"""
function ridge_residual(m::AbstractImplicitRelation, z, ps, st; codim::Integer)
    n = length(z)
    0 ≤ codim ≤ n || throw(ArgumentError("codim must lie in 0:$n, got $codim"))
    g, st = prior_field(m, z, ps, st)
    J = Matrix(prior_jacobian(m, z, ps, st))
    T = float(eltype(J))
    E = eigen(Symmetric((J .+ J') ./ 2))                     # ascending eigenvalues
    N = (n - codim + 1):n
    V, Λ = E.vectors[:, N], E.values[N]
    gap = codim == 0 ? T(-Inf) : codim == n ? T(Inf) : E.values[n - codim + 1] - E.values[n - codim]
    c = V' * Array(g)
    d = codim == 0 ? zero(T) : all(>(0), Λ) ? norm(c ./ Λ) : T(Inf)
    return ((distance = d, residual = norm(c), curvature = Λ, gap = gap, normal = V), st)
end

ridge_residual(m::AbstractImplicitRelation, sol::ImplicitSolution, ρ, ps, st; codim::Integer = count(!isinf, ρ)) =
    ridge_residual(m, sol.z, ps, st; codim)

_has_energy(m) = false
_has_energy(::ImplicitDiffusion{<:NoisePredictor{<:EnergyNetwork}}) = true
_has_energy(::ImplicitDiffusion{<:NoisePredictor{<:GaussianMixtureEps}}) = true

_query_energy(m, z, z₀, ρ, ps, st) = first(_query_energy_state(m, z, z₀, ρ, ps, st))

function _query_energy_state(m, z, z₀, ρ, ps, st)
    U, st = implicit_energy(m, z, ps, st)
    soft = .!isinf.(ρ)
    return (U + sum(abs2, ρ[soft] .* (z[soft] .- z₀[soft])) / 2, st)
end

"""
    density_lambda(schedule, nodes::FieldNodes) -> λ

The weighting ``\\lambda = 1 / \\sum_k w_k\\,\\sigma_k^2/\\alpha_k^2`` under which the implicit learner's prior
term is a weighted **average** of smoothed negative log-densities,
``U(z) \\approx \\sum_k \\bar w_k\\,(-\\log p_{t_k}(\\alpha_k z + \\sigma_k\\varepsilon_k))`` with ``\\sum_k \\bar w_k = 1``: a proper
negative log-density, in the same units as the clamp's Gaussian log-likelihood. With it,
[`implicit_laplace`](@ref) returns covariances in data units. For queries whose coordinates are
all hard inputs or free outputs (``\\rho_i \\in \\{0, \\infty\\}``), λ does not change the answers, only
the curvature; with soft evidence it sets the balance between prior and evidence.
"""
density_lambda(s::AbstractNoiseSchedule, nodes::FieldNodes) =
    1 / sum(nodes.w[k] * sigma(s, t)^2 / alpha(s, t)^2 for (k, t) in enumerate(nodes.t))

"""
    implicit_laplace(m, sol, ρ, ps, st) -> (mean, cov, free)

The Laplace approximation of the query at the answer `sol`: mean `sol.z`, and on the free
coordinates the covariance

```math
\\Sigma_{FF} = \\bigl(\\operatorname{sym} J_{FF}\\bigr)^{-1}, \\qquad J_{FF} = \\partial_{z_F} r_F(z^\\star) = \\partial_{z_F} g_F + \\operatorname{diag}(\\rho_F^2),
```

the inverse curvature of the query's energy (for an energy-parametrised predictor ``J_{FF}`` is
already symmetric; otherwise its symmetric part is used). Hard-clamped coordinates have zero
variance. `free` marks the free coordinates.

**Non-conservative fields.** For a noise predictor that is not an energy network, the field need
not be a gradient, ``J_{FF}`` need not be symmetric, and there need be no energy whose curvature
this is: ``(\\operatorname{sym} J_{FF})^{-1}`` is then a local-curvature (stability) measure, not a
Laplace posterior covariance. A warning is given when the antisymmetric part exceeds
``10^{-6}`` of ``\\lVert J_{FF} \\rVert`` (review of 2026-11-04).

**Units.** The energy is the clamp ``\\tfrac12\\lVert P(z - z_0)\\rVert^2`` (a Gaussian log-likelihood with
precision ``\\rho^2``) plus the prior term, a weighted sum of smoothed negative log-densities
scaled by `m.λ`. `cov` is a calibrated posterior covariance when that prior term is a calibrated
negative log-prior. Build the model with `λ = density_lambda(schedule, nodes)` for that: the
covariance is then calibrated to the density *smoothed at the field's noise levels* (wider than
the data distribution by those levels). With another λ it is a relative measure of how sharply
the answer is determined. Throws unless `sol` converged to a stable answer.
"""
function implicit_laplace(m::AbstractImplicitRelation, sol::ImplicitSolution, ρ, ps, st)
    (sol.converged && sol.stable) ||
        throw(ArgumentError("the Laplace approximation needs a converged, stable answer (a local minimum)"))
    free = .!isinf.(ρ)
    J = prior_jacobian(m, sol.z, ps, st; coords = free) .+ Diagonal(ρ[free] .^ 2)
    LinearAlgebra.norm(J .- J') > 2e-6 * LinearAlgebra.norm(J) && @warn "implicit_laplace: J_FF is not symmetric \
        (a non-conservative field): the covariance is the inverse of its symmetric part, a local-curvature \
        measure rather than a Laplace posterior covariance"
    C = LinearAlgebra.cholesky(Symmetric((J .+ J') ./ 2); check = false)
    LinearAlgebra.issuccess(C) ||
        throw(ArgumentError("the symmetric part of J_FF is not positive definite at the solution"))
    ΣF = inv(C)
    n = length(sol.z)
    Σ = zeros(eltype(ΣF), n, n)
    Σ[free, free] .= ΣF
    return (mean = sol.z, cov = Σ, free = free)
end

# --- Answers as beliefs ----------------------------------------------------------------------

_indices(coords::AbstractVector{Bool}) = findall(coords)
_indices(coords) = collect(coords)

"""
    laplace_belief(m, sol, ρ, ps, st; coords = free, linsolve = DenseSolve()) -> GaussianBelief

The Laplace approximation at the answer `sol` ([`implicit_laplace`](@ref)) as a
`GaussianBelief`, marginalised onto `coords` (indices or a mask; default: all free
coordinates). Hard-clamped coordinates have no variance and cannot be among `coords`.
Calibrated in data units when the model is built with [`density_lambda`](@ref).

With `linsolve = KrylovSolve()` only the marginal is computed, one conjugate-gradient solve per
coordinate in `coords`, so a label's covariance can be read off a query whose image is free.
"""
function laplace_belief(m::AbstractImplicitRelation, sol::ImplicitSolution, ρ, ps, st;
                        coords = .!isinf.(ρ), linsolve::AbstractLinearSolve = DenseSolve())
    idx = _indices(coords)
    Σ, _ = _laplace_marginal(linsolve, m, sol, ρ, ps, st, idx; logdet = false)
    return LenticulumCore.Gaussian(sol.z[idx], Σ)
end

_check_free(free, idx) = all(free[idx]) ||
    throw(ArgumentError("`coords` must be free coordinates; hard-clamped ones have no variance"))

# The Laplace covariance on the coordinates `idx` (all free), and ½ log det Σ_FF of the whole
# free block (the mixture weights need it).
function _laplace_marginal(::DenseSolve, m, sol, ρ, ps, st, idx; logdet::Bool)
    (sol.converged && sol.stable) ||
        throw(ArgumentError("the Laplace approximation needs a converged, stable answer (a local minimum)"))
    free = .!isinf.(ρ)
    _check_free(free, idx)
    J = prior_jacobian(m, sol.z, ps, st; coords = free) .+ Diagonal(ρ[free] .^ 2)
    C = LinearAlgebra.cholesky(Symmetric((J .+ J') ./ 2); check = false)
    LinearAlgebra.issuccess(C) ||
        throw(ArgumentError("the symmetric part of J_FF is not positive definite at the solution"))
    ΣF = inv(C)
    pos = cumsum(free)[idx]
    hld = logdet ? -LinearAlgebra.logdet(C) / 2 : NaN
    return (Matrix(Symmetric(ΣF[pos, pos])), hld)
end

# matrix-free: Σ e_i by conjugate gradients on sym J_FF for each i in idx, log det by stochastic
# Lanczos quadrature (Σ_FF = (sym J_FF)⁻¹, so ½ log det Σ_FF = -½ log det sym J_FF)
function _laplace_marginal(ls::KrylovSolve, m, sol, ρ, ps, st, idx; logdet::Bool)
    (sol.converged && sol.stable) ||
        throw(ArgumentError("the Laplace approximation needs a converged, stable answer (a local minimum)"))
    free = .!isinf.(ρ)
    _check_free(free, idx)
    op = _free_operators(m, sol.z, ρ, ps, st)
    pos = cumsum(free)[idx]                            # positions among the free coordinates
    Σ = zeros(eltype(float(sol.z)), length(idx), length(idx))
    for (a, i) in enumerate(pos)
        e = zeros(eltype(Σ), op.n); e[i] = 1
        x, ok = _cg(op.S, e; rtol = ls.rtol, maxiters = ls.maxiters)
        ok || @warn "laplace: conjugate gradients stopped short of rtol = $(ls.rtol); the covariance is approximate"
        Σ[:, a] .= x[pos]
    end
    hld = logdet ? -_logdet(op.S, op.n, ls, op.T) / 2 : NaN
    return (Matrix(Symmetric((Σ .+ Σ') ./ 2)), hld)
end

"""
    implicit_mixture(m, z₀, ρ, ps, st; coords = free, linsolve = DenseSolve(), generators = (),
                     kwargs...) -> (MixtureBelief, st)

Every answer to a query as one belief: a mixture of the Laplace Gaussians at the stable roots
that [`implicit_roots`](@ref) finds (`kwargs` are passed on), marginalised onto `coords`.

The weights are the Laplace estimates of each answer's probability mass,
``w_k \\propto e^{-E(z_k)}\\,\\det(\\Sigma_k)^{1/2}``, with ``E`` the query's energy (the relation's
plus the clamp's) and ``\\Sigma_k`` the full free-coordinate covariance, when the relation has an
energy: an [`EnergyNetwork`](@ref), a closed-form [`GaussianMixtureEps`](@ref), or a product of
them. Otherwise the field determines no relative heights and the weights are equal. Build the
model with [`density_lambda`](@ref) so that the energy is a calibrated negative log-density.
Throws if no stable answer is found.

With `linsolve = KrylovSolve()` the roots are found matrix-free, the covariances are computed
on `coords` only, and ``\\log\\det\\Sigma_k`` is a stochastic Lanczos estimate (exact when at most
`probes` coordinates are free).

With `generators`, the known symmetries of the query, an answer that one of them moves is a closed orbit. It enters as
equally weighted Gaussians along the orbit, with the mean and covariance that the orbit has. Its total weight is
``e^{-E}\\,\\ell\\,(2\\pi)^{-1/2}\\det(\\Sigma_\\perp)^{1/2}``, with ``\\ell`` the length of the orbit and ``\\Sigma_\\perp`` the covariance
across it (`orbits.md` §5). With the three
rotations of space the orbit can be a sphere or the poses of a body, with rotations that commute a torus; its area or volume takes the place of
the length. Ask for few `coords`: the Gaussians then follow the orbit of these coordinates only, which can take far fewer. All need `DenseSolve()`.
"""
function implicit_mixture(m::AbstractImplicitRelation, z₀, ρ, ps, st; coords = .!isinf.(ρ),
                          linsolve::AbstractLinearSolve = DenseSolve(), generators = (), kwargs...)
    roots, st = implicit_roots(m, z₀, ρ, ps, st; linsolve, generators, kwargs...)
    isempty(roots) && throw(ArgumentError("no stable answer found; try more starts or a larger spread"))
    return (_roots_mixture(m, roots, z₀, ρ, ps, st, coords, linsolve, generators), st)
end

function _roots_mixture(m, roots, z₀, ρ, ps, st, coords, linsolve, generators)
    comps, logw = _answer_components(m, roots, z₀, ρ, ps, st, coords, linsolve, generators)
    return _weighted(comps, logw)
end
# The Laplace Gaussians at the roots and their log masses, not normalised.
# A barrier: `st` is assigned once here, so the closures do not box it (Q25)
function _laplace_components(m, roots, z₀, ρ, ps, st, coords, linsolve)
    idx = _indices(coords)
    comps = map(roots) do r
        Σ, hld = _laplace_marginal(linsolve, m, r, ρ, ps, st, idx; logdet = _has_energy(m))
        (LenticulumCore.Gaussian(r.z[idx], Σ), hld)
    end
    logw = if _has_energy(m)
        [-_query_energy(m, r.z, z₀, ρ, ps, st) + c[2] for (r, c) in zip(roots, comps)]
    else
        zeros(length(roots))
    end
    return ([c[1] for c in comps], logw)
end

# --- Categorical answers ---------------------------------------------------------------------

"""
    categorical_answer(mix::MixtureBelief, classes::AbstractMatrix; labels = nothing, radius = nothing,
                       temperature = nothing, cov_scale = 1) -> (belief, unassigned, assignment)

A mixture answer on label coordinates read as a class: each component is assigned to the
nearest column of `classes` (the class codes, e.g. scaled one-hot vectors, one column per
class), and the weights of the components assigned to a class are summed.

- `belief`: a `CategoricalBelief` over the classes (with `labels`), normalised over the
  **assigned** mass; `nothing` if no component is assigned. With `temperature = τ` it is
  instead the posterior of the code given each component's position and covariance,
  ``p(k) = \\sum_j w_j\\,\\mathcal N(c_k;\\ \\mu_j,\\ \\kappa\\Sigma_j + \\tau^2 I) / \\sum_l \\mathcal N(c_l;\\ \\mu_j,\\ \\kappa\\Sigma_j + \\tau^2 I)``
  with ``\\kappa`` = `cov_scale`, which gives graded probabilities also when the query has a
  single root (a root between two codes splits its mass between them). Fit τ and κ on held-out
  answers with [`calibrate_temperature`](@ref): κ < 1 sharpens a Laplace covariance that is too
  wide, τ widens one that is too narrow.
- `unassigned`: the mixture weight of the components at least `radius` from every class
  code, reported rather than dropped. A root between the codes is an answer the relation gives
  but no class describes (a smoothing artefact, or a query outside the data).
- `assignment`: the class of each component, `0` for unassigned.

`radius` defaults to half the smallest distance between two class codes, so that the regions
do not overlap. The means are compared, not the Gaussians: a component's own spread does not
split its mass between classes.
"""
function categorical_answer(mix::LenticulumCore.MixtureBelief, classes::AbstractMatrix; labels = nothing,
                            radius::Union{Nothing,Real} = nothing, temperature::Union{Nothing,Real} = nothing,
                            cov_scale::Real = 1)
    K = size(classes, 2)
    K ≥ 1 || throw(ArgumentError("need at least one class code"))
    r = radius === nothing ? (K == 1 ? Inf :
        minimum(norm(classes[:, a] .- classes[:, b]) for a in 1:K for b in (a + 1):K) / 2) : float(radius)
    w = LenticulumCore.mixture_weights(mix)
    assignment = map(mix.components) do c
        μ = LenticulumCore.belief_mean(c)
        length(μ) == size(classes, 1) || throw(DimensionMismatch(
            "components on $(length(μ)) coordinates, class codes on $(size(classes, 1))"))
        d = [norm(μ .- view(classes, :, k)) for k in 1:K]
        k = argmin(d)
        d[k] < r ? k : 0
    end
    p = zeros(eltype(w), K)
    for (a, wi) in zip(assignment, w)
        a > 0 && (p[a] += wi)
    end
    unassigned = max(one(eltype(w)) - sum(p), zero(eltype(w)))
    if temperature !== nothing
        q = _code_mixture(mix, classes, temperature, cov_scale)
        return (belief = LenticulumCore.CategoricalBelief(q; labels), unassigned = unassigned, assignment = assignment)
    end
    belief = sum(p) > 0 ? LenticulumCore.CategoricalBelief(p; labels) : nothing
    return (belief = belief, unassigned = unassigned, assignment = assignment)
end

"""
    code_posterior(g, classes, τ; cov_scale = 1) -> Vector

The probability of each class code (column of `classes`) given a Gaussian answer `g` on the
label coordinates, with the codes equally likely a priori: ``\\propto \\mathcal N(c_k;\\ \\mu,\\ \\kappa\\Sigma + \\tau^2 I)``,
``\\kappa`` = `cov_scale`.
"""
function code_posterior(g, classes::AbstractMatrix, τ::Real; cov_scale::Real = 1)
    μ = LenticulumCore.belief_mean(g)
    Σ = Symmetric(cov_scale .* Matrix(LenticulumCore.belief_cov(g)) .+ τ^2 .* I(length(μ)))
    F = LinearAlgebra.cholesky(Σ)
    ℓ = [-sum(abs2, F.L \ (view(classes, :, k) .- μ)) / 2 for k in axes(classes, 2)]
    q = exp.(ℓ .- maximum(ℓ))
    return q ./ sum(q)
end

_code_mixture(mix, classes, τ, κ) =
    (q = sum(wi .* code_posterior(c, classes, τ; cov_scale = κ) for (wi, c) in zip(LenticulumCore.mixture_weights(mix), mix.components));
     q ./ sum(q))

"""
    calibrate_temperature(answers, classes, truth; bounds = (1e-3, 10), scale_bounds = (1e-4, 10))
        -> (temperature = τ, cov_scale = κ, nll)

The temperature τ and covariance scale κ of [`categorical_answer`](@ref) that maximise the
likelihood of the true classes `truth` (indices into the columns of `classes`) on held-out
answers: `answers` are the mixtures (`MixtureBelief`s on the label coordinates) of held-out
queries. Alternating golden-section searches over ``\\log\\tau`` and ``\\log\\kappa`` within the bounds
(τ in the units of the codes). `nll` is the mean negative log-likelihood at the optimum. Pass
`scale_bounds = (1, 1)` to fit τ alone.
"""
function calibrate_temperature(answers::AbstractVector, classes::AbstractMatrix, truth::AbstractVector;
                               bounds = (1e-3, 10.0), scale_bounds = (1e-4, 10.0), rounds::Integer = 4)
    length(answers) == length(truth) || throw(DimensionMismatch("one true class per answer"))
    nll(lτ, lκ) = -sum(log(max(_code_mixture(a, classes, exp(lτ), exp(lκ))[k], 1e-300))
                       for (a, k) in zip(answers, truth)) / length(truth)
    lτ, lκ = log(sqrt(prod(float.(bounds)))), 0.0
    lκ = clamp(lκ, log.(float.(scale_bounds))...)
    for _ in 1:rounds
        lτ = _golden(x -> nll(x, lκ), log.(float.(bounds))...)
        scale_bounds[1] == scale_bounds[2] && break
        lκ = _golden(x -> nll(lτ, x), log.(float.(scale_bounds))...)
    end
    return (temperature = exp(lτ), cov_scale = exp(lκ), nll = nll(lτ, lκ))
end

# the minimiser of a unimodal f on [a, b]
function _golden(f, a, b; iters::Integer = 50)
    a == b && return a
    φ = (sqrt(5) - 1) / 2
    c, d = b - φ * (b - a), a + φ * (b - a)
    fc, fd = f(c), f(d)
    for _ in 1:iters
        if fc < fd
            b, d, fd = d, c, fc
            c = b - φ * (b - a); fc = f(c)
        else
            a, c, fc = c, d, fd
            d = a + φ * (b - a); fd = f(d)
        end
    end
    return (a + b) / 2
end

"""
    implicit_classify(m, z₀, ρ, ps, st; label, classes, labels = nothing, radius = nothing,
                      starts = class codes, kwargs...) -> (answer, st)

Classification as a query: the coordinates `label` (indices) are free and read as a class,
the others are clamped or soft as `ρ` says. Runs [`implicit_mixture`](@ref) on the label
coordinates, by default started from every class code (the columns of `classes` placed in
the label coordinates, the rest of `z₀` unchanged), and reads the answer with
[`categorical_answer`](@ref) (with `radius`, `temperature` and `cov_scale`). `kwargs` go to the solver
(`maxiters`, `linsolve`, …).

`answer` holds `belief` (a `CategoricalBelief`, or `nothing`), `unassigned`, `assignment` and
`mixture`, the Gaussian mixture it was read from. The class probabilities are the Laplace masses
of the roots, so they are calibrated only when the relation has an energy (an
[`EnergyNetwork`](@ref) or a closed-form mixture) and λ is [`density_lambda`](@ref); without
an energy every root weighs the same.
"""
function implicit_classify(m::AbstractImplicitRelation, z₀, ρ, ps, st; label, classes::AbstractMatrix,
                           labels = nothing, radius = nothing, temperature = nothing, cov_scale = 1, starts = nothing,
                           kwargs...)
    idx = _indices(label)
    length(idx) == size(classes, 1) || throw(DimensionMismatch(
        "$(length(idx)) label coordinates, class codes of length $(size(classes, 1))"))
    all(!isinf, ρ[idx]) || throw(ArgumentError("the label coordinates must not be hard-clamped"))
    inits = starts === nothing ? [(z = float.(copy(z₀)); z[idx] .= c; z) for c in eachcol(classes)] : starts
    mix, st = implicit_mixture(m, z₀, ρ, ps, st; coords = idx, starts = inits, kwargs...)
    a = categorical_answer(mix, classes; labels, radius, temperature, cov_scale)
    return ((a..., mixture = mix), st)
end
