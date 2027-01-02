# ---------------------------------------------------------------------------
# The query report (P11, extended by Q63): every query returns a root; this says what was
# checked on that root, with which method, tolerance, evidence source, assumptions and reason.
#
# It gathers the checks the package already has into one record:
#   the solve       converged, stable (ImplicitSolution)
#   other starts    the stable roots `implicit_roots` reaches, and where the answer is among them
#   conditioning    cond₁ J_FF, the scaled condition number (the pullback's test) and the smallest eigenvalue of sym J_FF
#   on the relation `round_trip`, `ridge_residual` (dense solves), and `coverage` when a reference is given
# records each property as `:verified`, `:violated`, `:unknown` or `:inapplicable` in `checks`,
# and retains the legacy `flags` / `trusted` interface for documented migration. See `report.md`.
# ---------------------------------------------------------------------------

"""
    QueryReport

What [`query_report`](@ref) found about one answer to a query. Fields:

| field | meaning |
|---|---|
| `solution` | the answer, an [`ImplicitSolution`](@ref) |
| `converged`, `stable` | from the solve |
| `roots` | the distinct stable roots reached from other starts ([`implicit_roots`](@ref)), lowest energy first when the relation has one |
| `rank` | the answer's position in `roots`, `0` if it is not among them |
| `conditioning` | `(cond, scaled, lambda_min)`: ``\\operatorname{cond}_1 J_{FF}``, the condition number scaled by the terms of ``J_{FF}`` that the pullback tests (both `nothing` with [`KrylovSolve`](@ref)) and the smallest eigenvalue of ``\\operatorname{sym} J_{FF}`` |
| `round_trip` | the result of [`round_trip`](@ref), `nothing` for an answer that did not converge to a stable root |
| `ridge` | the result of [`ridge_residual`](@ref) (codimension the number of free coordinates), `nothing` for an answer that did not converge to a stable root or with [`KrylovSolve`](@ref) |
| `coverage` | the result of [`coverage`](@ref), `nothing` without a reference |
| `flags` | legacy vector of failed flag symbols (below) |
| `checks` | `Vector{PropertyCheck}` (Q63): per-property status (`:verified`, `:violated`, `:unknown`, `:inapplicable`), method, tolerance, evidence, assumptions and reason for `:converged`, `:stable`, `:unique`, `:lowest_energy`, `:conditioning`, `:round_trip`, `:ridge`, `:coverage` |

Prefer [`property_checks`](@ref), [`property_check`](@ref), [`property_status`](@ref),
[`all_verified`](@ref), [`has_violations`](@ref) and [`properties_with_status`](@ref) over the
legacy `flags` / [`trusted`](@ref) interface: an unchecked property (missing `reference`, unset
`round_trip_tol` or `ridge_tol`, `KrylovSolve` without `cond₁`) stays `:unknown`, and multiple
valid roots violate `:unique` only when `require_unique = true`.

Legacy flags: `:not_converged`, `:unstable`, `:other_roots` (more than one stable root was found),
`:not_lowest` (a root found has a query energy below the answer's by more than ``\\sqrt\\epsilon``
relative; only for a relation with an energy), `:ill_conditioned`
(``\\operatorname{cond}_1 J_{FF}\\,\\epsilon \\ge 10^{-2}`` with ``\\epsilon`` of ``J_{FF}``'s element type:
[`implicit_pullback`](@ref) refuses such an answer), `:round_trip` (the reversed query found no
stable point, or moved the clamped coordinates by more than `round_trip_tol`), `:off_ridge` (the
ridge distance is nonfinite, or above `ridge_tol`), `:atypical`
(`coverage` flagged it).
"""
struct QueryReport{S<:ImplicitSolution,R<:AbstractVector,C<:NamedTuple,RT,RR,CV}
    solution::S
    converged::Bool
    stable::Bool
    roots::R
    rank::Int
    conditioning::C
    round_trip::RT
    ridge::RR
    coverage::CV
    flags::Vector{Symbol}
    checks::Vector{PropertyCheck}
end

# 10-argument compatibility constructor for callers constructing a QueryReport directly.
QueryReport(solution::S, converged::Bool, stable::Bool, roots::R, rank::Int, conditioning::C,
            round_trip::RT, ridge::RR, coverage::CV, flags::Vector{Symbol}) where
           {S<:ImplicitSolution,R<:AbstractVector,C<:NamedTuple,RT,RR,CV} =
    QueryReport{S,R,C,RT,RR,CV}(solution, converged, stable, roots, rank, conditioning,
                                round_trip, ridge, coverage, flags, PropertyCheck[])

LenticulumCore.property_checks(r::QueryReport) = r.checks

"""
    trusted(r::QueryReport) -> Bool

Legacy predicate: true when `r.flags` is empty.

**Migration (Q63).** `trusted(r)` conflates unchecked properties with passed checks and treats
`:other_roots` as a failure even on multivalued queries:

- Missing `reference`, unset `round_trip_tol`/`ridge_tol`, or `KrylovSolve` (no `cond₁` or ridge
  check) can leave `r.flags` empty (`trusted(r) == true`, provided no other legacy flag fires)
  even though those properties are `:unknown`.
- Multiple valid roots add `:other_roots` (`trusted(r) == false`) even when uniqueness was not
  required.

Migrate callers to the structured check queries:

- `all_verified(r)` — every applicable property is `:verified` (rejects both `:violated` and
  `:unknown`; allows `:inapplicable`, such as `:unique` when `require_unique = false`). Note that
  `all_verified(r)` cannot be `true` without a `reference`, or under `KrylovSolve` when any
  coordinate is free, or with unset `round_trip_tol`/`ridge_tol` where those checks apply.
- `all_verified(r, (:converged, :stable, :conditioning))` — every requested property is
  `:verified` (a missing or `:unknown` property returns `false`).
- `has_violations(r)` — true if any checked property is `:violated`.
- `property_status(r, prop)`, `property_check(r, prop)`, `properties_with_status(r, :unknown)` —
  inspect individual properties and why any check was `:unknown`, `:violated` or `:inapplicable`.
"""
trusted(r::QueryReport) = isempty(r.flags)

# Validate finite nonnegative tolerances (stripping ForwardDiff duals via stop_gradient).
function _check_nonneg_tol(name::Symbol, val)
    v = Float64(LenticulumCore.stop_gradient(val))
    (isfinite(v) && v >= 0.0) || throw(ArgumentError("$name must be finite and non-negative; got $val"))
    return v
end
function _check_alpha(val)
    v = Float64(LenticulumCore.stop_gradient(val))
    (isfinite(v) && 0.0 < v < 1.0) || throw(ArgumentError("alpha must be finite and in (0, 1); got $val"))
    return v
end

"""
    query_report(m, z₀, ρ, ps, st; solution = nothing, z_init = z₀, nstarts = 16, spread = 1.0,
                 starts = nothing, rng = Xoshiro(0), unique_tol = 1e-3, reference = nothing,
                 alpha = 0.05, round_trip_tol = nothing, ridge_tol = nothing,
                 linsolve = DenseSolve(), require_unique = false, kwargs...)
        -> (QueryReport, st)

Answer the query `(z₀, ρ)` and report what was checked on the answer. The answer is `solution`
when given, otherwise [`implicit_infer`](@ref) from `z_init`. Then:

1. **Other starts.** [`implicit_roots`](@ref) with `nstarts`, `spread`, `starts`, `rng` and
   `unique_tol`: every distinct stable root found, and the answer's place among them. A
   multivalued relation has several; with an energy, they are ordered lowest first. Multiple
   valid roots violate `:unique` only when `require_unique = true`; otherwise `:unique` is
   recorded as `:inapplicable`. Verifying `:unique` or `:lowest_energy` requires at least two
   distinct starting points that converged to stable roots.
2. **Conditioning** at the answer: ``\\operatorname{cond}_1 J_{FF}``, the scaled condition number
   that [`implicit_pullback`](@ref) tests (dense only; `report.md` §3), and the smallest eigenvalue of
   ``\\operatorname{sym}J_{FF}``, the curvature of the flattest direction (by Lanczos with
   [`KrylovSolve`](@ref)). With [`KrylovSolve`](@ref), `:conditioning` is recorded as `:unknown`
   because ``\\operatorname{cond}_1 J_{FF}`` is not estimated, and a positive Lanczos Ritz bound
   leaves `:stable` as `:unknown` when the free dimension exceeds `linsolve.lanczos`.
3. **On the relation.** [`round_trip`](@ref) for a converged, stable answer. Without hard clamps
   (`!any(isinf, ρ)`), `:round_trip` is `:inapplicable`. If the answer did not converge to a
   stable root, `:round_trip` and `:ridge` are `:unknown` (skipped prerequisite). A nonfinite
   reversed distance is `:violated` even without `round_trip_tol`; a finite distance without
   `round_trip_tol` is `:unknown`. With [`DenseSolve`](@ref) also [`ridge_residual`](@ref)
   (codimension the number of free coordinates): `:unknown` under [`KrylovSolve`](@ref) or when
   `ridge_tol === nothing` with a finite distance, `:violated` when nonfinite or above
   `ridge_tol`.
4. **Coverage**, when `reference` (a [`CoverageReference`](@ref)) is given: [`coverage`](@ref)
   of the answer at level `alpha` (must lie in `(0, 1)`). Without `reference`, or when the
   calibration set is too small for the Bonferroni p-value to ever fall below `alpha`,
   `:coverage` stays `:unknown`.

`linsolve` and `kwargs` (`tol`, `maxiters`, `method`, `generators`, …) go to every solve.
`unique_tol`, `round_trip_tol` and `ridge_tol` (when set) must be finite and non-negative.
The cost is about `nstarts + 3` solves and, with `DenseSolve`, one full Jacobian.
"""
function query_report(m::AbstractImplicitRelation, z₀, ρ, ps, st; solution = nothing, z_init = z₀,
                      nstarts::Integer = 16, spread = 1.0, starts = nothing, rng::AbstractRNG = Random.Xoshiro(0),
                      unique_tol = 1e-3, reference = nothing, alpha::Real = 0.05, round_trip_tol = nothing,
                      ridge_tol = nothing, linsolve::AbstractLinearSolve = DenseSolve(),
                      require_unique::Bool = false, kwargs...)
    utol = _check_nonneg_tol(:unique_tol, unique_tol)
    rt_tol = round_trip_tol === nothing ? nothing : _check_nonneg_tol(:round_trip_tol, round_trip_tol)
    rr_tol = ridge_tol === nothing ? nothing : _check_nonneg_tol(:ridge_tol, ridge_tol)
    alpha_val = _check_alpha(alpha)
    collected_starts = starts === nothing ? nothing : collect(starts)

    from_caller = solution !== nothing
    sol, solved_state = from_caller ? (solution, st) : implicit_infer(m, z₀, ρ, ps, st; z_init, linsolve, kwargs...)
    gens = get(kwargs, :generators, ())
    has_generators = !isempty(gens)
    free = .!isinf.(ρ)
    nfree = count(free)
    has_free = nfree > 0
    has_hard = any(isinf, ρ)

    roots, st, n_attempted, n_distinct_starts, n_conv_distinct = _implicit_roots_stats(
        m, z₀, ρ, ps, solved_state; nstarts, spread, starts = collected_starts, rng,
        unique_tol = utol, linsolve, kwargs...)
    rank = _match_root_rank(linsolve, m, sol, roots, z₀, ρ, ps, st, gens, utol)
    cnd, Tj = _conditioning(linsolve, m, sol.z, ρ, ps, st)

    # For a caller-supplied solution, verify both free residual (when `prior_field` is defined)
    # and per-coordinate hard clamps.
    caller_res = if from_caller && has_free && applicable(prior_field, m, sol.z, ps, st)
        r_vec, st = implicit_residual(m, sol.z, z₀, ρ, ps, st)
        Float64(LenticulumCore.stop_gradient(norm(r_vec[free])))
    elseif from_caller && !has_free
        0.0
    else
        nothing
    end
    raw_tol = get(kwargs, :tol, nothing)
    sol_tol = raw_tol === nothing ? default_tolerance(m, z₀, ps) : raw_tol
    tol_val = Float64(LenticulumCore.stop_gradient(sol_tol))
    caller_clamp_ok, caller_clamp_err = if from_caller && has_hard
        _caller_clamp_check(sol.z, z₀, free, tol_val)
    elseif from_caller
        (true, 0.0)
    else
        (true, nothing)
    end

    rt, rr = nothing, nothing
    if sol.converged && sol.stable && all(x -> isfinite(LenticulumCore.stop_gradient(x)), sol.z)
        rt, st = round_trip(m, sol, z₀, ρ, ps, st; linsolve, kwargs...)
        linsolve isa DenseSolve && ((rr, st) = ridge_residual(m, sol, ρ, ps, st))
    end
    cov = reference === nothing ? nothing : coverage(reference, sol; alpha = alpha_val)
    has_energy = _has_energy(m)
    energy_cmp = has_energy ? _energy_comparison(m, sol, roots, z₀, ρ, ps, st) : :none
    lower = energy_cmp === :lower
    near_sing = cnd.scaled !== nothing && _near_singular(cnd.scaled, Tj)

    flags = Symbol[]
    sol.converged || push!(flags, :not_converged)
    sol.stable || push!(flags, :unstable)
    length(roots) > 1 && push!(flags, :other_roots)
    lower && push!(flags, :not_lowest)
    near_sing && push!(flags, :ill_conditioned)
    rt !== nothing && (!isfinite(rt.distance) || (rt_tol !== nothing && !(rt.distance ≤ rt_tol))) &&
        push!(flags, :round_trip)
    rr !== nothing && (!isfinite(rr.distance) || (rr_tol !== nothing && !(rr.distance ≤ rr_tol))) &&
        push!(flags, :off_ridge)
    cov !== nothing && cov.flagged && push!(flags, :atypical)

    sol_maxiters = Int(get(kwargs, :maxiters, 200))
    ncal = reference === nothing ? 0 : length(reference.distance)
    n_cov_scores = reference === nothing ? 0 : (reference.energy === nothing ? 2 : 3)
    checks = _query_checks(sol, roots, rank, cnd, Tj, near_sing, rt, rr, cov,
                           has_energy, energy_cmp, has_free, nfree, has_hard, from_caller,
                           caller_res, caller_clamp_ok, caller_clamp_err, has_generators, linsolve,
                           sol_tol, sol_maxiters,
                           n_attempted, n_distinct_starts, n_conv_distinct, utol,
                           rt_tol, rr_tol, alpha_val, ncal, n_cov_scores, require_unique)
    return (QueryReport(sol, sol.converged, sol.stable, roots, rank, cnd, rt, rr, cov, flags, checks), st)
end

function _caller_clamp_check(sol_z, z₀, free, tol_val::Float64)
    isfinite(tol_val) || return (false, NaN)
    worst = 0.0
    for i in eachindex(free)
        free[i] && continue
        zi = Float64(LenticulumCore.stop_gradient(sol_z[i]))
        z0i = Float64(LenticulumCore.stop_gradient(z₀[i]))
        (isfinite(zi) && isfinite(z0i)) || return (false, NaN)
        err = abs(zi - z0i)
        err > tol_val * (1.0 + abs(z0i)) && return (false, err)
        err > worst && (worst = err)
    end
    return (true, worst)
end

function _match_root_rank(linsolve, m, sol, roots, z₀, ρ, ps, st, gens, utol)
    isempty(roots) && return 0
    # the roots meet the clamps; a solution of the caller's may not
    all(j -> !isinf(ρ[j]) || abs(z₀[j] - sol.z[j]) ≤ utol * (1 + abs(z₀[j])), eachindex(ρ)) || return 0
    T = promote_type(eltype(first(roots).z), eltype(sol.z))       # a solution of the caller's may have another type
    return _known_answer(linsolve, m, roots, Vector{T}(sol.z), z₀, ρ, ps, st, gens, utol)
end

# Barrier building the eight per-property checks for QueryReport so `query_report` keeps its
# JET inference budget while recording concrete PropertyCheck metadata for every property.
function _query_checks(sol::ImplicitSolution, roots, rank::Int, cnd, ::Type{Tj}, near_sing::Bool,
                       rt, rr, cov, has_energy::Bool, energy_cmp::Symbol, has_free::Bool,
                       nfree::Int, has_hard::Bool, from_caller::Bool, caller_res,
                       caller_clamp_ok::Bool, caller_clamp_err,
                       has_generators::Bool, linsolve::AbstractLinearSolve, sol_tol,
                       sol_maxiters::Int, n_attempted::Int, n_distinct_starts::Int,
                       n_conv_distinct::Int, utol::Float64, rt_tol, rr_tol, alpha_val::Float64,
                       ncal::Int, n_cov_scores::Int, require_unique::Bool) where {Tj}
    is_dense = linsolve isa DenseSolve
    z_eps_sqrt = sqrt(eps(float(eltype(sol.z))))
    nroots = length(roots)
    has_other_root = nroots > 1 || (sol.converged && sol.stable && nroots >= 1 && rank == 0)
    tol_val = Float64(LenticulumCore.stop_gradient(sol_tol))
    sol_res = Float64(LenticulumCore.stop_gradient(sol.residual))
    sol_z_finite = all(x -> isfinite(LenticulumCore.stop_gradient(x)), sol.z)
    sol_z_norm = sol_z_finite ? Float64(LenticulumCore.stop_gradient(norm(sol.z))) : NaN
    lmin = Float64(LenticulumCore.stop_gradient(cnd.lambda_min))

    clamp_ok = !from_caller || (caller_clamp_ok && caller_clamp_err !== nothing &&
        isfinite(caller_clamp_err) && sol_z_finite && isfinite(tol_val))

    # 1. :converged
    c_conv = if !from_caller
        if !sol.converged
            PropertyCheck(:converged, :violated;
                method = :implicit_infer, tolerance = tol_val, evidence = :solver_residual,
                assumptions = "relative residual stopping rule of implicit_infer (maxiters = $sol_maxiters)",
                reason = "did not converge (residual = $sol_res, iters = $(sol.iters))")
        elseif !isfinite(sol_res) || !sol_z_finite
            PropertyCheck(:converged, :unknown;
                method = :implicit_infer, tolerance = tol_val, evidence = :solver_residual,
                assumptions = "relative residual stopping rule of implicit_infer (maxiters = $sol_maxiters)",
                reason = "solver reported converged with nonfinite residual or state (residual = $sol_res)")
        else
            PropertyCheck(:converged, :verified;
                method = :implicit_infer, tolerance = tol_val, evidence = :solver_residual,
                assumptions = "relative residual stopping rule of implicit_infer (maxiters = $sol_maxiters)",
                reason = "converged in $(sol.iters) iterations (residual = $sol_res)")
        end
    else
        # Caller-supplied solution: check evaluated residual and hard-clamp consistency against tol_val.
        if !sol.converged
            PropertyCheck(:converged, :violated;
                method = :provided_solution, tolerance = tol_val, evidence = :caller_solution,
                assumptions = "caller-supplied ImplicitSolution checked against residual and hard-clamp bound $tol_val * (1 + ||z||)",
                reason = "caller-supplied solution is marked not converged (residual = $sol_res, evaluated = $caller_res, clamp_err = $caller_clamp_err)")
        elseif caller_res === nothing
            PropertyCheck(:converged, :unknown;
                method = :provided_solution, tolerance = tol_val, evidence = :caller_solution,
                assumptions = "caller-supplied ImplicitSolution cannot be re-evaluated without a prior_field method",
                reason = "relation has no prior_field method; caller-supplied convergence is unknown")
        elseif !isfinite(sol_res) || !isfinite(caller_res) ||
               caller_clamp_err === nothing || !isfinite(caller_clamp_err) || !sol_z_finite || !isfinite(tol_val)
            PropertyCheck(:converged, :unknown;
                method = :residual_check, tolerance = tol_val, evidence = :solver_residual,
                assumptions = "caller-supplied ImplicitSolution requires finite state, clamps and residual",
                reason = "nonfinite residual, clamp error or state on caller-supplied solution (reported = $sol_res, evaluated = $caller_res, clamp_err = $caller_clamp_err)")
        elseif !clamp_ok
            PropertyCheck(:converged, :violated;
                method = :residual_check, tolerance = tol_val, evidence = :solver_residual,
                assumptions = "caller-supplied ImplicitSolution must satisfy each hard-clamped coordinate within tol * (1 + |z₀_i|)",
                reason = "caller-supplied solution violates a hard clamp (coordinate error = $caller_clamp_err)")
        elseif caller_res ≤ tol_val * (1.0 + sol_z_norm)
            PropertyCheck(:converged, :verified;
                method = :residual_check, tolerance = tol_val, evidence = :solver_residual,
                assumptions = "caller-supplied ImplicitSolution verified by evaluating implicit_residual and hard clamps against tol * (1 + ||z||)",
                reason = "evaluated free residual $caller_res and hard-clamp error $caller_clamp_err <= $(tol_val * (1.0 + sol_z_norm))")
        else
            PropertyCheck(:converged, :violated;
                method = :residual_check, tolerance = tol_val, evidence = :solver_residual,
                assumptions = "caller-supplied ImplicitSolution verified by evaluating implicit_residual and hard clamps against tol * (1 + ||z||)",
                reason = "caller-supplied solution claimed converged, but evaluated free residual $caller_res > $(tol_val * (1.0 + sol_z_norm))")
        end
    end

    # 2. :stable
    c_stab = if !has_free
        PropertyCheck(:stable, (sol.stable && clamp_ok) ? :verified : (!sol.stable ? :violated : :unknown);
            method = :all_clamped, tolerance = nothing, evidence = :query_clamp,
            assumptions = "no free coordinates; answer must respect hard clamps",
            reason = !sol.stable ? "solution marked unstable despite having no free coordinates" :
                (!clamp_ok ? "caller-supplied solution violates hard clamps; stability of the clamped solution is unknown" :
                 "all coordinates are hard-clamped; trivially stable"))
    elseif has_generators
        PropertyCheck(:stable, sol.stable ? (from_caller ? :unknown : :verified) : :violated;
            method = from_caller ? :provided_solution : :across_orbit_curvature,
            tolerance = from_caller ? nothing : 0.0,
            evidence = from_caller ? :caller_solution : :jacobian_spectrum,
            assumptions = "symmetry generators provided: stability tests curvature across the orbit, not along orbit tangents",
            reason = !sol.stable ? "across-orbit Jacobian is not positive definite" :
                (from_caller ? "caller-supplied stability across symmetry orbit was not re-evaluated" :
                 "across-orbit symmetric Jacobian is positive definite"))
    elseif !sol.stable
        PropertyCheck(:stable, :violated;
            method = is_dense ? :dense_sym_eigen : :lanczos_sym_jacobian,
            tolerance = 0.0, evidence = :jacobian_spectrum,
            assumptions = is_dense ?
                "local stability from positive definiteness of sym(J_FF) at returned iterate" :
                "local stability from Lanczos estimate of λ_min(sym(J_FF)) at returned iterate",
            reason = "returned iterate is not locally stable (λ_min = $lmin)")
    elseif !isfinite(lmin)
        PropertyCheck(:stable, :unknown;
            method = is_dense ? :dense_sym_eigen : :lanczos_sym_jacobian,
            tolerance = 0.0, evidence = :jacobian_spectrum,
            assumptions = "local stability requires a finite λ_min(sym(J_FF))",
            reason = "λ_min(sym(J_FF)) is nonfinite ($lmin); stability cannot be verified")
    elseif lmin ≤ 0.0
        PropertyCheck(:stable, :violated;
            method = is_dense ? :dense_sym_eigen : :lanczos_sym_jacobian,
            tolerance = 0.0, evidence = :jacobian_spectrum,
            assumptions = "computed λ_min(sym(J_FF)) must be strictly positive",
            reason = "computed λ_min(sym(J_FF)) = $lmin <= 0 contradicts stability")
    elseif !is_dense && nfree > linsolve.lanczos
        PropertyCheck(:stable, :unknown;
            method = :lanczos_sym_jacobian, tolerance = 0.0, evidence = :jacobian_spectrum,
            assumptions = "Lanczos Ritz value is an upper bound on λ_min(sym(J_FF)); requires lanczos >= nfree to certify positivity",
            reason = "Lanczos upper bound λ_min = $lmin > 0 used $(linsolve.lanczos) steps in $nfree free dimensions; cannot certify positive definiteness")
    else
        PropertyCheck(:stable, :verified;
            method = is_dense ? :dense_sym_eigen : :lanczos_sym_jacobian,
            tolerance = 0.0, evidence = :jacobian_spectrum,
            assumptions = is_dense ?
                "local stability from positive definiteness of sym(J_FF) at returned iterate" :
                "local stability from full-dimension Lanczos λ_min(sym(J_FF)) ($(linsolve.lanczos) >= $nfree)",
            reason = "symmetric free-coordinate Jacobian is positive definite (λ_min = $lmin)")
    end

    # 3. :unique
    c_uniq = if !require_unique
        PropertyCheck(:unique, :inapplicable;
            method = n_distinct_starts >= 2 ? :multistart_roots : :none,
            tolerance = n_distinct_starts >= 2 ? utol : nothing,
            evidence = n_distinct_starts >= 2 ? :multistart_search : :none,
            assumptions = "uniqueness is not required by this query (require_unique = false)",
            reason = has_other_root ?
                "found $nroots stable root(s) (rank = $rank), but uniqueness was not required" :
                "uniqueness was not required by this query")
    elseif !has_free
        PropertyCheck(:unique, clamp_ok ? :verified : :violated;
            method = :all_clamped, tolerance = nothing, evidence = :query_clamp,
            assumptions = "no free coordinates; answer must match hard-clamped coordinates",
            reason = clamp_ok ? "all coordinates are hard-clamped; answer is uniquely determined" :
                "caller-supplied solution does not match the unique hard-clamped point")
    elseif has_other_root
        PropertyCheck(:unique, :violated;
            method = :multistart_roots, tolerance = utol, evidence = :multistart_search,
            assumptions = has_generators ?
                "distinct stable orbits separated beyond relative unique_tol = $utol" :
                "distinct stable roots separated beyond relative unique_tol = $utol",
            reason = has_generators ?
                "multiple distinct stable orbits found (orbits = $nroots, rank = $rank); caller requires uniqueness" :
                "multiple distinct stable roots found (roots = $nroots, rank = $rank); caller requires uniqueness")
    elseif has_generators
        PropertyCheck(:unique, :unknown;
            method = :multistart_roots, tolerance = utol, evidence = :multistart_search,
            assumptions = "continuous symmetry generators define orbits of equivalent solutions, not isolated unique points",
            reason = "symmetry generators present ($nroots orbit(s) found across $n_conv_distinct/$n_distinct_starts converged distinct starts); pointwise uniqueness is unknown")
    elseif n_distinct_starts < 2 || n_conv_distinct < 2
        PropertyCheck(:unique, :unknown;
            method = n_distinct_starts >= 2 ? :multistart_roots : :none,
            tolerance = n_distinct_starts >= 2 ? utol : nothing,
            evidence = n_distinct_starts >= 2 ? :multistart_search : :none,
            assumptions = "multistart uniqueness check requires at least 2 distinct starts that converge to stable roots",
            reason = "insufficient distinct exploration ($n_conv_distinct converged of $n_distinct_starts distinct / $n_attempted attempted starts); uniqueness is unknown")
    elseif !(sol.converged && sol.stable) || rank == 0
        PropertyCheck(:unique, :unknown;
            method = :multistart_roots, tolerance = utol, evidence = :multistart_search,
            assumptions = "answer must be a converged stable root matched in multistart search",
            reason = "returned solution is not a converged stable root matched by multistart search; uniqueness is unknown")
    else
        PropertyCheck(:unique, :verified;
            method = :multistart_roots, tolerance = utol, evidence = :multistart_search,
            assumptions = "empirical multistart search ($n_conv_distinct/$n_distinct_starts distinct starts converged, $n_attempted attempted, unique_tol = $utol); absence of another found root does not prove global uniqueness",
            reason = "no other distinct stable root found ($n_conv_distinct/$n_distinct_starts distinct starts converged)")
    end

    # 4. :lowest_energy
    c_low = if !has_energy
        PropertyCheck(:lowest_energy, :inapplicable;
            method = :none, tolerance = nothing, evidence = :none,
            assumptions = "requires a relation with a query energy",
            reason = "relation has no energy function")
    elseif !has_free
        PropertyCheck(:lowest_energy, :inapplicable;
            method = :all_clamped, tolerance = nothing, evidence = :query_clamp,
            assumptions = "no free coordinates to compare",
            reason = "all coordinates are hard-clamped")
    elseif energy_cmp === :nonfinite
        PropertyCheck(:lowest_energy, :unknown;
            method = :multistart_energy, tolerance = z_eps_sqrt, evidence = :query_energy,
            assumptions = "query energy comparison requires finite energies at the answer and compared roots",
            reason = "query energy was nonfinite at the answer or a compared root; lowest_energy is unknown")
    elseif energy_cmp === :lower
        PropertyCheck(:lowest_energy, :violated;
            method = :multistart_energy, tolerance = z_eps_sqrt, evidence = :query_energy,
            assumptions = "relative energy margin √ε across stable roots found by multistart search ($n_conv_distinct/$n_distinct_starts distinct starts converged)",
            reason = "a stable root found by multistart search has strictly lower query energy than the answer")
    elseif !(sol.converged && sol.stable)
        PropertyCheck(:lowest_energy, :unknown;
            method = :multistart_energy, tolerance = z_eps_sqrt, evidence = :query_energy,
            assumptions = "lowest_energy requires the returned answer to be a converged stable root",
            reason = "returned solution is not a converged stable root; lowest_energy cannot be verified")
    elseif nroots == 0 || n_distinct_starts < 2 || n_conv_distinct < 2
        PropertyCheck(:lowest_energy, :unknown;
            method = :none, tolerance = nothing, evidence = :none,
            assumptions = "comparing query energy requires at least 2 distinct starts that converge to stable roots",
            reason = nroots == 0 ?
                "no stable roots found to compare energies against" :
                "insufficient distinct exploration ($n_conv_distinct converged of $n_distinct_starts distinct / $n_attempted attempted starts); lowest_energy is unknown")
    else
        PropertyCheck(:lowest_energy, :verified;
            method = :multistart_energy, tolerance = z_eps_sqrt, evidence = :query_energy,
            assumptions = "compared only against stable roots found by multistart search ($n_conv_distinct/$n_distinct_starts distinct starts converged, $n_attempted attempted) with relative margin √ε; does not certify global minimum",
            reason = "no stable root found across $n_conv_distinct/$n_distinct_starts converged distinct starts has lower query energy than the answer")
    end

    # 5. :conditioning
    c_cond = if !has_free
        PropertyCheck(:conditioning, :inapplicable;
            method = :all_clamped, tolerance = nothing, evidence = :query_clamp,
            assumptions = "no free coordinates; J_FF is empty",
            reason = "all coordinates are hard-clamped; no free-coordinate Jacobian to condition")
    elseif has_generators
        PropertyCheck(:conditioning, :unknown;
            method = :none, tolerance = nothing, evidence = :none,
            assumptions = "dense cond₁(J_FF) inspects the full free Jacobian, which is singular along symmetry generators",
            reason = "across-orbit conditioning is not computed when symmetry generators are given; unchecked")
    elseif cnd.cond === nothing
        PropertyCheck(:conditioning, :unknown;
            method = :none, tolerance = nothing, evidence = :none,
            assumptions = "KrylovSolve computes λ_min by Lanczos only and does not estimate cond₁(J_FF)",
            reason = "no condition number estimate available under KrylovSolve; conditioning is unchecked")
    elseif isnan(cnd.cond)
        PropertyCheck(:conditioning, :unknown;
            method = :scaled_cond1_dense_jacobian, tolerance = 1e-2, evidence = :dense_jacobian,
            assumptions = "dense 1-norm condition test requires finite free Jacobian entries",
            reason = "free Jacobian contains NaN; conditioning cannot be evaluated")
    elseif near_sing
        PropertyCheck(:conditioning, :violated;
            method = :scaled_cond1_dense_jacobian, tolerance = 1e-2, evidence = :dense_jacobian,
            assumptions = "dense 1-norm condition number of J_FF, scaled by the size of its terms, times eps($Tj) < 1e-2, matching implicit_pullback",
            reason = "ill-conditioned free Jacobian: scaled condition number $(cnd.scaled), times eps($Tj) = $(cnd.scaled * eps(Tj)) >= 1e-2")
    else
        PropertyCheck(:conditioning, :verified;
            method = :scaled_cond1_dense_jacobian, tolerance = 1e-2, evidence = :dense_jacobian,
            assumptions = "dense 1-norm condition number of J_FF, scaled by the size of its terms, times eps($Tj) < 1e-2, matching implicit_pullback",
            reason = "well-conditioned free Jacobian: scaled condition number $(cnd.scaled), times eps($Tj) = $(cnd.scaled * eps(Tj)) < 1e-2")
    end

    # 6. :round_trip
    c_rt = if !has_hard
        PropertyCheck(:round_trip, :inapplicable;
            method = :none, tolerance = rt_tol, evidence = :query_clamp,
            assumptions = "round_trip reverses hard-clamped coordinates",
            reason = "query has no hard-clamped coordinates; round_trip does not apply")
    elseif !(sol.converged && sol.stable) || rt === nothing
        PropertyCheck(:round_trip, :unknown;
            method = :none, tolerance = rt_tol, evidence = :none,
            assumptions = "round_trip runs only on a finite converged stable root",
            reason = "skipped because the solution is not a finite converged stable root; round_trip is unchecked")
    elseif !isfinite(rt.distance)
        PropertyCheck(:round_trip, :violated;
            method = :round_trip, tolerance = rt_tol, evidence = :reversed_query,
            assumptions = "reversed query from the answer must converge to a stable root",
            reason = "reversed query found no stable point (distance = $(rt.distance))")
    elseif rt_tol === nothing
        PropertyCheck(:round_trip, :unknown;
            method = :round_trip, tolerance = nothing, evidence = :reversed_query,
            assumptions = "finite round-trip distance in data units requires a caller-supplied round_trip_tol",
            reason = "round-trip distance $(rt.distance) is finite, but round_trip_tol was not set")
    elseif rt.distance ≤ rt_tol
        PropertyCheck(:round_trip, :verified;
            method = :round_trip, tolerance = rt_tol, evidence = :reversed_query,
            assumptions = "reversed local solve within caller tolerance round_trip_tol; may false-fail where relation is parallel to clamped coordinates",
            reason = "round-trip distance $(rt.distance) <= round_trip_tol ($rt_tol)")
    else
        PropertyCheck(:round_trip, :violated;
            method = :round_trip, tolerance = rt_tol, evidence = :reversed_query,
            assumptions = "reversed local solve within caller tolerance round_trip_tol; may false-fail where relation is parallel to clamped coordinates",
            reason = "round-trip distance $(rt.distance) > round_trip_tol ($rt_tol)")
    end

    # 7. :ridge
    c_ridge = if !has_free
        PropertyCheck(:ridge, :inapplicable;
            method = :none, tolerance = rr_tol, evidence = :query_clamp,
            assumptions = "ridge_residual requires at least one free coordinate (codim > 0)",
            reason = "all coordinates are hard-clamped (codim = 0); ridge check does not apply")
    elseif has_generators
        PropertyCheck(:ridge, :unknown;
            method = :none, tolerance = rr_tol, evidence = :none,
            assumptions = "ridge_residual uses full-space normal codimension and does not project out symmetry generators",
            reason = "ridge residual is unchecked when symmetry generators are given")
    elseif !(sol.converged && sol.stable) || !sol_z_finite
        PropertyCheck(:ridge, :unknown;
            method = :none, tolerance = rr_tol, evidence = :none,
            assumptions = "ridge_residual runs only on a finite converged stable root",
            reason = "skipped because the solution is not a finite converged stable root; ridge is unchecked")
    elseif rr === nothing
        PropertyCheck(:ridge, :unknown;
            method = :none, tolerance = rr_tol, evidence = :none,
            assumptions = "ridge_residual requires DenseSolve to form the full Jacobian",
            reason = "ridge residual is not computed under KrylovSolve; unchecked")
    elseif !isfinite(rr.distance)
        PropertyCheck(:ridge, :violated;
            method = :ridge_residual, tolerance = rr_tol, evidence = :full_jacobian,
            assumptions = "first-order ridge check requires positive normal curvature",
            reason = "ridge distance is nonfinite ($(rr.distance)); normal curvature is not positive")
    elseif rr_tol === nothing
        PropertyCheck(:ridge, :unknown;
            method = :ridge_residual, tolerance = nothing, evidence = :full_jacobian,
            assumptions = "finite ridge distance in data units requires a caller-supplied ridge_tol",
            reason = "ridge distance $(rr.distance) is finite, but ridge_tol was not set")
    elseif rr.distance ≤ rr_tol
        PropertyCheck(:ridge, :verified;
            method = :ridge_residual, tolerance = rr_tol, evidence = :full_jacobian,
            assumptions = "first-order local ridge distance within caller tolerance ridge_tol",
            reason = "ridge distance $(rr.distance) <= ridge_tol ($rr_tol)")
    else
        PropertyCheck(:ridge, :violated;
            method = :ridge_residual, tolerance = rr_tol, evidence = :full_jacobian,
            assumptions = "first-order local ridge distance within caller tolerance ridge_tol",
            reason = "ridge distance $(rr.distance) > ridge_tol ($rr_tol)")
    end

    # 8. :coverage
    min_cov_p = ncal > 0 ? min(1.0, n_cov_scores / (1.0 + ncal)) : 1.0
    c_cov = if cov === nothing
        PropertyCheck(:coverage, :unknown;
            method = :none, tolerance = nothing, evidence = :none,
            assumptions = "conformal coverage requires a CoverageReference built from in-distribution data",
            reason = "no CoverageReference supplied; coverage is unchecked")
    elseif cov.flagged
        PropertyCheck(:coverage, :violated;
            method = :conformal_coverage, tolerance = alpha_val, evidence = :coverage_reference,
            assumptions = "empirical conformal p-value against $ncal calibration points ($n_cov_scores scores, Bonferroni) at level alpha = $alpha_val",
            reason = "coverage flagged answer as atypical (p = $(cov.p), alpha = $alpha_val)")
    elseif !isfinite(cov.p)
        PropertyCheck(:coverage, :unknown;
            method = :conformal_coverage, tolerance = alpha_val, evidence = :coverage_reference,
            assumptions = "empirical conformal p-value must be finite",
            reason = "coverage p-value is nonfinite ($(cov.p)); coverage cannot be verified")
    elseif min_cov_p ≥ alpha_val
        PropertyCheck(:coverage, :unknown;
            method = :conformal_coverage, tolerance = alpha_val, evidence = :coverage_reference,
            assumptions = "Bonferroni conformal test requires n_scores / (1 + ncal) < alpha to have power to reject",
            reason = "conformal test cannot reject at alpha = $alpha_val with $ncal calibration points and $n_cov_scores scores (minimum possible p = $min_cov_p >= alpha)")
    else
        PropertyCheck(:coverage, :verified;
            method = :conformal_coverage, tolerance = alpha_val, evidence = :coverage_reference,
            assumptions = "empirical conformal p-value against $ncal calibration points ($n_cov_scores scores, Bonferroni, min p = $min_cov_p < alpha) at level alpha = $alpha_val",
            reason = "coverage p-value $(cov.p) >= alpha ($alpha_val)")
    end

    return PropertyCheck[c_conv, c_stab, c_uniq, c_low, c_cond, c_rt, c_ridge, c_cov]
end

# An estimate of how far rounding errors are magnified by a solve with J = P + Diagonal(ρ²), the condition number of the pullback's test (Q69). ρ² is known to its own relative precision, and P
# only to that of its norm. In units of eps(T), T the type of J, the entry J_ij carries an error of the size √(dᵢ dⱼ) or less, with d = ρ² + ‖P‖₁. In coordinates scaled by √d all these errors have
# the size 1, and the number is ‖(J_ij / √(dᵢ dⱼ))⁻¹‖₁. It is no bound: that would need the sum of the errors over the entries, and the growth in the LU factorisation.
# A spread of the precisions alone leaves it small, unlike cond₁ J. Where ρ² and P cancel, as at a fold, it is large, also for a single coordinate.
# `_term_scales` gives √d. An entry of ρ² in a coarser type than J has the larger error of that type. `floor` is the size of a term that was added to J in all coordinates (`_lift`).
function _term_scales(::Type{T}, P, ρ², floor = 0) where {T}
    size_P = T(LinearAlgebra.opnorm(P, 1)) + T(floor)
    d = T[T(x) * max(one(T), T(eps(float(typeof(x))) / eps(T))) + size_P for x in ρ²]
    return map(x -> iszero(x) ? one(T) : sqrt(x), d)
end
_scaled(J, s) = J ./ (s .* s')                     # not J ./ s ./ s', where the first division can underflow
function _scaled_condition(J, s)
    F = LinearAlgebra.lu(_scaled(J, s); check = false)
    LinearAlgebra.issuccess(F) || return oftype(float(one(eltype(J))), Inf)
    return LinearAlgebra.opnorm(inv(F), 1)
end

# the pullback's test: a condition number so large that a solve with J_FF loses all accuracy
_near_singular(κ, T) = !(isfinite(κ) && κ * eps(T) < 1e-2)

# Three-way energy comparison: `:lower` if some root has strictly lower query energy by > √ε
# relative, `:nonfinite` if the answer's energy or any root's energy is nonfinite, `:not_lower`
# otherwise. Keeps NaN energies from being silently treated as verified (LP-128).
function _energy_comparison(m, sol, roots, z₀, ρ, ps, st)
    isempty(roots) && return :not_lower
    E = _query_energy(m, sol.z, z₀, ρ, ps, st)
    isfinite(E) || return :nonfinite
    Emin = Inf
    for r in roots
        Er = _query_energy(m, r.z, z₀, ρ, ps, st)
        isfinite(Er) || return :nonfinite
        Er < Emin && (Emin = Er)
    end
    return Emin < E - sqrt(eps(float(eltype(sol.z)))) * (1 + abs(E)) ? :lower : :not_lower
end
_lower_root(m, sol, roots, z₀, ρ, ps, st) = _energy_comparison(m, sol, roots, z₀, ρ, ps, st) === :lower

function _conditioning(::DenseSolve, m, z, ρ, ps, st)
    free = .!isinf.(ρ)
    any(free) || return ((cond = 1.0, scaled = 1.0, lambda_min = Inf), Float64)
    P, D = Matrix(prior_jacobian(m, z, ps, st; coords = free)), Vector(ρ[free] .^ 2)
    Jh = P .+ Diagonal(D)
    all(isfinite, Jh) || return ((cond = float(eltype(Jh))(NaN), scaled = float(eltype(Jh))(NaN), lambda_min = float(eltype(Jh))(NaN)), eltype(Jh))
    # the element type of J_FF is the arithmetic the pullback's test uses (LP-031 F1)
    return ((cond = float(LinearAlgebra.cond(Jh, 1)), scaled = float(_scaled_condition(float(Jh), _term_scales(float(eltype(Jh)), float(P), D))), lambda_min = float(LinearAlgebra.eigmin(Symmetric((Jh .+ Jh') ./ 2)))),
            eltype(Jh))
end

function _conditioning(ls::KrylovSolve, m, z, ρ, ps, st)
    op = _free_operators(m, z, ρ, ps, st)
    return ((cond = nothing, scaled = nothing, lambda_min = float(_lambda_min(op.S, op.n, ls, op.T))), Float64)
end

function Base.show(io::IO, ::MIME"text/plain", r::QueryReport)
    println(io, "QueryReport: ", trusted(r) ? "no flags" : join(r.flags, ", "))
    println(io, "  converged = ", r.converged, ", stable = ", r.stable, ", residual = ", r.solution.residual,
            ", iters = ", r.solution.iters)
    println(io, "  roots from other starts: ", length(r.roots), ", the answer's rank: ", r.rank)
    println(io, "  cond₁ J_FF = ", r.conditioning.cond, ", scaled = ", r.conditioning.scaled, ", λ_min(sym J_FF) = ", r.conditioning.lambda_min)
    r.round_trip === nothing || println(io, "  round trip distance = ", r.round_trip.distance)
    r.ridge === nothing || println(io, "  ridge distance = ", r.ridge.distance, ", gap = ", r.ridge.gap)
    r.coverage === nothing || println(io, "  coverage p = ", r.coverage.p, r.coverage.flagged ? " (flagged)" : "")
    if !isempty(r.checks)
        print(io, "  checks:")
        for c in r.checks
            println(io)
            _show_check_line(io, c; indent = "    ")
        end
    end
end
