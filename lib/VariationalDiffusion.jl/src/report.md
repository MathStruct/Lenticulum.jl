#implementation

> Every query returns a root, and the root alone does not say what was checked on it.
> `query_report` answers the query, runs the package's diagnostics and records each property in
> `checks::Vector{PropertyCheck}` as `:verified`, `:violated`, `:unknown` or `:inapplicable`,
> together with its method, tolerance, evidence source, assumptions and reason. Features P11 and
> Q63.

> Sources: code: `lib/LenticulumCore.jl/src/checks.jl`, `report.jl`, `answers.jl` (`implicit_roots`, `round_trip`, `ridge_residual`), `coverage.jl`, `implicit.jl` (`_adjoint_solve`'s singularity test), `krylov.jl` (`_lambda_min`); tests: `test/runtests.jl` ("query report: what an answer can be trusted for (P11)"), `test/q63_report_checks.jl`
>
> Theory: [[Open Problems in Implicit Diffusion Learning]] (T1, T4, T5) · [[LP-127 Production readiness and compositional learning]] #4 · [[implicit]] §5 · [[coverage]] · [calibration](https://github.com/MathStruct/Lenticulum.jl/blob/master/lib/VariationalDiffusion.jl/examples/calibration.md) "Remedies"

## 1. What it reports

Every `QueryReport` records eight `PropertyCheck`s in `r.checks` (read via `property_checks`,
`property_check`, `property_status`, `all_verified`, `has_violations`, `properties_with_status`)
and retains the legacy `r.flags` vector:

| property | legacy flag | verified | violated | unknown | inapplicable |
|---|---|---|---|---|---|
| `:converged` | `:not_converged` | `sol.converged` with finite state/residual (and for a caller `solution`, evaluated free residual `<= tol * (1 + ||z||)`) | `!sol.converged`, or caller `solution` fails residual bound | nonfinite state/residual | — |
| `:stable` | `:unstable` | `sol.stable` and `λ_min(sym J_FF) > 0` (dense, or `KrylovSolve` with `nfree <= lanczos`, or solver across-orbit check with `generators`) | `!sol.stable`, or computed `λ_min <= 0` | nonfinite `λ_min`, `KrylovSolve` with `nfree > lanczos`, or caller `solution` with `generators` | — |
| `:unique` | `:other_roots` | `require_unique` and all clamped, or single root found with ≥ 2 distinct converged starts (no `generators`) | `require_unique` and multiple distinct stable roots/orbits found | `require_unique` with < 2 distinct converged starts, `generators` with ≤ 1 orbit, or unmatched/unconverged answer | `!require_unique` (default) |
| `:lowest_energy` | `:not_lowest` | energy present, free coords, converged stable answer, finite energies, ≥ 2 distinct converged starts, no lower root | another found root has lower query energy by > √ε relative | nonfinite energy, non-root answer, no roots or < 2 distinct converged starts | no energy, or no free coords |
| `:conditioning` | `:ill_conditioned` | dense scaled condition number (§3) `* eps(T) < 1e-2` (no `generators`) | the same `>= 1e-2` or nonfinite | `KrylovSolve` (no `cond₁` estimate) or `generators` given | no free coords |
| `:round_trip` | `:round_trip` | finite distance `<= round_trip_tol` | nonfinite distance, or `> round_trip_tol` | solve not converged/stable, or finite distance with `round_trip_tol === nothing` | no hard clamps |
| `:ridge` | `:off_ridge` | dense finite distance `<= ridge_tol` (no `generators`) | nonfinite distance, or `> ridge_tol` | solve not converged/stable, `KrylovSolve`, `generators` given, or finite distance with `ridge_tol === nothing` | no free coords |
| `:coverage` | `:atypical` | `reference` given, `!cov.flagged`, finite `p`, and `n_scores / (1 + ncal) < alpha` | `reference` given and `cov.flagged` | `reference === nothing`, nonfinite `p`, or calibration set too small to reject at `alpha` | — |

## 2. Migrating from `trusted`

`trusted(r)` (`isempty(r.flags)`) is preserved as a legacy predicate for backwards compatibility,
but has two structural blind spots identified in [[LP-127 Production readiness and compositional learning]] #4:

1. **Unchecked properties could look passed.** Without `reference`, `round_trip_tol` or
   `ridge_tol`, or under `KrylovSolve` (no `cond₁` or ridge check), `r.flags` can stay empty and
   `trusted(r)` return `true` (provided no other legacy flag fires). Under Q63, those properties
   are `:unknown` and `all_verified(r)` returns `false`. Note that `all_verified(r)` cannot be
   `true` without a `reference`, or under `KrylovSolve` while any coordinate is free, or with
   unset `round_trip_tol`/`ridge_tol` where those checks apply.
2. **Multiple valid roots looked like a failure.** A multivalued relation (such as the ring)
   pushed `:other_roots` into `r.flags`, making `trusted(r)` return `false` even when every branch
   is valid. Under Q63, `:unique` is `:inapplicable` unless the caller passes
   `require_unique = true`.

| old idiom | Q63 replacement |
|---|---|
| `trusted(r)` (strict, no unchecked gaps) | `all_verified(r)` |
| `trusted(r)` for a chosen subset of checks | `all_verified(r, (:converged, :stable, :conditioning))` |
| checking whether any check failed | `has_violations(r)` / `properties_with_status(r, :violated)` |
| finding what was left unchecked | `properties_with_status(r, :unknown)` |
| inspecting one property and its evidence/assumptions | `property_status(r, prop)` / `property_check(r, prop)` |
| requiring a unique root | `query_report(...; require_unique = true)` then `property_status(r, :unique)` or `all_verified(r)` |

## 3. Design decisions

1. **One record, explicit assumptions.** Every check records `method`, `tolerance`, `evidence`,
   `assumptions` and `reason`. Finite multistart searches (`:unique`, `:lowest_energy`) track
   distinct converged starts (so duplicate starts, `spread = 0`, or non-converging attempts stay
   `:unknown`) and record in `assumptions` that finite multistart does not prove global
   uniqueness or global optimality.
2. **The singularity test is the pullback's.** `:conditioning` uses `_near_singular`, shared with
   `implicit_pullback`, so `:conditioning => :verified` means the dense pullback does not refuse
   the answer on conditioning. The number is not $\operatorname{cond}_1 J_{FF}$, which a spread of
   the precisions alone makes large (Q69): one Gaussian with $\rho^2=(10^6, 0.49)$ was refused in
   `Float32`. For $J_{FF}=P+\operatorname{diag}\rho^2$ with the relation's Jacobian $P$ it is
   $$\kappa=\bigl\lVert\bigl(J_{ij}/\sqrt{d_i d_j}\bigr)^{-1}\bigr\rVert_1,\qquad d_i=\rho_i^2+\lVert P\rVert_1 ,$$
   and the answer is refused for $\kappa\,\epsilon\ge 10^{-2}$. If $\rho_i$ has a coarser
   type than $P$, $\rho_i^2$ counts with the larger $\epsilon$ of that type. The adjoint is solved in the same coordinates, with the scales rounded down to powers of two. This assumes that $\rho^2$ is exact to its own
   relative precision and $P$ to that of its norm. At a fold $P$ and $\rho^2$ cancel along a direction, and
   $\kappa$ is large whatever the precisions of the other coordinates, also with a single free
   coordinate, where $\operatorname{cond}_1=1$ saw only an exact zero. `test/q69_fold_scaling.jl` tests both on random
   Jacobians. Limits: cancellation inside $P$ itself is seen only relative to $\lVert P\rVert_1$, so not for
   a single coordinate without evidence. $\kappa\,\epsilon$ is an estimate and no bound of the relative error: errors
   in many entries add up, and the LU factorisation can lose more in rare cases (Wilkinson's growth matrix, an accepted limit on `master` too). The test says nothing about underflow: an adjoint entry below the smallest number of
   the type becomes zero (in `Float32` with $\rho^2=10^{36}$ and a cotangent of $10^{-10}$). With `generators` that move the answer the size of the lift counts in every coordinate, so there a large
   spread is still refused.
3. **Unset tolerances stay `:unknown`, invalid tolerances throw.** `unique_tol`, `round_trip_tol`
   and `ridge_tol` (when given) must be finite and nonnegative, and `alpha` must lie in `(0, 1)`.
   Without caller-supplied `round_trip_tol` or `ridge_tol`, a finite distance stays `:unknown`
   while a nonfinite distance (no stable reversed root, or non-positive normal curvature) is
   `:violated`.
4. **Caller-supplied solutions are checked, not blindly trusted.** `query_report(...; solution)`
   evaluates the free residual and `λ_min(sym J_FF)` so contradictory flags (such as a non-root
   or saddle claimed as converged/stable) are reported as `:violated` or `:unknown`.
5. **`:unique` requires caller intent.** Multivalued relations are first-class; multiple valid
   roots violate `:unique` only when `require_unique = true`.

## 4. What it does not do

- It does not certify global uniqueness or global optimality: `implicit_roots` searches finitely
  many starts.
- No ridge residual or condition number with `KrylovSolve` (both stay `:unknown`, and `:stable`
  stays `:unknown` when Lanczos steps are fewer than the free dimension).
- No across-orbit conditioning or ridge check when `generators` are supplied (`:conditioning`,
  `:ridge` and single-orbit `:unique` stay `:unknown`).
- No energy threshold, no annealing.

## 5. Difficulties

Mistral's review of P11 found four flags that did not mean what the docstring said
([[LP-031 Findings of the review of the query report]]): ε taken from the state instead of
$J_{FF}$, rank used for energy (twice), and an `Inf` round trip unflagged without a tolerance.
Codex and Claude's reviews of Q63 ([[LP-128 Findings of the reviews of Q63]]) caught
contradictory caller solutions, duplicate/non-converging starts, underpowered conformal
calibration sets, incomplete Krylov Lanczos bounds on high-dimensional saddles, `generators`
interactions, `NaN` energies and tolerances, and iterator/dual input regressions. Q63 keeps the
check builder behind `_query_checks` so `query_report` stays within its existing JET budget
(`<= 20`) and adds zero type-audit exceptions.

## 6. How it is tested

- Closed-form P11 checks in `test/runtests.jl` ("query report: what an answer can be trusted for (P11)").
- Q63 property-status tests in `test/q63_report_checks.jl`: missing `reference`, underpowered
  calibration set, unset `round_trip_tol`/`ridge_tol`, invalid tolerances (`NaN`, `Inf`, `< 0`,
  `alpha` outside `(0, 1)`), `KrylovSolve` without `cond₁`/ridge and on a high-dimensional
  saddle (`nfree > lanczos`), multiple valid roots with `require_unique = false` vs `true`,
  `nstarts = 0`, `spread = 0`, duplicate `starts`, non-converging starts, filtered iterator
  `starts`, `ForwardDiff.Dual` tolerances, `rank == 0` custom starts, symmetry `generators`,
  `NaN` energy, all-clamped and pure-soft queries, non-energy predictors, contradictory caller
  solutions, and explicit migration contrasts against `trusted`.
- Not tested: `:ill_conditioned` on a real fold (the shared rule is tested on Jacobians and
  numbers), a non-conservative trained network, the $\sqrt\epsilon$ margin of `:lowest_energy`
  with a Float32 network.
