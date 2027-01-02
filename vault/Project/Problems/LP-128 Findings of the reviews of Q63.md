#problem

> **Status: closed (2026-12-31), with the regression L-013 below.** Dual-family independent reviews of Q63 (report what was checked)
> by Codex (`gpt-6.3-astra`, full diff + three targeted re-checks) and Claude Opus CLI
> (`claude --model opus`, Gemini-authored `Mycelium`/`VariationalDiffusion`/`Lenticulum`/docs),
> alongside Gemini Neon's review of Claude Opus's `LenticulumCore/src/checks.jl`. Every confirmed
> finding was fixed with regression tests and re-checked to `APPROVE` by Codex.
> Related: [[LP-127 Production readiness and compositional learning]], [[checks]], [[passing]], [[report]].

> Sources: Codex (`gpt-6.3-astra`) reviews on 2026-12-31 (round 1 + 3 re-checks); Claude Opus CLI
> review on 2026-12-31; code: `lib/LenticulumCore.jl/src/checks.jl`,
> `lib/Mycelium.jl/src/passing.jl`, `lib/Mycelium.jl/src/grouped.jl`,
> `lib/Mycelium.jl/src/anderson.jl`, `lib/VariationalDiffusion.jl/src/answers.jl`,
> `lib/VariationalDiffusion.jl/src/report.jl`; tests: `lib/LenticulumCore.jl/test/checks.jl`,
> `lib/Mycelium.jl/test/report_checks.jl`, `lib/VariationalDiffusion.jl/test/q63_report_checks.jl`,
> `lib/Lenticulum.jl/test/exact_report.jl`

## Round 1 findings (Codex `gpt-6.3-astra`, Claude Opus CLI, Gemini Neon)

| # | source | finding | right? | what was done | test |
|---|---|---|---|---|---|
| 1 | Codex H1, Claude H3, M6 | Empty, incomplete or misordered hand-built schedules (`TreeSchedule([], [])`, reversed `TreeSchedule`, empty/partial `SequentialSchedule`) verified `:fixed_point` and `:exact_marginals` | yes | Added `_is_acyclic`, `_valid_tree_schedule` (acyclicity including forests, legality, dependency order, completeness) and `_covers_all_tasks` for static schedules | `Mycelium/test/report_checks.jl` |
| 2 | Codex H2, Claude M4 | `tol = Inf` verified `residual = Inf` (`Inf <= Inf`); `tol = NaN` or `-1` falsely reported `:violated` at `residual = 0` | yes | Rejected `tol = NaN`/`Inf` and nonfinite/negative `rtol` in `_check_propagate`; kept `tol < 0` (`rtol == 0`) for `parallel_flooding.jl:244` while marking `:fixed_point => :unknown`; required finite `res` and `bound >= 0` in `_iterate!` | `Mycelium/test/report_checks.jl` |
| 3 | Codex H3, Claude H4 | `alpha = NaN` verified `:coverage`; underpowered calibration set (`n_scores / (1 + ncal) >= alpha`, e.g. `ncal = 10`) verified `:coverage` when the Bonferroni test cannot reject | yes | Validated finite `alpha in (0, 1)`; marked `:coverage => :unknown` when `min(1.0, n_scores / (1 + ncal)) >= alpha` or `!isfinite(cov.p)` | `VariationalDiffusion/test/q63_report_checks.jl` |
| 4 | Codex H4, L1, Claude M4 | Invalid `unique_tol` (`Inf`, `NaN`, `< 0`) could merge distinct roots or give bogus `:violated`; invalid `round_trip_tol`/`ridge_tol` (`NaN`, `Inf`, `< 0`) classified finite distances as `:violated` | yes | Validated `unique_tol`, `round_trip_tol` and `ridge_tol` (when set) as finite and non-negative | `VariationalDiffusion/test/q63_report_checks.jl` |
| 5 | Codex H5, Claude H1 | Caller-supplied contradictory solutions (`ImplicitSolution(z₀, NaN, ...)`, non-root `[0.3, 5.0]` or ring-centre saddle `[0, 0]` claimed converged/stable; manual `ConvergenceReport(true, 0, NaN, "", true)`) verified `:converged`/`:stable`/`:fixed_point`/`:exact_marginals` | yes | Evaluated `implicit_residual` and checked `cnd.lambda_min` for caller `solution`; guarded `_conditioning(::DenseSolve, ...)` and `round_trip`/`ridge_residual` against nonfinite states/Jacobians; marked contradictory manual `ConvergenceReport`s `:unknown` | `Mycelium/test/report_checks.jl`, `VariationalDiffusion/test/q63_report_checks.jl` |
| 6 | Codex M1, Claude H2 | Duplicate starts (`starts = [z₀, z₀]`, `spread = 0`) and non-converging starts counted toward `:unique` and `:lowest_energy` | yes | Added `_implicit_roots_stats` tracking distinct starts and converged distinct starts; required `>= 2` converged distinct starts before verifying `:unique` or `:lowest_energy` | `VariationalDiffusion/test/q63_report_checks.jl` |
| 7 | Codex M2, Claude L1 | Nonfinite query energy (`NaN`) or unconverged answer at a root position verified `:lowest_energy` | yes | Replaced boolean `_lower_root` with three-way `_energy_comparison` (`:lower`, `:not_lower`, `:nonfinite`) and required a converged stable answer | `VariationalDiffusion/test/q63_report_checks.jl` |
| 8 | Codex M3, Claude M2 | Symmetry `generators` ignored by `rank`, `:stable`, `:unique`, `:conditioning` and `:ridge` | yes | Matched `rank` modulo symmetry orbit (`_match_root_rank`); reported across-orbit stability without misleading full-space `λ_min`; marked `:conditioning`, `:ridge` and single-orbit `:unique` `:unknown` when `generators` are given | `VariationalDiffusion/test/q63_report_checks.jl` |
| 9 | Codex M4, Claude M7 | Filtered/lengthless `starts` iterators threw `MethodError` on `length(starts)`; `ForwardDiff.Dual` tolerances threw `MethodError` on `Float64(...)` | yes | Collected `starts` once at the start of `query_report`; stripped duals via `stop_gradient` before converting tolerances | `VariationalDiffusion/test/q63_report_checks.jl` |
| 10 | Codex M5 | Duplicate property names in `checks` allowed `all_verified(cs, :p)` to hide a later `:violated` behind an earlier `:verified` | yes | Combined duplicate entries conservatively in `property_status` (`:violated` > `:unknown` > `:verified` > `:inapplicable`) | `LenticulumCore/test/checks.jl` |
| 11 | Codex M6 | `criterion = :marginals` stopping at `maxsweeps` after 1 quiet sweep (`res <= bound`) falsely reported `:violated` ("above stopping bound") | yes | Passed `quiet` into `_iterated_checks`; reported `:fixed_point => :unknown` with accurate quiet-window reason | `Mycelium/test/report_checks.jl` |
| 12 | Claude M1 | Krylov Lanczos upper bound `λ_min > 0` verified `:stable` on a high-dimensional saddle when `nfree > linsolve.lanczos` | yes | Marked `:stable => :unknown` under `KrylovSolve` whenever `λ_min > 0` and `nfree > linsolve.lanczos` | `VariationalDiffusion/test/q63_report_checks.jl` |
| 13 | Claude M3 | Heavy damping (`1 - 1e-9`) shrunk the post-damping residual so a non-fixed point verified `:fixed_point` | yes | Checked implied undamped step `res / (1 - damping) <= bound` when `damping > 0`; marked `:unknown` if exceeded | `Mycelium/test/report_checks.jl` |
| 14 | Claude M5 | `ResidualSchedule` with `NaN` beliefs returned `0.0` (queue skipped `NaN`) and verified `:fixed_point`; tree sweep on `NaN` beliefs also verified | yes | Returned `oftype(maxres, NaN)` when `h.nans > 0` in `ResidualSchedule` `sweep!`; added `_all_messages_finite` check after one-sweep tree pass | `Mycelium/test/report_checks.jl` |
| 15 | Claude M8 | Skipped `:round_trip` and `:ridge` on unconverged/unstable solutions were marked `:inapplicable` instead of `:unknown` | yes | Changed skipped prerequisite status to `:unknown`, keeping `:inapplicable` for queries with no hard clamps / no free coordinates | `VariationalDiffusion/test/q63_report_checks.jl` |
| 16 | Codex L2, Gemini #1 | `PropertyCheck` accepted non-`Real` fields in `(atol=..., rtol=...)` (`MethodError` on strings, silent conversion on `Complex`) | yes | Restricted `_normalize_check_tolerance` to `NamedTuple{(:atol, :rtol),<:Tuple{Real,Real}}` | `LenticulumCore/test/checks.jl` |
| 17 | Codex L3 | `all_verified(cs, ())` returned `true` vacuously; non-`Symbol` elements threw `TypeError` or were skipped by short-circuit | yes | Returned `false` on empty `props` and validated every element as `Symbol` with `ArgumentError` | `LenticulumCore/test/checks.jl` |
| 18 | Claude L2, L3, L4, Minor | `ConvergenceReport` lacked value `==`/`hash`, rejected convertible `Bool` inputs, excluded disconnected forests, reported negative `sweeps` on `maxsweeps < 0`; `propagate!` docstring lagged | yes | Defined `==`/`hash`, converted `Bool`/`Int`, replaced `istree` with `_is_acyclic` (allowing valid forest schedules), clamped `sweeps >= 0`, updated docstring | `Mycelium/test/report_checks.jl` |
| 19 | Codex N1, Claude docs | Migration prose overstated when `flags` remain empty and omitted `all_verified` limits; `report.md` dropped the "Not tested" list | yes | Tightened migration wording in `report.jl`, `report.md` and `docs/src/packages/variationaldiffusion/implicit.md`; restored and updated "Not tested" in `report.md` | docs / `check_notes.py` |

## Re-check rounds (Codex `gpt-6.3-astra`)

| # | round | finding | right? | what was done | test |
|---|---|---|---|---|---|
| 20 | re-check 1 H1 | Hard-clamped caller solutions bypassed verification (`caller_res` checked only free coordinates) | yes | Added per-coordinate hard-clamp verification (`_caller_clamp_check`) | `VariationalDiffusion/test/q63_report_checks.jl` |
| 21 | re-check 1 H2 | Empty `HybridSchedule` was absent from `_covers_all_tasks` and verified `:fixed_point` | yes | Added `HybridSchedule` to `_covers_all_tasks` | `Mycelium/test/report_checks.jl` |
| 22 | re-check 1 H3 | Single-pass `Iterators.Stateful` was exhausted by the first loop in `all_verified(r, props)`, returning `true` on a violated check | yes | Rewrote `all_verified(r, props)` as a single-pass loop validating every element while evaluating status | `LenticulumCore/test/checks.jl` |
| 23 | re-check 1 M1 | `_belief_finite` rejected valid `-Inf` entries in `CategoricalBelief.logp` (e.g. `[1.0, 0.0]`) and `MixtureBelief.logw` | yes | Added `_valid_logp` permitting `-Inf` while rejecting `NaN`/`+Inf` and requiring at least one finite entry | `Mycelium/test/report_checks.jl` |
| 24 | re-check 2 H1 | Initial hard-clamp check scaled tolerance by `norm(sol.z)` so a large unrelated coordinate (`1e12`) masked an `8.7` violation on another clamped coordinate | yes | Checked each hard-clamped coordinate independently against `tol * (1 + |z₀_i|)` (`_caller_clamp_check`); re-check 3 returned `APPROVE` (5/5 probes) | `VariationalDiffusion/test/q63_report_checks.jl` |
| 25 | full suite (`lp114.jl`) | Mock `Q43DiagnosticDistance <: AbstractImplicitRelation` defines no `prior_field`, causing `MethodError` when verifying a caller-supplied `solution` | yes | Guarded `caller_res` evaluation with `applicable(prior_field, m, sol.z, ps, st)`, leaving `:converged => :unknown` when absent | `VariationalDiffusion/test/lp114.jl` |

## The regression on mean-field graphs (L-013, 2026-12-31)

GitHub's run of pull request 288 failed in `lib/Lenticulum.jl`: `test/switching_constraint.jl` and `test/mean_field_free_energy.jl` got
`report.converged == false` for graphs with mean-field nodes. These suites had not been run before the pull request was opened.

**Cause.** The fix of finding 1 also made `_iterate!` stop only if the schedule covers every legal task. A mean-field node reads marginals, not the
messages sent to it, so `hybrid_schedule` leaves these out, and hand-written sweeps leave out the messages of the data after sending them once. Such
runs had settled, went on to `maxsweeps` and were reported as not converged.

**Correction** (Claude Opus 5.6). `converged` means what it did before Q63: the sweep's residual met the tolerance. Coverage decides only whether
`:fixed_point` is `:verified` or `:unknown`, and messages to a mean-field node do not count as left out. Therefore an empty or partial schedule
is `converged` again, as before Q63, with `:fixed_point => :unknown` and `exact == false`; the four assertions of finding 1 and 21 that expected
`converged == false` were changed accordingly. Whether an empty schedule should count as converged is open.

| # | source | finding | right? | what was done | test |
|---|---|---|---|---|---|
| 26 | GitHub, `lib/Lenticulum.jl` | mean-field graphs reported as not converged | yes | see above | `Mycelium/test/report_checks.jl`, "a mean-field graph converges" (fails on `f112817e14`); the two failing files unchanged |
| 27 | Codex, high | An incomplete `PlateSchedule` verified `:fixed_point`: coverage was assumed for every type without a method | yes | `_covers_all_tasks` asks every type for its `tasks`, once, when the run has converged | `Mycelium/test/report_checks.jl`, "a schedule of any type can be built by hand" |
| 28 | Codex, high, then medium | `AndersonSchedule` holds a stored message to a mean-field node in its state, so an out-of-date one is read but not checked | yes for the speed, no wrong answer found | Not changed, older than Q63. The coordinate has no residual of its own, but it enters the scale that all coordinates share (`_anderson_scales`). An extreme value costs sweeps (Codex: 4 with η = 7, 30 with η = 1e15) and is written back with a rounding error. Leaving such messages out of `_anderson_state` would mend it | the same testset, starting from an out-of-date message: closed form reached |
| 29 | Codex, medium | The test of an unsettled sweep used a complete schedule only | yes | Assertion for an incomplete one, `:violated`; `passing.md` says so | the same testset |
| 30 | Codex re-checks, high | `GroupedSchedule` runs levels made from a copy of the tasks, but coverage and tree order were asked of its inner schedule only; one changed after wrapping verified an incomplete sweep | yes | Both the inner schedule and the tasks in the levels must pass | `Mycelium/test/report_checks.jl`, "a grouped schedule keeps a copy" |
| 31 | Codex re-check, medium | `tasks(::PlateSchedule)` copied the list once per group: 200 MB for 5,000 groups, now met on convergence | yes | One copy | the same testset, by allocation |
| 32 | Codex re-check, low | The reason of `:exact_marginals` said "converged to a fixed point" where `:fixed_point` is `:unknown` | yes | It says "settled" | none, wording |
| 33 | Codex, last re-check, wording | A test comment said that misordered schedules never verify `:fixed_point`; iterated, a reversed tree schedule does, rightly | yes | Comment corrected; no other finding was left | none |

## Found by the tests on GitHub, corrected by the cloud orchestrator (2026-12-31)

A sweep of `ResidualSchedule` returns `NaN` since Q63 when a residual that it knows is NaN. The full scan that serves as its reference (`_residual_sweep_scan!`) still returned the largest residual, so
`lib/Lenticulum.jl/test/residual_queue.jl:338` failed. The scan now follows the same rule; the test and the schedule itself are unchanged. Not read by another model family.
