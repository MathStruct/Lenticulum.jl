#problem

> **Status: open (2026-12-06).** Gemini 4 Neon reviewed the whole repository at `667211be5` (2026-12-03 to
> 12-04): 6 critical and 47 high findings, plus medium and low ones, posted as GitHub issues #26–#45.
> Triage: the six critical findings, VD-M14, TH-H1 and the tooling findings INF-H1 to INF-H6 by the
> session; the high findings by four Claude Sonnet subagents, each writing a probe per finding against
> the reviewed commit. Of the critical six, four reproduced and are fixed with regression tests (ML-C2,
> ML-C3, LT-C2, INF-C1), two did not (ML-C1, LT-C1). Of the 48 high findings of the packages, 30
> reproduced, 11 in part, 4 did not, and 3 were not probed (2 the reviewer retracted). The reproduced
> findings are grouped into Q29–Q35. Q29–Q34 and Q37 are done.
> The medium and low findings are triaged in [[LP-114 Medium and low findings of the Gemini Neon review|LP-114]] (Q35, 2026-12-07; fixes Q39–Q46).
> Related: [[Backlog Q Quality and Engineering]] (Q29–Q35), [[LP-112 Findings of the review of Q10a|LP-112]].

> Sources: Gemini 4 Neon, `../Lenticulum.jl-Review-Gemini-4-Neon-2026-12-04/` (README and documents
> 01–07); GitHub issues #26–#45; the subagents' briefs, answers and probes in
> `../Lenticulum.jl-Review-2026-12-06/` (`A-core-offpath.md`, `B-mycelium.md`, `C-lenticulum.md`,
> `D-vd-layers.md`, `probes/`; the session's own probes in `probes/session/`); code: the files named below

The subagents' verdicts rest on their probes; the session reran three of them (LT-H6, ML-C1's and
LT-C2's own) and read the rest of their evidence, not every script. Each reproduced finding still
gets its failing test when its row is implemented.

## Critical findings and the session's own

| # | finding | right? | what was done | test |
|---|---|---|---|---|
| ML-C1 (#27) | `OverlayFactor` repeats a shared switch channel, `K = 4` instead of 2, and corrupts the cluster | not reproduced: `cluster_switch` does list `(:k, :k)`, but the overlay of two switching members on one switch gives the same free energy and `k` marginal as the members as separate nodes (rtol 1e-12), and its message is the closed form | no code change; the case is now a test | `lib/Lenticulum.jl/test/overlay.jl`, "two members sharing a switch channel" |
| ML-C2 (#28) | `sample_gradient` and the coupled/implicit `free_energy_gradient` drop `store.pins` | right: with `ExactCoupling` or `PathwiseCoupling` on an edge, `sample_gradient` took the replay, which starts without the pins, and failed (`TrivialBelief` has no field `value`) where the reference is −0.714 | `_pinned_gradient` passes no `schedule` (the gradient at the converged pinned beliefs, LP-020); `_coupled_gradient` refuses a store with pins | `lib/MyceliumLearning.jl/test/sample_gradient.jl`, "ML-C2" |
| ML-C3 (#29) | reverse mode through `infer!` replays belief propagation on mean-field, EP and mixture-reduction nodes | right: on a mean-field node Zygote returned `nothing` where the difference quotient is −0.904 | the `infer!` rrule refuses any node not on `BeliefPropagation` | `lib/Lenticulum.jl/test/mean_field_free_energy.jl`, "ML-C3" |
| LT-C1 (#30) | `predictive` of `BivariatePoissonLikelihood` is all NaN when the corner probability underflows | not reproduced: the review's example gives 441 finite log-probabilities. `_logsumexp` of all `-Inf` is NaN, but no path reached it | none | — |
| LT-C2 (#31) | `outcome_logprobs` of `BivariatePoissonLikelihood` NaN at extreme `z`, and breaks Zygote | right for the NaN: `log(exp(z₁) + λ₃)` overflows in Float32 at `z₁ = 100` (6 NaN). Zygote fails, first at `sum(…; init)`; it is not a documented path | `_logaddexp` for the lumped rates, `_mul_count` in `_poisson_lumped`. Zygote not addressed (Q33). `z` with `-Inf` entries still gives NaN (older, not the finding) | `lib/Lenticulum.jl/test/runtests.jl`, after "z = -Inf" |
| INF-C1 (#26) | `benchmark/report.jl --strict` fails on a time improvement, ignores bytes | right for the improvement (a synthetic trial pair: improvement flagged `true`); bytes are not part of the documented gate (`benchmark/README.md`) | an improvement is reported, not flagged | probe `probes/session/inf.jl` (the benchmark harness has no test suite) |
| VD-M14 | two `@test_opt` calls in VariationalDiffusion's `jet.jl` pass wrong arguments and infer `Union{}` | right: with `hard = (mask, x)` JET found 27 runtime dispatches in `reddiff_solve`, from the iterate changing type in the loop | the calls corrected; the `reddiff_solve` call is a JET budget (27): keeping the iterate's type with `oftype` broke ForwardDiff (review below) | `lib/VariationalDiffusion.jl/test/jet.jl`; "RED-Diff: reddiff_solve under ForwardDiff" in `runtests.jl` |
| TH-H1 | RQ-001: a coordinate slice of dimension $m < k$ cannot meet $M$ transversally | right ($\dim M + m = n - k + m < n$) | RQ-001's questions 1 and 2 restated ($m = k$, $m < k$, transversality for $m > k$, $\alpha_t \to 1$) | — (a note) |
| INF-H1 | ImplicitSolvers missing from CI's device job, the weekly Julia 1.12 and coverage jobs, `tools/coverage.jl` | right (its device testset needs `LENTICULUM_DEVICE_TESTS`) | added to all four | ImplicitSolvers' suite with the device tests, run locally |
| INF-H2 | `tools/type_audit.jl` passes any field that mentions a type parameter | right for `Dict{T,Any}`, `Tuple{T,Any}`; wrong for `Vector{<:T}`, already listed (`probes/session/audit_probe.jl`) | `typed_by`: every part must be a parameter or concrete. It lists `TableFactor.dims` and `NeuralODEFactor.channelnames` (`NamedTuple{names}`), now exceptions with reasons | `--check` of all nine packages |
| INF-H2, found on the way | Mycelium's `--check` failed already at `667211be5`: `closure _flooding_threaded!.ps::Any` (Q10a) had no exception | right | exception with its reason | as above |
| INF-H3 (#43) | `reinit!` (ImplicitSolvers, Mycelium) and `DenseSolve` (ImplicitSolvers, VariationalDiffusion) exported twice | right: unqualified use is an `UndefVarError` when both are loaded (`probes/session/inf3.jl`) | Q34 (2026-12-06): ImplicitSolvers exports neither name; Mycelium and VariationalDiffusion keep theirs | `lib/ImplicitSolvers.jl/test/explicit_imports.jl`, "Q34: …" |
| INF-H4 | `docs/make.jl`'s tutorial cache key misses transitive packages | right | the key follows `[sources]`; an edit of ImplicitSolvers now changes a Lenticulum tutorial's key (`probes/session/tk.jl`) | — |
| INF-H5 | `docs/site/link_sources.py` reads only the first line of a Sources paragraph and can insert into it | right: `anderson.md` had its Bibliography line inside the paragraph; 97 notes have multi-line Sources | the paragraph is read whole and the line goes after it; `anderson.md` repaired; a second run changes nothing | — |
| INF-H6 | design notes behind the code | right for `Parallelism and Compilation.md` (no threads, ImplicitLayers on finite differences), corrected; `Engineering Standard.md`'s enforcement table not checked row by row | Q35 | — |

## Review of the session's fixes

A fresh Claude Sonnet context reviewed the diff against the findings' requirements
(`../Lenticulum.jl-Review-2026-12-06/REVIEW-from-sonnet.md`, probes in `probes/review/`).

| # | finding | right? | what was done | test |
|---|---|---|---|---|
| R1 | `oftype` in `reddiff_solve` breaks ForwardDiff through the solver (`Float64(::Dual)`; the old loop differentiated) | right (`probes/review/p5.jl`, rerun by the session) | `oftype` removed, the JET call budgeted instead | "RED-Diff: reddiff_solve under ForwardDiff" |
| R2 | the `infer!` rrule now refuses EP nodes, whose replay was right on a Gaussian graph | right that it worked there; kept: on a non-Gaussian EP site the replay differentiates the BP message, not the moment-matched one, and nothing tells the two apart at the rrule. Gaussian EP graphs differentiate with `free_energy_gradient` | none | — |
| R3 | `outcome_logprobs` still NaN at Float32 `z = 1e38`, Float64 `1e308` (`n z` overflows) | right, far outside any rate a model gives ($e^{100}$ already overflows Float32) | not fixed, recorded | — |
| R4 | `z₁ = -Inf` with $y_1 > y_2$ gives NaN | right, older than this change | not fixed, recorded | — |
| R5 | the refusal message for a pinned store says "omit `schedule`" also where it is omitted (score coupling) | right | message names both ways out | — |
| R6 | `link_sources.py` leaves a stale generated line that sits after a `> Theory` line | right in principle; the vault has none (a second run changes nothing) | not fixed | — |
| R7 | no regression tests for `report.jl`, `typed_by`, `tutorial_key`, `link_sources.py` | right: the tooling has no test suite; the probes are in the review folder | — | — |

## High findings (subagents' probes)

| # | verdict | evidence, in short | row |
|---|---|---|---|
| IS-H1 | reproduced | complex GMRES under ForwardDiff: `[NaN, NaN]`, reference `[-1, 0]` | Q29 |
| IS-H2 | partly | uphill sign not reproduced; zero step on `norm(g)/Δ` overflow, `BoundsError` on empty `g`, jump to the boundary at a stationary PSD point reproduced | Q29 |
| IS-H3 | reproduced | `DenseSolve(spd = true)` on a complex HPD matrix: `:stalled`, `x = 0` | Q29 |
| LC-H1 | reproduced | `extended(Gaussian(η ≠ 0, Λ = 0))` returns a flat belief | Q29 |
| LC-H2 | reproduced | `stop_gradient` leaks under ForwardDiff for `CategoricalBelief`, `ExtendedGaussian`, nested duals (other types not probed) | Q29 |
| LC-H3 | partly | JLArrays: items 1, 2, 3 (diagonal `ExtendedGaussian`), 4 (integer diagonal) reproduced; 7, 8 not; 5, 6, 9 not probed | Q29 |
| ML-H1 | reproduced | `_ep_sites`: Dual → `MethodError`; Float32/BigFloat sites come back Float64 | Q30 |
| ML-H2 | reproduced | the block path ignores `edge.detach` (−2.095 against −1.429 per variable); `_block_entropies(CategoricalBlock)` scalar-indexes | Q30 |
| ML-H3 | reproduced | `fit_em` overwrites a factor with `isfrozen(f)`; no shipped factor sets it (the probe adds one) | Q30 |
| ML-H4 | partly | an M-step throwing at the extrapolated point aborts `fit_em` (injected); `_dense(JLArray)` is a host `Matrix`; the stale store not reproduced | Q30 |
| ML-H5 | reproduced | `_restore_message` turns `improper = true` into `false` | Q30 |
| ML-H6 | partly | `transfer` copies messages into a direction the new edge does not have; the claimed `PolarityError` did not follow | Q30 |
| ML-H7 | partly | Dual tangent loss not reproduced ("contradictory clamps" first); `combine(Dirac(Dual), Categorical)` `InexactError` and NaN `PointBlock`s accepted reproduced | Q30 |
| ML-H8 | reproduced, conditional | Zygote "Mutating arrays" when an uncovered factor has no entry in `st` (`st = (;)`); fine with `st` from `propagate!` | Q30 |
| ML-H9 | partly | replica 1 an outlier (1e8): replica 2's log-probability off by 8.2 against per replica; device parts not probed | Q30 |
| ML-H10 | not probed | a device `FrozenClusterBelief` could not be built: `Lenticulum._affine_gaussian_belief` (`gaussian.jl:927`) adds a host `Matrix` to a JLArray first, a defect of its own | Q31 |
| LT-H2 | reproduced (cost) | EP with a finite-difference likelihood: 43 `loglikelihood` calls per node, only the value read | Q31 |
| LT-H4 | reproduced | `SplitFactor._split_marginal`: ForwardDiff derivative 0.0, `marginalise` alone 1.0 | Q31 |
| LT-H5 | reproduced (minor) | zero-mass outcomes `-Inf` at large total weight; arguably right for zero mass | Q31 |
| LT-H6 | reproduced (session reran) | `RegimeFactor` `parameterlength` 20 vs 22 at m = 2, 32 vs 38 at m = 3 | Q31 |
| LT-H7 | reproduced | `LikelihoodFactor`: a partly flat `ExtendedGaussian` cavity throws; `local_free_energy` rejects a proper full-rank one | Q31 |
| LT-H8 | reproduced | `switch_statistics` gives a finite entropy (~40) for a rank-deficient precision in 148 of 3000 cases; `LinearConstraintFactor` refuses the same | Q31 |
| LT-H9 | reproduced | `LinearConstraintFactor.factor_messages` (shared plate path) returns `GaussianBelief` where `factor_message` returns `ExtendedGaussian` | Q31 |
| LT-H10 | reproduced (function) | `_error_scales` NaN for subnormal bounds (Float32 1e-40, Float64 1e-310); the review's 1e-35 is fine | Q31 |
| LT-H11 | partly | on JLArrays `GaussianPrior`/`GaussianFactor` `cluster_form` puts `Q` on the host; no Float32 widening | Q31 |
| LT-H1, LT-H3 | retracted by the reviewer | — | — |
| VD-H1 | reproduced | `GaussianMixtureEps` on a batch: `DimensionMismatch` for B ≠ J, a wrong result for B = J | Q32 |
| VD-H2 | reproduced | a `TrivialBelief` channel is clamped to 0; `local_free_energy` depends on channel order | Q32 |
| VD-H3 | reproduced (errors) | `tmin = 0`, `T ≤ tmin`, `steps = 0` throw from `range`/`sqrt`; no NaN output | Q32 |
| VD-H4 | reproduced | `ProxDM(prox; t = 0.005f0)` `MethodError` | Q32 |
| VD-H5 | not probed | Reactant in no environment | — |
| VD-H6 | reproduced | `epsilon_jacobian` on a device predictor: a host `Matrix` in a JLArray broadcast | Q32 |
| VD-H7 | not reproduced | device predictor with noise blocks fine (only the `device = (to, back)` route) | — |
| VD-H8 | partly | Float32 host gradient comes back Float64; device path stays Float32 | Q32 |
| VD-H9 | partly | empty `ps`: `epsilon_vjp_params` fails on the host already (`zero(nothing)`) | Q32 |
| VD-H10 | partly | the same cotangent in `inputs.y` and `prior`, but `inputs.y` belongs to no input and nothing sums them | Q32 |
| IL-H1 | reproduced | `solve_state` with `ad` and `x` longer than `indim`: parameters shifted, a wrong converged `z` | Q33 |
| IL-H2 | reproduced | `KrylovIFT` with ForwardDiff from 8 threads: wrong results and exceptions in a few percent of 1280 calls; `DenseIFT` clean | Q33 |
| IL-H3 | not reproduced | no Enzyme call found that reaches `_shadows` with a NoNeed activity | — |
| IL-H4 | not reproduced | Mooncake correct with a constant or Int `x` | — |
| IL-H5 | not probed | needs CUDA | — |
| IL-H6 | not reproduced | host and JLArray losses with `sum(z)` and unused outputs fine | — |
| IL-H7 | reproduced | empty `ps`: a Float32 JLArray `x` comes back Float64 | Q33 |
| IL-H8 | reproduced | `flow_logdet` with stateful dynamics: Δ = 5.6e6, exact −0.9 | Q33 |
| AF-H1 | reproduced | a rank-deficient `PolynomialFactor` site is not marked improper; `isproper` depends on roundoff | Q33 |
| AF-H2 | reproduced | JLArray, Dual Θ: `svdvals!` `MethodError` | Q33 |
| AF-H3 | partly | exact symmetry/PSD checks reject roundoff-level inputs on the CPU; no scalar-indexing crash on JLArrays | Q33 |
| ADV-H1 | reproduced | `RatioFactor`: ForwardDiff `MethodError`, Zygote mutation, Float32 weights widened | Q33 |
| ADV-H2 | reproduced | `NoiseSource.local_free_energy(TrivialBelief)` 0.0 instead of −H = −2.838 | Q33 |

## Q31: the Lenticulum findings fixed (2026-12-06)

Each finding got its failing test first, from the subagent's probe; all are in
`lib/Lenticulum.jl/test/lp113.jl` (fast tier), and each failed on the code before the fix.

| # | what was done | test |
|---|---|---|
| LT-H2 | `_tilted_logdensity`: EP's quadrature calls `loglikelihood` once per node, not 43 times | "LT-H2" (counts the calls; value equal to `_tilted_derivatives`) |
| LT-H4 | `_split_marginal` counts hard and flat directions before cutting; the kept part is the marginal's own Σ projected | "LT-H4" (ForwardDiff 1.0, was 0.0) |
| LT-H5 | `_normalised_logw`: log of the quotient where it is normal, a difference of logs where it underflows | "LT-H5" |
| LT-H6 | `RegimeFactor` `parameterlength` counts `K m²` noise entries, as stored | "LT-H6"; `test/regime.jl` "construction" had asserted the triangular count and now checks against `initialparameters` |
| LT-H7 | a partly flat extended cavity counts as none; `local_free_energy` takes an extended Gaussian with no flat and no hard direction as a Gaussian | "LT-H7" (against the `GaussianBelief` input) |
| LT-H8 | `_check_not_flat` (the P5 F1 rule) in `switch_statistics`, the block `factor_beliefs` and both frozen-belief builders | "LT-H8" (the probe's three seeds; `factor_belief` too) |
| LT-H9 | the shared plate path splits Λ once and returns `ExtendedGaussian`s, as `factor_message` | "LT-H9" |
| LT-H10 | `_error_scales` floors at `floatmin` | "LT-H10" |
| LT-H11 | `cluster_form` of `GaussianPrior`/`GaussianFactor`: `_covariance_at`, `_eye`, the mean on the device | "LT-H11" (JLArrays) |
| `_affine_gaussian_belief` | the zero canonical parts of an uninformed channel on the device of the blocks | "ML-H10" |
| ML-H10 | `_moment_stats` copies a device cluster belief to the host first (one transfer per array) | "ML-H10" (JLArrays cluster plate: statistics batched and per replica, `em_step`, against the host) |

LT-H5 was "arguably right for zero mass"; fixed anyway, since the value at a moderate total was
already `log(floatmin) − log t`, not `-Inf`.

**Review of the fixes.** Codex (`gpt-6.2-sol`, medium) and a fresh Claude Sonnet context, given the diff and
the requirements (`../Lenticulum.jl-Review-2026-12-06/q31/`):

| # | finding | right? | what was done |
|---|---|---|---|
| Codex 1 | the shared plate threw where each replica alone passed: the stacked product rounded an information vector out of the per-replica range check | right (reproduced) | Λ is split once with a zero information vector; every ηᵢ lies in its range by construction, so no per-replica check; test "LT-H9" |
| Codex 2 | `hard_directions(m)` in `_split_marginal` throws for a dual covariance whose tiny eigenvalue has a derivative of $10^{16}$ | not from this change: the call was there before; a contrived input | none |
| Codex 3 | `cluster_form` of a device factor with host parameters mixes devices; noise $10^{40}$ in Float32 is `Inf`; Float32 noise with Float64 parameters gives Float64 `Q` | the reference `LinearConstraintFactor` form does the same in all three; the last is the parameters' type by design | none |
| Codex 4 | the block plate path (`_shared_block_message`) still gives improper `GaussianBelief` replicas | right, but by design: a `GaussianBlock` has no extended form; its replica is the flagged Gaussian | none; recorded |
| Codex 5 | after a cut, a tangent that rotates the retained subspace is dropped | right ($10^{-20}$ scale) | `split.md` says so |
| Codex 6 | predictive `local_free_energy` accepts a hard direction | not from this change (the predictive branch, untouched); support entropy is the convention elsewhere | none |
| Codex 7 | device blocks with host `r0` and `W` leave the zeros on the host | right for that mix (not met in practice) | the lookup includes the blocks |
| Codex 8 | `exp2(ceil(log2(v)))` rounds down just above a power of two: B > r cᵀ | right (reproduced, before this change too) | `ldexp`/`exponent`, exact; test "LT-H10" |
| Codex 9 | the difference of logs loses the weights near 1 (0 instead of −9.5e-7) | right (reproduced) | the quotient where it is normal; test "LT-H5" |
| Sonnet 1 | Float32 precisions with condition above about $2.6\cdot10^5$ now count as flat | right (by probe); the rule of the linear relation | kept; `constraint.md` says so |
| Sonnet 2 | the LT-H8 test covered only `switch_statistics` | right | `factor_belief` added; the block `factor_beliefs` path is not tested |

Not checked: CUDA (JLArrays only); ForwardDiff through the new `cluster_form`; the block
`factor_beliefs` flat check by a test. `_posterior_statistics` (`gaussian.jl`, learned noise)
calls `_chol` without the flat check; not examined.

## Q30: the Mycelium and MyceliumLearning findings fixed (2026-12-06)

Implemented by helpers from written requirements, each finding with its failing test first: Q30a
(Mycelium) by Codex (`gpt-6.2-sol`, medium) on `codex/q30a-mycelium`, Q30b (MyceliumLearning) by Gemini
4 Hydrogen (`agy`, default mode) on `gemini/q30b-learning`. Briefs, diffs and reviews:
`../Lenticulum.jl-Review-2026-12-06/q30/`. Tests: `lib/Mycelium.jl/test/lp113.jl`,
`lib/MyceliumLearning.jl/test/lp113.jl`; each failed on the code before the fix.

| # | what was done | test |
|---|---|---|
| ML-H1 | `_ep_sites` works in the promoted element type of mixture and cavity (Dual, Float32, BigFloat); device blocks take the column path | "LP-113 ML-H1" (Jacobian against column-wise `ep_message`) |
| ML-H2 | a block row with a detached edge falls back to the per-variable path; the categorical block entropy is a broadcast and a reduction | "LP-113 ML-H2" (−1.4286, was −2.0952; JLArrays) |
| ML-H3 | `moment_statistics` and `_learnable_keys` skip `isfrozen` factors; a key a frozen factor shares is pinned for all its nodes | "LP-113 ML-H3", "… a key shared with a frozen factor is pinned" |
| ML-H4 | SQUAREM: a `DomainError`/`PosDefException`/`SingularException` of the M-step at the extrapolated point falls back to the plain step; `_dense` copies on the array's own backend | "LP-113 ML-H4" (injected throw; JLArray SQUAREM end to end) |
| ML-H5 | `_restore_message` keeps `improper` | "LP-113 ML-H5" |
| ML-H6 | `transfer` copies a message only into a direction the new edge's polarity uses | "LP-113 ML-H6" |
| ML-H7 | `combine(Dirac(Dual), Categorical)` indexes by the primal; `combine_blocks` of point blocks refuses what `combine` of the Dirac beliefs refuses (NaN) | "LP-113 ML-H7" |
| ML-H8 | the scalar plate free energy writes the state back functionally (`_IndexedTree`), so Zygote runs with `st = (;)` | "LP-113 ML-H8" |
| ML-H9 | the batched cluster joint builds every replica's data terms and constants from its own residual (`_cluster_joint(…, structure_only = true)` gives the shared structure), not as replica 1 plus a difference | "LP-113 ML-H9" (outliers to 1e8, Float32), "… batched free energy and gradient" |

Not reproduced, so not changed: ML-H4's stale `cache.store` (but see Codex 3 below), ML-H7's lost Dual
tangent (equal primals with different partials throw "contradictory clamps"; by Codex's reading that is
reachable when two factors clamp a variable at one value with different parameter slopes), ML-H9's device
sub-claims (the `Dict` of device matrices and the host index vector work under strict JLArrays).

**Reviews.** Q30a (Codex's change) by a fresh Claude Sonnet context, with probes; Q30b (Gemini's) by
Codex, with probes, and read by the maintainer's session.

| # | finding | right? | what was done |
|---|---|---|---|
| Sonnet 1 | the ML-H1 device test passes through the column fallback only | right; the fallback is deliberate | none |
| Sonnet 2 | the ML-H9 test covers point inputs only, not Gaussian inputs, the free energy or its gradient | right | its probe kept as "LP-113 ML-H9: batched free energy and gradient" (ForwardDiff and Zygote against per replica) |
| Sonnet 3 | `_writeback(::_IndexedTree)` rebuilds the tree per new key: quadratic in uncovered stateful factors | right (by reading); speed only | none |
| Codex 1 | SQUAREM returns a frozen Float32 leaf of a mixed cluster as Float64 (`-0.0` as `0.0`) | right (reproduced); the value is kept; the flattening widens every mixed-precision leaf, frozen or not | `em.md` says so |
| Codex 2 | a learnable factor sharing a key with a frozen one updates it | right (reproduced) | `_frozen_keys`; test above |
| Codex 3 | after a rejected extrapolation the next E-step starts from the rejected point's messages; with one sweep the next M-step sees its cavity | right (reproduced), also on the old `Fnew > F` path; only E-steps that do not converge | `em.md` says so; Q37 |
| Codex 4 | `copy` keeps a `SparseVector` parameter sparse (was `Vector`) | right; intended (the parameters keep their type) | none |
| Codex 5 | SQUAREM scalar-indexes when one graph mixes host and device leaves | right (reproduced); before this change too | `em.md` says so; Q37 |

Not checked: CUDA (JLArrays only); Lenticulum's suite with these changes is in the commit message.

## Q29 · ImplicitSolvers and LenticulumCore (2026-12-06)

The tests in `lib/ImplicitSolvers.jl/test/lp113.jl` and `lib/LenticulumCore.jl/test/lp113.jl`
reproduced the defects on `874ca676b` before the repairs. The Q29 worktree report
(`scratch/q29/REPORT.md`) records the test runs and downstream callers.

| ID | Repair | Regression test |
|---|---|---|
| IS-H1 | Complex rotations under ForwardDiff use a scaled squared norm. | `LP-113 IS-H1` compares the real and imaginary partials to the dense solve. |
| IS-H2 | Empty gradients produce empty steps. The stationary PSD model returns zero. An overflowing gradient-to-radius ratio uses a normalised descent direction on the boundary. | `LP-113 IS-H2` checks the radius, model decrease and stationary cases. The earlier uphill-sign claims remain unreproduced. |
| IS-H3 | Complex dense Cholesky reads the input through a Hermitian wrapper. | `LP-113 IS-H3` compares complex and real solves with the dense reference. |
| LC-H1 | Zero precision requires zero information. Conversion also rejects an information tangent that leaves this range at first order. | `LP-113 LC-H1` tests both invalid inputs and the flat-belief control. |
| LC-H2 | ForwardDiff detachment descends into stored belief and energy fields and removes all dual layers. The first-order decompositions check dual nesting explicitly. | `LP-113 LC-H2` checks the leaks and the Gaussian and spectral controls. Lenticulum's I23 circuit Hessian checks the compatibility change in `_covariance_at`. |
| LC-H3 (1–4) | Identity scalarisation uses a one-entry reduction. Gaussian display and extended covariance construction handle a device diagonal. The diagonal normaliser derives its constant from the floating log determinant. | `LP-113 LC-H3` uses strict JLArrays with scalar indexing disabled. |

Implemented by Codex (gpt-6.2-sol) in `../Lenticulum.jl-codex` from the brief in
`../Lenticulum.jl-Review-2026-12-06/q29/`; LC-H3 items 5–9 were out of scope.

### Review of Q29

Two reviews of the diff and the requirement, each finding probed by a script before any change
(`../Lenticulum.jl-Review-2026-12-06/q29/`: GLM's probes in `review-glm/`, the session's in
`probes-opus/`).

| reviewer | finding | right? | done |
|---|---|---|---|
| GLM-5.3 (vibe), 1 | IS-H3: a complex symmetric, non-Hermitian matrix with `spd = true` factorises as the Hermitian reading of one triangle; the report still says `:stalled`, but `x` solves another matrix (the old code refused it with `x = 0`) | yes (probe `p3_is_h3.jl`; the session's `ish3.jl`) | guard restored in `_refactor_cholesky!`; `LP-113 IS-H3` asserts the refusal (failed before) |
| GLM 2 | `repr` of a host η with a device `Diagonal` Λ still scalar-indexes | yes, but it did before Q29 and is outside LC-H3 item 2 (both on the device) | not fixed; a mixed belief is unusable elsewhere under strict JLArrays |
| GLM 3 | `_improper_split_dual` (Lenticulum) lost its nested-dual refusal with the full strip: a nested-dual Λ with zero partials takes the value path | yes (`p10_improper_split.jl`) | checks `_has_nested_duals`; `lp113.jl` "Q29 (LC-H2 follow-up)" (failed before) |
| GLM 4 | LC-H1: a moving η at zero precision is refused by the constant-rank message, not the range error; the note did not say which | yes (documentation only) | `extended_gaussian.md` says which |
| Gemini Hydrogen (agy, read-only), 1 | GMRES still gives NaN partials through `norm(r)` of a complex dual vector | no: on its input the change gives the dense derivative (zeros); the code before Q29 gave NaN, so IS-H1's fix covers it (`agy1.jl`) | none |
| agy 2 | trust-region step zero when `hi` overflows with a finite `norm(g)/Δ` | no: `[-1, 0]`, length Δ (`agy2.jl`) | none |
| agy 3 | `scalarise` on a one-entry device view scalar-indexes | no: returns 3.0 under `allowscalar(false)` (`agy3.jl`) | none |

## Q32 · VariationalDiffusion (2026-12-07)

The tests in `lib/VariationalDiffusion.jl/test/lp113.jl` reproduced each defect on `49f6f82c7`
before the repair (Codex's report, `../Lenticulum.jl-Review-2026-12-06/q32/`, records the values
before and after); GLM re-ran H1–H8 against the old code and saw them fail.

| ID | Repair | Regression test |
|---|---|---|
| VD-H1 | `GaussianMixtureEps` evaluates a batch column by column (each at its own time column) and sums the parameter VJPs. | `LP-113 VD-H1`: batch against stacked columns, B ≠ J and B = J, with and without noise blocks, `prior_field` batched against unbatched. |
| VD-H2 | A channel whose input has no point (absent or `TrivialBelief`) is `Latent`. Decided here: `local_free_energy` with every channel carrying a point makes each a soft anchor at the default `Unobserved` precision (no channel singled out); a channel without a point is `Latent` with zero precision, never anchored at 0. | `LP-113 VD-H2`: F unchanged when two points swap channels; `TrivialBelief` gives the absent channel's message and energy. |
| VD-H3 | `implicit_sample` throws an `ArgumentError` naming `steps`, `tmin` or `T` before any work; `VPSDE(tmin = 0)` stays valid elsewhere. | `LP-113 VD-H3`. |
| VD-H4 | `ProxDM`'s keywords promote to one float type; the defaults keep Float64 when nothing is given. | `LP-113 VD-H4`. |
| VD-H6 | `epsilon_jacobian` moves the row scales to the host before multiplying the host Hessian. | `LP-113 VD-H6` (strict JLArrays). |
| VD-H8 | The batch factor of `denoising_gradient` is in the residual's element type. | `LP-113 VD-H8`. |
| VD-H9 | A parameter tree without a non-empty leaf returns its own (empty) cotangent before AD. | `LP-113 VD-H9`, `LP-113 Q32 review`. |
| VD-H10 | Decided here: `inputs.<ch>` of `implicit_factor_pullback` is `nothing` for a channel without an incoming point; its part of z₀'s cotangent is in `prior` alone, so `inputs` and `prior` partition it. | `LP-113 VD-H10`. |

VD-H5 (Reactant) and VD-H7 (not reproduced) were left out. Implemented by Codex (gpt-6.2-sol) in
`../Lenticulum.jl-codex` from the brief in `../Lenticulum.jl-Review-2026-12-06/q32/`. No package
outside VariationalDiffusion depends on it.

### Review of Q32

| reviewer | finding | right? | done |
|---|---|---|---|
| Gemini Hydrogen (agy, read-only), 1 | VD-H9's guard misses a tree of empty leaves, `(layer_1 = NamedTuple(),)` from a `Lux.Chain` of a parameter-free layer: `zero(nothing)` in DI | yes (`probes-opus/agy123.jl`, also for 2 and 3) | `_hasparams` recursive (`implicit.jl`); it also guards `implicit_pullback` and `ProxDM`'s pullback; `LP-113 Q32 review` (failed before) |
| agy 2 | a time matrix of width ≠ 1 and ≠ B is cut silently (wider) or throws `BoundsError` (narrower) | yes | `DimensionMismatch` (`_check_time_columns`, `analytic.jl`); `LP-113 Q32 review` |
| agy 3 | an empty batch returns the input's element type, a full one the promoted type | yes (Float32 against Float64) | `LP-113 Q32 review` |
| GLM-5.3 (vibe, probes), 1 | the same as agy 1, also through `denoising_gradient` and `implicit_pullback` (the brief of its second run named the nested case, so not independent) | yes (`p8-h9.jl`, passes after the fix) | as agy 1; `implicit_pullback` added to the test |

GLM stopped at its turn limit twice (many `grep` and `bash` calls refused in headless mode) and
did not reach VD-H10; the session checked H10 by reading the code and its test only.

## Q33 · ImplicitLayers, AlgebraicFactors, AdversarialFactors (2026-12-07)

The tests in each package's `test/lp113.jl` reproduced each defect on `68581afbf` before the repair
(Codex's report, `../Lenticulum.jl-Review-2026-12-06/q33/`, records the values before and after); GLM
re-ran each against the old code and saw it fail.

| ID | Repair | Regression test |
|---|---|---|
| IL-H1 | `_check_deq_input` throws a `DimensionMismatch` naming both lengths before any work, in every entry that builds the joint vector (both `_solve_state` methods, `solve_input`, the DI solve, the ForwardDiff HVP). | `LP-113 IL-H1`: too long and too short, with `AutoForwardDiff`, `AutoZygote` and `nothing`. |
| IL-H2 | Decided here: a `ReentrantLock` in each `KrylovSystem` around the use of its DI preparation and preconditioners (a saved pullback called from several tasks serialises its Krylov solves; per-call preparation would cost a fresh preparation per cotangent). `deq.md` says so. | `LP-113 IL-H2`: 64 cotangents × 8 rounds on 8 threads equal to the serial ones; `@test_skip` on one thread. |
| IL-H7 | Without parameters `_joint_vector` takes the input's element type and device (`vec(float.(x))` for arrays; `float(eltype(x))` for tuples and scalars). | `LP-113 IL-H7` (strict JLArrays), with the review's cases. |
| IL-H8 | `flow_logdet` evaluates every finite-difference probe at the state of its base evaluation (`_LogdetField`), and only the base evaluation advances the state; the SciML divergence path likewise. `test/sciml_state.jl` now counts one state update per base-and-probe pair. | `LP-113 IL-H8`: Δ = tr(A)(t₁ − t₀) to 1e-8, as the c = 0 control (before: 5.6e6 against −0.9). |
| AF-H1 | A polynomial site whose input Jacobian lacks full column rank is marked improper (`GaussianBelief(h, Λ, true)`). | `LP-113 AF-H1`: five seeds of a rank-deficient Θ; a full-rank case against its closed form. |
| AF-H2 | The degree-one game's log-determinant is `logabsdet` through `_host_spectral` on every array type (no `svdvals`, which has no Dual method). | `LP-113 AF-H2`: ForwardDiff through the JLArray path equals the CPU gradient; Float32 stays Float32. |
| AF-H3 | An incoming Gaussian precision is checked for symmetry and PSD on the host up to √eps(T)·‖Λ‖ (after scaling by its largest entry) and symmetrised before use; clearly asymmetric or indefinite ones are still refused. | `LP-113 AF-H3`: the two roundoff cases accepted, two clear ones refused, the JLArray case. |
| ADV-H1 | `RatioFactor`'s logits come from an `accumulate` that threads the Lux state, without mutation, in the network's element type. | `LP-113 ADV-H1`: ForwardDiff and Zygote gradients of `local_free_energy` and `reweight` against central differences; Float32 weights. |
| ADV-H2 | `NoiseSource.local_free_energy` treats a `TrivialBelief` message as absent. | `LP-113 ADV-H2`: the three absent forms equal −H(N(0, I₂)). |

IL-H3, IL-H4, IL-H6 (not reproduced) and IL-H5 (needs CUDA) were left out, and so was the Zygote path of
`outcome_logprobs` (LT-C2), now Q38. Implemented by Codex (gpt-6.2-sol) in `../Lenticulum.jl-codex` from
the brief in `../Lenticulum.jl-Review-2026-12-06/q33/`. AdversarialFactors' test environment gained
ForwardDiff and Zygote. No package on the three paths depends on these three.

### Review of Q33

| reviewer | finding | right? | done |
|---|---|---|---|
| Gemini Hydrogen (agy, read-only), 1 | IL-H7: with empty parameters a Tuple or scalar Float32 `x` still widens to Float64 | yes (the new `LP-113 IL-H7` assertions failed: `Vector{Float64}`, `eltype(z) == Float64`) | `float(eltype(x))` when θ is empty |
| agy 2 | IL-H7: a matrix `x` with empty parameters gives a matrix joint variable, where it gave a vector before | yes for the shape (`Matrix` against `Vector`); the outer ForwardDiff derivative it predicted to break came out right | `vec`; both in `LP-113 IL-H7` |
| GLM-5.3 (vibe, probes), 1 | the same as agy 1 (Tuple) | yes | as agy 1 |

GLM verified the nine repairs with probes that fail without them, and stopped at its turn limit (100)
with its answer file complete; four tool calls were refused (the file reader once, the shell three
times), Julia ran.

## Q37 · SQUAREM's limits left by the review of Q30b (2026-12-07)

Codex's review of Q30b (`../Lenticulum.jl-Review-2026-12-06/q30/REVIEW-q30b-from-codex.md`, findings 1,
3 and 5, with its probes in `review-q30b/`) left three limits of the accelerated EM. Each was
reproduced by a test in MyceliumLearning's `test/lp113.jl`, testset `LP-113 Q37`, before the repair
(3 failed and 1 errored on `731bcc84d`; the error, scalar indexing, stopped the testset before the
third case).

| limit | Repair | Regression test |
|---|---|---|
| Float32 leaf next to a Float64 leaf comes back Float64; a frozen leaf in a mixed cluster too (`-0.0` → `0.0`) | The extrapolation works leaf by leaf: `r`, `v` broadcast on each leaf, the norms combined over the leaves, α converted to each leaf's element type; a leaf with `r` and `v` zero is returned as it was. The flat vector and `_dense` are gone. | `LP-113 Q37` (1): plain and accelerated, the frozen `Float32[-0.0]` and a learnable Float32 leaf beside a Float64 one keep their types and the `-0.0` |
| host and device leaves in one graph: SQUAREM scalar-indexes | the same (no concatenation) | `LP-113 Q37` (2): a `Vector{Float32}` and a `JLArray` leaf under `allowscalar(false)`; the cycle lands on the minimum (α = −2) on both |
| after a rejected extrapolation the next E-step starts from the rejected point's messages | Decided here: copy the store's message vectors (`_em_snapshot`, beliefs are replaced and never changed in place, so pointers suffice) before the extrapolated E-step, and put them back on the fallback to θ₂, with an `AndersonSchedule`'s memory for the store; a copy of two pointer vectors per cycle, against an E-step per rejection for a rerun. Only a `MessageStore` is restored. | `LP-113 Q37` (3): one sweep per E-step, the extrapolated M-step throws; the cavity the next plain M-step sees equals plain EM's (before: 1.0 against −0.5) |

### Review of Q37

Codex (`gpt-6.2-sol`, medium, with probes; `../Lenticulum.jl-Review-2026-12-06/q37/REVIEW-from-codex.md`,
`probes/`), given the diff and the requirement:

| finding | right? | done |
|---|---|---|
| 1. the summed squares underflow (Float32 1e-30) or overflow (1e20) where ‖r‖/‖v‖ = 2 is representable; the cycle falls back to θ₂ | yes, a regression against `LinearAlgebra.norm` of the flat vector | leaf norms scaled by their largest entry, combined with `hypot`; `LP-113 Q37` (failed on the first version: 1.25f-31 and 2.5f19 against 0) |
| 2. `2θ₁` overflows for an unchanged leaf at `floatmax`, which becomes `-Inf` | yes | `v = (θ₂ − θ₁) − r`; same testset (failed: `-Inf`) |
| 3. a changing `SubArray` leaf comes back as a `Vector` | right, not a defect: the flat vector's `_dense` did the same, and a new point cannot stay a view | recorded in `em.md` |
| 4. a caller's wrapping store is not restored | right, as documented | recorded in `em.md` |
| 5. dropping Anderson's memory makes the next sweep differ from plain EM's (0.25 against −2.0) | yes | the memory is copied and put back; `LP-113 Q37` (failed on the first version: `KeyError`, no memory) |
| 6. the mixed-cluster test's Float32 leaf never moves (its variable had no observation) | yes | an observation of `:x` added; the test checks the leaf moved |

## Not done

The medium and low findings (documents 01–06) are triaged in [[LP-114 Medium and low findings of the Gemini Neon review|LP-114]] (Q35). The GPU-only claims were checked
with JLArrays, not CUDA. The probes of the high findings ran against `667211be5`, before this
note's fixes.
