#problem

> **Status: open (2026-12-28).** The points of the open GitHub issues #32–#42, #44 and #45, checked on
> `origin/master` (`54fee5d60`; no `.jl` file of a package's `src/`, `ext/` or `test/` changed up to `e8ec37ad7`). The issues were written on 2026-12-04 against `667211be5` from Gemini 4 Neon's review;
> their points are the findings triaged in [[LP-113 Findings of the Gemini Neon review of 2026-12-04|LP-113]]
> and [[LP-114 Medium and low findings of the Gemini Neon review|LP-114]]. **149 points: 127 corrected,
> 13 still hold (some only in part), 7 not reproduced, 2 need a GPU or Reactant.** Of the 13: 1 returns a
> wrong result without an error, 6 crash, 2 are about performance, 4 are cosmetic (gates, display, notes).
> The table and the reproductions are the state of `54fee5d60`. **Since then R1 to R8 are corrected** (2026-12-28; "Corrected" below); R9 to R13 are open.
> Related: [[Backlog Q Quality and Engineering]].

> Sources: GitHub issues #32–#42, #44, #45 of MathStruct/Lenticulum.jl; [[LP-113 Findings of the Gemini Neon review of 2026-12-04|LP-113]] and
> [[LP-114 Medium and low findings of the Gemini Neon review|LP-114]]; the probes below, run at `54fee5d60`
> (Julia 1.13.1, device arrays as JLArrays with `allowscalar(false)` and
> `lib/LenticulumCore.jl/test/support/strict_jlarrays.jl`).

## How far the evidence goes

A point marked "corrected" rests on the commit and the test named in its row. The test was not run again
against the old code, and the issue's own snippet was rerun only where the row says "rerun". The suites
that hold these tests were run here (`Pkg.test()` with `LENTICULUM_DEVICE_TESTS=true`): those of ImplicitSolvers, LenticulumCore,
Mycelium, MyceliumLearning, VariationalDiffusion, ImplicitLayers, AlgebraicFactors and AdversarialFactors
pass. Lenticulum's stops in `test/hypergradient.jl` (row L9, no issue point; see "Found on the way"), so
its `lp113.jl`, `lp114.jl` and `lp114_slow.jl` were run by themselves and pass (6186 of 6186).
Rows marked "read" rest on reading. No CUDA, no Reactant.

## Corrected (2026-12-28)

Each test is in `test/lp125.jl` of the package and fails on the code of `3f67d71a1`. Reviewed by Gemini (L-007, "merge after corrections"); its findings are below.

| point | what was done | package |
|---|---|---|
| R1 | The step is computed with the shift above the smallest eigenvalue as the unknown, so that no denominator cancels, and the hard case is recognised by the gradient's part along the lowest eigenvectors and not by a probe. The 66 of 2000 had the same cause: of 20000 random $3\times3$ draws, of which the indefinite ones were solved, 2569 `Float32` steps were worse than the `Float64` reference by more than 1 % before and 4 after, 75 went uphill before and none after. The 4 come from the eigendecomposition: $\lVert H\rVert$ is 2e6 to 3e8 times the lowest eigenvalue there, which `Float32` then returns wrong; with an exact eigendecomposition rounded to `Float32` the step loses at most 3e-7 (table in PR 272). On 1800 problems with a known minimiser, built in `BigFloat`, 600 of them hard cases, the model value is within $50\epsilon(\lVert g\rVert\Delta+\lVert H\rVert\Delta^2)$ of the minimum in both types. With a singular positive semidefinite $H$ the step is now the minimiser of least norm, no longer one pushed to the boundary | ImplicitSolvers |
| R2 | Times on the host go to the device of $x$, in its element type, for the network as for $\alpha$ and $\sigma$ | VariationalDiffusion |
| R3 | Two clamps with equal values whose partials agree up to rounding, each by itself, are one clamp; before, a rounding difference in the partials was a contradiction. Partials that differ stay refused, with an error that names the reason: any change of the parameter makes the clamps contradict each other, so there is no derivative, and either answer would be wrong without a word ([[messages]]) | Mycelium, LenticulumCore |
| R4, R5 | The host argument moves to the device of the other | LenticulumCore |
| R6 | The entries are read on the host; a `Diagonal` device precision converts too | LenticulumCore |
| R7 | Integer inputs are floated, as on the host; the Jacobian for an empty input is a device matrix without columns | LenticulumCore |
| R8 | A `Symmetric` device precision prints as `Symmetric(…)` | LenticulumCore |

**Found with L13, not a point of the issues.** A ForwardDiff dual equals a number only if its partials are zero too, so `l == -Inf` is false for an excluded state whose log-probability has partials. The derivative of `variable_entropy` was then `NaN`, and so were those of the entropy of ordinal outcomes, of
`_logaddexp`, and of the normal law truncated at infinity (tested; the entropy of bivariate Poisson outcomes has the same line, changed by reading); refusals of disjoint supports did not trigger under differentiation. All such comparisons in Mycelium and Lenticulum now ask `_isimpossible` (`isinf(l) && l < 0`). The particle weights in `sampler.jl` of VariationalDiffusion and `ratio.jl` of AdversarialFactors followed after the review. Left: `toric.jl` of AlgebraicFactors (PR 265).

### Review L-007 (Gemini, of `0c261557e`)

All three findings reproduced; each has a test in `lp125.jl` that fails on `0c261557e`. `NoiseBlocks` passed on CUDA in the review (37 of 37, not run here).

| finding | what was done |
|---|---|
| 1. With $\lambda_{\min}<0$ and a tiny part of $g$ along the lowest eigenvector the shift underflowed, and the step stayed inside the ball | Right. Where the shift is below rounding beside the next gap, the step is completed to the boundary against that part of $g$. Found with it: `norm` is wrong by 11 % for one `Float32` number of 3e-23, whose square is subnormal; the function now scales first |
| 2. One pooled size of the partials let a large one cover a difference in another | Right. Each partial of each coordinate and order is compared by itself, relative to the two (`sqrt(eps)`), without an absolute floor. The price: zero against rounding is refused, with the error of R3 |
| 3. `== ±Inf` was left in `ratio.jl:139`, `sampler.jl:220` and `toric.jl:152` | Right. The first two are corrected; `toric.jl` is left to PR 265 |

## The most serious points that held at `54fee5d60`

1. **R1, IS-H2 (wrong result).** The `Float32` trust-region step goes uphill.
2. **R2, VD-H7 (crash).** `NoiseBlocks` does not work on device arrays.
3. **R3, ML-H7 (crash).** Two clamps with equal values and different partials are "contradictory".
4. **R4, #34 (crash).** `gauss_newton_metric` with a device metric and a host Jacobian, or the reverse.
5. **R5, #34 (crash).** The covariance of a `SampleBelief` with device weights and host samples.
6. **R6, #34 (crash).** `as_distribution(b; univariate = true)` of a device belief.
7. **R7, #34 (crash).** The device AD rules for an integer input, and for an empty one (`Any[]`).
8. **R9, INF-H1 (gate).** No CI job runs the device tests of ImplicitLayers.
9. **R8, #34 (display).** A device belief with a `Symmetric` precision cannot be printed.
10. **R12, INF-M4 (gate).** Ten benchmark keys have no measured noise.

R4 to R6 mix host and device arguments; no message path of the library was shown to produce such a mix.

## Reproductions

**R1 (#32, IS-H2).** LP-113 records the uphill sign as not reproduced. It does reproduce:

```julia
using ImplicitSolvers, LinearAlgebra
g, H = Float32[-2f8, 0], Float32[-1f8 0; 0 2f8]
p = ImplicitSolvers._exact_tr_step(g, Symmetric(H), 1f0)   # [-1.0, 0.0]
dot(g, p) + dot(p, H * p) / 2                              # +1.5f8; the minimiser [1, 0] gives -2.5f8
```

`_exact_tr_step` (`descent.jl`) still takes `sqrt(eps(λmin))`, the spacing at `λmin`, not `eps` of the type.
At `λmin = -1e8` the probe shift is $2.8\cdot10^8$, the case is taken for the hard case, and the multiple of
the eigenvector is chosen without looking at the model. The issue's `Float64` example gives a step that is
worse by $2\cdot10^{-9}$ only, with a negative model value. On random $3\times3$ indefinite problems with
entries from $10^{-3}$ to $10^8$, 66 of 2000 `Float32` steps were worse than a `Float64` reference by more
than 1 % (none uphill), and 0 of 2000 in `Float64`; the cause of those 66 was not separated from `Float32`
rounding. In `_trust_columns!` a step with a negative predicted decrease counts as "noisy" and is taken only
if the residual falls, by reading; no solve that ends at a wrong point was constructed.

**R2 (#39, VD-H7).** LP-113 records it as not reproduced, apart from the `device = (to, back)` route.

```julia
s = VPSDE()
struct Lin <: LuxCore.AbstractLuxLayer end
(::Lin)((x, t), ps, st) = (x .* 0.5f0, st)
p = NoisePredictor(Lin(), s; blocks = NoiseBlocks([1:2, 3:3]))
VariationalDiffusion.score(p, JLArray(Float32[1, 2, 3]), [0.1f0, 0.5f0], (;), (;))
# ArgumentError: a host Vector{Float32} of size (3,) reached a JLArray kernel
```

`denoise` fails the same way; without `blocks` both work. `_coordwise` builds the levels on the host when
the times are on the host.

**R3 (#35, ML-H7).** `combine(DiracBelief(1.0), DiracBelief(ForwardDiff.Dual(1.0, 5.0)))` and the same with
two duals of partials 0 and 5 throw `ArgumentError: contradictory hard clamps`. LP-113 left this on purpose:
it is reached when two factors clamp a variable at one value with different slopes, where no single
derivative exists. The decision is not written into an implementation note.

**R4 (#34).** `gauss_newton_metric(SquaredNorm(JLArray(M)), J)` with a host `J`, and
`gauss_newton_metric(SquaredNorm(M), JLArray(J))` with a host `M`: "Scalar indexing is disallowed". With
both on the device it works.

**R5 (#34).** `belief_cov(SampleBelief([1.0 3.0; 2.0 4.0], JLArray([0.5, 0.5])))`: a host matrix reaches a
JLArray kernel. `belief_mean` works.

**R6 (#34).** `as_distribution(GaussianBelief(JLArray([1.0]), JLArray(fill(2.0, 1, 1))); univariate = true)`
(with ExponentialFamily loaded): "Scalar indexing is disallowed".

**R7 (#34).** With `DifferentiationInterface` and `ForwardDiff` loaded:
`LenticulumCore._gradient(AutoForwardDiff(), x -> sum(x) / 2, JLArray([1, 2]))` throws `InexactError:
Int64(0.5)`; `LenticulumCore._jacobian(AutoForwardDiff(), identity, JLArray(Float64[]))` returns `Any[]`.

**R8 (#34).** `repr(GaussianBelief(JLArray([1.0, 2.0]), Symmetric(JLArray([2.0 0.0; 0.0 1.0]))))`:
"Illegal conversion of a JLArray to a Ptr".

**R9 (#44, INF-H1).** `ImplicitLayers/test/runtests.jl` runs its device tests only with
`LENTICULUM_DEVICE_TESTS=true`. `Weekly.yml`'s `weekly` job does not set it, and `CI.yml`'s `device` job
does not list ImplicitLayers (read).

**R10 (#36, the minor point).** `vault/Energy-Based/Why Learned Relations Do Not Collapse.md` is now under
`vault/Relation Learners/`. The old path is in the warning of `MyceliumLearning/src/gradient.jl:332`, in
`ImplicitLayers/src/deq.jl:90`, `AlgebraicFactors/src/toric.jl:117` and `ImplicitLayers/test/lp022.jl:2`.

**R11 (#37, LT-L1).** `_RANK_MEMO_LOCK` (`Lenticulum/src/gaussian.jl:320`) is still one global lock, kept by
decision in LP-114; its cost was not measured, here or there (read).

**R12 (#44, INF-M4).** `benchmark/noise.toml` has no `_cached` or `_steady` key, so the budgeted keys of
`benchmark/thresholds.toml` use `default_noise` (read). Q49(a) is open: it needs a run on the CI runner.

**R13 (#45, INF-M6).** `VariationalDiffusion/src/cost.jl`, `proxdm_factor.jl` and `twisted.jl` have no note
beside them, and `backends.md` has no `backends.jl`. `check_notes.py` always exits 0, which its
documentation says.

## Which issues could be closed

- **Every point corrected or not reproduced:** #33, #38, #41, #42.
- **Closable if the recorded decisions are accepted:** #37 (R11; also the host initial parameters
  of LT-M16 for a device covariance).
- **Closable once the corrections above are merged:** #32 (R1), #34 (R4–R8), #35 (R3).
- **Open:** #36 (R10, one line of text; ML-M8 and ML-M14 are refused by name and
  stay `@test_broken`), #39 (VD-H5; R2 is corrected), #40 (IL-H5 needs a GPU), #44 (R9, R12), #45 (R13).

## Every point

| issue | point | state | evidence | severity |
|---|---|---|---|---|
| #32 | IS-H1 | corrected | Q29 `49f6f82c7`, `lp113.jl`, "LP-113 IS-H1" | wrong result |
| #32 | IS-H2 | held, **corrected** 2026-12-28 | see R1. Corrected by Q29 `49f6f82c7`: empty gradient, stationary PSD point, overflow of `norm(g)/Δ`, `BoundsError` (`lp113.jl`, "LP-113 IS-H2") | wrong result |
| #32 | IS-H3 | corrected | Q29 `49f6f82c7`, `lp113.jl`, "LP-113 IS-H3" | wrong result |
| #32 | IS-M1 | corrected | Q40 `272f1780c`, `lp114.jl`, "LP-114 IS-M1 …" | crash |
| #32 | IS-M2 | corrected | Q40 `272f1780c`, `lp114.jl`, "LP-114 IS-M2 …" (five testsets) | wrong result |
| #32 | IS-M3 | corrected | Q40 `272f1780c`, `lp114.jl`, "LP-114 IS-M3 …" | wrong result |
| #32 | IS-M4 | corrected | Q40 `272f1780c`, `lp114.jl`, "LP-114 IS-M4 …" | crash |
| #33 | LC-H1 | corrected | Q29 `49f6f82c7`, `lp113.jl`, "LP-113 LC-H1"; rerun: throws `ArgumentError` | wrong result |
| #33 | LC-H2 | corrected | Q29 `49f6f82c7`, `lp113.jl`, "LP-113 LC-H2"; rerun: gradients are zero | wrong result |
| #33 | LC-M1 | corrected | Q40 `272f1780c`, `lp114.jl`, "LC-M1 …" | wrong result |
| #33 | LC-M2 | corrected | Q40 `272f1780c`, `lp114.jl`, "LC-M2 …" | wrong result |
| #33 | LC-M3 | not reproduced | LP-114 (probe at `fc7799793`); not rerun | crash |
| #33 | LC-M4 | not reproduced | LP-114 (probe at `fc7799793`); not rerun | crash |
| #34 | `scalarise` | corrected | Q29 `49f6f82c7`, `lp113.jl`, "LP-113 LC-H3" | crash |
| #34 | `show` of wrapped device precisions | held, **corrected** 2026-12-28 | R8. `Diagonal` and views print (Q29 `49f6f82c7`, `lp113.jl`, "LP-113 LC-H3") | cosmetic |
| #34 | `_nearly_symmetric`, `_symmetric_inv`, `_symmetric_logdet`, `_host_matrix` | corrected | Q48 `8e3564993`, `lp114.jl`, "Q48(a) wrapped device symmetric operations"; rerun on `Diagonal`, `Symmetric`, strided and stepped views, adjoint | crash |
| #34 | `logpartition` π | corrected | Q29 `49f6f82c7`, `lp113.jl`, "LP-113 LC-H3"; rerun: integer and mixed precisions agree with the host | crash |
| #34 | `_dense_inv` non-symmetric | corrected | Q40 `272f1780c`, `lp114.jl`, "LC-M5 …" | wrong result |
| #34 | DI extension: empty `u`, integer `u`, nested duals | held, **corrected** 2026-12-28 | R7. Nested duals: not reproduced | crash |
| #34 | ChainRules extension: `diag(dC)` | not reproduced | Zygote pullback of a device `Diagonal` covariance with a dense and a diagonal cotangent gives the right gradient (JLArrays) | crash |
| #34 | `gauss_newton_metric` without `_on_device` | held, **corrected** 2026-12-28 | R4 | crash |
| #34 | `SampleBelief` device weights, host samples | held, **corrected** 2026-12-28 | R5 | crash |
| #34 | ExponentialFamily extension, device beliefs | held, **corrected** 2026-12-28 | R6. `CategoricalBelief` and the multivariate Gaussian convert | crash |
| #35 | ML-H1 | corrected | Q30 `874ca676b`, `lp113.jl`, "LP-113 ML-H1" | wrong result |
| #35 | ML-H7 | held, **corrected** 2026-12-28 | R3. Corrected by Q30 `874ca676b`: `Dirac(Dual)` with a categorical, `NaN` point blocks (`lp113.jl`, "LP-113 ML-H7") | crash |
| #35 | ML-H2 | corrected | Q30 `874ca676b`, `lp113.jl`, "LP-113 ML-H2" | wrong result |
| #35 | ML-H6 | corrected | Q30 `874ca676b`, `lp113.jl`, "LP-113 ML-H6" | wrong result |
| #35 | ML-H8 | corrected | Q30 `874ca676b`, `lp113.jl`, "LP-113 ML-H8" | crash |
| #35 | ML-H9 | corrected | Q30 `874ca676b`, `lp113.jl`, "LP-113 ML-H9 …" | wrong result |
| #35 | ML-M1 | corrected | Q41 `db92aadcb`, `lp114.jl`, "ML-M1" | wrong result |
| #35 | ML-M6 | corrected | Q41 `db92aadcb`, `lp114.jl`, "ML-M6"; rerun: empty schedule | crash |
| #35 | ML-M2 | corrected | Q41 `db92aadcb`, `lp114.jl`, "ML-M2 …" | wrong result |
| #35 | ML-M3 | corrected | Q41 `db92aadcb`, `lp114.jl`, "ML-M3 …" | wrong result |
| #35 | ML-M4 | corrected | Q41 `db92aadcb`, `lp114.jl`, "ML-M4 …" | wrong result |
| #35 | ML-M5 | corrected | Q41 `db92aadcb`, `lp114.jl`, "ML-M5 …" | wrong result |
| #35 | ML-M10 | corrected | Q41 `db92aadcb`, `lp114.jl`, "ML-M10 …" | wrong result |
| #35 | ML-M11 | corrected | Q41 `db92aadcb`, `lp114.jl`, "ML-M11 …" | crash |
| #35 | ML-M12 | corrected | Q41 `db92aadcb`, `lp114.jl`, "ML-M12 …" | crash |
| #35 | ML-M13 | corrected | Q41 `db92aadcb`, `lp114.jl`, "ML-M13 …" | crash |
| #36 | ML-H5 | corrected | Q30 `874ca676b`, `lp113.jl`, "LP-113 ML-H5" | wrong result |
| #36 | ML-H3 | corrected | Q30 `874ca676b`, `lp113.jl`, "LP-113 ML-H3 …" | wrong result |
| #36 | ML-H4 | corrected | Q30 `874ca676b` and Q37 `fc7799793`, `lp113.jl`, "LP-113 ML-H4", "LP-113 Q37" | wrong result |
| #36 | ML-H10 | corrected | Q31 `668d3a376`, Lenticulum `lp113.jl`, "LP-113 ML-H10" | crash |
| #36 | ML-M7 | corrected | Q41 `db92aadcb`, `lp114.jl`, "ML-M7"; the added full fixed-point check has no failing input (LP-114) | wrong result |
| #36 | ML-M8 | corrected | Q41 `db92aadcb`, `lp114.jl`, "ML-M8 …"; plate and hybrid schedules are refused by name, their gradient stays `@test_broken` | crash |
| #36 | ML-M9 | corrected | Q41 `db92aadcb`, `lp114.jl`, "ML-M9" | crash |
| #36 | ML-M14 | corrected | Q41 `db92aadcb`, `lp114.jl`, "ML-M14 …"; `AutoZygote` is refused by name, the derivative stays `@test_broken` | crash |
| #36 | ML-M15 | corrected | Q41 `db92aadcb`, `lp114.jl`, "ML-M15 …" | wrong result |
| #36 | stale path in the LP-022 warning | **still holds** | R10 | cosmetic |
| #37 | LT-H4 | corrected | Q31 `668d3a376`, `lp113.jl`, "LP-113 LT-H4" | wrong result |
| #37 | LT-H5 | corrected | Q31 `668d3a376`, `lp113.jl`, "LP-113 LT-H5" | wrong result |
| #37 | LT-H6 | corrected | Q31 `668d3a376`, `lp113.jl`, "LP-113 LT-H6" | crash |
| #37 | LT-H9 | corrected | Q31 `668d3a376`, `lp113.jl`, "LP-113 LT-H9" (and Q47 `5b390948e` for blocks, `lp114.jl`) | crash |
| #37 | LT-H10 | corrected | Q31 `668d3a376`, `lp113.jl`, "LP-113 LT-H10" | crash |
| #37 | LT-H8 | corrected | Q31 `668d3a376`, `lp113.jl`, "LP-113 LT-H8" | wrong result |
| #37 | LT-H11 | corrected | Q31 `668d3a376`, `lp113.jl`, "LP-113 LT-H11" | crash |
| #37 | LT-M1 | corrected | Q42 `79166514d`, `lp114.jl`, "LT-M1 …" | crash |
| #37 | LT-M6 | corrected | Q42 `79166514d`, `lp114.jl`, "LT-M6 …" | crash |
| #37 | LT-M7 | corrected | Q42 `79166514d`, `lp114.jl`, "LT-M7 …" | crash |
| #37 | LT-M8 | corrected | Q42 `79166514d`, `lp114.jl`, "LT-M8 …"; the ForwardDiff part (M8d) not reproduced | wrong result |
| #37 | LT-M9 | corrected | Q42 `79166514d`, `lp114.jl`, "LT-M9 …" | crash |
| #37 | LT-M10 | corrected | Q39 `7da74e9ff`, `lp114.jl`, "LT-M10 …" | wrong result |
| #37 | LT-M11 | corrected | Q42 `79166514d`, `lp114.jl`, "LT-M11 …" (LT-M11d in `lp114_slow.jl`, not run here) | crash |
| #37 | LT-M12 | corrected | Q42 `79166514d`, `lp114.jl`, "LT-M12 …" | wrong result |
| #37 | LT-M13 | corrected | Q42 `79166514d`, `lp114.jl`, "LT-M13 …" | crash |
| #37 | LT-M14 | corrected | Q42 `79166514d`, `lp114.jl`, "LT-M14 …" | crash |
| #37 | LT-M15 | corrected | Q42 `79166514d`, `lp114.jl`, "LT-M15 …" | performance |
| #37 | LT-M16 | corrected | Q42 `79166514d`, `lp114.jl`, "LT-M16 …"; a device covariance still gives host initial parameters, by decision, as the other leaves | crash |
| #37 | LT-M17 | corrected | Q42 `79166514d`, `lp114.jl`, "LT-M17 …" | crash |
| #37 | LT-L1 | **still holds** (in part) | R11. `isequal` and no memo for fresh Jacobians: Q42 `79166514d` | performance |
| #38 | LT-H7 | corrected | Q31 `668d3a376`, `lp113.jl`, "LP-113 LT-H7" | crash |
| #38 | LT-H2 | corrected | Q31 `668d3a376`, `lp113.jl`, "LP-113 LT-H2" | performance |
| #38 | LT-M2 | corrected | Q42 `79166514d`, `lp114.jl`, "LT-M2 …" | wrong result |
| #38 | LT-M3 | corrected | Q42 `79166514d`, `lp114.jl`, "LT-M3 …" | wrong result |
| #38 | LT-M4 | corrected | Q42 `79166514d`, `lp114.jl`, "LT-M4 …" | wrong result |
| #38 | LT-M5 | not reproduced | LP-114 (probe at `fc7799793`); not rerun | crash |
| #39 | VD-H1 | corrected | Q32 `68581afbf`, `lp113.jl`, "LP-113 VD-H1" | wrong result |
| #39 | VD-H2 | corrected | Q32 `68581afbf`, `lp113.jl`, "LP-113 VD-H2" | wrong result |
| #39 | VD-H3 | corrected | Q32 `68581afbf`, `lp113.jl`, "LP-113 VD-H3" | crash |
| #39 | VD-H4 | corrected | Q32 `68581afbf`, `lp113.jl`, "LP-113 VD-H4" | crash |
| #39 | VD-H8 | corrected | Q32 `68581afbf`, `lp113.jl`, "LP-113 VD-H8" | wrong result |
| #39 | VD-H5 | GPU (Reactant) | not run; `_ew` still calls `vec` on the model's output (`ext/VariationalDiffusionReactantExt.jl:150`) | crash |
| #39 | VD-H6 | corrected | Q32 `68581afbf`, `lp113.jl`, "LP-113 VD-H6" | crash |
| #39 | VD-H7 | held, **corrected** 2026-12-28 | R2 | crash |
| #39 | VD-H9 | corrected | Q32 `68581afbf`, `lp113.jl`, "LP-113 VD-H9", "LP-113 Q32 review" | crash |
| #39 | VD-H10 | corrected | Q32 `68581afbf`, `lp113.jl`, "LP-113 VD-H10" | wrong result |
| #39 | VD-M14 | corrected | LP-113 `d4632db90`, `test/jet.jl` | cosmetic |
| #39 | VD-M1 | corrected | Q43 `b22f27119`, `lp114.jl`, "VD-M1 …" | wrong result |
| #39 | VD-M2 | corrected | Q43 `b22f27119`, `lp114.jl`, "VD-M2 …" | wrong result |
| #39 | VD-M6 | corrected | Q43 `b22f27119`, `lp114.jl`, "VD-M6 …" | wrong result |
| #39 | VD-M7 | corrected | Q43 `b22f27119`, `lp114.jl`, "VD-M7 …" | wrong result |
| #39 | VD-M15 | corrected | Q43 `b22f27119`, `lp114.jl`, "VD-M15 …" | wrong result |
| #39 | VD-M3 | corrected | Q43 `b22f27119`, `test/reactant/runtests.jl` (not run here) | performance |
| #39 | VD-M4 | corrected | Q43 `b22f27119`, `test/reactant/runtests.jl` (not run here) | wrong result |
| #39 | VD-M5 | corrected | Q43 `b22f27119`, `lp114.jl`, "VD-M5 …" | wrong result |
| #39 | VD-M8 | corrected | Q43 `b22f27119`, `lp114.jl`, "VD-M8 …" | wrong result |
| #39 | VD-M9 | corrected | Q43 `b22f27119`, `lp114.jl`, "VD-M9 …" | performance |
| #39 | VD-M10 | corrected | Q43 `b22f27119`, `lp114.jl`, "VD-M10 …" | performance |
| #39 | VD-M11 | corrected | Q43 `b22f27119`, `lp114.jl`, "VD-M11 …" | crash |
| #39 | VD-M12 | corrected | Q43 `b22f27119`, `lp114.jl`, "VD-M12 …" | crash |
| #39 | VD-M13 | corrected | Q43 `b22f27119`, `lp114.jl`, "VD-M13 …" | wrong result |
| #40 | IL-H1 | corrected | Q33 `731bcc84d`, `lp113.jl`, "LP-113 IL-H1" | wrong result |
| #40 | IL-H8 | corrected | Q33 `731bcc84d`, `lp113.jl`, "LP-113 IL-H8" | wrong result |
| #40 | IL-H2 | corrected | Q33 `731bcc84d`, `lp113.jl`, "LP-113 IL-H2" | wrong result |
| #40 | IL-H3 | not reproduced | LP-113 (probe at `667211be5`); not rerun | crash |
| #40 | IL-H4 | not reproduced | LP-113 (probe at `667211be5`); not rerun | crash |
| #40 | IL-H5 | GPU | JLArrays has no LU at all, so the `lu(J')` claim cannot be judged; a `SingularException` is still turned into an `ArgumentError` (`ImplicitLayersGPUArraysCoreExt.jl:9-17`, read) | crash |
| #40 | IL-H6 | not reproduced | LP-113 (host and JLArrays at `667211be5`); not rerun | crash |
| #40 | IL-H7 | corrected | Q33 `731bcc84d`, `lp113.jl`, "LP-113 IL-H7" | wrong result |
| #40 | IL-M1 | corrected | Q44 `174129b63`, `lp114.jl`, "LP-114 IL-M1 …" | wrong result |
| #40 | IL-M2 | corrected | Q44 `174129b63`, `lp114.jl`, "LP-114 IL-M2 …" | wrong result |
| #40 | IL-M3 | corrected | Q44 `174129b63`, `lp114.jl`, "LP-114 IL-M3 …" | wrong result |
| #40 | IL-M4 | corrected | Q44 `174129b63`, `lp114.jl`, "LP-114 IL-M4 …" | crash |
| #40 | IL-M5 | corrected | Q44 `174129b63`, `lp114.jl`, "LP-114 IL-M5 …" | wrong result |
| #40 | IL-M6 | corrected | Q44 `174129b63`, `lp114.jl`, "LP-114 IL-M6 …" | cosmetic |
| #40 | IL-M7 | corrected | Q44 `174129b63`, `lp114.jl`, "LP-114 IL-M7 …"; the widening of `Float32` duals not reproduced | wrong result |
| #41 | AF-H1 | corrected | Q33 `731bcc84d`, `lp113.jl`, "LP-113 AF-H1" | wrong result |
| #41 | AF-H2 | corrected | Q33 `731bcc84d`, `lp113.jl`, "LP-113 AF-H2" | crash |
| #41 | AF-H3 | corrected | Q33 `731bcc84d`, `lp113.jl`, "LP-113 AF-H3" | crash |
| #41 | AF-M1 | corrected | Q44 `174129b63`, `lp114.jl`, "AF-M1 …" | crash |
| #41 | AF-M2 | corrected | Q44 `174129b63`, `lp114.jl`, "AF-M2 …"; the tie at uniform logits not reproduced | crash |
| #41 | AF-M3 | corrected | Q44 `174129b63`, `lp114.jl`, "AF-M3 …" | wrong result |
| #41 | AF-M4 | corrected | Q44 `174129b63`, `lp114.jl`, "AF-M4 …" | crash |
| #41 | AF-M5 | corrected | Q44 `174129b63`, `lp114.jl`, "AF-M5 …" | wrong result |
| #41 | AF-M6 | corrected | Q44 `174129b63`, `lp114.jl`, "AF-M6 …" | crash |
| #41 | AF-M7 | corrected | Q44 `174129b63`, `lp114.jl`, "AF-M7 …" | cosmetic |
| #42 | ADV-H1 | corrected | Q33 `731bcc84d`, `lp113.jl`, "LP-113 ADV-H1" | crash |
| #42 | ADV-H2 | corrected | Q33 `731bcc84d`, `lp113.jl`, "LP-113 ADV-H2" | wrong result |
| #42 | ADV-M1 | corrected | Q44 `174129b63`, `lp114.jl`, "ADV-M1 …" | wrong result |
| #42 | ADV-M2 | corrected | Q44 `174129b63`, `lp114.jl`, "ADV-M2 …" | wrong result |
| #42 | ADV-M3 | corrected | Q44 `174129b63`, `lp114.jl`, "ADV-M3 …" | crash |
| #42 | ADV-M4 | corrected | Q44 `174129b63`, `lp114.jl`, "ADV-M4 …" | crash |
| #42 | ADV-M5 | corrected | Q44 `174129b63`, `lp114.jl`, "ADV-M5 …" | crash |
| #42 | ADV-M6 | corrected | Q44 `174129b63`, `lp114.jl`, "ADV-M6 …" | crash |
| #44 | INF-H1 | **still holds** (in part) | R9. `ImplicitSolvers` is in all four jobs (LP-113 `d4632db90`) | cosmetic |
| #44 | INF-H2 | corrected | LP-113 `d4632db90` and Q45 `1724953ef`, `tools/test/type_audit.jl` | wrong result |
| #44 | INF-M1 | corrected | Q45 `1724953ef`, by reading `Slow.yml` (LP-114) | cosmetic |
| #44 | INF-M2 | corrected | Q45 `1724953ef`, by reading `Docs.yml` (LP-114) | cosmetic |
| #44 | INF-M3 | corrected | Q45 `1724953ef`, by reading `gpu/benchmarks.jl` (not run) | performance |
| #44 | INF-M4 | **still holds** | R12 | performance |
| #44 | INF-M8, L1, L2 | corrected | Q45 `1724953ef` (LP-114); `gpu/GPU.yml` is commented out | cosmetic |
| #45 | INF-H4 | corrected | LP-113 `d4632db90`, no test; `inventory_version` is gone from `docs/` | wrong result |
| #45 | INF-H5 | corrected | LP-113 `d4632db90`, no test of its own | cosmetic |
| #45 | INF-H6 | corrected | LP-113 `d4632db90` and Q35 `835195fbd`; the table's one `to add` row (Q6) is open in fact. "Julia 1.13.4" is **not** an error: the CI log of run 45453115987 shows 1.13.4 | cosmetic |
| #45 | TH-H1 | corrected | LP-113 `d4632db90`, `RQ-001` (read) | cosmetic |
| #45 | TH-M1 | corrected | Q46 `f6b91e84b` (LP-114) | cosmetic |
| #45 | INF-M5 | corrected | Q45 `1724953ef`, `docs/site/tests/test_tooling.py`; `QUARTZ_REF=main` is kept by decision and printed | cosmetic |
| #45 | INF-M6 | **still holds** (in part) | R13. Table aliases and package roots: Q45 `1724953ef`, `test_tooling.py` | cosmetic |
| #45 | INF-M7 | corrected | Q45 `1724953ef`, `test_tooling.py` | crash |

Source issues and ids are the issues' own; #34 has no ids, its rows name the item. "Q…" is the backlog row of the
commit. Test files are those of the point's package (`lib/<Pkg>.jl/test/`).

## Found on the way

`lib/Lenticulum.jl/test/hypergradient.jl:57` ("hypergradient against repeated fits (random)", seed 1, the call
without `ad`, `tol = 1e-4`) errors here, in the suite and alone: `ArgumentError: hypergradient: ps is not a
minimum of the free energy`, eigenvalue $-7.4\cdot10^{-5}$. Run at `54fee5d60` with two threads. Whether it
fails in CI or on another machine was not checked. It is no point of these issues and was not examined
here; it is finding 93 of LP-124, corrected in PR 268.
