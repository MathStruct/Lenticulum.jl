#problem

> **Status: worked on (2026-12-27).** 93 findings, each corrected or stated as a limit. Reviews of the work that was merged while no other model family was available. The findings on orbits and evidence are corrected, and each has a regression test (`lib/VariationalDiffusion.jl/test/lp124_review.jl`).
> The others are for the sessions that wrote the work. They count as claims until a test reproduces them, except where the table says "checked".
> Related: [[Status]], [[orbits]], [[implicit_factor]], [[edge_gates]], [[normal_gamma]], [[trajectory]], [[kalman]], [[grouped]].

> Sources: reviews by Codex (gpt-6.2-sol) and Gemini (Neon) on 2026-12-26 at `56a7fa885`, read-only. Codex ran code. Gemini saw the notes and the Lean statements without proofs, and ran nothing.

## Corrected: orbits (F34, F48–F50, F57, F58) and evidence (F33, F47, Q54)

| # | finding (Codex) | what was done |
|---|---|---|
| 1 | Strong evidence near the centre of a circle gives a ring where the answer is one narrow peak: variance 0.101 instead of 0.016 | The Gaussians along the orbit are used only while the evidence hardly moves them off it. Beyond that the answer is a single Gaussian if the energy there is nearly quadratic, and otherwise the call is refused ([[orbits]] §5) |
| 2 | A direction with vanishing curvature, as at the minimum of $t^4$, gets a variance of 333333 instead of 0.34 | Refused, if the curvature changes by more than a quarter over the distance by which the answer can be off |
| 3 | A coordinate that no rotation moves can make the count of a body's symmetries fail | Lengths are compared with the part of the answer that the rotations move |
| 4 | A generator scaled by 0.01 is not seen in Float32, and the valid torus is refused | Every generator is scaled to one size first |
| 5 | Mean and covariance along an orbit are not exact for coordinates that vanish at the answer and turn faster: 0.62531 instead of 0.625 | The number of Gaussians follows from the frequencies of all coordinates |
| 6 | A mixture message loses a branch whose weight is below the type's range, although dividing out the evidence makes it large again | The mixture keeps logarithms |
| 7 | Without a polarity, a mixture or a Gaussian that is flat in some directions is ignored | Both count as evidence: used where the solver can, refused where it cannot. With `evidence = :polarity` a partly flat Gaussian has no point and still counts as absent, as `factor.md` says |
| 8 | A finite precision that Float32 cannot hold becomes a hard clamp | Refused, if its square is infinite |
| 9 | Float32 parameters loosen the tolerance of a Float64 `MixtureProx` | The tolerance follows the state, since the iteration runs in the wider type |
| 10 | `local_free_energy` returns a number for a mixture, although the note says that it throws | It throws |

Codex and Gemini then read these corrections. What they found in them, reproduced before it was corrected; the tests are in `lp124_review.jl`:

- On two circles the strength of the evidence was judged for both at once, and an angle that the evidence leaves free made the test fail: valid queries were refused.
- The limit for the pull off the orbit was in widths only, so a stiff circle that hardly moves was refused, and a soft one 40 % off was accepted. It is now also in the size of the orbit, with limits from a comparison with quadrature.
- An answer exactly at the centre was not tested at all: variance 0.5 instead of 0.08.
- Finding 2 came back where every curvature is small, finding 3 for spheres and for the volume of a body, finding 4 in the algebra of the generators and in the average over the rotations that keep an answer.
- A mixture whose weights are all $-\infty$ became NaN; it is refused.

A second round by Gemini found more, again reproduced first:

- The pull off the orbit was one number for all circles, in units of the largest: a circle of radius 1 beside one of radius 10 got the variance 0.101 instead of 0.016, and two circles with a small pull each were refused. Every group of rotations is now judged alone, and every Gaussian against its own orbit.
- With one minimum and no orbit, the answer was replaced by a Gaussian at the minimum without the evidence: variance 0.5 where the answer with the evidence has 0.12.
- A rotation that the evidence breaks and one that it keeps can move an answer the same way, on a sphere or with a skewed basis of a torus; valid queries were refused. So were those in which the kept generator is scaled.
- Whether a generator moves an answer was measured against the whole state. A small circle beside a large one, or a sphere beside a large fixed coordinate, was lost in Float32.
- The matrix-free solver took the size of the curvature from one random direction. If that lay along the circle, the answer was dropped.

A second check by Codex, on 2026-12-27 at `cabc612b8`, found three more. All were reproduced:

- The result depended on the basis of the generators: with $A+B$ and $B$ instead of $A$ and $B$ the variance of finding 1 was 0.101 again. The generators are now separated first, and what the evidence keeps is found as a subspace of their span.
- In Float32 a circle of radius 0.1 beside one of radius 50 was lost: an error in one order of the generators, a variance of $10^6$ instead of 0.055 in the other. A movement now counts from an absolute size on, plus the rounding of the large coordinates, and every part of the answer is looked at separately.
- For the same reason a curve with the frequencies 1 and 2 got half its length in Float32.

While these were corrected, three more came up in the same code:

- One rotation that turns a small and a large circle together measured the pull on the small one by the size of both: variance 0.149 instead of 0.028. The call is now refused.
- Evidence that breaks one rotation weakly was not noticed in Float32 beside strong evidence that keeps another. Precisions are now compared pair by pair.
- At an answer on the axis of a rotation, the check of the symmetry compared rounding with rounding. It would have refused a valid query once the generator is a combination of the given ones.

Gemini read these corrections (ten findings, by reasoning alone). Reproduced and corrected: a mean off the axis by rounding was refused; small entries of a generator were set to zero, which bent it, and in Float32 almost parallel generators were lost;
a sphere and a circle in slightly turned coordinates were refused; a circle of size 0 was measured by the largest one. Not reproduced: a wrong average for generators of another scale (they are scaled before), and a refusal at an axis by rounding in the residual, for which the check now leaves room anyway.
Not corrected: one rotation of two circles in turned coordinates, where the pull is measured by the size of both ([[orbits]] §5), and an answer at the centre of a well so flat that the solver stops farther from the centre than the limit for a movement, about 0.003 in Float32.

Not a defect: rotations of frequency 1 and 5/4 (Codex). Its example gives the answer a curvature that the symmetry does not allow; Gemini gives the proof. Not reproduced: the refusal of a curved valley with `KrylovSolve` (Gemini); the search for the flat direction was made more careful anyway.
Known limits, not corrected: evidence symmetric about the centre with a flat well there, $t^4$ without `generators`, or beside a coordinate that is flatter still, two circles with a coupling so weak that the energy almost has a second symmetry (`@test_broken`), and, at the time of this review, the solver in Float32 under precise evidence (Q58 below).

## Lenticulum 1

11 to 21 are corrected in [PR 244](https://github.com/MathStruct/Lenticulum.jl/pull/244) by their author, with tests in `lib/Lenticulum.jl/test/lp124_library.jl`. Codex has read the corrections: the cases of 12 to 14 and 16 to 21 pass, 15 warns, 11 is partly corrected. 54 to 65 are open.

| # | finding (Codex) | where |
|---|---|---|
| 11 | `fit_edge_gates` reports convergence after the objective got worse: with a mean of $10^8$ the centred second moment is lost, and any increase counts as converged | `edge_gates.jl` |
| 12 | `gated_marginals` in Float32 returns variances 0 and 0.44 where both are 2/3 (data at $10^6$) | `edge_gates.jl` |
| 13 | The check that slabs are independent accepts a correlation of 0.9 if a third coordinate has a variance of $10^{10}$ | `edge_gates.jl` |
| 14 | `smooth_trajectory` in Float32 reports convergence and returns a trajectory with the objective 362 instead of 16: the last full step is not checked, and `cov`, `cross` and `logZ` belong to the start | `trajectory.jl` |
| 15 | The Kalman scan in Float32 loses half the information on a state without a warning: variance 1 instead of 0.5. The sequential method is right | `kalman.jl`, `_bgain` |
| 16 | Grouped damping rounds $1-$`damping` to Float32 before mixing with a Float64 message | `grouped.jl` |
| 17 | Grouped relations leave out empty entries of the state | `grouped.jl` |
| 18 | The evidence of one observation is wrong in Float32 (0.049 instead of 2.317), since the rounded mean enters the expected logarithms | `normal_gamma.jl` |
| 19 | A shape of $10^{-8}$ in Float32 becomes improper; `belief_mean` returns a mean for a shape up to 1/2, where none exists | `normal_gamma.jl` |
| 20 | `shared_normal_plate!` with no observations leaves a half built graph; `belief_logdensity` broadcasts one pair over several dimensions | `normal_gamma.jl` |
| 21 | The reverse rule of `_flatten_active` accepts a cotangent that is too long; the note says that all host trees have the rule, which leaves out a first leaf that is a view or `Diagonal` | `LenticulumCoreChainRulesCoreExt.jl`, [[parameter_tree]] |

Added on 2026-12-27, from Codex's review of L5, I37 and Q14 at `37b34d709`:

| # | finding (Codex) | where |
|---|---|---|
| 54 | L5: with `adjoint = :implicit` and a straight-through factor the gradient is the surrogate, 2.09 instead of 0.09, and the report says `surrogate = false`. The note says that such factors always force a replay; with all couplings diagonal they do not | `gradient_semantics.jl`, `graph_adjoint.jl` |
| 55 | L5: `held` is empty where the mixed implicit driver or a scheduled replay falls back to fixed messages: -0.275 instead of -0.149 for `u.h` on the loopy fixture with one diagonal edge | `gradient_semantics.jl`, `graph_adjoint.jl` |
| 56 | L5: `train!` reports the semantics at the parameters before Nesterov's look-ahead, not where it differentiates | `train.jl` |
| 57 | I37: the bound of 2 % does not follow. The benchmark compares a message with itself, where a sweep compares the old with the new one, and it leaves out the reads on the side of the factors and `excluded_marginal` | `bench/typed_store.jl`, [[blocks]] |
| 58 | Q14: the 6 % and 4 % of dispatch cannot be attributed to the message store: runtime types are counted with them, and line 288 of `passing.jl` at that revision reads parameters | `bench/path_profiles.jl`, `path_profiles.md` |
| 59 | Q14: the shares are of the samples with a frame in `lib/`, not of the whole run, and allocation counts as garbage collection, since `gc_` is tested first | `bench/path_profiles.jl` |

From Codex's review of the corrections 11 to 21 at `196b196dc`; the inputs are in a [comment on PR 244](https://github.com/MathStruct/Lenticulum.jl/pull/244#issuecomment-8110983647):

| # | finding (Codex) | where |
|---|---|---|
| 60 | (15) The Float32 scan can still lose information without a warning: a variance of 1e-6 instead of 6.6e-7. Belongs to I51 | `kalman.jl` |
| 61 | (18) The evidence of several observations is wrong if the mean is large, in both types: 2.195 instead of 0.405 | `normal_gamma.jl` |
| 62 | (12) The centred mixture gives a coordinate without a gate the variance 65 instead of 1, at a mean of $10^8$ in Float32 | `edge_gates.jl` |
| 63 | (11) A small increase of the objective still counts as convergence | `edge_gates.jl` |
| 64 | (11) The odds of a gate lose the prior probability at a mean of $10^8$: 0.576 instead of 0.5 | `edge_gates.jl` |
| 65 | (14) After the last full step the report keeps the old objective: 1.5 where the returned trajectory has 0 | `trajectory.jl` |

## Corrected: Codex on pull requests 254 to 256

Codex read the first part of Q52 ([PR 254](https://github.com/MathStruct/Lenticulum.jl/pull/254)) and the corrections of 70 to 87 ([PR 255](https://github.com/MathStruct/Lenticulum.jl/pull/255), [PR 256](https://github.com/MathStruct/Lenticulum.jl/pull/256)) at `2d6673500`. It found nothing in Q52. Of 70 to 87 it calls 70, 85 and 86 partly cured, 76, 79 and 83 stated as limits, and the others cured;
72 to 75 and 81 to 84 it only read. The orchestrator's cases for 70 to 72, 77, 78, 80 to 82 and 84 give the right result or a refusal now. Four findings were left. The orchestrator ran all four on graphs, got wrong results or refusals, and corrected them; the tests are "LP-124, 88 to 90" in `hypergradient.jl` and "70" in `lp124_library.jl`.

| # | finding (Codex) | done |
|---|---|---|
| 88 | (83, 86) In `Float32` with ForwardDiff a parameter of the curvature $10^{-6}$ beside one of 1 counts as undetermined: two intercepts with the noise variances 1 and $10^6$. Codex expected a wrong response; on the graph it was an error, for a valid fit | the Hessian is scaled to a diagonal of ones before its rank is read. Below $5\cdot10^{-7}$ of the largest curvature a parameter still counts as undetermined in `Float32`: there it cannot be told from rounding |
| 89 | (85) A weak $\lambda$ passes the test of convergence at once, because its column was compared with the Hessian: the loop with 0.99 seen through a coefficient of $10^{-8}$ gives -8.6 instead of -100, without a warning, and in `Float64` with $10^{-12}$ too | with ForwardDiff each column is compared with itself |
| 90 | A `λ` of integers throws a `MethodError` | made floating point |
| 91 | (70) At extreme inputs only: the odds of a gate collapse again at $\mu=2^{130}$, where 256 bits do not hold the cancelling terms | the number of bits follows the size of the terms; right up to $\mu=2^{1000}$ |

Found by the slow tests on `master`, not by the review: **92**, the first part of Q52 broke the gradient of `free_energy` with Mooncake. The graph remembered under a lock that its edges had been checked, and Mooncake refuses the `try`/`finally` of `lock`: an error, no wrong number.
The check is now made once, when the graph is built; the test is the row `free_energy` of the slow AD matrix (`lib/Mycelium.jl/test/ad_matrix.jl`).

Found by the CI on `master`, not by a review: **93**, by differences (`ad = nothing`) `hypergradient` refused valid fits as saddles. The slope is itself a difference with the step $10^{-6}$, and was differenced again with the same step. That leaves $\epsilon F/10^{-12}$, about $10^{-4}$, in the Hessian, scaled to a diagonal of ones,
while an eigenvalue counted as negative from $-2\cdot10^{-6}$. The zero eigenvalue of the constant in the logits came out between $-1.5\cdot10^{-4}$ and $1.9\cdot10^{-4}$ on the first six seeds of the test, and four of them were refused; with ForwardDiff it is at most $3\cdot10^{-16}$ in size. The test asked seed 1 only, and that one depended on the processor:
code compiled for `haswell`, `znver3` and `cascadelake` gives $-7.386\cdot10^{-5}$, the number of the CI, and code for `znver4` passes seed 1 and refuses seeds 2, 4, 5 and 6 (Julia 1.13.4, `julia -C`). The numbers of threads (1 and 4) and the kernels of OpenBLAS change nothing that matters. So the same tree, with the same Julia and packages, passed on its pull request and failed on `master`.
Now second derivatives take the step $10^{-4}$, the error of the Hessian is measured by a second step, and what counts as zero follows from it ([[hypergradient]]). Sixteen seeds pass and agree with ForwardDiff to $10^{-7}$. Tests: the differences on all four seeds, the refusals without `ad`, and "LP-124, 93" in `hypergradient.jl`, a Hessian with the eigenvalue $\pm10^{-4}$ or 0.
Not reviewed by another model.

Left as a limit: in `Float32` a slope of `outer` along a free direction counts as rounding up to $3.5\cdot10^{-4}$ of its whole slope ([[hypergradient]]).

## Corrected: Codex on pull request 252 (L9), by Lenticulum 1 in [PR 256](https://github.com/MathStruct/Lenticulum.jl/pull/256)

The formula, its signs and transposes, the direct term, shared and frozen parameters and the change of `_pin_coordinates` are right. The orchestrator ran 81 to 84 and the derivatives in 87 on small graphs at `431c87c08` (Julia 1.13.1, on the CPU) and got what Codex describes; 85, 86 and the rest of 87 are confirmed by reading the code only.
Relations are $y=Ax+b+\mathcal N(0,1)$ with $A$ frozen unless said otherwise.

| # | finding (Codex) | where |
|---|---|---|
| 81 | The order of the entries of `ps` matters: the active indices are those of `ps`, the gradient comes in the order of the graph. Two independent intercepts with `ps = (f2, f1)` are refused as a saddle; in the order of the graph the result is right. With `f1` frozen the zero gradient of `f1` is read for `f2` | `hypergradient.jl` |
| 82 | A point that is no minimum passes: a learned noise on a perfectly predicted observation has the slope -1/2 and the curvature 0. The part of the slope along the directions that are left out is not looked at, and `step` is 0 | `hypergradient.jl` |
| 83 | In Float32 the differences (`ad = nothing`, the default) refuse a fit that is exact and well conditioned: one intercept with unit noise. ForwardDiff gives the right 1 in Float32 | `hypergradient.jl` |
| 84 | Couplings change the result without a word: behind a straight-through factor with the slope 2 the response is -2 instead of -1, with a detached data edge 0 instead of -1. Factors held at their messages are taken as well | `hypergradient.jl` |
| 85 | The derivatives of the messages can be unconverged where the messages have converged: $m\leftarrow0.99m+\lambda$ at $\lambda=0$. The symmetry of the Hessian does not test the mixed block, nor anything with one parameter. The error message suggests damping, which cannot be passed | `hypergradient.jl` and its note |
| 86 | One global scale for rank, step and free directions: an outer objective with the slope $10^{-5}$ along a free direction is accepted, and a large parameter hides that a small one is far from its minimum | `hypergradient.jl` |
| 87 | `_plogp` at 0: ForwardDiff gives the slope -43.7 (Float32) or -354.2, Zygote 0 for a number and the same slopes for a broadcast. At extreme inputs only: `NaN` for BigFloat, and the entropy of the Poisson likelihood still has `x * log(x)` | `gaussian_belief.jl`, `likelihood.jl` |

## Corrected: Gemini on pull request 253 (Q17)

The comparison with the solvers of other packages is fair, and its conclusion stands. Ten points; the orchestrator corrected these in the notes: what the counts leave out, how many systems and matrices there were, that the solutions for the indefinite matrix were not checked,
the accuracy of FiniteDifferences.jl in `Float32` at large arguments, and that `_cg` throws with duals in the matrix only (run again; no caller in the library does this). The scripts are unchanged. Not taken over: points on overheads that change no conclusion.

## Corrected: Codex on pull requests 249 and 250, by Lenticulum 1 in [PR 255](https://github.com/MathStruct/Lenticulum.jl/pull/255)

54 to 59 and 61 to 65 are corrected in [PR 249](https://github.com/MathStruct/Lenticulum.jl/pull/249), 15 and 60 in [PR 250](https://github.com/MathStruct/Lenticulum.jl/pull/250) (I51). In the cases that were reported, the results are right now. Codex read both and found the following.
The orchestrator ran 70 to 73 and 76 to 80 again on `f82510880` (Julia 1.13.1, on the CPU) and got the same results; 74 and 75 are confirmed by reading the code only.

| # | finding (Codex) | where |
|---|---|---|
| 70 | (64) The odds of a gate collapse for exact inputs: $\mu=2^{30}$, $m=3\mu/4$, $P=1$, $S=9/16$, probability 0.5 gives 0 in Float32 and 1 in Float64 instead of $3/7$. The note names only the rounding of the inputs as a limit | `edge_gates.jl`, `edge_gates.md` |
| 71 | (62) The differences of the conditional means are lost before the centring: $m=[1,x]$, $\mu=[0,x]$, $P=2I$, $S=[1\ .5;.5\ 1]$, gate on the first: `cov[2,2]` is 0.8846 instead of 0.9467 at $x=10^8$ in Float32 and $10^{17}$ in Float64 | `edge_gates.jl` |
| 72 | (61) `belief_distance` and `relative_residual` ignore the remainder `e`: two beliefs whose means differ by `eps(x)` have the distance 0 | `normal_gamma.jl` |
| 73 | (63) A rise within the tolerance ends the fit with `converged = true`, where the note says `false` for every rise; the docstring leaves out the scaling of the tolerance and its cap | `edge_gates.jl`, `edge_gates.md` |
| 74 | (54) The note says that a straight-through factor makes a replay in every case, also with all couplings diagonal; and a replay is marked `surrogate` if such a factor exists, even if its edges are all cut | `gradient_semantics.jl` and its note |
| 75 | (55, 59) The docstring says messages are sent only if a factor is held; they are sent if one could be. The profile does not say that its shares are of the samples with a frame in `lib/` | `gradient_semantics.jl`, `path_profiles.md` |
| 76 | (I51) The Float32 scan is wrong without a warning where two very precise observations see the same direction: `A = [1 1; 0 0]`, `Q = 0`, `P0 = I`, `H = [1 1]`, then `[1 0]`, `R = 1f-16`: variance 3.6e-15 instead of 5e-17, `logZ` 14.42 instead of 15.89. `:sequential` is right | `kalman.jl` |
| 77 | (I51) The threshold of the root is wrong for entries of different size, in both types and methods: `P0 = diag(1, 1e-16)` loses the small variance (0 instead of 5e-17), `R = diag(1, 1e-16)` is refused, and the indefinite `P0 = diag(1, -1e-6)` is accepted, in Float64 too | `kalman.jl` |
| 78 | (I51) ForwardDiff through a zero observation row: `A = Q = R = P0 = 1`, `H = [0, t, 0]`, `y = [0, 1, 0]`. The first mean has the derivative 1 at $t=0$; the scan gives 0, `:sequential` `NaN`. The limits in the note do not cover it | `kalman.jl` |
| 79 | (I51) `cross` loses a small slope: `A = R = 1`, `P0 = Q = 1f8`, `H = [0, 1]` gives 0 instead of 0.5 in the scan; `:sequential` is right there and gives 5.6e7 at `1f24` | `kalman.jl` |
| 80 | (I51) `N = 1` with coefficients that change with the step (`Q` of size `(1, 1, 0)`), as the docstring allows, throws | `kalman.jl` |

## Corrected: Lenticulum 2

All of 22 to 28 were right and are corrected in [PR 247](https://github.com/MathStruct/Lenticulum.jl/pull/247). The largest change: the gate X3 of [[RQ-009 Calibrated Samples from an Energy in Every Polarity|RQ-009]] is met on calibration, soft evidence and cost, but not on composition, and is open again.
Codex read the corrections, confirmed the conclusions and found 66 to 69, corrected in [PR 248](https://github.com/MathStruct/Lenticulum.jl/pull/248), which no other model has read.

| # | finding (Codex) | where |
|---|---|---|
| 22 | F12: the gate X3 is called passed, but the cost per effective sample was never measured for the baseline; the note reports a mean TV where X3 asks for the median | RQ-009, [[clean_energy]] |
| 23 | F35: the fitted switches are compared on the square, the construction on the disk. At the corner the construction is off by 0.117 | [[Universal Approximation by Switching Quadratics]] §8 |
| 24 | F11: the search for all roots misses two roots inside one grid interval | `bench/solve_sampler.jl` |
| 25 | F3: the root 0 is counted twice, as 0.0 and -0.0 | `calibration_setup.jl` |
| 26 | F12: the AUROC comes from quadrature, not from the importance weights; the proposal is a second fit | [[clean_energy]] |
| 27 | F4: the lower end of the range 0.15 to 0.6 depends on where the tuning grid stops: a factor of 32 gives 0.094 | [[posterior_samplers]] |
| 28 | F45: starts are ranked by the likelihood before the last step. F46: medians are reported as bounds for single roots. F4: the last component is drawn 0.1 % too rarely | the scripts |
| 66 | F12: the costs of the baselines leave out a few evaluations per chain. One of Codex's counts was wrong too: 10 moves cost 3502 evaluations, not 4202 | `clean_sampling.jl`, [[clean_energy]] |
| 67 | F35: the conclusion compares errors on the square with errors on the disk | [[Universal Approximation by Switching Quadratics]] §8 |
| 68 | F11: the search still misses roots that touch zero or lie closer than the grid, and took a pole for a root. The pole is refused, the rest is named | `bench/solve_sampler.jl` |
| 69 | RQ-009 says that soft evidence is refused, and calls the learned calibration unmeasured | RQ-009 |

## Corrected: Lenticulum Lean

All of 29 to 53 were right and are corrected in [PR 240](https://github.com/MathStruct/Lenticulum.jl/pull/240), in the notes and docstrings; no statement or proof changed. Gemini read the corrections and found them right but for five wordings, which are corrected too. Several of the older papers could not be read, and the notes say which.

No false or empty Lean statement was found. The findings are on what the notes say.

| # | finding | state |
|---|---|---|
| 29 | (Gemini, V108) "The local metric is never smaller" holds for the trace term only. With residuals that are not zero the exact metric can be larger | checked: with two residuals $x\mp r$ and $r=2$ it is 2.125, the local one 0.5 |
| 30 | (Gemini, V106) The product formula for $C$ on a tree fails if an inner variable is observed in part, because the padded block has no inverse. `tree_entry` is right: it uses the hidden components only | checked: 1/8 against a singular block |
| 31 | (Gemini, V104) `ends_singular` states that the principal minors of size two vanish, which alone does not give rank one. The claim follows from `ends_metric` | checked: a symmetric matrix with these minors and determinant $-4$ |
| 32 | (Gemini, V105, V109) The note leaves out that the rows of $H$ are independent. For `full_sub_seen` the docstring calls a covariance what is one only then | read |
| 33 | (Gemini, V111, V112) `damping` and `damping_size` ask for the sum of squares without one variable, also one that is not a neighbour. For a graph that is not complete this is stronger than what the note says; `damping_vector` is as the note says | checked: a star with four couplings of 0.28 and one more variable |
| 34 | (Gemini, V111) `mix_dominant` needs strict dominance | checked: three variables with $c=1/2$ give $M=0$ |
| 35 | (Gemini, V113, V114) $c_i>0$ is needed; an edge with $R_i=0$ has to be left out | read |
| 36 | (Gemini, V114) Four variables with $c=0.35$ give $0.595\,\delta$, so 0.59 when rounded, for positive couplings only. "The largest damping" is a bound that is not reached | checked: $10(4+\sqrt2)/91$ |
| 37 | (Gemini, V87–V89) `uniform_comp_of_counts` is sufficient, not a criterion. `nash_of_residuals` does not ask for a feasible point. "At equal times too" should be "at equal times" | read |
| 38 | (Gemini, V61) On a bounded set the fibres do not get the uniform law: for $y/x$ on $[1,2]\times[0,1]$ the density along a fibre grows like $x$. A constant determinant must not be zero | the first checked by hand |
| 39 | (Codex, V84) [[Energies and Entropies]]: row 5 uses the signed residual where the library takes the normalised negative log-likelihood; row 7 calls fixed points of propagation minima, they are stationary; the score of a diffusion model is no cross-entropy; further exceptions to rows 2 and 3, to the zero-temperature paragraph and to the ELBO on a tree | read |
| 40 | (Gemini) Known results without a source: the missing information principle (Orchard and Woodbury 1972, Louis 1982), the Slepian–Bangs formula, exact means on graphs with loops (Weiss and Freeman 2001), linear response (Welling and Teh 2004), the gradient mapping (Nesterov 2004) | the references are from the model's memory: look each one up before it is cited |
| 41 | (Codex, V115 to V124) The lower bounds 0.26 and 0.2 are for $g(V,V)$, not for the energy $g(V,V-AV)$. The design table leaves out hypotheses of `follow` and `precisions_damped`: convergence of the undamped precisions to that fixed point, and of the frozen iteration. Two script headers allow a damping of 0, and the rates exclude the end point 1/15. $c>0$ is missing | read |
| 42 | (Gemini, V91) "A fixed point with a positive definite belief exists exactly if …" needs positive definite cavity precisions too | checked: $S=\operatorname{diag}(15/4,3/2)$, $R=\begin{pmatrix}0&5/2\\5&0\end{pmatrix}$ |
| 43 | (Gemini, V92) `lt_average_phases` needs $2\lvert a\rvert+2\lvert b\rvert<S$ and $a,b\ne0$. "Add the messages from outside the loop" should be "subtract" | the second checked by hand |
| 44 | (Gemini, V95) `next_mono` needs messages that are positive semidefinite; without that it is false, also with positive beliefs. The docstring leaves it out too | checked: a chain of three variables |
| 45 | (Gemini, V95, V97) `upper_of_pairs` is no sum of terms of the joint precision if an edge joins a variable to itself; `Ratio` needs $\sigma_v>0$ and $\theta\ge0$; the table of bounds has to name the norm (operator norm, Euclidean) and "nonempty" closed walks | read |
| 46 | (Gemini) Earlier work on results that the note calls open or not found: the single loop of vectors, $X+A^*X^{-1}A=Q$ (Engwerda, Ran and Rijkeboer 1993); limits of covers (Bordenave and Lelarge 2010); rates under diagonal dominance (Moallemi and Van Roy 2010) | from the model's memory, look each up first. The first matters most: it seems to contain the theorem on existence |
| 47 | (Gemini, V100) In the proof sketch of `squares_iff_margin` the sum runs over the steps that can come before $l$, not after it; the docstrings of `shrink` and `cavs_eq` say the same. Repeating the inequality needs $\Delta_l\succeq0$, which holds for the largest fixed point | read |
| 48 | (Gemini, V98, V99) "$q+1$ edges each" counts half-edges: one variable with three edges to itself has $q+1=6$, and with $\sigma=3$, $r=1$ no fixed point | checked |
| 49 | (Gemini, V99, V101, V103) `regular_limit`, `graph_cut_limit`, `graph_low_limit`, `graph_gap_limit` and `random_cut_margin` speak of the largest fixed point. The $K_4$ with 17 and $-6$ has two, with the variances 0.2 and 2/7 | checked: cavities 9 and 8 |
| 50 | (Gemini, V101) The docstring of `graph_gap_limit` says "larger than the share", the theorem asks that share over gap tends to zero; the note leaves out $g_N>0$ | read |
| 51 | (Gemini, V110) `four` and `ten` are about the potentials and about some start, `four_re` gives a real part below 1, not at most 3/5. The note says more, and that is true but not in Lean | read |
| 52 | (Gemini, V99, V102, V103) Proof sketches: the two lengths $K$ and $K+1$, the cut in the mean of $1/(\lambda+\varepsilon)$, $N>k$ for `mean_trace`; `root_variance` needs a positive definite tree | read |
| 53 | (Gemini, V98 to V103, V110) Earlier work: Kesten 1959 and McKay 1981 for the threshold on regular graphs, Nica 1994 for words in random permutations, Malioutov, Johnson and Willsky 2006 and Su and Wu 2015 for the means | from the model's memory, look each up first |

## F56 ([PR 228](https://github.com/MathStruct/Lenticulum.jl/pull/228))

Codex found cases in which the twisted sampler on products was far off without a warning, also with exact predictors: a start that is not noise, and laws narrower than the noise at the last step. After the corrections it found two more,
a narrow factor with a small weight and a product without a normalisable law. All four are now refused, and the pull request is merged. The findings, what was done and the limits that are only named are in its description and in [[product]] §5. No other model has read the second round of corrections.


## Q58 follow-up, 2026-12-30

Claude Opus implemented coordinate-wise allowances for rounding of the evidence term. The solver still reports the raw residual. See `lib/VariationalDiffusion.jl/src/implicit.md` §10 for the bound. Codex and Gemini Neon reviewed the implementation.

- Confirmed two gaps in the original tests. The factor now receives the same numerical tolerance as the default explicitly, so the test distinguishes the two policies. A constant offset makes the merit round to the same value before and after the small step, exercising the trust-region comparison.
- Confirmed a sign error in the derivation. The clipped magnitudes multiply absolute residuals. The target displacement is measured against the larger of the state and target magnitudes. Both descriptions were corrected.
- A stall at extreme precision was suggested but has not been reproduced. The explicit-tolerance path still evaluates the coordinate check with zero allowance. Its cost was not measured.

On Julia 1.13, the Q58 test set of `lib/ImplicitSolvers.jl/test/descent.jl` passed 40 assertions and `lib/VariationalDiffusion.jl/test/q58_precise_evidence.jl` passed 259 with the suite's RidgeTestField fixture. These focused runs did not cover devices or the full dependency graph.
