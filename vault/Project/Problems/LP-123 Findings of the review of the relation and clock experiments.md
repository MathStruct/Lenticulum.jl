#problem

> **Status: answered (2026-12-24) and rechecked by Codex at `d7b28349d`: 1–3, 5 and 6 resolved, one word on 4 corrected (7). F20 was reviewed at `987365c05`: 8 and 9, resolved in the recheck at `af18bba2a`. F19 was reviewed there too: 10–12, corrected. F22 was reviewed at `10680227f`: 13–16, corrected; F24 at `ade85d96f`: 17–18, corrected; F23 at `a549fe60f`: 19–22, corrected; F25 at `bb628cfbb`: no finding; F26 at `ab8c05c84`: 23–26, corrected; F32 at `bf7a01aa2`: 27–31, answered by the session "Lenticulum 2" (`893070620`); the answers were reviewed, 29 corrected once more; F30 at `bf013f8e2`: 32–35, answered (`ffb3bba94`) and rechecked, all resolved.** Codex reviewed F21 at `2642a148d`. The numbers hold,
> on Julia 1.12.7 and 1.13.1. Six findings, all right.
> Related: [[Relation and Clock Experiments]], [[RQ-017 Uniform Answers Under Composition]].

> Sources: the review (2026-12-24), a comment on [PR 62](https://github.com/MathStruct/Lenticulum.jl/pull/62) by the maintainer's local session, which checked each point; `bench/tangent_intersection.jl`.

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | (F21) The common point of the perturbed functions can leave the box in $y$ | right, with the example $f=1+\min(x,0)$, $g=1-\max(x,0)$ | said in the proposition, the example is in the note |
| 2 | (F21) "Half of the pairs lose the answer" is a limit for $\delta\to0$ and depends on the distribution | right: 36.3 % at $k=4$, $\delta=10^{-2}$ | limit and distribution named in the note and the done row |
| 3 | (F21) `largest_accepted` does not end at the exact threshold | right: the exit needed `inner > 0`, and there $x=0$ is the only accepted point | an absolute tolerance, and an error after $10^6$ boxes; the example is asserted in the script |
| 4 | (F21) `zero_set` misses roots between grid points, and the lost cases have no independent count | right: no root for $e=0$ and for $e=10^{-10}$ | without a sign change a bound on $\lvert e'\rvert$ proves that no root is left, or gives a point between the roots; both examples are asserted. The table did not change |
| 5 | (F21) "Counting distinct returned points finds two answers" is not what is counted | right | the note says that 8 starts return both signs |
| 6 | (F21) Convergence, the shares of certified answers and the slope of the singular value are not asserted | right | all three are, at smoke size too |
| 7 | (recheck of 4, at `d7b28349d`) The interval bound is evaluated in floating point, so "proves" is too strong | right: Codex built a constant error of $10^{-19}$ whose sign is lost to rounding; its replay with 256 bits confirmed all 11,216 pairs counted as lost | "evaluated in floating point" in the note; the script says so already |
| 8 | (F20, at `987365c05`) At the threshold $\epsilon$ some true answers are refused, since $\epsilon$ is a maximum over points; `refused == 0` cannot fail | right: the largest $u$ on the fold is $0.034604$ (400 units) and $0.021594$ (1600), above the old $\epsilon$ | `bench/fibre_errors.jl` computes the maximum of $u$ on the relation from the sign changes of the units, and $\epsilon$ is at least that; compared with 200,001 other points. The figure eight of F19 had the same gap (at most 0.004 % of the curve), said in the note |
| 9 | (F20) The 6 % of lost branches is a count on the grid of answers | right | every query is decided on its whole fibre, from the kinks of the units. 1600 units: 19 of 401 queries at $\epsilon/2$ (the reviewer's 22 belong to the old, smaller $\epsilon$); 224 and 293 with 400 and 100 units, as in the review |
| 10 | (F19, at `af18bba2a`) "Halving the tolerance removes 23 %" of the false answers of the Cantor set is no fixed share | right: 25 % at $r=1/(6\cdot3^j)$, 20 % at $r=1/(9\cdot3^j)$, recomputed; 23 % follows from the slope alone | the range is in the note |
| 11 | (F19) The done row says that a truncated model needs $\epsilon+\rho$ and loses branches at $\epsilon$; the proposition only says that $\epsilon+\rho$ suffices | right: $u=d(\cdot,K_n)-\rho$ with $\epsilon=\rho$ refuses nothing at $\epsilon$ | that row |
| 12 | (F19) The tube for the sequence, $n=10$, 100 cells, is 0.66446, not 0.665 | right | 0.664 in the table |
| 13 | (F22, at `10680227f`) The table from samples: only the median TV of the likelihood leaves out tables without the evidence, not the median $\delta/m$ | right: 89.5 over all tables, 91.2 over the others at 1.2 expected samples | said in the note |
| 14 | (F22) "A test in the other direction finds nothing", but it finds an error of 0.4 at $m=1/2$ | right: the error only tends to 0 with $m$ | the note |
| 15 | (F22) The exact check covers different tables, rows and columns, and mass in both; attained cases with $q(A)>p(A)$ are not counted | right | the note |
| 16 | (F22) "Every support is right except in the last experiment" is false for the exact check; the done row says "swaps" for a limit; RQ-018 leaves out $\delta<m$ | right: at $m=1/4$ the fit gives $(0.7,0.3)$, not the swapped weights | the note, the done row, RQ-018 |
| 17 | (F24, at `ade85d96f`) With one common copy the miscalibration is not simply "worst where the evidence is much more precise than the copy" | right: at $r=0.01$ the ratio $s^2/r$ rises from 9.5 to 86.5 between $u=0.1$ and $u=2$, and coverage improves from 77.3 % to 86.1 % | the note: true at a fixed $u$ only |
| 18 | (F24) RQ-019 names the perturbed training prior as future work | right: it is in the second table of the script | RQ-019 |
| 19 | (F23, at `a549fe60f`) Training and evaluation of the predictors restart the same random stream, so training draws come back in the evaluation | right; it hardly mattered: with separate streams the medians move by less than 0.02 | separate streams in `bench/block_clock_paths.jl` |
| 20 | (F23) "Conditional mean" and "covariance" of the trained predictors are those of a linear fit, which hides a nonlinear bias | right: the bias counts as variance. For the query at equal clocks the variance is 0.48, not 0.70, and the mean is off by 2.2 standard deviations. The conclusions hold | several runs per start in the script; new tables in §6 |
| 21 | (F23) "A predictor must be trained at the combinations it is asked at" is too strong: at $\rho=0$ equal clocks suffice, and alternating paths survive | right | RQ-019 and [[Local Clocks for Diffusion Factors]] |
| 22 | (F23) The means of the steps are affine, not linear, for a Gaussian that is not centred; the query starts at finite noise and holds $x_2$ at positive noise | right; the exact values agree with the clean ones to three digits | the proof and the text of the query |
| 23 | (F26, at `ab8c05c84`) Weighting by $1/\sum_iw_i$ repairs the stationary law, not the law at a fixed budget of calls; the counted chain needs $\sum_iw_i>0$ | right: $5/11$ instead of $1/2$ in an example with two fair bits | the proposition and the advice in §8 |
| 24 | (F26) "Unless a block is chosen by the other blocks only" reads as a necessary condition, and "no feedback rule beats taking turns" as a statement on all rules | right: a choice by the own value can preserve the law, and a rule exists that wins in the fifth digit | the status note, §8 |
| 25 | (F26) The "drift" is a scaled cross-moment, not a correlation | right | the script's heading and §8 |
| 26 | (F26) The table's row for the rule gives a one-step residual in the Euclidean norm under the heading TV | right | the script computes the TV of the stationary law |
| 27 | (F32, at `bf7a01aa2`) The equation given for the missed intersections is not the one of a point message, which has $\lambda=1$; the origin is a minimum of that query, not of the circle energy | right | [[Small Adversarial Cases for Relational Models]] §4 tells the two queries apart |
| 28 | (F32) "Refused" mixes a belief that is improper, where only `belief_mean` throws, with a mixture component rejected during inference | right | the script tells an improper marginal from a refusal, §4 has a table |
| 29 | (F32) The pinned misses can hide new failures: the right slope of L30 and the certified displacement of F29 are not checked | right, and more entries were affected | all right entries are pinned; the first pin of L30's right slope allowed 0.02, now 0.0011, which follows from the solver's tolerance |
| 30 | (F32) The sensor count counts answers near an intersection, not distinct intersections | right | the script counts intersections |
| 31 | (F32) The learner does not call `implicit_roots`; the README's gradient cutoff leaves out the scaling | right | §4 and the README |
| 32 | (F30, at `bf013f8e2`) "The set where the switch is at most its error misses no answer" uses a measured error; true answers lie above it, and the assertion allowed 0.02 more | right | the script bounds the error between grid points and uses the bound; rechecked by Codex |
| 33 | (F30) Largest errors on a grid are given as uniform errors, also in the count of branches | right | the text says "largest error seen"; the count uses the bound, at least 24 branches instead of 29; rechecked |
| 34 | (F30) RQ-025 says minimum where only an infimum is guaranteed; the chord formula holds in one dimension | right | corrected, with the example $\lambda z^2/2-z^4$ |
| 35 | (F30) Training error against fresh-point error, and "a quarter of the branches" in general | right | both on fresh points; the sizes compared are named |
| 36 | (F31, at `58c09a701`) The column "largest table" gives $K^2$ and $K$ for the baselines, but the script enumerates $K^L$ for them too | right by the review; the small sizes are what elimination would need | open, with Lenticulum 2 |
| 37 | (F31) "Not better at equal parameters": on the last and the first token the switching chain is ahead by 0.006 and 0.003 at $K=4$ | right as numbers; all gaps are within the spread between starts | open, with Lenticulum 2 |
| 38 | (F31) "With the first choice most chains stayed at the unigram loss": three of six in the reviewer's rerun | not rechecked | open, with Lenticulum 2 |
| 39 | (F31) Two calibration errors differ from a run, and the bins split ties | see the log of the orchestrator's run; the ties not rechecked | open, with Lenticulum 2 |
| 40 | (F31) The parameter counts include offsets that cancel without a coupling, 12 of 193 | right by the review | open, with Lenticulum 2 |
| 41 | (F16, at `1e1ac9016`) The sampler drops cross terms below $10^{-10}$, so its law can differ slightly from the target, by $9.4\cdot10^{-12}$ in the example | right by reading the code; the example not rerun | open, with Lenticulum 2 |
| 42 | (F16) The status row calls medians a maximum: "by up to half a standard deviation" | right, one median is 0.58 | open, with Lenticulum 2 |
| 43 | (F16) Two bounds are just below the measured maxima, $3.34\cdot10^{-15}$ and 2.343 standard errors | the first is 3.3e-15 in the orchestrator's run, the second 2.3 | open, with Lenticulum 2 |
| 44 | (F16) The expected total variation is a normal approximation | right; the same at the digits given | open, with Lenticulum 2 |
| 45 | (F16) "Elimination saves nothing with all variables free" holds for the table, not for the time | 13 ms for the routing reproduced, the enumeration's 62 ms not | open, with Lenticulum 2 |
| 46 | (F17, at `c70259da7`) With strictly positive boundaries, as the note asks, five states are not enough for the names; at least seven | plausible, not checked by the orchestrator | open, with Lenticulum 2 |
| 47 | (F17) A link of a position with itself changes the law: mass 3 instead of 9 in the example | right by reading the code | open, with Lenticulum 2 |
| 48 | (F17) The tree does not scale: at $L=256$ it underflows to "impossible" or gives NaN | right by the review | open, with Lenticulum 2 |
| 49 | (F17) The work table leaves out the scan of all links in each leaf | right by the review | open, with Lenticulum 2 |
| 50 | (F17) The tied comparison is at approximately equal budgets, without the boundary parameters | the counts agree with the orchestrator's run | open, with Lenticulum 2 |
| 51 | (F17) The edit statistics depend on the version of Julia (ids from unordered keys) | 53 refused queries on 1.13.1, the note says 45 | open, with Lenticulum 2 |
| 52 | (F18, at `4ba8f70ad`) At few pairs the comparison of rank 2 with the full table mixes rank and regularisation: only the full table has pseudo-counts chosen on held-out pairs | right by the review | open, with Lenticulum 2 |
| 53 | (F18) The checks for removing the table and for repeated queries cannot fail | right by the review | open, with Lenticulum 2 |
| 54 | (F18) Calibration is given for one direction only | right | open, with Lenticulum 2 |
| 55 | (F18) The rows for shuffled pairs differ on Julia 1.13.1 | reproduced; the conclusion is the same | open, with Lenticulum 2 |
