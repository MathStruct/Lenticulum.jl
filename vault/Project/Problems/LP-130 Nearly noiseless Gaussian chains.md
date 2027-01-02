#problem

> **Status: fixed (2026-12-31); reviewed by Codex (2027-01-02), whose findings are corrected below. The corrections are not reviewed.** `tree_schedule` on Gaussian trees with nearly noiseless relations gave means that
> were many posterior standard deviations off and reported them as exact. Three computations with extended Gaussians lost the digits; they are corrected.
> What rounding can still move is estimated after the sweep, and above 0.01 the report is no longer `exact` and a warning is given. That catches most wrong answers, not all: 19 of 3,079 on trees with exact relations stay ("Measured").
> The free energy of a prior that hears a mixture is refused with a reason.
> A second part (2027-01-02, not reviewed) corrects the **log evidence** with small noise and the products of a belief with precisions far apart ("The log evidence").
> Related: [[rounding]], [[extended_gaussian]], [[passing]], [[chain]], [[LP-128 Findings of the reviews of Q63]], [[Compositional Benchmark]].

> Sources: findings 1 and 2 of pull request 291 (T4); code: `lib/LenticulumCore.jl/src/extended_gaussian.jl`, `lib/Mycelium.jl/src/rounding.jl`, `lib/Mycelium.jl/src/gaussian.jl`,
> `lib/Mycelium.jl/src/passing.jl`, `lib/Mycelium.jl/src/chain.jl`, `lib/Lenticulum.jl/src/constraint.jl`, `lib/Lenticulum.jl/src/gaussian.jl`;
> tests: `lib/Lenticulum.jl/test/lp130.jl`; measurements: `bench/nearly_noiseless.jl`

## Findings

| # | source | finding | right? | what was done | test |
|---|---|---|---|---|---|
| 1 | benchmark T4 | `tree_schedule` at noise $10^{-12}$ is 4 standard deviations off with `exact == true` and no warning | yes, up to 55 in 20 chains of 20 steps | see below | "the example of the benchmark", "chains" |
| 2 | benchmark T4 | the cause is probably the information form of the messages | no | The stored messages are good: their product in high precision was off by less than $10^{-3}$ in the cases taken apart. The digits went when the canonical form was *left* for a mean and a covariance | "extended × Gaussian" |
| 3 | this session | the mean was $\Lambda^+\eta$ with $\Lambda^+$ formed first | yes, the benchmark's chain | one factor of the split at a time, also for the replicas of a plate that share a precision | "extended × Gaussian", "replicas that share …" |
| 4 | this session | a proper Gaussian went into a product through its covariance, where the rank tolerance calls a direction hard that is $10^{14}$ times tighter than another | yes, up to 2,300 standard deviations | it joins in canonical form | "random trees" |
| 5 | this session | $\Sigma^+$ of a partly flat belief leaned towards the flat direction | yes, about 1 standard deviation, on trees with mixed scales already at noise $10^{-4}$ | the split is taken on the complement of the flat directions | "random trees", mixed |
| 6 | this session | some digits are lost in any case, at still smaller noise or with large values | yes | `_rounding`: an estimate per variable; `:exact_marginals => :unknown`, method `:rounding_estimate`, one warning per graph | "random trees", "large values and small noise" |
| 7 | this session | `chain_schedule` was reported as exact also when its own scan had warned of lost digits | yes | the warning also takes back `exact` | "the parallel chain" |
| 8 | benchmark T4 | the docstring of `smooth_chain` recommends `tree_schedule` for small noise | yes, and so did its warning | both name `kalman_smoother` | — |
| 9 | benchmark T4 | `scalar_free_energy` throws a `MethodError` when a mixture meets a `GaussianPrior` | yes, a `GaussianFactor` too | `ArgumentError` that names `cluster` as the remedy | "a prior or a Gaussian factor that hears a mixture …" |

### The review of pull request 312 (Codex, 2027-01-02)

Both high findings give the same wrong answers on `master`: gaps in the new check, not regressions.

| # | finding | right? | what was done | test |
|---|---|---|---|---|
| 10 | High: $x\to y$ through $[1\;10^{-8}]$ without a prior: the proper marginal comes out flat and is called exact | yes, for coefficients of $10^{-7}$ and less, in `Float32` $10^{-3}$ | The angle between the null spaces is read itself, not its square. The answer is still flat, but no longer called exact | "relations nearly blind to the same direction" |
| 11 | High: under ForwardDiff the check is skipped and the answer called exact | yes | Improper messages, hard directions, mixtures and wider number types are read; a message of any other kind leaves exactness unknown | "ForwardDiff gives the verdict …", "trees with exact relations", "mixtures, wide number types, …" |
| 12 | Low: the inequality for the quick test in [[rounding]] is false for the $\kappa$ defined there | yes; the code uses $\lambda_{\min}$, for which it holds | the text | — |

The second look (Codex, 2027-01-02, `L-022-312`) found these corrected, and two more:

| # | finding | right? | what was done | test |
|---|---|---|---|---|
| 13 | High: `infer!` throws for `BigFloat` beside an observed point: there is no SVD | yes, new with the correction of 11 | A point needs no decomposition. An estimate that fails for any reason leaves exactness unknown and never stops the run | "mixtures, wide number types, …" |
| 14 | Medium: null spaces up to 64 eps apart in two dimensions are taken for one, not 32 | yes | the threshold, which compared half the angle | "relations nearly blind to the same direction" |

### The log evidence (2027-01-02, after the merge of pull request 312)

The benchmark of pull request 325 found a wrong log evidence in `Float32`, called exact. The report speaks of the marginals, and the evidence was not looked at.

| # | source | finding | right? | what was done | test |
|---|---|---|---|---|---|
| 15 | pull request 325 | sensor noise $10^{-6}$ in `Float32`: the evidence is 0.09 off for two steps and called exact; one step is refused | yes; since pull request 312 it is no longer called exact, but it was still wrong | A proper Gaussian times a partly flat one came out flat. It is the sum of the precisions where that holds (`lib/Mycelium.jl/src/gaussian.md`, "Extended Gaussians"): error below $10^{-3}$, no refusal | "chains in …", "a proper Gaussian times a partly flat one …" |
| 16 | this session | **motion** noise $10^{-6}$ in `Float32`: the evidence is 0.06 off per step, while the marginals are right and called exact. Not covered by pull request 312; the benchmark has it as *wrong* too | yes, in every run | The factor belief added $1/q$ to the information of the messages. The output is now eliminated first (`lib/Lenticulum.jl/src/gaussian.md`, "The free energy with small noise") | "chains in …", "the eliminated channel" |
| 17 | backlog Q71 | two `Float32` variances $10^6$ apart: one is taken for a hard direction | yes | uncoupled coordinates are split on their own ([[extended_gaussian]], "Tolerances") | `extended_gaussian.jl`, `split.jl` |

Measured on seeds not used in the development (50001–50400, `bench/nearly_noiseless.jl`, old and new code on the same trees). Off means by more than 0.01, or 0.001 of the free energy where that is larger.

| | called exact, before | of these the evidence is off | called exact, now | of these off | refused before / now |
|---|---|---|---|---|---|
| random trees, few sensors and mixed scales, 16 settings | 3,391 of 4,881 | 29 (worst 8.6) | 3,727 of 5,750 | 1 (0.018) | 1,519 / 650 |
| chains of 10, motion noise $10^{-6}$, `Float32` | 400 of 400 | 400 (worst 1.7) | 400 of 400 | 0 (worst $10^{-5}$) | 0 / 0 |
| the seven other chains | 2,000 of 2,800 | 0 | 2,000 of 2,800 | 0 | 0 / 0 |

- The refusals that went away were needless: $1/q$ beside a weak message looked like a flat direction.
- The marginals are as before: the same number called exact in all 34 settings, of these off the same 13, all with exact relations (200 trees per setting, seeds 60001–60200).
- `Float32` with sensor noise $10^{-6}$ is still not called exact and warns, though on these chains the evidence is now right to $10^{-3}$.
- A sweep takes as long as before (chain and trees of 40 variables); the free energy takes 2–5 % longer.

## How the step was found

Every step of a sweep was computed in `BigFloat` in turn, the others in `Float64`. On the benchmark's chain only finding 3 mattered. The first estimate (finding 6) then passed on 40 random
trees per noise, but 750 trees per setting, and trees with a scale of its own for every relation, still had beliefs called exact that were wrong. Each of these was followed to its
step, which gave findings 4 and 5 and three corrections of the estimate ([[rounding]], "Difficulties").

## Measured

- **The benchmark's family `singular`** (chains of 20 steps, 10 seeds per case), motion and sensor noise $10^{-12}$, prior variance 1: the median error of the means falls from 67 standard deviations to
  $6\cdot10^{-5}$ (worst $1.1\cdot10^{-4}$), that of the log evidence from 770 to $2\cdot10^{-5}$. None of the 180 runs is wrong any more; 10 were. The rows in `bench/compositional/results/` are the old ones.
- **Random trees**, seeds not used in the development, after the review: of 5,945 answers called exact 1 is off by more than 0.01; with relations nearly blind to a direction 1 of 1,764; with exact relations 19 of 3,079,
  each a small variance that a message took for none ([[rounding]], "Measured").
- **Cost**: the estimate takes 1–4 % of a sweep on trees, 9 % on a chain of 400 variables, 12 % with `chain_schedule`. The corrected products save more than that where extended Gaussians take part.

## Open

- The estimate is not a bound. What a message has itself dropped as zero, below about $16n\epsilon$ of its largest variance or precision, is not in it, and such an answer is still called exact: two cases as `@test_broken` in `lp130.jl` ([[rounding]], "What it does not do"). The inside of factors and cluster nodes is not read.
- It is cautious: with noise at or below $10^{-13}$ in `Float64` many accurate answers are no longer called exact. `kalman_smoother` and a wider number type remain.
- A prior variance of $10^{14}$ times the sensor noise or more loses `exact` although the answers are good (backlog I59). Up to $10^{12}$ times nothing is flagged.
- Some of the hardest graphs are refused with an `ArgumentError` ("not positive definite", "flat along 1 direction"), as before.
- The report speaks of the marginals. The log evidence is computed accurately now, but still not judged by itself: 1 of 3,727 above. The factor belief that a parameter gradient holds fixed (`_affine_gaussian_belief`) still adds $1/q$; its error was not measured.
- The split by uncoupled coordinates (finding 17) does not help coupled ones, such as the trees above with exact relations. The sweep still warns on two `Float32` variances $10^6$ apart, now without need.
