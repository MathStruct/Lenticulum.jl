#problem

> **Status: closed (2026-12-28).** Reviews by Gemini (Neon) of the ten tasks that Daniel asked for on 2026-12-27: #263, #265, #267, #268, #269, #272 and #274. Every finding was reproduced, and corrected or stated as a limit. Not read by another model: the last corrections of #263 and those of #265. #264 and #266 were not reviewed.
> Related: [[sampler]], [[product]], [[Backlog F Families]].

> Sources: the review of #263 by Gemini (Neon) on 2026-12-28 at `c2cee560b` and, for the corrections, at `3c0bf6ac6`, with probe scripts; code: `lib/VariationalDiffusion.jl/src/twisted.jl`

## A likelihood as a function in the twisted sampler (F60, #263)

The review found the weights, the limit on the guidance and the oracles right. The tests are in `lib/VariationalDiffusion.jl/test/f60_likelihood.jl`.

| # | finding | right? | what was done |
|---|---|---|---|
| 1a | The width check of a product refuses a valid law: two far peaks beside a wide separator | yes, both examples | The check left the curvature of the likelihood out. It now measures it at the draws and counts it like soft evidence. Both examples pass, with the right variance |
| 1b | The check accepts a variance that is 43 % too small, when the likelihood widens the law | yes | The same correction; it is refused now. This also brings back the check for a normalisable law, which was left out |
| 1b, second example | $\mathcal N(0,1)$ over the root of $\mathcal N(0,0.06^2)$ with $\rho=20$: 24.6 % too small | in part: 18 % in the mean of 24 runs | Not the check: the width explains 4 %. Soft evidence through `ρ` gives the same draws, so it is older than F60. More chains, more steps and no cap do not help. A limit in [[product]] §5 and a `@test_broken`; for the cause see below |
| 2 | The test file claims the same draws "digit for digit" as soft evidence, but the limit on the guidance exists only for a function | yes, a difference of 8.76 | The claim now says when it holds |
| 3 | No test of the law while the limit acts, none of the variance in a valley | yes | Both added. The first uses a limit of 0.5 standard deviations: with 10, a limited step costs a chain nearly all its weight. The weight of a step at 10 is compared with the densities |
| – | The cap on the weights moves 0.27 of the mass between two sharp peaks at 60 steps | yes, 0.19 with the guess used here | Stated with numbers in [[sampler]] §6. No change of the method |

The second review read these corrections. Both examples of 1 are right now. Its own findings:

| # | finding | right? | what was done |
|---|---|---|---|
| 2a | The check for a normalisable law refuses a valid law without any separator, if $g$ has a peak narrower than the distance of the second differences | yes, 3 of 5 seeds | An average over the draws cannot decide this for a function. Nothing is refused for that reason any more. There is a warning if the relations and the soft evidence alone do not hold the law together. The width is judged only where the measured precision is positive. Soft evidence is checked as before |
| 2b | The same for a wall that no draw is near | yes, 2 of 5 and 5 of 5 seeds | The same correction |
| 3 | The limit of a strong separator is missing in the docstrings | yes | One sentence each in `implicit_sample` and `ProductRelation` |

**Why the draws are too narrow beside a strong separator** (the reviewer's diagnosis; its derivation was not checked here). The rate of the weights is a positive quadratic form in the separator's prediction, and the total weight has an infinite second moment. At finite $n$ the chains in the tails are missing, and the effective sample size does not show it. The error shrinks slowly with $n$: the reviewer found 0.82 of the variance
with 1000 chains and 0.91 with 50000. About 4 % come from `tmin` $=10^{-3}$. One prediction was checked: sharper evidence should help, and the variance is 0.82, 0.94, 0.97 and 0.98 of the exact one for $\rho=20$, 30, 40 and 60 (24 runs of 1000 chains, standard error 0.01). Not corrected: backlog F61.

### The refusal of strong separators (F61, #284)

Codex wrote it, Claude read it on 2026-12-30 at `0bd861328`, with probe scripts.

| finding | right? | what was done |
|---|---|---|
| With a single draw, the default, the check refuses a valid chain $p(x,z)\,p(z,y)/p(z)$ in 93 of 400 seeds, with two draws in 26, with 32 in none: one set of random signs leaves the off-diagonal terms in the curvature | yes | At least 30 columns of signs: none of 400; the strong separator is still refused in 200 of 200. Test in `f60_likelihood.jl` |
| The cutoff sees only the share of the evidence that is cancelled. Wide separators are refused although their draws are right, and accepted draws can be up to 10 % too narrow | yes | Stated with the measurements in [[twisted]]. The cutoff is unchanged |
| The error does not say what helps | yes | It names a smaller weight or sharper evidence |

The second review (Codex, 2026-12-30, at `0fc6099884`) was followed on `claude/f61-small-samples`, which replaces #284:

| finding | right? | what was done |
|---|---|---|
| The columns of signs of the correction above are counted as independent states, so the refusal depends on the seed: a valid product with the likelihood $\exp(-2z^4)$ is refused at seeds 5, 25 and 34 for $n=1$ | yes, 5 of 100 seeds | The error counts the chains the draws are copies of. Below 30 draws or an effective number of 20 states a warning says that nothing was decided. Tests over 100 seeds at $n=1$, 2, 30 and 60, with valid products, a strong separator and a product without a law |
| At $\rho=0.5$ a product without a law returns a finite draw for $n=1$ | yes, 100 of 100 seeds | The warning. It is no refusal: `@test_broken` and [[twisted]], "Limits" |

Codex and Gemini Neon High read the first form of that correction on 2026-12-31 and both found the first three:

| finding | right? | what was done |
|---|---|---|
| The standard error over different states is too small for unequal shares: 22 times in the variance if 81 of 100 draws come from one chain | yes | The unbiased formula, as Gemini proposed it, tested against the true variance; the threshold asks for the effective number of states |
| The curvature of a likelihood is measured on a subset chosen evenly over the states, which can miss the one with most of the draws | yes | The subset is chosen among the draws, as before. Test with one chain that gave 90 % |
| If all draws come from one chain, a product without a law is no longer refused | yes | The older checks use all draws again, as on `master`. Test |
| The warning claims too much at 30 draws and more; the test helper reads one message only; the sign of a weight was asked before its conversion | yes | Corrected |

The second look of both found the calculation right and asked for small corrections, all made: 20 chains with equal shares counted as 19.999999999999993, a sentence in [[sampler]] still said "at any sample count",
the 10 % was worded as a bound, and tests were missing.

The measurement behind the shares of undecided seeds in [[twisted]]: `verdicts` of `f60_likelihood.jl` with 400 seeds at $n=1$, 2, 30, 40 and 60, for its five cases, the strong separator with its evidence as a likelihood function, and
the chain with $z$ clamped (2026-12-31, after the change to effective states). The largest shares belong to the separator at $\rho=40$: 242 of 400 at $n=30$, 67 at $n=40$.

## Energy discrepancy (L13, #265)

The argument for $w=1$, the kernels, the conditioning on unperturbed channels and the derivative at excluded states were found right.

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | ForwardDiff refuses an excluded perturbed point: `x == Inf` is false for a dual with partials | yes | The sign and `isinf` are asked instead, and an excluded point enters as a constant. Limit in the docstring: where a parameter is just about to admit the point, the effect on the loss is not seen |
| 2 | A wrong message, "with w = 0", when finite energies overflow in the difference or a small $w$ underflows | yes | $\log w$ is taken before the conversion; the overflow has its own message |
| 3 | `toric.jl` treats $+\infty$ like $-\infty$, and `_lognormalise` returned `NaN` for duals | yes | Both ask for the sign |

## The level of an energy (L14, #267)

The derivation was found exact, also for unequal sample sizes.

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | The midpoint of the bisection overflows in `Float32` for a large constant | yes | Corrected. Behind it was a worse case: at a constant of $10^7$ rounding made the result wrong by 83 standard errors without a word. It now refuses when the rounding of the energies exceeds the standard error |
| 2 | A mode that neither sample reaches is missing without a sign: 82 standard errors in the example | yes | No statistic of these points can see it. Stated in the docstring and [[energy_level]] §4; `@test_broken` |

The second review found the new refusal right, and conservative if the energy and the reference share a large constant.

## `hypergradient` by differences (#268, #274)

| # | finding | right? | what was done |
|---|---|---|---|
| 1a | A maximum passes if the errors at both steps are equal | yes | A limit in [[hypergradient]]: two steps cannot show it |
| 1b, 2 | A saddle, or a slope along an undetermined direction, passes inside the error of the Hessian | yes | Refused as too inaccurate, with a pointer to ForwardDiff |
| 3 | The rounding floor assumes a free energy of size 1, and one check was skipped | yes | Corrected |

The second review fitted 18 mixtures. Those with up to 6 components, 1500 points and unequal weights pass. With parameters of very different size it can refuse at the default step, for example with inputs near 50 to 100; ForwardDiff takes these.

## The corrections of LP-125 (#272)

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | The trust-region step stays far inside the ball when the shift underflows | yes | The step is completed to the boundary. The second review compared 15000 random problems and 35 extreme ones with a 256-bit reference and found no fault of the step; what differs in `Float32` is the rounding of `eigen` |
| 2 | Partials of two equal clamps were compared by one pooled size | yes | Compared one by one, without an absolute floor. The price, measured by the second review: a clamp that is constant by a formula, as `sum(softmax(θ))`, beside the literal 1 is refused under ForwardDiff in 96 of 100 draws. It is an error, not a wrong result |
| 3 | Comparisons with $\pm\infty$ left in `ratio.jl`, `sampler.jl` and `toric.jl` | yes | Corrected (`toric.jl` in #265) |

`NoiseBlocks` passed on CUDA (37 of 37). The graph as a mutable struct (Q57, #269) had no findings: gradients agree before and after, at the same speed.
