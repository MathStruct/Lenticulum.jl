#problem

> **Status: worked on (2026-12-28).** Reviews of the ten tasks that Daniel asked for on 2026-12-27. So far #263 (F60): three findings and one measurement, all reproduced, corrected or stated as a limit. The corrections are not reviewed.
> Related: [[sampler]], [[product]], [[Backlog F Families]].

> Sources: the review of #263 by Gemini (Neon) on 2026-12-28 at `c2cee560b`, with probe scripts; code: `lib/VariationalDiffusion.jl/src/twisted.jl`

## A likelihood as a function in the twisted sampler (F60, #263)

The review found the weights, the limit on the guidance and the oracles right. The tests are in `lib/VariationalDiffusion.jl/test/f60_likelihood.jl`.

| # | finding | right? | what was done |
|---|---|---|---|
| 1a | The width check of a product refuses a valid law: two far peaks beside a wide separator | yes, both examples | The check left the curvature of the likelihood out. It now measures it at the draws and counts it like soft evidence. Both examples pass, with the right variance |
| 1b | The check accepts a variance that is 43 % too small, when the likelihood widens the law | yes | The same correction; it is refused now. This also brings back the check for a normalisable law, which was left out |
| 1b, second example | $\mathcal N(0,1)$ over the root of $\mathcal N(0,0.06^2)$ with $\rho=20$: 24.6 % too small | in part: 18 % in the mean of 24 runs | Not the check: the width explains 4 %. Soft evidence through `ρ` gives the same draws, so it is older than F60. More chains, more steps and no cap do not help. The cause is not known: a limit in [[product]] §5 and a `@test_broken` |
| 2 | The test file claims the same draws "digit for digit" as soft evidence, but the limit on the guidance exists only for a function | yes, a difference of 8.76 | The claim now says when it holds |
| 3 | No test of the law while the limit acts, none of the variance in a valley | yes | Both added. The first uses a limit of 0.5 standard deviations: with 10, a limited step costs a chain nearly all its weight. The weight of a step at 10 is compared with the densities |
| – | The cap on the weights moves 0.27 of the mass between two sharp peaks at 60 steps | yes, 0.19 with the guess used here | Stated with numbers in [[sampler]] §6. No change of the method |
