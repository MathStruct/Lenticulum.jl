#implementation

> The twisted sampler guides reverse diffusion with evidence and corrects the proposal by
> importance weights. A product with a strong separator can lose variance even if its final
> precision is positive.

> Sources: code in `twisted.jl`, `test/f60_likelihood.jl`. Measurements in [[LP-126 Findings of the reviews of the ten tasks]].
>
> Theory: [[sampler]] §6 and [[product]] §5.

## When a separator cancels the evidence (F61)

For each unclamped coordinate, `_check_end` estimates the clean precision $k$ of the
relations and the precision $e$ of the evidence. Both are in units of $\alpha^2/\sigma^2$
at the last noise level. The check uses the same curvature estimates as the width check
in [[product]]. It also keeps the part $s$ of $k$ contributed by relations with a negative
weight, multiplying the weights along each path through a nested product.

With $e>0$ and $k+e>0$, the sampler refuses the coordinate if

$$
\max(k,s) + 3\,\mathrm{SE}(k+e) < -e/5.
$$

Checking $s$ separately keeps a valley between modes of a positive-weight mixture from
triggering the error on its own. A detected wall in the likelihood skips this check because
the second differences do not measure confinement by a wall.

The cutoff is empirical. In the example of [[product]] §5 the relations cancel 34 % of
the evidence precision at $\rho=20$, 15 % at $30$ and 9 % at $40$. The regression test
checks refusal at $20$ and compares the second moment at $40$ with the exact Gaussian
variance.

**What counts as evidence.** The standard error is that of an average over independent
states. Resampling copies chains, and a copy says nothing new. Let chain $j$ have given the
share $w_j$ of the draws, with the mean $\bar K_j$ over its copies, and let $S=\sum_j w_j^2$. Then
$$\mathrm{SE}^2=\frac{S}{1-S}\sum_j w_j\,(\bar K_j-k)^2 ,$$
which is unbiased for independent $\bar K_j$ of equal mean and variance and fixed shares, since then
$\mathbb E\sum_j w_j(\bar K_j-k)^2=\sigma^2(1-S)$ and $\mathrm{Var}\,k=\sigma^2S$. Several sets of random
signs for one chain are averaged in $\bar K_j$ and are not counted as states. The first version
counted them: with one draw it refused a valid product in 5 of 100 seeds, and returned a draw of
a product without a law in all of them.

**Too few states.** The separator check decides nothing with fewer than 30 draws, or if the
effective number of states $1/S$ is below 20. A warning then says so, if a separator sees a
coordinate that is not clamped (from 30 draws on only if that coordinate has evidence). **The default is a single
draw, so there the warning always comes.** Draw 60 or more at once to have the answer. With 400
seeds for each of seven combinations of product and evidence ([[LP-126 Findings of the reviews of the ten tasks]]), no answer was wrong. Undecided were up to
61 % of the seeds at $n=30$, 17 % at $n=40$ and none at $n=60$. Sharper
evidence or more relations can need more draws. The checks for a law and for the width are those
from before, over all draws from 30 on, whatever the number of states.

**Limits.** For a few draws the answer is a warning, not a refusal, also for a product without a
law. States can share ancestors from an earlier resampling; they are counted as
independent all the same. A coordinate check can miss cancellation along a slanted direction. The cutoff
sees only the share of the evidence that is cancelled, but the width of the separator
matters too. Measured without the check, for $\mathcal N(0,1)$ over the root of
$\mathcal N(0,s^2)$, in the last two rows independently in 10 coordinates (16 runs of 1000
chains, 200 steps):

| $s$ | share cancelled | drawn / exact variance | the check |
|---|---|---|---|
| 0.5 | 0.25 | 1.03 ± 0.03 | refuses, although right |
| 0.5 | 0.34 | 1.02 ± 0.04 | refuses, although right |
| 0.2 | 0.25 | 0.94 ± 0.02 | refuses |
| 0.06 | 0.25 | 0.88 ± 0.01 | refuses |
| 0.06 | 0.19 | 0.93 ± 0.02 | accepts |
| 0.06, 10 coordinates | 0.19 | 0.90 ± 0.01 | accepts |
| 0.06, 10 coordinates | 0.10 | 0.95 ± 0.01 | accepts |

So accepted draws can still be too narrow, by 10 % in the last row, and nothing bounds this in other cases. And a wide separator is refused
without need. The table was measured before the states were counted; the cutoff is the same.
The first and the last limit are `@test_broken` in `test/f60_likelihood.jl`.
