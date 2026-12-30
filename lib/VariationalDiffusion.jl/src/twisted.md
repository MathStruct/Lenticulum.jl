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
variance. This check also runs below 30 chains, including the default single draw. The
curvature is estimated with random signs, so few draws are probed with several sets of
signs, at least 30 columns in all. With one set for a single draw the off-diagonal terms
decided: a valid chain $p(x,z)\,p(z,y)/p(z)$ with evidence on $z$ was refused in 93 of 400
seeds, and with 30 columns in none.

**Limits.** A coordinate check can miss cancellation along a slanted direction. The cutoff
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

So accepted draws can still be up to 10 % too narrow, and a wide separator is refused
without need.
