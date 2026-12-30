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
variance. This check also runs below 30 chains, including the default single draw.
With one draw the estimated scatter is zero. A noisy diagonal estimate can cause a false
alarm, and a coordinate check can miss cancellation along a slanted direction.
