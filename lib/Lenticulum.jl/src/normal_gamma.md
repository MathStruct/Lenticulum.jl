#implementation

> A mean and a variance shared by a plate of observations, as one variable with an exact posterior: `NormalGammaBelief`, `NormalGammaPrior`, `SharedNormalFactor` and the constructor `shared_normal_plate!`. Backlog row U4.

> Sources: the conjugate update is the textbook one, derived below. code: `normal_gamma.jl`; tests: `test/normal_gamma.jl`, against numerical integration.

## Theory

Per dimension, with $\lambda=1/\sigma^2$, the belief is $q(\mu,\lambda)\propto\lambda^{\nu}\exp\bigl(-\tfrac\lambda2(\kappa(\mu-m)^2+S)\bigr)$: $\lambda\sim\mathrm{Gamma}(\nu+\tfrac12,S/2)$ and $\mu\mid\lambda\sim\mathcal N(m,1/(\kappa\lambda))$.
An observation $x\sim\mathcal N(\mu,1/\lambda)$ sends $(\nu,\kappa,m,S)=(\tfrac12,1,x,0)$. A product is

$$
\nu=\nu_1+\nu_2,\quad \kappa=\kappa_1+\kappa_2,\quad m=\frac{\kappa_1m_1+\kappa_2m_2}{\kappa},\quad S=S_1+S_2+\frac{\kappa_1\kappa_2}{\kappa}(m_1-m_2)^2 .
$$

The usual sums $\sum x$ and $\sum x^2$ would need $\sum x^2-(\sum x)^2/n$, which loses its digits in `Float32` when a mean is large against the spread; here nothing large is subtracted. In the test with a mean 1000 times the spread and 2000 observations, `Float32` gives the variance to $10^{-3}$.

**Free energy.** With $Z(q)=\int\!\!\int q=\sqrt{2\pi/\kappa}\,\Gamma(a)\,b^{-a}$ per dimension ($a=\nu+\tfrac12$, $b=S/2$), a factor $f$ with incoming message $m$ and belief $q\propto fm$ contributes $-\log\int fm+\langle\log m\rangle_q$, whatever the scale of $m$.
On a tree the Bethe free energy is $-\log p(x)$, exactly.

**A new observation** has a Student-t distribution with $2a$ degrees of freedom (`predictive`). As a message it is sent as the Gaussian with its mean and variance.

**Rounding.** The belief keeps its mean as a rounded number and the remainder that rounding took (`m` and `e`). Without the remainder every later distance to the mean is off by up to half a unit in the last place, which counts where the spread is as small:
two `Float32` observations at $10^6+0.0625$ had the evidence 2.195 instead of 0.405 (LP-124, 61). The residuals of message passing compare the means with their remainders (72).

## Against batch normalisation

Batch normalisation keeps running averages of the mean and variance and uses them at test time. Here the posterior takes their place: `shared_moments` gives $\mathbb E\mu$ and $\mathbb E\sigma^2$, and `predictive` adds how little a small batch says. It is not batchnorm's forward pass: that
one makes every replica depend on the whole batch and is no density.

```julia
b = GraphBuilder()
shared_normal_plate!(b, :features, X; prior = (mean = 0, count = 0.1, shape = 2, rate = 1))     # X is (d, n)
g = build(b); ps, st = LuxCore.setup(rng, g)
marginals, = infer!(g, tree_schedule(g), ps, st)
shared_moments(marginals[:features]).variance
```

## Limits

- $x$ must be observed or unknown. A Gaussian message on $x$ (a noisy measurement, a random effect below $\mu$) has no conjugate answer and throws; mean-field messages would be the next step.
- $\mu$ has a mean for shapes above 1/2 only: `belief_mean` throws below, `shared_moments` gives `NaN`. The belief holds the shape minus 1/2, so a shape that rounds to zero there ($10^{-8}$ in `Float32`) is refused (LP-124, 19).
- Dimensions are independent; a full covariance would need a normal-Wishart belief.
- A message to an unknown $x$ keeps two moments of the Student-t only, and is flat until the shape exceeds 1. So the factor is not declared exact.
- A plate with a weight (minibatches) cannot share a variable (`plate!`).
- On a device: tested on JLArrays through the fixtures of `test/device_inference.jl`; on CUDA a plate of 400 observations in `Float32` agrees with the closed form (a script of the orchestrator, not in the repository).
