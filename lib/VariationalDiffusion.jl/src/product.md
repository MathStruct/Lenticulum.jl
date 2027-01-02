#implementation

> Products of relations. Several implicit learners pooled: the field of the product is the
> weighted sum of their fields, so its stable roots are where all the relations hold at once,
> e.g. the two points where a learned circle meets a learned line. Factors may see different
> variables, with a separator term against double counting. `ProductRelation` is one more
> `AbstractImplicitRelation`, so every query function works on it unchanged, gradients flow
> back into each factor, and it can be sampled, with corrector steps and reweighting.

> Sources: code: `product.jl`, `sampler.jl`, `implicit.jl` (`AbstractImplicitRelation`, `_params_cotangent`), `answers.jl`, `examples/product_sampling.jl`; Hinton, *Training Products of Experts by Minimizing Contrastive Divergence*, Neural Computation 2002; Du et al., *Reduce, Reuse, Recycle: Compositional Generation with Energy-Based Diffusion Models and MCMC*, ICML 2023 (adding scores, and why it is not exact at $t > 0$); Roberts & Tweedie, *Exponential Convergence of Langevin Distributions and Their Discrete Approximations*, Bernoulli 1996 (MALA); Del Moral, Doucet & Jasra, *Sequential Monte Carlo Samplers*, JRSS B 2006; Skreta et al., *Feynman-Kac Correctors in Diffusion*, ICML 2025 (reweighting a product of experts)
>
> Bibliography: [[Bibliography#^hinton2002poe|Hinton 2002]] · [[Bibliography#^du2023reduce|Du et al. 2023]] · [[Bibliography#^roberts1996mala|Roberts & Tweedie 1996]] · [[Bibliography#^delmoral2006smc|Del Moral et al. 2006]] · [[Bibliography#^skreta2025fkc|Skreta et al. 2025]]
>
> Theory: [[Composing Diffusion Factors]] · [[Implicit Diffusion Learners]] · [[Open Problems in Implicit Diffusion Learning]]

## 1. The construction

An implicit learner's field $g(z) = \sum_k w_k\lambda_k\,(\varepsilon_\theta(\alpha_k z + \sigma_k\varepsilon_k, t_k) - \varepsilon_k)$
is, for an ideal predictor, the gradient of a smoothed negative log-density. A weighted sum of
such fields is therefore the field of the product of the densities:

$$g_\Pi(z) = \sum_i \beta_i\, g_i(z) \quad\longleftrightarrow\quad p_\Pi \propto \prod_i p_i^{\beta_i}.$$

`ProductRelation(m₁, m₂, …; weights = β)` implements exactly the three functions the solvers
use:

| function | product |
|---|---|
| `prior_field` | $\sum_i \beta_i g_i$ |
| `prior_jacobian` | $\sum_i \beta_i J_i$ |
| `_params_cotangent` | a tuple: factor $i$ gets the adjoint $\beta_i\lambda$ |

Parameters and states are tuples, one entry per factor: `ps = (ps₁, ps₂)`. Passing a single
parameter set raises an `ArgumentError`. Products nest, because a product is itself an
`AbstractImplicitRelation`.

## 2. What works on it unchanged

- `implicit_infer`: one answer, with clamps (`ρ = Inf`) and soft anchors as usual;
- `implicit_roots`: all answers by multi-start, e.g. the intersection points;
- `implicit_laplace`: a covariance per answer;
- `implicit_pullback`: the IFT adjoint. The cotangent of the parameters is a tuple, so a loss
  on the intersection trains every factor;
- `implicit_energy`, and ordering roots by energy, when every factor is an `EnergyNetwork`
  or a closed-form mixture (the energy of the product is $\sum_i\beta_i U_i$), and so
  `implicit_mixture` with Laplace mass weights;
- `implicit_sample`, when all factors share a noise schedule (§5).

The refactor that made this possible is small. `implicit.jl` now types its functions with
the abstract supertype, and moves the parameter loop of the pullback into `_params_cotangent`,
the one place where a product differs.

## 3. Accuracy: the smoothing bias

Pooling is exact only at zero noise. At the field's noise levels the product of the smoothed
densities is not the smoothed product, $q_t * (p_1p_2) \ne (q_t * p_1)(q_t * p_2)$
([[Open Problems in Implicit Diffusion Learning]] T9). For root finding this produces the same kind of
bias that a single relation already has (its ridge sits slightly on the inside of a bend), not a
failure. Closed-form mixtures (`GaussianMixtureEps`, $s = 0.05$), the default `field_nodes`:

| product | answers found | exact | largest distance to exact |
|---|---|---|---|
| circle ∩ line $y = x$ | 2 | 2 | 0.022 |
| circle ∩ ellipse (1.5, 0.6) | 4 | 4 | 0.029 |

The adjoint is exact for the field that is actually solved. Clamping $x = 0.95$ on circle ∩
ellipse, $\partial y/\partial x$ is −0.65669290204 by the adjoint and −0.65669290206 by finite
differences. A parameter of the ellipse gives 0.0220369733 by both.

## 4. Different variables: separators

A factor may see a subset of the joint coordinates: `relation => coords`. Its field is
evaluated on `z[coords]` and added back at those positions, and the same holds for the
Jacobian block, the JVP and VJP, the parameter cotangent and the energy. Relations on
overlapping variables compose as in a junction tree,

$$p(x, y, z) = \frac{p_A(x, y)\,p_B(y, z)}{p_S(y)},$$

exact when $x \perp z \mid y$ and both factors have the marginal $p_S$ on $y$. The separator is a
relation on the shared coordinates with weight $-1$:

```julia
ProductRelation(mA => [1, 2], mB => [2, 3], mS => [2]; weights = [1, 1, -1])
```

Without it the shared marginal is counted once per factor, $p_S^2$ instead of $p_S$: it is
sharpened, and its modes are reweighted. The constructor requires every coordinate to be seen
by some relation, and the weights of the relations that see a coordinate to sum to a positive
number, so a separator cannot outweigh its factors.

**Measured.** A chain with two blobs at $(-1,-1,-2)$ and $(1,1,2)$, weights 0.8 and 0.2 (closed-form
mixtures of width 0.05, `density_lambda`), `implicit_mixture` with no coordinate clamped:

| | main blob | second blob | sd of $y$ | other stable roots |
|---|---|---|---|---|
| with separator | 0.800 | 0.200 | 0.133 | one, weight $< 10^{-3}$ |
| without | 0.941 | 0.059 | 0.094 | two, weight $< 10^{-3}$ |

$0.941 = 0.8^2/(0.8^2+0.2^2)$: without the separator the weights are those of $p_S^2$, and $y$
is narrower by $\sqrt2$. The extra roots are compromises such as $(-1, 0, 2)$, where $A$ and $B$
disagree about $y$. They are stable but carry no mass. Division by the separator's small
density in the gap is what makes them stable, and it matters for sampling (§5).

The adjoint through such a chain (curves $y = x/2$ and $z = y^2$ with a separator, $x$
clamped) matches central differences to $10^{-5}$ for the clamp and for a parameter of $B$.

**Longer chains** (`examples/chain.jl`). $K$ relations $p_k(x_{k-1}, x_k)$ with separators on the
inner variables,

$$p(x_0, \dots, x_K) = \frac{\prod_{k=1}^K p_k(x_{k-1}, x_k)}{\prod_{k=1}^{K-1} p(x_k)},$$

so for $K \ge 3$ the outer relations share no variable and a clamp on $x_0$ reaches $x_K$ only
through the inner ones. Two problems with known answers, $K = 3, 4, 5$:

*A telephone chain.* A bit passed along $K$ links, each flipping it with probability 0.2 (from
$+1$) or 0.3 (from $-1$). Relation $k$ is a mixture of blobs at $(\pm1, \pm1)$ weighted
$\pi_{k-1}(a)\,T(a, b)$; the separators are the marginals $\pi_k$. With $x_0 = +1$ held,
`implicit_mixture` (40·2^K starts) returns every path of the bit as an answer:

| $K$ | paths found | $P(x_K = +1)$ with separators | exact $(T^K)_{11}$ | largest path-weight error | without separators | time |
|---|---|---|---|---|---|---|
| 3 | 8 of 8 | 0.6500 | 0.6500 | $<10^{-5}$ | 0.6863 (error 0.062) | 8 s |
| 4 | 16 of 16 | 0.6250 | 0.6250 | $<10^{-5}$ | 0.6785 (error 0.097) | 6 s |
| 5 | 32 of 32 | 0.6125 | 0.6125 | $<10^{-5}$ | 0.6776 (error 0.123) | 13 s |

Every path's Laplace weight is its probability $\prod_k T(x_{k-1}, x_k)$. Without the separators
each inner marginal counts twice, and the error grows with the number of inner variables.

*A chain of curves.* Relation $k$ is the curve $x_k = f(x_{k-1})$, $f(u) = 1.3\sin u$, as 65
points; $x_0 = 0.6$ is held. The answer approximates $f^K(x_0)$, and the adjoint's
$\mathrm dx_K/\mathrm dx_0$ is compared with central differences of the solve and with the true
derivative $(f^K)'(x_0) = \prod_k f'(x_{k-1})$:

| $K$ | levels | largest bias $\lvert x_k - f^k(x_0)\rvert$ | adjoint | central differences | $(f^K)'(x_0)$ |
|---|---|---|---|---|---|
| 3 | 0.002–0.05 | 0.044 | 0.8174 | 0.8174 | 0.8673 |
| 4 | 0.002–0.05 | 0.088 | 0.6763 | 0.6763 | 0.6145 |
| 5 | 0.002–0.05 | 0.134 | 0.6022 | 0.6022 | 0.3696 |
| 3 | 0.0005–0.005 | 0.006 | 0.8455 | 0.8455 | 0.8673 |
| 4 | 0.0005–0.005 | 0.017 | 0.5917 | 0.5917 | 0.6145 |
| 5 | 0.0005–0.005 | 0.032 | 0.3607 | 0.3607 | 0.3696 |

The adjoint is exact for the smoothed relation at every length. The smoothing bias
([[Implicit Diffusion Learners]] §5) adds up along the chain, about linearly in $K$, and so does
the error of the derivative. At ten times lower noise levels both shrink, the bias by about a
factor of 8 at $K = 3$, and the derivative comes within 3% of the true one at $K = 5$.

## 5. Sampling a product

`implicit_sample` runs the reverse diffusion with the summed noise prediction
$\hat\varepsilon_\Pi = \sum_i\beta_i\hat\varepsilon_i$, the summed score. At $t > 0$ that is the score of
$\prod_i p_{i,t}^{\beta_i}$, not of the noised product (T9). For root finding the error is a
small bias (§3). For sampling it is a wrong distribution: the reverse process does not end at
the product. Three remedies, all options of `implicit_sample`:

- **Corrector steps** (`corrector = :langevin` or `:mala`, Du et al.): after every reverse
  step, `corrector_steps` Langevin steps $x \leftarrow x + \eta s(x) + \sqrt{2\eta}\xi$ with
  $\eta = c\,\sigma_u^2$, which move the chains towards $\pi_u \propto \prod_i p_{i,u}^{\beta_i}$ at the
  current level. `:mala` adds the Metropolis–Hastings test, which needs log-densities.
- **Reweighting** (`smc = true`): a sequential Monte Carlo sampler for the sequence $\pi_u$. The
  ancestral step is the proposal $r(x_u\mid x_t)$, the forward noising $q(x_t\mid x_u)$ the
  backward kernel, and each chain's weight is multiplied by
  $\pi_u(x_u)\,q(x_t\mid x_u)/(\pi_t(x_t)\,r(x_u\mid x_t))$. Chains are resampled
  (systematically) when the effective sample size drops below half, and at the end. Moves
  between reweightings must leave $\pi_u$ invariant, so it combines with `:mala`, not with
  `:langevin`. This is the discrete-time form of the Feynman–Kac correctors of Skreta et al.

- **The twisted sampler** (`twisted = true`, F56): reweighting without an energy, and with soft evidence. The scores alone give the rate at which the weights must grow. With $\ell=\log(\alpha/\sigma)$,
  $$d\log w=\Big(\lVert\hat\varepsilon_\Pi\rVert^2-\sum_i\beta_i\lVert\hat\varepsilon_i\rVert^2\Big)\,d\ell .$$
  This follows from the Fokker–Planck equation of each $p_{i,t}$: in the sum over $i$ all other terms cancel or are the same for all chains (Skreta et al.). It assumes that every score belongs to one forward diffusion. See below.

**Measured** (`examples/product_sampling.jl`). Two products with exact answers: the chain of §4,
and circle (upper half three times heavier) ∩ line $y = x$ on shared variables, whose exact
product puts 0.751 on the upper intersection. 100 steps, 2000 chains, mean ± sd over six
seeds; "off" is the share of samples near no mode, "spread" the standard deviation within the
main mode (exact 0.050), time per run in seconds:

| sampler | chain: main (0.800) | off | circle: main (0.751) | off (0.008) | spread | time |
|---|---|---|---|---|---|---|
| plain | 0.736 ± 0.014 | 0.146 | 0.655 ± 0.011 | 0.081 | 0.087 | 0.5 |
| Langevin ×3, $c = 0.1$ | 0.766 ± 0.009 | 0.095 | 0.662 ± 0.007 | 0.006 | 0.050 | 2.2 |
| Langevin ×10, $c = 0.5$ | 0.788 ± 0.008 | 0.003 | 0.694 ± 0.005 | 0.006 | 0.049 | 5.3 |
| MALA ×10, $c = 0.5$ | 0.780 ± 0.003 | 0.041 | 0.695 ± 0.012 | 0.007 | 0.049 | 10.7 |
| SMC | 0.813 ± 0.035 | 0.000 | 0.760 ± 0.019 | 0.005 | 0.049 | 0.9 |
| SMC + MALA ×3, $c = 0.5$ | 0.798 ± 0.013 | 0.000 | 0.744 ± 0.019 | 0.006 | 0.050 | 4.0 |
| twisted (F56) | 0.790 ± 0.007 | 0.000 | 0.739 ± 0.009 | 0.009 | 0.051 | 2.5 × SMC |
| twisted, 200 steps | 0.806 ± 0.013 | 0.000 | 0.753 ± 0.013 | 0.010 | 0.051 | 5 × SMC |

What this shows:

- **Summed scores alone are wrong in both ways.** On the circle, 8% of samples lie off both
  intersections and the spread is 0.087. On the chain, 15% land in the compromise states of §4.
- **Corrector steps fix the shape, not the mass.** A few Langevin steps bring the spread to
  0.050 and the strays to the exact level. The split between modes stays wrong (0.69 against
  0.75): by the time the modes are separated, local moves cannot carry mass across.
- **Reweighting fixes the mass.** SMC alone gets both splits right within its seed-to-seed
  spread, at twice the cost of the plain sampler, and removes the compromise states. MALA moves
  between reweightings reduce the variance on the chain (0.013 against 0.035) by refreshing
  the resampled duplicates.
- Langevin and MALA perform about the same as correctors. MALA's test removes the
  discretisation bias inside a mode, which is small here.

`:mala` and `smc` need what plain sampling does not, log-densities: mixtures,
kernel estimates and energy networks have them, a direct ε-network does not. SMC's weights
degenerate when the proposal is poor; there are only 2000 chains and two modes here, and its
cost in higher dimensions is not measured.

**The twisted sampler on products** (`twisted.jl`, F56). It draws from $\prod_i p_i^{\beta_i}$ times the likelihood of the soft evidence, for any coordinates and all weights that leave a normalisable law, separators and nested products included. Three things differ from a single relation ([[sampler]] §6):

- **The estimate $\hat x_0$.** The $B=\sum_i\beta_i$ noise kernels that a coordinate sees multiply to one of variance $\sigma^2/B$. So the estimate is $(x-\sigma\hat\varepsilon_\Pi/B)/\alpha$, the average of the relations' estimates. Tweedie's formula with the summed prediction is off by a factor of about $1/\alpha$ at high noise, and the sampler diverges.
- **Stronger noise.** With $\sqrt\gamma$ times the noise and $(1+\gamma)/2$ times the drift along the score the weights stay the same. At $\gamma=1$ the chains are narrower than the product where $B>1$, and the weights scatter. The code uses $\gamma=4$, or less where the steps would not resolve the drift: $\gamma B\,\Delta\ell\le0.4$. If that leaves $\gamma<1$ it refuses and names the number of steps. A step is symmetric (half of the noise, the drift, the other half), so its error is of second order.
- **A cap on the weights.** At the edge between two answers the rate reaches 50 to 100, but the score takes a chain away from there within a fraction of a step. Charged for the whole step, a few chains took over: on the chain above, uncapped, the main mode got 0.67 ± 0.25 with 8000 chains and 200 steps (8 runs). So the growth of a weight in one step may exceed the mean over the chains by at most 0.3.
  With the cap it is 0.795 ± 0.007. The cap has no effect in the limit of many steps.

Products of two mixtures of 3 and 2 components with evidence on half of the coordinates, 2000 chains, 200 steps, means of 6 problems (`examples/twisted_products.jl`):

| $d$ | error of the shares (TV) | error of the mean, in standard deviations | variance / exact |
|---|---|---|---|
| 2 | 0.014 | 0.024 | 1.03 |
| 8 | 0.020 | 0.042 | 1.03 |
| 32 | 0.033 | 0.048 | 1.04 |

Steps: on three products of mixtures the variances came out 2 to 11 % too large, with 100 as with 200 steps (8000 chains). For ten copies of $\mathcal N(0,1)$ with 4000 chains (12 seeds) the variance was 11 % too large with 400 steps and 4 % with 1600, in Float64, and 15 % with 400 in Float32. Single runs scatter by about 10 %, up to 37 % too large. With a fixed $\gamma=4$ the variance for $k=10$ was 0.288 instead of 0.1 (200 steps). The cap also acts on the shares of the modes; only the cases listed here were measured.

**What it assumes, and refuses** (found by the review of F56, 2026-12-26):

- **The start.** The chains start at $\mathcal N(0,1/B)$, without a correction for the law at $T$. If the noise at $T$ does not cover the data, no number of steps repairs that: two copies of $\mathcal N(3,1)$ gave the mean 1.0 with a schedule of constant $\beta=0.1$. The difference of the two scores measures the shift. From 0.1 standard deviations
  on, in any coordinate, the sampler throws an error. It sees only where the chains start.
- **The end.** At `tmin` the chains follow the product of the *noised* relations, and the draws are their denoised estimates. Both are right only if every relation is wider than $\sigma(\texttt{tmin})$ (0.01 by default), also one with a small weight. Two copies of $\mathcal N(0,0.001^2)$ kept 0.9 % of the variance;
  $\mathcal N(0,10^{-8})$ with the weight 0.01 times $\mathcal N(0,1)$ came out with the variance 0.01 instead of $10^{-6}$ (Codex). With $l_i$ the slope $\sigma\,\partial_x\hat\varepsilon_i$ of a relation, the clean product has the local precision $\frac{\alpha^2}{\sigma^2}\sum_i\beta_i\frac{l_i}{1-l_i}$ and the draws have
  $\frac{\alpha^2}{\sigma^2}\sum_i\beta_il_i\,/\,(1-\frac1B\sum_i\beta_il_i)^2$, each plus the evidence's. The sampler averages the slopes over the chains and throws an error if the two differ enough to matter for the spread of the draws; a smaller `tmin` repairs it. *Not refused:* a relation with narrow pieces far apart in all chains'
  average, and a law that is narrow only along a slanted direction. `smc = true` ends with the same estimate and has the same error, without a check.
- **A normalisable law.** Weights of separators can be too large: $\mathcal N(0,1)$ over the root of $\mathcal N(0,\frac14)$ has the precision $1-2$. Averaged over a normalisable law the curvature of $-\log p$ is its Fisher information, so it is positive. If it is negative over the last chains, by more than three standard errors in some coordinate, the
  sampler throws an error. It sees only where the chains are, so a law that fails in the tails only is *not refused*.
- **Few chains, small errors.** The width and normalisability checks at the end need 30 chains and are skipped below, also for the default `n = 1`. A start that is off by less than 0.1 standard deviations passes, and the error stays: two copies of $\mathcal N(0.06,1)$ with constant $\beta=10^{-4}$ gave the mean $-0.013$ (Codex).
- **Extreme weights.** They are meant to be of order one. Large ones that nearly cancel are rounded before they are summed ($10^8$ and $-99999999$ are refused in Float32), and a sum near 0 starts so wide that the draws mean nothing ($10^{-20}$ twice).
- **The scores.** Each relation's prediction must be the score of *one* law under the forward diffusion. That a field is a gradient at every level is not enough. With the exact scores of $\mathcal N(\alpha(1-\alpha^2),1)$, weights 1/2 and 1/2, the mean is 0.27 instead of 0 (Codex). This cannot be checked from the predictions, so it is *not refused*.
  A trained network satisfies it only approximately. The size of that error is not measured.
- **Nested weights.** $B$ must be positive inside a nested product and in total; otherwise an error.

- **A likelihood given as a function** (F60, [[sampler]] §6) counts in the end checks like soft evidence. Its precision is the average over the draws of $-\partial_i^2\log g$, from second differences at the distance $\sigma/\alpha$ of `tmin`. This takes two more evaluations per free coordinate, each on at most 10000 draws divided by the number of coordinates (at least 100).
  This average can miss a peak of $g$ narrower than that distance, or a wall ($g=0$) that no draw is near, and is then negative for a valid law. So for a function a law without a precision is *not refused*. There is a warning if the relations and the soft evidence alone do not hold it together, and no wall was seen.
  A wrong width is refused where the measured precision is positive and the error of the relations, $\lvert\text{drawn}-\text{clean}\rvert$ times the variance of the draws, exceeds 0.1. Otherwise the width is harmless or cannot be judged.
- **A strong separator (F61).** The end checks above do not detect missing tails. For $\mathcal N(0,1)$ divided by the square root of $\mathcal N(0,0.06^2)$, the relations have precision $k=1-0.5/0.06^2\approx-138$. Evidence of precision $e=20^2$ gives a proper Gaussian with variance $1/(k+e)$.
  The sampler returned only 82 to 83 % of that variance, through `ρ` and through a likelihood function ([[LP-126 Findings of the reviews of the ten tasks]]). The suggested explanation involving an infinite second moment of the weights remains a hypothesis.
  The sampler refuses this case from 30 draws on, if they count as at least 20 independent states ([[twisted]]). Otherwise it warns that this was not checked. The cutoff is rough: accepted draws were up to 10 % too narrow in the cases measured, and wide separators are refused although their draws are right (table in [[twisted]]). It measures how much of the evidence precision the separator cancels, as described in [[twisted]]. Sharper evidence can still pass. The same product gave 94 and 97 % of the variance at $\rho=30$ and $40$, respectively.

Not measured: trained networks.

## 6. Limits

- **The separator is supplied, not derived.** It is a relation the user trains on the shared
  marginal (or a kernel estimate of it). Deriving it from a factor would need the factor's
  marginal score, which a joint diffusion model does not give in closed form.
- **Tangent intersections** are ill-conditioned: the Jacobian of the sum is nearly singular,
  so the Laplace covariance blows up along the common tangent. This is the right answer, but
  slow to converge.
- **Empty intersections.** If the relations do not meet, the stable roots are compromises
  between them, weighted by β. They are still returned; nothing flags them yet.
- **Sampling with clamps under `smc`** holds the clamped coordinates at $\alpha_u z_{0,C}$ without
  noise, so the targets are the conditionals at each level; it does not combine with RePaint's
  `resample`.

## 7. Tests

`test/runtests.jl`, "products of relations: intersections":

- the field equals the weighted sum;
- a non-tuple `ps` is rejected;
- two and four roots within 0.05 of the exact intersections;
- the adjoint for the clamp and for one ellipse parameter matches central differences
  (rtol 1e-6);
- the parameter cotangent is a tuple.

"products over different variables: separators": the field, Jacobian blocks, JVP and VJP of a
chain against central differences; the Laplace weights with and without the separator; the
adjoint through a chain of curves; the telephone chain of three relations (all 8 paths, their
weights and $P(x_3 = +1)$ within $10^{-3}$ of the exact ones); the energy; the constructor's checks.

"sampling a product: corrector steps and reweighting": circle ∩ line, plain (strays above 5%),
Langevin (strays below 1%, spread 0.05), SMC + MALA (upper share within 0.04 of 0.75); SMC on a
single clamped model; the refused combinations.

Explicit coordinate mappings are checked for emptiness before dimension inference.
