#implementation

> Samples of a query, not only its modes: the reverse diffusion with the hard-clamped
> coordinates replaced at every step. Root finding returns the most typical answer of each
> basin; `implicit_sample` returns draws from $p(z_F \mid z_C)$, and so an independent check of
> the branch weights that `implicit_mixture` estimates from Laplace masses.

> Sources: code: `sampler.jl`, `twisted.jl`; Wu et al., *Practical and Asymptotically Exact Conditional Sampling in Diffusion Models*, NeurIPS 2023 (§6); Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020 (the ancestral step); Song et al., *Score-Based Generative Modeling through SDEs*, ICLR 2021 (imputation by replacement); Lugmayr et al., *RePaint*, CVPR 2022 (resampling); Kingma et al., *Variational Diffusion Models*, NeurIPS 2021 (log-SNR)
>
> Bibliography: [[Bibliography#^wu2023tds|Wu et al. 2023]] · [[Bibliography#^ho2020ddpm|Ho et al. 2020]] · [[Bibliography#^song2021sde|Song et al. 2021]] · [[Bibliography#^lugmayr2022repaint|Lugmayr et al. 2022]] · [[Bibliography#^kingma2021vdm|Kingma et al. 2021]] · [[Bibliography#^ho2022cfg|Ho & Salimans 2022]]
>
> Theory: [[Implicit Diffusion Learners]] · [[Inference Signatures]] · [[Mixture Belief]]

## 1. The sampler

From $x_T \sim \mathcal N(0, I)$, each step $t \to u < t$ draws from the Gaussian
$q(x_u \mid x_t, \hat x_0)$ with Tweedie's $\hat x_0 = (x_t - \sigma_t\hat\varepsilon)/\alpha_t$ (DDPM's
ancestral step, written for the VP-SDE's $\alpha_t, \sigma_t$), then overwrites the clamped
coordinates by $\alpha_u z_{0,C} + \sigma_u\xi$, the clamp's own forward marginal. The last step
returns $\hat x_0$ with the clamps set exactly. With `resample = r` each step is followed by
re-noising $u \to t$ and repeating, $r$ times (RePaint), so that the free coordinates catch up
with the clamp.

`ρ` uses the polarity encoding of the solvers: `Inf` is clamped, `0` is free. Soft evidence
(finite positive `ρ`) needs `twisted = true` (§6), which is consistent. Without it the call is refused: guidance alone (DPS and
relatives) is approximate, and a silent approximation here would undermine the sampler's use as a check.

## 2. Design decisions

- **Uses the predictor, not the nodes.** The field's fixed nodes are a quadrature for root
  finding; a sampler needs the whole noise range.
- **A grid uniform in log-SNR.** A grid uniform in $t$ spends almost no steps at low noise, where
  the density has its fine structure: with 100 steps on the unit-circle mixture (data width
  0.05) the samples' radial spread was 0.034; with the log-SNR grid it is 0.047.
  The implementation uses $\log(\alpha_t/\sigma_t)$, half the power log-SNR of
  [[schedule]] §3. A constant factor leaves the uniform grid unchanged (LP-018.10).
- **Batched like the field.** With `m.batched` all chains go through the network in one call per
  step; otherwise one call per chain. Both give identical draws for the same `rng`.

## 3. Measured on the circle

The mixture of 128 components on the unit circle (width 0.05), upper half three times heavier:

| | upper branch | $\lvert y\rvert$ |
|---|---|---|
| exact, given $x = 0.3$ | 0.75 | $0.952 \pm 0.052$ |
| `implicit_sample`, 100 steps, no resampling | 0.74 | $0.927 \pm 0.065$ |
| `implicit_sample`, 100 steps, `resample = 3` | 0.75 | $0.951 \pm 0.048$ |
| `implicit_mixture` (Laplace weights) | 0.78 | modes at $\pm 0.954$ |

Plain replacement gets the branch frequencies right but pulls the samples towards the centre: the
free coordinate's early history does not know where the clamp is. Three resamplings fix it, at
four times the cost. Unconditionally (nothing clamped) the samples have radius
$0.999 \pm 0.047$, against $1.001 \pm 0.050$ for the data.

## 4. Corrector steps and reweighting

`corrector = :langevin | :mala` adds Markov chain steps at every noise level, and `smc = true`
weights and resamples the chains as a sequential Monte Carlo sampler over the levels. For a
single model the reverse process is already consistent, and these options only refine it.
They exist for products of relations, whose summed scores are not the scores of the noised
product ([[product]] §5). With `smc` the clamped coordinates follow $\alpha_u z_{0,C}$ without noise;
on the circle above, clamped at $x = 0.3$, it gives the upper branch 0.75 without RePaint's
resampling (a test).

With a learned energy `smc` gives the branches the weights of that energy, and denoising may leave these wrong at low noise.
In [[energy_shares]] a circle with 10 % of the mass was lost in this way, while `resample = 3` kept it.

## 5. Held clamps and guidance

For a predictor with noise blocks ([[predictor]] §6), `clamp_level = tmin` holds every fully
clamped block at that level for the whole reverse diffusion, instead of replacing it by its
forward marginal. The network sees the clamp clean, as in training with independent block
times, and the free coordinates follow the conditional score. Blocks that are only partly
clamped (half an image) are still replaced. `guidance = w` mixes in the unconditional
prediction, $(1 + w)\,\hat\varepsilon(x, z_C) - w\,\hat\varepsilon(x, \varnothing)$, with the held blocks at level 1
where they are noise (classifier-free guidance, Ho & Salimans 2022).

On two components at $(\pm1, \pm1)$ of width 0.1, $x$ clamped at 1, 2000 draws (exact
conditional $\mathcal N(1, 0.1^2)$):

| | mean of $y$ | std of $y$ |
|---|---|---|
| replacement | 0.981 | 0.142 |
| held clean | 1.005 | 0.098 |
| held, guidance 2 | 1.010 | 0.094 |

Replacement lags behind the clamp and comes out too wide; holding it gives the conditional. For
an exact model guidance only sharpens; it is meant for a learned one whose conditional is too
weak (MNIST, [[MNIST in Both Directions]] §6). Held clamps do not combine with correctors or
SMC.

## 6. Soft evidence: the twisted sampler

`twisted = true` samples the model's reverse process times the likelihood $g_0(x)=\exp(-\tfrac12\sum_i\rho_i^2(x_i-z_{0,i})^2)$ (Wu et al. 2023, backlog F4f). The present state $x_t$ of a chain gives a
guess of that likelihood through Tweedie's estimate,

$$\tilde g_t(x_t)=\prod_{i:\rho_i>0}\mathcal N\!\left(z_{0,i};\ \hat x_{0,i}(x_t),\ \rho_i^{-2}+\sigma_t^2\right),$$

up to a constant factor in each level: the code leaves out the normalisation, which is the same for all chains. Each ancestral step $\mathcal N(\mu, s^2I)$ is moved to $\mathcal N(\mu+s^2\nabla\log\tilde g_t, s^2I)$, and the weight

$$w=\frac{\mathcal N(x_u;\mu,s^2)}{\mathcal N(x_u;\mu+s^2\nabla\log\tilde g_t,s^2)}\cdot\frac{\tilde g_u(x_u)}{\tilde g_t(x_t)}$$

corrects the move. The product of the weights leaves only the last $\tilde g$, which is the likelihood itself ($\sigma$ is set to 0 there). So the guess affects only the variance, and the draws are consistent as $n$ grows. The chains are resampled when
fewer than half are effective. The gradient needs the vector-Jacobian product of the noise prediction (`epsilon_vjp_input`), no energy.

The oracle test (`test/f4f_twisted.jl`) compares with the exact posterior of random mixtures, and in 8 steps, where the reverse process is not the mixture any more, with that process reweighted.

**How sharp may the evidence be?** `examples/twisted_sampler.jl`: mixtures of 4 Gaussians of width 0.1, evidence of width $1/\rho$ on every coordinate, 100 steps, 2000 chains, means of 10 random cases:

| $d$ | $\rho$ | error of the mean, in posterior standard deviations | spread / exact | distinct draws |
|---|---|---|---|---|
| 2 | 1, 10, 100 | 0.04, 0.08, 0.03 | 0.99, 0.98, 1.00 | 90 %, 79 %, 59 % |
| 8 | 1, 10, 100 | 0.03, 0.06, 0.06 | 0.97, 0.97, 1.00 | 89 %, 82 %, 36 % |
| 32 | 1, 10, 100 | 0.03, 0.08, 0.32 | 0.95, 0.97, 1.03 | 89 %, 78 %, 11 % |

With 200 chains the last mean is off by 0.72, and 400 steps only lower the 0.32 to 0.24. In 2 dimensions the shares of the components are off by at most 0.025 (TV). In 8 and 32 dimensions
the evidence mostly names one component, so these cases say little about shares.

**Hard clamps** (F55). `Inf` in `ρ` beside the soft evidence, or alone, is the limit $\rho_i^{-2}=0$. In the last step the clamped coordinates are set to $\alpha z_{0,i}$, and the chain is weighted by the density of the ancestral step at that value. This is the
same convention as with `smc`, but needs no energy. A clamp outside the data costs chains: two components with shares 0.3 and 0.7, both $\delta$ standard deviations from the clamp, 200 steps, 10 runs (`examples/twisted_sampler.jl`):

| $\delta$ | 0 | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|
| error of the share, 1000 chains | 0.021 | 0.061 | 0.052 | 0.050 | 0.073 | 0.233 |
| error of the share, 8000 chains | 0.006 | 0.008 | 0.011 | 0.015 | 0.041 | 0.087 |

The means over the runs lie between 0.29 and 0.32, so this is scatter, not bias.

**With trained networks** (`examples/twisted_network.jl`: the energy networks and queries of [[energy_shares]], two seeds, 1000 chains, 5 runs), mean TV of the branch shares from the law:

| | twisted | `resample = 3` |
|---|---|---|
| D-curve, clamps | 0.038 | 0.042 |
| circles, clamps | 0.051 | 0.024 |
| D-curve, $x\sim\mathcal N(0.5,0.3^2)$ | 0.022 | not possible |
| circles, $x\sim\mathcal N(0.5,0.3^2)$ | 0.025 | not possible |

So use it for soft evidence, and `resample` for clamps alone. For clamps the twisted sampler is better only at $x=0.8$ and $0.9$ on the D-curve, where `resample` is off by about 0.1 in every run; elsewhere it scatters more, up to 0.19 in one run. If the evidence is as broad as here, there is
also a simpler way: draw without evidence and weight the draws by the likelihood. 40000 such draws were within 0.003 of the law.

DPS, ΠGDM, DiffPIR, DDRM, DAPS and MCG were compared with it on known posteriors ([[posterior_samplers]]). None is as good, so the library has only this one.

**Products** (F56). A `ProductRelation` works too, with or without evidence and without an energy; the weights also correct the summed scores ([[product]] §5). It refuses a start that is not noise, a relation narrower than the noise at `tmin`, weights that leave no normalisable law, and too few steps. From 30 draws on it also checks for strong separators, and below that it warns ([[twisted]]), using the curvature of both soft evidence and a likelihood given as a function. For a single relation the first two are not checked; the error is the same there, as in plain sampling.

**A likelihood as a function** (F60, `likelihood = f`; `test/f60_likelihood.jl`). `f(Z, v)` returns the log-likelihoods of the clean states in the columns of $Z$, and their gradients if it has them. It is one more factor of $\tilde g$: $\exp f(\hat x_0(x_t), v)$ with $v=\sigma_t^2$ ($\gamma\sigma_t^2$ for a product) before the last level, and
$g(Z)=\exp f(Z,0)$ of the draws at the last. With $r$ the unguided step and $\tilde r$ the guided one, the weights of a chain multiply to

$$\tilde g_T(x_T)\prod_{t\to u}\frac{r(x_u\mid x_t)}{\tilde r(x_u\mid x_t)}\,\frac{\tilde g_u(x_u)}{\tilde g_t(x_t)}=g(Z)\prod_{t\to u}\frac{r(x_u\mid x_t)}{\tilde r(x_u\mid x_t)} .$$

- *Exact as $n$ grows:* the law is that of the model's reverse process in the given number of steps, times $g$. The guesses at $v>0$ cancel. The vector that moves a step may be anything computed from the present state, so the gradient may be wrong or missing. For this the guesses must be finite: a chain excluded early cannot come back. `-Inf` is allowed at $v=0$, so $g$ may be a hard constraint.
- *Approximate:* the reverse process itself (steps, `tmin`, the network), as without a likelihood; the cap on the weights of a product, also as before; and everything at finite $n$, as in the table below.
- *Clamps* are filled in before the function is called.
- *The guidance is limited* to 10 standard deviations of the noise per step and coordinate, only when a function is given. The weights are right for any guidance, and good guesses asked for 0.1 to 4 in trial runs (root mean square over the chains, the largest of a run). Without the limit the case $d=2$, $\rho=100$ with $v$ ignored in the table below had the error 822 instead of 0.19: some runs threw all chains far away, and 41 % distinct draws did not show it.
- *Not checked:* that $g$ times the model has a finite integral, and that the gradient belongs to $f$.

- *The checks of a product* at the end ([[product]] §5) need the curvature of $g$. They measure it at the draws and count it like soft evidence. The measurement can miss narrow peaks and walls, so for a function they warn, instead of refusing, where they find no normalisable law.

What the guess costs, for a Gaussian of width $1/\rho$ given as a function (`examples/twisted_likelihood.jl`: mixtures of 4 Gaussians of width 0.1, 100 steps, 2000 chains, means of 10 random cases). Error of the mean in posterior standard deviations, and in brackets the share of distinct draws:

| $d$ | $\rho$ | widened by $v$ | $v$ ignored | widened, no gradient | 0 before $v=0$ |
|---|---|---|---|---|---|
| 2 | 1 | 0.04 (90 %) | 0.03 (89 %) | 0.03 (71 %) | 0.03 (64 %) |
| 2 | 10 | 0.08 (79 %) | 0.14 (88 %) | 0.08 (74 %) | 0.10 (20 %) |
| 2 | 100 | 0.03 (59 %) | 0.19 (83 %) | 0.04 (54 %) | 1.11 (1 %) |
| 8 | 1 | 0.03 (89 %) | 0.03 (90 %) | 0.03 (87 %) | 0.04 (25 %) |
| 8 | 10 | 0.06 (82 %) | 0.07 (82 %) | 0.07 (78 %) | 0.27 (8 %) |
| 8 | 100 | 0.06 (36 %) | 0.22 (71 %) | 0.08 (30 %) | 5.15 (0 %) |

The share of distinct draws does not show the error of the second column. So widen a sharp likelihood. If $-\log g$ has curvatures up to $\kappa$, a factor $1/(1+\kappa v)$ does it, which is exact for a Gaussian of the same width in all directions. The gradient matters less here than the width.

What the cap on the weights of a product costs (`_capped`, [[product]] §5). It acts strongly where a sharp $g$ has peaks at places with different rates. Example: $\mathcal N(0,1)^2$ and two peaks of width 0.02 at 0 and 3, scaled so that each has half of the posterior. Share of the far peak in 24 runs of 2000 chains (the same script; mean ± standard error, exact 0.5):

| steps | 60 | 150 | 400 |
|---|---|---|---|
| with the cap | 0.590 ± 0.017 | 0.604 ± 0.023 | 0.623 ± 0.025 |
| without | 0.784 ± 0.010 | 0.633 ± 0.021 | 0.572 ± 0.020 |

So at 60 steps the cap moves 0.19 of the mass; the review of #263 measured 0.27 with another guess. Here it happens to help. With more steps the difference is within the scatter, but the share is still about 0.1 off, with the cap or without: 2000 chains are too few for such peaks, and one run scatters by about 0.1. Do not trust the shares of far, sharp peaks.

Limits: not combined with correctors, `smc`, held clamps or guidance; the weights are not returned (the last resampling gives equal weights). Not measured: the time on a GPU. Backlog F60.

Related: [[implicit]], [[product]], [[proxdm]], [[MNIST in Both Directions]]

## LP-113 review fix

The log-SNR grid used to fail inside range construction or the reverse step for invalid
times or step counts. `implicit_sample` checks `steps`, `schedule.tmin` and `T` at entry.
`LP-113 VD-H3` covers the named errors and checks the VP schedule's clean endpoint at zero.

## LP-114 transition variance

The VP sampler evaluates the forward variance with `-expm1(-(t-u)β((t+u)/2))`.
The affine rate gives the exact integral over the interval, including adjacent
floating-point times. The ancestral step, held clamps, SMC and re-noising share
this calculation. The regression checks posterior standard deviations against
BigFloat arithmetic at adjacent Float32 times and separated Float64 times.

SMC throws `ArgumentError` before ESS or resampling if all particle log weights
are `-Inf` or any is `NaN`. A subset with `-Inf` still has zero mass.

The sampler starts in the promoted type of the point, precision, schedule and
time endpoints. The default end time is one in the schedule's type. Subsequent
draws use the iterate's type.

Held clamps accept noise levels in the VP schedule's closed interval `[0, 1]`.

The held sampler also promotes with a nonzero guidance weight before it draws
particles and computes times. When a precision vector has an abstract element
type, the sampler promotes with the types of its values. An all-Float32 mixture
keeps its SMC log weights and resampling offsets in Float32.
