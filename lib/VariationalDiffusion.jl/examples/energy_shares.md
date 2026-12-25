# Branch shares of learned models with a density

Run `julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/energy_shares.jl` from the repository root
(9 minutes on 4 threads, almost all of it training; `LENTICULUM_SMOKE=true` runs it at small size, to check the script).
[[branch_shares]] measures what the samples of a query do. A model with a density can also be asked for its own shares, by
quadrature. So here the errors are separated: is a wrong share made in **training**, in **sampling**, or in the
**search for roots**? This is stage X2 of [[RQ-009 Calibrated Samples from an Energy in Every Polarity]].

## Setup

- **Laws, exact shares, metric:** the D-curve and the two circles of [[branch_shares]], data noise 0.02, total variation (TV) of the branch shares.
- **Energy network:** $E(x,t)$ with two hidden layers of 128, trained by denoising at all noise levels, 8000 steps of 512 samples, two seeds.
- **Its own shares:** $e^{-E(\alpha z,t)}$ on the slice at $t=0.002$, where $\sigma/\alpha=0.015$. No sampler is involved.
- **Samplers on it:** `implicit_sample` with `resample = 3`, which uses the field only, and with `smc = true`, which also uses the
  energy; 1000 samples, 100 steps. **Roots:** `implicit_mixture` with 32 starts and Laplace weights.
- **Gaussian mixtures:** $K$ full covariances fitted by EM to 10000 samples, the best of three starts, two seeds. In the plane this is the model of a
  mixture of factor analysers with one factor and a noise of its own per component. Queries are in closed form.

## Measured (2026-12-25, Julia 1.12.7)

Mean TV over the queries and both seeds:

| | D-curve (7 queries) | two circles (4 queries) |
|---|---|---|
| energy, its own shares | 0.095 | 0.104 |
| energy, `resample = 3` | 0.047 | 0.025 |
| energy, `smc` | 0.102 | 0.100 |
| energy, roots with Laplace weights | 0.061 | 0.098 |
| mixture, $K=8$ | 0.079 | 0.115 |
| mixture, $K=16$ | 0.047 | 0.110 |
| mixture, $K=32$ | 0.018 | 0.076 |
| equal weights on the true branches | 0.047 | 0.344 |

Distance of the samplers from the energy's **own** shares:

| | D-curve | two circles |
|---|---|---|
| `resample = 3` | 0.136 | 0.104 |
| `smc` | 0.014 | 0.023 |
| roots | 0.066 | 0.032 |

The two circles, level by level. Weight of the region beyond radius 1.5 on the whole plane, and the denoising loss per coordinate beside the smallest possible
one, from the exact predictor on the same draws:

| $\sigma/\alpha$ | weight in the law | in the energy, two seeds | loss, two seeds | smallest loss |
|---|---|---|---|---|
| 2.03 | 0.791 | 0.790, 0.792 | 0.1353, 0.1352 | 0.1351 |
| 0.72 | 0.398 | 0.398, 0.403 | 0.5347, 0.5347 | 0.5345 |
| 0.34 | 0.177 | 0.193, 0.177 | 0.6554, 0.6620 | 0.6485 |
| 0.17 | 0.102 | 0.154, 0.091 | 0.5327, 0.5394 | 0.5239 |
| 0.077 | 0.100 | 0.004, 0.004 | 0.5447, 0.5496 | 0.5279 |
| 0.015 | 0.100 | 0.000, 0.000 | 0.8589, 0.8737 | 0.8084 |

The mixtures give the outer circle 0.099 to 0.101 for $K\ge16$.

## What it shows

1. **The outer circle is lost in the energy at low noise.** While the noise joins the circles, its weight is about right. Below
   $\sigma/\alpha\approx0.1$ it is gone, in both seeds. The loss at $\sigma/\alpha=0.077$ is only 3 to 4 % above the smallest possible. This fits what
   RQ-009 (O5) quotes from the literature: a score does not see a constant between separate pieces.
2. **On the circles the field still samples the right shares.** `resample = 3` starts at high noise, where the circles are joined, and carries the
   weights down: 0.025, against 0.344 for equal weights. So a good sample share does not show that the energy is right. The D-curve does not show this:
   its shares are close to equal, and there `resample = 3` (0.047) is no better than equal weights on the true branches (0.047).
3. **`smc` samples the energy it is given.** It agrees with the energy's own shares, and so inherits their error. With the exact energy it was the better choice
   ([[branch_shares]]); with this learned one it is the worse one.
4. **The same holds within one closed curve, but less.** On the D-curve the shares of single slices are wrong by up to 0.27, although the weight of the
   lower half on the plane is within 0.11 (0.639 and 0.716 against 0.606).
5. **Laplace weights come from the energy too**, and have the same error.
6. **Slices that nearly touch the curve stay hard for the sampler.** At $x=0.9$ on the D-curve 57 % of the samples with `resample = 3` are off the branches, and
   84 % at $x=1.5$ on the circles.
7. **A mixture with 32 components has better shares** than the energy on both laws. In two dimensions this is an easy case for it.

## Weights at high noise only (F51)

`smc` goes wrong where the energy is wrong, at low noise. `examples/smc_level.jl` therefore uses its weights only down to a level $t$, and `resample = 3`
below it. The queries, networks and 1000 samples are those above; the two ends are `smc` and `resample = 3` themselves, draw for draw. Mean TV, for the learned
energy over both seeds (measured 2026-12-25, 12 minutes on 4 threads):

| weights down to $t$ | D-curve, learned | circles, learned | D-curve, exact energy | circles, exact energy |
|---|---|---|---|---|
| 0.001, `smc` throughout | 0.115 | 0.105 | 0.020 | 0.037 |
| 0.02 | 0.055 | 0.056 | 0.013 | 0.027 |
| 0.05 | 0.033 | 0.034 | 0.014 | 0.022 |
| 0.1 | 0.040 | 0.023 | 0.024 | 0.016 |
| 0.2 | 0.038 | 0.024 | 0.027 | 0.019 |
| 0.4 | 0.039 | 0.018 | 0.031 | 0.019 |
| 1, `resample = 3` throughout | 0.044 | 0.024 | 0.033 | 0.026 |

- **Stopping the weights repairs `smc`**, from $t=0.05$ to $0.1$ on: the error falls to about a third or less.
- **It is hardly better than `resample = 3` alone.** The differences are 0.01 at most, one sampler seed was run, and no level from 0.05 up is best on both laws.
- **The weights do not show where to stop.** The part of the chains that stays effective after one step is about the same for the exact and the learned
  energy (at $t=0.018$: 0.956 against 0.943 and 0.973 on the D-curve, 0.917 against 0.959 and 0.972 on the circles).
- So `implicit_sample` gets no option for it. For one model with a learned energy, use `resample`. A product of learned
  energies needs the weights ([[product]] §5) and was not measured here.

## Not covered

One network size, one training length and one weighting of the noise levels; larger networks or more training at low noise were not tried.
The held clamp of the sampler (`clamp_level`) and `RegimeFactor` itself were not run: the mixtures are fitted in the script. Other
losses are in [[clean_energy]].
