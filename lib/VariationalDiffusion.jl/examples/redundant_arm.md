# A redundant arm: answers that form a curve

Run `julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/redundant_arm.jl` from the repository root
(6 minutes on 4 threads; `LENTICULUM_SMOKE=true` runs it at small size, to check the script). It completes the
benchmark of [[calibration]] and [[branch_shares]]. There a query has a few separate answers. Here three
joint angles $q$ and the position $p=f(q)$ of the hand are related: given $q$ there is one $p$, given $p$ the
answers form a **curve**. Does a query return the whole curve, with the right density along it?

## Setup

- **Arm**: three links of length $\frac12$, joints $\lvert q_i\rvert\le1.2$, state $z=(q,p)\in\mathbb R^5$.
- **Law**: a mixture of Gaussians of width 0.06 around $(q,f(q))$, for $q$ on a grid of $22^3$ points. That is a uniform
  law of the angles with noise. Its conditional given $p$ is a mixture too, so **exact draws** are available, and its
  noise predictor is known in closed form.
- **Metric along the curve**: ten cells, five for each elbow (sign of $q_2$), cut at quantiles of the direction $\varphi_3$ of the last link.
  Reported is the total variation (TV) of the ten masses from those of 200000 exact draws.
- **Metric across the curve**: the distance $\lVert f(q)-p\rVert$, and the part of the samples where it exceeds the 99 % quantile of exact draws.
  Because of the noise in $q$, exact draws have a median distance of 0.10 to 0.12.
- **Samplers**: `implicit_sample`, 300 chains, 100 steps, with the exact field (replacement alone, `resample = 3`, `smc = true`)
  and with an MLP (19k parameters, 10000 training steps, two seeds; `resample = 3`).
- **Roots**: distinct stable roots for $t\le0.01$, from 17 starts with the exact field and 65 with the MLP (33 for hands out of reach and for clamped angles).

Without noise the density in $\varphi_3$ is $1/\lvert\sin q_2\rvert$ for each elbow, because the first two links have the Jacobian
$\frac14\sin q_2$. Draws of uniform angles, kept if the hand is within 0.01 of $p$, agree with this to a TV of 0.01 to 0.03 (a separate run, not part of the script). The
law with noise differs from it, by 0.10 at the first position below and 0.65 at the last. There the joint limits
leave a short piece of the curve, and the noise decides. So everything is compared with the law, not with the curve.

## Measured (2026-12-25, Julia 1.12.7)

**The hand is clamped.** TV along the curve, with the part of the samples off the curve in brackets. 300 independent draws have a TV of 0.06 to 0.07 on average:

| hand | exact draws | replacement | `resample = 3` | `smc` | learned, two seeds |
|---|---|---|---|---|---|
| (1.30, 0.10) | 0.100 (0.01) | 0.193 (0.05) | 0.113 (0.02) | 0.160 (0.01) | 0.137 (0.01), 0.101 (0.01) |
| (1.15, 0.35) | 0.067 (0.02) | 0.507 (0.13) | 0.430 (0.06) | 0.137 (0.01) | 0.377 (0.05), 0.350 (0.05) |
| (0.90, −0.20), at the joint limits | 0.060 (0.01) | 0.703 (0.90) | 0.504 (0.55) | 0.079 (0.02) | 0.548 (0.55), 0.531 (0.55) |

**Distinct roots** for the same positions, the cells of the curve they hit, and their median and largest distance:

| hand | exact field | learned, two seeds |
|---|---|---|
| (1.30, 0.10) | 10 in 6 of 10 cells, 0.009, 0.047 | 3 in 3, 0.061, 0.064; 4 in 4, 0.066, 0.074 |
| (1.15, 0.35) | 6 in 4, 0.002, 0.144 | 3 in 3, 0.044, 0.136; 4 in 4, 0.095, 0.150 |
| (0.90, −0.20) | 2 in 2, 0.071, 0.112 | 2 in 2, 0.115, 0.151; 3 in 3, 0.135, 0.370 |

**The hand is out of reach.** Median distance $\lVert f(q)-p\rVert$. The log density of the clamp is relative to the hand at (1.30, 0.10):

| hand | log density | exact draws | learned samples | learned roots | closest root |
|---|---|---|---|---|---|
| (1.70, 0.50) | −13 | 0.30 | 0.34, 0.35 | 0.28, 0.27 | 0.28, 0.27 |
| (0.00, 0.00) | −117 | 0.91 | 0.77, 0.77 | 0.71, 0.69 | 0.68, 0.69 |
| (−0.50, 0.50) | −11 | 0.22 | 0.31, 0.29 | 0.24, 0.22 | 0.24, 0.22 |

**The angles are clamped.** Three queries, two seeds: one root each time, within 0.025 of $f(q)$. The mean of the samples is within 0.036
of the exact mean. Their width is 0.096 to 0.130, against 0.087 to 0.099.

## What it shows

1. **The easy direction works, the redundant one is hard, and mostly because of the sampler.** Even with the exact
   field, replacement of the clamp puts much of the mass on the wrong part of the curve, and at the joint limits 90 %
   of the samples off it. With three resamplings 55 % are still off. `smc` with the exact field comes close to exact draws at all three positions.
   This is the result of [[branch_shares]] again, but larger.
2. **The learned field is about as good as the exact one with the same sampler.** So the sampler accounts
   for most of its error here. Without an energy it cannot use `smc`.
3. **Roots do not cover a curve.** The noise-free field would have a continuum of minima. With a density that varies along the curve
   only a few are stable: 2 to 4 from 65 starts for the learned field. They are good single answers, closer to the
   hand than typical draws in most cases, but no picture of the redundancy.
4. **Out of reach there is still an answer, stable roots included,** and a single root does not show it. The closest root misses the hand by 0.22 or more there. For the reachable positions the roots miss it by up to 0.15, but one root
   at the joint limits by 0.37, more than the closest roots at two of the three positions out of reach. The closest of several roots does separate the six positions: at most 0.14 within reach (the median is an upper bound for it), at least 0.22 beyond. For the median of the learned samples the check is weaker: 0.29 to 0.77 out of reach, but
   0.285 also at the joint limits, where the sampler is off. The density of the clamp separates all six, if a model has one. An earlier version of this note compared medians and called them bounds for single roots.

## Not covered

Three positions and one run of each sampler, one noise width, one network size. No learned energy, so no learned `smc`. The separation by the
closest root, at most 0.14 against 0.22, rests on six positions. More joints were not tried.
