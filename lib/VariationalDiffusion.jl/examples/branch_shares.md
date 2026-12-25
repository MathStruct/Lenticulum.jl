# Branch shares of implicit relations

Run `julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/branch_shares.jl` from the repository root
(5.5 minutes on 4 threads; `LENTICULUM_SMOKE=true` runs it at small size, to check the script). It completes
the benchmark of [[calibration]], which measures whether the roots of a query lie on the branches of a
relation. Here the question is whether a query gives each branch its **probability**
([[RQ-009 Calibrated Samples from an Energy in Every Polarity]]).

## Setup

- **Laws** in $\mathbb R^2$, data noise $s=0.02$:
  - the circle, uniform in angle;
  - the **D-curve**: the upper half of the unit circle and the lower half of the ellipse $y=-2\sqrt{1-x^2}$, uniform in arc length;
  - two circles of radius 1 and 2 with weights 0.9 and 0.1, uniform in angle;
  - the **pitchfork** $xy=y^3$: the line $y=0$ for $\lvert x\rvert\le1$ and the parabola $x=y^2$ for $\lvert y\rvert\le1$, uniform in arc length.
- **Exact shares**: the conditional density on the slice by quadrature, cut half way between neighbouring
  branches. It agrees with the small-noise formula ($1/\lvert\det\rvert$ of the slice against the normal) to
  0.002, which confirms the shares derived in RQ-009: 0.631 for the lower branch of the D-curve at $x=0.8$, and
  0.053 and 0.026 for the two outer branches of the circles together at $x=0$ and $x=0.9$.
- **Metric**: the total variation between the measured and the exact shares. Each sample counts for the nearest
  branch. The part of the samples farther than $\tau=0.1$ from every branch is reported beside it.
- **Exact field**: `implicit_sample` with the closed-form predictor of the law, a mixture of 400 components
  (its own shares are within 0.005 of those of the curve). 100 steps, 1000 samples. So only the sampler can err. Three variants:
  replacement of the clamp alone, `resample = 3` (RePaint), and `smc = true`.
- **Learned**: an MLP (18k parameters) trained on samples at all noise levels for 8000 steps, two seeds; sampled with `resample = 3`.
- **Roots**: the stable roots of the learned field for $t\le0.01$, with equal weights. `implicit_mixture`
  returns this for a predictor without an energy.

## Measured (2026-12-25, Julia 1.12.7)

Means of the total variation over the queries with several branches. "Exact draws" is the value that 1000
independent draws would have on average (normal approximation).

| law | replacement | `resample = 3` | `smc` | exact draws | learned | roots | equal weights on the true branches |
|---|---|---|---|---|---|---|---|
| circle | 0.012 | 0.004 | 0.009 | 0.013 | 0.019 | 0.000 | 0.000 |
| D-curve | 0.046 | 0.025 | 0.014 | 0.012 | 0.043 | 0.047 | 0.047 |
| two circles | 0.024 | 0.019 | 0.024 | 0.015 | 0.068 | 0.327 | 0.344 |
| pitchfork | 0.135 | 0.104 | 0.033 | 0.018 | 0.040 | 0.048 | 0.048 |

Single queries, with the part of the samples off the branches in brackets:

| query | exact shares, lowest first | replacement | `resample = 3` | `smc` | learned, two seeds | equal |
|---|---|---|---|---|---|---|
| D-curve, $x=0$ | 0.500 0.500 | 0.029 (0.07) | 0.024 (0.00) | 0.005 (0.00) | 0.022 (0.01), 0.008 (0.01) | 0.000 |
| D-curve, $x=0.8$ | 0.631 0.369 | 0.110 (0.60) | 0.055 (0.38) | 0.046 (0.08) | 0.100 (0.47), 0.095 (0.42) | 0.131 |
| D-curve, $x=0.9$ | 0.650 0.350 | 0.116 (0.71) | 0.075 (0.55) | 0.033 (0.25) | 0.096 (0.61), 0.089 (0.60) | 0.150 |
| D-curve, $y=-1.5$ | 0.500 0.500 | 0.016 (0.00) | 0.001 (0.00) | 0.003 (0.00) | 0.035 (0.00), 0.015 (0.00) | 0.000 |
| two circles, $x=0$ | 0.026 0.474 0.474 0.026 | 0.023 (0.00) | 0.034 (0.00) | 0.025 (0.00) | 0.024 (0.03), 0.036 (0.02) | 0.447 |
| two circles, $x=0.9$ | 0.013 0.487 0.487 0.013 | 0.053 (0.47) | 0.021 (0.25) | 0.034 (0.06) | 0.030 (0.53), 0.040 (0.48) | 0.474 |
| two circles, $x=1.5$ | 0.500 0.500 | 0.009 (0.77) | 0.001 (0.35) | 0.020 (0.00) | 0.169 (0.88), 0.197 (0.88) | 0.000 |
| pitchfork, $x=0.25$ | 0.370 0.261 0.370 | 0.146 (0.03) | 0.147 (0.00) | 0.048 (0.00) | 0.057 (0.07), 0.086 (0.11) | 0.072 |
| pitchfork, $x=0.8$ | 0.348 0.304 0.348 | 0.124 (0.00) | 0.070 (0.00) | 0.028 (0.00) | 0.018 (0.01), 0.043 (0.01) | 0.030 |

## What it shows

1. **Replacement is biased even with the exact field.** Where the slice is oblique to the curve, many samples do
   not reach a branch: 60 % at $x=0.8$ on the D-curve, still 38 % with three resamplings. On the pitchfork
   the shares themselves are wrong by 0.07 to 0.15.
2. **`smc` removes most of it** with the same number of steps as plain replacement, but it needs an energy. On the D-curve and the pitchfork the shares improve, from 0.046 to
   0.014 and from 0.135 to 0.033 (exact draws: 0.012 and 0.018). On the circle replacement is already as good as exact draws. On the two circles the
   shares do not improve (0.024 for both, exact draws 0.015), but fewer samples miss the branches: at $x=1.5$ almost none instead of 77 %. The
   shares alone do not show this, since a sample far from every branch still counts for the nearest. At $x=0.9$ on the D-curve 25 % of the
   samples are still off the branches. A run with more samples or steps was not made.
3. **Roots with equal weights say nothing about probability.** On the two circles they are wrong by 0.33. On the
   symmetric queries they are right by symmetry. The circle alone therefore hides this error.
4. **The learned field finds the shares about as well as the sampler allows on the D-curve.** At $x=1.5$ on the two circles, where only the outer
   circle with 10 % of the data is left, 88 % of its samples are off the branches, against 35 % with the exact field.
   There the model errs too. On the pitchfork its shares are closer than those of the exact field with the same sampler. Why was not examined.
5. **The error depends on the direction of the query.** The D-curve is easy with $y$ clamped and hard with $x$ clamped near 1.

## Not covered

One noise width, one network size, two seeds, one number of steps. Learned models with an energy are in [[energy_shares]]. The width of the samples within a
branch is not measured. The redundant arm, whose answers form a curve and not separate branches, is in [[redundant_arm]].
