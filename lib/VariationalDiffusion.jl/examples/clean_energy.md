# One energy for clean data, by different losses

Run `julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/clean_energy.jl` from the repository root (about 20 minutes on 4 threads,
almost all of it training; `LENTICULUM_SMOKE=true` runs it at small size, to check the script). This is F12 (a), the first part of stage X3 of
[[RQ-009 Calibrated Samples from an Energy in Every Polarity]].

[[energy_shares]] shows that an energy trained by denoising loses the weight of a separate branch at low noise. Here the energy has no noise level at all, and the
question is which **loss** gives the branches their weights. Everything is read off the energy by quadrature. No sampler is involved.

## Setup

- **Laws and queries:** the D-curve and the 90/10 circles of [[energy_shares]], data noise 0.02.
- **Energy:** $E(x)=\lvert x\rvert^2/(2\cdot1.5^2)+\mathrm{net}(x)$, two hidden layers of 128, 8000 steps of 256 samples, two seeds. The first term keeps $e^{-E}$ integrable.
- **Losses:**
  - *score*: denoising at the one level $\sigma/\alpha=0.015$. In the population this is score matching for data smoothed by this $\sigma$, as sliced score matching would be; the sliced estimator itself (L16) was not run;
  - *ED*: energy discrepancy in its contrastive form (L13), 16 perturbed points per sample, perturbations from 0.02 to 1;
  - *NCE broad*: noise contrastive estimation (L14) against $\mathcal N(0,1.5^2I)$, 4 noise points per sample;
  - *NCE mix*: the same against a Gaussian mixture with 8 components, fitted to the data by EM. Alone this mixture is a poor model (TV 0.079 and 0.115 in [[energy_shares]]).

## Measured (2026-12-25, Julia 1.12.7), two seeds

**90/10 circles**

| | held-out log-likelihood | weight of the outer circle | $\log Z$ | mean TV of the shares |
|---|---|---|---|---|
| the law | 0.257 | 0.100 | 0 | 0.002 |
| score | −5.118, −5.599 | 0.000, 0.000 | 47.4, 44.7 | 0.236, 0.063 |
| ED | 0.246, 0.239 | 0.123, 0.100 | 8.4, 25.1 | 0.055, 0.069 |
| NCE broad | 0.236, 0.238 | 0.082, 0.101 | 0.10, −0.16 | 0.010, 0.037 |
| NCE mix | 0.236, 0.234 | 0.084, 0.081 | −0.01, −0.01 | 0.016, 0.008 |

**D-curve**

| | held-out log-likelihood | weight of the lower half | $\log Z$ | mean TV of the shares |
|---|---|---|---|---|
| the law | 0.409 | 0.606 | 0 | 0.000 |
| score | 0.276, 0.266 | 0.738, 0.613 | −21.8, −18.9 | 0.131, 0.118 |
| ED | 0.402, 0.401 | 0.592, 0.633 | 11.0, 5.8 | 0.035, 0.025 |
| NCE broad | 0.382, 0.388 | 0.632, 0.624 | 0.11, −0.06 | 0.037, 0.017 |
| NCE mix | 0.390, 0.395 | 0.599, 0.606 | 0.02, 0.01 | 0.012, 0.019 |

## What it shows

1. **Contrast keeps the weights of separate branches, score matching does not.** The three contrastive losses give the outer circle 0.08 to 0.12, score matching 0.000. This is the prediction of
   RQ-009, here with the same network and data for all losses.
2. **The energies are near the best possible likelihood:** within 0.03 of the law for all contrastive losses. Energy discrepancy is the closest, by a small margin.
3. **Their shares beat those of the denoising energy** of [[energy_shares]] (0.095 and 0.104) on both laws. NCE against a fitted mixture has a mean TV of 0.016 and 0.012 over both seeds. That is below the bar from there (0.047 and 0.025, with samples), and
   below equal weights on the D-curve.
4. **NCE also learns the absolute level:** $\log Z$ is within 0.16 of 0 with broad noise and within 0.02 with the mixture. The other two losses leave it free, so their $\log Z$ has no
   meaning. For ED it is not even reproducible: on a second machine it was 10.2 and 5.0 on the D-curve and 7.1 and 24.0 on the circles, with the same likelihoods, weights and shares.
   The gradient of ED in the constant is zero up to rounding (about 6e-8 in a separate check), and Adam scales it up to visible steps (0.07 in 1000 steps there).
   For the score it is exactly zero, and $\log Z$ came out the same.
5. **On the circles the weight of the rare circle still varies** between seeds and losses, by a fifth. In the law it is 0.1.

## Sampling (F12 (b), measured 2026-12-25)

`examples/clean_sampling.jl` (about 15 minutes on 4 threads, most of it training) takes the energies trained by *NCE mix* and draws from $e^{-E}$ times some evidence, on both laws with two seeds:

- **clamps:** the 11 queries of [[energy_shares]];
- **product:** the law times the relation $y=x$, with width 0.05;
- **soft evidence:** $x\sim\mathcal N(0.5,0.3^2)$, which `implicit_sample` refuses.

Two samplers. **Importance:** 10000 draws from the fitted mixture *given the evidence*, in closed form, with a tenth from the broad reference, weighted by the energy. **Tempering:** sequential Monte
Carlo with 1000 chains from the reference $\mathcal N(0,1.5^2I)$, with adaptive temperatures and MALA moves, repeated 5 times. The baseline is the energy network with noise levels, 1000 samples: `resample = 3` for clamps, and
`ProductRelation` with 3 MALA moves per level for the product, without and with `smc`, repeated 5 times.

Mean TV of the branch shares from the law:

| | energy itself | importance | tempering | network with noise levels | the same with `smc` |
|---|---|---|---|---|---|
| D-curve, clamps | 0.015 | 0.016 | 0.035 | 0.039 | |
| D-curve, product | 0.020 | 0.024 | 0.028 | 0.025 | 0.233 |
| D-curve, soft evidence | 0.006 | 0.006 | 0.028 | refused | |
| circles, clamps | 0.012 | 0.013 | 0.029 | 0.021 | |
| circles, product | 0.022 | 0.024 | 0.062 | 0.019 | 0.067 |
| circles, soft evidence | 0.006 | 0.012 | 0.050 | refused | |

With 10 moves instead of 3, without `smc`, the network has 0.039 and 0.019 on the products.

| | importance | tempering | network with noise levels |
|---|---|---|---|
| evaluations of the network per query | 10000 | 45000 to 72000 | about 800000 (clamps), 1400000 (product) |
| seconds per query | 0.03 to 0.8 | 0.4 to 2 | 6 (clamps), 18 to 19 (product) |
| mean error of the log evidence | 0.01 to 0.05 | 0.04 to 0.08 | not available |

A value and a gradient count as two evaluations; those of the noise levels are counted from the steps, not measured. The times were taken with four queries at once.

1. **The gate of X3 is passed on these laws.** Importance sampling has a mean TV of 0.006 to 0.024: better than the network with noise levels on clamps, level with it on the product, and at about a hundredth of the evaluations.
2. **On the product the clean energy is not more accurate, only cheaper.** The network with noise levels keeps the weights there if `smc` is off. With `smc` it follows its energies at low noise, which have
   lost the weights ([[energy_shares]]): the outer circle then gets almost nothing instead of 0.05. The first version of this note compared only with `smc = true` and claimed a lead on products. That was wrong; the orchestrator's review found it.
3. **Soft evidence is no special case,** and `implicit_sample` refuses it.
4. **The fitted mixture is a good proposal in the plane.** On average 17 to 47 % of the draws are effective, 6 % in the worst query ($x=1.5$ on the circles).
5. **The evidence comes with it.** The estimated log density of $x$ separates the range of the law from values outside it perfectly (AUROC 1.000 for all four networks).
6. **Tempering varies from run to run.** The TV of one run lies between 0.000 and 0.155; one run per query says little.

The first run of the tempering was wrong: a closure overwrote the log density of the chains before the acceptance test, and the log evidence was off by 2 to 17. The script now
checks both samplers on a Gaussian with known answers before it starts.

## Not covered

- **More dimensions, for the samplers too.** The effective part of the proposals falls with the dimension wherever the mixture is a poor fit (backlog F53).

- **Two dimensions only.** NCE against broad noise gets hard when data and noise are easy to tell apart, which is the usual case in many dimensions; this was not tested.
- One product and one soft observation. The shape within a branch was not measured, only the shares and the evidence.
- For the baseline, one step size of the correctors (0.5).
- One network size, one training length and one setting of each loss. The losses cost different amounts per step, and this was not evened out.
