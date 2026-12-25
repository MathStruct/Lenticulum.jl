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
4. **NCE also learns the absolute level:** $\log Z$ is within 0.16 of 0 with broad noise and within 0.02 with the mixture. The other two losses leave it free.
5. **On the circles the weight of the rare circle still varies** between seeds and losses, by a fifth. In the law it is 0.1.

## Not covered

- **Two dimensions only.** NCE against broad noise gets hard when data and noise are easy to tell apart, which is the usual case in many dimensions; this was not tested.
- **No sampling.** Whether such an energy can be sampled as well as a diffusion model, its products with other relations and soft evidence are part (b) of F12.
- One network size, one training length and one setting of each loss. The losses cost different amounts per step, and this was not evened out.
