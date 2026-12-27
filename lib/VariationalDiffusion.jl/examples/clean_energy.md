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

## Sampling (F12 (b), measured 2026-12-26)

`examples/clean_sampling.jl` (about 40 minutes on 3 threads) takes the energies trained by *NCE mix* and draws from $e^{-E}$ times some evidence, on both laws with two seeds:

- **clamps:** the 11 queries of [[energy_shares]];
- **product:** the law times the relation $y=x$, with width 0.05;
- **soft evidence:** $x\sim\mathcal N(0.5,0.3^2)$.

Two samplers. **Importance:** 10000 draws from the fitted mixture *given the evidence*, in closed form, with a tenth from the broad reference, weighted by the energy. The mixture is the one the energy was trained against. **Tempering:** sequential Monte
Carlo with 1000 chains from the reference $\mathcal N(0,1.5^2I)$, with adaptive temperatures and MALA moves. The baseline is the energy network with noise levels, 1000 samples: `resample = 3` for clamps,
`ProductRelation` with 3 MALA moves per level for the product, without and with `smc`, and `twisted = true` for soft evidence. Everything but the baseline's clamps is repeated 10 times.

TV of the branch shares from the law: the median over queries and seeds, and the mean in brackets. For importance sampling it is that of one run, for the others the average over their runs:

| | importance | tempering | network with noise levels | the same with `smc` |
|---|---|---|---|---|
| D-curve, clamps | 0.020 (0.019) | 0.031 (0.032) | 0.022 (0.039) | |
| D-curve, product | 0.028 (0.028) | 0.048 (0.048) | 0.032 (0.033) | 0.236 (0.236) |
| D-curve, soft evidence | 0.004 (0.004) | 0.035 (0.035) | 0.022 (0.023) | |
| circles, clamps | 0.009 (0.012) | 0.031 (0.032) | 0.018 (0.021) | |
| circles, product | 0.025 (0.025) | 0.051 (0.051) | 0.019 (0.019) | 0.072 (0.072) |
| circles, soft evidence | 0.013 (0.013) | 0.042 (0.042) | 0.020 (0.020) | |

The product and the soft evidence are one query each, so there the median is over two seeds only. The shares of the energy itself, by quadrature, are off by 0.006 to 0.022. With 10 moves instead of 3, without `smc`, the network has 0.038 and 0.021 on the products.

**Cost.** Evaluations of the network for one effective draw. The number of effective draws is that of independent draws whose shares would vary as much as those of the 10 runs do:

| | importance | tempering | network with noise levels |
|---|---|---|---|
| clamps | 2, 7 | 235, 173 | 802, 802 |
| product | 3, 4 | 904, 783 | 1402, 1402 (with 10 moves 3502, 3502; with `smc` 4528, 4037) |
| soft evidence | 3, 4 | 458, 457 | 1333, 544 |

The first number is for the D-curve, the second for the circles. A value and a gradient count as two evaluations; those of the noise levels follow from the steps, and a counting network confirms them. Without weights the 1000 chains of the baseline are independent and count in full. One
query took 0.03 to 0.7 s with importance sampling, 0.3 to 1.2 s with tempering and 5 to 18 s with the noise levels, with three queries at once. The mean error of the log evidence is 0.01 to 0.07 for importance sampling and 0.05 to 0.10 for tempering.

1. **The gate of X3 is met on calibration, soft evidence and cost, but not on composition.** On clamps the median TV of importance sampling is below 0.03, and not above the baseline's. Under soft evidence it is lower than that of the
   twisted sampler. One effective draw costs less than a hundredth of the baseline's. On the product there is no improvement: 0.028 against 0.032 on the D-curve, 0.025 against 0.019 on the circles. An earlier version of this note called the
   gate passed, without having measured the cost per effective draw and with the wrong statement that `implicit_sample` refuses soft evidence.
2. **On the product the clean energy is not more accurate, only cheaper.** The network with noise levels keeps the weights there if `smc` is off. With `smc` it follows its energies at low noise, which have
   lost the weights ([[energy_shares]]): the outer circle then gets almost nothing instead of 0.05.
3. **The low cost comes from the proposal.** It holds only as long as the mixture covers the law; tempering, which does not need it, is 1.2 to 5 times cheaper than the baseline and by the median less accurate everywhere, except against `smc` on the products.
4. **The fitted mixture is a good proposal in the plane.** By the weights, 23 to 48 % of the draws are effective on average, 4 % in the worst query ($x=1.5$ on the circles).
5. **The evidence comes with it.** The log density of $x$ separates the range of the law from values outside it perfectly for all four networks (AUROC 1.000), both by quadrature and as estimated by importance sampling.
6. **Tempering varies from run to run.** The TV of one run lies between 0.000 and 0.122; one run per query says little.

The first run of the tempering was wrong: a closure overwrote the log density of the chains before the acceptance test, and the log evidence was off by 2 to 17. The script now
checks both samplers on a Gaussian with known answers before it starts.

## More dimensions (F53, measured 2026-12-25)

`examples/clean_dimensions.jl` (about 25 minutes on 4 threads) puts the 90/10 circles into $d$ dimensions: $u$ in the plane on the circles, $m$ free coordinates $h\sim\mathcal N(0,I)$, and $d-2-m$ coordinates
$\sin(a_i^\top(u,h)+b_i)$ with noise 0.05. The data lie near surfaces of dimension $1+m$, and the density is known. The energy is that of a fitted mixture with $K$ components plus a network (two layers of 128), trained by NCE on fresh
data with that mixture as the noise. The mixture is fitted to 20000 points. Queries: $u_1$ clamped at 0 and 0.6, soft evidence on $u_1$, and for $m=0$, $d\ge4$ two of the sines clamped; two seeds. $u_1=1.5$, where there is little data, is listed apart.

With $K=32$; nats below the log-likelihood of the law, mean TV of the shares, and the smallest effective part of 10000 proposals:

| $d$ | $m$ | below the law: mixture, energy | TV: mixture alone, energy | effective | TV at $u_1=1.5$: mixture, energy |
|---|---|---|---|---|---|
| 2 | 0 | 0.015, 0.014 | 0.013, 0.013 | 0.999 | 0.061, 0.058 |
| 4 | 0 | 0.301, 0.223 | 0.057, 0.028 | 0.871 | 0.030, 0.105 |
| 8 | 0 | 0.345, 0.248 | 0.045, 0.021 | 0.783 | 0.114, 0.056 |
| 16 | 0 | 0.868, 0.619 | 0.021, 0.021 | 0.107 | 0.109, 0.157 |
| 32 | 0 | 1.666, 1.244 | 0.031, 0.036 | 0.595 | 0.153, 0.110 |
| 8 | 2 | 4.6, 2.4 | 0.037, 0.024 | 0.015 | 0.015, 0.133 |
| 16 | 4 | 20.7, 15.6 | 0.033, 0.163 | 0.000 | 0.008, 0.091 |
| 32 | 8 | 57.6, 53.7 | 0.043, 0.060 | 0.003 | 0.029, 0.059 |

1. **The gate is not passed.** It asked for a TV below 0.03 and an effective part above 1 %. Near closed curves this nearly holds, up to 32 dimensions; with 4 or 8 free directions it fails.
2. **What counts is the dimension of the surface, not of the space.** 32 Gaussians cover two curves in $\mathbb R^{32}$, but not a surface of dimension 5.
3. **The likelihood improves in every case, the shares do not.** With 4 and 8 free directions the mixture alone has better shares than the energy trained on top of it.
4. **Another sampler does not repair it.** Few effective draws make the shares noisy, so for $m>0$, $K=32$ the energy was also sampled by 1000 chains tempered from the mixture given the evidence, three runs per query. Single runs have a TV between 0.01
   and 0.32 and do not agree with each other. So these numbers do not separate the error of the energy from that of the samplers. That the energy is 16 and 54 nats below the law shows that it is itself far off.
5. **With 8 components** the proposals already fail near curves: the effective part falls below 1 % from $d=4$ on at $u_1=1.5$, and from $d=8$ on at the other queries.

**A second full run on another machine** (the orchestrator's, the same day, same seeds) gives the same rows for $m=0$: TV of the energy within 0.005, likelihoods within 0.02 nats. For $m>0$ the likelihoods agree to 0.4 nats, but the
shares do not: with $K=32$ the energy has a TV of 0.114, 0.221 and 0.058 for $m=2,4,8$ instead of 0.024, 0.163 and 0.060, and a smallest effective part of 0.000, 0.000 and 0.004. So the row $d=8$, $m=2$ above was a lucky run: already with 2 free
directions the shares are not reliable, and there too the mixture alone (0.039) was better.

So a clean-energy factor does not go into the library for now. This says nothing about the other uses of the losses L13 (energies of other factors) and L14 (the constant of a network with noise levels).

## Not covered

- **Other noise.** A noise distribution that covers a surface of several dimensions, such as a normalising flow or the samples of a diffusion model (backlog F54). Also not measured: a larger network, more data, independent Metropolis steps (X4 of RQ-009), and the network with noise levels on the law of "More dimensions".

- **Two dimensions only.** NCE against broad noise gets hard when data and noise are easy to tell apart, which is the usual case in many dimensions; this was not tested.
- One product and one soft observation, with two seeds: a difference of 0.005 in TV between two samplers there is not significant. The shape within a branch was not measured, only the shares and the evidence.
- For the baseline, one step size of the correctors (0.5).
- One network size, one training length and one setting of each loss. The losses cost different amounts per step, and this was not evened out.
