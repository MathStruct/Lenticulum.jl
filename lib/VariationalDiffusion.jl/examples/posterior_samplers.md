# Posterior samplers under soft evidence

Run `julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/posterior_samplers.jl` from the repository root (9 minutes on 3 threads;
`LENTICULUM_SMOKE=true` runs it at small size, to check the script). Backlog F4 asked for the common samplers of diffusion models under a noisy measurement as query methods. The library has the twisted sampler for this
([[sampler]] §6). So the question is first whether any of the others is better.

**Result: none is.** The twisted sampler is about as good as exact draws in every case. The others are close to it only for weak evidence. For sharp evidence ($\rho\ge10$) their shares of the possible answers are wrong by 0.09 to 0.64, at the best of their settings; the twisted sampler's by 0.014 to 0.028. They were therefore not added to the library.

## Setup

- **Law:** mixtures of 4 Gaussians of width 0.1 in 2 and 8 dimensions, with the exact noise prediction. So no error comes from a network.
- **Evidence:** width $1/\rho$ on the first half of the coordinates, drawn from the model. There the components are only 0.2 apart in standard deviation, so several stay possible. The posterior is again a known mixture.
- **Metric:** the total variation (TV) between the exact shares of the components and the mean responsibilities of 1000 draws, and the width within the components over the exact one. Means of 8 problems. Exact draws show the scatter of 1000 draws.
- **Settings:** each method runs over a grid, and the setting with the least TV + |log width| is taken for each row, on the same problems it is judged by. This favours the other methods. The twisted sampler has no setting.
- 100 steps for all. DAPS uses six evaluations of the network in each step, and DPS, MCG, ΠGDM and the twisted sampler also need its vector-Jacobian product.

| method | source | what it does | settings |
|---|---|---|---|
| DPS (F4a) | [arXiv:2209.14687](https://arxiv.org/abs/2209.14687) | a step down $\lVert y-\hat x_0(x)\rVert$ after each reverse step | step 0.00003 to 1 |
| ΠGDM (F4b) | Song, Vahdat, Mardani & Kautz, ICLR 2023 | the score of $\mathcal N(y;\hat x_0,\rho^{-2}+r^2)$ added to the prior's | factor 1 to 256, two forms of $r^2$ |
| DiffPIR (F4c) | [arXiv:2305.08995](https://arxiv.org/abs/2305.08995) | a proximal step of $\hat x_0$ to the measurement, then noise again | $\lambda$ 0.03 to 3, $\zeta$ 0.3 and 1 |
| DDRM (F4d) | [arXiv:2201.11793](https://arxiv.org/abs/2201.11793) | measured coordinates are mixed with the measurement at each noise level | $\eta$ 0.5 to 1, $\eta_b$ 0.5 and 1 |
| DAPS (F4e) | [arXiv:2407.01521](https://arxiv.org/abs/2407.01521) | a draw of $x_0$ around the end of the deterministic flow, then new noise | $r$ 0.3 to 2 times $\sigma/\alpha$ |
| MCG (F4g) | [arXiv:2206.00941](https://arxiv.org/abs/2206.00941) | DPS, and the measured coordinates are replaced by the noised measurement | step as DPS |

The script writes them out from the idea of each paper, for a measurement of single coordinates. They were not compared with the authors' code. ΠGDM with factor 1 and $r^2=\sigma^2$ is, up to the last step, the twisted sampler without weights and resampling. The other form is $r^2=\sigma^2/\alpha^2$.

## Measured (2026-12-26, run again with wider grids 2026-12-26, Julia 1.12.7)

TV of the shares:

| $d$, $\rho$ | exact draws | twisted | DPS | ΠGDM | DiffPIR | DDRM | DAPS | MCG |
|---|---|---|---|---|---|---|---|---|
| 2, 1 | 0.021 | 0.024 | 0.053 | 0.027 | 0.032 | 0.136 | 0.052 | 0.374 |
| 2, 3 | 0.021 | 0.021 | 0.132 | 0.081 | 0.103 | 0.121 | 0.123 | 0.309 |
| 2, 10 | 0.017 | 0.023 | 0.290 | 0.132 | 0.219 | 0.220 | 0.246 | 0.185 |
| 2, 100 | 0.010 | 0.028 | 0.271 | 0.221 | 0.214 | 0.237 | 0.247 | 0.166 |
| 8, 1 | 0.023 | 0.028 | 0.074 | 0.034 | 0.051 | 0.051 | 0.062 | 0.070 |
| 8, 3 | 0.017 | 0.023 | 0.292 | 0.080 | 0.174 | 0.189 | 0.252 | 0.136 |
| 8, 10 | 0.003 | 0.014 | 0.571 | 0.094 | 0.480 | 0.525 | 0.516 | 0.204 |
| 8, 100 | 0.003 | 0.015 | 0.604 | 0.222 | 0.569 | 0.636 | 0.582 | 0.162 |
| 2, 10 with 1000 steps | 0.017 | 0.020 | 0.169 | 0.124 | 0.201 | 0.206 | 0.207 | 0.174 |

- **Width:** 0.95 to 1.01 of the exact one for the twisted sampler. For the others it is mostly within 16 %, but 0.75 for ΠGDM at $d=8$, $\rho=100$, 1.94 and 1.34 for DPS at $\rho=100$, 1.19 for DDRM at $d=2$, $\rho=1$, and 1.8 to 5.5 for MCG at $\rho\le3$. MCG treats the measurement as exact, so this is expected.
- **More steps** help little: with 1000 steps the others are still off by 0.12 to 0.21.

## What this does not say

- Only the shares and widths of an exact posterior were measured, in low dimensions. These methods were made for images, where one good reconstruction is wanted and a sampler with weights can lose its chains. [[sampler]] §6 shows that loss in 32 dimensions.
- **The settings matter, for ΠGDM most.** The first version of this note stopped at the factor 8, and its ΠGDM was off by 0.250 at $d=8$, $\rho=10$ and by 0.542 at $\rho=100$. A review found better values with larger factors. With factors up to 256 the best ones are 32 and 16, both inside the grid. The same
  problems choose the setting and judge it, so in practice the errors would be larger.
- Some of the best settings still lie at the edge of the grid: the smallest step for DPS at $d=8$, $\rho=3$, where it hardly uses the evidence, the largest step for MCG at $d=8$, $\rho=100$, and the ends of the shorter grids of DiffPIR, DDRM and DAPS in some rows. A wider grid could improve those rows somewhat.
- In a second version of DPS and ΠGDM, written independently by the orchestrator (not in the repository, other mixtures, 16 for each case), the factor 16 was the best one for ΠGDM: TV 0.11 at $d=2$, $\rho=10$ and 0.36 at $d=8$, $\rho=100$. DPS had 0.21 and 0.59 there.
- Not measured: trained networks, nonlinear measurements, measurements that mix coordinates.

Related: [[sampler]], [[implicit]], [[proxdm]], [[branch_shares]]
