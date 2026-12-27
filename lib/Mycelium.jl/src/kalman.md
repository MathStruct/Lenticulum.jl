#implementation

> `kalman_smoother`: filtered and smoothed marginals and $\log p(y)$ of a linear-Gaussian state-space model from its $A, b, Q, H, R$, in covariance form, by a parallel scan of
> depth $O(\log N)$ or one step after the other. It keeps its accuracy in `Float32` where the precision form of [[chain]] does not.

> Sources: [[Bibliography#^sarkka2021temporal|Särkkä & García-Fernández 2021]] (arXiv:1905.13002): the elements and their two operators; the factorised form of the operator, the refinement and the measurements are from here. code: `kalman.jl`, `bench/kalman_smoother.jl`; tests: `lib/Lenticulum.jl/test/kalman_smoother.jl`.
>
> Bibliography: [[Bibliography#^sarkka2021temporal|Särkkä & García-Fernández 2021]]

## Theory

**Filtering.** The element of step $k$ holds the law $x_k\mid x_{k-1},y_k\sim\mathcal N(Ax_{k-1}+b,C)$ and the likelihood $\exp(\eta^\top x_{k-1}-\tfrac12x_{k-1}^\top Jx_{k-1})$ of $y_k$. Joining $i$ and the later $j$ needs
$D=(I+C_iJ_j)^{-1}$; all prefixes together give the filtered marginals. **Smoothing.** The element is $x_k\mid x_{k+1},y_{1:k}\sim\mathcal N(Ex_{k+1}+g,L)$, and the scan runs from the end. $\log p(y)$ is the sum of the predictive densities, one batch
once the filter is known.

**The inverse.** $I+CJ$ is not symmetric, and elimination without pivoting is not safe for it. With $J=GG^\top$ and $M=I+G^\top CG$,

$$
D=I-CGM^{-1}G^\top ,\qquad D\,C=D\,C\,D^\top+(CGM^{-1})(CGM^{-1})^\top ,
$$

so only $M\succeq I$ is factorised, and the new covariance is a sum of positive semidefinite terms (Joseph's form), not a difference. The same form is used in every update.

**Refinement of the means.** For any trajectory $\hat x$ the difference $\delta=x-\hat x$ obeys the same model with $m_0-\hat x_1$, $b_k+A\hat x_k-\hat x_{k+1}$ and $y_k-H\hat x_k$. With $\hat x$ the computed means these numbers are small, and so are the rounding errors of
smoothing them. The scan does it once by default in `Float32`. How far it moves the means tells how far off the first run was, and above a tenth of a standard deviation it warns.
Over 840 runs in `Float32` (both methods, $d\le8$, $p\le4$, variances from 1 down to $10^{-6}$ and $10^{-8}$) all 53 results that were off by more than 0.05 were scans with a warning; 27 warnings were for results within 0.01.

## Implementation

- One code for hosts and devices, by broadcasts over arrays with the time as their first axis; no scalar indexing. An operator takes $O(d)$ kernels.
- Singular $Q$ and $P_0$ are allowed: the smoother's gain skips pivots at the level of rounding. In `Float32` the scan also computes the gain from roots of $P$ and $Q$, which sees
  such a direction, and warns if that lowers the variance of a state given the next one by more than a tenth of the smoothed variance. $R$ must be positive definite.
- `:sequential` is written separately, on small matrices, so the two check each other. For `Float32` inputs it computes in `Float64`, which costs next to nothing there: in `Float32` it lost covariances where the refinement did not show it. `:auto` takes it on the host.

## Measurements

`bench/kalman_smoother.jl`, 2026-12-25, `Float32` against `Float64` on the same rounded inputs, $N=2000$ and $p$ observations per step simulated from the model, noise variances of scale $q$ and $r$, initial variance about 1. Largest error in posterior standard deviations (one random model per row):

| $d$ | $p$ | $q$ | $r$ | scan | sequential | scan without refinement | precision form ([[chain]]) |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 1e-01 | 1e+00 | 2e-06 | 1e-06 | 6e-06 | 3e-05 |
| 2 | 1 | 1e-05 | 1e+00 | 1e-04 | 2e-05 | 2e-03 | 9e-02 |
| 2 | 1 | 1e-01 | 1e-04 | 3e-05 | 2e-05 | 1e-04 | 2e-02 |
| 2 | 1 | 1e-05 | 1e-04 | 2e-04 | 6e-05 | 1e-03 | 9e-02 |
| 8 | 1 | 1e-01 | 1e+00 | 1e-05 | 2e-06 | 3e-05 | 8e-04 |
| 8 | 1 | 1e-05 | 1e+00 | 1e-03 | 8e-05 | 2e-03 | 4e+00 |
| 8 | 1 | 1e-01 | 1e-04 | 1e-05 | 3e-06 | 4e-05 | 1e+00 |
| 8 | 1 | 1e-05 | 1e-04 | 2e-03 | 2e-04 | 7e-01 | 3e+00 |
| 8 | 4 | 1e-01 | 1e-04 | 3e-05 | 6e-06 | 7e-05 | 2e+00 |
| 8 | 4 | 1e-04 | 1e-04 | 9e-04 | 2e-04 | 2e-01 | 6e-01 |
| 8 | 4 | 1e-06 | 1e-04 | 1e-01 | 6e-04 | 1e+01 | 6e-01 |
| 8 | 4 | 1e-06 | 1e-05 | 9e+00 | 1e-03 | 1e+02 | 5e-01 |
| 8 | 4 | 1e-06 | 1e-06 | 7e+01 | 2e-03 | 4e+02 | 2e+01 |

Times on one CPU thread, in ms, `Float64`, while test suites ran:

| $N$ | $d$ | scan | sequential |
|---|---|---|---|
| 1000 | 2 | 3.0 | 8.1 |
| 1000 | 8 | 52.4 | 20.1 |
| 20000 | 2 | 51.4 | 162.5 |

Checked on CUDA by the orchestrator (RTX 3080, `Float32`, 2026-12-25), here with $q$ and $r$ as standard deviations. Before the last changes: within $6\cdot10^{-4}$ of `Float64` for $q=0.001,r=0.5$ and $q=0.3,r=0.01$. After them, one random model per case,
18 cases with $q$ from 0.3 to $10^{-4}$, $r$ from 0.5 to $10^{-3}$, $d=2,5,8$ and up to four observations per step: 10 within 0.005 posterior standard deviations and without a warning, 7 with a warning (errors 0.01 to $4\cdot10^8$), 1 error; no large error without a warning. With $Q=0$ and a decaying state the results
are finite; for $N=1000$ the means are off by 0.3 standard deviations without a warning, which is $4\cdot10^{-6}$ in absolute terms. Times before the last changes, in ms (sequential / scan on one thread / GPU): $d=2$, $N=10^5$: 1057 / 292 / 67;
$d=8$, $N=10^5$: 2800 / 4497 / 302; $d=8$, $N=1000$: 19 / 33 / 42.

## Limits

- Data that contradict the model by many standard deviations: rounding errors grow with the misfit, and the refinement cannot remove them. With $y$ drawn independently of the model at $r=10^{-4}$, $q=10^{-5}$, $d=8$ the first few means were off by 0.8 standard deviations in `Float32`.
- The scan in `Float32` fails, with a warning or an error, where noise standard deviations are about 1000 times below that of $P_0$, with several observations per step earlier (the last rows of the table). Row I51 is a square-root form.
- The scan in `Float32` loses a direction of the predicted covariance whose variance is below about $10^{-6}$ of the rest (LP-124, finding 15: a smoothed variance of 1 instead of 0.5). It now warns; it is not cured. The gain from
  roots gets the reported case right, but its large entries multiply the scan's rounding errors: over 60 random models with $Q=0$ and a second direction of $10^{-3}$, the median absolute error rose from 0.004 to 0.1 and the largest from 15 to 1400, so it only serves the
  warning. Results off by more than a tenth of a standard deviation without a warning fell from 17 to 3 of these 60; on 360 models with ordinary, zero and rank-one $Q$ none was silent and the new warning never came (2026-12-26, one run, not a script of the repository).
- The roots that serve the warning lose a pivot of $P$ or $Q$ that is itself at the level of rounding, about $8d\epsilon$ ($2\cdot10^{-6}$ in `Float32` for $d=2$) of the diagonal. Then the scan loses it without a warning: with $Q=\begin{pmatrix}1&1\\1&1+10^{-6}\end{pmatrix}$
  a smoothed variance was $10^{-6}$ instead of $6.6\cdot10^{-7}$ (LP-124, 60). Row I51.
- No check of the accuracy in `Float64`. No method for a graph: `chain_schedule` keeps the messages of the library, which are not in this form.
- Reverse mode does not go through it (in-place kernels); ForwardDiff does.
