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
smoothing them. In `Float32` this is done once by default.

## Implementation

- One code for hosts and devices, by broadcasts over arrays with the time as their first axis; no scalar indexing. An operator takes $O(d)$ kernels.
- Singular $Q$ and $P_0$ are allowed: the smoother's gain skips pivots at the level of rounding. $R$ must be positive definite.
- `:sequential` is written separately, on small matrices, so the two check each other. `:auto` takes it on the host.

## Measurements

`bench/kalman_smoother.jl`, 2026-12-25, `Float32` against `Float64` on the same rounded inputs, $N=2000$, one observation per step simulated from the model, noise of scale $q$ and $r$, initial variance about 1. Largest error in posterior standard deviations (one random model per row; in the last row the test finds 0.16 to 4 without refinement and up to 0.011 with it, over 12 models of 30 steps):

| $d$ | $q$ | $r$ | scan | sequential | scan without refinement | precision form ([[chain]]) |
|---|---|---|---|---|---|---|
| 2 | 1e-01 | 1e+00 | 2e-06 | 2e-06 | 6e-06 | 3e-05 |
| 2 | 1e-03 | 1e+00 | 2e-05 | 2e-05 | 5e-05 | 1e-03 |
| 2 | 1e-05 | 1e+00 | 1e-04 | 2e-04 | 2e-03 | 9e-02 |
| 2 | 1e-01 | 1e-02 | 8e-06 | 1e-05 | 3e-05 | 4e-05 |
| 2 | 1e-01 | 1e-04 | 3e-05 | 3e-05 | 1e-04 | 2e-02 |
| 2 | 1e-05 | 1e-04 | 2e-04 | 2e-04 | 1e-03 | 9e-02 |
| 8 | 1e-01 | 1e+00 | 1e-05 | 1e-05 | 3e-05 | 8e-04 |
| 8 | 1e-03 | 1e+00 | 1e-04 | 1e-04 | 5e-04 | 2e-02 |
| 8 | 1e-05 | 1e+00 | 1e-03 | 1e-03 | 2e-03 | 4e+00 |
| 8 | 1e-01 | 1e-02 | 1e-05 | 1e-05 | 3e-05 | 3e-03 |
| 8 | 1e-01 | 1e-04 | 1e-05 | 1e-05 | 4e-05 | 1e+00 |
| 8 | 1e-05 | 1e-04 | 2e-03 | 1e-03 | 7e-01 | 3e+00 |

Times on one CPU thread, in ms, `Float64`, while test suites ran:

| $N$ | $d$ | scan | sequential |
|---|---|---|---|
| 1000 | 2 | 4.4 | 7.4 |
| 1000 | 8 | 55.7 | 21.4 |
| 20000 | 2 | 65.6 | 157.1 |

## Limits

- Data that contradict the model by many standard deviations: rounding errors grow with the misfit, and the refinement cannot remove them. With $y$ drawn independently of the model at $r=10^{-4}$, $q=10^{-5}$, $d=8$ the first few means were off by 0.8 standard deviations in `Float32`.
- Covariances of condition above about $10^6$ are beyond `Float32` in this form; a square-root form would go further.
- No check of the accuracy and no warning. No method for a graph: `chain_schedule` keeps the messages of the library, which are not in this form.
- Reverse mode does not go through it (in-place kernels); ForwardDiff does.
- Not measured: CUDA.
