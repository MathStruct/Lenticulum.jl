#implementation

> `kalman_smoother`: filtered and smoothed marginals and $\log p(y)$ of a linear-Gaussian state-space model from its $A, b, Q, H, R$, by a parallel scan of
> depth $O(\log N)$ or one step after the other, both over square roots of the covariances. It keeps its accuracy in `Float32` where the precision form of [[chain]] does not.

> Sources: [[Bibliography#^sarkka2021temporal|Särkkä & García-Fernández 2021]] (arXiv:1905.13002): the elements and the filter's operator; [[Bibliography#^yaghoobi2022squareroot|Yaghoobi et al. 2022]] (arXiv:2207.00426, §2–3 read): the operator over square roots. From here: the whitened information vector, the smoother without a gain, the refinement and the measurements. code: `kalman.jl`, `bench/kalman_smoother.jl`; tests: `lib/Lenticulum.jl/test/kalman_smoother.jl`.
>
> Bibliography: [[Bibliography#^sarkka2021temporal|Särkkä & García-Fernández 2021]] · [[Bibliography#^yaghoobi2022squareroot|Yaghoobi et al. 2022]]

## Theory

**Filtering.** The element of step $k$ holds the law $x_k\mid x_{k-1},y_k\sim\mathcal N(Ax_{k-1}+b,UU^\top)$ and the likelihood $\exp(-\tfrac12|Z^\top x_{k-1}-s|^2)$ of $y_k$. All prefixes together give the filtered marginals.
A sum of covariances from their roots is one triangularisation: for an orthogonal $\Theta$ with $(A\;B)\Theta=(L\;0)$, $LL^\top=AA^\top+BB^\top$. Joining $i$ and the later $j$ needs the product of $\mathcal N(m,UU^\top)$ and $\exp(-\tfrac12|Z^\top x-s|^2)$:

$$
\begin{pmatrix}U^\top Z&I\\Z&0\\s^\top-m^\top Z&0\end{pmatrix}\Theta=\begin{pmatrix}L&0\\\ast&\tilde Z\\u^\top&\tilde s^\top\end{pmatrix},\qquad W=UL^{-\top},\qquad\text{posterior }\mathcal N(m+Wu,\,WW^\top),
$$

and $\tilde Z,\tilde s$ are what remains as a likelihood of $m$. The only triangle to invert has $LL^\top=I+U^\top ZZ^\top U$. The paper carries $\eta=Zs$; then $b+UU^\top\eta$ is formed and shrunk again, which cancels: with $s$ in the
last row a prototype of the scan without refinement had errors of the means between $2\cdot10^{-5}$ and $2\cdot10^{-3}$ standard deviations for noise variances from $10^{-4}$ to $10^{-8}$, instead of $8\cdot10^{-3}$ to $9\cdot10^3$ (medians of 12 models, `Float32`).

**Smoothing.** The usual backward recursion has the gain $E=PA^\top(APA^\top+Q)^{-1}$. Where a direction of $x_k$ shrinks and little noise is added, it divides by almost zero, and its large entries multiply the rounding errors. Here the same operator, scanned from the
end, gives the likelihood of $x_k$ by all later observations, and its product with the filtered law is the smoothed one. No covariance is inverted and there is no threshold for small pivots. $\mathrm{Cov}(x_k,x_{k+1})=\Sigma_k\tilde A^\top$, where $\tilde A$ belongs to $x_{k+1}$
given $x_k$ and all observations. $\log p(y)$ is the sum of the predictive densities, one batch once the filter is known.

**Refinement of the means.** For any trajectory $\hat x$ the difference $\delta=x-\hat x$ obeys the same model with $m_0-\hat x_1$, $b_k+A\hat x_k-\hat x_{k+1}$ and $y_k-H\hat x_k$. With $\hat x$ the computed means these numbers are small, and so are the rounding errors of
smoothing them. The scan does it once by default in `Float32`. How far it moves the means tells how far off the first run was, and above a tenth of a standard deviation it warns. The covariances do not depend on it.

**Derivatives.** ForwardDiff goes through the triangularisations, except where a row is zero with a tangent $p\,t$, as for a step with $H=0$ whose $H$ is a parameter (LP-124, 78). The reflection has no derivative there, and the columns behind the first, which it empties, held part of the tangent.
But any orthogonal $\Theta$ is allowed, and the one that turns $p$ onto the first column does not depend on $t$ and loses nothing. A row that is zero up to rounding, against what it was before the reflections, is treated in the same way: dividing by the noise would spoil the derivative. Partials in several directions have
no common $\Theta$; the smoother then runs once per partial. The test compares with differences of the joint law in `BigFloat`; in one larger run (200 random models with $d\le3$, $N\le6$, 60 % of the steps with $H=0$, all partials with respect to $A,H,b$) the largest error was $2\cdot10^{-14}$. Second derivatives at such a row are refused.

## Implementation

- One code for hosts and devices, by broadcasts over arrays with the time as their first axis; no scalar indexing. A triangularisation is $d$ to $2d$ Householder reflections, each a few kernels over all steps.
- Singular $Q$ and $P_0$ are allowed; $R$ must be positive definite. Their roots are computed on the host by elimination with diagonal pivoting, in `Float64` for narrower types, and moved to the device. The matrix is scaled to ones on its diagonal first, so a small variance beside a large one is kept (LP-124, 77).
  What is indefinite by rounding to `Float32` is accepted, and a row that contradicts its diagonal by at most $d\,\epsilon_{32}$ of the largest entry counts as zero, also in a `Float64` matrix; a matrix that is more indefinite than that is refused.
- The scan warns where an observation narrows what is known before it by more than the type resolves, $|R^{-1/2}HP^{1/2}|>1/(8\epsilon)$. In 1500 random `Float32` models ($d\le4$, $N\le6$, $R$ of scale $1$ to $10^{-17}$, $P_0\approx1$; one run, not a script of the repository) 440 were warned about, of which 93
  had a variance or $\log p(y)$ off by more than 1 %. Of the other 1060 four had, by at most 3 %, and each of these gave the warning about the means.
- `:sequential` does the same with LAPACK's QR on small matrices and is written separately, so the two check each other. For `Float32` inputs it computes in `Float64`. `:auto` takes it on the host.

## Measurements

`bench/kalman_smoother.jl`, 2026-12-27, `Float32` against `Float64` on the same rounded inputs, $N=2000$ and $p$ observations per step simulated from the model, noise variances of scale $q$ and $r$, initial variance about 1. Largest error in posterior standard deviations (one random model per row):

| $d$ | $p$ | $q$ | $r$ | scan | sequential | scan without refinement | precision form |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 1e-01 | 1e+00 | 3e-06 | 1e-06 | 5e-06 | 3e-05 |
| 2 | 1 | 1e-05 | 1e+00 | 2e-04 | 2e-05 | 4e-04 | 9e-02 |
| 2 | 1 | 1e-01 | 1e-04 | 3e-05 | 2e-05 | 7e-05 | 2e-02 |
| 2 | 1 | 1e-05 | 1e-04 | 1e-04 | 6e-05 | 5e-04 | 9e-02 |
| 8 | 1 | 1e-01 | 1e+00 | 1e-05 | 2e-06 | 2e-05 | 8e-04 |
| 8 | 1 | 1e-05 | 1e+00 | 1e-03 | 8e-05 | 1e-03 | 4e+00 |
| 8 | 1 | 1e-01 | 1e-04 | 1e-05 | 3e-06 | 3e-05 | 1e+00 |
| 8 | 1 | 1e-05 | 1e-04 | 9e-04 | 2e-04 | 2e-03 | 3e+00 |
| 8 | 4 | 1e-01 | 1e-04 | 3e-05 | 6e-06 | 5e-05 | 2e+00 |
| 8 | 4 | 1e-04 | 1e-04 | 5e-04 | 2e-04 | 1e-03 | 6e-01 |
| 8 | 4 | 1e-06 | 1e-04 | 3e-03 | 6e-04 | 5e-03 | 6e-01 |
| 8 | 4 | 1e-06 | 1e-05 | 3e-03 | 1e-03 | 9e-03 | 5e-01 |
| 8 | 4 | 1e-06 | 1e-06 | 5e-03 | 2e-03 | 1e-02 | 2e+01 |

Times on one CPU thread, in ms, `Float64`:

| $N$ | $d$ | scan | sequential |
|---|---|---|---|
| 1000 | 2 | 6.2 | 14.7 |
| 1000 | 8 | 106.4 | 50.2 |
| 20000 | 2 | 106.9 | 302.5 |

**Decaying directions** (2026-12-27, one run, not a script of the repository; a smaller set is a test): 240 random models with $d\le4$, $N\le12$ and $Q$ full, of rank one or zero, half of them with all but one singular value of $A$ at $10^{-3}$, against the dense joint covariance in `BigFloat`. Largest error of a mean (in standard deviations) or a variance (relative):
scan $8\cdot10^{-4}$ in `Float32` and $2\cdot10^{-12}$ in `Float64`, sequential $2\cdot10^{-4}$ and $3\cdot10^{-12}$. The covariance form with a gain, which this replaced, was off by more than 0.01 in 17 of the 240 with `:sequential` in `Float32`, in 16 in `Float64`, without a warning.

**The covariance form on a GPU**, before the change to square roots. Checked on CUDA by the orchestrator (RTX 3080, `Float32`, 2026-12-25), here with $q$ and $r$ as standard deviations. Before the last changes: within $6\cdot10^{-4}$ of `Float64` for $q=0.001,r=0.5$ and $q=0.3,r=0.01$. After them, one random model per case,
18 cases with $q$ from 0.3 to $10^{-4}$, $r$ from 0.5 to $10^{-3}$, $d=2,5,8$ and up to four observations per step: 10 within 0.005 posterior standard deviations and without a warning, 7 with a warning (errors 0.01 to $4\cdot10^8$), 1 error; no large error without a warning. With $Q=0$ and a decaying state the results
are finite; for $N=1000$ the means are off by 0.3 standard deviations without a warning, which is $4\cdot10^{-6}$ in absolute terms. Times before the last changes, in ms (sequential / scan on one thread / GPU): $d=2$, $N=10^5$: 1057 / 292 / 67;
$d=8$, $N=10^5$: 2800 / 4497 / 302; $d=8$, $N=1000$: 19 / 33 / 42.

**The square-root form on a GPU** (2026-12-28, `54fee5d603`, RTX 3080, CUDA.jl 6.6.0, CUDA runtime 13.5.0, driver 620.85.2, Julia 1.13.1, against one thread of a Ryzen 7 7800X3D, `Float32`, nothing else running). On the 13 rows of `bench/kalman_smoother.jl` ($N=2000$) on CUDA: largest error $5.4\cdot10^{-3}$ posterior standard deviations ($1.3\cdot10^{-2}$ without refinement), no warnings and no errors, matching the host scan. On 18 random models ($N=1000$, $d=2,5,8$, $p\le4$, noise standard deviations $q\in[10^{-4},0.3]$ and $r\in[10^{-3},0.5]$): zero errors and zero warnings; 14 within $0.005$ standard deviations, 17 within $0.05$, and one ($d=2$, $p=1$, $q=10^{-4}$, $r=0.5$, where $|x|$ reaches $25$ and posterior standard deviation is $2.8\cdot10^{-4}$, `Float32` rounding floor $3.4\cdot10^{-3}$ sd) at $0.061$ standard deviations ($0.058$ on the mean, $5.5\cdot10^{-6}$ on the covariance) without a warning. With $Q=0$ and a decaying state ($N=1000$), all results are finite: with $b=0$ ($d=2$, decay $0.95$ and $0.99$) the error is $\le1.7\cdot10^{-5}$ standard deviations ($5.4\cdot10^{-7}$ absolute) without a warning; with nonzero drift $b$ ($d=2,4,8$, decay $0.95$) the absolute mean error is $\le2.2\cdot10^{-5}$ and the scan warns once the decaying variance underflows. Times in `Float32`, shortest of three, in ms (sequential on host / scan on host / scan on GPU / scan on GPU with `refine = 0`): $d=2$, $N=10^5$: `921.6 / 623.9 / 443.2 / 218.4`; $d=8$, $N=10^5$: `3439.1 / 9011.9 / 848.8 / 432.3`; $d=8$, $N=1000$: `28.2 / 64.3 / 154.1 / 76.7`. Against the covariance form on the GPU this costs 2.8 to 6.6 times as much with the default `Float32` refinement (1.4 to 3.3 times without refinement); at $d=8$, $N=10^5$ the GPU stays 4.1 times faster than host sequential and 10.6 times faster than host scan.

## Limits

- Data that contradict the model by many standard deviations cost digits in the `Float32` scan: with $y$ drawn independently of the model at $r=10^{-4}$, $q=10^{-5}$, $d=8$ the means were off by up to 0.003 standard deviations (6 models; 0.8 in covariance form).
- In `Float32` the results cannot be better than the numbers that hold them: with noise variances of $10^{-8}$ and states of size 1 to 10, rounding the exact means alone gives errors of 0.02 standard deviations; the scan had 0.04.
- An observation more precise than $\epsilon$ against its prediction loses covariances and $\log p(y)$ in the scan, with a warning (LP-124, 76); `:sequential` computes `Float32` inputs in `Float64`.
- `cross` is accurate against the product of the two standard deviations, not by itself: with $A=R=1$, $P_0=Q=10^8$ and only $x_2$ observed it is 0.5, the product is $7\cdot10^3$, and the `Float32` scan gives 0 (LP-124, 79). In the 1060 models above its error was at most $5\cdot10^{-3}$ of that product.
- Variances below the smallest normal number of the type are lost.
- The square roots and the second scan cost time: against the covariance form, on the host, the scan takes about twice as long and `:sequential` 2 to 3.5 times; on the RTX 3080, 2.8 to 6.6 times with the default `Float32` refinement (1.4 to 3.3 times without refinement).
- A derivative with respect to `Q` or `P0` misses directions in which the matrix is zero, since the root has none there.
- No method for a graph: `chain_schedule` keeps the messages of the library, which are not in this form.
- Reverse mode does not go through it (in-place kernels); ForwardDiff does, twice too, except in the case above.
