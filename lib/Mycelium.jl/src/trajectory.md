#implementation

> `smooth_trajectory`: the most probable trajectory of a nonlinear state-space model, by Gauss–Newton steps that are each one run of `kalman_smoother` ([[kalman]]),
> sequentially or as a parallel scan.

> Sources: the parallel iterated extended smoother of [[Bibliography#^yaghoobi2021parallel|Yaghoobi et al. 2021]] (arXiv:2102.00514; metadata checked, paper not read), without its sigma points. The line search, the stopping rules and the measurements are from here. code: `trajectory.jl`, `ext/MyceliumForwardDiffFlatExt.jl` (Jacobians), `bench/trajectory.jl`; tests: `lib/Lenticulum.jl/test/trajectory.jl`.
>
> Bibliography: [[Bibliography#^yaghoobi2021parallel|Yaghoobi et al. 2021]]

## Theory

For $x_{k+1}=f_k(x_k)+\mathcal N(0,Q)$, $y_k=h_k(x_k)+\mathcal N(0,R)$, $x_1\sim\mathcal N(m_0,P_0)$ the negative log posterior is, up to a constant,

$$
E(x)=\tfrac12\|x_1-m_0\|^2_{P_0^{-1}}+\tfrac12\sum_k\|x_{k+1}-f_k(x_k)\|^2_{Q^{-1}}+\tfrac12\sum_k\|y_k-h_k(x_k)\|^2_{R^{-1}} .
$$

With $f$ and $h$ linearised at $x$, the step $\delta$ is the smoothed mean of a linear model whose $m_0$, $b_k$, $y_k$ are the residuals $m_0-x_1$, $f_k(x_k)-x_{k+1}$, $y_k-h_k(x_k)$: a Gauss–Newton step of $E$. Its slope satisfies
$-E'(x)\delta=\delta^\top\Lambda\delta$, with $\Lambda$ the posterior precision of the linearised model.

**Line search.** The step is halved until $E$ falls by $10^{-4}$ of what the slope promises; then the minimum of the parabola through both values and the slope is tried too. Without the parabola a full step that overshoots is accepted again and again:
of 200 random models from far starts, 9 were not done after 50 iterations, with it 3 (at most 74 were needed).

**The end.** A full step moves no state by more than `tol` standard deviations, or $\delta^\top\Lambda\delta$ is below the rounding error of $E$, estimated from its size and from that of the states against the noise. In `Float32` the second rule is the usual one. A slope that is positive beyond
that error ends the iteration without convergence. The result takes this last full step only if $E$ does not rise by more than rounding; otherwise the line search goes on from there, and the covariances and $\log Z$
belong to the trajectory returned. Its objective is the last entry of the report. The slope alone does not show a minimum: with $h(x)=x^2$ and a start at $3\cdot10^{-7}$ it vanishes in `Float32`, and the unchecked step ended at $E=362$ instead of $2\cdot10^{-6}$ (LP-124, 14).

**The start.** By default the means of an extended Kalman filter, which linearises each step at the best state known when it is reached, in `Float64` for `Float32` inputs.

**`Float32`.** The covariance form that the scan had until I51 lost covariances in `Float32` where the noise is far below $P_0$ ([[kalman]]), and no cheap check of the result found every such case. So it takes the steps in `Float32` until nothing more is to be gained, and goes on in `Float64` until that is so again,
usually for one or two solves. Without this, scans at noise deviations of 0.001 were off by up to 2.8 standard deviations (the orchestrator found the fault); the square roots make this rarer, and whether it is still needed was not measured. With it all 640 runs of both methods ($d$ = 4, 6; noise variances $10^{-4}$ to $10^{-6}$) were within 0.0023 of `Float64`.

## Implementation

- `f` and `h` act on matrices with a column per step, so one call evaluates the whole trajectory, also on a device. For time-dependent coefficients they take the steps of the columns as a second argument.
- The Jacobians are $d$ passes with dual numbers, one per state coordinate, since columns do not interact. Pass `jacobian` for hand-written ones.
- `cov`, `cross` and `logZ` belong to the linearised model at the result (Laplace's approximation with the Gauss–Newton matrix).

## Measurements

`bench/trajectory.jl`, 2026-12-27, one CPU thread: a vehicle with 4 states, the distance to a beacon and one coordinate observed with noise 0.1. "dead reckoning" starts at the model without noise, "filter" at the default start; the errors are root mean squares against the true position. The smoother over square roots of covariances (I51) takes about twice the time of the covariance form before it; iterations and errors are the same.

| N | start | type | method | iterations | converged | ms | rms error of the position | of dead reckoning |
|---|---|---|---|---|---|---|---|---|
| 1000 | dead reckoning | Float64 | sequential | 7 | true | 297.8 | 0.092 | 1.91 |
| 1000 | dead reckoning | Float64 | scan | 7 | true | 243.1 | 0.092 | 1.91 |
| 1000 | dead reckoning | Float32 | sequential | 4 | true | 185.4 | 0.092 | 1.91 |
| 1000 | dead reckoning | Float32 | scan | 4 | true | 142.3 | 0.092 | 1.91 |
| 1000 | filter | Float64 | sequential | 6 | true | 269.5 | 0.092 | 1.91 |
| 1000 | filter | Float64 | scan | 6 | true | 207.6 | 0.092 | 1.91 |
| 1000 | filter | Float32 | sequential | 2 | true | 119.6 | 0.092 | 1.91 |
| 1000 | filter | Float32 | scan | 2 | true | 111.4 | 0.092 | 1.91 |
| 10000 | dead reckoning | Float64 | scan | 30 | false | 10696.7 | 13.413 | 9.40 |
| 10000 | filter | Float64 | sequential | 9 | true | 3804.9 | 0.088 | 9.40 |
| 10000 | filter | Float64 | scan | 9 | true | 3715.1 | 0.088 | 9.40 |

On a GPU, 2026-12-27 at `aab2c27d1`, before the smoother changed to square roots: the same vehicle in Float32 with data and start moved to an RTX 3080, against one thread of a Ryzen 7 7800X3D; shortest of three. All start from dead reckoning, since a device array needs a start.

| N | iterations | converged | scan on the host, ms | sequential on the host, ms | scan on the GPU, ms |
|---|---|---|---|---|---|
| 1000 | 4 | true | 30.6 | 37.2 | 95.0 |
| 10000 | 30 | false | 2004 | 2354 | 760 |
| 100000 | 30 | false | 20947 | 28111 | 1660 |

The errors agree with those of the host to three decimals. The runs that do not converge stall as described below and compare the time of an iteration only: the GPU is 2.6 and 12.6 times as fast. With the filter as start the host needs 2 iterations and 4 s for 100000 steps.

On a GPU after I51 (square-root smoother), 2026-12-28 at `54fee5d603`: the same vehicle in `Float32` on the same RTX 3080 (CUDA.jl 6.6.0, CUDA runtime 13.5.0, driver 620.85.2, Julia 1.13.1) against one thread of the Ryzen 7 7800X3D, shortest of three, nothing else running:

| N | iterations | converged | scan on the host, ms | sequential on the host, ms | scan on the GPU, ms |
|---|---|---|---|---|---|
| 1000 | 4 | true | 65.0 | 97.9 | 311.4 |
| 10000 | 30 | false | 3597 | 6204 | 3053 |
| 100000 | 30 | false | 37282 | 65619 | 9664 |

RMS position errors agree with the host to four decimals (`0.0920`, `13.4147`, `28.5411`; largest mean difference `1.9e-6`, `4.2e-5`, `7.1e-4`). The square-root smoother costs 3.3 to 5.8 times as much on the GPU as the covariance form (1.8 to 2.1 times on host scan, 2.3 to 2.6 times on host sequential); at $N=10^4$ and $N=10^5$ the GPU is 1.2 and 3.9 times as fast as host scan (2.0 and 6.8 times as fast as host sequential).

## Limits

- Local: the result depends on `start`, and Gauss–Newton can stall far away; `report.converged` is then false. Over $N=10^4$ steps from dead reckoning (off by 9.4) it stalled at 13.4. Levenberg–Marquardt damping, tried in a prototype (an extra observation $\delta_k\approx0$ with covariance $P_0/\lambda$, 60 iterations), stalled at the same place and was not kept.
- For `Float32` arrays the device must support `Float64`.
- The filter for the start runs in sequence on the host; for device arrays `start` must be given.
- $Q$ and $R$ must be positive definite, unlike in `kalman_smoother`, since $E$ needs their inverses.
- No sigma points, no robust noise, no states on a manifold (angles are plain numbers).
- No derivative through the iteration. The tests of the device path run on JLArrays; on CUDA it was only timed (above).
