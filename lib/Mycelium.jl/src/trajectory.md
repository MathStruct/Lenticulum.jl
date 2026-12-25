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

**The end.** A full step moves no state by more than `tol` standard deviations, or $\delta^\top\Lambda\delta$ is below 16 rounding errors of $E$. In `Float32` the second rule is the usual one; the trajectories were then within 0.012 standard deviations of those in `Float64`
(60 random models of 40 steps, both methods).

## Implementation

- `f` and `h` act on matrices with a column per step, so one call evaluates the whole trajectory, also on a device. Time-dependent coefficients are arrays that the functions close over.
- The Jacobians are $d$ passes with dual numbers, one per state coordinate, since columns do not interact. Pass `jacobian` for hand-written ones.
- `cov`, `cross` and `logZ` belong to the linearised model at the result (Laplace's approximation with the Gauss–Newton matrix).

## Measurements

`bench/trajectory.jl`, 2026-12-25, one CPU thread: a vehicle with 4 states, the distance to a beacon and one coordinate observed with noise 0.1. "near" starts at the true trajectory plus noise of 0.3; the errors are root mean squares against the true position.

| N | start | type | method | iterations | converged | ms | rms error of the position | of the start |
|---|---|---|---|---|---|---|---|---|
| 1000 | dead reckoning | Float64 | sequential | 8 | true | 95.7 | 0.092 | 1.91 |
| 1000 | dead reckoning | Float64 | scan | 8 | true | 105.6 | 0.092 | 1.91 |
| 1000 | dead reckoning | Float32 | sequential | 4 | true | 76.6 | 0.092 | 1.91 |
| 1000 | dead reckoning | Float32 | scan | 4 | true | 84.2 | 0.092 | 1.91 |
| 1000 | near | Float64 | sequential | 7 | true | 124.2 | 0.092 | 0.43 |
| 1000 | near | Float64 | scan | 7 | true | 132.8 | 0.092 | 0.43 |
| 1000 | near | Float32 | sequential | 3 | true | 52.9 | 0.092 | 0.43 |
| 1000 | near | Float32 | scan | 3 | true | 60.4 | 0.092 | 0.43 |
| 10000 | near | Float64 | sequential | 11 | true | 1835.7 | 0.088 | 0.42 |
| 10000 | near | Float64 | scan | 11 | true | 1785.4 | 0.088 | 0.42 |
| 10000 | near | Float32 | sequential | 4 | true | 699.3 | 0.088 | 0.42 |
| 10000 | near | Float32 | scan | 4 | true | 787.1 | 0.088 | 0.42 |

## Limits

- Local: the result depends on `start`, and Gauss–Newton can stall far away. With dead reckoning over $N=10^4$ steps as the start (off by 9.4) it had not converged after 100 iterations and was off by 13; `report.converged` was false. Row I52 is a better start and damping.
- $Q$ and $R$ must be positive definite, unlike in `kalman_smoother`, since $E$ needs their inverses.
- No sigma points, no robust noise, no states on a manifold (angles are plain numbers).
- No derivative through the iteration. Not run on CUDA; the device path is tested on JLArrays.
