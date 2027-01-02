#implementation

> Whether rounding forbids calling one tree sweep exact. After the sweep an estimate is read off the stored Gaussian messages: how many of its
> standard deviations a mean can have moved, and by which fraction a covariance. Above 0.01 the report takes back `exact` and warns once per graph.
> Found by the benchmark of pull request 291: a chain with noise $10^{-12}$ was 4 standard deviations off and reported as exact ([[LP-130 Nearly noiseless Gaussian chains]]).

> Sources: none; standard backward error analysis of the Cholesky solve, constants set by measurement. code: `rounding.jl`, `passing.jl` (`propagate!`), `chain.jl` (`_chain_warn`); tests: `lib/Lenticulum.jl/test/lp130.jl`.

## Theory

A precision $\Lambda$ held in floating point carries an error of about $\epsilon\sqrt{\Lambda_{ii}\Lambda_{jj}}$ per entry. Let
$$
\kappa=\min_i\frac{1}{\Lambda_{ii}(\Lambda^{-1})_{ii}}
$$
be the smallest fraction of a coordinate's precision that is left once the others are eliminated. The covariance then has a relative error of about $n\epsilon/\kappa$.
Solving $\Lambda x=\eta$ leaves a residual of $\epsilon$ times the terms of $\Lambda x$, so the mean moves by about
$$
n\,\epsilon\,\frac{q}{\sqrt\kappa},\qquad q^2=\sum_i\Lambda_{ii}x_i^2,
$$
of its standard deviations. Two things make this large: small noise beside large uncertainty ($\kappa$), and values that are large beside their own standard deviation ($q$).
The Mahalanobis length $x^\top\Lambda x$ in place of $q^2$ is not enough: a long $x$ in a direction of little precision has a small one and still a large residual.

$\kappa$ does not depend on the units of the coordinates. A product with an `ExtendedGaussian` is split by eigenvalues, which do: there the largest precision takes the place of $\Lambda_{ii}$, and the trace of $\Lambda^{-1}$ that of $(\Lambda^{-1})_{ii}$.

This is an estimate of first order with a guessed constant, **not a bound**.

## Implementation

- `_rounding(s, g, chain)` returns the worst estimates and the variable. It reads every message to a variable (a factor makes one by inverting a covariance), the
  marginal, and the message to each factor that passes it on; and of these products each partial one in which an extended Gaussian takes part.
  Sums of plain Gaussians lose nothing until they are solved.
- `_rounding_clear` answers most variables without forming a product. With each precision scaled to a unit diagonal, $\lambda_{\min}$ of a sum is at least the smallest
  $\lambda_{\min}$ of its terms, $\eta^\top\Lambda^{-1}\eta$ is subadditive, $q^2\le\eta^\top\Lambda^{-1}\eta/\kappa$, and $\lambda_{\min}\ge\det/e$ for one matrix.
- Directions that all messages leave flat are left out; they are flat by structure, not by rounding.
- A parallel chain (`chain_schedule`) computes the messages along the chain its own way, so only the marginals are read there, and `_chain_warn` reports through the scoped value `_SWEEP_LOST`.
- Under ForwardDiff the values are read.

## Measured

`lib/Lenticulum.jl/test/lp130.jl` compares with a 512-bit joint solve. `bench/nearly_noiseless.jl` runs the same generators on more trees: random trees of 8 variables,
18 settings, `Float64` with noise from $3\cdot10^{-12}$ to $2\cdot10^{-14}$ and `Float32` from $10^{-3}$ to $10^{-5}$ with a sensor on a third of the variables, or a scale of its own for every relation.
The estimate was developed on seeds 1–750. On 750 other seeds per setting (10001–10750, 2026-12-31; 13,371 trees with a reference and an answer):

- **Called exact: 8,805. Off by more than 0.01: 3**, by 0.012 (`Float64`, noise $10^{-13}$), 0.027 and 0.081 (`Float32`, mixed scales), in standard deviations of a mean or relative in a covariance.
  On the seeds of the development it was none.
- **Not called exact although accurate** (error below $10^{-3}$): 0.4 % at noise $3\cdot10^{-12}$ in `Float64`, 2 % at $10^{-12}$, 16 % at $10^{-13}$, 22 % at $2\cdot10^{-14}$; in `Float32` 2 % at $10^{-3}$, 13 % at $10^{-4}$.
- **A nearly flat prior beside a precise sensor** is not called exact although the answer is good. Chains of 20 steps lose `exact` from prior variance / sensor noise $\approx10^{14}$ on, all of them;
  at $10^{12}$ and below none does (56 combinations, 10 chains each). In the benchmark of T4, with prior variance $10^{12}$ and errors below $10^{-7}$, this concerns 60 of 90 runs.
  The message that carries the prior on is ill-conditioned by itself, and the estimate does not see that others outweigh it. An improper prior does not have this problem.
- **Cost**: 1 to 4 % of a sweep, 6 % for a parallel chain of 400 variables; 8 µs for 100 scalar variables.

## What it does not do

- It is an estimate. A graph built to defeat it may exist.
- It does not read mixtures, non-Gaussian messages, declared-improper `GaussianBelief`s (ForwardDiff only), messages with a hard direction, `BigFloat`, or the inside of a cluster node. A variable that hears one of these is skipped and can still be called exact.
- It does not look into factors. A coefficient matrix that cancels inside a relation is seen only through the message it makes.
- Only one-sweep schedules are judged. An iterated run never claims exact marginals.

## Difficulties

The first version read $\kappa$ off the pivots of the Cholesky factor and passed on the calibration set (5 chains, 40 trees per noise). Pivots depend on the order of the
coordinates and can miss a small eigenvalue by a large factor; 750 trees per setting showed beliefs 2,300 standard deviations off and called exact.
Following each of those to its step also found the second and third loss in `LenticulumCore/src/extended_gaussian.md`.
