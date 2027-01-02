#implementation

> Whether rounding forbids calling one tree sweep exact. After the sweep an estimate is read off the stored Gaussian messages: how many of its
> standard deviations a mean can have moved, and by which fraction a covariance. Above 0.01 the report takes back `exact` and warns once per graph. This catches most wrong answers, not all ("Measured").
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

**Flat directions.** Two relations whose null spaces differ by a small angle $\theta$ leave the product a precision of order $\theta^2$ along them. Below $\theta\approx\sqrt\epsilon$ the split takes that for zero and the
product comes out flat, although it is proper. $\kappa$ of the rest looks good. So the angle itself is read: the stacked projectors off the flat directions of the factors have singular values of order
$\theta$ ($\theta/\sqrt2$ for two factors). An angle above $16n\epsilon$ that the product does not see is a lost direction. A smaller one is taken for the rounding of the bases, so for flat by structure.

**Hard directions** are eliminated first: $x=x_0+Uz$ with $x_0$ the point they fix. The estimate is that of $z$, with the terms of $\Lambda x_0$ in $q$, divided by the smallest singular value of the stacked constraints.

This is an estimate of first order with a guessed constant, **not a bound**.

## Implementation

- `_rounding(s, g, chain)` returns the worst estimates and the variable. It reads every message to a variable (a factor makes one by inverting a covariance), the
  marginal, and the message to each factor that passes it on; and of these products each partial one in which an extended Gaussian takes part.
  Sums of plain Gaussians lose nothing until they are solved.
- `_rounding_clear` answers most variables without forming a product. With each precision scaled to a unit diagonal, $\lambda_{\min}$ of a sum is at least the smallest
  $\lambda_{\min}$ of its terms, $\eta^\top\Lambda^{-1}\eta$ is subadditive, $q^2\le\eta^\top\Lambda^{-1}\eta/\lambda_{\min}$, $\lambda_{\min}\le\kappa$, and $\lambda_{\min}\ge\det/e$ for one matrix.
  (With $\kappa$ in place of $\lambda_{\min}$ the third is false: $\Lambda=\begin{pmatrix}1&1/2\\1/2&1\end{pmatrix}$, $x=(1,-1)$ gives $q^2=2$, $\kappa=3/4$ and a bound of $4/3$. The code always used $\lambda_{\min}$.)
- A parallel chain (`chain_schedule`) computes the messages along the chain its own way, so only the marginals are read there, and `_chain_warn` reports through the scoped value `_SWEEP_LOST`.
- Under ForwardDiff the values are read. An improper `GaussianBelief`, the form its messages have, is split into its flat directions first.
- An estimate that cannot be computed, for want of a singular value decomposition in the number type, say, never stops a run: exactness is then unknown.
- Of a mixture every component is read, and every product of components up to 512 per variable; the weight of a component adds $n\epsilon\,\eta^\top\Lambda^{-1}\eta$, since it is the exponential of that form.
- Categorical messages are sums of products of nonnegative numbers and lose nothing. **Any other message is not read, and then the marginals are not reported as exact**, without a warning.
- The estimate is computed in `Float64`, or in the type of the messages if that is wider.

**Incremental inference** ([[incremental]]) asks the same question of its store after each edit. Messages can be missing there; then only the products that were
formed are estimated. Its warning belongs to the `IncrementalInference`, not to the graph, which every edit replaces.

## Measured

`lib/Lenticulum.jl/test/lp130.jl` compares with a 512-bit joint solve. `bench/nearly_noiseless.jl` runs the same generators on more trees. The table is the estimate as corrected after the review of pull request 312,
on seeds used nowhere in the development (30001–30501, 2027-01-02, 501 trees per setting). An error is in standard deviations of a mean or relative in a covariance.

| trees | settings | called exact | of these off by more than 0.01 |
|---|---|---|---|
| few sensors or mixed scales, `Float64` noise to $10^{-15}$, `Float32` to $10^{-7}$ | 18 | 5,945 of 8,911 | 1 (0.019) |
| no prior, relations nearly blind to one direction | 9 | 1,764 of 4,368 | 1 (flat, `Float32`, coefficients down to $10^{-8}$) |
| a third of the relations exact | 7 | 3,079 of 3,507 | **19** (about 1: a small variance taken for none) |

- The 19 are at noise $10^{-12}$ in `Float64` (8 of 501) and in `Float32` at noise 1 (2), $10^{-3}$ (8) and $10^{-5}$ (1). The message had cut the variance before the estimate sees it ("What it does not do").
  Reporting every cut above rounding was tried: it caught part of them and took `exact` from 4–7 % of the trees with noise 1 in `Float64`, which are accurate, so it was left out.
- **Not called exact although accurate** (error below $10^{-3}$), few sensors: 0.2 % at noise $10^{-12}$ in `Float64`, 15 % at $10^{-13}$, 22 % at $2\cdot10^{-14}$; in `Float32` 2 % at $10^{-3}$, 12 % at $10^{-4}$.
  With exact relations none in `Float64` down to noise $10^{-8}$. With nearly blind relations none at two orders of magnitude, 5 % at six, 60–70 % from nine on: there the messages are ill-conditioned by themselves.
- **A nearly flat prior beside a precise sensor** is not called exact although the answer is good. Chains of 20 steps lose `exact` from prior variance / sensor noise $\approx10^{14}$ on, all of them;
  at $10^{12}$ and below none does (56 combinations, 10 chains each). In the benchmark of T4, with prior variance $10^{12}$ and errors below $10^{-7}$, this concerns 60 of 90 runs.
  The message that carries the prior on is ill-conditioned by itself, and the estimate does not see that others outweigh it. An improper prior does not have this problem.
- **Cost**: 9 % of a sweep on a chain of 400 variables in two dimensions, 12 % with `chain_schedule`, 1–4 % on a random tree and a star, 1 % for scalars. The faster products save more than that, so a sweep with extended Gaussians is still faster than before LP-130.

## What it does not do

- It is an estimate. A graph built to defeat it may exist.
- **What a message has already lost is not in it.** A variance below the rank tolerance of an `ExtendedGaussian` ($16n\epsilon$ of its largest) is stored as zero, a precision below it as flat. And the check takes two null spaces at an angle below $16n\epsilon$ for one, though the messages may still tell them apart.
  Such a belief is still called exact. `lp130.jl` has two cases as `@test_broken`; "Measured" has how often random trees hit one.
- It does not look into factors or cluster nodes. A coefficient matrix that cancels inside a relation is seen only through the message it makes.
- Only one-sweep schedules are judged. An iterated run never claims exact marginals.

## Difficulties

The first version read $\kappa$ off the pivots of the Cholesky factor and passed on the calibration set (5 chains, 40 trees per noise). Pivots depend on the order of the
coordinates and can miss a small eigenvalue by a large factor; 750 trees per setting showed beliefs 2,300 standard deviations off and called exact.
Following each of those to its step also found the second and third loss in `LenticulumCore/src/extended_gaussian.md`.

The review of pull request 312 found two more holes. The common flat directions were read off the eigenvalues of a sum of projectors, which see an angle only as its square, so a direction lost in exactly that way
looked flat by structure. And a variable with one message that was not read was skipped and called exact; under ForwardDiff that is every variable with a relation.
