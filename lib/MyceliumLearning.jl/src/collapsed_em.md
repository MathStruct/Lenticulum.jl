#implementation

> `collapsed_em_step`: an M-step in which intermediate variables of a cluster node are integrated out before the offsets are fitted. `em_step` is slow where a switch of small noise feeds a sum; the collapsed step is not. It is still slow where the states overlap, as EM is.

> Sources: the generalisation of the hand-written M-step of `examples/structure_clusters.jl` ([[structure_clusters]]); the choice of a smaller set of latent variables for faster EM is Meng & van Dyk, *The EM Algorithm: an Old Folk-song Sung to a Fast New Tune*, J. R. Statist. Soc. B 59(3), 1997 (cited from memory, not read for this note).

## The step

Take a cluster node with discrete variables $a$ and an internal continuous variable $u$, say the output of a switch that enters a sum. Given $a$ all its factors are linear and Gaussian. Stack the residuals of the factors that touch $u$:
$r = A_u u + A_o o - C_a$ with noise $Q$ (block diagonal), where $o$ are their other variables and $C_a$ the offsets that the assignment selects. Integrating over $u$ gives

$$
\tfrac12 (A_o o - C_a)^\top M (A_o o - C_a) + \text{const},\qquad M = Q^{-1} - Q^{-1}A_u (A_u^\top Q^{-1} A_u)^{+} A_u^\top Q^{-1},
$$

and the constant does not depend on the offsets. The expectation under the belief is quadratic in all offsets $\beta$ of these factors together ($C_a = D_a\beta$ plus frozen ones), with the normal equations

$$
\Big(\sum_a q_a D_a^\top M D_a\Big)\Delta\beta = \sum_a q_a D_a^\top M\,(A_o\,\mathbb E[o\mid a] - C_a).
$$

They need the masses $q_a$ and the means of $o$ per assignment, not the covariances. Both are summed over a plate's replicas before the system is assembled. The pseudo-inverse leaves directions that the data do not determine at their old values: a constant can move between a sum's offset and a switch's. The outcome weights are the masses, as in `em_step`. $M$ is applied as $L^{-\top} P L^{-1}$ with $Q = LL^\top$ and $P$ the projector
orthogonal to $L^{-1}A_u$, which avoids the difference of two large matrices when $Q$ is small.

This maximises the expected log-density of $(o, a)$, so with exact beliefs it is EM with fewer latent variables, and the free energy does not increase. All other factors take their ordinary M-step in the same call; their terms are separate summands.

## What it does not learn

The coefficients and the noise of the factors that touch $u$ (and of factors tied to them) stay as they are: with $u$ integrated out they no longer have a closed form. The default `integrate = :auto` therefore takes only variables whose factors learn nothing but offsets and weights, and is `em_step` where there is none.
With `integrate = (:u, …)` it is the caller's choice; alternate with `em_step`, each after inference of its own.

Offsets with constraints between them (the example's switches keep one state at 0) need an M-step of their own still. `RunningStatistics` does not know the collapsed step. A factor type takes part through `offset_parameters`, `learns_offsets` and `learns_only_offsets`; Lenticulum's linear, switching, regime and Gaussian factors do.

## Measured

Two switches with two states each feeding a sum in two dimensions, 80 points, 8 random models at each of three noise levels (2026-12-25), until the free energy falls by less than $10^{-9}$. $s$ scales the switches' noise ($Q_l = s^2(LL^\top + I)$, $L$ a matrix of standard normals).
The distance is that between the two closest of the four means that the states give $x$, in units of the noise of $x$ given the state. Limits: 500 steps of `em_step`, reached in every run, and 150 cycles, marked *; a cycle is three M-steps.

| $s$ | distance of the closest states | `em_step`, $F$ after 500 steps | `em_step` with SQUAREM: cycles, $F$ | `collapsed_em_step`: steps, $F$ | with SQUAREM: cycles |
|---|---|---|---|---|---|
| 0.3 | 0.4 | 425.061 | 150*, 425.074 | 168, 424.800 | 17 |
| 0.3 | 1.1 | 450.573 | 37, 450.554 | 239, 450.554 | 13 |
| 0.3 | 1.3 | 486.445 | 42, 486.445 | 566, 486.445 | 23 |
| 0.3 | 1.7 | 372.642 | 74, 372.635 | 154, 372.635 | 12 |
| 0.3 | 2.4 | 548.823 | 68, 548.804 | 69, 548.804 | 8 |
| 0.3 | 2.6 | 430.872 | 139, 430.183 | 34, 430.183 | 7 |
| 0.3 | 3.0 | 476.899 | 150*, 477.071 | 22, 476.119 | 5 |
| 0.3 | 14.3 | 459.785 | 23, 456.466 | 2, 456.466 | 2 |
| 0.02 | 1.8 | 460.582 | 150*, 453.384 | 338, 453.384 | 16 |
| 0.02 | 2.4 | 281.710 | 95, 279.157 | 49, 279.157 | 8 |
| 0.02 | 3.7 | 282.307 | 98, 280.426 | 9, 280.426 | 3 |
| 0.02 | 3.8 | 518.244 | 150*, 516.405 | 25, 516.383 | 5 |
| 0.02 | 4.9 | 443.417 | 150*, 442.078 | 10, 440.748 | 4 |
| 0.02 | 5.0 | 288.140 | 150*, 285.829 | 19, 285.714 | 5 |
| 0.02 | 7.5 | 295.833 | 150*, 293.768 | 4, 293.593 | 2 |
| 0.02 | 25.7 | 336.613 | 150*, 336.507 | 2, 333.667 | 2 |
| 0.002 | 1.8 | 473.166 | 150*, 460.001 | 132, 453.202 | 21 |
| 0.002 | 2.8 | 430.170 | 150*, 272.227 | 40, 272.187 | 7 |
| 0.002 | 3.8 | 292.489 | 150*, 276.496 | 9, 276.496 | 3 |
| 0.002 | 3.8 | 527.468 | 150*, 516.833 | 24, 516.077 | 5 |
| 0.002 | 4.9 | 501.662 | 150*, 441.136 | 10, 440.428 | 4 |
| 0.002 | 5.1 | 460.037 | 150*, 284.309 | 18, 284.192 | 5 |
| 0.002 | 7.9 | 327.098 | 150*, 288.207 | 4, 288.023 | 2 |
| 0.002 | 26.0 | 759.293 | 150*, 337.621 | 2, 331.699 | 2 |

- **The switches' noise no longer matters.** At $s = 0.002$ plain EM is still 11 to 428 nats above the collapsed step's free energy after 500 steps.
- **The overlap of the states does.** With a distance above 3.5 the collapsed step takes 2 to 25 steps, below 3 it takes 22 to 566: which state a point is in is a latent variable that is still held, and EM is slow where it is uncertain. SQUAREM helps there: at most 23 cycles in all 24 runs, with the same free energies.

In `Float32` (the orchestrator's run, 3 of these models with $s$ from 0.3 to 0.002) one step loses at most $1.4\cdot10^{-4}$ of the objective for $s\ge0.005$ and 0.0094 of 47.8 at $s=0.002$; EM's free energy ends within 0.004 for $s\ge0.005$, and 0.06 and 0.10 too high for two of the three models at $s=0.002$.

Tests: `test/collapsed_em.jl` of Lenticulum. The oracle writes out the density of $(x, a)$ with the intermediates integrated out, without the library, and checks that its gradient vanishes at the step's result, on random models, with $x$ observed or latent, in a plate or node by node; then frozen paths, plate weights, an ordinary factor beside them,
`Float32`, JLArrays, a regime with its own noise per outcome read by a Gaussian factor, and that `fit_em` ends at a stationary point with a free energy that never rises.
