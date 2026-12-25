#implementation

> `collapsed_em_step`: an M-step in which intermediate variables of a cluster node are integrated out before the offsets are fitted. Where a switch of small noise feeds a sum it needs a few steps where `em_step` needs thousands.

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

Two switches with two states each feeding a sum in two dimensions, 80 points, until the free energy falls by less than $10^{-9}$ or 3000 steps (one run each, 2026-12-25, CPU under load, so the times are rough). $s$ scales the switches' noise ($Q_l = s^2(LL^\top + I)$, $L$ a matrix of standard normals); the plain runs marked * stopped at the limit.

| $s$ | `em_step` | with SQUAREM | `collapsed_em_step` |
|---|---|---|---|
| 0.3 | 3000*, $F$ = 430.746, 12.5 s | 139, 430.184, 2.2 s | 34, 430.184, 0.17 s |
| 0.02 | 3000*, 293.879, 11.3 s | 2881, 293.593, 42 s | 4, 293.593, 0.02 s |
| 0.002 | 3000*, 297.472, 11.4 s | 3000*, 288.141, 40 s | 4, 288.023, 0.02 s |

Tests: `test/collapsed_em.jl` of Lenticulum. The oracle writes out the density of $(x, a)$ with the intermediates integrated out, without the library, and checks that its gradient vanishes at the step's result, on random models, with $x$ observed or latent, in a plate or node by node; then frozen paths, plate weights, an ordinary factor beside them,
`Float32`, JLArrays, a regime with its own noise per outcome read by a Gaussian factor, and that `fit_em` ends at a stationary point with a free energy that never rises.
