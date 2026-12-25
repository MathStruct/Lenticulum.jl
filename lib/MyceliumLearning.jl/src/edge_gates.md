#implementation #derivation

> `edge_gates`: whether each candidate edge exists, separately from how large it is. The posterior over all sets of edges follows from one Gaussian inference in which every edge is present.

> Sources: Mitchell & Beauchamp, *Bayesian Variable Selection in Linear Regression*, JASA 83(404), 1988 (the prior); the density ratio is known as Dickey's or the Savage–Dickey ratio (cited from memory; the derivation below does not rest on it); [[The Regulariser and the Loss]] §2, §6; code: `edge_gates.jl`; tests: Lenticulum `test/edge_gates.jl`; measurement: `bench/edge_gates.jl`
>
> Bibliography: [[Bibliography#^mitchell1988bayesian|Mitchell & Beauchamp 1988]]

## The derivation

The candidate weights $\theta$ are a variable of the graph. Edge $e$ owns the coordinates $B_e$, and $\theta_{B_e} = g_e w_e$ with a gate $g_e\in\{0,1\}$ of prior probability $\pi_e$ and a Gaussian slab $w_e$, independent between edges.
Let $O$ be the coordinates of the closed gates and $p$ the model with all gates open. Closing $O$ is conditioning $p$ on $\theta_O = 0$: the likelihood depends on $\theta$ only, and the slabs of the other edges do not depend on $\theta_O$. So

$$
\frac{p(D\mid O\ \text{closed})}{p(D)} = \frac{p(D\mid\theta_O=0)}{p(D)} = \frac{p(\theta_O=0\mid D)}{p(\theta_O=0)},
$$

two Gaussian densities at zero. With $\prod\pi_e\prod(1-\pi_e)$ and normalised over the sets this is the posterior of the gates, and minus the log of the sum is the `shift` from the graph's free energy to $-\log p(D)$ with the gates summed out. The weights given a set are the
posterior conditioned on zeros, and `mean` and `cov` average over the sets.

The sets are enumerated depth first, each step extending a Cholesky factor by one block. Above `maxexact = 16` edges a Gibbs sampler flips one gate at a time; `probability` then averages the conditional probabilities, and `shift` sums over the sets it evaluated, which bounds $-\log p(D)$ from above.

Nothing in the message passing changes, so plates, other latent variables and devices work as they do for a Gaussian weight.

## Use

Let the weights be a variable with a `GaussianPrior`, run inference, and call `edge_gates(store, g, ps, st; weights = :w, prior = :slab, blocks = [1:1, 2:3])`. A structure edit is the rounding of a gate. For
two edges that carry the same information the probabilities per edge are both middling while `patterns` shows that one of them is needed: round the most probable set rather than each gate.

## Measured

`bench/edge_gates.jl`, 2026-12-25: $y = X\theta+\varepsilon$ with 8 inputs and noise variance 1, 200 data sets per row, present weights $\sim\mathcal N(0, 1.5^2)$. Ridge and the gates choose the prior variance, the gates also one $\pi$, by the evidence of the data set on a grid. BIC takes the best of all 256 subsets.

| $n$ | correlation of inputs | weights present | error of $\theta$: least squares | ridge | gates | BIC | wrong decisions per data set: gates | BIC |
|---|---|---|---|---|---|---|---|---|
| 20 | 0 | 1 of 8 | 0.302 | 0.224 | **0.141** | 0.177 | 1.55 | **0.77** |
| 20 | 0 | 4 of 8 | 0.302 | 0.283 | **0.243** | 0.252 | 1.93 | **1.38** |
| 20 | 0 | 8 of 8 | 0.302 | **0.294** | 0.299 | 0.340 | **0.68** | 2.15 |
| 20 | 0.8 | 1 of 8 | 0.634 | 0.327 | **0.246** | 0.377 | 3.07 | **1.14** |
| 20 | 0.8 | 4 of 8 | 0.634 | 0.507 | **0.465** | 0.552 | 2.99 | **2.23** |
| 20 | 0.8 | 8 of 8 | 0.634 | **0.563** | 0.570 | 0.730 | **0.92** | 3.76 |
| 100 | 0 | 1 of 8 | 0.105 | 0.097 | **0.050** | 0.058 | 0.58 | **0.35** |
| 100 | 0 | 4 of 8 | 0.105 | 0.103 | **0.085** | 0.087 | 0.79 | **0.66** |
| 100 | 0 | 8 of 8 | 0.105 | **0.104** | 0.106 | 0.115 | **0.44** | 0.97 |
| 100 | 0.8 | 1 of 8 | 0.219 | 0.179 | **0.091** | 0.115 | 1.47 | **0.54** |
| 100 | 0.8 | 4 of 8 | 0.219 | 0.211 | **0.181** | 0.186 | 1.58 | **1.09** |
| 100 | 0.8 | 8 of 8 | 0.219 | **0.217** | 0.220 | 0.258 | **0.42** | 1.95 |

- The averaged weights are the best of the four where some are absent, and cost up to 2 % more error than ridge where none is.
- **As decisions** (probability above ½) the gates err more often than BIC where edges are absent. A likely reason, not tested: with 8 edges one data set hardly determines $\pi$, and its best value on the grid is often high. Where the share of edges is known, give it.

## Limits

- Exact where the marginal of the weights is: a tree of linear-Gaussian factors. With loops or EP the ratio uses the approximate marginal.
- The weights must be a variable that enters linearly with known inputs. For a product of an unknown weight and an unknown latent variable, as in factor analysis, there is no such marginal (S8).
- The noise stays as given, and the marginals of the other variables are those with all gates open.
- With learned $\pi$ and slab the free energy plus `shift` is the objective; the library does not optimise it (the bench uses a grid).
