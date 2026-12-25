#implementation

> `edge_diagnostics`: what each edge of a fitted structure is worth. It separates how often an edge is used from how much it gains when it is, so that a rare but valuable connection is not taken for one to prune.

> Sources: the wish is Daniel's (2026-11-05, row S5); the cost is BIC's; [[structure_scores]] for scores of whole structures; code: `edge_diagnostics.jl`, `replica_free_energies` of Mycelium ([[graph_batch]]); tests: Lenticulum `test/edge_diagnostics.jl`.

## The numbers

An edge is given by the parameters without it: a coefficient set to zero, a switch state with log-weight $-\infty$. The data are the replicas $i$ of a plate. With $F_i$ the free energy of a replica,

$$
v_i = F_i(\theta_{\text{without}}) - F_i(\theta) = \log\frac{p(x_i\mid\theta)}{p(x_i\mid\theta_{\text{without}})}
$$

is what the edge gains on datum $i$ (the second equality needs exact messages and factors normalised in the data). Let $q_i$ be the posterior mass of the switch states that use the edge.

| field | meaning |
|---|---|
| `usage` | mean $q_i$; without a switch the share of data with $v_i>0$ |
| `gain_when_used` | $\sum q_i v_i/\sum q_i$ |
| `value` | $\sum_i v_i$, times the plate's weight |
| `net` | `value` minus the cost of the parameters, by default $\tfrac p2\log N$ |
| `stability` | share of bootstrap resamples of the data with `net > 0` |

For a switched edge $v_i$ includes the price of the choice: a datum that surely uses it gains the log-likelihood ratio plus $\log\pi_{\text{on}}$, one that surely does not loses $-\log\pi_{\text{off}}$.

Example (`test/edge_diagnostics.jl`, 200 data, 3 % of them far off): the rare edge has usage 0.03, gain 73 nats where used, value 433, stability 0.999. A coefficient of 0.02 that is on for every datum helps half of them (0.5), by 0.016 nats each, and has net value $-3.0$.

## What `value` bounds

The other parameters are held. Refitting without the edge can only lower $F(\theta_{\text{without}})$, so `value` is at least the gain over the refitted structure. A negative `net` is therefore a reason to prune, whatever a refit gives; a positive one is only a reason to refit and compare. Of two edges that can do each other's work each may look worthless while the other is there: remove one, then ask again.

The bootstrap resamples the $v_i$, at fixed parameters. It shows an edge whose value rests on few data, since a resample may miss them; it does not show how the fit itself would change.

## Limits

- The replicas must be separate: a graph with latent variables outside the plate is refused, since a datum has no free energy of its own there.
- On a graph with loops the free energies are Bethe's.
- A continuous variable that reads a switch without a cluster node around both has a mixture as marginal, and the free energy refuses it; use `cluster`.
- Each edge costs one inference on the whole plate.
- For a store that keeps edges out of memory, `used` says which data need the edge. No such store exists; nothing here was measured for it.
