#implementation

> Passing points instead of beliefs. A Rao-Blackwellised Gibbs sampler draws chosen variables
> (typically discrete switches) from their exact conditionals, integrating the rest out by belief
> propagation with the drawn ones pinned. A sample buffer keeps the samples, weighs them by a
> filter, forgets old ones, and averages energies, residual moments and Monte Carlo EM gradients
> without losing the structure of a multivariate energy.

> Sources: Wei & Tanner, *A Monte Carlo Implementation of the EM Algorithm and the Poor Man's Data Augmentation Algorithms*, JASA 85(411), 1990 (Monte Carlo EM); Delyon, Lavielle & Moulines, *Convergence of a Stochastic Approximation Version of the EM Algorithm*, Ann. Statist. 27(1), 1999 (the decaying filter). code: `sampling.jl`, `messages.jl` (pins), `free_energy.jl`; tests: `test/sampling.jl`, Lenticulum's `test/switching_constraint.jl`, `test/gibbs_incremental.jl` and `test/lp020.jl`; benchmark: `bench/gibbs_profile.jl`
>
> Bibliography: [[Bibliography#^wei1990montecarlo|Wei & Tanner 1990]] · [[Bibliography#^delyon1999saem|Delyon et al. 1999]]
>
> Theory (CT-ML wiki): [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

Implements §6b of [[Extending Mycelium]].

## Pins

`pin!(store, g, :v, value)` makes variable `v` observed for the time being: its marginal, and every
message it sends to a factor, is `DiracBelief(value)`, whatever the factors send it. Pins live in
the `MessageStore`, so a sampler moves them between updates without rebuilding the graph. `reset!`
clears messages and keeps pins. Only `marginal` and `excluded_marginal` read them, and every reader
of beliefs goes through those two (variable → factor messages, the Bethe variable terms, the
read-out). The free-energy functions see a pinned variable as clamped data.

## The sampler

`GibbsSampler(g, sampled)` names the variables to draw. One update of variable $v$:

1. pin every other sampled variable at its current point and release $v$;
2. clear the messages and run the schedule (a tree schedule by default);
3. draw $v$ from its marginal (`sample_belief`: Dirac, categorical, proper Gaussian, mixture).

The marginal of $v$ is its exact conditional given the pins whenever the graph without the pinned
variables is a tree with closed-form messages. In a conditional-Gaussian graph with its discrete
variables sampled, that is the case, and the continuous variables are integrated out exactly,
never sampled (Rao-Blackwellisation). Blocks are sampled jointly by making them one variable, e.g.
one switching factor with $2^B$ outcomes for $B$ overlapping switches. That is the mixing remedy for
switches that explain each other away, the same block structure that fixes the pair-moment bias
of factorised beliefs.

`gibbs_init` draws the first points in order, each from its marginal with the earlier ones pinned.
For the later ones that marginal is only approximate; it starts the chain and nothing more.

## Incremental updates (I38)

A full rerun per update costs one inference per sampled variable, so a sweep over a chain of $T$
switches is $O(T^2)$ messages. On a tree most of that is waste. The directed message on an edge depends
only on what lies behind it: a variable's message to a factor on the variable's pin, or, if it is free,
on the messages into it from its other factors; a factor's message to a variable on the messages into
the factor on its other edges. The conditional of $v$ reads only the messages towards $v$, and none of
those depends on $v$'s own pin. So an update of $v$

1. releases $v$ without clearing anything;
2. computes the messages towards $v$ that are missing, and the missing ones behind them, on demand and
   behind-first (`_demand!`, an explicit stack, since the depth is the tree's);
3. draws $v$ and pins it; if the point changed, clears the messages $v$ sends and everything
   downstream of them (`_invalidate_from!`).

The store is kept so that a message is present exactly when it is current for the pins. A cleared
message's dependents are always cleared too, so the clearing stops at the first message that is
already missing, and each message is cleared at most once per time it is computed. A draw that
repeats the old point (a switch that keeps its value) clears nothing. In a forward scan over a chain,
an update recomputes the few messages between the previous switch and this one, and the messages
from the other end once per sweep: $O(T)$ per sweep. Each message is computed by `_step!` from the
same inputs as in a full tree sweep, and the conditional combines the same messages in the same
order, so the conditionals are the full rerun's bit for bit, and one random stream gives the same
chain (both tested). A missing message also keeps a factor's cavity (the `prior` its rule ignores on
these graphs) a product of current messages only, so a stale point mass cannot contradict a fresh one.

`GibbsSampler(g, sampled; incremental = nothing)` takes this path when it equals the full rerun:
a `TreeSchedule` that computes every legal message once, on a tree, with `BeliefPropagation` or
`MixtureReduction` nodes whose messages do not read the target's cavity (`_tree_exact`), all of
whose factors declare `repeatable_messages` (a reused message is the one a rerun would compute).
`incremental = true` throws where these do not hold, `false` always reruns.

Each pass (`gibbs_init`, `gibbs_sweep!`) starts from an empty store: `ps` and `st` may have changed
since the last call (a Monte Carlo EM step), and a parameter changed in place could not be detected.
That costs one inference's worth of messages per sweep, the right-hand messages of a scan. After the
pass the store holds only messages current for the pins, not a complete run; `record!` reruns
inference anyway.

## The buffer: kept, filtered, forgotten

A `SampleBuffer(filter; horizon)` stores, per sample:

- the pins;
- the graded local free energies of every factor and the variable corrections;
- the total (the pinned graph's scalar free energy);
- every factor's residual mean and covariance (`factor_residual_moments`, implemented by
  Lenticulum's constraint factors);
- an optional weight;
- the parameter step at which it was drawn.

The **filter** weighs the samples by age:

- `WindowFilter(n)`: the last $n$, equal weights;
- `DecayFilter(λ)`: $\lambda^{\text{age}}$, which with $\lambda$ moved towards 1 is stochastic-approximation EM.

`advance!` counts a parameter step and forgets samples older than `horizon` steps, since samples
from old parameters bias the gradient.

The queries obey the averaging requirement of [[Extending Mycelium]] §6b:

- `energy_moments`: the weighted mean and variance of every graded component, of each sample's
  *already scalarised* local energies. Nothing is averaged before its scalarisation.
- `residual_moments(buffer, factor)`: the mean and the full covariance of the factor's residual
  vector, by the law of total covariance (mean of within-sample covariances plus covariance of
  within-sample means). For a squared-norm scalarisation these are exact sufficient statistics,
  $\mathbb E\lVert r\rVert^2_W = \lVert \bar r\rVert^2_W + \operatorname{tr}(W \operatorname{Cov} r)$.
- `free_energy_mean`: the weighted mean of the totals, each $-\log p(\text{data}, \text{pins})$ on an exact
  pinned graph.
- (`sample_gradient` is in `MyceliumLearning`, [[sample_gradient]], since 2026-11-10.)
- `sample_gradient`: the weighted mean of each sample's gradient of its total at the current
  parameters.

## The gradient

`sample_gradient` pins each stored sample, reruns inference at the current parameters, and
takes the gradient of the total ($-\log p(\text{data}, \text{pins})$) at those parameters. With exact posterior weights it equals the gradient
of the exact $-\log p(\text{data})$ (Lenticulum's test, against finite differences of the enumerated
likelihood). With posterior samples it is the Monte Carlo EM gradient.

By default (since 2026-11-01) each sample's pinned inference is followed by
`free_energy_gradient`, which holds the factor beliefs fixed
([[LP-020 The fixed-message parameter gradient is not the free-energy gradient]]). That is one
inference per sample, and exact once the inference has converged, as on a pinned tree. The first
version differentiated through the inference instead: one inference per sample and, with
reference differences, per parameter coordinate too. It stays as `through_inference = true`,
needs no factor hook, and is what the default is checked against.

## Where a Gibbs sweep spends its time (2026-11-29)

`bench/gibbs_profile.jl`: a switching chain with $d = 2$ ($x_{t+1} = x_t + u_t + \varepsilon$, $u_t$ a
binary `SwitchingConstraintFactor`, $x_t$ observed through a `LinearConstraintFactor`), all $T - 1$
switches sampled and the states integrated out. Julia 1.13.1, one thread, Ryzen 7 7800X3D; one
`gibbs_sweep!`, best of 3, with the incremental updates (the default) and with a full rerun per
update (`incremental = false`):

| T | factors | tasks of a full rerun | incremental (ms) | (MiB) | full rerun (ms) | (MiB) | ratio |
|---|---|---|---|---|---|---|---|
| 25 | 99 | 342 | 0.90 | 1.1 | 21.9 | 28.3 | 24 |
| 50 | 199 | 692 | 1.77 | 2.3 | 90.5 | 118.3 | 51 |
| 100 | 399 | 1 392 | 3.63 | 4.7 | 397.2 | 477.2 | 109 |
| 200 | 799 | 2 792 | 7.29 | 9.6 | 1 589.8 | 1 949.3 | 218 |

**The incremental sweep is linear in the chain's length** (×2.0 per doubling); the full rerun is
quadratic (×4.1, ×4.4, ×4.0), since each of its $T - 1$ updates clears the store and reruns the whole
tree schedule (`propagate!` is 100 % of an update; `reset!`, `marginal` and the draw under 0.1 %).
Before I38 the full rerun was the only path (22.0, 92.3, 408.3, 1 607.7 ms, the same within noise).

Inside the messages, profiles at $T = 200$ (100 incremental sweeps, 6 549 samples; 5 full sweeps,
60 463 samples; share of samples with the frame on the stack, so the rows overlap):

| frame | incremental | full rerun |
|---|---|---|
| `grow_to!`: collecting the input parts in `_message` (`constraint.jl`) and `_switch_message` (`switching.jl`), whose element type `Tuple{Symbol,Tuple{Vector,Matrix,Any}}` is widened at run time; includes `_split_moments` | 36.9 % | 32.4 % |
| `jl_f__compute_sparams`: static parameters computed at run time, inside that collection | 15.2 % | 14.7 % |
| `svdvals`: `_projected_rank(At, At)`, a rank check of the coefficient on every message, though it depends only on the parameters | 17.8 % | 20.1 % |
| `_split_moments`: the inputs' moments, the real work of the collection | 16.0 % | 11.6 % |
| `ijl_apply_generic`: every dynamic dispatch, the erased store's among them | 8.4 % | 10.5 % |
| garbage collection | 11.0 % | 7.2 % |
| `cholesky` | 5.6 % | 5.3 % |
| `_invalidate_from!` (clearing) | 0.2 % | — |

With the reruns gone, what is left is the cost per message: the input collection (about 21 % beyond
its real work) and the rank check (18 %) are the factors' (Q27); a typed message store would remove at
most part of the 8 % of dispatch. Profiles: `~/.cache/lenticulum/gibbs_profile/` (`flat-*.txt`,
`tree-*.txt`).

**After Q27 (2026-11-29).** The input parts are a tuple over the other channels and the coefficient's
rank check goes through `_rank_deficient`'s memo (`lib/Lenticulum.jl/src/constraint.md`, "The input
parts and the rank check per message"); the messages and the chains are bit for bit what they were.
Same machine, best of 3, before → after:

| T | incremental (ms) | (MiB) | full rerun (ms) | (MiB) |
|---|---|---|---|---|
| 25 | 0.89 → 0.56 | 1.12 → 0.71 | 22.1 → 13.2 | 28.3 → 18.2 |
| 50 | 1.81 → 1.07 | 2.33 → 1.48 | 92.6 → 54.9 | 118.3 → 76.3 |
| 100 | 3.72 → 2.23 | 4.66 → 2.94 | 397.3 → 248.6 | 477.2 → 306.2 |
| 200 | 7.50 → 4.54 | 9.57 → 6.10 | 1 614 → 1 004 | 1 949 → 1 259 |

(The "before" run, beside the table above, gives the spread between runs: 7.50 against 7.29 ms.) In
the incremental profile at $T = 200$ (3 612 samples against 6 108): `grow_to!` 31.5 → 0.3 %, static
parameters at run time 13.9 → 0 %, `svdvals` 20.0 → 4.4 % (what is left is the switching factor's
`_projected_rank(Ta, Ta)`, whose `Ta` depends on the inputs in general); `_split_moments` is now
20.1 %, dynamic dispatch 12.2 %, `cholesky` 8.4 % (the same dispatches, a larger share of a shorter
sweep; I37, Q23). Logs: `~/.cache/lenticulum/q27/`.

**After Q28 (2026-12-21).** Small CPU Cholesky operations run in plain-Julia loops without OpenBLAS
(`lib/LenticulumCore.jl/src/small_cholesky.jl`, [[small_cholesky]]), `_precision_isproper` allocates
0 bytes at $d \le 2$, and `_split_moments` uses `LenticulumCore._mean_cov` on proper beliefs. Same
machine (Ryzen 7 7800X3D, Julia 1.13.1, 1 thread, quiet run, best of 3; before Q28 at $T \le 100$
from `~/.cache/lenticulum/q28/gibbs_before.log`, $T = 200$ from Q27 above):

| T | incremental (ms) | (MiB) | full rerun (ms) | (MiB) |
|---|---|---|---|---|
| 25 | 0.57 → 0.46 | 0.71 → 0.57 | 13.39 → 10.77 | 18.22 → 14.87 |
| 50 | 1.15 → 0.90 | 1.48 → 1.20 | 56.82 → 45.32 | 76.34 → 62.45 |
| 100 | 2.24 → 1.84 | 2.94 → 2.38 | 244.97 → 205.97 | 306.20 → 249.65 |
| 200 | 4.54 → 3.83 | 6.10 → 4.96 | 1 004 → 821.68 | 1 259 → 1 030.97 |

Allocations drop 19 % at every $T$. In the incremental profile at $T = 200$ (3 049 samples):
`cholesky` 8.4 → 0.0 %, `_split_moments` 20.1 → 10.3 % (full rerun: 19.7 → 4.1 %), dynamic dispatch
15.5 %, garbage collection 8.3 %, `svdvals` 3.7 %. Logs: `~/.cache/lenticulum/q28/gibbs_quiet.log`.

## Tested

- Incremental updates (I38): Mycelium's `test/sampling.jl` on 40 random trees of `TableFactor`s (pairs
  and triples, categorical priors, a random subset sampled): at every update of three sweeps the
  conditional, and every message left in the store, equal a full rerun's bit for bit; one random
  stream gives the same chain in both modes; the frequencies on an all-sampled chain match
  enumeration; the refusals. Lenticulum's `test/gibbs_incremental.jl` on 12 random
  conditional-Gaussian trees (switching and linear-constraint factors, data on one-way edges): the
  conditionals within $10^{-12}$ of the full rerun's (they are equal), the same chain, and `record!`
  after an incremental sweep equal to one from a fresh store.

- Mycelium's `test/sampling.jl`: pins (marginal, free energy, `reset!` keeps them, `unpin!`);
  `sample_belief` against its distributions; the sampler on a categorical prior; window and decay
  weights; per-component energy moments; forgetting by horizon; the errors.
- Lenticulum's `test/switching_constraint.jl`, on two overlapping switches into a sum node:
  - the sampler's frequencies against the enumerated posterior;
  - with every configuration at its exact weight, each total is $-\log p(x, k)$, the residual
    moments match Gaussian conditioning, and the gradient matches finite differences of
    $-\log p(x)$ in `c`, `b` and `logw`. The default and `through_inference = true` agree to $10^{-6}$.

## Not done

- Incremental updates on loopy graphs, other schedules, or nodes whose messages read the cavity
  (expectation propagation, mean field): those rerun in full. Keeping the store between sweeps when
  `ps` is unchanged would save the one inference per sweep; it needs a way to tell that `ps` and `st`
  did not change, in place included.
- No convergence diagnostics (effective sample size, several chains) and no tempering.
- Sampling of continuous variables works through `sample_belief`, but a pinned continuous
  variable makes its neighbours' messages Dirac-driven, and nothing here checks that this mixes.
- The buffer re-runs inference per stored sample for the gradient; caching the pinned stores would
  trade memory for time.
- No `parameter_step`-style driver: the caller applies the gradient with an optimiser.

A buffer entry evaluates each factor once. Its total applies each factor’s scalarisation to its recorded energy and adds the variable counting terms.

Each Gibbs pass checks the supplied state tree. A nonempty state leaf selects the full schedule so that every state transition occurs in order.

Gaussian draws use normal noise in the mean’s element type on the moments’ device. Diagonal covariance scales the noise elementwise.
