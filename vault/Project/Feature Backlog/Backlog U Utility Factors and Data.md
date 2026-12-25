#overview

> Section U of the [[Feature Backlog]]: data loading and the small exact factors written by hand today (asked for 2026-11-05). Open rows only; a row that is
> done moves to [[Backlog Done 2026-11]] with its id. Status, priority, ids and the column *needs*
> are explained in [[Feature Backlog]], which also holds the dependency graph.

> Sources: original to this repository; the sources of each row are in its *source* column.

Daniel: "there should be a whole bunch of utility factors that are still lacking." Mycelium has
`DataFactor`, `PriorFactor`, `LossFactor`, `RelayFactor` (an equality between two variables),
`OptimiserFactor`, `TableFactor` and `StraightThroughFactor`; Lenticulum has `SplitFactor` (U2, done 2026-11-20) and `ScaleShiftFactor` (U3, done 2026-11-20). Today the operations below are
written by hand, from `LinearConstraintFactor`s with selection matrices or from graph code.

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| U7 | A start per datum in minibatch training: keep each datum's messages between epochs and give them to the replica that holds it next, for graphs where a cold start needs many sweeps (loops, mean field). `train!` clears the replicas' messages in every batch now. Needs the data's indices from the loader. Oracle: the converged beliefs do not change; the sweeps saved are measured | proposed | — | low | U1, 2026-12-25 | of no use on trees, where two sweeps are exact |
| U4 | Shared plate statistics: a constructor for a plate whose replicas share mean and scale variables ($x_i \sim \mathcal N(\mu, \sigma^2)$), the probabilistic reading of batchnorm's batch statistics | proposed | — | low | Daniel, 2026-11-05 | expressible today (`lib/Lenticulum.jl/examples/hierarchical_models.jl`); the posterior over $\mu, \sigma$ replaces running averages at test time. Not batchnorm's forward pass, which couples every replica through a non-local factor and is no density |
| U5 | Further utility factors: a deterministic map (a function as an exact relation, `FunctionFactor`), a permutation or reshape of a channel, a sum or average of several channels, a constant (clamp) factor with its own schedule | proposed | — | low | Gemini review §4 (a `FunctionFactor`), Daniel, 2026-11-05 | the common glue of a model, written by hand each time |
