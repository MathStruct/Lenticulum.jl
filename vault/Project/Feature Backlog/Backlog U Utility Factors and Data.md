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
| U1 | Data loading from `MLUtils.jl` (`DataLoader`): minibatches fed into a plate's data (U6), shuffling, epochs, as an optional extension. The loop it serves: load a batch, infer on the plate's message blocks, take the free-energy gradient (one call per template factor, `blocks.md`), step (`parameter_step`, or L7's `train!`), load the next. Two parts beyond loading: **a last batch smaller than the plate** is masked within a fixed capacity, so the plate size and the compiled structure do not change (as in [[Parallelism and Compilation]] §5); and **what carries over between batches** is stated and tested: the replicas' messages are reset (or warm-started from a per-datum cache, optionally), while the messages and beliefs of the shared variables are kept. Oracle: one epoch with a single batch of all $N$ points equals full-batch training bitwise; with batches, the scaled gradient (L20) is unbiased on a linear-Gaussian model, checked against the full gradient averaged over all batchings | proposed | U6, L20 | medium | Daniel, 2026-11-05; 2026-11-29 (the batch loop) | every example builds one `DataFactor` per point by hand and keeps all data in the graph; minibatch training needs the plate's data swapped per batch |
| U4 | Shared plate statistics: a constructor for a plate whose replicas share mean and scale variables ($x_i \sim \mathcal N(\mu, \sigma^2)$), the probabilistic reading of batchnorm's batch statistics | proposed | — | low | Daniel, 2026-11-05 | expressible today (`lib/Lenticulum.jl/examples/hierarchical_models.jl`); the posterior over $\mu, \sigma$ replaces running averages at test time. Not batchnorm's forward pass, which couples every replica through a non-local factor and is no density |
| U5 | Further utility factors: a deterministic map (a function as an exact relation, `FunctionFactor`), a permutation or reshape of a channel, a sum or average of several channels, a constant (clamp) factor with its own schedule | proposed | — | low | Gemini review §4 (a `FunctionFactor`), Daniel, 2026-11-05 | the common glue of a model, written by hand each time |
