#overview

> Section U of the [[Feature Backlog]]: data loading and the small exact factors written by hand today (asked for 2026-11-05). Open rows only; a row that is
> done moves to [[Backlog Done 2026-11]] with its id. Status, priority, ids and the column *needs*
> are explained in [[Feature Backlog]], which also holds the dependency graph.

> Sources: original to this repository; the sources of each row are in its *source* column.

Daniel: "there should be a whole bunch of utility factors that are still lacking." Mycelium has
`DataFactor`, `PriorFactor`, `LossFactor`, `RelayFactor` (an equality between two variables),
`OptimiserFactor`, `TableFactor` and `StraightThroughFactor`; Lenticulum has `SplitFactor` (U2, done 2026-11-20), `ScaleShiftFactor` (U3, done 2026-11-20), and `SumFactor` and `FunctionFactor` (U5, 2026-12-25). Today the operations below are
written by hand, from `LinearConstraintFactor`s with selection matrices or from graph code.

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
