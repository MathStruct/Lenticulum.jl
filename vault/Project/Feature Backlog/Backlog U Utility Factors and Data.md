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
| U8 | **Field representation and observation operators (optional).** Describe a discrete field by its space, domain, basis and version; wrap backend evaluation at arbitrary positions, gradients/fluxes with interface conventions, point/surface/volume measurements and their actions. Support fixed positions first, unknown positions as nonlinear relations later; test consistency with the backend, manufactured fields, admissibility and out-of-domain refusals across resolutions. See [[PDE Inference Requirements]] §4. No mandatory FEM dependency, no new factor when an existing linear/nonlinear relation suffices. | proposed | — | low | Daniel, 2027-01-02; [[PDE Inference Requirements]] | keep physical readout independent of mesh indices and allow heterogeneous fields without forcing the T5 pilot to expose them |
