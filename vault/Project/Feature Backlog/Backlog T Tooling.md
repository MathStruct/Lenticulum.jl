#overview

> Section T of the [[Feature Backlog]]: benchmarks for optimiser design and regression tracking. Open rows only; a row that is
> done moves to [[Backlog Done 2026-11]] with its id. Status, priority, ids and the column *needs*
> are explained in [[Feature Backlog]], which also holds the dependency graph.

> Sources: original to this repository; the sources of each row are in its *source* column.

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| T1 | A benchmark of inference and learning problems for optimiser design: problems with exact or reference answers where today's methods are slow or fail, run by one script that records sweeps, wall time, error against the reference, the free energy reached, and failures. Candidates: the loopy divider (flooding: 326 sweeps to an error of 1e-10, and 97 224 with equal resistors; `bench/bp_spectrum.jl`, `bench/bp_schedules.jl`), a small discrete Ising grid (exact by junction tree), Gaussian grids near the walk-summability limit (measured 2026-11-09 for schedules and Anderson, `bench/bp_grid.jl`), the switch learning of `lib/Lenticulum.jl/examples/structure_clusters.jl` (EM with SQUAREM, restarts, beam), the calibration benchmark, MNIST in both directions. Methods and compositions to compare: damping, SQUAREM, Anderson acceleration, heavy ball, mirror and accelerated mirror descent, Langevin, learned optimisers ([[The Regulariser and the Loss]] §3); the composition laws and an order of experiments are in [[Composing Optimisers]] | proposed | — | medium | Daniel, 2026-11-07 ("needs a serious learning problem to test various methods or compositions") | every optimiser idea so far was tried on one graph or one example; a fixed set of problems makes them comparable and keeps a method that wins on one from being adopted on that alone |

## Production readiness and composition

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| T4 | **Compositional benchmark suite: the rest.** Done: one protocol, runner, rows and summary for chain length, masks, treewidth, rare events against outliers, contradictory clamps, singular noise, single graph edits and the adversarial fixtures ([[Compositional Benchmark]], `bench/compositional.jl`). Left: learned and nonlinear relations in a graph, discrete graphs of larger treewidth, edits of switching graphs, masks on loopy graphs, sequences of many edits, Float32, GPUs, training, and peak memory (only allocations are recorded). | partial | — | high | [[LP-127 Production readiness and compositional learning]] | A common protocol makes different algorithms comparable. |
| T5 | **ModularEIT pilot.** Follow [[Electrical Impedance Tomography]]. Use a fixed synthetic mesh, sensor noise and held-out electrode masks. Check gauge invariance and adjoints against directional differences, and compare forward prediction, inverse reconstruction and missing voltages with the existing solver. Which modes remain prior-dominated? Repeat with mesh and contact mismatch. Report error, uncertainty coverage, failures, latency and memory. Add a reproducible tutorial. | proposed | — | medium | [[LP-127 Production readiness and compositional learning]] | Exercise several queries on one physical graph. |
| T6 | **Streaming state-space pilot.** Compare warm starts, incremental updates and fresh solves under sensor dropout and regime changes. Verify small cases by enumeration or Kalman smoothing. Report tail latency, memory and error after edits. | proposed | I10 | medium | [[LP-127 Production readiness and compositional learning]] | Validate I10 on an independent workload. |
