#implementation

> `graph_batch` (`graph_batch.jl`, I36): $n$ separate problems of one structure as one graph, a plate whose template is the whole model. Each problem gets the messages
> it would get alone; the same message of all problems is computed in one call. On one CPU thread this was 4 to 8 times faster than a loop over 100 or more small Kalman smoothers.

> Sources: original to this repository. code: `graph_batch.jl`, `bench/graph_batch.jl`; tests: `lib/Lenticulum.jl/test/graph_batch.jl`; vault: [[Parallelism and Compilation]] §3.

## How it works

The graphs' nodes are copied into the replicas of one plate, `x` of graph $i$ as `x[i]`, by [[plates|plate!]], which ties the parameters. Nothing is shared but parameters, so the
batch is $n$ components. `plate_schedule(gb, schedule)` lifts a schedule of the first graph (its edges have the same numbers in the batch), and each of its tasks becomes one
group of $n$ independent messages held as a block ([[blocks]]).

- **Parameters** are those of one graph. Keys in `untied` get an entry per problem; `batch_parameters` builds that tree. The gradient of the batch's free energy in a shared parameter is the sum over the problems.
- **Free energies.** `replica_free_energies` sums the terms of each replica. `scalar_free_energy` gives only the total.
- **Convergence.** The residual is the largest over the problems, so every problem runs as many sweeps as the slowest one.
- **Order.** The lifted schedule is sequential: a flooding schedule given to `plate_schedule` runs its tasks in place, in its order, as for any plate.
- **Models with plates.** Their plates are unrolled. The result is right, but the messages of the inner replicas are not batched with each other; that needs nested plates (I9).
- **Refused:** graphs of another structure (names, order, keys, rules, channels, directions, couplings), and shared factors with a state (by the free energy, as for any tied factor).

## Checks

On 24 random graphs (trees; loopy graphs stopped after 7 sweeps, not converged; shared and own parameters; one and two dimensions) every marginal and every problem's free energy equals the single run's to a relative $10^{-10}$.

## Measured (2026-12-25)

`julia -t 1 bench/graph_batch.jl`: Kalman smoothing of $n$ sequences of $T$ steps in $d$ dimensions, tree schedule, best of five runs. The machine (Xeon, 2.1 GHz, 4 cores) ran test suites at the same time, so the times are rough.

| T | d | n | `infer!` alone, ms | batch, ms | ratio | sweep alone, ms | batch, ms | ratio | build, ms |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 2 | 10 | 1.0 | 0.5 | 2.1 | 0.6 | 0.15 | 3.6 | 1 |
| 5 | 2 | 100 | 8.0 | 1.2 | 6.5 | 8.3 | 0.21 | 39 | 12 |
| 20 | 2 | 100 | 30.7 | 5.9 | 5.2 | 34.3 | 1.37 | 25 | 57 |
| 20 | 8 | 100 | 51.9 | 12.9 | 4.0 | 65.3 | 3.87 | 17 | 48 |
| 5 | 2 | 1000 | 73.4 | 9.1 | 8.0 | 85.4 | 1.80 | 47 | 219 |
| 20 | 2 | 1000 | 675 | 96 | 7.0 | 318 | 10.8 | 30 | 722 |

- A sweep gains more than `infer!`, which also creates the store and reads one marginal per variable and problem.
- **Building the batch costs more than one solve.** Building the single graphs is not in the table. The batch pays when it is solved repeatedly, as in training. For new data in the same structure change the data at call time (U6) instead of building again.
- Not measured: a GPU (I32), several threads, larger dimensions.
