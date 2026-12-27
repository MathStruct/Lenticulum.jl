#implementation

> `grouped_schedule` (`grouped.jl`, I35): the messages of a sweep that do not depend on each other, computed together outside plates, for factors with parameters of their own.
> It is for device arrays, where every message costs a few kernels: a group of $n$ messages takes a number of kernels and of reads that does not depend on $n$.
> On a GPU it is 10 to 130 times as fast as the plain sweep there, but the plain sweep on the host is still faster than both for every grid measured (up to 8760 messages). On the host the plain sweep runs.

> Sources: original to this repository. code: `grouped.jl`, `../../../bench/grouped_schedule.jl`; tests: `lib/Lenticulum.jl/test/grouped_schedule.jl`, `device_transfers.jl`; vault: [[Parallelism and Compilation]] §3–§5, [[Backlog I Inference and Graph Execution]].

## Levels

A message to a factor reads the other messages at its variable; a message to a variable reads the other messages at its factor, and for some factors the target's cavity
(`_dependents!`, the relation the residual schedule uses). `_task_levels` gives each task of a sequential list the lowest level that is

- above every earlier task that writes what it reads, and above an earlier copy of itself;
- not below an earlier task that reads what it writes. The two may share a level, because a level is computed from the store as it was and committed afterwards.

So every message reads what it reads in the plain sweep. A flooding sweep is one level. A tree has as many levels as its longest path, a star about three, and a chain one per message:
there is nothing to gain on a chain under a tree schedule ([[chain]] has the parallel form).

Reordering is only allowed if no message changes a state that another reads. All factors must declare `repeatable_messages`, and the state may hold input data only; otherwise the
sweep is that of the inner schedule.

## Groups and stacks

Within a level the tasks are grouped once, by what the graph fixes: messages to factors by dimension; messages of the factors with a `linear_relation` by type, target
channel, channels, dimensions and number of equations. At run time a group is split by the kinds of its inputs, and what does not fit is computed by `step!`'s code, one by one.

- **Sums.** A variable with two or more Gaussian inputs, at least one of them proper: $\eta = \sum\eta_k$, $\Lambda = \sum\Lambda_k$ on $d\times n$ and $d\times d\times n$ arrays.
  An extended Gaussian without hard directions enters by its canonical form. With one input the message is passed on, which costs nothing.
- **Relations.** $\sum_c A_c x_c = C + \varepsilon$ with $\varepsilon\sim\mathcal N(0,Q)$, one $(A, C, Q)$ per factor, read from its `cluster_form`. For inputs $\Lambda_c = L L^\top$ and
  $W = L^{-1}A_c^\top$, $R = Q + \sum W^\top W$; with $R = L_R L_R^\top$ and $V = L_R^{-1}A_t$ the message has the precision $V^\top V$. Inputs must be points or proper Gaussians and $A_t$ of full
  column rank (decided on the host, once per set of parameters). Flat messages, those of a partial observation for instance, stay single.
- **The residual** is the largest distance of the messages as they are represented. A sum with a flat summand is an `ExtendedGaussian` in the plain sweep (distance in $\mu$ and $\Sigma$) and
  canonical in a stack (distance in $\eta$ and $\Lambda$). The messages are equal, but on graphs with partial observations the residual of an unconverged sweep can differ (8.9 against 14.1 in one
  sweep of the test's graph), so a loose tolerance may stop at another sweep.
- **The linear algebra** is written as broadcasts over the last dimension: the products take one per inner index, the factorisation and the solves two to four per column. The batched
  factorisations of I33 would replace them for larger matrices. A factorisation that fails sends its whole group to the single path, which decides what to do or throws.

The results stay in the stack. An edge's belief is a view of its column, so every other reader (marginals, the free energy, `step!`) works as before. `_StackedColumn` remembers for an edge
which column its belief is, and holds only while the store has that very object: a message written from outside is copied into a stack when it is read next. Gathering is then one
indexing operation per source stack.

Between sweeps of one store a schedule keeps the stacked parameters and the single messages whose parameters and inputs are the same objects (`reuse`). A change in place is not seen, as for `ResidualSchedule`.

## Checks

- The levels, on random graphs with random task orders and repeated tasks, against the definition above.
- The grouped order on the host, with every message computed singly: bit for bit the plain sweep (messages, residuals, iteration numbers, state), on 16 random graphs, damped and not.
- The stacked kernels on the host and on JLArrays, Float64 and Float32: equal to the plain sweep up to rounding after each of four sweeps, on random trees and loopy graphs with one to three
  dimensions, partial observations and both relation types.
- Flat messages, from sums of partial observations and from relations of rank one, stay flat.
- Marginals of trees against `tree_schedule`; other parameters, another graph, pins and messages written between sweeps.
- A flooding sweep on JLArrays reads the device equally often for rings of 10 and 40 variables, at most 8 times.

## Measured (2026-12-26), on the host only

`julia -t 1 bench/grouped_schedule.jl`: flooding sweeps of a square grid of untied `GaussianFactor`s with a prior on each variable, Float64, shortest of seven sweeps. Xeon at 2.1 GHz, one
thread, while tests ran beside it, so the times are rough. "Grouped" is the grouped order without stacks, as it was before the host was given the plain sweep.

| grid | d | messages | plain, ms | grouped, ms | stacked, ms |
|---|---|---|---|---|---|
| 12 × 12 | 2 | 1344 | 3.1 | 4.2 | 5.2 |
| 12 × 12 | 4 | 1344 | 3.3 | 5.0 | 6.2 |
| 12 × 12 | 16 | 1344 | 12.6 | 16.6 | 28.2 |
| 30 × 30 | 4 | 8760 | 28 | 55 | 43 |


## Measured on a GPU (2026-12-27)

`DEVICE=cuda julia -t 1 --project=gpu bench/grouped_schedule.jl` at `aab2c27d1`: RTX 3080, CUDA.jl 6.6.0, Julia 1.13.1, nothing else running. Shortest of seven sweeps; a second run differs by at most 11 %.
The last column is the plain sweep in Float64 on the host of the same computer (Ryzen 7 7800X3D, one thread).

| type | grid | d | messages | plain on the GPU, ms | grouped, ms | stacked, ms | plain on the host, ms |
|---|---|---|---|---|---|---|---|
| Float32 | 4 × 4 | 2 | 128 | 34.2 | 3.5 | 3.1 | 0.14 |
| Float32 | 12 × 12 | 2 | 1344 | 379 | 5.8 | 5.8 | 1.5 |
| Float32 | 12 × 12 | 4 | 1344 | 377 | 6.2 | 5.9 | 1.7 |
| Float32 | 12 × 12 | 16 | 1344 | 390 | 8.2 | 8.2 | 5.8 |
| Float32 | 30 × 30 | 4 | 8760 | 2797 | 20.9 | 21.4 | 11.7 |
| Float64 | 30 × 30 | 4 | 8760 | 2870 | 23.1 | 21.7 | 11.7 |

- A message of the plain sweep takes about 0.3 ms on the GPU, whatever its size. The groups remove almost all of that.
- The host stays faster here, by a factor of 1.4 for d = 16 and 1.8 for 8760 messages. The gap closes with d and with the number of messages, so larger graphs can favour the GPU; none was measured.
- The smallest useful group (`atleast = 8`) was not varied and is still a guess.

## Limits

- Not supported: reverse mode through `infer!` (pass the inner schedule), plate, residual, Anderson and chain schedules.
