#implementation

> `train!` runs inference sweeps and parameter steps in turn, on one data set or over minibatches; `check_rule` tests that an
> update rule rests exactly where the gradient is zero.

> Sources: [[The Regulariser and the Loss]] §3 (condition (O)); code: `train.jl`, `parameter_step` in `gradient.jl`; tests: Lenticulum `test/train.jl`

## The loop

A step is `sweeps` sweeps at the current parameters, then one `parameter_step`. The parameters never change inside an
inference (Mycelium's [[factors]], §5). `free_energies[t]` belongs to the parameters before update `t`.

- **Batches** are `NamedTuple`s for `with_data`, so the graph, its schedule and its compiled code serve all of them. The store is cleared for each
  batch: on a tree the sweeps overwrite it anyway, and on a loopy graph the messages of other data would be an arbitrary start. With `keep_outside = true`
  only the edges that touch a replica are cleared, and the part of the graph that all batches share starts from its last messages (U1). A start per datum for the replicas is the row U7.
- **A loader.** An `MLUtils.DataLoader((data = X, …); batchsize, shuffle = true)` gives such `NamedTuple`s and shuffles anew in each epoch; no extension is needed.
- **A smaller batch**, as the last of an epoch, runs on `first_replicas(g, b)`: the same graph with $b$ replicas and the weight $N/b$, so that each batch is an unbiased estimate of
  the whole data's gradient. The alternative was a mask within the plate's capacity. It needs a weight per replica in every energy, gradient and EM path and computes messages that count for nothing. It would keep the compiled code; but the size of a plate is
  not part of any type, so the smaller graph uses the same code: its second step compiled nothing, and the first compiled 4 ms (plate of 100) to 40 ms (plate of 3) of small methods in a scratch run. For a compiler that fixes array sizes (Reactant) the mask would be the right choice.
  A plate with learned parameters per replica is refused with a smaller batch.
- **The data are iterated again** when they end, so a loader that shuffles at each start gives new batches in each epoch. An iterator that can be
  read only once is refused when it runs out.
- **Stopping.** `tol` bounds the change of the parameters and of the rule's state in one step. The parameters alone would stop
  Momentum at a turning point, where the velocity passes through zero. A small step is not a small distance: a factor-analysis fit whose noise variance
  tends to zero (a Heywood case) still moved after 4000 steps in a scratch run.
- **Nesterov** evaluates the gradient at the look-ahead parameters with the beliefs of the current ones, as `parameter_step` does.
  The two agree at rest.

## `check_rule`

Condition (O): $(s,\theta)$ is a fixed point of the rule exactly when the gradient is zero. Two tests at one $\theta$:

1. from $s=0$, zero gradients leave $\theta$ and the parameters handed down unchanged. Weight decay inside the rule fails: its rest point minimises
   $F+\tfrac\lambda2\lVert\theta\rVert^2$. The same penalty as a prior factor passes and shows in the free energy;
2. with $\theta$ held and a constant nonzero gradient, the state may settle but the step may not vanish in any coordinate. A rule with a dead
   zone fails, and one whose state learns to cancel the gradient.

These are necessary conditions tried at two gradients, not a proof, and say nothing about convergence. AlgebraicFactors' `Retracted` works on matrices of a manifold, where only
the tangential part of the gradient counts: `check = false`.

## A start for every point (U7)

By default the messages of the replicas are cleared before each batch, since they belong to other points. With `remember = :id` each point's messages are kept
under its number and given to the replica that holds the point next, one epoch later. The parameters have moved since, so it is a start and not a result: with enough sweeps
the training is the same as without, when the messages converge to one fixed point. Where there are several, the start can decide which.

`bench/remembered_starts.jl`, 2026-12-25: factor analysis with two tied latent variables, a loop in each of 20 replicas, 200 points, 30 epochs. *Trained to* is the free energy per point at converged messages on
all the data (it starts at 11.86). One run on a shared machine, so the times are rough.

| sweeps per step | from nothing: trained to | ms per step, batched / one by one | from the point's own: trained to | ms per step, batched / one by one |
|---|---|---|---|---|
| 1 | 7.458 | 1.1 / 2.5 | 5.009 | 4.9 / 5.8 |
| 2 | 4.917 | 1.2 / 8.2 | 4.868 | 5.2 / 6.1 |
| 5 | 4.976 | 1.4 / 8.0 | 4.868 | 6.4 / 7.8 |
| 20 | 4.868 | 2.2 / 17.4 | 4.868 | 11.8 / 17.9 |

- **It saves sweeps**: 2 remembered sweeps train as well as 20 from nothing.
- **It saves time only where a sweep is expensive**: message by message it is about 3 times faster here. With sweeps batched over the plate it is *slower*: replicas that start alike share one precision matrix in all
  their messages, those from different batches do not, and each sweep then works per replica. There, use more sweeps from nothing.
- With a weaker tie (noise 1 instead of 0.1) one remembered sweep is worth two from nothing, and 5 sweeps give the same result with both.

Not measured: mean field, mixtures, device arrays. The messages are kept as they are, so the memory grows with the number of points.
