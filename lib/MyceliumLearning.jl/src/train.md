#implementation

> `train!` runs inference sweeps and parameter steps in turn, on one data set or over minibatches; `check_rule` tests that an
> update rule rests exactly where the gradient is zero.

> Sources: [[The Regulariser and the Loss]] §3 (condition (O)); code: `train.jl`, `parameter_step` in `gradient.jl`; tests: Lenticulum `test/train.jl`

## The loop

A step is `sweeps` sweeps at the current parameters, then one `parameter_step`. The parameters never change inside an
inference (Mycelium's [[factors]], §5). `free_energies[t]` belongs to the parameters before update `t`.

- **Batches** are `NamedTuple`s for `with_data`, so the graph, its schedule and its compiled code serve all of them. The store is cleared for each
  batch: on a tree the sweeps overwrite it anyway, and on a loopy graph the messages of other data would be an arbitrary start. Shared variables
  cannot keep their messages from batch to batch this way; that belongs to U1.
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
