#implementation

> `gradient_semantics` (L5) says which derivative `free_energy_gradient` returns for given arguments: the envelope gradient at fixed beliefs, the derivative of a finite replay, or that of the
> converged fixed point. `train!` returns it as `gradient`, for the first step, at the parameters where that step takes its gradient.

> Sources: original to this repository; the derivatives are those of [[gradient]], [[gradient_couplings]] and [[graph_adjoint]] (LP-020, LP-021). code: `gradient_semantics.jl`; tests:
> `lib/MyceliumLearning.jl/test/gradient_semantics.jl`, `lib/Lenticulum.jl/test/lp021.jl`, `lib/Lenticulum.jl/test/train.jl`

## The rule

An edge is *live* if its message can depend on the parameters, and *cut* if its coupling is diagonal or it is detached.

| arguments | graph | `kind` | `beliefs` |
|---|---|---|---|
| any but `adjoint = :implicit` | all couplings diagonal | `:envelope` | `:store` (a `schedule` is not used) |
| no `schedule` | exact or pathwise couplings, no straight-through factor | `:envelope` | `:store` |
| `schedule` | some live edge not cut | `:replay` | `:replayed`; `partial` if another live edge is cut |
| `schedule` | not all couplings diagonal, every live edge cut | `:envelope` | `:replayed` |
| `adjoint = :implicit` | live edges, none cut | `:implicit` | `:converged` |
| `adjoint = :implicit` | some or all live edges cut | `:envelope` | `:converged` |

The table is read from the top, so with all couplings diagonal nothing below the first row applies. Beyond it, a score coupling makes a replay, marked `estimate`. A straight-through factor needs a `schedule` or the implicit adjoint. Either takes its surrogate
derivative and is marked `surrogate`, unless one of the factor's edges is cut or carries no parameter: the derivative does not pass it then (LP-124, 74).

The three agree at a fixed point where every factor has a `factor_belief`. They differ away from it, and a factor without `factor_belief` that is held at its messages gives an envelope term that is not the
free energy's derivative even there; `held` names those.

The coupled drivers hold factors as well: a replay, and an implicit adjoint without mixed cuts, each learnable factor whose edges are all cut; an implicit adjoint with mixed cuts, any factor as at the store.
Whether a factor has a `factor_belief` can depend on its messages, so `held` is asked at those of the driver. That takes the driver's inference, and only if a factor can be held at all.

## Why a function and not a field of the gradient

The gradient has the structure of `ps`, and callers use it so (some 235 calls in the tests alone). A wrapper would break them all, and a report beside the gradient would have to be asked for by a keyword. The question can
be answered from the same arguments without the derivative, by the predicates the drivers branch on.

## Checks

- On a loopy Gaussian graph with an unconverged store, three candidates are computed by themselves: the envelope gradient at the store, central differences of the replay, central differences of the converged free energy.
  They differ, and `free_energy_gradient` equals the named one and no other.
- On the graphs of LP-021: the mixed cuts, and the graph whose only uncut edge is constant.
- Straight-through factors under both adjoints; factors held by the replay and by the implicit driver, whose gradient equals the difference quotient at fixed messages; `train!` with Nesterov's look-ahead, where a factor has a
  belief at the parameters but not at the look-ahead (LP-124, 54 to 56).
- Not tested: a held factor under a rule other than belief propagation; every combination of damping, residual schedules and weights, which do not enter the rule.
- **Not checked by the function**: whether the store is at a fixed point, and everything `free_energy_gradient` refuses.
