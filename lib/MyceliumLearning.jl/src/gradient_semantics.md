#implementation

> `gradient_semantics` (L5) says which derivative `free_energy_gradient` returns for given arguments: the envelope gradient at fixed beliefs, the derivative of a finite replay, or that of the
> converged fixed point. `train!` returns it as `gradient`.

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

A score coupling or a straight-through factor makes a replay in every case, marked `estimate` or `surrogate`.

The three agree at a fixed point where every factor has a `factor_belief`. They differ away from it, and a factor without `factor_belief` that is held at its messages gives an envelope term that is not the
free energy's derivative even there; `held` names those.

## Why a function and not a field of the gradient

The gradient has the structure of `ps`, and callers use it so (some 235 calls in the tests alone). A wrapper would break them all, and a report beside the gradient would have to be asked for by a keyword. The question can
be answered from the same arguments without the derivative, by the predicates the drivers branch on.

## Checks

- On a loopy Gaussian graph with an unconverged store, three candidates are computed by themselves: the envelope gradient at the store, central differences of the replay, central differences of the converged free energy.
  They differ, and `free_energy_gradient` equals the named one and no other.
- On the graphs of LP-021: the mixed cuts, and the graph whose only uncut edge is constant.
- Not tested: every combination of damping, residual schedules and weights, which do not enter the rule.
- **Not checked by the function**: whether the store is at a fixed point, and everything `free_energy_gradient` refuses.
