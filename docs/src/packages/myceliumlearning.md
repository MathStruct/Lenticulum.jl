# [MyceliumLearning](@id myceliumlearning)

Learning on a `Mycelium` graph: what changes the parameters. Inference (graphs, messages,
schedules, the free energy) is in [Mycelium](@ref mycelium-api), which does not depend on this
package.

| what | functions |
|---|---|
| the gradient of the graph free energy at fixed factor beliefs (the envelope gradient) | `free_energy_gradient(store, g, ps, st)` |
| one optimiser step | [`parameter_step`](@ref) |
| the training loop, over one data set or minibatches | [`train!`](@ref), [`check_rule`](@ref) |
| differentiating through a finite schedule, score estimates | the edge couplings; [`GradientEstimate`](@ref), [`StraightThroughFactor`](@ref) |
| the implicit adjoint of a converged message fixed point | `free_energy_gradient(...; adjoint = :implicit)` |
| expectation maximisation with closed-form M-steps | [`em_step`](@ref), [`fit_em`](@ref), [`m_step`](@ref) |
| stochastic EM on minibatches, with averaged statistics | [`em_step!`](@ref), [`RunningStatistics`](@ref) |
| the problem/cache form of EM (`fit_em` as `solve(EMProblem(...), EM(...))`; the verbs are CommonSolve's: `using CommonSolve: init, solve!`) | [`EMProblem`](@ref), [`EM`](@ref), [`EMCache`](@ref) |
| scores for comparing structures: the parameters integrated out by Laplace's method, and predictions of held-out data | [`laplace_evidence`](@ref), [`predictive_free_energy`](@ref) |
| the gradient averaged over samples (Monte Carlo EM) | [`sample_gradient`](@ref) |
| a loss for one learned energy that is no normalised density of its data | [`energy_discrepancy`](@ref), [`perturbed_points`](@ref) |
| the constant an energy lacks, against a reference of known density | [`energy_level`](@ref) |

At a fixed point of message passing on a tree whose messages are exact, the envelope gradient is
the gradient of ``-\log p`` of the data; the condition is in the vault's *Bethe Free Energy*.

## The gradient and the optimiser step

```@autodocs
Modules = [MyceliumLearning]
Pages = ["src/gradient.jl", "src/train.jl"]
```

## [Gradient couplings](@id mycelium-api-couplings)

```@autodocs
Modules = [MyceliumLearning]
Pages = ["src/gradient_couplings.jl", "src/graph_adjoint.jl", "src/gradient_semantics.jl"]
```

## Expectation maximisation

`fit_em` is the wrapper of the problem/cache form: `fit_em(g, ps, st; kw...)` is
`solve(EMProblem(g, ps, st), EM(schedule; sweeps, accelerate, mstep); iters, tol, store)`, with
`step!` running one EM iteration of the cache.

```@autodocs
Modules = [MyceliumLearning]
Pages = ["src/em.jl", "src/collapsed_em.jl"]
```

## Structure scores

```@autodocs
Modules = [MyceliumLearning]
Pages = ["src/structure_scores.jl"]
```

## Hypergradients

```@autodocs
Modules = [MyceliumLearning]
Pages = ["src/hypergradient.jl"]
```

## Structure search and edges

```@autodocs
Modules = [MyceliumLearning]
Pages = ["src/structure_search.jl", "src/edge_gates.jl", "src/edge_diagnostics.jl"]
```

## Energies: a loss, and the constant

```@autodocs
Modules = [MyceliumLearning]
Pages = ["src/energy_discrepancy.jl", "src/energy_level.jl"]
```

## Sample gradients

```@autodocs
Modules = [MyceliumLearning]
Pages = ["src/sample_gradient.jl", "src/MyceliumLearning.jl"]
```
