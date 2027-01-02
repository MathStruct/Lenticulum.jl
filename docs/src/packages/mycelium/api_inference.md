# [Mycelium API: schedules and inference](@id mycelium-api-inference)

```@meta
CurrentModule = Mycelium
```

Schedules, the execution of a schedule (`step!`, `sweep!`, `propagate!`, `infer!`), the hooks of
the message rules (expectation propagation, mixture reduction, mean field), cluster nodes and structure edits. The rule types
themselves are with the graph on the [Mycelium API](@ref mycelium-api) page.

The verbs `init`, `solve`, `solve!` and `step!` are [CommonSolve.jl](https://github.com/SciML/CommonSolve.jl)'s;
only `step!` is exported, so call the others as `using CommonSolve: init, solve!`: `init(InferenceProblem(g, ps, st), sched; kw...)` builds the cache (a fresh
`MessageStore` and the keywords), `solve!(cache)` runs `propagate!` on the cache's store,
`marginals(cache)` reads every variable's marginal, `reinit!(cache; ps, st, reset)` replaces the
data for another run, and `solve(InferenceProblem(g, ps, st), sched; kw...)` is `infer!`.

## Schedules

```@autodocs
Modules = [Mycelium]
Pages = ["schedules.jl", "anderson.jl"]
```

## Chains in logarithmic depth

```@autodocs
Modules = [Mycelium]
Pages = ["chain.jl", "kalman.jl", "trajectory.jl"]
```

## Many graphs of one structure, and the spectrum of a sweep

```@autodocs
Modules = [Mycelium]
Pages = ["graph_batch.jl", "spectrum.jl"]
```

## Grouped messages on a device

```@autodocs
Modules = [Mycelium]
Pages = ["grouped.jl"]
```

## Running inference

```@autodocs
Modules = [Mycelium]
Pages = ["passing.jl"]
```

## Cluster nodes

```@autodocs
Modules = [Mycelium]
Pages = ["cluster.jl", "cluster_batch.jl", "overlay.jl"]
```

## Structure edits

```@autodocs
Modules = [Mycelium]
Pages = ["edits.jl"]
```

## What messages mean when models are composed

Frozen models declare what their messages mean, and `check_composition` compares the declarations before a graph is
run (feature I56).

```@autodocs
Modules = [Mycelium]
Pages = ["provenance.jl"]
```

## Inference under a budget

Which methods answer a query, at what cost and with what bound on the error, and a choice among them under a budget. With
`certified = true` the answer has a proved error bound, or it is an explicit refusal (feature I55).

```@autodocs
Modules = [Mycelium]
Pages = ["budgeted.jl"]
```
