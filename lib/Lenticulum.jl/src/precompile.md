#implementation

> A workload that runs two small graphs while Lenticulum is precompiled, so that the first inference, free energy, gradient and EM fit of a session find their code compiled (Q15).

> Sources: code: `precompile.jl` (submodule `Workload`); test: `test/precompile_workload.jl`; measurements: `bench/first_call.jl`; [PrecompileTools](https://github.com/JuliaLang/PrecompileTools.jl)

## What it runs

`Workload.first_gradient(nothing)` builds a chain of two steps with Gaussian transitions and observations, data, a prior and a linear constraint. It runs a tree sweep and a flooding schedule, reads a marginal and the free energy, and takes the
free-energy gradient without an AD package. `fit_em` then does two iterations on a plate of four rows with two regimes. Nothing is random. The rank memo that the workload fills is emptied at its end, so that only compiled code is kept.

## What it saves

Seconds in a fresh process, Julia 1.13.4, 4 cores in a cloud container, one run each (2026-12-24). The graphs of the script are other ones than those of the workload.

| | without | with |
|---|---|---|
| `using Lenticulum` | 0.15 | 0.74 |
| first pass, gradient without AD | 13.5 | 1.1 |
| first pass, ForwardDiff | 18.2 | 9.4 |
| first pass, Zygote | 29.5 | 21.7 |
| first `fit_em`, building the plate included | 28.0 | 0.4 |
| a second graph of another structure | 0.4 | 0.4 |
| precompiling Lenticulum alone | 1.8 | about 60 |
| size of its cache, MB | 2 | 70 |

A pass is: build, tree sweep, marginal, free energy, gradient, flooding.

- **Most of the cost comes once per process.** Without the workload a new structure takes 0.4 s after a first pass of 13.5 s, 97 % less. The script's own functions are compiled by then too, so this is an upper bound for the share of the library's generic code. On these paths there is little left for a compiled graph (Q16) to save on the first
  call. `bench/structure_compile.md` measures another path, Zygote through `infer!` on longer chains, where the first call does grow with the graph; it was not measured again.
- **The chain and the EM fit each cost about 30 s of precompilation** and 0.3 s of `using`. A second chain with `ExactCoupling` saved nothing measurable and was dropped.

## With an AD package

Loading ForwardDiff or Zygote brings code that this workload has not seen, and part of what it cached has to be compiled again. An extension of Lenticulum cannot help: while an extension is precompiled, Julia loads only extensions of the same parent
package, so the AD methods in LenticulumCore's extensions are missing, and the workload fails there (tried). A package of the user can do it:

```julia
module Startup
using DifferentiationInterface, Lenticulum, PrecompileTools, Zygote
@compile_workload Lenticulum.Workload.first_gradient(AutoZygote())
end
```

With `using Startup` the first pass takes 1.2 s with Zygote and 1.1 s with ForwardDiff. That package had both backends, was precompiled in 1 min 45 s, and loads in 1.6 s, the AD packages included. Better still is a workload with the user's own graph.

## Switching it off

Every change in Lenticulum or a package below it runs the workload again. While developing, put this into `LocalPreferences.toml` beside the active project, which must have Lenticulum among its dependencies:

```toml
[Lenticulum]
precompile_workload = false
```

If the workload throws, `using Lenticulum` fails. So it holds only calls that the test suite covers.
