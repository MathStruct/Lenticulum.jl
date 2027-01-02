# Engineering reference

## The repository

The library is built around three paths, and work on them comes first: **A** Gaussian factor
graphs (exact inference, state estimation), **B** relation learners (a diffusion model queried in
any direction), **C** structure and regimes (switching factors, EM, structure search).
`vault/Project/Refactor 2026-11.md` says what is in the core, what is verified, and what is
off the three paths.

| where | what |
|---|---|
| `lib/ImplicitSolvers.jl/` | shared numerical solvers: tolerance, linear systems, roots, implicit adjoints and reference differences |
| `lib/LenticulumCore.jl/` | what a factor is: channels, polarities, energies, the belief types |
| `lib/Mycelium.jl/` | inference: graphs, messages, schedules, plates, cluster nodes, the free energy |
| `lib/MyceliumLearning.jl/` | learning: free-energy gradients, couplings, the graph adjoint, EM, the optimiser step |
| `lib/Lenticulum.jl/` | the factors: linear-Gaussian, nonlinear, constraint, switching, regime, likelihood; M-steps; `examples/` |
| `lib/VariationalDiffusion.jl/` | diffusion models as implicit learners |
| `lib/ImplicitLayers.jl/`, `lib/AdversarialFactors.jl/`, `lib/AlgebraicFactors.jl/` | off the three paths: DEQs and neural ODEs, implicit generative models, toric models. Reviewed by a model in December 2026 (LP-113, LP-114), not in the way the core was (`vault/Project/Refactor 2026-11.md`). Tested by `CI.yml`, `ImplicitLayers` only when it or a package it depends on changes, and weekly |
| `vault/` | the Obsidian vault: `Foundations/`, one folder per path, `Design/`, `Project/`, `Research Questions/`, `Parked/` |
| `lib/*/src/*.md` | implementation notes, one beside each source file |
| `docs/` | the API documentation's pages in Documenter's syntax (`docs/src/`), Literate tutorials (`docs/literate/`), the shared bibliography `docs/src/refs.bib`, and the icosahedrite build of the site (`docs/site/`) |
| `bench/` | benchmarks, each recorded in a note; `julia --project=bench bench/<name>.jl` (its Manifest is not tracked: `julia --project=bench -e 'using Pkg; Pkg.instantiate()'` once). The examples of Lenticulum and VariationalDiffusion run in the same environment. `julia --project=bench bench/smoke.jl` runs every benchmark and example at small size (`LENTICULUM_SMOKE=true`; weekly in CI, `.github/workflows/Examples.yml`): a new benchmark or example must honour that switch |
| `lean/` | the vault's theorems in Lean 4 with Mathlib, optional (`vault/Design/Formal Verification in Lean.md`): `lake exe cache get`, `lake build`, then `lake env lean AxiomCheck.lean`, in that directory. No `sorry`, no axioms: an unproved ingredient is a hypothesis, and a new theorem gets a row in that note's table |
| `tools/` | `julia --project=tools tools/coverage.jl --run [lib/<Pkg>.jl …]`: line coverage of each package's own suite (summary per file, uncovered ranges, `lcov.info`, to `~/.cache/lenticulum/coverage/`); weekly in CI (`Weekly.yml`, job `coverage`) |

Each package has its own `Project.toml` and `test/`. Dependencies go one way:
`ImplicitSolvers` has no project dependencies and is intended for `ImplicitLayers`, `VariationalDiffusion` and `MyceliumLearning`.
`LenticulumCore` ← `Mycelium` ← `MyceliumLearning` ← `Lenticulum`; `VariationalDiffusion`,
`AdversarialFactors` and `AlgebraicFactors` depend on the first two, `ImplicitLayers` on the first three. `vault/Start Here.md` gives the conventions; read it before writing a note.

**Long runs and outputs.** Logs, trained models and other large outputs go to
`~/.cache/lenticulum/`, not into the repository. Do not delete other sessions' files there.

**Julia pitfalls met here.**
- On a GPU, a `Float64` constant in a Float32 computation widens it to Float64 (and cuDNN
  rejects it); cast constants to the element type of the input.
- Indexing a device array with an index vector inside AD scalar-indexes; use broadcasting.
- Device code is tested with JLArrays and `JLArrays.allowscalar(false)`. The device tests of
  Mycelium, MyceliumLearning and ImplicitLayers run only with `LENTICULUM_DEVICE_TESTS=true`;
  run them before committing device-facing changes (CI runs those of ImplicitLayers weekly only). On a machine with an NVIDIA GPU, also run
  them on CUDA: `julia --project=gpu gpu/runtests.jl [Package ...]` (instantiate `gpu/` once; its
  Manifest is not tracked). The test environments require JLArrays 0.5 (ImplicitLayers admits 0.4
  until LinearSolve allows KernelAbstractions 0.10), which refuses BLAS on a device array, and each
  runtests.jl includes `lib/LenticulumCore.jl/test/support/strict_jlarrays.jl`, which makes JLArrays
  refuse a host array in a broadcast as CUDA does. JLArrays still accepts a host vector in a
  matrix-vector product and `dot` of a device and a host vector (`gpu/jlarrays_vs_cuda.jl`). These
  run locally only; no CI job has a GPU. Do not add DifferentiationInterfaceTest to a test
  environment: it caps JLArrays at 0.3.
- Since Julia 1.12 the main thread is in the `:interactive` pool; a busy task spawned there can
  starve it (`bench/jit_latency.jl`).
- Lenticulum runs a workload while it is precompiled (about 60 s after every change in it or a package below it). To switch it off
  while developing, see `lib/Lenticulum.jl/src/precompile.md`. If a call in the workload throws, `using Lenticulum` fails.
