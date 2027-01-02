#design #engineering

> The bar every package of the repository is held to, written down (Q1). The bar has five criteria:
> types usable for dispatch, independence from the AD backend, independence from the array type,
> parallel execution, and profiling with benchmarks kept in CI. The note says which of them applies to
> which layer, how a kernel is written so that it meets all five, when we use an ecosystem package and
> when our own code, which check enforces each criterion and in which CI job, and how an exception is
> recorded. The reference is the SciML and JuliaHub packages (LinearSolve.jl, NonlinearSolve.jl,
> Krylov.jl, DifferentiationInterface.jl). Status: written 2026-11-24 from the request of that day.
> **Accepted by the maintainer on 2026-11-24**; the thresholds marked *to calibrate* are guesses until
> Q13 has measured the noise.

> Sources: original to this vault (design); [[Backlog Q Quality and Engineering]] (the baseline of
> 2026-11-24, `tools/type_audit.jl`); [[Shared Solver Layer]] "Why not Krylov.jl"; [[Parallelism and Compilation]]
> §2, §4, §8; [[The Type Discipline of a Factor Graph]]; code:
> `lib/ImplicitSolvers.jl/src/linsolve.jl`, `lib/MyceliumLearning.jl/src/gradient.jl`,
> `.github/workflows/CI.yml`, `Slow.yml`, `Weekly.yml`, `Examples.yml`, `tools/type_audit.jl`,
> `bench/structure_compile.jl`, `bench/krylov_allocations.jl`

> Theory (CT-ML wiki): —

## The five criteria

| | criterion | met when |
|---|---|---|
| C1 | **types for dispatch** | every field of a struct on a compute path has a concrete type or a type parameter; algorithm choices are types, not symbols; inner functions are type-stable for concrete inputs (JET finds no runtime dispatch in them) |
| C2 | **AD backend** | every differentiable entry point takes an `ADTypes` backend and is tested against finite differences with Zygote, ForwardDiff, Enzyme and Mooncake (Reactant where it applies); an implicit solve is differentiated by a rule, never through its iterations |
| C3 | **array type** | element type and array type come from the inputs; no scalar indexing on a compute path; tests in `Float32`, `Float64`, `BigFloat`, `ForwardDiff.Dual` and on JLArrays with `allowscalar(false)` |
| C4 | **parallel** | independent work runs on threads with a fixed reduction order (results independent of the thread count, bitwise or within a stated tolerance); every mutable shared state names what guards it and has a test from several tasks |
| C5 | **measured** | each workload of paths A, B and C is in a BenchmarkTools `SUITE` compared on every pull request (time, allocations, first-call latency); each kernel's allocations after warm-up are tested; each path has a profile script |

## Layers: what applies where

The criteria cost work, and not every layer needs all of them. The split follows the one
[[Parallelism and Compilation]] §5 argues for: structure is built dynamically, then a typed program runs
on it.

| layer | examples | C1 | C2 | C3 | C4 | C5 |
|---|---|---|---|---|---|---|
| **kernels** | factor messages and energies, M-steps, plate block kernels, `linsolve`, `solve_root`, `solve_columns`, message updates | all | all | all | thread-safe (no shared mutable state) | allocation budget, in the `SUITE` |
| **drivers** | `infer!`, the schedules, `free_energy`, `free_energy_gradient`, the graph adjoint, EM | after the function barrier | all | all | the parallel loops live here (Q10) | in the `SUITE`, profiled |
| **construction and editing** | `FactorGraph` building, structure edits, structure search moves | may be dynamic | — | the data it stores keep their array type (Adapt) | guarded if shared | first-call latency only |
| **examples, benchmarks, tutorials** | `examples/`, `bench/`, `docs/literate/` | — | — | — | — | honour `LENTICULUM_SMOKE` |

**The function barrier.** A driver may read a dynamic structure (a `Vector{Any}` cache keyed at run
time, a dictionary of plates) but hands a kernel concrete types: the dynamic lookup happens once per
call of the kernel, not inside it, and its cost is measured and written in the source note. Today
Mycelium's message store and plates are dynamic *inside* the sweep (30 abstract fields, the baseline);
that was the gap Q2 measured. The store stays erased (an edge's message changes type during a run), with
its barrier at the factor's kernel and its cost measured in `lib/Mycelium.jl/src/blocks.md` ("The erased
message store": 9 % of a sweep's bytes, about 3 % of its time in dispatch); Q22 removed those boxes (the sweep's
bytes fell 13.8 %, "Beliefs without their `Message`"),
and I2 measured typed execution plans, the form the barrier could take beyond that, and did not adopt them (`lib/Mycelium.jl/src/passing.md`).

**Off-path packages.** ImplicitLayers, AdversarialFactors and AlgebraicFactors (not yet reviewed, tested
weekly) are held to C1–C3 for code they share with the core and to nothing more until they are
reviewed. A core change must not lower what they already meet (ImplicitLayers tests all four AD
backends today).

## How a kernel is written

The conflict to decide: parts of Mycelium are written functional "for Zygote"
(`lib/Mycelium.jl/src/free_energy.jl`), and in-place kernels with workspaces are what C5's allocation
budgets and Q11's caches need. Zygote cannot differentiate mutation.

**Decision: SciML's split by size, with the adjoint by rule wherever a kernel mutates.**

1. **Small, fixed dimension** (a Gaussian message on a variable of dimension ≤ ~16, a scalar factor's
   energy): out-of-place, pure, allocation-light (tuples or small arrays; StaticArrays where it is
   measured to pay, none is a dependency today). Every AD backend traces these directly; no rule.
2. **Large or batched** (the plate block kernels, Krylov and Newton solves, a sweep's message buffers,
   EM statistics over data): an in-place primal `f!(out, ws, inputs…)` on a workspace from a cache
   (Q11), with an out-of-place wrapper for callers that do not hold a cache. The adjoint is a rule on the
   wrapper: a ChainRulesCore `rrule` (Zygote, and Mooncake through `@from_rrule`), an `EnzymeRules` rule
   where Enzyme would otherwise differentiate through the mutation badly, ForwardDiff on the dual element
   type through the same in-place code (C3 makes that work). LinearSolve and NonlinearSolve are the model.
3. **Implicit solves** (a fixed point, a linear system, a root) are always differentiated by the
   implicit-function theorem, by a rule, never by unrolling the iterations (Q6). The tangent correction
   of ImplicitSolvers (P38) is the forward-mode form of that rule.
4. **The transition.** Existing functional code stays until a row touches it (Q11, Q12, Q6); new large or
   batched kernels are written in the form of item 2. A functional kernel converted to in-place keeps its
   old form as the oracle of its tests until the conversion is reviewed.

**Algorithm choice by type.** An option that selects an algorithm is an algorithm object, not a
symbol: `linsolve(A, b, GMRES())`, not `linear_solver = :gmres`. Symbols already public
(`linear_solver = :dense` in `free_energy_gradient`, `KrylovSolve(method = :auto)`) stay as aliases that
construct the object, with a deprecation when a breaking release comes. Keyword defaults never pin
`Float64`: tolerances follow D2 of [[Shared Solver Layer]] (scaled by the problem's element type).

**AD backend as an argument.** Public functions take `ad::AbstractADType` (from ADTypes), never a package
name or a symbol; `ad = nothing` keeps meaning "reference differences" where it does today
(`free_energy_gradient`). Gradients are computed through DifferentiationInterface, so a new backend needs
no code of ours unless it needs a rule.

## Dependencies: ours or the ecosystem's

The lesson of P40: P14 replaced Krylov.jl by an in-house GMRES for consolidation alone, and no reason or
measurement was recorded; the in-house solver turned out to allocate where Krylov.jl's workspace does not.

1. **Default: use the SciML or JuliaHub package** where it meets the five criteria for our use
   (Krylov.jl, LinearSolve.jl, NonlinearSolve.jl, DifferentiationInterface.jl, ADTypes, Adapt.jl,
   OhMyThreads.jl, BenchmarkTools.jl, JET.jl, AllocCheck.jl, PrecompileTools.jl).
2. **Our own code needs a recorded reason and a measurement**, in the source note (`x.md`) under a heading
   "Why not <package>": what the package lacks for our use (a criterion it fails, a contract we need: D2's
   tolerance, the true residual, duals), and a comparison on our oracle tests (results, time,
   allocations, backends, devices). Q17 audits the existing reimplementations against this rule.
3. **An optional backend** goes in as a weak dependency and an extension, behind our contract (P41's
   `KrylovJL` is the model): our tolerance rule and report on top, the package's solver underneath, and
   both run on the same tests.
4. **A hard dependency** of a core package (LenticulumCore, Mycelium, MyceliumLearning, Lenticulum,
   ImplicitSolvers) needs the maintainer's approval, a `[compat]` entry, and a load-time measurement
   (`@time using`) recorded with the commit. AD packages stay weak dependencies everywhere (as today).

## Enforcement

Each criterion is checked by a test or a CI job. Rows marked *to add* name the backlog row that adds
them; until then the criterion is the standard but not a gate.

| criterion | check | where it runs | state |
|---|---|---|---|
| C1 | `tools/type_audit.jl --check` lists only the exceptions of `tools/type_audit_exceptions.toml`, each with its reason | CI, per package (`CI.yml`) | exists (Q2, 2026-11-28) |
| C1 | ExplicitImports (no implicit or stale imports, names through their owners, only public names from outside the repository; `test/explicit_imports.jl`) | every suite, beside Aqua | exists (Q3a, 2026-11-29; [[LP-104 Findings of the review of Q3a|LP-104]]) |
| C1 | JET `@test_opt` on entry points and kernels with concrete types, `@test_call` on the dynamic ones | every suite (`test/jet.jl`) | exists in the six core packages (T3, Q3b, 2026-11-29; [[LP-105 Findings of the review of Q3b|LP-105]]); budgets with causes, defects behind them Q23–Q25 |
| C1 | Aqua (ambiguities, unbound parameters, piracy, stale deps, compat) | every suite, `test/aqua.jl` | exists |
| C2 | backend matrix against finite differences (plain DifferentiationInterface checks; DifferentiationInterfaceTest dropped, it caps JLArrays at 0.3, Q21) | `test/ad_matrix.jl` in ImplicitSolvers, LenticulumCore, Mycelium, MyceliumLearning, Lenticulum (slow rows in `Slow.yml`); ImplicitLayers and VariationalDiffusion test all four backends in their own files | exists (Q5, 2026-11; [[LP-089 Findings of the review of Q5|LP-089]]): every failing backend is a `@test_broken` with its exception; AdversarialFactors and AlgebraicFactors have no backend matrix (single-backend tests only) |
| C2 | no differentiation through solver loops (operator calls counted) | every suite | to add (Q6, open) |
| C3 | element-type tests (`Float32`, `BigFloat`, `Dual`) per factor type, found by reflection (`lib/LenticulumCore.jl/test/support/eltype_matrix.jl`) | `test/eltypes.jl` in LenticulumCore, Lenticulum, AlgebraicFactors (BigFloat rows in Lenticulum's slow tier) | exists (Q4, 2026-11; [[LP-091 Findings of the review of Q4|LP-091]]); the other message paths Q19 |
| C3 | JLArrays 0.5 with `allowscalar(false)`, refusing host arrays in kernels (`test/support/strict_jlarrays.jl`, Q21) | `CI.yml` `device` (ImplicitSolvers, Mycelium, MyceliumLearning, whose suites skip them); LenticulumCore, Lenticulum, AlgebraicFactors, ImplicitLayers in their suites (`test/device_arrays.jl`, `device_graphs.jl`; `lib/LenticulumCore.jl/test/support/device_matrix.jl`) | exists, factors included (Q7, 2026-11; [[LP-092 Findings of the reviews of Q7|LP-092]]) |
| C3 | hardware GPU | locally only, `julia --project=gpu gpu/runtests.jl` on CUDA (Daniel, 2026-11-25: no GPU tests on GitHub; 2026-12-29: on his own computer, `gpu/check.sh`, by a weekly timer, with the result shown on the commit) | exists as a local gate (Q8, 2026-11); not in CI |
| C4 | thread-safety tests from several tasks, compared bit for bit with a sequential run (`test/thread_safety.jl`; helper `lib/LenticulumCore.jl/test/support/thread_safety.jl`); the threaded flooding sweep equal to the serial one (`lib/Mycelium.jl/test/parallel_flooding.jl`) | Mycelium, MyceliumLearning, Lenticulum, VariationalDiffusion, ImplicitLayers suites, with `JULIA_NUM_THREADS: auto` in `CI.yml` and `Slow.yml` | exists (Q9, 2026-12-01, [[Thread Safety]]; Q10a, 2026-12-02); the other parallel kernels with Q10. Results are compared serial against threaded in one process, not across thread counts |
| C5 | `benchmark/benchmarks.jl` per package compared with `dev` and `master` | `.github/workflows/Benchmarks.yml`, every pull request to `dev` or `master`, with `benchmark/compare.jl` (BenchmarkTools, thresholds in `benchmark/thresholds.toml`; not AirspeedVelocity.jl) | exists (Q13, 2026-11; [[LP-088 Findings of the review of Q13|LP-088]]), advisory: it fails only when the head's suite fails; thresholds calibrated by Q18 |
| C5 | allocation budgets after warm-up (`@allocated` behind a function barrier; AllocCheck's static check does not apply, see below) | Lenticulum's suite (`test/allocations.jl`: the message, plate and sweep kernels), ImplicitSolvers' (`linear_caches.jl`, `root_caches.jl`: the caches, zero); the benchmark gate flags any rise in a budgeted key (`benchmark/thresholds.toml`: the cached solves, the two messages, the plate and grid sweeps, first and seventh) | exists (Q12, 2026-11-27; [[LP-100 Findings of the review of Q12|LP-100]]) |
| C5 | first-call latency: every package's `using` and the first gradient, query and `fit_em`, in fresh processes (`benchmark/latency.jl`) | Q13's job | exists (Q13); `bench/structure_compile.jl` and `jit_latency.jl` join it with Q51 (open); Lenticulum has a precompile workload (Q15, [[precompile]]) |
| C5 | every `bench/` script runs small | `Examples.yml`, weekly | exists |

**Regression thresholds** (calibrated 2026-11-24 from one A/A run on the GitHub runner, Q18:
[run 45453115987](https://github.com/MathStruct/Lenticulum.jl/actions/runs/45453115987), the per-key noise in
`benchmark/noise.toml`). The run compared one commit with itself on one runner (Julia 1.13.4, one thread):
warm-time noise $|\log(t_2/t_1)|$ median 0.024, maximum 0.071 over 31 keys; allocations identical; first-call
latency within 4 % on all 10 keys. So the thresholds stay as written: a pull request is flagged when a
benchmark's median time rises by more than 10 % and by more than three times its measured noise (3 × noise is
at most 10 % for 24 keys and at most 0.21 for the other 7), when allocations of a kernel with a budget rise at all (other kernels:
by more than 10 %), or when first-call latency rises by more than 20 % (five times the largest A/A difference). A
flag asks for a reason in the pull request. Flags do not block the merge: whether they should (`--strict`) is the
maintainer's decision, and one A/A run on one runner is a thin basis for it (a second run on another day would
show the spread between runners).

## Allocation budgets (Q12)

Measured 2026-11-27 on Julia 1.13.1 and 1.12.7 (equal to within 32 B), host `Float64`, after warm-up; a
budget is the measurement plus about 10 %. The reasons, with the largest allocation sites from
`Profile.Allocs` (the tests' comments have the same):

| kernel | measured | budget | reason |
|---|---|---|---|
| `solve!` on a GMRES, MINRES, `KrylovJL` or reused dense cache; the three root caches with `InPlace` | 0 | 0 | Q11's caches ([[Solver Caches]]) |
| Gaussian message (`GaussianFactor`, forward), $d = 2, 8, 16$ | 2,016 / 8,928 / 30,800 B | 2,250 / 9,850 / 34,000 B | a small out-of-place kernel (item 1 above): the message's moments, the symmetrised covariance, one Cholesky factor; grows as $d^2$ |
| hard-constraint message, $d = 2, 8$ | 37,936 / 143,080 B | 41,750 / 157,500 B | the extended Gaussian's split into proper and flat parts by a host eigendecomposition (`_host_value_eigen`, `_psd_split`; 14 kB of the 38 kB at $d = 2$) |
| factor-analysis plate sweep (the block kernels), $N = 24, 96, 384$ | 18,224 / 26,776 / 60,024 B | 16 kB + 128 B per replica | blocks are values rebuilt each sweep; the per-edge path of the same plate costs 259 kB at $N = 24$ and 1.03 MB at $N = 96$, so losing the block path fails the budget |
| one flooding sweep, $10 \times 10$ Gaussian grid (460 edges) | 2,779,368 B (6.0 kB per edge; 6.2 at $20 \times 20$); 3,224,808 B before Q22 | 3,060,000 B, and per edge at $20 \times 20$ within 10 % of $10 \times 10$ | beliefs are immutable values in a `Vector{Any}`, no longer each inside a `Message` (Q22; `blocks.md`); the constraint factor's `_spectral` split was 20 % of it before Q22, then the cavities, `combine` and the convergence distance |

A sweep's bytes settle only from the fifth sweep on one store: the first ones take other paths while the
messages become informative, and a path met for the first time compiles: the third sweep on the first
$5 \times 5$ grid allocates 92 MB, on a second grid of the same size 774 kB; the first sweep on the 24-replica
plate 377 MB, on a 96-replica plate made after it 29 kB. The budget is the seventh sweep. AllocCheck's `check_allocs` reports 22, 26 and 4 possible allocation sites on the GMRES,
MINRES and dense caches, which allocate 0 bytes at run time (broadcast unaliasing copies, among others),
with or without `ignore_throw`; it is not used. Measurement scripts outside the repository:
`~/.cache/lenticulum/q12/` (this section is the record).

## Exceptions

An exception to a criterion is allowed with a reason, recorded in two places, as Aqua's are today:

- in the check's own file (`test/aqua.jl`, the JET and AD-matrix test files with a `@test_broken` with
  the reason in a comment, the type audit's exception list), so the check stays green and the exception
  is visible;
- in the source note beside the code, with the measured cost where one exists (a function barrier's
  dynamic dispatch, a backend that cannot differentiate a kernel).

An exception without a reason is a defect. A known limit is a `@test_broken`, not only a sentence in a
note (`AGENTS.md`).

## What this does not decide

- **Which Krylov backend is the default** (P40). This note only says how the decision is made
  (Dependencies, item 2).
- **How the graph is compiled ahead of time** (Q16, Sophia). C1–C3 make it possible; Q15 measured first ([[precompile]]).
- **Whether a flag blocks a merge** (Q18 calibrated the thresholds; blocking is the maintainer's decision).
- **The minimum Julia version** stays 1.12 (`Weekly.yml`, `oldest`).

## Open questions

- Is the size split of "How a kernel is written" at the right place? Below which dimension an
  out-of-place kernel is faster than an in-place one with a workspace is not measured here; Q14's
  profiles will show it per kernel; Q12's budgets (above) give the bytes, not the times.
- `CI.yml` and `Slow.yml` run with `JULIA_NUM_THREADS: auto` since Q9; what that did to their timings is not measured.
- Since Q50 (2026-12-22) Lenticulum's tiers run in shards (`lib/Lenticulum.jl/test/shards.jl`) and the jobs share one depot; what that did to the times on GitHub is not measured yet.
- Mooncake and Enzyme on the inference core: Q5 measured them (`lib/Mycelium.jl/test/ad_matrix.jl`, the
  table in `lib/Mycelium.jl/src/free_energy.md`, 2026-11-24). `free_energy` passes on Mooncake and is
  broken on Enzyme; `infer!` is broken on both. Whether Q6's native rules close these rows is open.
