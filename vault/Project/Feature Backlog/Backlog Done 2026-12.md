#overview

> The rows of the [[Feature Backlog]] that are done, December 2026, newest first: each with its id,
> what was implemented, the measurement, and where the code, the note and the review are. The
> months before: [[Backlog Done 2026-11]].

> Sources: original to this repository; the notes, tests and benchmarks named in each entry.

## 2026-12-06

Q30: the Mycelium and MyceliumLearning findings of the Gemini Neon review fixed ([[LP-113 Findings of the Gemini Neon review of 2026-12-04|LP-113]], "Q30"), each with its failing test first (`lib/Mycelium.jl/test/lp113.jl`, `lib/MyceliumLearning.jl/test/lp113.jl`): ML-H1 (EP sites in the promoted type: Dual, Float32, BigFloat), ML-H2 (detached edges leave the block path; device categorical entropy), ML-H3 (`isfrozen` factors and the keys they share are not learned), ML-H4 (SQUAREM falls back to the plain step when the M-step throws a numerical error at the extrapolated point; parameters stay on their device), ML-H5 (`improper` kept), ML-H6 (`transfer` honours the new polarity), ML-H7 (Dual clamp on a categorical; NaN point blocks refused), ML-H8 (Zygote with `st = (;)`), ML-H9 (the batched cluster joint from each replica's own residual: replica 2's log p was off by 8.2 with an outlier of 1e8 in replica 1, now equal to rounding). Implemented by Codex (Q30a) and Gemini 4 Hydrogen (Q30b) in their worktrees, reviewed by a fresh Sonnet context and Codex; the limits the review left are Q37.

Q31: the Lenticulum findings of the Gemini Neon review fixed ([[LP-113 Findings of the Gemini Neon review of 2026-12-04|LP-113]], "Q31"), each with its failing test first, from the subagent's probe (`lib/Lenticulum.jl/test/lp113.jl`, fast tier, 83 assertions): LT-H2 (EP reads the tilted density's value alone, one `loglikelihood` call per node instead of 43), LT-H4 (`_split_marginal` keeps the ForwardDiff tangent when the marginal has flat directions), LT-H5 (`_normalised_logw` finite at large totals, accurate near 1), LT-H6 (`RegimeFactor` `parameterlength`), LT-H7 (`LikelihoodFactor` with partly flat and proper extended Gaussians), LT-H8 (`_check_not_flat` in `switch_statistics`, the block `factor_beliefs` and the frozen beliefs), LT-H9 (the shared plate path returns `ExtendedGaussian`s, Λ split once), LT-H10 (`_error_scales` with subnormal bounds, and powers of two now exact), LT-H11 (`cluster_form` of `GaussianPrior`/`GaussianFactor` on the device), the device zeros of `_affine_gaussian_belief`, and ML-H10 (EM statistics of a device cluster node, on the host). Reviewed by Codex and a fresh Claude Sonnet context: four findings fixed, the rest recorded in LP-113. Notes: `split.md`, `likelihood.md`, `constraint.md`, `em.md`. Not checked: CUDA (JLArrays only), ForwardDiff through the new `cluster_form`, a test of the block `factor_beliefs` flat check.

Q34: ImplicitSolvers no longer exports `reinit!` and `DenseSolve` (Daniel's decision, 2026-12-06). Mycelium exports its own `reinit!` (inference and EM caches) and VariationalDiffusion its own `DenseSolve` (a strategy of its implicit solver, not a linear solver), and a name exported by two loaded packages is usable by neither (LP-113, INF-H3, issue #43). The sibling packages already called both qualified; ImplicitSolvers' tests, the GPU runner and benchmarks, and the package page import them explicitly. Test: `lib/ImplicitSolvers.jl/test/explicit_imports.jl`, "Q34: reinit! and DenseSolve are not exported". Breaking for code that used either name unqualified after `using ImplicitSolvers`.

## 2026-12-02

Q10a (part of Q10): the flooding sweep's compute phase in parallel. `FloodingSchedule(tasks; scheduler)`
and `flooding_schedule(g; scheduler)` take an OhMyThreads scheduler (default `SerialScheduler()`); with
another one, and when every factor opts into `repeatable_messages`, the messages are computed on the
default pool against the previous sweep's messages and a read-only state snapshot, the residuals reduced
and the messages committed serially in task order; a probe that changes state or throws makes the sweep
redo the compute serially. Results bit for bit equal to serial (`lib/Mycelium.jl/test/parallel_flooding.jl`,
902 tests at 1 and 8 threads). Measured (`bench/parallel_flooding.jl`, `passing.md`): 1.86× at 4 threads on
a 100 × 100 scalar grid, 2.1× at 8 threads on a 30 × 30 grid of d = 8; the ceiling is OpenBLAS
(`bench/lapack_contention.jl`, Q28). Review: [[LP-112 Findings of the review of Q10a|LP-112]].

## 2026-12-01

Q9: thread safety, audited. [[Thread Safety]] lists the shared and the task-owned state with its guard, file and test, the contract (built graphs, factors, schedules, module memos and a `DenseIFTSystem` are shared; stores, inference and EM caches, solver workspaces, builders and random streams are owned by one task), what Q10 may rely on, and the interactive-pool pitfall. "Not safe to use from several tasks at once" in the docstrings of the task-owned types. `test/thread_safety.jl` in Mycelium, MyceliumLearning, Lenticulum, VariationalDiffusion (and `test/reactant/`) and ImplicitLayers, with the helper `lib/LenticulumCore.jl/test/support/thread_safety.jl`: `max(4, 2·nthreads)` tasks behind a barrier on cold graphs and memos, compared bit for bit with a sequential run. Two races fixed: RED-Diff's configured RNG drawn from several tasks (12 of 16 overlapped; the time and noise draws now a pair under a lock per configuration, and every direct RED-Diff call accepts a task-owned `rng`), and the Reactant extension's compilation memo (an unguarded `get!` on a global `Dict`). CI and `Slow.yml` run with `JULIA_NUM_THREADS: auto`. Codex's measurement: a 201-factor flooding sweep 0.512–0.528 ms before, 0.516–0.518 ms after. Codex implemented, Mistral reviewed; the lock had changed `REDDiff`'s `==` and `hash` (fixed): [[LP-111 Findings of the review of Q9|LP-111]]. All nine suites pass on 8 threads, Lenticulum with both tiers. Not run: the GPU, the Reactant file.
