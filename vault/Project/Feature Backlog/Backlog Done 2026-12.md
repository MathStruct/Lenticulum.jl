#overview

> The rows of the [[Feature Backlog]] that are done, December 2026, newest first: each with its id,
> what was implemented, the measurement, and where the code, the note and the review are. The
> months before: [[Backlog Done 2026-11]].

> Sources: original to this repository; the notes, tests and benchmarks named in each entry.

## 2026-12-01

Q9: thread safety, audited. [[Thread Safety]] lists the shared and the task-owned state with its guard, file and test, the contract (built graphs, factors, schedules, module memos and a `DenseIFTSystem` are shared; stores, inference and EM caches, solver workspaces, builders and random streams are owned by one task), what Q10 may rely on, and the interactive-pool pitfall. "Not safe to use from several tasks at once" in the docstrings of the task-owned types. `test/thread_safety.jl` in Mycelium, MyceliumLearning, Lenticulum, VariationalDiffusion (and `test/reactant/`) and ImplicitLayers, with the helper `lib/LenticulumCore.jl/test/support/thread_safety.jl`: `max(4, 2·nthreads)` tasks behind a barrier on cold graphs and memos, compared bit for bit with a sequential run. Two races fixed: RED-Diff's configured RNG drawn from several tasks (12 of 16 overlapped; the time and noise draws now a pair under a lock per configuration, and every direct RED-Diff call accepts a task-owned `rng`), and the Reactant extension's compilation memo (an unguarded `get!` on a global `Dict`). CI and `Slow.yml` run with `JULIA_NUM_THREADS: auto`. Codex's measurement: a 201-factor flooding sweep 0.512–0.528 ms before, 0.516–0.518 ms after. Codex implemented, Mistral reviewed; the lock had changed `REDDiff`'s `==` and `hash` (fixed): [[LP-111 Findings of the review of Q9|LP-111]]. All nine suites pass on 8 threads, Lenticulum with both tiers. Not run: the GPU, the Reactant file.
