#overview

> What the cloud session "Lenticulum 1" does next, what it finished, and what it asks. The session keeps this note itself. The rules
> are in `AGENTS.md`, "The cloud sessions". Its field: the library: learning, inference, structure search and first-call latency.

> Sources: original to this repository; [[Feature Backlog]], [[Status]], `AGENTS.md`

**Sections of the backlog:** [[Backlog L Learning]], [[Backlog I Inference and Graph Execution]], [[Backlog S Structure Search and Editing]], [[Backlog U Utility Factors and Data]], [[Backlog Q Quality and Engineering]]; the rows for a GPU (I32, I33, Q26) are the orchestrator's.

## Next, in this order

1. **I47**: two quadratic centres through the curvature threshold.
2. **L31**, then **L32**: parameterisations of Gaussian precisions, and splitting a quadratic branch.
3. **L19**: `deq_hvp` without the full Hessian.
4. **L20**, then **U6**: minibatch scaling, and data at call time.
5. **S6**: structure scores beyond BIC. The Bethe score can prefer a wrong graph for every large amount of data ([[RQ-004 Is the Bethe Criterion Consistent for Structure Learning]]), so compare with the exact score on small graphs.
6. **L3**, **L7**, **L8**, **S3**, **S4**, **S5**, **I14**, **I36**: medium priority, in any order.

A row that turns out to be too large is split: do the first part, and write the rest as a row of its own.

## Done, not yet moved to the done note

- **Q15**, first part (2026-12-24, not reviewed): a precompile workload in Lenticulum ([[precompile]]). The first inference, free energy and gradient of a session take 1.1 s instead of 13.5 s, the first `fit_em` 0.4 s instead of 28 s. Price: `using Lenticulum` 0.74 s instead of 0.15 s, and about 60 s of precompilation after every
  change (can be switched off). With ForwardDiff or Zygote it saves 8 to 9 s of 18 and 30 s; a small startup package of the user brings both to about 1.2 s. A new graph structure costs 0.4 s in any case. New dependency: PrecompileTools. Rest: Q51. For a reviewer: is the slower `using` worth it?
  Checks: `bench/first_call.jl` in all four modes and in `bench/smoke.jl`, the new test alone, check_notes, the vault build. Pending: the package suites; not to be merged before they pass.
- **L27** (2026-12-24, not reviewed): readouts of least-squares graphs under added states and sensors (`bench/latent_edits.jl`, runs the library's `readout`), results in [[Composition Experiments]] §13. Appended factors keep a determined readout determined and never raise its gain to the data (short proof in
  [[RQ-021 Observable Stability with Latent Variables|RQ-021]], 2889 random edits); removing a row can do both. For a reviewer: that proposition. Checks: the script in full and at smoke size, check_notes, the vault build. Not run: package suites (no library code).
- **L33** (2026-12-24, not reviewed): the envelope gradient skips parameter keys without active coordinates (`_envelope_gradient`, `lib/MyceliumLearning.jl/src/gradient.jl`; [[gradient]]). Zeros are returned before the factor's belief and derivative are computed; refused backends and the check of the
  free energy stay, the LP-020 warning is no longer given for a frozen factor. Test: `lib/MyceliumLearning.jl/test/frozen_gradient.jl`; times in [[Composition Experiments]] §11. Checks: the suites of MyceliumLearning and ImplicitLayers with their JLArrays device tests, AlgebraicFactors, Lenticulum's fast tier (three shards) and
  slow tier (four shards), the type audit of MyceliumLearning, check_notes, the vault build. Not run: CUDA, the API docs build.

## For a GPU

Nothing yet.

## Questions

None yet.
