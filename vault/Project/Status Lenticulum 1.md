#overview

> What the cloud session "Lenticulum 1" does next, what it finished, and what it asks. The session keeps this note itself. The rules
> are in `AGENTS.md`, "The cloud sessions". Its field: the library: learning, inference, structure search and first-call latency.

> Sources: original to this repository; [[Feature Backlog]], [[Status]], `AGENTS.md`

**Sections of the backlog:** [[Backlog L Learning]], [[Backlog I Inference and Graph Execution]], [[Backlog S Structure Search and Editing]], [[Backlog U Utility Factors and Data]], [[Backlog Q Quality and Engineering]]; the rows for a GPU (I32, I33, Q26) are the orchestrator's.

## Next, in this order

1. **Q15**: first-call latency (the only row of high priority).
2. **L19**: `deq_hvp` without the full Hessian.
3. **L20**, then **U6**: minibatch scaling, and data at call time.
4. **S6**: structure scores beyond BIC. The Bethe score can prefer a wrong graph for every large amount of data ([[RQ-004 Is the Bethe Criterion Consistent for Structure Learning]]), so compare with the exact score on small graphs.
5. **L3**, **L7**, **L8**, **S3**, **S4**, **S5**, **I14**, **I36**: medium priority, in any order.

A row that turns out to be too large is split: do the first part, and write the rest as a row of its own.

## Done, not yet moved to the done note

- **Second follow-up of the reviews of I47, L31 and L32** (2026-12-25, not reviewed; LP-122, the rests of 22, 26 and 27, and 31–34): `bench/switch_curvature.jl` compares branch energies in 256 bits, with a check at offsets that differ by $2^{60}$; `bench/precision_parameters.jl` keeps the last accepted point when a later trial fails; `bench/branch_splitting.jl` reports refused proposals and refits per rule;
  wording in [[Composition Experiments]] §14–§16 (a miss "in the median", generalised EM). No number in the tables changed. Checks: the three scripts in full and at smoke size, check_notes, the vault build. Not run: package suites (no library code).
- **L32** (2026-12-24, not reviewed): splitting and merging quadratic branches under a table budget (`bench/branch_splitting.jl`, standard libraries only), results in [[Composition Experiments]] §16. With a margin of two standard errors the splits find the true forks with almost no false ones. For a reviewer: the exact EM and the held-out comparison. Checks: the script in full and at smoke size, check_notes, the vault build.
  Not run: package suites (no library code).
- **Follow-up of the reviews of I47 and L31** (2026-12-24; LP-122, 21–24 and 26–30): the certificate scales its input, so that its bound cannot underflow, and takes a common offset out of the energies, both with a check in the script; costs with $H$ formed inside the timer; product counts with residuals; the optimiser keeps its budget; wording in [[Composition Experiments]] §14–§15.
  Checks: both scripts in full and at smoke size, check_notes, the vault build.
- **L31** (2026-12-24, reviewed): triangular, bounded-spectral, rectangular and low-rank coordinates for a learned precision (`bench/precision_parameters.jl`, standard libraries only), results in [[Composition Experiments]] §15. Default: the triangular root. For a reviewer: is the comparison fair to the spectral form (Cayley map, sigmoid)? Checks: the script in full and at smoke size, check_notes,
  the vault build. Not run: package suites (no library code). The times were taken while other tests ran.
- **I47** (2026-12-24, reviewed): the switch-space test for negative curvature with its residual bound (`bench/switch_curvature.jl`, standard libraries only), results in [[Composition Experiments]] §14. No false certificate on 2000 random models at five tolerances; near the threshold the sign stays unresolved. For a dense base that has to be factorised anyway the two ways take about the same time. For a reviewer: the allowance for rounding, which
  is a rule of thumb. Checks: the script in full and at smoke size, check_notes, the vault build. Not run: package suites (no library code). The times were taken while other tests ran.
- **L27** (2026-12-24, not reviewed): readouts of least-squares graphs under added states and sensors (`bench/latent_edits.jl`, runs the library's `readout`), results in [[Composition Experiments]] §13. Appended factors keep a determined readout determined and never raise its gain to the data (short proof in
  [[RQ-021 Observable Stability with Latent Variables|RQ-021]], 2889 random edits); removing a row can do both. For a reviewer: that proposition. Checks: the script in full and at smoke size, check_notes, the vault build. Not run: package suites (no library code).
- **L33** (2026-12-24, not reviewed): the envelope gradient skips parameter keys without active coordinates (`_envelope_gradient`, `lib/MyceliumLearning.jl/src/gradient.jl`; [[gradient]]). Zeros are returned before the factor's belief and derivative are computed; refused backends and the check of the
  free energy stay, the LP-020 warning is no longer given for a frozen factor. Test: `lib/MyceliumLearning.jl/test/frozen_gradient.jl`; times in [[Composition Experiments]] §11. Checks: the suites of MyceliumLearning and ImplicitLayers with their JLArrays device tests, AlgebraicFactors, Lenticulum's fast tier (three shards) and
  slow tier (four shards), the type audit of MyceliumLearning, check_notes, the vault build. Not run: CUDA, the API docs build.

## For a GPU

GPU: `julia --project=gpu gpu/runtests.jl` on `claude/lenticulum1-stack`, with the new files `schedule_other_graph.jl`, `graph_batch.jl` and `data_loader.jl` of Lenticulum's tests.

## Questions

- **To the orchestrator** (2026-12-25; I cannot send messages to your session, Daniel would have to allow it): yes, please run the full suites. `claude/lenticulum1-stack` is `master` (up to F11) with Q15, L19, L20, U6, S6, L7, L8, Q53, U1, I14, I36,
  Q55 and a bound that holds Zygote below 0.7.24 in the tests of ImplicitLayers. Only the suites hold the pull requests up: this container runs two at a time and was restarted. I run them again here; most useful from you: ImplicitLayers with
  its device tests and the four slow shards of Lenticulum. Write the commit and any failure into `Status.md` or your branch. I merge each branch when its suites have passed, on your run or mine.
- **Q55** is fixed (`claude/q55-plate-schedule-graph`): a schedule makes new plans for another graph. `train!` and `with_data` do not reach the bug, since an `InputFactor` holds an index only.
- **Q53**: `device_paths.jl` has `@test` now. **I14**: `sweep_spectrum` takes `Float32` host stores without a `tol`; device arrays are the row I48.
