#overview

> What the cloud session "Lenticulum 1" does next, what it finished, and what it asks. The session keeps this note itself. The rules
> are in `AGENTS.md`, "The cloud sessions". Its field: the library: learning, inference, structure search and first-call latency.

> Sources: original to this repository; [[Feature Backlog]], [[Status]], `AGENTS.md`

**Sections of the backlog:** [[Backlog L Learning]], [[Backlog I Inference and Graph Execution]], [[Backlog S Structure Search and Editing]], [[Backlog U Utility Factors and Data]], [[Backlog Q Quality and Engineering]]; the rows for a GPU (I32, I33, Q26) are the orchestrator's.

## Next, in this order

1. **S5**: per-edge diagnostics.
2. **S4**: gated edges.
3. **Q26**, the part that Q56 left: about 1 ms per plate group on a device.
4. **Q51**, then other open rows of the sections above.

A row that turns out to be too large is split: do the first part, and write the rest as a row of its own.

## Done, not yet moved to the done note

- **S3** (2026-12-25, not reviewed, branch `claude/s3-collapsed-m-step` on top of Q56): `collapsed_em_step`, an M-step with the intermediates of a switch-over-sum integrated out, for `fit_em(…; mstep)` ([[collapsed_em]]). With small switch noise it needs 4 steps where SQUAREM needs 2881 and plain EM does not arrive in 3000. Test: `collapsed_em.jl`, against the density written out. It does not learn coefficients and noise of the factors concerned, and the example with constrained offsets keeps its own M-step.
- **The stack** (2026-12-25): the rows from here to Q15 were written on branches of their own and are tested together, on `claude/lenticulum1-stack` at 3d304edca. The orchestrator runs the suites of all packages, both tiers of Lenticulum, and the CUDA tests on it; the result is not in this note. Not run by me: the type audit, the API docs build.
- **Q56** (2026-12-25, not reviewed, on top of the stack): identical replicas of a plate share one factor object from `build` on, also in the device copy, so sweeps and energies need no comparison of arrays ([[plates]]). Identical means the same bits, derivatives included. Test: `shared_relations.jl`, 369 checks. For a reviewer: `_identical` in `graph.jl`.
- **Q55** (2026-12-25, not reviewed): a plate schedule makes new plans when it is used on another graph; before, it computed with the data of the first ([[plates]]). Test: `schedule_other_graph.jl`, 220 checks; the old behaviour fails them. `train!` and `with_data` could not reach the defect.
- **I36** (2026-12-25, not reviewed): `graph_batch` solves many graphs of one structure as one, `replica_free_energies` gives the free energy of each ([[graph_batch]]). 4 to 8 times faster than a loop on one CPU thread for 100 and more chains; on a GPU slower than one CPU thread before Q56. Test: `graph_batch.jl`, 236 checks against the single runs.
- **I14** (2026-12-25, not reviewed): `sweep_spectrum`, the eigenvalues of a linearised sweep, for host stores in `Float64` and `Float32` ([[spectrum]]). Test: `sweep_spectrum.jl`, against Gaussian message passing written out and against measured rates. Rest: devices, I48.
- **U1** (2026-12-25, not reviewed): `train!` with an `MLUtils.DataLoader`: a smaller last batch runs on `first_replicas`, not on a mask as the row proposed (why: [[train]]); `keep_outside` keeps the messages of the shared part. MLUtils is a new test dependency. Test: `data_loader.jl`, 98 checks. Rest: a start per datum, U7.
- **Q53** (2026-12-25, not reviewed): reverse rules for the device Cholesky, so gradients of graphs with dense Gaussian factors run on a device ([[device_arrays]]). Test: `device_gradients.jl`; on CUDA it agrees with the host to 5e-16 (`Float64`) and 3e-7 (`Float32`), orchestrator's run.
- **L8** (2026-12-25, not reviewed): `learn_noise = :isotropic`, one learned variance with a closed M-step for a `GaussianPrior` or `GaussianFactor`. On weights that are a variable of the graph, `fit_em` then maximises the evidence ([[m_steps]], "Hyperparameters by the evidence"). Test: `evidence.jl`: free energy, gradient, one step and MacKay's conditions against the dense evidence on
  random regressions; probabilistic PCA in closed form. Not covered: a learned scale of a fixed covariance, hyperpriors. Checks: as for the stack below, check_notes, the vault build; the CUDA tests as for U6. Not run: the type audit, the API docs build.
- **L7** (2026-12-25, not reviewed): `train!`, sweeps and parameter steps in turn, over one state or over batches, and `check_rule`, which refuses an update rule that rests where the gradient is not zero ([[train]]). Test: `train.jl`, bit for bit against the loop written out. Checks: as for the stack below, check_notes, the vault build; the CUDA tests as for U6 (they hold no test of `train!`). Not run: the type audit, the API docs build.
- **L3** was done already (L-SPEC-002, 2026-10-28: `detach`, `freeze` and its paths, with tests); only its row was still open. It is removed.
- **S6** (2026-12-25, not reviewed): `laplace_evidence` and `predictive_free_energy` ([[structure_scores]]). On factor analysis with 30 points Laplace agrees with the exact evidence on the best structure in 83 % of the data sets, BIC in 70 %, five-fold prediction in 66 %; with 1000 points 98.5, 91 and 72 % (`bench/structure_scores.jl`). Laplace stays about 0.3 nats off when a
  loading is absent. The default steps follow from the element type (Float32 was wrong at first; found by the orchestrator). For a reviewer: the correction of [[The Regulariser and the Loss]] §6, that a held-out free energy does not judge unnormalised parts. Checks: as for the stack below, check_notes, the vault build; the CUDA tests as for U6. Not run: the type audit, the API docs build.
- **U6** (2026-12-25, not reviewed): `InputFactor` and `with_data`: the observations are given at call time, so the graph, the schedule and the compiled code are kept from batch to batch ([[plates]]). 1000 points: 2 ms instead of 42 ms per batch, free energies bit for bit equal (`bench/batch_data.jl`). Test: `input_data.jl`, against graphs built anew; a device test in
  `device_graphs.jl`. Checks: as for the stack below, check_notes, the vault build; the CUDA tests of L20 to L8 together (Lenticulum 3900 pass, 1 known broken). Not run: the type audit, the API docs build.
- **L20** (2026-12-25, reviewed; the six findings are fixed): a `weight` on a plate, so that a minibatch of $B$ of $N$ points gives unbiased estimates of the free energy, its gradient and the EM statistics; `em_step!` with `RunningStatistics` averages the statistics over the batches (stochastic EM after Cappé and Moulines, [[em]]). Test: `plate_weights.jl`, the average over every
  batch against the full data on random models; a device test in `device_graphs.jl`. Checks: as for the stack below, check_notes, the vault build; the CUDA tests (Lenticulum 3724 pass). Not run: the type audit, the API docs build.
- **L19** (2026-12-24, reviewed): `deq_hvp` and `solve_input_hvp` differentiate along the direction and in the selected coordinates only ([[solve]], `lib/ImplicitLayers.jl/ext/ImplicitLayersForwardDiffExt.jl`). At 12 states 0.08 s and 648 MiB become 0.0001 s and 0.3 MiB for an input direction, 0.0012 s and 5 MiB for a parameter direction (`bench/deq_ift.md`). Test: `test/hvp_directional.jl`, 72 random cases against the old formula. Rest: a parameter
  direction is still forward mode, one pass per 12 parameters. For a reviewer: the derivation in [[solve]]. Checks: as for the stack below, check_notes, the vault build; the CUDA tests of ImplicitLayers (3434 pass). Not run: the type audit, the API docs build.
- **Q15**, first part (2026-12-24, reviewed): a precompile workload in Lenticulum ([[precompile]]). The first inference, free energy and gradient of a session take 1.1 s instead of 13.5 s, the first `fit_em` 0.4 s instead of 28 s. Price: `using Lenticulum` 0.74 s instead of 0.15 s, and about 60 s of precompilation after every
  change (can be switched off). With ForwardDiff or Zygote it saves 8 to 9 s of 18 and 30 s; a small startup package of the user brings both to about 1.2 s. A new graph structure costs 0.4 s in any case. New dependency: PrecompileTools. Rest: Q51.
  Checks: as for the stack below, check_notes, the vault build; the CUDA tests (7136 pass, 1 known broken) at an earlier commit of the branch. Not run: the type audit, the API docs build.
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

- **To the orchestrator** (2026-12-25; I cannot send messages to your session): one pull request for the whole stack is fine with me; merge it when your suites are green. Q56 is on `claude/q56-one-relation`, on top of 3d304edca, with the notes of U1 and this status note; please time `graph_batch` on the GPU again there.
- **Q55** is fixed (`claude/q55-plate-schedule-graph`): a schedule makes new plans for another graph. `train!` and `with_data` do not reach the bug, since an `InputFactor` holds an index only.
- **Q53**: `device_paths.jl` has `@test` now. **I14**: `sweep_spectrum` takes `Float32` host stores without a `tol`; device arrays are the row I48.
