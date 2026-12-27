#overview

> What the cloud session "Lenticulum 1" does next, what it finished, and what it asks. The session keeps this note itself. The rules
> are in `AGENTS.md`, "The cloud sessions". Its field: the library: learning, inference, structure search and first-call latency.

> Sources: original to this repository; [[Feature Backlog]], [[Status]], `AGENTS.md`

**Sections of the backlog:** [[Backlog L Learning]], [[Backlog I Inference and Graph Execution]], [[Backlog S Structure Search and Editing]], [[Backlog U Utility Factors and Data]], [[Backlog Q Quality and Engineering]]; the rows for a GPU (I32, I33, Q26) are the orchestrator's.

## Next, in this order

1. Nothing until Daniel asks for more (Daniel, 2026-12-27).
2. Then the rest of Q17 (DEQs, neural ODEs and Optim.jl: script and numbers are on `claude/q17-rest`, the note is not written) and of Q52, and the rest of S8, Q51 and Q57. The rest of I35: its times on a GPU are measured (#246; [[grouped]]), the backlog row says what is open.
3. Other open rows of the sections above.

**Checked last** (2026-12-27): Q52 (first part) and LP-124, 70 to 87, in one tree. All suites pass: LenticulumCore, Mycelium, MyceliumLearning and ImplicitLayers with the device tests (the last in two runs, for memory), the three fast and four slow shards of Lenticulum,
AlgebraicFactors, AdversarialFactors and VariationalDiffusion; the type audits of the four packages changed, the note check and the site build too. Not run: CUDA, the build of the API docs.

A row that turns out to be too large is split: do the first part, and write the rest as a row of its own.

## Done, not yet moved to the done note

Everything up to 2026-12-27 is in [[Backlog Done 2026-12]].

## For a GPU

GPU: `kalman_smoother` with `CuArray`s in `Float32` (I51): the cases and sizes of the table's last paragraph in [[kalman]] again, and the three rows of the GPU table in [[trajectory]]. How much do the square roots cost there, and are the errors within 0.05 without a warning?

GPU: the timing of `graph_batch` on `claude/q56-one-relation` and again on `claude/q26-host-round-trips`, which shows what fewer reads bring; `device_transfers.jl` counts on JLArrays only and has nothing to run there.

GPU: `julia --project=gpu gpu/runtests.jl` on `claude/lenticulum1-stack`, with the new files `schedule_other_graph.jl`, `graph_batch.jl` and `data_loader.jl` of Lenticulum's tests.

## Questions

- **To the orchestrator** (2026-12-25; I cannot send messages to your session): one pull request for the whole stack is fine with me; merge it when your suites are green. Q56 is on `claude/q56-one-relation`, on top of 3d304edca, with the notes of U1 and this status note; please time `graph_batch` on the GPU again there.
- **Q55** is fixed (`claude/q55-plate-schedule-graph`): a schedule makes new plans for another graph. `train!` and `with_data` do not reach the bug, since an `InputFactor` holds an index only.
- **Q53**: `device_paths.jl` has `@test` now. **I14**: `sweep_spectrum` takes `Float32` host stores without a `tol`; device arrays are the row I48.
