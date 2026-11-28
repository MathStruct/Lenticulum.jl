#problem

> **Status: closed (2026-11-28).** T3 (JET's optimisation analysis on the inner kernels, written by the
> session) was reviewed by Mistral. Headless approval refused every shell call, so the review is a reading
> of the code. It found no change in results, and three findings. Two were right: tests were missing,
> and they are added. The third was about the state of the worktree, not the change: the note it looked for
> was written after the diff was applied there.
> Related: [[Backlog Q Quality and Engineering]] (Q3, Q23), [[LP-102 Findings of the review of Q22|LP-102]].

> Sources: Mistral Large 4 (`vibe --agent review`, \$0; the answer, the diff it read and the session's JET
> probes are in `../Lenticulum.jl-Review-2026-11-28/t3/`); code: `lib/Lenticulum.jl/src/gaussian.jl`
> (`_flat_message`, `_flat_parts_message`), `lib/Lenticulum.jl/src/constraint.jl` (`_block_messages`);
> tests `lib/Lenticulum.jl/test/jet.jl`; `bench/t3_dispatch.jl`

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | The budget of the linear-constraint message names `_merge_output` as its cause, but the fixture has no `output`, so no NamedTuple is built at run time; no test has `output = :y` | Only half right. JET infers from the field's type (`Union{Symbol,Nothing}`), not from its value, so it analyses the `Symbol` branch for a factor without `output` too, and the report is there (the session's probe, `opt_linear.txt`: `_merge_output(out::Symbol, C::Nothing, …)`). The missing case is real | The comment now says this. Added budgets of 2 for a factor with `output = :y`, for both targets: measured 2 each (`probe2.jl`) |
| 2 | The flat Gaussian message is tested only forwards; the backward branch (`t = :i`) of the fix is not analysed | right | Added `@test_opt` on the backward flat message: 0 reports. The call itself returns an `ExtendedGaussian` |
| 3 | `jet.jl` and `bench/t3_dispatch.jl` cite `gaussian.md`, "Type stability", which does not exist; the change is in neither `gaussian.md` nor `constraint.md` | Not a defect of the change. The diff was applied to the review worktree before the notes were written | The sections are in `gaussian.md` ("Type stability (T3)") and `constraint.md` ("A function barrier before the block kernel") |

Read and found correct by the reviewer: the `:i`/`:o` mapping of `_flat_message` for both targets, the three
callers of `_flat_message` (including `nonlinear.jl`), and the three branches of `_block_messages`. It also
named the existing oracle tests of the changed paths: `extended_inputs.jl` (the flat path in both
directions against `HardConstraintFactor`), `forms_crossing.jl` (dual numbers), `plate_block_duals.jl`
(batched against per-replica) and `extended_plates.jl`. The session ran them in the full suite.

Not probed by anyone: an old-against-new comparison of the messages on random instances. The suites' oracle
tests above stand in for it. A `TrivialBlock` input to the constraint's block method was not probed either:
plate sweeps skip uninformative rows, and `jet.jl` does not cover that form.
