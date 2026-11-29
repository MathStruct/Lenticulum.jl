#problem

> **Status: closed (2026-11-29).** I38 (incremental updates of the Gibbs sampler: compute only the
> messages towards the variable drawn that a pin change made stale) was implemented by the session
> and reviewed by Mistral, which ran probes. One finding, in two parts, right and fixed. Related:
> [[Backlog Done 2026-11]] (I38), [[LP-106 Findings of the review of Q24|LP-106]].

> Sources: Mistral Large 4 (`vibe --agent review`, \$0, stopped at its 100-turn limit after a finished
> answer file and nine probes; its answer and probes are in `../Lenticulum.jl-Review-2026-11-29/i38/`,
> the session's brief and diff in `session/`); code: `lib/Mycelium.jl/src/sampling.jl`,
> `test/sampling.jl`, Lenticulum's `test/gibbs_incremental.jl`

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | `_incremental_refusal` checked only that a `TreeSchedule`'s tasks were unique and as many as the legal messages. (a) A hand-made schedule with an illegal task (a variable → factor message on an `Emitting` edge) in place of a legal one was accepted: the incremental path ran where the full rerun throws `PolarityError`, and `incremental = true` did not throw (probe `probe2b.jl`). (b) The legal tasks in reverse order were accepted, though one in-place sweep in that order is not the fixed point: the chains of the two modes differed in 1 of 8 sweeps (`probe7.jl`) | right; reproduced by the new tests in `test/sampling.jl` (three failures before the fix) | `_tree_order`: the schedule must hold every legal message exactly once (`islegal`), each after the legal messages it is computed from, as `tree_schedule` orders them. The tests pass (1 863 in the sampling file); after the fix both probes show the schedule refused and `incremental = true` throwing (their closing "DEFECT" lines come from a soft-scope bug of their own: the flag `threw` is assigned in a script's soft scope and never set) |

Checked by the reviewer and found correct: on 60 random discrete trees (with `DataFactor` clamps on
`Emitting` edges, adjacent and non-leaf sampled variables, redraws equal to the old point, a caller's
pin on a non-sampled variable moved between sweeps) the conditionals and every kept message equal
the full rerun's bit for bit, and the chains agree; the refusals (flooding schedule, a loopy graph
with a hand-made `TreeSchedule`, a missing or duplicated task, a factor without
`repeatable_messages`, `MeanField`, a `NonlinearFactor` that reads the cavity); the three-argument
constructor; `MixtureReduction` nodes; plated stars; mixtures reaching factors; a continuous sampled
variable; parameters and state changed between sweeps are used; `record!` after an incremental sweep
equals a fresh store's. Messages per sweep on a chain of length T = 10, 20, 40, 80: 129, 234, 539,
1 135 incremental against 1 008, 4 636, 18 252, 79 948 for the full rerun.

Not a defect (the reviewer's note): the returned `st` can list its keys in another order than the
full rerun's, since fewer messages write back; readers look keys up by name.

Not checked: stateful factors under the incremental pass (none at hand); plates whose rows are held
as blocks under a `TreeSchedule`; device arrays. The reviewer did not see the fix (the tests and its
own two probes rerun on it are its check).
