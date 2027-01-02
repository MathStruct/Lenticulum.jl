#problem

> **Status: fixed (2027-01-02); reviewed twice (L-025-320, L-027-320); the corrections after the second review are not read again.** `ResidualSchedule` reported convergence although an
> expectation-propagation edge had no message. Found in the review of pull request 288 (Mistral 5 Flash, read-only; reproduced on
> "Lenticulum Arch", reply L-023-288, point 1), reproduced again before the fix.
> Related: [[passing]], [[LP-023 Findings of the external reviews of 2026-11-04]], [[LP-072 Findings of the review of I4]], [[LP-128 Findings of the reviews of Q63]].

> code: `lib/Mycelium.jl/src/passing.jl` (`_step!`, `_queue_key`, `_with_uncommitted`, `sweep!`, `_residual_sweep_scan!`, `_max_pending`,
> `_iterated_checks`), `lib/Mycelium.jl/src/schedules.jl` (`_TaskHeap`); test: `lib/Lenticulum.jl/test/skipped_updates.jl`

## The example

One variable and one `PriorFactor` under `ExpectationPropagationRule()`, whose mixture message has a flat component. The cavity is flat, so the
projection has no moments and every update is skipped. Before the fix, `tol = 1e-8`, edge empty at the start:

| schedule | `:messages` | `:marginals` |
|---|---|---|
| residual (queue kept or fresh) | **converged, residual 0, `:fixed_point` verified** | **converged, verified** |
| residual, `maxtasks = 1` | **converged, 0, verified** | **converged, verified** |
| flooding, sequential, tree, Anderson | not converged, `Inf`, unknown | **converged, verified** |

**Cause.** A task that cannot be committed must not be selected (LP-023), so the queue gave it the key $-1$. That also dropped its residual, which
`_step!` had set to `Inf`. The reference scan and `_max_pending` skipped it in the same way, so the tests that compare the queue with the scan could not see it.

## Findings

| # | finding | right? | what was done | test |
|---|---|---|---|---|
| 1 | The queue, the scan and `_max_pending` count a skipped update without a message as nothing pending | yes | The task is still never selected, but the heap counts it (key $-\infty$, `blocked`), and the sweep reports `Inf` | "the reported example", "random graphs", "queue and scan" |
| 2 | A NaN in the message that a skipped edge keeps is hidden: residual 0, converged, verified, in **every** schedule under `:messages` | yes, found here; shown with a NaN written to the store, no graph found that produces one by itself | `_step!` gives the distance of the kept message to itself: 0, `NaN` with a NaN, `Inf` without a distance | "random graphs", mode `:nan` |
| 3 | Under `:marginals` a missing message leaves the marginals quiet, and `:fixed_point` was verified, in **every** schedule | yes, found here | `converged` stays true, as it means that the marginals have settled; `:fixed_point` is `:unknown` if a message is missing or not finite, or if the last sweep's message residual is not. A partial residual sweep asks for every pending message (LP-052) and is not converged | "quiet marginals" |
| 4 | A skipped edge with a finite old message: residual 0, converged, `:fixed_point` verified | the first two are right | `:fixed_point` is `:unknown`, see below | "random graphs", mode `:kept` |
| 5 | A NaN or a missing message that appears after the last commit of a residual sweep | not a defect, by reading the code | None. An edge without a message has residual `Inf` whether it is skipped or not, so the count is right without a new probe. A NaN caused by the last commit is met by the next sweep's probes, as in flooding, whose residual also belongs to the start of the sweep | none |

## What a skipped edge should report

- **No message: `Inf`, not converged.** The factor is missing from the marginals. The run may wait for a cavity that never comes, and the caller must see it.
- **A finite old message: 0, converged.** Skipping is the usual way to handle a cavity that is not proper, and the kept message does not change: the next sweep
  gives the same store. `Inf` here would make every such run go to `maxsweeps`. But `:fixed_point` is `:unknown`: the kept message is not what the factor would send,
  and the moment condition of expectation propagation on that edge need not hold. Daniel decided this on 2027-01-02 (told by the orchestrator). The reason in the check
  names how many updates are skipped, and one edge.
- **An old message with a NaN: `NaN`, not converged**, as for a message that is not skipped.

The check is made once, when a run has settled (`_skipped_updates`), so the interface of the schedules did not change.

**What reads it.** `:exact_marginals` of an iterated run is always `:unknown`, so it does not change. After one tree sweep it was verified although a factor had returned
`nothing` over an old message; it is now `:unknown`, and `report.exact` false. No code in `lib/*/src` reads the status of `:fixed_point`: not the learning, not the implicit gradients. Incremental
inference makes its own report and refuses a skipped update; it now also sees samples that are not finite.

## The review of pull request 320 (L-025-320, Codex `gpt-6.3-astra`, run again on "Lenticulum Arch")

| # | finding | right? | what was done | test |
|---|---|---|---|---|
| 6 | A stored `DiracBelief([Inf])` counts as settled, skipped or not: two equal infinite values have distance 0 | yes | The distance of equal points, or samples, with an entry that is not finite is NaN (`belief_distance`, `relative_residual`) | "review" |
| 7 | One tree sweep verifies a NaN in a `SampleBelief`, and exact marginals with it | yes | `_belief_finite` has a method for samples. A type without a method is refused if its distance to itself is NaN | "review" |
| 8 | One tree sweep verifies a message that is missing | yes | `_message_defect`: every required message is there and finite. Asked by the tree sweep and by the iterated runs before anything is verified | "review" |
| 9 | Two references in the test are not independent | yes, no gap by itself | None. What each graph must report follows from its construction | |
| 10 | A factor of any rule that returns `nothing` over an old message: verified, after one tree sweep also as exact | yes, found here while correcting 8 | Counted as a skipped update | "review" |

## The second look (L-027-320, Codex `gpt-6.3-astra`, checked on "Lenticulum Arch")

The pattern behind 11 to 14: the question was whether something not finite had been seen. It is now whether the message is **known** to be finite, and anything else gives `:unknown`.
This replaces what was done for 6 and 7.

| # | finding | right? | what was done | test |
|---|---|---|---|---|
| 11 | A factor returns `nothing` and a new state; the probe at the end uses that state, gets a message, and its difference from the stored one is thrown away: verified, after a tree sweep as exact | yes, reproduced under one sweep of the tree, flooding, sequential, Anderson and grouped schedules | An update that the last sweep left out and that now gives a message further than the tolerance from the stored one gives `:unknown` | "second look" |
| 12 | Infinite points in a tuple, in a point or a sample, are verified | yes | Tuples and named tuples are looked into, a value of another kind is not known | "review", "second look" |
| 13 | Weights of a sample that became NaN after the constructor's check are verified | yes | The weights are checked too | "review" |
| 14 | A belief type of a user without a distance is verified by the tree sweep, with a NaN as well | yes | `_belief_finite` of a type without a method is `missing`: `:unknown`. That also holds for finite numbers and for a type with a distance, until it has a method | "second look" |
| 15 | The distance of two equal points asks for finite entries: one more reduction per message and sweep | yes, measured: 1 transfer before, 2 with it on JLArrays; on the CPU 0.22 µs and 0.40 µs for 300 entries, 2.7 ms and 4.8 ms for 3 million | The distance does not ask any more. The report asks once, when a run has settled | |

With an exact report from incremental inference, 12 to 14 are in the test "second look" too.

## Checks

- Random forests (16 seeds, damping 0 and 0.2, eight schedules: flooding, sequential, tree, Anderson, grouped, and residual with a kept, a fresh and a partial queue). The expected
  report follows from the construction of the graph: a tree without a prior has a flat cavity for ever. Where the run converges, the means agree to $10^{-6}$.
- Mutations, before the review, 695 assertions in all: with the old `_queue_key` 168 fail; with the count of blocked tasks ignored 124 fail.
- Mutations, after the review, 1109 assertions in all: without `_skipped_updates` 186 fail, without `_message_defect` 52, with every array taken as finite 96.
- Mutations, after the second review, 1367 assertions in all: a message that the last sweep left out not compared 5 fail; a type without a method taken as finite 39; a value of an unknown kind taken as finite 11; without the check of the weights 36.
- **Found on the way, cause not looked into:** in a tree without a prior that has two such nodes, after a message had been written to one of them from outside,
  `_check_psd` threw on a precision of $-5.9 \cdot 10^{-67}$. The random tests leave such writes out, and also sites of clearly negative precision, which a
  linear factor refuses.
