#problem

> **Status: closed (2026-12-01).** Q9 (thread safety audited: [[Thread Safety]], concurrent tests in
> six packages, two races fixed) was implemented by Codex and committed unreviewed (`5815e260e`);
> the maintainer's session read the diff and Mistral reviewed it. One defect, found by both: the lock
> added to `REDDiff` changed its `==`, `isequal` and `hash` (fixed, with a test). One observation of
> older code (a graph lock held across factor methods) is recorded, not reproduced, and documented.
> Related: [[Backlog Done 2026-12]] (Q9), [[Thread Safety]], [[LP-110 Findings of the review of Q23|LP-110]].

> Sources: Codex (`gpt-6.2-sol`, medium effort, in `../Lenticulum.jl-codex`); Mistral Large 4
> (`vibe --agent review`, \$0, two runs: the first ended on a 502 from the API after one probe, the
> continuation in the same session had process execution refused for its last probes and wrote its
> answer from static reading); the brief, Codex's report, both review outputs, the answer file and the
> probes are in `../Lenticulum.jl-Review-2026-11-30/q9/`; code:
> `lib/VariationalDiffusion.jl/src/reddiff.jl`, `lib/Mycelium.jl/src/passing.jl`,
> `lib/VariationalDiffusion.jl/test/thread_safety.jl`

## Findings

| # | finding | right? | what was done | test |
|---|---|---|---|---|
| 1 | `REDDiff` gained a `rng_lock::ReentrantLock` field, so two equally configured values no longer compare or hash equal (`REDDiff() == REDDiff()` was `true`: every field egal, the default stream the `TaskLocalRNG` singleton) | right (found by the session and by Mistral; reproduced: 4 of 7 checks failed on `5815e260e`) | `==`, `isequal` and `hash` defined on the eight value fields and the stream's identity, leaving out the lock; the stream is compared by identity, as the default `==` did | `lib/VariationalDiffusion.jl/test/thread_safety.jl`, "Q9 REDDiff equality ignores its lock" (7 checks) |
| 2 | Observation, older than Q9: `_emit_plan` (`lib/Mycelium.jl/src/passing.jl` 372) holds `g.polarity_lock` while `_make_plan` calls `issink` and, through `check_legal`, `supports_polarity` of the factor; a user's method that waits on another task needing the same lock would deadlock | plausible, not reproduced (no factor in the repository blocks there; a test would need a factor written to deadlock) | no code change; [[Thread Safety]] now says that these factor methods run under the graph's lock and must not wait on other tasks | — |

Not a finding, checked by Mistral with stress probes: the per-store memory of `ResidualSchedule` and
`AndersonSchedule` is a `Base.WeakKeyDict`, which locks every table operation itself on Julia 1.12.7
and 1.13.1 (the note's claim holds); 8 threads, up to 48 000 live keys, no corruption, while the same
probe on a plain `Dict` tripped Julia's concurrent-write assertion and lost 25–86 % of the entries.
The reviewer also checked statically: every access of the graph caches, `_INDEX_CACHE` and
`_RANK_MEMO` under its lock; `rng` passed on every RED-Diff path with the draw order (time, then
noise) unchanged; the citations of [[Thread Safety]], including its claims for Q10.

## Gates (run by the session, 2026-12-01, `JULIA_NUM_THREADS=auto`, 8 threads, Julia 1.13.1)

All nine suites passed: LenticulumCore, Mycelium, MyceliumLearning, ImplicitSolvers (57 660 passed,
15 broken), ImplicitLayers, VariationalDiffusion (after the fix: 1 056 + the two Q9 testsets, 7 and
7), AdversarialFactors, AlgebraicFactors, and Lenticulum with both tiers (`LENTICULUM_SLOW_TESTS=true`).
Logs in `~/.cache/lenticulum/q9g/`.

Not checked: the GPU (no GPU on this machine) and the Reactant thread-safety file (Reactant is not in
the test environment); Mistral's end-to-end old-against-new run (its execution was refused), so
single-thread bit equality of RED-Diff rests on Codex's 39 records and the reading of the draw order;
a second reviewer (Codex's weekly quota at 91 %, Gemini's used up until about 2026-12-03).
