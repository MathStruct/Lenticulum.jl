#problem

> **Status: closed (2026-12-02).** Q10a (a thread-parallel compute phase for the flooding sweep in
> Mycelium, opt-in through an OhMyThreads scheduler on `FloodingSchedule`) was implemented by Codex and
> read by the maintainer's session. Mistral's review produced nothing (its tool calls were refused in the
> headless run), so a fresh Claude Sonnet context reviewed it from the requirement and the diff. No defect
> reproduced; three gaps in the tests, closed with tests. The benchmark's ceiling near 2× was traced by the
> session to OpenBLAS serialising small LAPACK calls across threads (Q28).
> Related: [[Backlog Done 2026-12]] (Q10a), [[Thread Safety]], [[LP-111 Findings of the review of Q9|LP-111]].

> Sources: Codex (`gpt-6.2-sol`, medium effort, in `../Lenticulum.jl-codex`, two runs: the second
> finished the benchmark and the note after the first stopped at the usage limit); Mistral Large 4
> (`vibe --agent review`, \$0: every shell and process call refused as "needs approval, which a headless
> run cannot give", turn limit, no answer; its last message proposed launching julia through `python3` to
> get past the gate); Claude Sonnet (subagent, fresh context, 34 tool calls, probes `p1`–`p6`); the briefs,
> reports, logs and probes are in `../Lenticulum.jl-Review-2026-12-02/q10a/`; code:
> `lib/Mycelium.jl/src/passing.jl`, `lib/Mycelium.jl/src/schedules.jl`,
> `lib/Mycelium.jl/test/parallel_flooding.jl`, `bench/parallel_flooding.jl`, `bench/lapack_contention.jl`

## Findings

| # | finding | right? | what was done | test |
|---|---|---|---|---|
| 1 | No test shows that the threaded path runs: every comparison in `parallel_flooding.jl` would pass if `_flooding_threaded!` always fell back to serial | right (a gap, not a defect: the reviewer's `p5.jl` shows the path taken for stateless repeatable graphs, not for a state-changing one) | testset "Which path runs": `_flooding_threaded!` returns a result for two stateless graphs and `nothing` for the counting-state graph | `lib/Mycelium.jl/test/parallel_flooding.jl`, "Which path runs" |
| 2 | No test that a graph with a factor without `repeatable_messages` stays serial | right (gap; behaviour correct in `p1.jl` (e): one probe at a time) | testset with a `PlainLink` that does not opt in: `_repeatable_graph_messages` is `false` and three sweeps equal serial | "A factor without repeatable_messages keeps the graph serial" |
| 3 | No test of the fallback when a probe throws (and of tied state, interrupts) | right for the throw (gap; behaviour correct in `p1.jl` (b), `p4.jl`) | testset with a `ThrowingLink`: serial and threaded throw the same `ErrorException`, the stores keep the same iteration and messages. Interrupts and tied-state throws checked by the reviewer's probes only | "A probe that throws: serial redo, the same exception" |
| 4 | Coverage thin: no `GreedyScheduler`, no half-materialised block row, no 1-thread run | partly: the suite file is run at 1 and 8 threads by the session; the reviewer's `p1.jl` (f) and `p3.jl` found 0 mismatches over six schedulers and at 1, 3 and 8 threads | not added (the probes are in the review folder) | — |
| 5 | Guess: a user factor's `@warn` without `maxlog` prints twice in a sweep that falls back (probe, then serial redo) | plausible, not reproduced; a consequence of the design (the redo repeats every message) | documented in `passing.md` | — |
| 6 | Guess: the `polarity_lock` taken by `_emit_plan` on every message limits the speedup | not right as the cause: with the lock bypassed after warm-up the 100 × 100 compute phase went 0.953 → 0.927 s on 8 threads, and the rank memo's lock made no difference either (`scratch/q10a/probe/` in the review folder). The ceiling is OpenBLAS: see below | Q28 | `bench/lapack_contention.jl` |

**The ceiling.** On 8 threads the compute phase of a 100 × 100 sweep ran 2× faster, not 8×: the serial
commit and the repeatability check cost under 0.3 ms of 88 ms, about 15 % of the time was garbage
collection, and the profile put the work in LAPACK (`potrf`, `potri`, `potrs`) on 1 × 1 to 8 × 8
matrices with about 30 % of the samples in idle workers. `bench/lapack_contention.jl` times the same
number of small Cholesky factorisations on one thread and spread over all threads: through OpenBLAS they
are *slower* spread out, with one or eight BLAS threads; a plain Julia loop scales (numbers in
`passing.md`, "Threaded flooding (Q10a)"). New row Q28.

## Gates (run by the session, 2026-12-02, 8 threads, Julia 1.13.1)

All passed, in `../Lenticulum.jl-codex` (logs in `scratch/q10a/`, copied to the review folder):
Mycelium and MyceliumLearning (`Pkg.test()`, before the three new testsets), `test/parallel_flooding.jl`
alone at 1 and 8 threads after them (902 and 902), Lenticulum's fast tier and its slow tier
(`LENTICULUM_SLOW_TESTS=only`; `passing.jl` is in `Slow.yml`'s paths), VariationalDiffusion,
ImplicitLayers, AdversarialFactors and AlgebraicFactors (their Manifests re-resolved for OhMyThreads;
AlgebraicFactors' test Manifest had JLArrays 0.4.2 pinned and was removed). `bench/smoke.jl` ran both new
benchmarks. LenticulumCore and ImplicitSolvers are unchanged and were not run.

Not checked: the GPU and device tests (no device code changed), `StaticScheduler` in the benchmark, the
benchmark's run-to-run variability (one run per thread count; the 2 × 2 rows are noise), a custom logger
under threaded warnings.
