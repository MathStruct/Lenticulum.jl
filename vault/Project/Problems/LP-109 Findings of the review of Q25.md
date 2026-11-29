#problem

> **Status: closed (2026-11-29).** Q25 (the boxed closure variables behind the JET budgets of
> VariationalDiffusion's query drivers and Mycelium's cluster assembler) was implemented by the
> session and reviewed by Mistral, which ran probes. Two differences from the old code, both
> right: one fixed, one turned into an explicit error. Related: [[Backlog Done 2026-11]] (Q25),
> [[LP-105 Findings of the review of Q3b|LP-105]] (where the budgets came from).

> Sources: Mistral Large 4 (`vibe --agent review`, \$0; stopped at its 100-turn limit without an
> answer file; its last message named the `ncal = 0` difference). Its probes are in
> `../Lenticulum.jl-Review-2026-11-29/q25/`; the session reran them against its checkout (the review
> worktree's environment was stale and would not load the packages), and its brief, bitwise script
> and JET counts are in `session/` there. code: `lib/VariationalDiffusion.jl/src/implicit.jl`,
> `answers.jl`, `coverage.jl`, `factor.jl`, `many.jl`, `lib/Mycelium.jl/src/cluster.jl`;
> tests: `lib/VariationalDiffusion.jl/test/q25_state_type.jl`, the coverage testset of `runtests.jl`

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | The state of `implicit_infer` was moved into `Ref(st)`, a `Ref` of the first state's type. A relation whose state changes type between calls gets it converted (a Float32 cache returned as Float64) or an `InexactError` (an `Int` counter that becomes `0.5`); the old box kept whatever the relation returned (probes `probe2b_stref.jl`, `probe2c_stref2.jl`) | right; both reproduced | `_state_cell`: a typed `Ref` when `Base.promote_op(implicit_residual, …)` infers the state returned in the state's type, otherwise `Ref{Any}`, as the box. Both probes now give the old state; `test/q25_state_type.jl` (fails on the first version, passes on the old code and the fix). JET counts unchanged by the fix |
| 2 | `coverage_reference(…; ncal = 0)` gives a different outcome: the old code threw, the new one returns (`probe4_coverage.jl`, 24 cases) | right; the old `MethodError` came from the box (the empty distance vector a `Vector{Any}`, which `CoverageReference` rejects), the new result an empty reference that no score can be compared against | an `ArgumentError` for no calibration points (`ncal = 0`, empty `data`, empty `calibration`); two `@test_throws` in the coverage testset |

Checked by the reviewer's probes and found the same, old against new: `blockranges`,
`_prior_ranges` (joint, shared, no point, no target) and `_coarsest_type` (`probe1_ranges.jl`);
`implicit_infer` over dense and Krylov solves, Newton and trust region, with continuation
(`probe2a_infer.jl`); `implicit_roots` and `implicit_mixture` (`probe3_answers.jl`). The session's
own script compared 42 results bit for bit (`session/bits_vd.jl`).

Not checked: the cluster assembler bit for bit (the change moves a loop into a function; Mycelium's
and Lenticulum's suites, fast and slow tiers, pass); CUDA; whether `Vector{SolverReport}` should
become concrete (the one report left on most queries).
