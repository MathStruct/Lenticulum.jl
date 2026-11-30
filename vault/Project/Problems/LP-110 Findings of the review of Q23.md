#problem

> **Status: closed (2026-11-30).** Q23 (the runtime dispatches JET left in the inner kernels: the
> linear constraint's plate kernels and its EM statistics, the hard-constraint message, the prior's
> and the data's block fallbacks, `belief_block`, and ProxDM's `prox_infer`) was implemented by Codex
> and reviewed by Mistral, which ran probes comparing the old code with the new. No defect found.
> Related: [[Backlog Done 2026-11]] (Q23), [[LP-103 Findings of the review of T3|LP-103]],
> [[LP-109 Findings of the review of Q25|LP-109]].

> Sources: Codex (`gpt-6.2-sol`, medium effort, `codex exec` in `../Lenticulum.jl-codex`, branch
> `codex/q23-dispatch`); Mistral Large 4 (`vibe --agent review`, \$0; stopped at its 100-turn limit
> without writing its answer file, its last message "All 74 probes match old-vs-new"); the brief,
> Codex's report, the diff, Mistral's probe script and its two outputs are in
> `../Lenticulum.jl-Review-2026-11-30/q23/`; code: `lib/Lenticulum.jl/src/constraint.jl`,
> `hard_constraint.jl`, `gaussian.jl`, `lib/Mycelium.jl/src/blocks.jl`, `factors.jl`,
> `lib/VariationalDiffusion.jl/src/proxdm.jl`, the three `test/jet.jl`

No finding was reported.

What the reviewer checked: `probe_lenticulum.jl` runs every path the change touches under the old tree
(a copy of `HEAD`'s `lib/`) and the new one and prints each result exactly: the linear constraint's
block path (shared precision, points, per-replica precisions, mixed-precision coefficients), its
replica path, `residual_statistics`, the hard-constraint message, the prior's and the data's block
fallbacks (untied, ragged), `belief_block` directly, ForwardDiff duals, Zygote through the new
`foldl` of `_reduced_relation`, JLArrays, and the errors for an unknown target. The two outputs (180
lines) are identical except for the source paths in two stack traces. Its last message says three
probes had setup bugs (they did not reach the path intended) and were to be fixed; that did not
happen before the turn limit.

Checked by Codex (its report, `REPORT-codex.md`): 23 results of T3's calls and of `prox_infer`
(Float64, Float32), and 7 more cases (mixed hard coefficients, three mixed-precision inputs, the
per-precision block, mixed-type replicas, untied priors, ragged data, a ProxDM predictor whose
iterate and state change type), equal bit for bit before and after. One detail found on the way and
kept: the hard-constraint message still concatenates its coefficients with `reduce(hcat, ::Vector)`,
because a tuple's pairwise `hcat` rounded a Float32 column before meeting a Float64 one (16 777 217
→ 16 777 216). The full suites were run by the session (see [[Backlog Done 2026-11]], Q23).

Not checked: CUDA; the three probes of the reviewer that had setup bugs; Enzyme and Mooncake through
the changed paths.
