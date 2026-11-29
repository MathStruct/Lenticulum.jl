#problem

> **Status: closed (2026-11-29).** Q27 (the per-message costs of `LinearConstraintFactor` and
> `SwitchingConstraintFactor`: the input parts and the coefficient's rank check) was implemented by
> the session and reviewed by Mistral, which ran probes. No defect; one observation on performance,
> right and fixed. Related: [[Backlog Done 2026-11]] (Q27), [[LP-107 Findings of the review of I38|LP-107]].

> Sources: Mistral Large 4 (`vibe --agent review`, \$0; stopped at its 100-turn limit after two
> probes, continued once with `vibe -c` to its 45-turn limit, with the answer file finished); its
> answer and probes are in `../Lenticulum.jl-Review-2026-11-29/q27/`, the session's brief, diffs and
> bitwise script in it and in `session/`; code: `lib/Lenticulum.jl/src/constraint.jl`,
> `switching.jl`, `test/q27_message_costs.jl`

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | (an observation, not reported as a defect) `_linear_block_each` passes `Matrix(A[target])`, a fresh copy, to the rank check, so the memo of `_rank_deficient` misses on every call of the batched plate kernel | right (`Matrix(::Matrix)` copies); performance only | `convert(Matrix, A[target])`, the parameter itself when it is a `Matrix`; bitwise the same (the session's `scratch/q27/bitwise.jl` and Mistral's probes 2 and 7 rerun) |

Checked by the reviewer and found correct, old against new bit for bit: 26 724 BP, mean-field and
mixture messages of both factors (every target including the switch and a single channel, every
input kind, rank-deficient, nearly deficient and wide coefficients, Float32 and Float64); 2 304 plate
messages (the shared-metric, per-replica and batched kernels, the switching block path); 3 229 rank
decisions (sizes 0 to 5, thresholds at 0 to 100 eps·scale, Float16, Int and duals; the memo under
in-place changes, reused ids and 4 threads); the `T === Li` reuse (2 400); ForwardDiff and Zygote
gradients through the messages; JLArrays with scalar indexing off; wrapped coefficients (Diagonal,
Adjoint, sparse, views). Enzyme and Mooncake fail on these messages before and after alike (the
`ad_matrix.jl` table).

The reviewer saw a first version, whose input parts were a tuple over
`_other_channels(Val(names), Val(target))`; that dispatch failed three JET budgets in
`test/jet.jl` (4 reports against 2) and was replaced by a tuple over all the channels with the
target's entry `nothing`. All nine of its probes pass on the final code (rerun by the session in
its worktree).

Not checked: CUDA; ForwardDiff and Zygote on device arrays; whether the JET budgets of the
linear-constraint message could now be lowered.
