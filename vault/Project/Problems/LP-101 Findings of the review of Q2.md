#problem

> **Status: closed (2026-11-28).** Q2 (typed graph containers, written by the session), reviewed by Mistral.
> The run stopped at its turn limit (headless approval refused its shell calls, so it read files through
> `julia -e`), and its answer file covers the audit and the `--check` gate only. The session ran its two
> unrun behaviour probes. No defect was reproduced. The probes' three "BAD" lines were wrong expectations
> in the probes themselves.
> Related: [[Engineering Standard]] (C1), [[Backlog Q Quality and Engineering]] (Q2, Q22), [[LP-100 Findings of the review of Q12|LP-100]].

> Sources: Mistral Large 4 (`vibe --agent review`, \$0, stopped at 100 turns; its probes and answer
> `../Lenticulum.jl-Review-2026-11-28/q2/`); code: `tools/type_audit.jl`, `tools/type_audit_exceptions.toml`,
> `lib/Mycelium.jl/src/graph.jl`, `overlay.jl`, `cluster.jl`, `factors.jl`, `plates.jl`

| # | what was probed | result | what was done |
|---|---|---|---|
| 1 | The audit on struct shapes (`probe_shapes.jl`, `probe_type_int.jl`): `Vector{<:Real}`, `Tuple`, `NamedTuple`, `Type`, `Function`, aliases and five-member unions are listed; `NTuple{N,Int}` with `N` a parameter, own-parameter fields and unions of up to four concrete types are not | as claimed | none |
| 2 | `--check` (`check_paths.jl`): exit 1 with an empty table (41 fields named) and with a stale entry, exit 0 with the real table; the packages without a table have no erased fields | as claimed | none |
| 3 | Behaviour (`probe_behaviour.jl`, run by the session): plates and the `energy_rows` cache, `Adapt.adapt` of a plated graph, of `OverlayFactor`, `LossFactor`, `ClusterForm`; `normalise` as a symbol, tuple or vector | all as before. "BAD: cluster_form switch = (:k,)" was the probe's expectation: the overlay returned `Tuple(allsw)` before the change too (`git show HEAD:…/overlay.jl`, line 143). "BAD: positional `FactorGraph` with `Vector{Any}` plates was accepted" is the intended conversion, which keeps old callers working | none |
| 4 | The three `*Model` wrappers (`probe_lenticulum.jl`, run by the session): construction, `isa LinearGaussianModel{P}` with the old parameter count, `Adapt.adapt` | as claimed. The probe's last case threw inside its own `cluster_form` (a 3-array where `ClusterForm` requires a matrix `C`) | none |

Not probed by anyone: whether a method elsewhere dispatches on `LossFactor{L,S,E}` or `OverlayFactor{F}` with the old
parameter count (`grep` over `lib/` finds no such signature; the parameters were appended, so a partial
`LossFactor{L,S,E}` still matches), and the exceptions' stated reasons beyond those the session checked while
writing them (the `@nospecialize` sites, `EMCache`, `_ResidualMemory`'s `===` comparisons).
