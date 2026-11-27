#problem

> **Status: closed (2026-11-27).** Q12 (allocation budgets as tests, written by the session), reviewed by
> Mistral, which finished its answer this time. Its two findings were right and are fixed; its observation
> was right and the gate now also measures the steady sweep. Its probes confirmed every measured number,
> that the budget tests fail under a deliberate regression, and that the patterns match real keys.
> Related: [[Engineering Standard]] (C5, "Allocation budgets (Q12)"), [[Backlog Q Quality and Engineering]] (Q12), [[LP-099 Findings of the review of Q11d|LP-099]].

> Sources: Mistral Large 4 (`vibe --agent review`, \$0, finished answer; its probes and answer
> `../Lenticulum.jl-Review-2026-11-27/q12/`); code: `lib/Lenticulum.jl/test/allocations.jl`,
> `lib/ImplicitSolvers.jl/test/linear_caches.jl`, `benchmark/thresholds.toml`,
> `lib/ImplicitSolvers.jl/benchmark/benchmarks.jl`, `lib/Mycelium.jl/benchmark/benchmarks.jl`

| # | finding | right? | what was done | test |
|---|---|---|---|---|
| 1 | The Engineering Standard listed the `KrylovJL` cache and the three root caches as budgeted at zero, but no test pinned the `KrylovJL` cache and no gate key watched either (the gate had no cached root or `KrylovJL` case) | right (`p_keys.jl`, `p_krylovjl.jl`: the `KrylovJL` caches are 0 B, untested) | a zero budget for `KrylovJL(:gmres)`, `(:minres)`, `(:cg)` in `linear_caches.jl`; gate cases `linear/krylovjl_{gmres,minres}_cached` and `nonlinear/{picard,broyden,limited_broyden}_cached` (in-place contraction, as `root_caches.jl`), and patterns for them | "Q11a warm host allocation budgets" (the new loop) |
| 2 | The benchmark comment said the cached cases report 80 B in two allocations; run as the gate's worker runs them they report 0 | right as a description of the gate (`p_caches2.jl`); the session's 80–112 B came from a plain `run` at top level, which keeps the returned tuple | comment states both | — |
| 3 | The gate's `grid/flooding_sweep` and `plate/factor_analysis_estep` time a first sweep on a fresh store, the tests budget the seventh; a regression only on the steady path would not raise those keys | right (`p_measure.jl`: 2,887,832 against 3,224,808 B on the 10 × 10 grid) | new keys `grid/flooding_sweep_steady` and `plate/factor_analysis_estep_steady` (six sweeps in the setup), budgeted; they measure 3,224,824 and 18,240 B | the gate |

Not verified by Mistral (no environment for it): AllocCheck's site counts and Julia 1.12 (the session's runs, `~/.cache/lenticulum/q12/`).
