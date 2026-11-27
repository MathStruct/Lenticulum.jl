#problem

> **Status: closed (2026-11-27).** Q11d (the consumers of the solver caches; the change is ImplicitLayers'
> `DenseIFTSystem`, written by the session), reviewed by Mistral. Mistral stopped at its turn limit
> without an answer file (its headless profile refused many shell calls); the session ran its four
> probes. No defect reproduced. One behaviour, a mutated matrix after the first solve, is now documented.
> Related: [[Solver Caches]] (C10), [[Backlog Q Quality and Engineering]] (Q11), [[LP-098 Findings of the review of Q11b|LP-098]].

> Sources: Mistral Large 4 (`vibe --agent review`, \$0, 100 turns, no final answer; its probes and stdout
> `../Lenticulum.jl-Review-2026-11-27/q11d/`, the session's runs of them `p*.log` there);
> code: `lib/ImplicitLayers.jl/src/solve.jl` (`DenseIFTSystem`), `lib/ImplicitLayers.jl/ext/ImplicitLayersForwardDiffExt.jl`;
> tests: `lib/ImplicitLayers.jl/test/ift_cache.jl`; benchmark: `bench/deq_ift.md`

## Mistral's probes, run by the session

| # | what it checked | result | right? | what was done |
|---|---|---|---|---|
| 1 | bitwise against a fresh `adjoint_solve` for Float64, Float32, complex and dual right-hand sides, both orientations; no aliasing; one cache kept across solves | 23 passed, 3 failed | the three failures are the probe's: a Float32 right-hand side gives a Float64 result (the fresh solve does too, bitwise), the singular case's message compared as `"SingularException(0)"` while the exception thrown on every solve is `SingularException`, and a length-4 vector given to a larger system (a `DimensionMismatch`, as a fresh solve gives) | nothing |
| 2 | error paths on repeated solves, the cache replaced for another element type, the matrix mutated after the first solve | 6 passed; the mutation case: the second solve uses the first factorisation, and the residual check against the mutated matrix throws `ArgumentError` (stalled) | right as a behaviour: a cache factorises the matrix it was given (C3, `reinit!` for a new `A`). Not reachable: `_ift_prepare` builds the Jacobian afresh and does not expose it | documented in `DenseIFTSystem`'s docstring |
| 3 | ForwardDiff, Zygote, Enzyme, Mooncake through a DEQ with `DenseIFT` against the closed form; `deq_hvp`; the reverse polarity; cotangents of other array types on one saved system | 18 passed | — | — |
| 4 | the device path (`JLArray` Jacobian) still dispatches to the `lu` extension; 64 and 32 tasks of mixed element types on one saved system | dispatch confirmed; the race testset passed (2) when run alone; its device Jacobian errored with scalar indexing inside ForwardDiff's seeding of a `JLArray` input through `DI.jacobian`, outside the changed code (`KrylovIFT` and the input seeding are unchanged) | not a finding of Q11d | nothing |

Not run: CUDA (the device path is unchanged), Julia 1.12.
