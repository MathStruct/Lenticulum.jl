#problem

> **Status: closed (2026-11-27).** Q11b (the root-solver caches and `ColumnRoots` in ImplicitSolvers,
> written by the session), reviewed by Codex; the tests written from the design by Mistral. Codex's
> four defects were right; each is fixed, and its case is a regression test that failed on the first version.
> One regression was right and kept as decided for Q11a. One behaviour change was intended and is now
> documented. Mistral's tests had four bugs of their own and found no defect.
> Related: [[Solver Caches]], [[Backlog Q Quality and Engineering]] (Q11), [[LP-097 Findings of the reviews of Q11a and Q11c|LP-097]].

> Sources: Codex (`gpt-6.2-sol`, medium effort, `codex exec`, Julia probes; its answer
> `../Lenticulum.jl-Review-2026-11-27/REVIEW-q11b-from-codex.md`); Mistral Large (`vibe --agent accept-edits`,
> tests from the design note, not run by it: its profile refuses `julia`; its answer `TESTS-q11b-from-mistral.md` there).
> code: `lib/ImplicitSolvers.jl/src/roots.jl`, `lib/ImplicitSolvers.jl/src/descent.jl`; tests:
> `lib/ImplicitSolvers.jl/test/root_caches.jl`, `lib/ImplicitSolvers.jl/test/ad_matrix.jl`

## Codex's review

| # | finding | right? | what was done | test |
|---|---|---|---|---|
| 1 | The residuals were copied into the promoted iterate type, so a residual narrower than `u0` (`F(u) = Float32.(u .- 1)`) had its stopping bound taken in Float64: one step more, and a different LimitedBroyden history | right | the residuals keep the type `F` returns (their own buffers) | "Q11b review regressions" 1 (failed before) |
| 2 | With duals only in the residual (`u0` Float64), the start was converted to the dual type: a zero-step result came back as duals, and one step changed a signed zero in a nested partial | right | the start, and a zero-step result, stay in `float(eltype(u0))`; the first step adds to the start in that type (a function barrier keeps both calls type-stable) | regressions 2 (failed before; `isequal`, since `==` hides the signed zero) |
| 3 | A second `solve!` passed the dual-typed start to an `F` defined only on `Vector{Float64}` | right (follows from 2) | as 2: every solve evaluates `F` at the start in its own type | regressions 3 |
| 4 | Iterates are reused buffers, so an out-of-place `F` that keeps its argument (a predictor storing it in its state) saw it overwritten | right as a contract change; no consumer in the repository keeps it (both `proximal` methods of `proxdm.jl` read it only) | an out-of-place `F` gets a copy of the iterate (it allocates its result anyway); an `InPlace` residual must not keep its arguments, as the docstring says | regressions 4 (failed before) |
| 5 | Zygote no longer differentiates through `solve_root` with Picard | right | kept, as for MINRES in Q11a: the cache mutates; native rules for `solve!` are Q6's | `ad_matrix.jl` records it as broken; `linsolve.md`'s matrix updated |
| 6 | `Picard(damping = Inf)` on a start that is already a root threw at `init`, where it converged before | right, intended (C3: checks at `init`) | documented in `init`'s docstring and `roots.md` | regressions 6 |
| 7 | `lib/ImplicitSolvers.jl/test/root_caches.jl` missing | right at the time (Mistral was writing it) | written | the file |

## Mistral's tests

All ten testsets written from the design note and the docstrings. Four bugs in the tests, none in the code:
`u === u1` asserted on the returned buffer, which the design leaves open (it depends on the parity of the
iteration count); `tanh.(buf, u)` twice instead of `buf .= tanh.(u)`; `ForwardDiff.gradient` of a
vector-valued nested derivative instead of `jacobian`. Fixed; the file then passed (26,304 tests).

## Not checked

The column driver's measurement (C7) is in the design note; `ColumnRoots` has only the interface. No second
reviewer (Gemini's quota is used up until about 2026-12-03). The Q12 budgets in this file cover host Float64 with
an `InPlace` residual only.
