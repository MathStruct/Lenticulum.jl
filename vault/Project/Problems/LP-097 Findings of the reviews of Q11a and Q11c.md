#problem

> **Status: closed (2026-11-27).** Q11a (the linear solver caches in ImplicitSolvers, implemented by
> Codex) and Q11c (the inference and EM caches in Mycelium and MyceliumLearning, implemented by
> Mistral), each reviewed by the other model. Ten findings right, each with a regression test that
> failed before its fix; one right and documented instead of changed; one right and kept as designed.
> The session's own reading found two defects in Q11c and a design point (the verbs are not re-exported).
> Related: [[Solver Caches]], [[Backlog Q Quality and Engineering]] (Q11).

> Sources: Codex (`gpt-6.2-sol`, `codex exec -s read-only`, its Julia probes in
> `~/.cache/lenticulum/q11c/codex-review.log`); Mistral Large (`vibe --agent review`, \$0, five probes in
> `../Lenticulum.jl-glm/scratch/q11a/`, a finished answer); the answers and the implementation reports in
> `../Lenticulum.jl-Review-2026-11-27/`.
> code: `lib/ImplicitSolvers.jl/src/linsolve.jl`, `lib/ImplicitSolvers.jl/ext/ImplicitSolversKrylovExt.jl`,
> `lib/Mycelium.jl/src/passing.jl`, `lib/Mycelium.jl/src/anderson.jl`, `lib/MyceliumLearning.jl/src/em.jl`

## Found by the session (reading the branches before review)

| # | finding | right? | what was done | test |
|---|---|---|---|---|
| S1 | Re-exporting CommonSolve's `solve` breaks user code that defines its own `solve` with `using Mycelium` (`lib/Lenticulum.jl/examples/regime_lines.jl`; Mistral reported it); VariationalDiffusion's examples, the tutorial `docs/literate/02_train.jl` and ImplicitSolvers' tests define one too | right | design decision C1 amended: `init`, `solve`, `solve!` are extended, not re-exported, in all three packages; `step!` stays exported from Mycelium (its own `step!` is now CommonSolve's) | the example's top-level `solve` loads; the suites |
| S2 | Inference `solve!` returned the new states without storing them, so a second `solve!` started from stale `st` | right (by reading) | `solve!` writes `st` back | `cache.st === st3` in Lenticulum's `test/solver_caches.jl`; it does not discriminate when `st` is an empty named tuple, as in the fixtures |
| S3 | The EM cache's SQUAREM buffers `θ0`, `r`, `v` were sized at `init`; a `reinit!` with parameters of another shape would write into wrong-sized buffers, and `_flatten_active` allocates anyway | right (by reading) | locals again, as in `fit_em`; C9 amended | finding 3's test below covers a changed tree |

## Codex's review of Q11c

| # | finding | right? | what was done | test |
|---|---|---|---|---|
| 1 | EM `reinit!` with `reset = true` throws `UndefVarError: reset!` | right | `reset!` imported | `test/em_cache.jl` "reinit! with reset = true" (errored before) |
| 2 | Lenticulum `test/solver_caches.jl`: a one-field named tuple without its comma, and a fresh cache compared without the pin the reused one kept | right | both fixed | the file passes (failed before) |
| 3 | `reinit!(cache; ps)` with a tree lacking a learnable key keeps the old keys; SQUAREM's flattening throws `FieldError` | right | the keys are recomputed when `reinit!` brings new parameters | `test/em_cache.jl` "a new parameter tree" (errored before) |
| 4 | An M-step that throws leaves the cache mid-iteration; a retry skips the M-step | right; the old `fit_em` had no state to leave | documented in `reinit!`'s docstring and `em.md`: `reinit!` after an error | none (documented behaviour) |
| 5 | The EM cache refuses a store that is not a `MessageStore`; `fit_em` accepted any | right | a type parameter for the store | `test/em_cache.jl` "a store of another type" (errored before) |
| 6 | `reinit!(reset = true)` keeps an `AndersonSchedule`'s restart count for the store (its history is cleared by the first sweep) | right | `_forget!` drops the schedule's per-store memory, for the inference and the EM cache | Mycelium `test/inference_cache.jl` (failed before) |
| 7 | `init` checks no keyword; `damping = 1` fails only at `solve!` (C3 says at `init`) | right | `_check_propagate`, shared by `propagate!` and `init` | Mycelium `test/inference_cache.jl` (four failed before) |
| 8 | The EM tests compare the cache with `fit_em`, which now calls the cache | right | the loop of before Q11c frozen in `lib/MyceliumLearning.jl/test/support/fit_em_reference.jl`; compared on Codex's fixture (24 cases, warm stores included) and on `em.jl`'s line mixture (accelerated and not, warm and cold) | `test/em_cache.jl`, Lenticulum `test/solver_caches.jl` (passed before: the cache was right, the test was not independent) |
| 9 | No SQUAREM buffers (C9 asks for them) | right about the note | kept as locals (S3); C9 amended | — |

## Mistral's review of Q11a

No defect in the in-house solvers. Its probes compared `solve!` and `linsolve` with the frozen reference
bitwise in 1,720 cases (GMRES with restarts, MINRES, `DenseSolve` LU and Cholesky; matrices, closures,
preconditioners on either side; `Float32`, `Float64`, `ComplexF64`), checked reuse, `reinit!`, aliasing,
warm starts and NaN injection, duals (nested, complex, the `FirstProduct` discovery path with a stateful
operator, the correction cache after `reinit!(A)`), the allocation budgets (0 bytes, `KrylovJL` too) and
the edges.

| # | finding | right? | what was done | test |
|---|---|---|---|---|
| F1 | `KrylovJL` with a dual right-hand side whose primal is nonfinite and a callable operator makes one product and reports `nfe = 1`; before the caches it returned at once with `nfe = 0` | right | the dual workspace checks the scale before its probe | `krylovjl.jl` "nonfinite dual right-hand side makes no product" (six failed before) |
| — | With $n = 0$, a `ComplexF64` matrix and a `Float64` `b`, the empty solution is now `ComplexF64` | right; an empty vector of the working type (C5) | kept | — |

## Also recorded

- Zygote cannot differentiate through the cached MINRES (it writes in place). It already could not
  through `DenseSolve` and GMRES; `ad_matrix.jl` lists it as broken. Native rules are Q6.
- Codex's sandbox had no GPU; the session ran `gpu/runtests.jl` (see the Q11 commit).
- An orphaned Lenticulum test process from the Q20 run (started 2026-11-26 00:26 in the Codex worktree,
  whose branch had since changed) was found running and stopped.
