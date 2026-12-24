#problem

> **Status: closed (2026-12-23).** I45 (the QR of whitened rows kept up to date under edits) was written by Claude Opus 5.6 and reviewed read-only by Codex `gpt-6.2-sol` with Julia probes, then rechecked. All nine findings were right. They concern extreme magnitudes, ranks at the threshold and one refused call that changed the cache. Fixed, each with a regression test.
> Only one other model family reviewed it, where the shared policy asks for two on numerical code: Daniel asked to keep the other tools' budgets (2026-12-23).
> Related: [[Backlog Done 2026-12]] (I45), [[row_qr]], [[RQ-026 Learning and Updating Square-Root Factors]].

> Sources: the review and its recheck (2026-12-23). Code: `lib/LenticulumCore.jl/src/row_qr.jl`, `lib/LenticulumCore.jl/test/row_qr.jl` (testset "findings of the review (LP-119)").

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | Appending rows near `floatmax` stored them, then threw inside LAPACK, leaving `NaN` in the triangle | yes | entries above `sqrt(floatmax(T)) / 2^20` are refused before anything is stored |
| 2 | The Householder step overflowed for subnormal rows (a reciprocal) and for rows near `floatmax` | yes | divides instead; the bound of 1 |
| 3 | New offsets went through normal equations whose products overflow or underflow | yes | the bound of 1; pivots whose squares underflow refactor instead |
| 4 | Adjoints of tiny or huge rows came out `NaN` or `Inf` | yes | huge: the bound of 1. Tiny: an adjoint that is not finite throws and says why, though the exact one can be finite |
| 5 | With `rtol = 0` a single row counted as rank two, through roundoff | yes | `rtol` is never below `max(m, n) * eps(T)` |
| 6 | After a removal, a singular value equal to the threshold was counted differently than by a fresh QR | yes | unless the rank is clearly full, a removal refactors |
| 7 | Clamping no columns changed the rank, since the default threshold follows the number of rows | yes | the clamped system inherits the threshold in force |
| 8 | $\rho^2/2$ overflowed for one huge offset | yes | the bound of 1 |
| 9 | A clamp refused for its arguments had already refactored the base system | yes | arguments are checked first |
| gap | No test compared rank and both adjoints with a dense SVD after every random edit | yes | `check` does, and also against a fresh `RowQR`; a new testset compares the rank with exact rational elimination over random edits of small integer rows |

The recheck (same reviewer) confirmed 1 and 5 to 8, and found:

| # | finding | right? | what was done |
|---|---|---|---|
| 10 | The bound of 1 also refused rows and offsets that a clamp derives from admissible ones, after refactoring the base | yes | derived rows are not bounded again; derived offsets have a wider bound, checked before the base changes |
| 11 | Replacement offsets of $10^{-200}$ on a row of $10^{-140}$ gave 0 for $10^{-60}$ | yes | offsets are scaled by their largest entry before the normal equations |
| 12 | Two rows equal to the smallest subnormal give 3 for 1 | yes, not fixed | such a number has one bit; recorded as a limit in [[row_qr]] |

The fixes of 10 and 11 were not sent back for another review; their tests are in the same testset.

Found by the session's own benchmark before the review: the evidence adjoint formed an $m\times m$ product, and each removed row estimated the condition number again. Both changed; numbers in [[row_qr]].
