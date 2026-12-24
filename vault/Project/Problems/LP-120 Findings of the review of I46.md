#problem

> **Status: closed (2026-12-23).** I46 (readouts of a rank-deficient `RowQR`, and the gauges of a chain) was written by Claude Opus 5.6 and reviewed read-only by Codex `gpt-6.2-sol` with Julia probes. The findings concern raised rank thresholds, the test of determinedness and extreme magnitudes. Fixed with regression tests, or recorded as limits.
> Only one other model family reviewed it, as for I45: Daniel asked to keep the other tools' budgets (2026-12-23).
> Related: [[Backlog Done 2026-12]] (I46), [[row_qr]] §6, [[LP-119 Findings of the review of I45]], [[RQ-026 Learning and Updating Square-Root Factors]].

> Sources: the review (2026-12-23). Code: `lib/LenticulumCore.jl/src/row_qr.jl`, `lib/LenticulumCore.jl/test/row_qr.jl` (testset "findings of the review (LP-120)"), `bench/gauges.jl`.

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | With a raised `rtol` the gradient in the rows is wrong: a direction dropped with a nonzero singular value turns with the rows | yes | `readout_adjoint` throws when a dropped singular value exceeds `sqrt(eps(T))` times the smallest kept one |
| 2a | A readout that sees the kernel by less than the tolerance passes, and rows of zeros raised the tolerance | yes | the tolerance no longer depends on the number of rows. That tiny components pass is the meaning of a tolerance: documented |
| 2b | A determined readout is refused when two rows are almost parallel ($\sigma_1/\sigma_r\approx10^9$) | yes, not fixed | the cap refuses where the kernel is too uncertain: documented, `@test_broken` |
| 2c | For a subnormal readout row the product with the kernel underflows, and it passes | yes | each row is scaled first |
| 3 | A solution that overflows gave `NaN`, also in finite readouts; an adjoint underflowed to zero on the way | yes | the readout is applied before dividing; an overflow throws; the adjoint is scaled by $\sigma_1$ |
| 4 | The benchmark's damping gradients hold the damping fixed though it scales with the rows, and its timing labels mixed solves with factorisations | yes | said in the output and the note; relabelled, each way now timed to the same readout |
| 5 | At a tie with the threshold, `svdvals` and `svd` can count different ranks | yes, harmless | the stored rank is used throughout, as before |

The recheck (same reviewer) confirmed the fixes of 1, 2 and 5 and found:

| # | finding | right? | what was done |
|---|---|---|---|
| 6 | The fix of 3 in `readout` moved the overflow and underflow to other inputs | yes | magnitudes are carried as powers of two and applied at the end; tested with $R$, $d$, $C$ and $\bar y$ scaled by up to $2^{\pm400}$ |
| 7 | The same in the adjoint of the rows | yes | as 6 |
| 8 | The evidence under damping grows by $\tfrac12\log100$ per factor of 100 only for small damping | yes | the note says so |

A second, short recheck confirmed 6 to 8 and found two limits, not fixed and recorded in [[row_qr]] §6:

| # | finding | right? | what was done |
|---|---|---|---|
| 9 | Offsets $10^{12}$ and $10^{-35}$ on independent coordinates in Float32: the small component comes out as 0 | yes, not fixed | one scale per vector: errors are relative to the largest entry, as for any such solve |
| 10 | Two terms below half the smallest subnormal round to 0 one by one, where their sum would not | yes, not fixed | one unit of the smallest number |
