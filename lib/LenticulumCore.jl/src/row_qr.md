#implementation

> A QR factorisation of whitened rows that follows edits: rows added and removed, offsets changed, coordinates clamped. It gives the minimiser, the log evidence and their adjoints, and says when an edit has cost rank.

> Sources: Dellaert and Kaess, *Square Root SAM*, §4 and Algorithm 1 (square-root information inference); the update rules and their thresholds are derived here. code: `row_qr.jl`, `../test/row_qr.jl`, `../../../bench/row_qr.jl`
>
> Bibliography: [[Bibliography#^dellaert2006sam|Dellaert & Kaess 2006]]
>
> Theory: [[Square-Root Factors and Gaussian Branches]] §2–§4
>
> Backlog: [[Backlog Done 2026-12|I45]] · [[RQ-026 Learning and Updating Square-Root Factors]] · [[LP-119 Findings of the review of I45]]

Implements: `RowQR`, `append_rows!`, `remove_rows!`, `set_offsets!`, `clamp_columns`, `clamped_offsets`, `solution`, `log_evidence`, `free_directions`, `solution_adjoint`, `log_evidence_adjoint`, and `LinearAlgebra.rank`. All internal: no factor or message path uses it yet.

## 1. What is stored

The energy is $c+\tfrac12\|Rx-d\|^2$ with $m$ rows and $n$ coordinates. `RowQR` keeps the rows and

$$
T^\top T=R^\top R,\qquad T^\top q=R^\top d,\qquad \|q\|^2+\rho^2=\|d\|^2 ,
$$

with $T$ upper triangular, $n\times n$. They come from a QR of $[R\ d]$ and hold at any rank. At full column rank $T\hat x=q$ and the residual norm is $\rho$, so the evidence is $-c-\rho^2/2+\tfrac n2\log2\pi-\sum_j\log|T_{jj}|$. The orthogonal factor is not stored.

## 2. The edits

- **Append $p$ rows.** Householder reflections retriangularise $T$ stacked on the new rows, $O(pn^2)$. A column that the new rows do not reach is skipped. This is valid at any rank, so an anchor can repair a deficient system.
- **Remove rows.** With $T^\top p=w$ and $\alpha^2=1-\|p\|^2$, plane rotations give the triangle of $T^\top T-ww^\top$ (LINPACK's downdate). $\alpha^2$ is the ratio of the determinants, and it is zero when the row carried a rank.
- **New offsets.** $T$ stays. $\hat x$ comes from the normal equations through $T$, corrected once with the stored rows; then $q=T\hat x$ and $\rho=\|R\hat x-d\|$, $O(mn)$.
- **Clamp.** Since $\|Rx-d\|^2=\|Tx-q\|^2+\rho^2$, clamping is done on the $n$ rows of the triangle and $\rho^2/2$ joins the constant. The base system may be deficient. New values at the same coordinates are new offsets of the clamped system.

## 3. When the cached triangle is given up

- **Drift.** Because $T^\top T-ww^\top\succeq\alpha^2T^\top T$, a relative error $\varepsilon$ of the precision grows to at most $\varepsilon/\alpha^2$. Each removal therefore updates the estimate $(\varepsilon+u\,\hat\kappa)/\alpha^2$ with the unit roundoff $u$ and the estimated condition number $\hat\kappa$ of $T$. At $\sqrt u$ the rows are refactored. The amplification is a bound; the rounding term $u\hat\kappa$ is an order of magnitude, so this is a heuristic and not a certificate.
- **Conditioning.** The corrected solve needs $\hat\kappa^2u\le10^{-2}$. Beyond it, a change of offsets and a removal refactor.
- **Rank.** Singular values of $T$ above `rtol` times the largest count, `max(m, n) * eps(T)` by default. A given `rtol` cannot go below that. The SVD is skipped where LAPACK's condition estimate (`cond(T, 1)`) is far from the threshold. The threshold is relative to the largest singular value, so a very large row can hide weak directions. After a removal, any rank that is not clearly full is decided on a refactored triangle.
- **Magnitude.** Entries above $\sqrt{\text{floatmax}}/2^{20}$ are refused, so products stay finite. Rows so small that squares underflow are refactored instead of solved through normal equations; an adjoint that overflows for them throws, also where the exact gradient is finite. Subnormal rows have only the few digits their format leaves.
- **Size.** Removing more than one row in 16 is a refactorisation, from the crossover below.

Below full rank `solution`, `log_evidence` and both adjoints throw with the rank found; `free_directions` spans the kernel. Null-space readouts are I46.

## 4. Measurements

`bench/row_qr.jl`, Ryzen 7 7800X3D, Julia 1.13.1, one BLAS thread, Float64, medians, times relative to refactoring the same rows with LAPACK:

| $n$ | $m$ | refactor | append 1 | remove 1 | offsets | clamp $n/2$ | solution adjoint | evidence adjoint | dense SVD |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 16 | 2.8 µs | 0.25 | 0.56 | 0.29 | 0.79 | 0.23 | 0.56 | 1.1 |
| 4 | 256 | 4.8 µs | 0.19 | 1.08 | 0.71 | 0.50 | 0.81 | 6.2 | 1.7 |
| 16 | 64 | 12.5 µs | 0.15 | 0.32 | 0.17 | 0.57 | 0.20 | 1.6 | 2.9 |
| 16 | 1024 | 57 µs | 0.04 | 0.33 | 0.22 | 0.11 | 0.29 | 4.6 | 3.7 |
| 64 | 256 | 119 µs | 0.08 | 0.17 | 0.09 | 0.23 | 0.13 | 2.9 | 4.8 |
| 64 | 2048 | 772 µs | 0.01 | 0.12 | 0.09 | 0.04 | 0.19 | 3.9 | 3.5 |

- **Appending** beat refactoring up to a quarter of the rows, the largest share tried. Single medians near or above 1 appeared in some runs, each time at another size, and did not repeat.
- **Removing** wins for few rows and more than about four coordinates, and breaks even near $p=m/16$. At $n=4$, $m=256$ it is slightly slower than refactoring, since a small QR is cheap.
- **Clamping** half of the coordinates does not depend on $m$. After a removal it costs one refactorisation more, because the triangle is made exact first.
- **The evidence gradient** with respect to the rows costs 1.6 to 6 refactorisations from $m=64$ on: it needs $RJ^{-1}$, one solve per row. In a training step it dominates, and saving the forward factorisation gains little.
- **Bytes** follow the same pattern (at $n=64$, $m=2048$: 1.1 MB to refactor, 2.8 kB to append, 74 kB to remove).

**Sliding window** ($n=8$, $m=64$, 5 000 times one row in and one out, checked every tenth against an SVD in Float64): largest relative error of the solution $1.0\cdot10^{-14}$ in Float64 and $6.6\cdot10^{-7}$ in Float32, of the evidence $2.8\cdot10^{-14}$ and $9.2\cdot10^{-6}$ (absolute). The drift estimate refactored 45 to 59 times in Float64 and 138 to 453 times in Float32, more often than these errors required.

**Fill.** On a chain of 512 scalars, closing the loop between the ends raises the nonzeros of the triangle from 1 023 to 1 533 when the columns run along the chain, and changes all 512 rows of the triangle. With the two ends ordered last the triangle has 1 533 nonzeros before and after, and only 2 rows change. Sparse QR from scratch has 1 023 and 1 533. An order from the middle outwards has 44 232. So the order that is best for one factorisation is not the best for the edit: it pays to order last what will be edited.

## 5. What it does not do

- The triangle is dense. Zeros are skipped by column but not stored compactly, so section 4's fill counts are not times.
- CPU `Float32`/`Float64` only. Duals and devices are refused by dispatch; the adjoints are given as functions, with no `rrule`.
- No limit on the evidence error is proven, see "Drift".
- The adjoint of the evidence treats $c$ as a constant.
