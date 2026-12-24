#implementation

> A QR factorisation of whitened rows that follows edits: rows added and removed, offsets changed, coordinates clamped. It gives the minimiser, the log evidence and their adjoints, and says when an edit has cost rank. Below full rank it still answers the questions that the rows determine.

> Sources: Dellaert and Kaess, *Square Root SAM*, §4 and Algorithm 1 (square-root information inference); the update rules and their thresholds are derived here. code: `row_qr.jl`, `../test/row_qr.jl`, `../../../bench/row_qr.jl`, `../../../bench/gauges.jl`
>
> Bibliography: [[Bibliography#^dellaert2006sam|Dellaert & Kaess 2006]]
>
> Theory: [[Square-Root Factors and Gaussian Branches]] §2–§4
>
> Backlog: [[Backlog Done 2026-12|I45, I46]] · [[RQ-026 Learning and Updating Square-Root Factors]] · [[LP-119 Findings of the review of I45]] · [[LP-120 Findings of the review of I46]]

Implements: `RowQR`, `append_rows!`, `remove_rows!`, `set_offsets!`, `clamp_columns`, `clamped_offsets`, `solution`, `log_evidence`, `free_directions`, `solution_adjoint`, `log_evidence_adjoint`, `least_norm_solution`, `determined`, `readout`, `readout_adjoint`, and `LinearAlgebra.rank`. All internal: no factor or message path uses it yet.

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

Below full rank `solution`, `log_evidence` and both adjoints throw with the rank found; `free_directions` spans the kernel, and section 6 says what can still be read.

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

## 6. Below full rank: readouts and gauges (I46)

Let $N$ span $\ker R$ and $P=I-NN^\top$. The minimisers are $x^++\ker R$ with $x^+=R^+d$. A readout $Cx$ has one value exactly when $CN=0$ ([[Latent Variables and Identifiable Answers]] §1). `determined` tests that row by row, `readout` returns the value or names the rows that see a free direction, and `least_norm_solution` returns $x^+$, whose coordinates depend on the chosen norm. All use the SVD of the triangle at the rank of section 3, and carry the magnitudes of $R$, $d$, $C$ and $\bar y$ as powers of two that are applied at the end, so that an extreme scale fails only where the result does.

**Gradients.** Let $\bar y$ be the gradient at $y=Cx$, $e=Rx^+-d$ and $w=(R^\top R)^+C^\top\bar y$. Then

$$
\bar d=Rw,\qquad \bar R=-e\,w^\top-(Rw)\,x^{+\top}.
$$

A change $\mathrm dR$ with $\mathrm dR\,N=0$ keeps the kernel, and $\bar R$ is the gradient along those. Another gauge replaces $x^+$ by $x^++N\alpha$ and $w$ by $w+N\beta$. That leaves $e$, $Rw$ and $\bar d$ alone and adds $-e\beta^\top N^\top-(Rw)\alpha^\top N^\top$ to $\bar R$, which $P$ removes. So every gauge has the same $\bar RP$, and `readout_adjoint` returns it. Weights and offsets of difference constraints only move along the kernel, so their gradients do not depend on the gauge. Entries of $R$ moved one by one do break it: there a readout that averages contradicting rows can jump, and no gradient exists (test "a change that breaks the kernel").

**No density.** A determined readout does not make $e^{-\|Rx-d\|^2/2}$ integrable, so `log_evidence` throws at any $C$. Two repairs give a number, and it is not the evidence of the chain:

- A pinned origin integrates over a slice. On the chain both ends give the same value, and the integral over the row space is smaller by $\tfrac12\log n$. Such constants depend on the choice of gauge, so they may be compared only between models with the same kernel and the same gauge.
- Damping gives a finite value that grows without limit as $\lambda\to0$: for small $\lambda$ by about $\tfrac12\log 100\approx2.30$ each time $\lambda$ falls by 100.

**Measured** (`bench/gauges.jl`; $x_{i+1}-x_i$ measured twice with different weights and noise; relative errors against a BigFloat solution, Float64, $n=32$; damping relative to $\sigma_1^2$, its strength held fixed in the gradients):

| way | differences | coordinates | $\bar d$ | $\bar R$ | $\bar RP$ |
|---|---:|---:|---:|---:|---:|
| null space | 1.8e-15 | 1.3e-15 | 3.0e-15 | 3.2e-15 | 3.2e-15 |
| pin the first | 1.5e-15 | 2.4 | 1.1e-15 | 1.9 | 5.5e-15 |
| pin the last | 4.9e-16 | 0.08 | 3.3e-16 | 0.32 | 1.3e-15 |
| damping $10^{-3}$ | 2.7e-2 | 5.6e-2 | 5.2e-2 | 0.16 | 0.16 |
| damping $10^{-6}$ | 3.0e-5 | 6.5e-5 | 7.3e-5 | 2.4e-4 | 2.4e-4 |

"Coordinates" is the distance to $x^+$, a convention and not an error of the pins. The bias of damping grows with the length of the chain, since the smallest nonzero eigenvalue shrinks: at $n=128$ and $10^{-6}$ the differences are off by 7e-4. In Float32 the null-space solve and the pins stay within 2e-6 in the differences up to $n=128$. Damping there cannot go below about $10^{-8}$, since at $10^{-10}$ the rank test counts the damped direction as free.

An anchor row $x_1=3$ restores full rank: the coordinates become $x^+-x^+_1+3$, and the differences stay to rounding. A second anchor that disagrees moves them (test "a chain, its gauges and its anchor").

**Cost** from a factorised chain to its differences, in µs (Float64, one BLAS thread; the two columns on the right are the gradient of the null-space readout and a bare SVD of $R$):

| $n$ | anchor | null space | pin | damping | gradient | SVD of $R$ |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.9 | 2.4 | 2.4 | 1.0 | 3.0 | 2.1 |
| 16 | 2.5 | 22 | 9.8 | 4.1 | 27 | 26 |
| 64 | 12 | 290 | 63 | 33 | 325 | 333 |
| 128 | 34 | 1158 | 200 | 194 | 1304 | 1464 |

The SVD dominates the null-space solve. If the kernel is known, as on a chain, pinning gives the same readouts about 5 times faster from $n=64$ on, and projecting its $\bar R$ with $P$ gives the same gradient. The SVD is for kernels that are not known in advance.

**Limits.** Whether a row sees the kernel is a numerical decision: relative to the row, a part up to $10n\,u\,\sigma_1/\sigma_r$ and at most $\sqrt u$ counts as rounding, with $u$ = `eps(T)`. So a readout that sees the kernel by less passes, and where the cap applies a determined one can be refused (a `@test_broken` in the tests). A raised `rtol` drops directions that are no kernel. The readout is then that of the truncated system, and `readout_adjoint` throws if a dropped singular value exceeds $\sqrt u\,\sigma_r$, because the formula above omits how the cut turns with the rows. Errors are relative to the largest entry of a vector, so components some 40 decades smaller can vanish in Float32. There is no gradient with respect to $C$, and no covariance of a readout. The kernel is recomputed by an SVD at each call.
