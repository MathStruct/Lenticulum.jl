#implementation

> Plain-Julia Cholesky factorisation, solves, inverse, log-determinant and triangular inverse for small CPU `Float32`/`Float64` matrices without OpenBLAS contention.

> Sources: code: `small_cholesky.jl`, `gaussian_belief.jl`, `device_arrays.jl`, `../ext/LenticulumCoreChainRulesCoreExt.jl`
>
> Backlog: [[Backlog Done 2026-12|Q28]] · [[Thread Safety]] · [[LP-112 Findings of the review of Q10a|LP-112]] · [[LP-116 Findings of the reviews of Q28|LP-116]]

Implements: `SmallCholesky{T}`, `_small_potrf_u!`, `_small_cholesky!`, `_small_cholesky`, `_small_cholesky_sym`, `_small_isposdef`, `_well_conditioned_cholesky`, and plain-Julia `\`, `ldiv!`, `inv`, `logdet`, `_triangular_inverse`, `_cholesky_pivots` and `_lower_matrix` for CPU `_SmallFloat = Union{Float32,Float64}` matrices up to `_SMALL_CHOLESKY_MAX = 24`.

## 1. Why it exists

In Q10a (`bench/lapack_contention.jl`, `bench/parallel_flooding.jl`), threading a flooding sweep over 8 cores capped near 2× even with `BLAS.set_num_threads(1)`: OpenBLAS's small LAPACK routines (`potrf!`, `potrs!`, `potri!`, `trtri!`) contend internally across Julia threads. On a 30 × 30 Gaussian grid at $d = 1$ on 8 threads, `potrf!`, `potri!` and `potrs!` accounted for over half of worker samples (1,705 of 3,020); at $d = 8$, ~45%. In a single-threaded Gibbs sweep (`bench/gibbs_profile.jl`, $d = 2$), `cholesky` was 8.1% and `_split_moments` 24.7% (it ran three Cholesky factorisations of the same precision per message: `isproper`, `belief_mean`, `belief_cov`).

## 2. Design

### Factor type

`SmallCholesky{T<:_SmallFloat}` holds `factors::Matrix{T}` (the upper-triangular Cholesky factor $U$ with $U^\top U = A$ stored in the upper triangle; the strict lower triangle is internal storage and unspecified) and `info::Int` (`0` on success, or the 1-based index of the first nonpositive or NaN pivot). Callers use `.U`, `.L`, `\`, `ldiv!`, `inv`, `logdet`, `issuccess`, `_triangular_inverse`, `_lower_matrix` and `_cholesky_pivots`.

- **Concrete return type across all sizes.** `_chol`, `_precision_factor` and `_symmetric_cholesky` return `SmallCholesky{T}` for every CPU `Matrix{T}` and `Symmetric{T,Matrix{T}}` (`T <: _SmallFloat`), both below and above `_SMALL_CHOLESKY_MAX`. Returning `Union{SmallCholesky{T}, Cholesky{T,Matrix{T}}}` would introduce union splits and JET regressions at callers that pass or return the factor. Above the threshold, `_small_potrf_u!` calls `cholesky!(Symmetric(A); check = false)` into the same `factors` buffer and scans `A[i, i] > 0` up to `info == 0 ? n : info - 1` so `NaN` pivots that OpenBLAS accepts still report their first failing index; `\`, `ldiv!`, `inv` and `_triangular_inverse` delegate through a zero-allocation `Cholesky(C.factors, 'U', C.info)` view (branching concretely on `Float64`/`Float32` in `_as_cholesky` and `inv` so JET stays clean).
- **Upper-triangular storage.** In Julia's column-major layout, Cholesky-$U$ has stride-1 contiguous inner loops for factorisation (`A[k, j] * A[k, i]`), forward and back substitution (`U[k, j] * x[k]`), single-buffer SPD inversion (`U⁻¹` in the upper triangle, then `M * M'` in place, mirrored for exact symmetry), and lower-triangular inverse `L⁻¹ = U⁻ᵀ`.
- **Untouched paths and mixed-device policy.** Non-`_SmallFloat` CPU matrices (ForwardDiff duals, `BigFloat`, `Complex`, `Rational`) stay on `LinearAlgebra.cholesky`. Device arrays (`AbstractGPUArray`, `DeviceSubMatrix`, `DeviceWrapped`, device `Diagonal`) stay on `LenticulumCoreGPUArraysCoreExt` / `LenticulumCoreCUDAExt` (`DeviceCholesky`). `SmallCholesky` `\` and `ldiv!` reject device right-hand sides with `ArgumentError` (avoiding GPU scalar indexing), while `_symmetric_solve(host_A, device_b)` adapts `A` onto `b`'s device via `_on_device`.
- **Aliasing guard.** `ldiv!(C, b)` rejects right-hand sides whose backing storage overlaps `C.factors` via `_shares_storage` (iteratively unwrapping `parent`, then checking `DenseArray` byte-range overlap so views, `vec`, `reshape` and views of reshaped arrays are all caught without calling non-public `Base.mightalias`).
- **Symmetry and near-singularity guards in `_symmetric_*`.** `_symmetric_solve` and `_symmetric_logdet` check `LinearAlgebra.issymmetric(A)` on plain `Matrix` inputs before attempting Cholesky (so rectangular or asymmetric inputs keep exact `A \ b` / `logdet(A)` semantics). All three helpers (`_symmetric_solve`, `_symmetric_logdet`, `_symmetric_inv`) check scale-invariant `_well_conditioned_cholesky(C, A)` ($U_{ii} > \sqrt{4n\,\varepsilon_T}\sqrt{A_{ii}}$ for every $i$), falling back to `A \ b` / `logdet(A)` / `Matrix(inv(Symmetric(A)))` on rank-deficient or severely ill-conditioned inputs (avoiding false SPD solves when a singular matrix rounds to a tiny positive pivot). `_symmetric_inv` returns a concrete `Matrix{T}` on both paths. Note: if a caller passes an unstructured `Matrix` that happens to be symmetric at the primal point directly to `_symmetric_solve(A, b)` with $w \neq b$, Zygote differentiates the symmetric Cholesky factorisation (symmetrising the off-diagonal gradient) whereas ForwardDiff on `Matrix{Dual}` takes the generic `A \ b` fallback; symmetric parameterisations agree.
- **Properness checks and midpoint rounding.** `_small_isposdef` and `_precision_isproper` allocate 0 bytes for $n \le 2$ and run `_small_potrf_u!` up to `_SMALL_CHOLESKY_MAX`. `_symmetrise_upper` and `_precision_isproper` at $n = 2$ share a sign-aware midpoint (`a + (b - a) / 2` for same-sign entries, `(a + b) / 2` for opposite-sign entries, avoiding overflow on `(floatmax, -floatmax)` while keeping equal subnormals exact) and `a12 / sqrt(a11)` pivot arithmetic, so properness checks agree with factorisation. `_symmetric_part` keeps `A .+ (A' .- A) ./ 2` for bitwise agreement with `test/i18.jl`.
- **Extreme scales and NaN pivots.** `n == 1` inverse computes `inv_u = inv(U[1, 1]); inv_u * inv_u` and solves compute `(b[1] / u) / u` to avoid squaring overflow near `floatmax(T)` while preserving overflow on subnormal inverses. Pivot checks use `s > zero(T)`, rejecting `NaN` pivots as well as nonpositive ones on both sides of `_SMALL_CHOLESKY_MAX`.
- **Numerical difference vs OpenBLAS.** Plain-Julia summation and division round differently from OpenBLAS's blocked kernels in the last ULPs, so CPU float outputs can differ in the last bits from LAPACK; serial and threaded runs execute the same loops and remain bitwise equal.

### Measured crossover threshold (`_SMALL_CHOLESKY_MAX = 24`)

Measured on AMD Ryzen 7 7800X3D (Julia 1.13.1, `BLAS.set_num_threads(1)`, 1 vs 8 threads, sampled dimensions $d \in \{1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64\}$; Float64 shown below):

| $d$ | `potrf` 1t (LAP/Jul) | `potrf` 8t (LAP/Jul) | `solve_v` 1t | `solve_v` 8t | `inv` 1t | `inv` 8t | `trtri` 1t | `trtri` 8t |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 56 / 15 ns | 164 / 9 ns | 89 / 14 ns | 326 / 10 ns | 71 / 13 ns | 278 / 13 ns | 34 / 14 ns | 15 / 13 ns |
| 2 | 62 / 14 ns | 183 / 8 ns | 99 / 20 ns | 331 / 11 ns | 82 / 13 ns | 317 / 11 ns | 79 / 18 ns | 195 / 31 ns |
| 8 | 194 / 108 ns | 256 / 39 ns | 161 / 98 ns | 391 / 36 ns | 336 / 187 ns | 447 / 63 ns | 245 / 168 ns | 253 / 58 ns |
| 16 | 654 / 364 ns | 559 / 223 ns | 313 / 201 ns | 489 / 36 ns | 1316 / 900 ns | 752 / 330 ns | 1050 / 877 ns | 449 / 235 ns |
| 24 | 1036 / 760 ns | 504 / 201 ns | 480 / 352 ns | 543 / 52 ns | 2687 / 2139 ns | 720 / 571 ns | 2486 / 2080 ns | 761 / 477 ns |
| 32 | 2014 / 1648 ns | 956 / 392 ns | 693 / 418 ns | 539 / 470 ns | 4542 / 4092 ns | 1145 / 770 ns | 4347 / 3481 ns | 1099 / 870 ns |
| 48 | 5652 / 3781 ns | 1062 / 739 ns | 1300 / 655 ns | 586 / 244 ns | 10194 / 11627 ns | 2137 / 1885 ns | 10176 / 8225 ns | 1713 / 1479 ns |

For Float32, single-thread `inv` crossed over between $d = 24$ (2392 vs 2158 ns) and $d = 32$ (4084 vs 4355 ns). `_SMALL_CHOLESKY_MAX = 24` is selected from these sampled workloads so plain Julia leads on all sampled single-RHS and inverse dimensions through $d = 24$. Matrix right-hand sides `C \ B` (`m = size(B, 2)`) run in plain Julia for `n <= 4 || (n <= 24 && m <= 24)` and delegate wider RHS matrices (`5 <= n <= 24` with `m > 24`, or `n > 24`) to BLAS3 `trsm`.

## 3. Reverse-mode AD (`LenticulumCoreChainRulesCoreExt`)

Because `_small_potrf_u!`, `_small_potrs_*`, `_small_potri_u` and `_small_trtri_l` mutate buffers in place, `LenticulumCoreChainRulesCoreExt` defines analytic `ChainRulesCore.rrule` methods for `_small_cholesky_sym`, `_small_cholesky` (`Matrix` and `Symmetric`), `\`, `inv`, `logdet`, `_triangular_inverse`, `_lower_matrix`, `_cholesky_pivots` and `getproperty` on `SmallCholesky`, and marks `_small_isposdef`, `_precision_isproper` and `_well_conditioned_cholesky` `@non_differentiable`. Both plain-Julia ($n \le 24$) and LAPACK-delegated ($n > 24$) dimensions share these rules. The factorisation pullbacks return `ZeroTangent()` on inactive zero/`nothing` cotangents and throw `PosDefException` if an active cotangent reaches a failed (`check = false`) factor; `_dense_cotangent` unwraps structural triangular and adjoint/transpose `Tangent`s (including empty `Tangent{...}()`); and `\` projects RHS cotangents via `ProjectTo`.

Removing `try`/`catch` on `_chol`/`_improper_check` and LAPACK `dpotri` on small CPU matrices also unblocked 16 previously `@test_broken` Enzyme and Mooncake rows in `Mycelium/test/ad_matrix.jl` (7) and `Lenticulum/test/ad_matrix.jl` (9).

## 4. Call sites wired beyond `LenticulumCore`

- `Mycelium`: `plates.jl` (`_small_cholesky!`, `_small_isposdef` in `_ep_sites`), `gaussian.jl` (`_ep_posdef`), `overlay.jl` (`_symmetric_cholesky`).
- `Lenticulum`: `constraint.jl` (`_small_cholesky!` in `_block_moments_each` and `_linear_block_loop`), `gaussian.jl` (`_split_moments` now uses `LenticulumCore._mean_cov` to avoid factorising $\Lambda$ twice), `switching.jl` (`switch_overlaps`), `regime.jl` (`initialparameters`).

## 5. End-to-end measurements (quiet machine, 2026-12-21, Ryzen 7 7800X3D)

- **Threaded flooding (`bench/parallel_flooding.jl`, 8 threads, `BLAS.set_num_threads(1)`):** 0 LAPACK samples left on the 8-thread profile; on $30 \times 30, d = 1$, serial rises $72.7 \to 91.4$ sweeps/s and dynamic $118.1 \to 304.6$ sweeps/s ($1.62\times \to 3.33\times$, $2.58\times$ faster); on $100 \times 100, d = 1$, dynamic $9.30 \to 17.18$ sweeps/s ($1.91\times \to 2.94\times$); on $30 \times 30, d = 8$, serial $32.0 \to 40.1$ and dynamic $66.8 \to 123.3$ sweeps/s ($2.09\times \to 3.08\times$). Full 1/2/4/8-thread table in `lib/Mycelium.jl/src/passing.md`.
- **Single-threaded Gibbs (`bench/gibbs_profile.jl`, $d = 2$):** incremental sweep drops $0.57 \to 0.46\text{ ms}$ ($T = 25$), $1.15 \to 0.90\text{ ms}$ ($T = 50$), $2.24 \to 1.84\text{ ms}$ ($T = 100$), and $4.54 \to 3.83\text{ ms}$ ($T = 200$, vs Q27), with $-19\%$ bytes at every $T$; `cholesky` drops from $8.1\%$ to $0.0\%$ of samples and `_split_moments` from $20.1\%$ to $10.3\%$ at $T = 200$. Full table in `lib/Mycelium.jl/src/sampling.md`.

## 6. Tests

`lib/LenticulumCore.jl/test/small_cholesky.jl` (1,502 assertions): random SPD oracle against LAPACK across $n \in \{0, 1, 2, 3, 4, 8, 16, 24, 25, 32\}$ in `Float64` and `Float32` (values, symmetry, active triangle, symmetric helpers and indefinite fallback), error paths and extreme scales, zero-allocation properness checks at $n = 1, 2$, RHS promotion including ForwardDiff duals, Zygote rules against ForwardDiff with non-symmetric cotangents below and above threshold, JET `@test_opt`, multi-threaded bitwise determinism, and all Codex/Claude review regressions ([[LP-116 Findings of the reviews of Q28|LP-116]]).
