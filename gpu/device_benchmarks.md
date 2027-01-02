# Device benchmarks (Q8)

> What the device paths cost on a CUDA GPU, from `gpu/benchmarks.jl`, run once on 2026-11-25: NVIDIA
> GeForce RTX 3080 (CUDA runtime 13.4), AMD Ryzen 7 7800X3D, Julia 1.13.1, one Julia thread, 4 BLAS
> threads. Medians of BenchmarkTools samples, each ending in `CUDA.@sync`. One machine, one run: the
> ratios are what to read, not the last digit. The full output is in
> `~/.cache/lenticulum/gpu/benchmarks-2026-11-25-2020.md` on that machine.

> Sources: code: `gpu/benchmarks.jl`, `lib/LenticulumCore.jl/ext/LenticulumCoreCUDAExt.jl`,
> `lib/LenticulumCore.jl/ext/LenticulumCoreGPUArraysCoreExt.jl`, `lib/ImplicitSolvers.jl/src/linsolve.jl`

## What it shows

1. **The factors gain nothing from a GPU at the sizes they have.** Inference on a Kalman chain of 10 steps
   is 160× slower on the device at dimension 2, 46× at 16, 9.5× at 64 and 2.9× at 256 (Float64; Float32
   1.08× at 256). Each message is a handful of small kernels and a few synchronisations, about 20 µs
   each, against a CPU message of a few µs. A GPU pays only when many factors' messages are batched into
   one kernel, as plates do (timed on 2026-12-31, "Plates" below), or when single factors are hundreds wide.
   The device path is for keeping data where a neural factor or a diffusion model already has it, not
   for speed. The device means agree with the CPU's to 6e-16.
2. **cuSOLVER is the right factorisation on CUDA.** The generic kernel (one kernel and one pivot read
   per column) is 3–36× slower than cuSOLVER's `potrf` from n = 8 on, and its triangular solves 2–29×
   slower than cuBLAS's `trsm`. At n = 2 the generic kernel is faster (38 against 48 µs), because the
   CUDA extension spends one reduction (about 13 µs) on checking the pivots for NaN, which cuSOLVER does
   not report and the generic kernel does. Only from n ≈ 512 (Float32) or 2048 (Float64; the RTX 3080 has little
   FP64 throughput) does the GPU beat LAPACK on the CPU.
3. **A synchronisation costs 5–15 µs.** One `_entry` read (a one-element reduction copied to the host) is
   5 µs, a `dot` 15 µs, a broadcast kernel 7 µs. So Q7's 57 `_entry` call sites cost 5 µs per read: small
   next to the 20–50 µs of a factorisation, and none of the measured paths is dominated by them. Rewriting
   them as reductions (Q20) is not worth it for speed.
4. **GMRES on the device is bound by its synchronisations.** ImplicitSolvers' GMRES reads two `dot`s per
   basis vector per step to the host (`H` and `g` live on the host): 0.28 ms per iteration at n = 256
   in Float32, 0.49 ms in Float64; Krylov.jl's GMRES 0.16 and 0.26 ms. The device is slower than the CPU
   up to n = 1024 (9–83×) and
   faster from n = 4096 (Float64: 0.77× in-house, 0.54× Krylov.jl). `DenseSolve` factorises on the host
   by design (`_dense_matrix`, `_host_array` in `linsolve.jl`), so its device time is the CPU's plus the
   copies.

## Tables

Cholesky factorisation and solve with 4 right-hand sides, µs:

| T | n | generic factor | cuSOLVER factor | CPU factor | generic solve | cuBLAS solve | CPU solve |
|---|---|---|---|---|---|---|---|
| Float32 | 2 | 37.7 | 48.0 | 0.1 | 21.0 | 20.9 | 0.2 |
| Float32 | 8 | 159.9 | 48.8 | 0.2 | 67.4 | 21.1 | 0.3 |
| Float32 | 32 | 656.9 | 57.0 | 1.6 | 254.4 | 22.5 | 1.4 |
| Float32 | 128 | 2674.4 | 120.5 | 38.3 | 1009.4 | 43.5 | 9.5 |
| Float32 | 512 | 11287.6 | 401.0 | 620.5 | 4217.8 | 144.8 | 80.8 |
| Float32 | 2048 | 80813.7 | 2268.7 | 10750.9 | 17975.9 | 635.3 | 1856.7 |
| Float64 | 2 | 37.6 | 49.7 | 0.1 | 22.8 | 24.2 | 0.2 |
| Float64 | 8 | 159.9 | 53.6 | 0.2 | 74.7 | 31.2 | 0.4 |
| Float64 | 32 | 651.2 | 74.0 | 1.6 | 321.9 | 66.9 | 1.6 |
| Float64 | 128 | 2659.9 | 273.1 | 56.8 | 1050.2 | 258.0 | 10.5 |
| Float64 | 512 | 11603.4 | 1144.0 | 564.0 | 4453.2 | 1212.4 | 136.0 |
| Float64 | 2048 | 109443.5 | 16513.0 | 18211.1 | 19129.8 | 1966.5 | 1859.4 |

Synchronisation and transfer, µs (n = 16 / 4096 / 1,048,576 Float64):

| operation | 16 | 4096 | 1,048,576 |
|---|---|---|---|
| `_entry` (one entry to the host) | 5.1 | 5.2 | 5.1 |
| `dot` (reduction to the host) | 15.5 | 15.5 | 42.2 |
| broadcast `x .+ y` | 7.3 | 7.3 | 44.8 |
| host → device copy | 4.4 | 8.2 | 361.6 |
| device → host copy | 5.2 | 7.7 | 402.4 |

Inference on a Kalman chain, `infer!` with `tree_schedule`, 10 steps, ms:

| d | CPU Float64 | CUDA Float64 | CUDA Float32 | CUDA64 / CPU |
|---|---|---|---|---|
| 2 | 0.13 | 20.80 | 18.11 | 160 |
| 16 | 0.46 | 21.49 | 18.71 | 46 |
| 64 | 4.84 | 46.11 | 22.86 | 9.5 |
| 256 | 72.69 | 209.12 | 78.21 | 2.9 |

Linear solves `linsolve(A, b, alg)`, $A = I + R/(3\sqrt n)$, ms (12 iterations in Float32, 19 in Float64):

| T | n | algorithm | CPU | CUDA | CUDA / CPU |
|---|---|---|---|---|---|
| Float32 | 256 | GMRES | 0.047 | 3.332 | 70.9 |
| Float32 | 256 | KrylovJL(:gmres) | 0.032 | 1.875 | 59.0 |
| Float32 | 1024 | GMRES | 0.240 | 3.466 | 14.5 |
| Float32 | 1024 | KrylovJL(:gmres) | 0.219 | 1.981 | 9.0 |
| Float32 | 4096 | GMRES | 2.613 | 4.665 | 1.79 |
| Float32 | 4096 | KrylovJL(:gmres) | 2.558 | 3.213 | 1.26 |
| Float64 | 256 | GMRES | 0.113 | 9.346 | 82.7 |
| Float64 | 1024 | GMRES | 0.701 | 10.363 | 14.8 |
| Float64 | 4096 | GMRES | 18.667 | 14.315 | 0.77 |
| Float64 | 4096 | KrylovJL(:gmres) | 17.556 | 9.407 | 0.54 |
| Float64 | 4096 | DenseSolve | 205.1 | 215.4 | 1.05 |

## Second run (2026-12-24)

The same script on the same machine at `ffeaf511c`, with nothing else running. The tables above are the first run. The full output is
in `~/.cache/lenticulum/gpu/benchmarks-2026-12-24-1157.md` on that machine.

Inference on the Kalman chain, ms:

| d | CPU Float64 | CUDA Float64 | CUDA Float32 | CUDA64 / CPU |
|---|---|---|---|---|
| 2 | 0.08 | 20.82 | 17.52 | 259 |
| 16 | 0.26 | 22.39 | 18.70 | 85 |
| 64 | 4.20 | 50.28 | 23.31 | 12.0 |
| 256 | 74.67 | 225.05 | 82.48 | 3.0 |

The device times are mostly within 10% of the first run. The CPU is faster at d = 2 and 16, which fits the small Cholesky kernels of Q28
(used up to n = 24). The conclusions above stand. Float64 GMRES at n = 4096 is 0.85× (Krylov.jl 0.56×) of the CPU's time.

**CPU, before and after Q28.** `benchmark/compare.jl`, `8e3564993` against `ffeaf511c`, one Julia thread, two runs of the warm suite: the
Gaussian message takes 0.36× the time, the Gaussian mean and log partition 0.54–0.58×, Kalman tree inference and free energy
0.77–0.79×, the steady grid sweep 0.80–0.82×, the chain gradients 0.70–0.85×.

`regime/plate_fit_em` takes 1.20× and 1.23× in the full suite, but 0.97× alone and 0.92–1.00× after the cases of Lenticulum, MyceliumLearning
or Mycelium only. **The time goes into Julia's method lookup, not into the plate code** (profile with native frames, same day). Median of one call, ms:

| in a fresh process, after the cases of | before Q28 | after Q28 |
|---|---|---|
| nothing | 1.80 | 1.74 |
| ImplicitSolvers | 1.76 | 1.72 |
| LenticulumCore | 1.83 | 1.75 |
| MyceliumLearning | not run | 1.89 |
| Mycelium and MyceliumLearning | not run | 2.83 |
| these four packages | 2.09 | 2.79 |
| the four packages loaded, their cases not run | 1.75 | 1.73 |

A full garbage collection changes nothing. Per call, the lookup of methods at run time (`jl_lookup_generic_`) takes 0.60 ms alone and 1.56 ms after the four packages,
of which 0.81 ms is a search in the cache of signatures already seen (`lookup_leafcache`); before Q28 it is 0.66 and 0.84 ms. The plate path dispatches at run time often,
so its time depends on what else the process has run. Why this cache is slower to search after Q28 was not examined; collisions in its hash table would explain it. For a
user the case alone counts, and there Q28 costs nothing. Fewer dispatches at run time in the plate path are row Q52 of the backlog. The scripts are `after.jl` and `profile.jl` in
`~/.cache/lenticulum/plate-1224/` on that machine.

`regime/mstep` gave 1.17× and 0.68× in the full suite and 0.98× alone, so its value there
is not reliable.

## Plates (I32, 2026-12-31)

> `gpu/plates.jl`, the machine of the first run, CUDA runtime 13.5, one Julia thread, 4 BLAS threads, nothing else running. Medians of 5 to 200
> samples, each ending in a synchronisation; the quartiles and all sizes are in `~/.cache/lenticulum/gpu/plates-2026-12-31-1908.md` on that machine.
> Two full runs: the GPU's medians differ by at most 14 %, the CPU's by up to a factor of 2 (few samples at large n, garbage collection).

**Does the time of a block message grow with the number of replicas n?** It depends on what the replicas share.

- **One precision for all replicas, data in one matrix (`InputFactor`): no more kernels, and nearly flat in time.** The number of kernels, reads and copies per message is the same for
  10, 100 and 1000 replicas, up to one kernel. From n = 10 to 1000 a message takes 0.96 to 1.11 times as long, to 10⁴ 1.1 to 1.5 times, to 10⁵ (factor analysis only) 1.8 to 3.0 times.
- **A precision per replica: yes, in proportion to n.** The GPU is then slower than one CPU thread at every size measured, by a factor of 9 to 670.
- **A `DataFactor` per replica: yes**, one kernel per replica to gather the points, about 1.8 µs each. At 10⁴ replicas and d = 8 this is most of the sweep, 18.6 ms against 0.73 ms with `InputFactor`.

### Shared precision

One sweep, CPU / CUDA, ms. `fa` is factor analysis (x of dimension d, z of dimension d ÷ 2, 6 messages), `chains` are Kalman chains of 4 steps (30 messages).

Factor analysis:

| T | d | n = 10 | n = 1000 | n = 10⁴ | n = 10⁵ |
|---|---|---|---|---|---|
| Float32 | 2 | 0.00904 / 0.585 | 0.0292 / 0.582 | 0.199 / 0.673 | 1.85 / 1.08 |
| Float32 | 8 | 0.0108 / 0.595 | 0.0711 / 0.606 | 0.284 / 0.692 | 2.63 / 1.17 |
| Float32 | 32 | 0.0288 / 0.623 | 0.106 / 0.677 | 0.684 / 0.725 | 7.07 / 1.23 |
| Float32 | 64 | 0.0968 / 0.712 | 0.221 / 0.762 | 1.37 / 0.87 | 14.1 / 1.81 |
| Float64 | 2 | 0.0101 / 0.624 | 0.0308 / 0.625 | 0.199 / 0.715 | 1.87 / 1.29 |
| Float64 | 8 | 0.0111 / 0.654 | 0.0428 / 0.693 | 0.274 / 0.76 | 2.76 / 1.52 |
| Float64 | 32 | 0.0511 / 0.841 | 0.13 / 0.879 | 0.852 / 1.02 | 9.51 / 2.6 |
| Float64 | 64 | 0.126 / 1.33 | 0.285 / 1.37 | 1.77 / 1.64 | 32.5 / 4.51 |

Chains:

| T | d | n = 10 | n = 1000 | n = 10⁴ |
|---|---|---|---|---|
| Float32 | 2 | 0.0553 / 4.88 | 0.256 / 4.77 | 1.86 / 5.41 |
| Float32 | 8 | 0.0733 / 4.74 | 0.352 / 5.22 | 2.57 / 5.58 |
| Float32 | 32 | 0.393 / 5.06 | 1.4 / 5.31 | 10.5 / 5.75 |
| Float32 | 64 | 1.38 / 5.94 | 3.39 / 6.2 | 24.6 / 7.2 |
| Float64 | 2 | 0.0592 / 5.37 | 0.279 / 5.21 | 2 / 5.9 |
| Float64 | 8 | 0.0784 / 5.36 | 0.458 / 5.6 | 3.51 / 6.67 |
| Float64 | 32 | 0.484 / 7.6 | 1.87 / 8.11 | 15.2 / 14.9 |
| Float64 | 64 | 1.75 / 13 | 4.85 / 13.6 | 95.1 / 29.5 |

The GPU overtakes one CPU thread between 10⁴ and 10⁵ replicas for d ≤ 8, near 10⁴ for d = 32 and for factor analysis with d = 64, and between 10³ and 10⁴ for chains with d = 64. Below that its fixed cost decides, 0.6 ms or more for a sweep of 6
messages and about 5 ms for one of 30. One message alone, CUDA, ms:

| message | T | d | n = 10 | 1000 | 10⁴ | 10⁵ |
|---|---|---|---|---|---|---|
| fa, `lik → z` | Float32 | 8 | 0.337 | 0.324 | 0.361 | 0.608 |
| fa, `lik → z` | Float32 | 64 | 0.421 | 0.436 | 0.468 | 0.954 |
| fa, `lik → z` | Float64 | 8 | 0.352 | 0.369 | 0.413 | 0.978 |
| fa, `lik → z` | Float64 | 64 | 0.915 | 0.934 | 1.12 | 2.72 |
| chains, `lik → x` | Float32 | 8 | 0.324 | 0.36 | 0.475 | – |
| chains, `lik → x` | Float32 | 64 | 0.396 | 0.434 | 0.545 | – |
| chains, `lik → x` | Float64 | 8 | 0.363 | 0.391 | 0.536 | – |
| chains, `lik → x` | Float64 | 64 | 0.889 | 0.917 | 1.33 | – |

### What a replica has of its own

One sweep, d = 8, Float32, CPU / CUDA, ms. In "precision" the prior covariance differs per replica:

| | n = 10 | 100 | 1000 | 10⁴ |
|---|---|---|---|---|
| fa, shared | 0.0116 / 0.634 | 0.0144 / 0.624 | 0.0423 / 0.636 | 0.279 / 0.731 |
| fa, data | 0.0118 / 0.643 | 0.0153 / 0.818 | 0.0489 / 2.46 | 0.365 / 18.6 |
| fa, precision | 0.0142 / 2.32 | 0.0371 / 18.4 | 0.27 / 180 | 3.15 / 1840 |
| chains, precision | 0.127 / 28.4 | 0.641 / 222 | 6.82 / 2310 | – |

Equal priors given as separate arrays cost the same as one prior, since the builder keeps identical factors as one object (Q56).

### Kernels and copies

Kernels / copies to the host / copies to the device of one message, d = 8, Float32, from the device's trace (`CUDA.@profile`). A copy to the host waits for the device.
Copies within the device and `memset`s are not counted.

| message | n = 10 | n = 100 | n = 1000 |
|---|---|---|---|
| shared precision, `lik → z` | 39 / 5 / 25 | 39 / 5 / 25 | 39 / 5 / 25 |
| shared precision, `dyn → x` | 61 / 9 / 33 | 61 / 9 / 33 | 62 / 9 / 33 |
| shared precision, whole sweep of `fa` | 79 / 8 / 33 | 79 / 8 / 33 | 79 / 8 / 33 |
| `DataFactor`, `data → x` | 14 / 1 / 1 | 104 / 1 / 1 | 1004 / 1 / 1 |
| own precision, `prior → z` | 224 / 43 / 81 | 2204 / 403 / 801 | 22005 / 4003 / 8001 |
| own precision, `z → lik` | 22 / 11 / 1 | 202 / 101 / 1 | 2003 / 1001 / 1 |
| own precision, `dyn → z` of the chain | 814 / 162 / 321 | 8104 / 1602 / 3201 | 81005 / 16002 / 32001 |

**Round trips once per replica.** With a shared precision there are none. With a precision per replica, found by a hook on `copyto!` (part 5 of the script), which sees most of the
copies that the trace counts, not all:

| where | what it reads | how often |
|---|---|---|
| `LenticulumCore/ext/LenticulumCoreGPUArraysCoreExt.jl`, `_nearly_symmetric` | whether the matrix is symmetric | per factorisation |
| `LenticulumCore/ext/LenticulumCoreCUDAExt.jl`, `_symmetric_cholesky` | whether the pivots are positive | per factorisation |
| `Mycelium/src/blocks.jl`, `_maxabsdiff` in `block_distance` | the residual of each precision | per replica and message; a shared precision is read once per sweep (Q26) |
| `LenticulumCore/src/device_arrays.jl`, `_host_values` | small vectors for decisions on the host | 3 per chain, none in `fa` |

A chain with its own precisions is factorised 13 times per sweep, one matrix at a time.

### What follows

- **I33 (batched factorisations): needed** for blocks with a precision per replica, and a batched Cholesky alone is not enough: the precisions have to be one d × d × n array first, since the sums, the residuals and the symmetry checks go through them one by one too. Done since, see the next section.
- **I35 (groups outside plates):** for plates the kernel count is already independent of n. What keeps small groups on the CPU is the fixed cost of a message, 0.3 ms with 39 kernels and 25 small copies to the device. Lowering it moves the
  crossing point. `atleast` for untied groups cannot be read off here: their precisions differ, so the third row of the table above is the nearer comparison.
- **Data on a device:** use `InputFactor`, or a `DataFactor` per replica, whose points are gathered by one kernel since I58 (next section).

**Left out:** chains with 10⁵ replicas (about 20 GB of memory and not done after 9 minutes; the reason was not looked for), more than one Julia thread on the CPU, gradients and free energies of plates on the device, `graph_batch`. The CPU's messages are the reference: over all blocks and all 148 cases the
device's differ from them by at most 6.5e-7 (Float32) and 1.1e-15 (Float64), relative to the largest entry of each array.

**Found on the way.** `plate!` took quadratic time in the replicas: `reduce(vcat, …; init)` copies the whole array each time. 40 000 replicas of `fa` took 4.6 s and take 0.41 s now.

## Plates with a precision per replica (I33, I58, 2027-01-02)

> The same machine, graphs and data as in the section before (`gpu/plates.jl`), nothing else running; medians of 15 sweeps, each ending in a synchronisation, one run. Smaller changes than about 15 % mean nothing.
> The precisions of a block are one d × d × n array now, factorised, solved and multiplied by one call for all replicas (`LenticulumCore/src/matrix_stacks.jl`).

**The time of such a message no longer grows in proportion to n.** One sweep, d = 8, Float32, CPU / CUDA, ms; "before" is the table "What a replica has of its own" above:

| | n = 10 | 100 | 1000 | 10⁴ |
|---|---|---|---|---|
| fa, precision | 0.0139 / 0.689 | 0.038 / 0.701 | 0.278 / 0.89 | 2.7 / 3.41 |
| … before, CUDA | 2.32 | 18.4 | 180 | 1840 |
| chains, precision | 0.121 / 4.65 | 0.628 / 4.65 | 5.65 / 5.52 | – |
| … before, CUDA | 28.4 | 222 | 2310 | – |
| fa, data (a `DataFactor` per replica) | 0.0107 / 0.609 | 0.014 / 0.745 | 0.045 / 0.908 | 0.497 / 2.53 |
| … before, CUDA | 0.643 | 0.818 | 2.46 | 18.6 |

The data row was timed while two other programs ran, which used little of the processor.

**Where the GPU overtakes one CPU thread:** chains near 1000 replicas for d = 8 and between 10 and 100 for d = 32; factor analysis near 10⁴ for d = 8 and between 100 and 1000 for d = 32. For d = 2 the two are level at 10⁴ in the chains, and the CPU is ahead in factor analysis. Precisions of their own, CPU / CUDA, ms:

| model | T | d | n = 10 | 100 | 1000 | 10⁴ |
|---|---|---|---|---|---|---|
| fa | Float32 | 2 | 0.0113 / 0.635 | 0.0215 / 0.649 | 0.132 / 0.854 | 1.34 / 3.34 |
| fa | Float32 | 32 | 0.0477 / 0.719 | 0.23 / 0.744 | 2.08 / 1.07 | – |
| fa | Float64 | 2 | 0.012 / 0.747 | 0.0221 / 0.753 | 0.164 / 0.957 | 1.65 / 3.6 |
| fa | Float64 | 8 | 0.0148 / 0.873 | 0.0438 / 0.873 | 0.356 / 1.11 | 4.42 / 3.81 |
| fa | Float64 | 32 | 0.0593 / 1 | 0.305 / 1.02 | 2.65 / 1.91 | – |
| chains | Float32 | 2 | 0.0643 / 4.47 | 0.183 / 4.54 | 1.26 / 5.1 | 12.6 / 13.6 |
| chains | Float32 | 32 | 0.945 / 4.87 | 6.9 / 5.14 | 69.5 / 9.48 | – |
| chains | Float64 | 2 | 0.0648 / 4.83 | 0.181 / 4.54 | 1.34 / 5.33 | 16 / 14.4 |
| chains | Float64 | 8 | 0.132 / 5.21 | 0.728 / 5.28 | 8.74 / 6.68 | – |
| chains | Float64 | 32 | 1.14 / 6.69 | 8.17 / 7.87 | 117 / 20.7 | – |

Kernels / copies to the host / copies to the device of a whole sweep, d = 8, Float32:

| | n = 10 | 100 | 1000 | 10⁴ |
|---|---|---|---|---|
| fa, precision | 87 / 9 / 32 | 87 / 9 / 32 | 89 / 9 / 32 | 95 / 9 / 32 |
| fa, data | 80 / 8 / 34 | 80 / 8 / 34 | 80 / 8 / 34 | 86 / 8 / 34 |
| chains, precision | 630 / 63 / 230 | 641 / 63 / 230 | 663 / 63 / 230 | – |

Before, the one message `dyn → z` of the chain alone had 81005 kernels at n = 1000.

What still grows at 10⁴ is mostly the work on the host for each replica: the lists of flags and, for the data and the priors, the pointers to n small arrays. This was not profiled.

The device's messages differ from the CPU's by at most 5.7e-7 (Float32) and 1.1e-15 (Float64), relative to the largest entry of each array.

**Left out:** chains with d ≥ 8 and 10⁴ replicas (the script's limit of memory), more than one Julia thread on the CPU, gradients, other GPUs, devices without CUDA. What still goes replica by replica is row I62 of the backlog.

## Not measured

Kernel counts per message outside plates, memory use, AD through device paths (forward and reverse
cost), VariationalDiffusion's device paths (its device tests are inline in its `runtests.jl` and run
on JLArrays only; `examples/gpu_energy.jl` measures one energy network), batched factors, a second
GPU. Two runs give only a rough idea of the noise.
