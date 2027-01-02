#benchmark

> Which linear solver for the systems of the library: block QR, sparse Cholesky, Schur elimination and
> preconditioned Krylov, each with a fresh and with a reused symbolic analysis and workspace (I54), and what
> that says about the default Krylov backend (P40). This note was written before the first full run; the
> sections "Results" and "Recommendation" were added after it.

> Sources: original to this repository; code: `bench/sparse_solves.jl`, `bench/sparse_solves/`,
> `lib/ImplicitSolvers.jl/src/linsolve.jl`, `lib/LenticulumCore.jl/src/row_qr.jl`; earlier measurements:
> `bench/krylov_allocations.md` (P41, Q11), `bench/krylov_dual.md` (P42), [[row_qr]] §4 and §6 (I45, I46);
> design: [[Shared Solver Layer]] ("Why not Krylov.jl"), [[Solver Caches]]

> Theory (CT-ML wiki): —

## The plan

**One operation.** A Gaussian factor graph has the energy $\tfrac12\|Rx-d\|^2$ with sparse whitened rows $R$,
and the precision is $J=R^\top R$. Measured is what one training step needs from it: the minimiser $x$, one
adjoint solve $Jw=\bar x$, and the gradients $\bar d=Rw$ and $\bar R=-(Rx-d)\,w^\top-(Rw)\,x^\top$ on the
nonzeros of $R$. Every time includes building $J$ or a preconditioner from the rows, where a method needs one.

**Fresh or reused.** Fresh: only $R$, $d$, $\bar x$ and the block partition are given. Reused: the plan
(ordering, symbolic analysis, index maps, buffers) comes from a solve with *other values* on the same
structure, so the comparison of the two answers is also a test of the reuse.

**Methods.**

| name | what it is | what is reused |
|---|---|---|
| dense Cholesky | `DenseSolve(spd = true)` on the assembled $J$, up to $n=600$ | `LinearCache` |
| block QR | multifrontal Householder QR over the variables' blocks, in plain Julia, tiny pivots dropped | order, fronts |
| SPQR | SuiteSparse's sparse QR | the column order only: `SparseArrays` does not expose its symbolic analysis |
| Cholesky | CHOLMOD on the sparse $J$ | symbolic factor, pattern of $J$ |
| Schur | an independent set of blocks eliminated first, then dense (up to 128 coordinates) or CHOLMOD | maps, symbolic factor |
| MINRES, KrylovJL MINRES | no preconditioner, products $R^\top(Rv)$ | `LinearCache` |
| KrylovJL CG, KrylovJL MINRES, GMRES, KrylovJL GMRES with "+ BJ" | block Jacobi preconditioner; GMRES on the right with restart 40 | `LinearCache`, blocks |

Every direct method also runs with one corrected solve (`+1`: a residual from the rows and one more pair of
triangular solves), as `RowQR` does. Krylov: `rtol = 1e-10` on the true residual, `atol = 0`,
at most `min(4n, 4000)` iterations.

**Problems**, three data seeds each. The pattern does not depend on the seed, so only the first is timed and the
errors are the worst of the three. The builders are checked at small size against `infer!` on the same graph.

- *Chains*: the position–velocity Kalman chain of `benchmark/kalman.jl` with 4, 32, 256, 1024 and 8192 steps.
- *Grids*: `grid_graph` of `bench/divider.jl` with prior variance 100, length 64 and width 2, 4, 8, 16, 32,
  64, and 128 × 128. At 16 × 64 also prior variance 1 and 10 000.
- *Plates*: $x_i=Wz_i+Uu+\varepsilon$ with observed $x_i\in\mathbb R^3$, local $z_i\in\mathbb R^2$ and a shared
  $u\in\mathbb R^4$, for 10, 100, 1000 and 10 000 replicas.
- *Rank loss*: a chain of differences without an anchor (64 and 512), a 16 × 16 grid without priors, a plate
  without priors (100 replicas, a kernel of dimension 3). Judged on readouts that the rows determine.
- *Nearly lost rank*: the chain of 128 differences with an anchor of weight 1e-4 and 1e-8.

**References.** Dense `RowQR` up to $n=2100$; its `readout` and `readout_adjoint` for rank loss; a dense QR in
`BigFloat` up to $n=130$. The larger problems have no dense reference: there a Float64
solution corrected with residuals in 128-bit `BigFloat` stands in, and the rows say so. That solution starts from the benchmark's block QR, one of
the methods under test; the correction was compared with a dense `BigFloat` solve on small graphs (`check_refined`). (The plan said a block QR in
`BigFloat`; the first run was stopped at the 128 × 128 grid, where that took minutes, and started again with this.)

**Recorded per row**: entries stored (the factor, or the Krylov basis and the preconditioner), bytes and
minimum and median time (one BLAS thread, one Julia thread), iterations, the true residuals
$\|R^\top(Rx-d)\|/\|R^\top d\|$ and $\|Jw-\bar x\|/\|\bar x\|$, the errors of $x$ (or of the readout) and of the
gradient (the larger of the relative errors of $\bar d$ and $\bar R$), whether the method itself claimed success,
and the largest difference between the reused and the fresh answer.

**The message adjoint.** The library's nonsymmetric system is $(I-D^\top)\lambda=g$ of the implicit graph
adjoint. On the Kalman chain with 1, 3, 8, 16 and 32 steps and on small loopy grids, GMRES runs with
restart 30 (the code's value) and with a restart as long as the iteration budget, in-house and `KrylovJL`: once
on the assembled matrix, once end to end with Zygote. The code of that adjoint is not changed (Q59 is changing
it); the benchmark adds a method for the alias `:krylov` in its own process.

## Criteria, fixed before the first full run

**A. The default Krylov backend (P40).** Paired rows: the same method, problem, seed, preconditioner and restart,
in-house against `KrylovJL`, both reused (GMRES + BJ, MINRES, GMRES on the message adjoint).
Recommend the change to `KrylovJL` only if all three hold:
1. it converges wherever the in-house solver does, with a gradient error at most 10 times as large or below 1e-8;
2. the geometric mean of the time ratios is at most 0.8, and no pair with an in-house time above 0.1 ms has a
   ratio above 1.25;
3. it does not allocate more on the reused path.

Otherwise the in-house solvers stay. What `using Krylov` costs in load time is reported beside it, because
a default must be a hard dependency.

**B. Which method for the rows of a Gaussian graph.**
1. *Admissible*: on every problem the method is right (both errors at most 1e-6) or says that it failed. One
   silently wrong answer on any seed rules it out as an unconditional default. Failing honestly on rank loss is allowed.
2. Among the admissible, the one with the smallest worst ratio of its reused time to the fastest admissible one,
   over the full-rank problems. If a method that fails on rank loss wins, a method that handles it is named beside it.
3. Krylov is recommended over the direct methods for a family only where it is faster on every member.

**C. Reuse in `lib/`.** Worth adding only if it saves at least 20 % of the time (geometric mean over the full-rank
problems), answers agree bit for bit or within 1e-12 relative on problems with full rank, and code in `lib/` calls
such a solve repeatedly. If no such caller exists, the result is a recommendation and no code.

**D. The restart of the message adjoint.** Recommend a longer restart if at two or more chain lengths the gradient
with Zygote is at least 20 % faster end to end, never more than 5 % slower, and allocates at most twice as much.

## Limits known beforehand

- The block QR and the Schur elimination are written for this benchmark, in plain loops without BLAS 3 and
  without merging small fronts. SPQR and CHOLMOD are mature. A loss of the former is a statement about this code.
- One machine, `Float64`, CPU. Nothing about GPUs, which is the other half of P40 (`gpu/device_benchmarks.md`).
- The systems are assembled from the parameters by the script; the library's inference does not solve them this way.

## Results

Julia 1.13.4, Krylov.jl 0.10.14, one Julia and one BLAS thread, in a cloud container with an Intel Xeon at 2.30 GHz,
2026-12-31. Raw rows: `bench/sparse_solves/results/`, with every table in `tables.md` there. Run with
`julia -t 1 --project=bench bench/sparse_solves.jl`.

**How far to trust the times.** The container is shared. The same rows timed twice differed by 2 % in the median,
but a few single rows by up to a factor of 3, and whole gradients by up to 2. So small differences mean nothing in the table
below. The comparison of the two Krylov backends and of the restarts was therefore timed again in turn
(`pairs` and `restart`), which was added after the first run.

**Time**, fresh / reused, in ms (seed 1, minimum):

| problem | n | block QR | SPQR | Cholesky | Schur | KrylovJL MINRES | KrylovJL CG + BJ | KrylovJL GMRES + BJ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| chain, 32 steps | 66 | 0.050 / 0.008 | 0.086 / 0.065 | 0.028 / 0.012 | 0.074 / 0.012 | 0.071 / 0.098 | 0.11 / 0.11 | 0.21 / 0.19 |
| chain, 1024 steps | 2050 | 1.6 / 0.24 | 1.8 / 1.5 | 0.57 / 0.20 | 1.6 / 0.21 | 1.9 / 1.9 | 2.3 / 2.1 | 3.0 / 2.6 |
| chain, 8192 steps | 16386 | 12 / 2.7 | 16 / 14 | 5.4 / 2.1 | 39 / 2.4 | 20 / 20 | 25 / 23 | 42 / 38 |
| grid 4 × 64 | 256 | 0.34 / 0.060 | 0.28 / 0.24 | 0.089 / 0.030 | 0.23 / 0.032 | 0.43 / 0.42 | 0.53 / 0.50 | 2.1 / 2.0 |
| grid 16 × 64 | 1024 | 3.5 / 1.1 | 2.3 / 2.0 | 0.58 / 0.18 | 1.5 / 0.21 | 2.8 / 2.8 | 3.7 / 3.6 | 8.9 / 8.8 |
| grid 64 × 64 | 4096 | 47 / 43 | 14 / 14 | 3.6 / 2.1 | 13 / 2.5 | 20 / 27 | 51 / 21 | 73 / 75 |
| grid 128 × 128 | 16384 | 816 / 596 | 91 / 84 | 19 / 10 | 108 / 10 | 99 / 99 | 187 / 185 | 320 / 314 |
| plate, 100 replicas | 204 | 0.19 / 0.031 | 0.23 / 0.28 | 0.14 / 0.035 | 0.26 / 0.023 | 0.093 / 0.062 | 0.14 / 0.070 | 0.15 / 0.072 |
| plate, 10 000 replicas | 20004 | 23 / 5.4 | 29 / 25 | 13 / 6.8 | 43 / 6.8 | 10 / 10 | 24 / 13 | 24 / 13 |

**Entries stored and bytes**:

| problem | | block QR | SPQR | Cholesky | Schur | MINRES | GMRES + BJ |
|---|---|---:|---:|---:|---:|---:|---:|
| chain, 8192 steps | stored | 57 347 | 49 154 | 49 154 | 73 727 | 147 474 | 786 528 |
| | MB fresh / reused | 29 / 0 | 31 / 25 | 13 / 4.6 | 163 / 2.5 | 2.0 / 0.001 | 15 / 0.001 |
| grid 128 × 128 | stored | 381 322 | 367 368 | 589 842 | 418 644 | 147 456 | 770 048 |
| | MB fresh / reused | 480 / 0 | 100 / 92 | 19 / 3.1 | 326 / 2.1 | 2.1 / 0.001 | 16 / 0.001 |
| plate, 10 000 replicas | stored | 110 010 | 110 010 | 110 010 | 110 010 | 180 036 | 960 200 |
| | MB fresh / reused | 55 / 0 | 61 / 46 | 38 / 8.0 | 73 / 0 | 2.5 / 0.001 | 80 / 0.001 |

CHOLMOD's count includes the zeros that its supernodal factor stores. The Krylov columns count vectors and the
preconditioner. SuiteSparse's own allocations appear to be in the bytes (a dense 600 × 600 factorisation counts 28 MB, more than
Julia's copies of the input); the count is not exact.

**Accuracy**, worst of three seeds, error of $x$ (or of the readout) and of the gradient:

| problem | block QR | SPQR | Cholesky | Cholesky +1 | Schur | KrylovJL CG + BJ |
|---|---|---|---|---|---|---|
| all chains | 7e-16, 1e-15 | 8e-16, 1e-15 | 7e-16, 1e-15 | 5e-16, 7e-16 | 1e-15, 2e-15 | 1e-10, 1e-10 |
| all grids | 1e-12, 5e-14 | 3e-13, 4e-14 | 1e-12, 1e-12 | 5e-13, 1e-14 | 1e-12, 9e-13 | 5e-10, 5e-10 |
| plate, 10 000 replicas | 3e-15, 3e-12 | 6e-15, 5e-13 | 1e-11, **2e-8** | 8e-15, 4e-13 | 2e-12, 9e-9 | 7e-13, 3e-11 |
| rank loss, chain of 512 differences | 2e-14, 7e-14 | 2e-14, 7e-14 | refused | refused | 9e-14, 1e-12 | 2e-14, 9e-14 |
| rank loss, grid without priors | 3e-15, 1e-14 | 3e-15, 1e-14 | refused | refused | refused | 1e-10, 2e-10 |
| rank loss, plate without priors | 6e-15, 1e-14 | 6e-15, 1e-14 | refused | refused | refused | failed |
| anchor of weight 1e-4 | 7e-14, 1e-11 | 5e-8, 1e-10 | 1e-7, 2e-7 | 9e-9, 1e-11 | 8e-7, 9e-7 | 1e-8, 5e-10, not converged |
| anchor of weight 1e-8 | 3e-9, 1e-7 | **2, silently** | refused | refused | **0.9, silently** | 0.8, not converged |

- **The sparse Cholesky is the fastest or close to it everywhere.** Its reused time is at most 3.0 times that of the fastest admissible
  method (on the smallest chain), 1.2 times on average. The Schur elimination is level with it when reused and slower when fresh.
- **Krylov does not win for reused full-rank solves.** At 128 × 128 the reused Cholesky is ten times faster than MINRES, at a fill of 36 entries per
  coordinate. Block Jacobi hardly lowers the iterations on grids and chains. The restarted GMRES stagnates where the prior is
  weak (prior variance 10 000: 8000 iterations, not converged; MINRES 440). For one *fresh* solve a Krylov method is
  the fastest on five full-rank problems: the plates with 10 to 10 000 replicas (0.0069 against 0.027 ms, 0.069 against 0.125, 0.66 against 0.90, 10.3
  against 12.6, the best Krylov against the best direct method) and the 16 × 64 grid with prior variance 1 (0.79 against 0.86). On the large plate
  KrylovJL's MINRES takes 10.3 ms with 14 times fewer bytes than the Cholesky, the in-house one 10.9 ms with 15 times fewer.
- **Rank loss.** Block QR and SPQR drop the free direction, report the rank and still give the determined readouts and their
  gradients to rounding. The sparse Cholesky refused all four singular systems. The dense one accepted the singular grid,
  and the Schur elimination both singular chains; their readouts were right, but nothing said that the rank was lost.
  MINRES converged on all four.
- **A nearly free direction defeats the error report of every fast method.** With the anchor of weight 1e-8, SPQR, the Schur
  elimination and the *corrected* block QR return a wrong $x$ and claim success. The plain block QR is right on this one graph;
  that may be luck of its elimination order, since the residual of the rows is large there and the least-squares problem is then ill
  conditioned like the square of the condition number of $R$. A condition estimate, as in `RowQR`, is needed to notice it. None of the methods here has one.
- **One corrected solve** brings the Cholesky gradient on the large plate from 2e-8 to 4e-13. Over all full-rank problems it costs a third more time when reused, and 14 % more when fresh.
- **SPQR gains little from a kept order** (1.2 times). The other direct methods gain 2.7 (Cholesky) to 7.4 (Schur) times.
- **Every reused answer equals the fresh one bit for bit**, on all problems and seeds where the method gives one.

**In-house against `KrylovJL`**, both reused, timed in turn. Ratios below 1 favour `KrylovJL`:

| method | pairs | geometric mean | range | bytes |
|---|---:|---:|---:|---|
| MINRES | 22 | 0.95 | 0.83 to 1.50 | equal |
| GMRES + BJ | 22 | 0.91 | 0.67 to 50 | equal |
| GMRES + BJ without the plate that `KrylovJL` does not solve | 21 | 0.75 | 0.67 to 0.97 | equal |

These means count every pair, also the four of GMRES in which neither backend or only the in-house one converged. Over the pairs where both converged,
GMRES + BJ has 0.76 (18 pairs) and both methods together 0.86 (40 pairs; 0.93 over all 44).

The iterates and errors agree otherwise. The exception is the plate without priors, where the block of the shared variable is
singular and the preconditioner is therefore meaningless: the in-house GMRES converges in 25 iterations, `KrylovJL` runs
1632 and does not, on all three seeds. The in-house GMRES always orthogonalises twice, Krylov.jl's by default once; that is
probably both why it is slower and why it survives here, but neither was tested. On the same plate `KrylovJL(:minres)` throws Krylov.jl's bare
`ErrorException`, where `KrylovJL(:cg)` turns it into an `ArgumentError`. Loading Krylov.jl takes about 0.2 s more.

**The restart of the message adjoint**, in-house, end to end with Zygote, seven rounds in turn (minimum / median, ms).
The lengths 12, 20 and 24 were added after the first run.

| steps | N | iterations, restart 30 | restart 60 | time, restart 30 | restart 60 | MB, 30 | MB, 60 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 380 | 20 | 20 | 226 / 301 | 237 / 298 | 68 | 68 |
| 12 | 564 | 28 | 28 | 468 / 585 | 446 / 648 | 135 | 135 |
| 16 | 748 | 60 | 36 | 948 / 1142 | 598 / 608 | 355 | 222 |
| 20 | 932 | 60 | 44 | 1861 / 2309 | 1391 / 1748 | 445 | 332 |
| 24 | 1116 | 60 | 52 | 2745 / 2833 | 2376 / 2413 | 536 | 464 |
| 32 | 1484 | 72 | 69 | 2349 / 2670 | 2198 / 2374 | 861 | 818 |

The remark of pull request 290 holds: at 16 steps restart 30 takes 60 iterations and 948 ms, restart 60 takes 36 iterations and 598 ms, 37 % less.
The gain is largest just after the longest path exceeds the restart. At 32 steps the tolerance is met before the path ends,
and a restart as long as the budget still needs 66. A longer basis costs only vectors of length $N$, small beside a Zygote product.
The two backends take the same iterations everywhere.

On trees $D$ is nilpotent, so GMRES ends after the longest path. The planned loopy grids turned out to test nothing: `grid_graph` has the
default couplings, which cut every message, so $D=0$ and one iteration suffices (their rows in `adjoint.tsv` and `restart.tsv` say
only that). The same grids with exact couplings were added (`loops.tsv`; minimum of seven rounds). The grid rows of `restart.tsv` were written by an earlier version of the
script, which no longer writes them, and the spectral radii below were printed to stderr and are in no stored file.

| grid | prior variance | N | spectral radius of $D$ | iterations, restart 30 | 60 | budget | ms, 30 | 60 | budget |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 × 3 | 1 | 132 | 0.729 | 42 | 36 | 36 | 316 | 276 | 274 |
| 5 × 5 | 1 | 420 | 0.787 | 52 | 47 | 47 | 1312 | 1143 | 1179 |
| 5 × 5 | 100 | 420 | 0.996 | 150 | 103 | 76 | 3708 | 2765 | 2140 |

With loops and weak priors a restart of 60 still costs iterations, and the whole budget is the fastest, 42 % less time than 30.

## Verdicts by the criteria

- **A: keep the in-house solvers as the default.** Condition 1 fails on the plate without priors. Condition 2 fails: the mean is 0.86 over the
  pairs where both converge, above 0.8 (0.93 over all pairs; the one pair above 1.25 with an in-house time above 0.1 ms is one where `KrylovJL` did not converge). Condition 3 holds. `KrylovJL` GMRES is a quarter faster where it converges, so naming
  it for long GMRES runs is justified; MINRES is level.
- **B: the sparse Cholesky.** It is never silently wrong and has the smallest worst ratio of the admissible methods (3.0; block QR 58). It refuses rank
  loss, and there the block QR is the one to use: no silent error on any problem or seed. Reused, Krylov is not the fastest on every member of any family.
- **C: worth it, but no code now.** Reuse saves 62 % of the Cholesky's time with identical answers. Nothing in `lib/` solves such a sparse
  system (no file under `lib/*/src` or `lib/*/ext` uses SparseArrays), so there is no caller. The dense and Krylov solves have `LinearCache` already.
- **D: not met as written.** Of the planned lengths only 16 steps gains 20 %. With the rows added later, 20 steps and the loopy grid with weak priors do too, and the
  only loss with a restart of 60 is 5 % at 8 steps, where the iterations are the same and the difference is noise.

## Recommendation (the decision is Daniel's)

1. **P40: leave the in-house GMRES and MINRES as the default of `linsolve`**, and `KrylovJL` as the option for long GMRES runs. A
   cheaper in-house gain to try first: a second orthogonalisation only when the first cancelled much. That it closes the gap is an expectation.
2. **If the library gets a sparse solve of whitened rows** (I10 would be a caller): CHOLMOD on $R^\top R$ with a kept symbolic factor
   and one corrected solve, and a QR when the factorisation refuses or the condition estimate is poor. `RowQR` stays for small dense systems.
3. **A longer restart for the message adjoint**, at least 60 instead of 30, in or after Q59. Criterion D was not met on the planned
   lengths; the reasons are the later rows (20 steps, the loopy grid with weak priors). The cost is 30 more vectors of length $N$.

## Not measured

GPUs, `Float32`, several threads, indefinite systems, problems beyond $n = 20\,004$, incomplete factorisations or multigrid as
preconditioners, and the nonsymmetric systems of ImplicitLayers and VariationalDiffusion. On a three-dimensional grid the fill
of a direct method grows faster than here, so the verdict against Krylov should not be carried over.
