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
solution corrected with residuals in 128-bit `BigFloat` stands in, and the rows say so. (The plan said a block QR in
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
