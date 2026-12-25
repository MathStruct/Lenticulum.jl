#benchmark

> The implicit-function solves of a DEQ under AD, before and after Q11d gave the dense IFT system
> one factorisation shared by all its solves (`DenseIFTSystem`, `lib/ImplicitLayers.jl/src/solve.jl`).
> A ForwardDiff Jacobian solves one system per partial, a Zygote Jacobian calls the saved pullback once
> per output row; both used to factorise the state Jacobian once per solve. After: 10–30 % faster and
> 10–15 % fewer bytes on the dense rows from $n = 32$; the Krylov rows do not change.

> Sources: original to this repository; code: `bench/deq_ift.jl`, `lib/ImplicitLayers.jl/src/solve.jl`,
> `lib/ImplicitLayers.jl/ext/ImplicitLayersForwardDiffExt.jl`; design: [[Solver Caches]] (Q11d)

> Theory (CT-ML wiki): —

## The case

A cell $z = \tanh(Wz + Ux + b)$ with $\|W\| \approx 0.5$, state and input of dimension $n$, dense
$W$ and $U$; `BroydenSolver(tol = 1e-12)`. Each row is the Jacobian of the solved state with respect to
$x$ through `DI.jacobian` ($n$ solves), and `deq_hvp` with `wrt = :x` (three solves, two with $J^\top$).
Minimum of ten runs after a warm-up; bytes of one run. Julia 1.13.1, one thread, BLAS one thread,
AMD Ryzen 7 7800X3D, 2026-11-27, two runs of each revision (logs `~/.cache/lenticulum/q11d/deq_before{1,2}.log`,
`deq_after{1,2}.log`; before is `b60ecfb5b`).

## Results

`DenseIFT()`; seconds of the two runs, then MiB:

| n | operation | before s | after s | before MiB | after MiB |
|---:|---|---|---|---:|---:|
| 12 | ForwardDiff Jacobian | 0.0001, 0.0001 | 0.0000, 0.0000 | 0.25 | 0.20 |
| 12 | Zygote Jacobian | 0.0017, 0.0016 | 0.0017, 0.0017 | 5.33 | 5.27 |
| 12 | `deq_hvp` | 0.0393, 0.0391 | 0.0390, 0.0390 | 647.70 | 647.70 |
| 32 | ForwardDiff Jacobian | 0.0007, 0.0007 | 0.0005, 0.0005 | 3.59 | 3.05 |
| 32 | Zygote Jacobian | 0.0048, 0.0048 | 0.0045, 0.0044 | 20.40 | 19.58 |
| 64 | ForwardDiff Jacobian | 0.0050, 0.0056 | 0.0042, 0.0044 | 26.82 | 22.81 |
| 64 | Zygote Jacobian | 0.0123, 0.0124 | 0.0107, 0.0108 | 83.68 | 77.49 |
| 128 | ForwardDiff Jacobian | 0.0477, 0.0807 | 0.0372, 0.0391 | 204.53 | 173.32 |
| 128 | Zygote Jacobian | 0.0448, 0.0434 | 0.0324, 0.0319 | 507.16 | 458.51 |

`KrylovIFT()` (GMRES, memory 20) is unchanged by Q11d and measured the same before and after, for
example at $n = 128$: ForwardDiff 0.099 / 0.087 s and 900 MiB, Zygote 0.55 / 0.45 s and 5,432 MiB in the
three-sample runs (`deq_before.log`, `deq_after.log`). A GMRES workspace at $n = 128$ is about 21 kB
against about 7 MiB per solve there (the residual products through DifferentiationInterface), so a
cache for `KrylovSystem` would save under 0.3 % of the bytes; it was not made.

## What it shows

- The saving is the $n - 1$ refactorisations per Jacobian chunk and per reverse Jacobian; it grows
  with $n$, since the factorisation is $O(n^3)$ and the residual Jacobian under ForwardDiff is
  formed in chunks of 12 partials.
- `deq_hvp` did not move with Q11d: it was dominated by `FD.hessian` over all of $(z, x, \theta)$, about
  $2n^2 + 3n$ coordinates for this cell, whatever `wrt` was. At $n = 32$ it took 23.6 s and 181 GB
  (one run before Q11d, killed at $n = 64$). L19 replaced it, see below.

## `deq_hvp` along the direction (L19)

2026-12-24, Julia 1.13.4, one BLAS thread, a cloud machine that was running other tests; minimum of three runs after a warm-up, MiB of one run (the script as committed takes ten). Before is the full Hessian, run on the same machine. The script now times both rows; the numbers above are from another machine.

| n | `wrt` | before s | after s | before MiB | after MiB |
|---:|---|---:|---:|---:|---:|
| 12 | `:x` | 0.080 | 0.00008 | 648 | 0.30 |
| 16 | `:x` | 0.46 | not measured | 3,340 | not measured |
| 32 | `:x` | not measured | 0.0012 | not measured | 4.2 |
| 64 | `:x` | not measured | 0.012 | not measured | 31 |
| 128 | `:x` | not measured | 0.054 | not measured | 237 |
| 12 | `:ps` | 0.079 | 0.0012 | 648 | 5.2 |
| 32 | `:ps` | not measured | 0.037 | not measured | 226 |
| 64 | `:ps` | not measured | 0.53 | not measured | 3,465 |

For an input direction the parameters are still flattened, copied and evaluated with, but as constants: nothing is differentiated in their coordinates. A parameter direction still needs one forward-mode pass per 12 parameters (8,256 of them at $n = 64$); reverse mode over the residual would remove that factor.

## Not measured

Enzyme and Mooncake (their rules take the same `DenseIFTSystem`; the suite checks their results),
more than one thread, a GPU (the device path factorises once with `lu` already).
