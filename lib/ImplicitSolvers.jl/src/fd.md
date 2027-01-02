#implementation

> A central finite-difference stencil builds a dense reference Jacobian on
> host vectors.
>
> Sources: [[Shared Solver Layer]], D7; code: `lib/ImplicitSolvers.jl/src/fd.jl`; tests: `lib/ImplicitSolvers.jl/test/adjoint_fd.jl`
>
> Theory (CT-ML wiki): —

The second-order centered stencil balances truncation error of order $h^2$ and
a roundoff term of order $\epsilon/h$. This gives a default relative multiplier
$\epsilon^{1/3}$, scaled per coordinate by $\max(1,|u_j|)$. The denominator uses
the actual separation of the rounded probes. An explicit step that rounds to
indistinguishable probes raises an error.

The stencil uses two evaluations per coordinate and supports rectangular
Jacobians. For empty input it evaluates the output once to determine the row
count. The coordinates must be real: the step size has no complex order, so a
complex input raises an `ArgumentError` rather than an `isless` on a complex
number (LP-114 IS-L2). It is a reference for diagnostics and small systems. The root and
matrix-free adjoint paths require no dense finite-difference Jacobian.

## Why not FiniteDiff.jl or FiniteDifferences.jl (Q17)

`bench/ecosystem/krylov.jl`, part 3 (2026-12-27), $f(u)=\tanh(Wu)\odot u$ in 100 dimensions, relative error against `BigFloat`:

| | evaluations | error, `Float64` | error, `Float32` | error, `Float32`, $u\approx10^3$ | duals | JLArray |
|---|---|---|---|---|---|---|
| `fd_jacobian` | 200 | $8\cdot10^{-11}$ | $5\cdot10^{-5}$ | $2\cdot10^{-4}$ | yes | no |
| FiniteDiff, central | 201 | $8\cdot10^{-11}$ | $5\cdot10^{-5}$ | $2\cdot10^{-4}$ | yes | yes |
| FiniteDifferences, `central_fdm(5, 1)` | 1200 | $3\cdot10^{-13}$ | $4\cdot10^{-6}$ | $4\cdot10^{-3}$ | no | no |

FiniteDiff.jl is the same stencil with the same step. Ours is thirty lines, used by tests and diagnostics on the host, and saves a dependency; it checks that the two probes differ after rounding. FiniteDifferences.jl, with an adaptive step of higher order, is what the gradient tests of the packages use as their reference: more accurate at arguments of ordinary size, at six times the evaluations with this stencil, but not in `Float32` at $u\approx10^3$. The last two columns of the table are from $u\mapsto u^2$ in three dimensions.
On a device FiniteDiff.jl would be the choice.
