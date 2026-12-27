#algorithm #implementation

> Newton descent and the trust-region method find roots in independent columns.
> Each column has its own step, convergence test and solver report.
>
> Sources: [[Shared Solver Layer]] D8–D11, Nocedal and Wright, *Numerical Optimization* (2006), Algorithm 4.1 and Theorem 4.1, Moré and Sorensen, *Computing a Trust Region Step* (1983), Steihaug, *The Conjugate Gradient Method and Trust Regions in Large Scale Optimization* (1983). Code: `lib/ImplicitSolvers.jl/src/descent.jl`. Tests: `lib/ImplicitSolvers.jl/test/descent.jl`, `lib/ImplicitSolvers.jl/test/device.jl`.
>
> Bibliography: [[Bibliography#^nocedal2006numopt|Nocedal & Wright 2006]] · [[Bibliography#^more1983trustregion|Moré & Sorensen 1983]] · [[Bibliography#^steihaug1983cg|Steihaug 1983]]
>
> Theory (CT-ML wiki): —

`solve_columns` passes a matrix of unfinished columns and their original indices
to a named tuple of callbacks. Residual and scale callbacks establish the D2
bound. The caller supplies the stability test, inverse Jacobian action, merit
and quadratic model as needed. The driver shares evaluations across columns
and retires each column independently. Its report counts every residual
evaluation for that column, including rejected trials. A zero iteration budget
still evaluates and tests the residual at the initial point.

Newton descent backtracks on the residual norm when the supplied linearisation
is stable. It halves the damping until the Armijo test succeeds or the damping
reaches its lower bound. In the latter case it takes the first update at or
below the damping threshold. An unstable column steps along the negative
residual. A separate trial residual callback can discard model state during
backtracking.

The trust-region method minimises the quadratic model
$$
g^\top p + \tfrac12 p^\top H p,\qquad \lVert p\rVert\leq\Delta.
$$
The dense step uses an eigendecomposition and bisection for the Moré–Sorensen
optimality conditions. In the hard case it extends the shifted solution along
a lowest eigenvector to the boundary. Dense factorization uses host storage
with bulk transfers for a device Hessian and gradient. Steihaug CG uses the
supplied Hessian action on the array backend and stops at the boundary, on
negative or nonfinite curvature, or when its linear residual meets its
relative criterion. An explicit `radius` must be finite and positive.

The ratio of actual to predicted reduction shrinks the radius to one quarter
of the step norm below $1/4$. It doubles the radius above $3/4$ when the step
reaches at least $99\%$ of the boundary. A ratio above $10^{-4}$ accepts the
step. When the predicted decrease is at most
$100\epsilon_a\max(|f|,1)$, merit rounding can dominate the ratio. A decrease
in the residual norm then accepts the trial. The arithmetic epsilon
$\epsilon_a$ can come from the merit evaluator, for example a Float32 network
with Float64 solver coordinates. A radius below $10\epsilon_a(1+s)$, with
the caller's scale $s$, stops the solver when further progress is below that
working resolution. The report is `:stalled` when the residual remains
outside tolerance, including at a Gauss–Newton non-root minimum.

A trial point whose residual is not finite counts as ratio
0: the step is rejected and the radius shrinks to a quarter of the step, so
the iteration backs away from a region where the relation is undefined (LP-085;
VariationalDiffusion's loop before P39 got a NaN ratio, kept the radius and
retried the same step until `maxiters`). When the step itself is not finite
the trial residual is not finite either, but the column is then marked like
the case below, so it ends `:nonfinite`, not `:stalled` (review of Q40). A step, predicted decrease or trial
merit that is not finite while the trial residual is finite has no ratio at
all: the trial is rejected by shrinking the *previous* radius by four, so the
next trial differs, and no nonfinite radius is ever stored (LP-114 IS-M2; a
NaN merit used to leave the radius unchanged and repeat the same trial until
`maxiters`). A column that can still not leave such trials reports
`:nonfinite` when its radius reaches the floor or its budget runs out, where
an ordinary rejection stalls to `:stalled`.

Steihaug CG stops at the boundary, on negative curvature, on a nonfinite
curvature (LP-114 IS-M2: it returns the step accumulated so far, a finite
truncated Steihaug step the driver judges like any other, or, when no
iteration completed, a NaN step, which the driver rejects as a nonfinite step
and reports `:nonfinite`; the review of Q40 found the zero step it returned
first stalling as `:stalled`), or when its linear residual meets its relative
criterion. The boundary extension $\tau$ solves $\lVert p+\tau d\rVert=\Delta$
in the numerically stable form: the positive root of $a\tau^2+b\tau+c$ is
$c/q$ for $b\ge 0$ and $q/a$ for $b<0$, with $q=-(b+\operatorname{sign}(b)
\sqrt{\operatorname{disc}})/2$, which subtracts no nearly equal numbers
(LP-114 IS-L3; the plain quadratic formula lost the root when cancellation
dominated, e.g. $\tau\approx 10^{-26}$ from a point next to the boundary).
A zero $d$ has no direction and returns $\tau=0$.

The driver requires independent columns and real trust-region models. The
caller owns derivatives and the choice of merit, and decides what stability
means. Root convergence is a residual statement and can be reported at an
unstable point. The Steihaug step searches the Krylov space generated from the
model gradient, which can miss a negative-curvature direction orthogonal to it.

## The cache interface (Q11b)

`init(ColumnRoots(problem, U0), alg; tol, maxiters)` checks the options and keeps the problem;
`solve!(cache)` is `solve_columns` and returns fresh arrays on every call; `reinit!(cache; problem, U0)`
replaces the callbacks (same type) or the start (same size and element type). The driver's own buffers
are not cached: measured on VariationalDiffusion's queries, the driver allocates under 0.2 % of a query's
bytes and the callbacks the rest ([[Solver Caches]], C7, with the numbers). In-place callbacks would be the
next step, when VariationalDiffusion's callbacks are in place. Tests: `lib/ImplicitSolvers.jl/test/root_caches.jl`, "ColumnRoots".

## Degenerate dense trust-region models (LP-113)

An empty model returns an empty step. A zero gradient with positive semidefinite curvature
returns zero, matching Steihaug CG. A null-space displacement has zero predicted reduction.
The caller switches to a residual-improvement test when the predicted reduction is negligible,
so an arbitrary displacement could be accepted even though the model provides no reason to
move. Negative curvature still allows a boundary step. When the upper shift bound overflows,
the solver takes a boundary step in the direction of the negative gradient, scaling before
normalisation. `LP-113 IS-H2` checks these cases.

## Why not NonlinearSolve.jl (Q17)

The columns are stationary points of an energy, and a *minimum* is wanted. A root finder stops at any root. `bench/ecosystem/roots.jl`, part 3 (2026-12-27): the energy $\sum_i(u_i^2-1)^2/4+u^\top Cu/2-x^\top u$, 512 columns with random $x$ and starts, exact Hessians for all, bound $10^{-9}$, at most 200 steps:

| | $n$ | stationary | minimum | evaluations per column | time |
|---|---|---|---|---|---|
| `NewtonDescent` | 2 | 100 % | 100 % | 41 | 8 ms |
| `TrustRegion` | 2 | 100 % | 100 % | 9 | 26 ms |
| NonlinearSolve, Newton | 2 | 99 % | 50 % | 12 | 1.3 ms |
| NonlinearSolve, trust region | 2 | 83 % | 28 % | 16 | 4 ms |
| `NewtonDescent` | 10 | 97 % | 97 % | 81 | 51 ms |
| `TrustRegion` | 10 | 100 % | 100 % | 13 | 201 ms |
| NonlinearSolve, Newton | 10 | 97 % | 67 % | 46 | 19 ms |
| NonlinearSolve, trust region | 10 | 10 % | 0 % | 93 | 259 ms |
| Optim, `NewtonTrustRegion` | 2 | 100 % | 100 % | 8 | 7 ms |
| Optim, `LBFGS` | 2 | 100 % | 100 % | 16 | 9 ms |
| Optim, `NewtonTrustRegion` | 10 | 99 % | 99 % | 12 | 134 ms |
| Optim, `LBFGS` | 10 | 99 % | 99 % | 38 | 27 ms |

NonlinearSolve's trust region minimises $\lVert F\rVert^2$, which has minima that are no roots; ours takes the energy itself as its merit.

The residual here costs almost nothing, so the times are those of the drivers, and ours are 3 to 20 times slower than their Newton: the callbacks allocate, and `TrustRegion` decomposes a Hessian per column and step. With a network as residual the evaluations count.

## Why not Optim.jl (Q17)

Optim.jl minimises the energy itself. It finds the minima as reliably as `TrustRegion`, its trust region needs as many evaluations, and on the host **it is faster**. The rows above show it for a cheap residual. For an energy with $h$ hidden units (part 4 of the script; 512 columns, $n=10$, one BLAS thread; all reach the minimum in every column):

| | $h$ | evaluations per column | time |
|---|---|---|---|
| `TrustRegion` | 256 | 7 | 191 ms |
| Optim, `NewtonTrustRegion` | 256 | 6 | 112 ms |
| Optim, `LBFGS` | 256 | 11 | 57 ms |
| `TrustRegion` | 2048 | 7 | 733 ms |
| Optim, `NewtonTrustRegion` | 2048 | 6 | 467 ms |
| Optim, `LBFGS` | 2048 | 8 | 304 ms |

Evaluating the residual of all columns together saves nothing on one thread. What keeps the own solver:

- One call evaluates the residual of all unfinished columns. Optim solves one column at a time, so each step on a device would be a kernel per column. That this makes ours faster on a GPU is expected and not measured.
- `NewtonDescent` needs no energy, only the residual and a linear system.
- The report per column, a prepared cache, and a step in lower precision (`precision`).

Whoever has a cheap energy with few columns on the host is served better by Optim. A batched limited-memory method would need no Hessians, which are most of the work here; this is an idea, not tried in this library.
