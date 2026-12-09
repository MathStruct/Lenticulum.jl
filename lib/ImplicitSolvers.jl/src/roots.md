#algorithm #implementation

> Picard, good inverse Broyden, and limited-memory inverse Broyden find roots
> from out-of-place or in-place residual evaluations, in a cache that is reused
> across solves (Q11b, [[Solver Caches]]).
>
> Sources: [[Shared Solver Layer]], D5; code: `lib/ImplicitSolvers.jl/src/roots.jl`, `lib/ImplicitLayers.jl/src/solve.jl`; tests: `lib/ImplicitSolvers.jl/test/roots.jl`, `lib/ImplicitSolvers.jl/test/root_caches.jl`, `lib/ImplicitSolvers.jl/test/device.jl`
>
> Theory (CT-ML wiki): —

Picard subtracts a damped residual. Broyden applies an approximate inverse
Jacobian $H$ to the residual and updates $H$ so it maps the observed residual
change $y$ to the step $s$. The rank-one update is

$$
H \gets H + \frac{(s-Hy)s^\top H}{s^\top Hy}.
$$

The implementation divides out the primal norms of $s$ and $Hy$ before testing
the denominator against $\sqrt{\epsilon}$. The normalized test avoids an absolute
cutoff that would discard valid secants for small residuals. Dense Broyden keeps
a backend matrix. Limited Broyden keeps the last few pairs of vectors
representing the additive rank-one terms, which can optionally be retained by the
caller. Swapping the two histories applies the transpose of the stored inverse.

The solvers use neither line search nor a convergence guarantee for arbitrary
initial guesses. Finite differences are a separate diagnostic. ForwardDiff
differentiates the executed steps. At an exact primal warm start, the solve
returns at step zero and preserves the input tangent even when the implicit
derivative differs. The test with $F(u,p)=u-p$ records this limitation.

## Root caches (Q11b)

`init(RootEquation(F, u0), alg)` fixes the working element type and allocates every
buffer; `solve!(cache)` runs the solve in them, from the cache's `u0`, and returns one of
its buffers, which the next `solve!` overwrites; `reinit!(cache; F, u0)` replaces the
residual (same concrete type) or the start (same length and element type). `solve_root`
is `solve!(init(...))`, and on host arrays of `Float64`, `ComplexF64` and `Float32` its
results and reports equal the old code's bitwise, which is frozen in
`lib/ImplicitSolvers.jl/test/support/reference_solvers.jl`.

The iterates take `float(eltype(u0))` promoted with the residual's element type, and the
residuals keep the type `F` returns, so the stopping bound is taken in the residual's
precision as before. The start, and a result after zero steps, stay in `float(eltype(u0))`
unless an explicit `eltype` is supplied at `init`, when they take that type: an `InPlace`
residual's first callback then sees its output buffer and its iterate both in it (LP-114
IS-M4; before, the start kept `float(eltype(u0))` and the first callback saw mismatched
buffer types). The
first step adds to the start in that type: with a residual that closes over dual
parameters while `u0` is `Float64`, this keeps the signed zeros of the old code's partials
(Codex's review of Q11b found both differences in a first version). For an out-of-place `F`
the types take one evaluation at `init`; it is kept and used as the first `solve!`'s initial
evaluation, so `report.nfe` still counts every call of `F`. An out-of-place `F` receives a
copy of the iterate, so it may keep its argument as before; an `InPlace(F!)` residual receives
the cache's buffers and must not keep them. A later residual of a type wider than the cache's
throws an `ArgumentError`; `eltype` at `init` sets the iterates' and residuals' type. The
coefficients (`damping`, `init_scale`) are checked at `init`, so an infinite one throws even
when the start is already a root (before the cache it threw only when a step was taken).

Picard keeps the iterate, the trial, both residuals and the step. Broyden adds the
`n × n` inverse, reset to `scale * I` at each solve, and six update vectors. Limited
Broyden keeps its pairs in a ring of `min(memory, maxiters)` preallocated vectors per
side (at most one pair is added per step, so a smaller budget never drops one), read
oldest first, which is the order in which the old code summed them. `broyden_history(cache)`
copies the retained pairs into `(; a, b, scale)` and is what `solve_root(...; history)`
stores. With an `InPlace` residual that allocates nothing, a warm `solve!` of each of the
three solvers allocates 0 bytes (host `Float64`, $n = 200$; `lib/ImplicitSolvers.jl/test/root_caches.jl`). The
cache mutates its buffers, so Zygote no longer differentiates through Picard (`linsolve.md`,
the AD matrix); ForwardDiff and Mooncake still do.
