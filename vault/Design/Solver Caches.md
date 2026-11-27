#design #implementation

> The design of Q11: the solves of `ImplicitSolvers`, Mycelium's inference and MyceliumLearning's EM
> get the problem/cache form of the SciML packages. `init(problem, alg)` validates once, fixes the
> working element type and allocates every buffer; `solve!(cache)` runs the solve in those buffers and
> can be repeated after `reinit!` with new data. The present functions (`linsolve`, `solve_root`,
> `solve_columns`, `adjoint_solve`, `infer!`, `fit_em`) stay, as `solve!(init(...))`, and their results
> stay bitwise the same. Operators and preconditioners can be applied in place (`mul!`, `ldiv!`, a
> written `f!(y, v)`). After warm-up, GMRES, MINRES, a reused dense factorisation and the root solvers
> allocate nothing on host arrays; that is Q12's first set of budgets. Status: Q11a–Q11d
> implemented (2026-11-27). Q11d measured the consumers first: only ImplicitLayers' dense IFT system
> solves repeatedly with one operator at a cost that shows, and it now factorises once (C10).

> Sources: original to this vault (design). Montoison & Orban, *Krylov.jl: A Julia basket of hand-picked Krylov methods*, JOSS 8(89), 2023 (workspaces, in-place operators and `ldiv!` preconditioners; `montoison2023krylov`); Saad & Schultz, *GMRES*, SIAM J. Sci. Stat. Comput. 7(3), 1986 (`saad1986gmres`); code: `lib/ImplicitSolvers.jl/src/linsolve.jl`, `roots.jl`, `descent.jl`, `adjoint.jl`, `lib/ImplicitSolvers.jl/ext/ImplicitSolversForwardDiffExt.jl`, `lib/ImplicitSolvers.jl/ext/ImplicitSolversKrylovExt.jl`, `lib/Mycelium.jl/src/passing.jl` (`propagate!`, `infer!`), `lib/MyceliumLearning.jl/src/em.jl` (`fit_em`), `lib/VariationalDiffusion.jl/src/implicit.jl` (`_newton_system`), `bench/krylov_allocations.jl`, `bench/deq_ift.jl`, `lib/ImplicitLayers.jl/src/solve.jl` (`DenseIFTSystem`)
>
> Bibliography: [[Bibliography#^montoison2023krylov|Montoison & Orban 2023]] · [[Bibliography#^saad1986gmres|Saad & Schultz 1986]]

> Theory (CT-ML wiki): —

## The problem

Every solve allocates its working memory afresh, and most of the solves are repeated: a Newton step
solves one linear system per step, an implicit adjoint one per gradient, a sweep schedule runs once per
EM iteration. Measured (`bench/krylov_allocations.md`, Julia 1.13.1, dense $A = I + \text{randn}/(4\sqrt n)$,
17 iterations): the in-house GMRES allocates 112 kB per solve at $n = 200$ and 948 kB at $n = 2000$;
`KrylovJL` 89 and 781 kB, because it builds Krylov.jl's workspace on every call; Krylov.jl's `gmres!`
on a workspace made beforehand allocates 0 bytes and is 10–15 % faster. Where the in-house code
allocates is listed in [[Shared Solver Layer]], "Why not Krylov.jl": the starting vectors, every
operator result and its copy, every basis vector, `H`, `c`, `s`, `g` per cycle and the iterate per
restart. The operator contract is $v \mapsto Av$ returning a new vector, so even a solver that kept its
own buffers would still allocate in the operator. Preconditioners are functions only.

What is repeated in each consumer today (from the code, not measured):
- `VariationalDiffusion._newton_system` (`implicit.jl`, about line 534) builds `solve(r) = linsolve(apply, r, alg)`
  for one Newton system and calls it with new right-hand sides: one operator, many `b`.
- The implicit adjoints (`adjoint_solve`, `fixed_point_adjoint`) are called once per gradient, with an
  operator that changes with the parameters but has the same size and type.
- The ForwardDiff extension solves one correction system per partial after the primal solve
  (`_refine`): $N$ solves with one operator.
- `fit_em` reuses its message store already; it rebuilds the learnable keys on every call and grows
  its energy vector from `Union{}[]`.
- `infer!` builds a fresh `MessageStore` per call; the emit plans are cached on the graph already
  (`g.emit_plans`, under `polarity_lock`). The messages themselves are immutable values in a
  `Vector{Any}` (`EdgeMessages`, `blocks.jl`), so a sweep allocates whatever a cache does: that is Q2's
  matter, not this note's.

## Decisions

**C1. The verbs come from CommonSolve.jl; the problem types are ours.** `init`, `solve!`, `solve` and
`step!` are CommonSolve's functions, extended by ImplicitSolvers, Mycelium and MyceliumLearning.
CommonSolve has no dependencies and is what SciML's packages extend, so `using LinearSolve` beside
ImplicitSolvers adds methods to the same functions instead of clashing. `reinit!` is ours (SciMLBase's
is not in CommonSolve).
- **`init`, `solve` and `solve!` are not re-exported** (decided 2026-11-27, after Q11c). User code
  defines its own `solve`: `lib/Lenticulum.jl/examples/regime_lines.jl`, VariationalDiffusion's
  examples, the Literate tutorial `docs/literate/02_train.jl`, ImplicitSolvers' own tests. Julia refuses
  such a definition when the name comes in by `using`, so a re-export would break them. Callers write
  `using CommonSolve: init, solve!`, or `using Mycelium: init, solve!`. The wrappers (`linsolve`,
  `infer!`, `fit_em`) remain the everyday interface. `step!` stays exported from Mycelium, as it was:
  Mycelium's own `step!(store, g, task, ps, st)` is now a method of CommonSolve's `step!`. The problem types do **not** reuse SciMLBase's names: `LinearProblem` and
`NonlinearProblem` are exported by SciMLBase, and two packages exporting one name make both unusable
unqualified. Ours:

| problem | what | alg | package |
|---|---|---|---|
| `LinearSystem(A, b)` | $Ax = b$ | `DenseSolve`, `GMRES`, `MINRES`, `KrylovJL` | ImplicitSolvers |
| `RootEquation(F, u0)` | $F(u) = 0$ | `Picard`, `Broyden`, `LimitedBroyden` | ImplicitSolvers |
| `ColumnRoots(problem, U0)` | independent column roots | `NewtonDescent`, `TrustRegion` | ImplicitSolvers |
| `InferenceProblem(g, ps, st)` | message passing to a fixed point | a schedule | Mycelium |
| `EMProblem(g, ps, st)` | EM to a stationary free energy | `EM(schedule; sweeps, accelerate, mstep)` | MyceliumLearning |

No SciMLBase dependency: it is large, and its problem types carry ODE-shaped fields that these do not need.

**C2. The present functions stay, unchanged.** `linsolve(A, b, alg; kw...) = solve(LinearSystem(A, b), alg; kw...)`,
and `solve(problem, alg; kw...) = solve!(init(problem, alg; kw...))`, the same for `solve_root`,
`solve_columns`, `infer!` and `fit_em`. They return what they return now (`(x, report)`,
`(U, reports, stable)`, `(marginals, report, st, store)`, `(ps, Fs, store)`), and on the existing
fixtures their results are **bitwise** the same as before for `Float64` and `ComplexF64` host arrays.
`solve` returns a fresh cache's buffers, so nothing is aliased to the caller.

**C3. The cache.**
- `init(problem, alg; tol, maxiters, left, right, u0, eltype)` does every check that is now made at the
  top of each call (the preconditioner `ArgumentError`s of `linsolve`, `maxiters >= 0`, `history` only
  with `LimitedBroyden`), fixes the working element type `T` (C5) and the storage (that of `b` or `u0`),
  and allocates every buffer the algorithm uses.
- `solve!(cache) -> (x, report)`. `x` **is the cache's buffer**: the next `solve!` overwrites it, so a
  caller that keeps it copies it. The report is a value. This is the one behaviour a caller can get
  wrong; the docstring says it first.
- `reinit!(cache; A, b, u0, F)` replaces data of the same size and element type. A different length or
  element type throws (`DimensionMismatch`, `ArgumentError`); a cache never reallocates silently. A new
  operator is accepted when its type matches the cache's type parameter (a new closure of the same
  method does; a matrix in place of a closure does not).
- `u0` is a warm start. Its default, `nothing`, is the zero vector that the solvers start from today,
  so the default results are unchanged. Under right preconditioning GMRES works in correction
  coordinates, which start at zero whatever `u0` is (the `base = x0` of today's `_linsolve` becomes
  the zero buffer, not `u0`).
- A cache belongs to one task. It is not locked; Q9's list of shared mutable state names it as
  "not shared".

**C4. Operators and preconditioners.**
- `A::AbstractMatrix` is applied with `mul!(y, A, v)`.
- A callable `v -> A*v` (today's contract) is still accepted. Its result is copied into the cache's
  buffer, so the operator's own allocation remains; the docstring says so.
- `InPlace(f!)` marks a callable `f!(y, v)` that writes $Av$ into `y` and returns `y`. It is a wrapper,
  exported; the arity of a function is never guessed.
- `FixedPointOperator(vjp)` is $v \mapsto v - J^*v$, applied in place when `vjp` is a matrix or an
  `InPlace`. `fixed_point_adjoint` uses it instead of today's closure `v -> v .- apply(v)`.
- Preconditioners `left`, `right` accept today's callable $v \mapsto Mv$, an `AbstractMatrix` or
  `UniformScaling` (applied with `mul!`), an `InPlace(f!)`, or `Ldiv(P)`, meaning $P^{-1}v$ by
  `ldiv!(y, P, v)` (a factorisation, a `Diagonal`). `KrylovJL` passes `Ldiv(P)` to Krylov.jl as `M`
  with `ldiv = true`; its existing `ldiv` field keeps working.
- The ForwardDiff extension's stripped operators (`_strip_operator`) stay out of place; see C6.

**C5. The working type and the buffers.** `T` is fixed at `init`: `promote_type(eltype(A), float(eltype(b)))`
for a matrix, `float(eltype(b))` otherwise (`_working_type` in `lib/ImplicitSolvers.jl/ext/ImplicitSolversKrylovExt.jl`, the rule
there already), overridable with `eltype = T`. An out-of-place callable whose result would be narrowed
by the copy into a `T` buffer throws an `ArgumentError` naming `eltype`; it is never narrowed silently.
Today such a result widens the iterate after the first update; the existing suites, Q19's element-type
tests among them, show whether any consumer relies on that. If one does, the implementer reports it
and does not work around it.

The buffers per algorithm (vectors are `similar(b, T)`; small matrices stay on the host, as Q8 measured
and kept):

| algorithm | device-side buffers | host-side buffers |
|---|---|---|
| `GMRES` | `x`, `r`, `ax`, `w`, the preconditioned residual and a right-preconditioner temporary; the basis `V` as one `n × (k+1)` matrix, its columns used as views ($k = \min(\text{restart}, n, \text{maxiters})$) | `H` $(k+1) \times k$, `c`, `s`, `g`, `y` |
| `MINRES` | `x`, `r`, `ax`, `q`, `qprev`, `w`, `p`, `pprev`, `pprev2`, rotated by swapping references | none |
| `DenseSolve` | `x` | the dense matrix, its factorisation (`lu!`/`cholesky!` on the cache's copy), `b` and `x` copies |
| `KrylovJL` | Krylov.jl's workspace for the method, made once; the true-residual check's `r` and `ax` | none |
| `Picard` | `u`, `unew`, `r`, `rnew`, `step` | none |
| `Broyden` | as `Picard`, plus `H` $n \times n$ and two update vectors | none |
| `LimitedBroyden` | as `Picard`, plus `a` and `b` as two $n \times$ `memory` matrices used as ring buffers | the ring's start and length |

The arithmetic stays in the order it has today, which is what keeps C2 bitwise: `dot` on a column view
of `V` is the same BLAS call as on a vector; the triangular solve becomes `ldiv!` on the cache's `y`,
the same back substitution; the ring buffer of `LimitedBroyden` is read in its logical order, oldest
first, as `_broyden_product` sums today. `history` returns `(; a, b, scale)` as vectors in that order:
it allocates, and only when asked.

`DenseSolve` refactorises only when `reinit!` gives a new `A`; `reinit!(cache; b)` reuses the
factorisation. With a callable `A` the dense matrix costs $n$ applications, made once per `A`. This is
the largest saving for the repeated adjoints with a small dense system.

**C6. Dual numbers.** The primal workspace is in the dual type `D`, as the iterates are today. The
correction solves of `_refine` get their own cache in the stripped type, built once by the ForwardDiff
extension through a hook, `_correction_cache(alg, b, D)`, which returns `nothing` for a non-dual type;
nested duals nest it. Each partial's correction is `reinit!(correction; b = dr)` and `solve!`. Under
duals the results are bitwise as today; allocations are not budgeted (Q12 covers primal types).
`KrylovJL` still refuses dual element types (P42).

**C7. The column solver.** `ColumnRoots(problem, U0)` keeps the callback contract of `solve_columns`
(callbacks return new matrices and closures), so it cannot be allocation-free; the callbacks are the
consumer's. The cache holds the driver's own buffers (`U`, trial iterates, residual norms, the active
sets, the reports, the stable flags, the trust-region radii) **only if** a measurement shows that the
driver's own allocations are a noticeable part of a VariationalDiffusion query (an allocation profile of
`implicit.jl`'s query, the driver against its callbacks). Otherwise `ColumnRoots` gets the interface
alone (`init` holds the problem and `U0`), and the measurement goes into this note. In-place callbacks
are a later row, made when VariationalDiffusion's callbacks are.

**Measured (Q11b, 2026-11-27; Julia 1.13.1, one thread, untrained Float64 networks, `tol = default_tolerance`,
`maxiters = 200`).** Each callback of `implicit_infer`'s problem, and each operator its `model` returns, was
wrapped to count its own bytes; the driver's are the rest of `@allocated solve_columns(...)` (wrapper overhead
6 B per call). The driver allocates 0.0–0.2 % of a query's bytes: $d = 2$ with one coordinate free, Newton 437 kB
of 2.65 GB over 200 iterations, trust region 858 kB of 501 MB; $d = 32$ with 16 free, Newton 617 kB of 46.1 GB,
trust region 4.5 MB of 14.0 GB; an energy network at $d = 32$, trust region with `DenseSolve` 4.2 MB of 72.0 GB, with
`KrylovSolve` 345 kB of 5.01 GB (114 Hessian-vector products, counted as the callbacks'). The MLP cases did not
converge (untrained), so their iteration counts are not representative; the bytes per iteration are. Not measured:
the energy network with `KrylovSolve` under Newton (its Lanczos estimate ran over ten minutes). So `ColumnRoots`
has the interface alone. The script ran with `--project=bench` and is kept outside the repository, with its
table, in `../Lenticulum.jl-Review-2026-11-27/` (`c7_driver_allocs.jl`, `C7-measurement-q11b.md`); this paragraph is
the repository's record of it.

**C8. Inference.** `init(InferenceProblem(g, ps, st), sched; maxsweeps, tol, rtol, damping, criterion, record)`
holds the `MessageStore` and the keywords; `solve!(cache) -> (report, st)` is today's `propagate!`,
and the returned states replace the cache's `st`;
`marginals(cache)` reads every variable's marginal as `infer!` does; `reinit!(cache; ps, st, reset = true)`
clears the messages and keeps the pins (`reset!`), or with `reset = false` keeps them as a warm start,
as `fit_em` does with its store. `infer!` becomes `solve(InferenceProblem(g, ps, st), sched; kw...)`,
with the same return value. The store's type and the allocations of a sweep are Q2's and Q12's.
`propagate!(store, g, sched, ps, st)` stays as the form on a caller's own store.

**C9. EM.** `init(EMProblem(g, ps, st), EM(schedule; sweeps = 2, accelerate = false, mstep = em_step); iters, tol, store)`
holds the store (of any type `fit_em` accepted) and the learnable keys (computed at `init`, and again
when `reinit!` brings new parameters). As implemented (Q11c), two departures: the energies stay
`fit_em`'s growing vector, since a vector typed at `init` would change the returned type under duals;
and the acceleration's flat vectors stay locals, since `_flatten_active` allocates its result anyway
and buffers sized at `init` would be wrong after a `reinit!` with parameters of another shape. `step!(cache)` is one iteration of today's loop; `solve!(cache) -> (ps, Fs, store)`
runs to convergence with `fit_em`'s rule. `fit_em` becomes `solve(EMProblem(...), EM(...); kw...)`.
Parameters stay immutable named trees, so an EM step allocates its new parameters by design.

**C10. The consumers (Q11d, 2026-11-27).** Each consumer was read for repeated solves with one
operator, and measured where it has them.
- **ImplicitLayers' dense IFT system** (`DenseIFT()`, host arrays). The ForwardDiff rule solves one system
  per partial with one state Jacobian, a reverse rule's saved system is solved once per pullback call (a
  reverse-mode Jacobian calls it once per output row), `deq_hvp` solves twice with $J^\top$; each solve
  used to factorise again. `_ift_prepare` now returns a `DenseIFTSystem`: the first solve makes a
  `DenseSolve` cache, later ones `reinit!(cache; b)` and `solve!`, under a lock (a saved pullback may be
  called from several tasks; C3's one-task rule is kept by the lock), each returning a copy. A right-hand
  side of another element type gets a fresh cache. Results bitwise as before. `bench/deq_ift.md`: from
  $n = 32$, 10–30 % faster and 10–15 % fewer bytes (at $n = 128$, ForwardDiff Jacobian 48 → 37 ms,
  Zygote Jacobian 44 → 32 ms). The device path factorised once with `lu` already.
- **ImplicitLayers' `KrylovIFT`**: unchanged. Its GMRES workspace is about 21 kB at $n = 128$ against about
  7 MiB per solve in the residual products (`bench/deq_ift.md`).
- **VariationalDiffusion's `_newton_system`** and its adjoints: unchanged. A Newton system's `solve` is
  called once per Newton step, so a cache per system saves nothing; a cache across steps or columns (the
  open question below) would save the linear workspace, which is at most 0.06 % of a query's bytes:
  measured for MLP and energy predictors at $n = 16$ and 64, Newton and trust region, `KrylovSolve(:auto)`,
  workspace 2.2–39.8 kB per solve against 16.9–3,385 MiB per query (script and table
  `~/.cache/lenticulum/q11d/vd_share.{jl,log}`, outside the repository; this paragraph is the record).
  `implicit_pullback` makes one adjoint solve per call.
- **MyceliumLearning's graph adjoint**: unchanged. `_implicit_graph_gradient` makes one linear solve per
  gradient (`graph_adjoint.jl`, `_graph_linear_solve`), with an operator that changes with the
  parameters; the partials under ForwardDiff are already C6's correction cache.

## What it does not do

- Keep GMRES's `H` and `g` on the device (Q8: one synchronisation per `dot`); P40's question.
- Type the message store or make a sweep allocation-free (Q2, then Q12).
- In-place callbacks for `ColumnRoots` (C7).
- Make a cache safe to share between tasks (C3; Q9).
- Native AD rules for the caches (Q6). A rule written then is written for `solve!`.

## P40: which backend is the default

The cache does not depend on the answer: `KrylovJL` gets a cache like the in-house solvers, and the
allocation-free Krylov.jl path becomes available as `init(LinearSystem(A, b), KrylovJL(...))`.
Recommendation (the decision is the maintainer's): keep the in-house GMRES and MINRES as the default and
make them allocation-free here. Krylov.jl refuses ForwardDiff duals (P42), which every consumer's
derivative tests use; its left-preconditioned GMRES stops on its estimate above the D2 bound (LP-082),
which the wrapper only catches after the fact; and the consumers' suites pin the in-house results.
After Q11a, `bench/krylov_allocations.jl` gets two rows, the in-house cache and the `KrylovJL` cache,
and P40 decides on those numbers and Q8's device numbers.

## Tests

Written from this note, not from the implementation, by a model that did not implement it.

- **Equivalence (C2).** The current out-of-place GMRES, MINRES, `DenseSolve` and root solvers are
  copied into `lib/ImplicitSolvers.jl/test/support/reference_solvers.jl` before the change, as the
  reference. On `krylov_oracle.jl`'s generated families and `roots.jl`'s problems, `solve!(init(...))`
  and `linsolve` equal the reference bitwise for `Float64` and `ComplexF64` arrays, and `Float32`
  too; reports equal field by field.
- **Reuse.** `solve!`, `reinit!(b = b2)`, `solve!` equals a fresh solve of `b2` bitwise. `reinit!` with a
  wrong length or element type throws. `DenseSolve` applies a counting callable $n$ times at `init`
  and not again after `reinit!(b)`; a new `A` refactorises.
- **Aliasing.** The `x` of one `solve!` is overwritten by the next; a `copy` keeps it.
- **Warm start.** `u0` equal to the solution: converged, 0 iterations, `nfe = 1`. `u0 = nothing` equals
  the reference. With right preconditioning and a nonzero `u0`, the result meets D2.
- **Operators.** A matrix, a callable, `InPlace`, and `FixedPointOperator` over each give the same
  result within D2's bound, and the matrix and `InPlace` forms bitwise. Preconditioners as a callable,
  a matrix, `InPlace` and `Ldiv(Diagonal)`, `Ldiv(lu(P))` meet D2. A narrowing callable throws (C5).
- **Duals (C6).** ForwardDiff through `solve!` equals ForwardDiff through `linsolve` bitwise, and
  central differences within the existing tolerances; nested and complex duals as `linsolve.jl`'s tests.
- **Edges.** $n = 0$, $b = 0$, `maxiters = 0`, a nonfinite operator, `restart > n`, `LimitedBroyden` with
  `memory = 1` and with more iterations than `memory` (the ring wraps; `history` in logical order).
- **Devices.** The caches on JLArrays with `allowscalar(false)` (`device.jl`), and locally
  `julia --project=gpu gpu/runtests.jl ImplicitSolvers`.
- **Allocations (the first Q12 budgets).** After one warm-up call, `@allocated solve!(cache) == 0` for
  `GMRES` and `MINRES` with a matrix or `InPlace` operator, unpreconditioned and with `InPlace` and
  `Ldiv(Diagonal)` preconditioners; for `DenseSolve` after `reinit!(cache; b)`; for the three root
  solvers with `InPlace(F!)`. Host `Float64` arrays, $n = 200$.
- **Inference and EM (C8, C9).** `solve!(init(InferenceProblem(...), sched))` and `marginals` equal
  `infer!` bitwise on `gaussian_oracle.jl`'s random trees and a loopy grid; `reinit!(reset = false)`
  equals `propagate!` on the kept store. `solve!` on an `EMProblem` equals `fit_em` bitwise on the
  fixtures of MyceliumLearning's EM tests, with and without `accelerate`; `step!` $k$ times equals
  `iters = k`.

## Work packages

Each is a branch made from `dev-danielb` and reviewed by a model that did not write it. Each brief
asks for a report file kept as the work goes (what is done, which gates ran, their summary lines).

1. **Q11a, the linear caches.** C1–C6 in ImplicitSolvers: `LinearSystem`, the caches of `DenseSolve`,
   `GMRES`, `MINRES` and `KrylovJL`, `InPlace`, `Ldiv`, `FixedPointOperator`, `reinit!`, the dual
   correction cache, `linsolve`/`adjoint_solve`/`fixed_point_adjoint` as wrappers; the tests above for
   these; the two benchmark rows. Gates: ImplicitSolvers' suite, its device tests, the suites of
   ImplicitLayers, VariationalDiffusion and MyceliumLearning (unchanged results), the GPU run. The
   largest package; Codex if its quota allows, otherwise Mistral.
2. **Q11b, the root and column caches.** C7 (with its measurement first) and the root solvers of C5.
   Independent of Q11a except for C1's files; start after Q11a is merged to avoid conflicts.
3. **Q11c, inference and EM.** C8 and C9 in Mycelium and MyceliumLearning. Independent of Q11a and
   Q11b; can run beside Q11a.
4. **Q11d, the consumers.** `VariationalDiffusion._newton_system` and its adjoints on a linear cache
   made once per Newton system; the graph adjoint of MyceliumLearning and ImplicitLayers' adjoints where
   they solve repeatedly with one operator. After Q11a and Q11b. Measured before and after with
   `bench/` scripts that already time these paths; numbers in this note.

Q12 then extends the budgets of the Tests section to the message kernels.

## Open questions

- Whether `solve!` should return a solution object (SciML's `LinearSolution`) instead of the tuple.
  Chosen: the tuple, as every function of the package returns now.
- Whether a Newton system in VariationalDiffusion should reuse one GMRES cache across Newton steps
  (`reinit!(A = new_operator)`) or across columns. Answered by Q11d's measurement (C10): neither,
  since the workspace is at most 0.06 % of a query's bytes.
