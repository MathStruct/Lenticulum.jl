#implementation

> Opt-in first-order parameter adjoints of a converged BP message fixed point.
> The dense reference solve and GMRES share the same
> message equation, cuts and fixed-point checks.

> Sources: original derivation from the message fixed-point equation; code:
> `graph_adjoint.jl`, `gradient_couplings.jl`,
> `lib/ImplicitSolvers.jl/src/adjoint.jl`; tests:
> `lib/MyceliumLearning.jl/test/graph_adjoint.jl`, `graph_adjoint_devices.jl`.
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

## Equation and API (2026-10-28)

```julia
free_energy_gradient(store, g, ps, st; ad=AutoZygote(),
    schedule=flooding_schedule(g), adjoint=:implicit,
    maxsweeps=1000, tol=1e-10, damping=0.0,
    linear_solver=:dense, linear_tol=1e-10, linear_maxiter=1000)
```

`parameter_step` forwards the same keywords and retains its deterministic
three-tuple return. The input store is untouched. Reference inference starts
from empty messages at the look-ahead parameters; `nsweeps` only controls the
unrolled driver. The default remains `adjoint=:unrolled`, and all-diagonal
calls without the opt-in use the local fixed-belief derivative (fixed-cavity before LP-020).

Let $m$ concatenate every legal directed message, $\theta$ the active parameters,
and $L(m,\theta)$ the scalarised local free energies plus Bethe variable corrections.
The map $T$ computes **all** candidate messages from the same input store.
It uses the ordinary factor and variable exclusions and damps only outgoing
factor messages, when an old message exists and the belief family supports damping.
The chosen reference schedule finds a root; it does not select a different
fixed-point equation. Sequential, tree, forward/backward, flooding and residual
reference schedules are accepted. Static lists must cover every legal message.

At a differentiable root $m^*=T(m^*,\theta)$,

$$
(I-D_mT)^\top\lambda=\nabla_mL,\qquad
\nabla_\theta L_{\mathrm{total}}=\partial_\theta L+(D_\theta T)^\top\lambda.
$$

The implementation differentiates $L(m^*,\theta)+\lambda^\top T(m^*,\theta)$
with $m^*$ and $\lambda$ held constant. It never differentiates convergence
tests or the reference iterations. This is a local derivative of the selected
root branch. Differentiability and invertibility of $I-D_mT$ are required.
A contraction is sufficient for local invertibility and iteration convergence;
convergence by itself does not prove either differentiability or invertibility.
No spectral-radius bound or uniqueness guarantee is computed.

## Boundaries and representations

Exact and Pathwise couplings are supported; Pathwise still requires Gaussian,
Dirac or uninformative messages. A diagonal/detached attachment replaces each
of its legal directed update rows by their constant reference coordinates. Hence
$\delta m_{\mathrm{cut}}=0$: paths through those rows disappear from the linear
system. Downstream columns can still read the fixed boundary values. Frozen or
intrinsically nonlearnable parameter coordinates are pinned, preserving input
message derivatives through their factors. The mixed system is the fixed-point
counterpart of the cut replay. It agrees with its limiting gradient when the
differentiated replay converges; invertibility alone does not ensure that limit.
This need not be the ordinary derivative of the converged primal objective
with no cuts.

The coordinate adapter supports CPU real floating Gaussian canonical parameters
(`Vector` information vector, dense `Matrix` or vector-backed `Diagonal` precision),
numeric scalar/CPU-array Diracs, and coordinate-free Trivial messages. Dense
precisions use all matrix entries; diagonal precisions use their diagonal only.
Message families, shapes, polarity choices and support must be locally stable.
There is no device coordinate adapter, implicit score estimator, state derivative,
higher-order rule, arbitrary outer-AD rule, or differentiation of graph structure.

Incoming state and every state returned by a message update must be
recursively empty. Stateful
factors would require either a larger fixed-point equation including state or a
specified fixed-state map; silently dropping state is not such a specification.
Reference differences (`ad=nothing`), DI ForwardDiff and Zygote are the tested
backend choices. Unsupported backends, messages, states and solver choices throw
`ArgumentError`.

## Validation, cost and difficulties

The reference loop verifies convergence and then checks every ordinary synchronous
BP row before applying derivative cuts. This avoids trusting the ordinary one-sweep
TreeSchedule report for damped or manually assembled schedules.

- `:dense` (default) builds one message Jacobian and passes the matrix
  $I-(D_mT)^\top$ to ImplicitSolvers' dense LU solver. Graph-level diagnostics
  report singular systems or nonfinite values as `ArgumentError`.
- `:gmres` calls ImplicitSolvers' `fixed_point_adjoint` with the transposed message
  Jacobian: its action with Zygote (matrix-free), the assembled matrix with ForwardDiff
  and reference differences ("Which linear solver (Q59)" below). It uses restart length `min(N, 30)` for
  $N$ message coordinates and at most `linear_maxiter` Arnoldi steps. A failed
  solve reports the shared solver's reason in an `ArgumentError`.
- `:krylov` is an alias of `:gmres` kept for existing callers.
  `test/graph_adjoint.jl` checks the two spellings give bitwise equal gradients.

The shared solvers receive `Tolerance(atol=linear_tol/2, rtol=linear_tol/2)`.
For $s = \lVert\mathrm{rhs}\rVert$ and $\tau = \texttt{linear\_tol}$, the shared bound
$\tau(1+s)/2$ is at most $\tau\max(1,s)$.
Every returned solution still undergoes the graph's original residual check,
`norm(A*λ - rhs) <= linear_tol * max(1,norm(rhs))`, using the transposed
Jacobian action. This check also governs the acceptance of a finite dense
solution after successful factorization. Tight finite-difference linear
tolerances can fail due to cancellation.

For $N$ message coordinates, dense assembly stores $O(N^2)$ entries and dense LU
costs $O(N^3)$. GMRES stores $O(\min(N,30)N)$ Krylov vectors. With Zygote it applies
$v\mapsto v-(D_mT)^\top v$ with one reverse pass; with ForwardDiff and reference differences it
stores the $O(N^2)$ entries of the Jacobian too.
Reference inference and AD workspace add to these costs. One evaluation of the map, and one
reverse pass through it (a GMRES product, the right-hand side), is linear in the graph since I17:
`_coordinate_store` builds the store in one pass, with an `rrule` that packs each message's cotangent
into its coordinates (a `Diagonal` precision by its diagonal), and `_graph_update` reads the store once
per task as a local store (`_task_reads`) and the parameters once (`_subtrees`). Before, it copied
edge-sized vectors per task, and Zygote's cotangents of the reads were as wide as the store and `ps`:
O(tasks × edges). Measured in [[gradient_couplings]], "Reverse mode by message versions (I17)".
Its differentiation memory does not grow with the reference sweep count.

### Which linear solver (Q59, 2026-12-31)

ForwardDiff has no cheap transposed product: $(D_mT)^\top v$ is the gradient of $v^\top T$, and forward mode
computes it with $\lceil N/12\rceil$ evaluations of the map (chunk 12), as many as the whole Jacobian takes. Reference
differences take $2N+1$, also as many. Until Q59 `:gmres` paid this in every product. On a tree and without damping the message
Jacobian is nilpotent (a message depends on the messages before it; a damped one also keeps `damping` times its old value, which is on
the diagonal), so without restarts GMRES needs at most as many iterations as the longest path has messages, and on a chain that length, $N$ and the cost of one evaluation all grow with the steps: the work was cubic. Counted
on the chain of `benchmark/kalman.jl`, with a counter in the map:

| steps | $N$ | GMRES iterations | evaluations, `:dense` | `:gmres` before | `:gmres` now |
|---|---|---|---|---|---|
| 1 | 58 | 6 | 11 | 46 | 11 |
| 3 | 150 | 10 | 29 | 172 | 29 |
| 8 | 380 | 20 | 72 | 744 | 72 |
| 16 | 748 | 60 (36 without restarts) | 142 | 4048 | 142 |

(The counts include the right-hand side and the final residual check, not the reference sweeps or the parameter gradient.)
Now `_graph_linear_solve` assembles the Jacobian once for these two backends (`_columnwise`) and GMRES multiplies with the
matrix. `test/graph_adjoint.jl` ("Q59") asserts that `:gmres` evaluates the map as often as `:dense`, and compares the gradients
with `:dense`, differences and the joint Gaussian. The price is memory: the matrix has $N^2$ entries where the products needed none.
A graph too large for that matrix needs Zygote; with ForwardDiff its products would take $\lceil N/12\rceil$ evaluations each.

`bench/graph_adjoint_solvers.jl` (Julia 1.13.4, one thread, a cloud container; ms, the minimum of five runs):

| steps | ForwardDiff `:dense` | ForwardDiff `:gmres` | Zygote `:dense` | Zygote `:gmres` |
|---|---|---|---|---|
| 1 | 4.5 | 3.3 | 43 | 34 |
| 3 | 12 | 11 | 212 | 60 |
| 8 | 51 | 47 | 858 | 174 |
| 16 | 186 | 177 | 3292 | 894 |
| 32 | 854 | 840 | 14885 | 2327 |

Before, in the same container and by a separate timing loop, ForwardDiff with `:gmres` took 7.0, 38, 383 and 3856 ms at 1, 3, 8 and 16
steps, and `:dense` 2.6, 10, 55 and 230 ms.

- **ForwardDiff** (and differences): either solver; they cost the same up to the solve itself, which is small here.
  `:dense` also reports a singular $I-D_mT$ as such.
- **Zygote**: `:gmres`. A product is one reverse pass, while `:dense` needs one reverse pass per message coordinate.
- On these chains ForwardDiff was the faster backend at every size measured. Assembling its Jacobian grows quadratically with the steps
  and dominates here. The solve is cubic in the end with both solvers: LU costs $O(N^3)$, and a GMRES product with the matrix
  costs $O(N^2)$, once per iteration, whose number grows with the path. Zygote with `:gmres` is quadratic as long as the iterations grow
  with the path. Where the two cross was not measured.

The Jacobian is assembled in the promoted type of the messages and the right-hand side. With Float32 messages, ForwardDiff and
differences give a Float64 right-hand side (the objective's constants), and a difference in Float32 with `ε = 1e-6` is mostly rounding:
`:dense` was refused with `ad = nothing` for this (linear residual 0.01), and so was the first version of the assembled `:gmres` (review
of pull request 290). Test: "Q59: Float32 messages with an assembled Jacobian". With Zygote the right-hand side stays Float32, and
a `linear_tol` below its rounding, 1e-8 for example, can be refused.

Not changed: the restart length of 30. With Zygote a chain whose longest path is longer than that pays for restarts (60 iterations
instead of 36 at 16 steps). The default solver stays `:dense` (P40 is the maintainer's decision).

The final graph residual uses the matrix-free operator action on the returned
adjoint vector. GMRES vectors follow the adjoint RHS's type, including promotion
by CPU scalar objective constants.

The Gaussian fixtures are independent unnormalised unary/pair potentials,
including a correlated two-dimensional dense-precision tree oracle. On a
tree, the Bethe value and gradient agree with the dense global Gaussian $-\log Z$
and converged exact replay. On the loop, references reconverge BP at each parameter
perturbation; the test measures convergence of the unrolled gradient to this
adjoint. Tests also cover cuts, freezing, damping, parameter steps, Diracs and
failure paths. Device replay uses diagonal Gaussian fixtures with scalar indexing
disabled. The device suite checks the CPU-coordinate requirement for all three
implicit solvers and exercises their CPU paths alongside device replay. See
LP-002's dated batch C section for run measurements and verification results.

## To which condition number a gradient is valid (Q68, 2026-12-31)

Measured by `test/q68_implicit_gradients.jl` (slow tier) on random Gaussian loops of three variables, three instances for each column,
against belief propagation in 256-bit arithmetic written in the test. Weak unary potentials bring the spectral radius of $D_mT$
to 1. The entries are the largest relative error of the whole gradient, in norm, so a small component can be worse. The sweep fails above
1e-8 (differences 1e-6) in Float64 and 1e-3 (5e-2) in Float32. Read by two other models (#304), not by a person.

| condition of $I - D_mT$ (radius) | 15 (0.68) | 150 (0.88) | 9600 (0.96) | $9.9\cdot10^5$ (0.988) |
|---|---|---|---|---|
| Float64, ForwardDiff or Zygote, `:dense` or `:gmres` | 4e-11 | 6e-11 | 3e-11 | 5e-12 |
| Float64, differences, `linear_tol = 1e-6` | 1e-9 | 3e-10 | 2e-10 | 2e-10 |
| Float32, ForwardDiff or Zygote, `:dense` | 3e-6 | 6e-6 | 3e-6 | not run |
| Float32, ForwardDiff or Zygote, `:gmres` | 1e-4 | 6e-6 | 2e-6 | not run |
| Float32, differences, `:dense` | 3e-6 | 6e-6 | 3e-6 | not run |
| Float32, differences, `:gmres` | 1e-2 | 6e-4 | 4e-3 | not run |

Measured with the assembled Jacobian of Q59 and OpenBLAS's AVX2 kernels. Float64 has `tol = 1e-10`, `linear_tol = 1e-10`; Float32 `tol = 1e-5`, `linear_tol = 1e-4` (differences `1e-2`). With `tol = 1e-13` two of
the three instances of the last column are refused, because the reference inference does not converge in $10^5$ sweeps (the sweep compares the message).

Diagnosed: a singular $I - D_mT$ with `:dense`, and an inference that has not converged. With `:gmres` a singular system that has no
solution is **not reliably** refused: a $\lambda$ of about the size $|r|/\varepsilon$ or more, for the right-hand side $r$, can hide the residual in
the rounding. At the pitchfork $w = 1$, $b = 0$ of the loop $x = \tanh(wx + b)$ the same call is refused with OpenBLAS's AVX-512 kernels and
returns $4\cdot10^{16}$ with the AVX2 ones; of 81 scales of the loss 35 and 9 were accepted (the slow tier of the same test prints
the count; run it with `OPENBLAS_CORETYPE=SkylakeX` and `Haswell`). What holds, and is tested, is that an accepted number there is at least
$|r|/(10\varepsilon)$. A check of $\varepsilon\,\|\lambda\|$ against the tolerance would refuse it; the driver has
none. Not diagnosed (`@test_broken`, on the same loop):

- a fold, once `maxsweeps` is large enough for the slowing sweeps to meet `tol` before the root is reached;
- an unstable fixed point, reached from a start that is exactly on it. The number is the derivative of that branch, which
  `implicit_pullback` of VariationalDiffusion refuses by default (L35);
- with `:gmres`, a singular system whose right-hand side is zero: $\lambda = 0$ is accepted and the gradient is zero.

## Fully cut factors at fixed beliefs (LP-021, 2026-11-02)

The objective of the coupled drivers (`_graph_scalar`, used by the unrolled replay and by the
implicit adjoint's loss) evaluated every factor's local free energy at its messages. A factor
whose edges are all diagonal or detached has constant messages, so its parameter derivative was
the fixed-message one, which LP-020 showed is not the free-energy gradient: with default couplings
`adjoint = :implicit` was 0.58 off on a three-variable tree, and one `ExactCoupling` edge anywhere
switched every fully cut factor from the default driver's fixed-belief gradient to this one.
`_frozen_beliefs` now evaluates `factor_belief` for those factors at the reference messages,
outside AD, and `_graph_scalar` differentiates `belief_free_energy` at that belief. Factors with a
derivative path, and factors without `factor_belief`, are unchanged. `test/lp021.jl` checks the
all-diagonal, one-exact-edge and all-exact cases against central differences.

## Mixed cuts: couplings only in a replay (LP-021 option 3, 2026-11-04)

At a fixed point the free-energy gradient is the envelope one, whatever the couplings; a coupling
can only change the derivative of a computation that is not at its fixed point, or of another
loss. So `free_energy_gradient` without `schedule` uses the envelope driver for graphs with
diagonal, exact or pathwise couplings (`_deterministic_couplings`; before, non-diagonal edges
required a replay), and `adjoint = :implicit` returns the envelope gradient at its converged fixed
point when the graph is **mixed** (`_mixed_cuts`: a cut and a differentiated edge, both carrying
messages that depend on the parameters; a data factor's edges and an observed variable's do not
count). On a graph that is not mixed the implicit adjoint is kept; it equals the envelope gradient
there (`test/lp021.jl`, `test/graph_adjoint.jl`). A replay with `schedule` still differentiates the
replayed sweeps, and warns on a mixed graph: holding a parameter-dependent message fixed next to
differentiated ones gave errors of 0.18–0.73 against the free-energy gradient, at convergence
(the LP-021 note has the table). Score-function couplings and `StraightThroughFactor` keep the
replay semantics.

## AD backend matrix (Q5)

Measured 2026-11-24 with `lib/MyceliumLearning.jl/test/ad_matrix.jl`.

| Entry point | Zygote | ForwardDiff | Enzyme | Mooncake |
|---|---|---|---|---|
| `free_energy_gradient/unrolled` | pass | pass | broken: refused by us | broken: refused by us |
| `free_energy_gradient/implicit` | pass | pass | broken: refused by us | broken: refused by us |
| `free_energy after infer!` | pass | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `moment_statistics` | broken: mutation/unsupported construct | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |

Both graph adjoints use `ad=nothing` as the reference. The direct differentiation of inference followed by free energy uses the scheduled reference gradient. The EM row varies a latent normal’s mean at a fixed store.

The standalone matrix took 6m50s before the split. The EM statistics row runs with `LENTICULUM_SLOW_TESTS=true` or `only`.

## LP-113 fixes (Q30b)

`_restore_message(x, b::GaussianBelief)` called the two-argument `GaussianBelief` constructor,
dropping `b.improper = true` to `false`. It now passes `b.improper` as the third argument while
preserving the coordinate vector's element type. Test: `LP-113 ML-H5` in `test/lp113.jl`.

The full BP residual is checked on the reference store for every coupling pattern. Mixed cuts then use the envelope derivative directly, including for categorical beliefs.
