#implementation

> One root-finder serves both directions of a DEQ, because both directions are the *same
> residual* solved for a different variable. That is the entire reason a DEQ is worth
> expressing as a factor.

> Sources: [[Shared Solver Layer]] (D2–D7), Montoison and Orban (2023), *Krylov.jl*, p. 1 (operator products); Saad and Schultz (1986), GMRES; code: `solve.jl`, `deq.jl`, `../ext/ImplicitLayersEnzymeCoreExt.jl`, `../ext/ImplicitLayersMooncakeExt.jl`, `../test/parameter_ad.jl`, `../test/solver_numerics.jl`
>
> Bibliography: [[Bibliography#^montoison2023krylov|Montoison & Orban 2023]] · [[Bibliography#^saad1986gmres|Saad & Schultz 1986]]
>
> Theory (CT-ML wiki): [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 1. Root solvers and the convergence caveat

$$
\text{Picard: } u \leftarrow u - \beta F(u)
\qquad\qquad
\text{Broyden: } u \leftarrow u - H F(u),\quad H \approx J^{-1}
$$

For the DEQ residual $F(z) = z - g(z,x)$, Picard *is* "keep applying the layer":
$z \leftarrow (1-\beta)z + \beta g(z,x)$. A contraction is **sufficient for convergence**, which is [[Implicit Learners]]'s recorded caveat —
*"this only works if the iteration converges, and unconstrained DEQs need not"* — and the
test suite makes it concrete: a linear cell with $\rho(W) = 1.6$ has a perfectly good unique
fixed point that Picard cannot reach and Broyden reaches in a handful of steps.

Broyden is initialised with $H_0 = I$, which makes its first step

$$u_1 = u_0 - I\cdot F(u_0) = u_0 - (u_0 - g(u_0)) = g(u_0)$$

**exactly a Picard step**, with everything after it the correction Picard never makes.
Asserted in the tests when `init_scale=1`; other scales give damped Picard.
This equality says nothing about later convergence.

All three root algorithms are derivative-free, so inference has no hard AD dependency.
Optional AD of a solved state is a separate IFT calculation. These are also what
`DeepEquilibriumNetworks.jl` does — Broyden and limited-memory Broyden are its workhorses.

## 2. `SolveReport`

`SolveReport` aliases `ImplicitSolvers.SolverReport`. It records the residual
norm in its primal precision and adds a `reason` for the outcome.

A non-convergent solve returns `converged = false` and the caller decides. That is
[[Inversions and Bayesian Lenses]]'s position quoted directly: *a solver that stopped early is simply an
inexact inversion, and the loss records the cost.* Throwing would make a legal-but-poor
inversion into an error.

`nfe` is reported alongside `iterations` because iteration count is meaningless when a
Broyden step and a Picard step cost differently — `DeepEquilibriumNetworks.jl` reports it in
its `DeepEquilibriumSolution` for the same reason.

## 3. The implicit function theorem

$$
(I - \partial_z g)\frac{\partial z^\ast}{\partial x} = \partial_x g
\qquad\Longrightarrow\qquad
\frac{\partial z^\ast}{\partial x} = (I - \partial_z g)^{-1}\partial_x g
$$

**One linear solve, no unrolling** — the property that makes implicit layers $O(1)$ in memory
and the reason [[Implicit Learners]] lists the IFT as this family's backward pass. See
[[Backpropagation by the Implicit Function Theorem]].

`ift_sensitivity` throws `SingularException` when $I - \partial_z g$ is singular, and that
deserves emphasis:

> [!important] A singular $I - \partial_z g$ prevents applying the IFT
> It means the IFT does not establish a locally differentiable inverse; the relation may branch
> there, but uniqueness alone is not ruled out. The algebraic family calls that locus the discriminant
> ([[Branches and the Discriminant]]); it is literally the same phenomenon in a different
> model class, and it produces the same failure. Two of the three
> [[Implicit Learners]] families therefore fail in the same place for the same reason, which
> the vault had not previously connected.

## 4. Implementation difficulties

### 4.1 Optional AD uses the implicit function theorem

`fd_jacobian` is the shared central-difference reference. `deq_sensitivity(...; wrt=:ps,
ad)` and the differentiable `solve_state(...; ad)` use optional DI derivatives instead.
For a residual $r(z,u)=0$ they solve

$$
D_u z^* = -(D_z r)^{-1} D_u r.
$$

The ChainRulesCore weak extension supplies an `rrule` for the internal solved-state
primitive. A cotangent $v$ gives $\lambda$ by $(D_z r)^\top\lambda=v$, then
$\bar u=-(D_u r)^\top\lambda$ via a backend VJP. The ForwardDiff weak extension
strips duals before the root solve, obtains residual JVPs in their seed directions,
and solves the same linear system to rebuild the root's duals. The rules
differentiate the residual at the solved point. Both the input and parameters
are active. The initial guess, solve report and returned Lux state are
nondifferentiated bookkeeping.

On the CPU, `DenseIFT` wraps the residual Jacobian or its transpose in a
`DenseIFTSystem`: its first solve makes an `ImplicitSolvers` `DenseSolve` cache
(one factorisation), and every later right-hand side is `reinit!(cache; b)` and
`solve!` on it, under a lock, returning a copy; a right-hand side of another
element type gets a fresh cache. So a ForwardDiff Jacobian factorises once per
chunk of partials instead of once per partial, and a reverse-mode Jacobian once
in all instead of once per row; each solve's result is bitwise that of a fresh
`adjoint_solve` (Q11d, `test/ift_cache.jl`; `bench/deq_ift.md`: 10–30 % faster
from $n = 32$). The residual already includes the identity term in the state
polarity. The input polarity uses the input residual Jacobian directly. The
dedicated HVP solves its two adjoint systems on one `DenseIFTSystem` and differentiates
twice along the direction only (L19, see "No Hessian is formed" below). The reference APIs `ift_sensitivity` and
`deq_sensitivity` solve matrix right-hand sides with one factorization.

AD requires a converged root and a nonsingular residual Jacobian. A singular Jacobian
means the IFT gives no local inverse; it does **not** prove nonuniqueness (for example
$r(z)=z^3$ has a unique root and zero derivative there). The default `DenseIFT()` solve is dense: a reverse
backend VJP in the ChainRules rule can avoid parameter-Jacobian storage, but the
Enzyme/Mooncake rules use a dense ForwardDiff VJP. The state Jacobian and its
factorisation cost quadratic storage and cubic factorisation work. An opt-in `KrylovIFT()` path is described below. These primitive rules are first order. `solve_input(...; ad)` now reuses them in
the other polarity. A dedicated dense second-order adjoint is described below;
GPU and additional backends are untested.

The EnzymeCore extension provides native `EnzymeRules.forward`, `augmented_primal`
and `reverse` rules on `_implicit_state`. The rules are **first order only**: the
inner IFT linearisation is `AutoForwardDiff()` in dense mode, so a ForwardDiff
`Dual` element type in an active argument means AD nesting, which is refused at
the rule entry with the message the dedicated HVP uses (IL-L1-enzyme; a dual
input vector is refused earlier, at the Julia dispatch, by the ForwardDiff
extension's own nesting guard). For second order use `deq_hvp`. DI's default `AutoEnzyme()` Jacobian uses
batched forward mode; its scalar gradient uses reverse mode. The Mooncake extension
registers a native reverse `rrule!!` with `@is_primitive`; it accumulates the joint
vector cotangent in Mooncake's mutable forward data. Neither uses `@from_rrule`.
Both extensions also require ForwardDiff to be loaded. In dense mode they use `AutoForwardDiff()`
through DI for the residual state Jacobian, JVPs and VJPs: these evaluate only
`_joint_residual`, never the solve primitive. `deq_sensitivity` uses this same inner
backend for Enzyme/Mooncake. ForwardDiff VJPs here form a dense residual Jacobian;
this is a small-system reference, not a matrix-free implementation. The reverse
rules factor the transposed state Jacobian once per primal solve.

Only the joint vector is active. `_solve_metadata` makes the backend, model,
parameter template, state and initial guess constant to Enzyme. The template supplies
shapes, not parameter values. `_joint_vector` copies inputs and flattened parameters
separately: tracing `vcat(constant_input, active_parameters)` merges their activities
in Julia's copy loop and fails Enzyme's static activity analysis. ChainRules supplies
the corresponding slicing pullback for this packing helper. Array parameter leaves
are materialised before packing to avoid array/view union types. ForwardDiff strips
duals from initial guesses even when only the initial guess is active.

`test/parameter_ad.jl` checks all four backends against the linear-cell closed form
and central differences, including active warm starts, a zero warm-start-only
Jacobian and a nonzero downstream scalar loss. Nonlinear scalar parameters,
nonempty Lux state, endpoint gradients and graph parameter steps have separate checks.

### 4.2 Dense and limited-memory Broyden

The default `BroydenSolver` still stores an $O(n^2)$ inverse. Opt-in
`LimitedBroydenSolver(memory=m)` stores transformed secant pairs $(a_i,b_i)$:

$$
H_k=\alpha I+\sum_i a_i b_i^\top,\qquad
 a_k=\frac{s_k-H_k y_k}{s_k^\top H_k y_k},\qquad b_k=H_k^\top s_k.
$$

Here $s_k=u_{k+1}-u_k$, $y_k=F(u_{k+1})-F(u_k)$ and $\alpha$ is `init_scale`.
This is the same good inverse Broyden update as the dense solver. Products with
$H_k$ and $H_k^\top$ cost $O(mn)$. Both solvers use the relative guard
$\sqrt{\epsilon_T}\lVert s_k\rVert\lVert H_k y_k\rVert$ in the shared
update. At capacity the oldest rank-one correction is removed, without
recomputing the retained corrections.
These are transformed secant pairs, not a multisecant interpolation of the last
raw $(s,y)$ pairs: eviction need not preserve the latest secant equation and can
slow convergence. There is no line search or global convergence guarantee.

Without eviction, iterates agree with dense Broyden up to roundoff; arithmetic
order differs, so bitwise equality is not claimed. The first step is
$u_1=u_0-\alpha F(u_0)$, exactly damped Picard (ordinary Picard for $\alpha=1$).
The shared report distinguishes nonfinite residuals from an exhausted iteration
budget and records how many residual evaluations took place. Tests cover full
iteration traces, finite memory, degenerate updates and nonfinite residuals.

Anderson acceleration is likewise absent, and is the other solver DEQ implementations
commonly use.

### 4.3 Root tolerances

`PicardSolver`, `BroydenSolver` and `LimitedBroydenSolver` keep their
constructor keywords and delegate `solve_root` to `ImplicitSolvers`. The
settings are validated at construction (IL-L1-solvers): `maxiters` must be
nonnegative (zero stays allowed), `memory` at least one, `init_scale` finite and
nonzero, and `damping` a finite real — the domain `ImplicitSolvers.Picard`
documents, which does not restrict it to $(0,1]$. The default `Tolerance()` tests

$$
\lVert F(u)\rVert_2 \le \text{atol} + \text{rtol}\lVert u\rVert_2.
$$

Each default component is $\max(10^{-9},30\epsilon_T)$ in the residual's
primal precision. To request the old absolute stopping bound, pass a real
`tol`. The constructor translates it to `Tolerance(atol=tol, rtol=0)`.

### 4.4 Root state is fixed during `solve_state`

A fixed-point solve must evaluate one fixed residual, including its incoming Lux state.
`solve_state` now holds that state fixed through the root iterations and advances it once
at the final root. This also defines the equation used by the IFT. State is not an
additional implicit variable. A cell that mutates arrays in its incoming state in place
violates this functional contract. `solve_input(...; ad)` uses this same contract;
without `ad`, it retains legacy `Ref` state threading to preserve the existing API.
For stateful cells these are deliberately different equations, so the legacy
trajectory is not a derivative oracle for the AD solve.

Related: [[deq]], [[flow]], [[neuralode]], [[The Equilibrium Family]],
[[Backpropagation by the Implicit Function Theorem]], [[Branches and the Discriminant]]

Solved-state IFT AD accepts `AutoForwardDiff()`, `AutoZygote()`, `AutoEnzyme()` and
`AutoMooncake()`. Plain `AutoEnzyme()` works for these DEQ rules without runtime
activity; the built-in ODE stage fold requires an explicit runtime-activity mode
(see [[neuralode]]). Other solve backends are rejected explicitly. Missing Enzyme/Mooncake
extensions also raise an error before the solve; load DI, the backend and ForwardDiff.
Pass the backend to `solve_state` as well as the outer derivative.

For Enzyme outer functions that capture arrays which they only read, use DI constant contexts (as
the tests do), or explicitly set `AutoEnzyme(function_annotation=Enzyme.Const)`. **`Const` on a
closure that writes into a captured array gives a gradient of zero, with no error** (see the
boundary section below). Without an annotation,
Enzyme may raise `EnzymeMutabilityException`; which closures it refuses depends on its version
(see *Outer Enzyme closure boundary* below). It is outside the solve rule. With the linear-cell
fixture from `test/runtests.jl`:

```julia
using Enzyme, ADTypes, DifferentiationInterface, ForwardDiff
function closure_probe(f, x, ps, st)
    θ, off = LenticulumCore._flatten(ps), LenticulumCore.offset_tree(ps)
    ad = AutoEnzyme()
    loss = θ -> first(solve_state(f, x,
        LenticulumCore._unflatten(θ, off, ps), st; ad))
    DifferentiationInterface.jacobian(loss, ad, θ) # Enzyme ≤ 0.13.242: EnzymeMutabilityException
end
# f = DEQFactor(CELL, (x=2,z=2)); ps, st = LuxCore.setup(Xoshiro(3), f)
# closure_probe(f, [0.7, -0.3], ps, st)
```

Validation including the runtime-activity flow follow-up (2026-10-26, Julia 1.13.1, CPU):
`julia --project=<package> -e 'using Pkg; @time Pkg.test()'` passed with the following
counts (sum of top-level test summaries) and `Pkg.test()` wall times:

| Package | Passed | Time |
|---|---:|---:|
| ImplicitLayers | 995 | 255.1 s |
| LenticulumCore | 316 | 46.8 s |
| Mycelium | 494 | 11.2 s |

The implicit environment resolved DI 0.7.21, Enzyme 0.13.216, EnzymeCore 0.8.26,
Mooncake 0.5.65 and ForwardDiff 1.4.6. The solve tests also exercise explicitly
selected Enzyme forward gradients and reverse Jacobians, besides DI's default modes.
DEQ graph learning holds messages fixed; it differentiates endpoint residuals, not
message schedules. Its final `solve_state` check is a primal validation of the learned
parameter, separate from the solved-state derivative oracles.

Both runtime-activity Enzyme modes pass the Euler/RK4 and ODE graph learning checks;
plain `AutoEnzyme()` still passes DEQ and scored LuxFactor checks. The separate
activity extension requires only DI and EnzymeCore. The vault build passes with
246 HTML pages and no KaTeX errors; `julia --project=docs docs/make.jl` passes in
435.9 s (including tutorial execution and the vault). It reports size warnings for
the core API page and search index. Both builds use a disposable `QUARTZ_DIR` copy
with its checkout/clean EXIT hook removed.

## Matrix-free first-order IFT (LP-002 follow-up)

```julia
using DifferentiationInterface
f = DEQFactor(cell, (x=200, z=200); solver=PicardSolver(tol=1e-12),
              ift=KrylovIFT(rtol=1e-10, atol=1e-12, itmax=400, memory=20))
z, report, stnew = solve_state(f, x, ps, st; ad)
```

The IFT option selects the linear solve inside the AD rules. For $r(z,u)=0$, forward rules
solve $D_z r\,\delta z=-D_u r\,\delta u$ using residual JVPs. Reverse rules solve
$(D_z r)^\top v=\bar z$ with residual VJPs and return $-(D_u r)^\top v$.
ChainRules uses the supplied reverse backend; the native Enzyme and Mooncake
rules use their own reverse backend in Krylov mode. Enzyme's inner VJPs enable
runtime activity and a constant function annotation to handle mixed constant/active
cell inputs; users can still select plain `AutoEnzyme()` for the outer DEQ rule. ForwardDiff remains the inner
JVP backend for the Enzyme forward rule. Dense mode retains its existing
ForwardDiff linearisation for native Enzyme/Mooncake rules.

The DifferentiationInterface extension prepares the matrix-free products and
passes them to `ImplicitSolvers.adjoint_solve` with `GMRES`. This covers real,
complex and preconditioned linear systems. `memory` is the restart length and
a zero `itmax` selects twice the dimension of the linear system.
`on_solve` receives the iteration count, true residual and convergence flag.
A failed solve throws `ArgumentError`.

`test/lp002_followups.jl` checks all four existing backends plus explicit Enzyme
forward/reverse modes on the two-dimensional linear oracle, including forced
nonconvergence. A 200-dimensional random contractive cell checks scalar gradients
against $(I-W)^{-\top}z^*$ and overrides `_root_jacobian` to throw if called.
This guards the state-Jacobian entry point independently of AD chunk size.
`deq_sensitivity` and `ift_sensitivity` remain dense reference APIs; selecting
Krylov on the factor changes differentiable `solve_state`, not those APIs.
Select Picard or LimitedBroydenSolver for a primal without a dense inverse.
Hardware GPUs and complex parameters remain untested. The dedicated second-order
rule has the scope described below.


## Solver numerics follow-up (2026-10-27)

### Preconditioning and measurement

`KrylovIFT(precond=...)` accepts a left operator or a factory returning an
operator or `(; left=M, right=N)`. Omitted sides act as the identity. A factory receives the current
`operator`, `transposed`, `factor`, `solved` (channel name), `joint`, `root`, `template`, `offsets`, and
incoming `state`. The joint vector is observed channel then parameters, in either
polarity. The solver applies operators with buffered `mul!`, or `ldiv!` when `ldiv=true`. With the default `ldiv=false`, supply approximate inverses: GMRES
operates on $MAN$ and recovers the unknown through $N$. Factories are responsible
for orientation, including transposing their preconditioners for reverse solves.
A preconditioner given as a plain `AbstractMatrix` is factorised once at entry
(`LinearAlgebra.factorize`), because `ldiv!` needs a factorization and not the raw
matrix, and the `ldiv!`/`mul!` buffer takes the promoted element type of the
right-hand side and the preconditioner, so a Float64 preconditioner does not
narrow a Float32 system (IL-M5-preconditioner). Preconditioner construction is
bookkeeping, without parameter derivatives.

`JacobiIFT()` supplies an inverse diagonal on the left. It probes the current
operator with each coordinate basis vector: $n$ JVPs in forward mode or $n$ VJPs
in reverse mode, $O(n)$ storage, no matrix. This setup can be expensive and is
not a stochastic diagonal estimator. Nonfinite or small diagonal entries throw;
`ldiv=true` with this inverse preconditioner also throws. No forward Broyden
history is reused: doing so would require retaining solver workspace in the
primitive and defining its orientation for both polarities.

`on_solve = report -> ...` receives iterations, actual residual and solved status
for each RHS. GMRES checks the original residual after every cycle and can
restart if its estimate met the cycle target early. That check uses one original
operator product and the shared tolerance rule.
The defaults remain `DenseIFT()` and `BroydenSolver()`.

### Reverse-input first-order IFT

LP-002's history and [[deq]] describe “different variable held fixed.” We interpret
“reverse-input solve rules” as differentiating `solve_input` with observed $z$,
not as the input cotangent of `solve_state` (which was already tested).
For $r(x,z,\theta)=0$ with square nonsingular $r_x$:

$$
\delta x=-r_x^{-1}(r_z\delta z+r_\theta\delta\theta),\qquad
r_x^\top\lambda=\bar x,\qquad
(\bar z,\bar\theta)=-(r_z,r_\theta)^\top\lambda.
$$

An internal problem adapter swaps the residual coordinate solved by the existing
primitive. Thus ForwardDiff, ChainRules/Zygote, native Enzyme forward/reverse and
Mooncake use the same rules, dense or Krylov. No duplicated AD rules trace the
root iterations. The initial guess has zero derivative, including an active
warm start. Nonconverged roots and singular residual Jacobians fail as in
`solve_state`. Square shape alone does not ensure local invertibility.

### Dedicated second-order adjoint

`deq_hvp(loss, f, x, ps, st, direction; wrt=:ps, ad=AutoForwardDiff())`
returns a flat Hessian-vector product for `loss(zstar)`. `:x` selects the input
block; `:joint` selects input followed by flattened parameters and includes mixed
blocks. The loss has no direct input/parameter dependence. `DenseIFT()` and CPU
real floating-point arrays are required. Other backend selections are rejected
with `ArgumentError`. This is an explicit second-order API, not an arbitrary
nested derivative rule for the solve primitive.

Write $u=(x,\theta)$, $J=r_z$, $B=r_u$, $Jt=-Bv$ and
$J^\top\lambda=L_z$. At fixed $\lambda$ compute

$$
c=\nabla^2_{(z,u)}(\lambda^\top r)\begin{pmatrix}t\\v\end{pmatrix},\qquad
J^\top\dot\lambda=L_{zz}t-c_z,\qquad
\nabla_u^2 L(z^*(u))v=-B^\top\dot\lambda-c_u.
$$

No Hessian is formed (L19). ForwardDiff builds $J$, and $Bv$ as one directional derivative. The curvature $c$ is the gradient of
$\partial_\epsilon\,\lambda^\top r(z+\epsilon t,u+\epsilon v)$ at $\epsilon=0$, and the last line is one gradient in the selected coordinates of $u$ only. So an input
direction costs about $2n$ coordinates of nested duals, and a parameter direction the number of parameters, each in chunks of up to 12. Only residuals and loss
are differentiated twice; the root finder is never traced. The dense state Jacobian and its factorisation remain, and a pass over a large parameter tree is still
forward mode: its cost is the number of parameters over 12 residual evaluations. State and warm start are fixed and
carry no tangent. The HVP API itself has no higher-order rule.

The direction may be any real vector: an integer basis vector is converted to
the primal float type on assignment (IL-M4-integer-direction); a ForwardDiff
dual or non-real direction is refused. Zero-partial ForwardDiff duals in the
solved-state rebuild are handled explicitly with a typed empty partial tuple
(IL-M4-zero-partials). Every active input — the input vector, the parameter
tree, the direction and the initial state — is device-checked before flattening
and solving, so a device argument gets the CPU-only HVP error instead of a
failure deeper down (IL-M4-device-checks).

ForwardDiff nesting of the solve primitive and ForwardDiff over the other three
solve backends are rejected. The ChainRules pullback also has an explicit nested
reverse guard. Use the dedicated adjoint instead of composing backend tapes;
other native mixed/nested Enzyme/Mooncake tapes are outside the supported API.

`test/solver_numerics.jl` records iteration counts and checks linear full-trace
Broyden agreement, reverse-input closed forms and nonlinear branches, fixed state,
left/right and inverse/solve preconditioner conventions, and HVPs against an
analytic linear solution, scalar second derivatives and central differences of
first-order IFT gradients. Measurements and full verification are recorded in
[[LP-002 The Jacobian side is not implemented]].


## Batch A: retained Broyden history (2026-10-27)

`KrylovIFT(precond=BroydenIFT())` opts into the actual forward
`LimitedBroydenSolver` inverse history. Each solve owns its correction vectors;
there is no global cache and no repeat solve. A private report carries history
across the AD primitive; the public return remains `SolveReport`. Every backend
passes that history into linear preparation. Repeated pullbacks only read it.

For `H = scale*I + sum(aᵢ*bᵢ')`, the left inverse preconditioner applies H in
forward solves and H' in transposed solves (swap the two vector lists). This
also handles reverse polarity: history approximates the inverse of the residual
Jacobian in the actually solved coordinate, including its sign. It requires
`LimitedBroydenSolver` and `ldiv=false`; unsupported choices throw. A root warm
start may yield no secants, leaving just the initial scaled identity. Eviction
or poor secant information can reduce quality; no speedup is guaranteed. The
original residual decides convergence. If restarted GMRES stalls,
`BroydenIFT` can make up to two additional correction solves from the true
residual. They share the linear iteration budget and `on_solve.iterations`
includes the corrections. A correction whose solve is nonfinite is rejected
before it touches the accepted iterate: the finite iterate is retained with its
own residual and the report says nonfinite (IL-M5-nonfinite). Failure after
refinement throws.

`test/lp002_batch_a.jl` measures GMRES counts on a rotated, nonsymmetric,
ill-conditioned linear problem, with no preconditioner, Jacobi and retained
Broyden. It checks gradients against DenseIFT on four backends, explicitly
checks H/H' application, and checks both solve polarities. Counts exclude
forward root work and Jacobi setup; they do not establish a wall-time speedup.

### Outer Enzyme closure boundary

Enzyme decides the activity of the outer function before the implicit rule runs, so an outer
closure over arrays may be refused with `EnzymeMutabilityException`. The rule cannot annotate
that closure. Changing arbitrary DI calls would mean intercepting methods owned by DI and
Enzyme, and treating every captured array as constant could discard closure data that is active
on purpose, so no global rule is installed. Library-owned derivatives put their callable and
context in `DI.Constant`.

Which closures are refused depends on the Enzyme version (measured 2027-01-02, Julia 1.13.4,
CPU, DI 0.7.22, ForwardDiff 1.5.1; random `tanh` and linear cells of dimension 1 to 5, 12 seeds,
plain, Reverse, Forward and runtime-activity `AutoEnzyme()`, each value compared with
ForwardDiff, the linear cells also with the gradient by hand):

| the closure captures the arrays and differentiates | 0.13.242 | 0.13.244, 0.13.247 |
|---|---|---|
| the parameters through `solve_state` (gradient, Jacobian) | refused | right |
| the observed input through `solve_state` | refused | refused |
| the parameters through `solve_input` | refused | refused |
| through a captured buffer that the closure writes first | refused | refused |

No call returned a wrong value on any of the three versions, and
`function_annotation=Enzyme.Duplicated` was right in every case. A refusal is therefore still
possible. For captured arrays that are only read, `AutoEnzyme(function_annotation=Enzyme.Const)`
or DI constant contexts work on all three versions.

**`Const` is a promise that nothing captured carries a derivative, and Enzyme does not check it.**
A closure that writes the differentiated value into a captured buffer, annotated `Const`, returns
**zero without an error**, through `solve_state` too (parameters and observed input; default,
Reverse, Forward and both runtime-activity modes; all three versions; measured 2027-01-02):

```julia
function silently_zero(θ)
    cache = zero(θ)                  # captured by the closure, written on each call
    loss = t -> (cache .= t; sum(abs2, cache))
    DifferentiationInterface.gradient(loss,
        AutoEnzyme(function_annotation=Enzyme.Const), θ)   # 0, not 2θ
end
```

The same closure over the factor of the probe above (`solve_state` inside, factor and data local)
behaves alike. A captured buffer that the closure writes needs
`function_annotation=Enzyme.Duplicated` (right in every case tried) or a `DI.Cache` context
(right on 0.13.244 and 0.13.247, refused on 0.13.242). Passed as `DI.Constant` it was refused.

`test/lp002_batch_a.jl` accepts a refusal or the right value;
`examples/lp002_enzyme_limits.jl` prints which of the two the installed version gives.


## Device arrays: LP-002 batch B (2026-10-27)

The shared solvers keep primal vectors, dense Broyden's inverse, and limited
Broyden's secant vectors on the input backend. Their coefficients use the
problem's precision. The GPUArraysCore extension allocates a missing device
initial guess with `similar(observed, n)`. A missing CPU guess uses the
floating-point type of the observed argument.

Jacobi setup forms basis vectors by broadcast and reads diagonal slices without
host scalar indexing. GMRES tolerances are converted to its RHS real element type:
the previous Float64 keywords caused a type error with Float32 RHSs. User left/right
inverse operators, left `ldiv=true`, Jacobi and retained Broyden preconditioning are
checked on nonsymmetric two-dimensional residuals. The original residual check and
convergence failures remain in force. Very tight default tolerances need loosening
for Float32; the API does not silently change a user's convergence criteria.

`test/device_arrays.jl` uses JLArrays with `allowscalar(false)`, Float32/Float64,
closed-form linear roots and IFT products. Both solve polarities are covered with
Zygote and ForwardDiff. ForwardDiff dual reconstruction broadcasts over whole
columns instead of scalar-indexing each root component. Core's device ForwardDiff
entry points assemble directional DI pushforwards, avoiding native vector seeding.
This costs one direction per active coordinate and is a small-problem reference,
not a claim of scalable forward parameter differentiation.

JLArrays has no device LU on the tested stack. DenseIFT attempts the backend
factorisation and reports an ArgumentError pointing to KrylovIFT on failure; it
never copies a Jacobian to the CPU. DenseIFT success on hardware GPUs is untested.
Enzyme/Mooncake device solve/parameter entry points are explicitly unsupported.
Second-order adjoints and finite-difference reference derivatives require CPU
arrays. No CUDA/ROCm execution or performance result is claimed.


### Retained history in AD rules

`BroydenIFT` retains the correction vectors from the shared
`solve_root(...; history)`. The internal report keeps history outside its type
parameters so the native Enzyme rule has a concrete return type even when the
residual controls the history's array types. The public solve returns the
shared report. Retaining history adds no root or residual evaluations.

The existing non-diagonal history oracles in `test/lp002_batch_a.jl` check reverse
and batched forward derivatives, both orientations, eviction and warm starts.
The focused reproduction also uses explicit bounds checking. This adds no
Enzyme device or nested-AD rule.

## Finite-difference steps and residual norms (2026-10-29, LP-019 items 4 and 10)

`fd_jacobian` added $h = \varepsilon\max(1, |u_j|)$ to $u_j$ in the element type and divided by
the unrounded $h$. In Float32 the probe $1 + 10^{-7}$ rounds to $1 + 2^{-23}$, so the identity's
Jacobian came out as 1.1920929; in Float16 the probe vanished and the Jacobian was 0. Even in
Float64 the identity gave $1 + 5.8\cdot10^{-10}$. The shared `fd_jacobian`
uses the actual distance between two rounded probes. Its `step` keyword
defaults to $\sqrt[3]{\epsilon_T}$ before scaling by the coordinate.
`flow.jl`'s `_divergence` still uses a forward probe with `_fd_step` and
relative step $\max(10^{-7}, \sqrt{\varepsilon_T})$.

`_norm` was `sqrt(sum(abs2, v))`, which underflows: a constant residual `[1e-200]` with
`tol = 1e-210` was reported converged at iteration 0 by Picard, Broyden and limited Broyden,
although there is no root. It is now `LinearAlgebra.norm`, which rescales. Tested in
`test/lp019.jl`.

After review (2026-10-30): the default step uses `eps` of the element type when it is defined,
which for a ForwardDiff dual is its primal's (Float16 duals had kept $10^{-7}$ and a zero
increment); a step that does not change $x$ throws. `_norm` returns the norm in the residual's
own precision: converting to Float64 underflowed a BigFloat residual of $10^{-400}$.

LP-114 (Q44): `_fd_step` chooses the increment from the primal value
(`LenticulumCore.stop_gradient` strips ForwardDiff duals), and the returned increment carries
no derivative: under AD the perturbed point keeps exactly the input's partials, instead of the
step size injecting a spurious one. The value path is unchanged bitwise — primal inputs give
the same rounded increment as before.

`_flow_times` promotes both explicit endpoints with the state's primal real float
type on host and device. NeuralODE resolves omitted endpoints at state precision
before calling this helper. SciML promotes the initial state with the resolved endpoints.
