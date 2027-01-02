#implementation

> `DEQFactor`: the fixed-point condition $z = g_\theta(z,x)$ kept as a **residual**, so the
> polarity decides which channel to solve for.

> Sources: original residual/adjoint derivations; code: `deq.jl`, `../test/solver_numerics.jl`
>
> Theory (CT-ML wiki): [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## Graph free-energy edge directions

`DEQFactor` declares `Mycelium.uses_cavity == true`: its local free energy evaluates the
residual at incoming points, even though it returns zero if a point is absent.
Graph free-energy evaluation rejects an attached `Emitting()` edge with `ArgumentError`;
use `Bidirectional()` if that channel must also send messages. Missing messages on permitted
edges retain their existing local behaviour. See [[free_energy]] and
[[LP-014 Emitting edges drop the cavity message from the free energy]].

## 1. What SciML gives you, and what it keeps

`DeepEquilibriumNetworks.jl` builds a Lux layer. You hand it a cell and a
`NonlinearSolve.jl` solver, and you get `x ↦ z★(x)` — the relation solved in one direction,
with the solve sealed inside a function and the solve's diagnostics tucked into `st` as a
`DeepEquilibriumSolution`.

Everything in that sentence is good engineering and none of it is a relation any more. The
object that *is* a relation is the residual:

$$r(x,z) = z - g_\theta(z,x), \qquad R_\theta = \{(x,z) : r(x,z) = 0\}$$

which is [[README]]'s definition of an implicit learner, verbatim. `DEQFactor` keeps it, and
therefore gets both directions out of one solver:

| polarity | solves | who can do this |
|---|---|---|
| `x` observed, `z` unobserved | $z = g(z,x)$ for $z$ | SciML's DEQ, and this |
| `z` observed, `x` unobserved | $z = g(z,x)$ for $x$ | **only this** |

Same residual, same `BroydenSolver`, different variable held fixed. The test suite checks
both against the closed form for a linear cell, and checks that they really are inverse to
each other.

## 2. The energy is a proper vector energy

`pointwise_energyspace` is `EuclideanEnergySpace(dim z)` and
`pointwise_scalarisation` is `SquaredNorm` — the
residual is returned as an $\mathbb{R}^n$-valued object, not collapsed to a number.

This is what [[Scalar and Multivariate Energy]] asks every implicit factor to do and what
`VariationalDiffusion.jl`'s factor could not deliver (its `predictor.md` §4.3 records the
inconsistency). Here it comes for free, and it is exactly what the IFT needs — that note's
§6.3 is about needing the Jacobian of the *vector* residual.

The game energy instead has `ScalarEnergySpace()` and `IdentityScalarisation()`:
it contains the squared residual, not the residual vector.

## 3. The reverse direction needs a square residual

Solving $z = g(z,x)$ for `x` is $\dim z$ equations in $\dim x$ unknowns. Unless
$\dim x = \dim z$ it is over- or under-determined, and a root-find is not asking a well-posed
question.

`supports_polarity` refuses that polarity when the dimensions differ, and
`supported_polarities` returns one element rather than two — so a non-square DEQ correctly
reports `isunidirectional == true`, i.e. *it really is just a Lux layer*. Asserted in the
tests.

> The honest reading: the bidirectionality of a DEQ factor is conditional on a shape
> coincidence. A DEQ whose input and state have different widths — which is the common case
> in practice, since the input is usually an embedding — is unidirectional and gains nothing
> from this package over `LuxFactor`. What would help is a least-squares solve for the
> over-determined case and a regularised one for the under-determined case; neither is
> implemented.

## 4. Implementation difficulties

### 4.1 Every message is a `DiracBelief`

A root-find returns a point. Propagating a *distribution* would need the linearisation
`deq_sensitivity` already computes — push a covariance through $\partial z^\ast/\partial x$ —
and somewhere to put it, i.e. a `GaussianBelief`.

**`GaussianBelief` used to live in the top-level `Lenticulum` package**, out of reach of every
`lib/` package. It has moved to `LenticulumCore` (October 2026, [[The Equilibrium Family]] §5),
and `VariationalDiffusion` already returns Laplace Gaussians. For this factor the same is
possible, $\Sigma_y = (\partial z^\ast/\partial x)\,\Sigma_x\,(\partial z^\ast/\partial x)^\top$ from `deq_sensitivity`,
but not built.

### 4.2 The prior warm-starts the solve

The `prior` argument supplies the solver's initial guess. The returned Dirac site does not
condition on that prior; `likelihood_message` therefore uses the default point-lens path.
A conflicting hard prior cannot be combined with that site. The lens game below records
that incompatibility as infinite anchor cost; it does not change the solve into Bayesian
conditioning. No distributional posterior is supplied.

### 4.3 Point-belief entropy convention

`local_free_energy` returns $\tfrac12\|r\|^2$ without an entropy term. The game adopts the
same zero point-belief entropy convention as Mycelium's counting correction; this is not
the differential entropy of a Dirac relative to Lebesgue measure. The graph method can also
read a Gaussian's mean, but supplies no joint distributional factor entropy. Consequently,
mixing these residual diagnostics with Gaussian factors does not establish a normalized
marginal-likelihood interpretation for the resulting Bethe objective.

### 4.4 The initial guess is zeros

`solve_state` starts from $z_0 = 0$ unless warm-started. `SkipDeepEquilibriumNetwork` exists
precisely because a *learned* initial guess $z_0 = h_\phi(x)$ converges much faster and
regularises training. That is a second parameter tree on the inversion — the
`AmortisedInversion` situation of [[Inversions and Bayesian Lenses]] — and implementing it would make this the
first factor in the project with genuinely two parametrised halves. Not done.

### 4.5 Sensitivities and training

`deq_sensitivity(f, x, zstar, ps, st; wrt=:x, ad=nothing)` defaults to central
differences; `wrt=:ps` selects flattened parameters. Supplying an ADTypes backend
uses DI residual derivatives. `solve_state(...; ad)` also has optional ChainRulesCore,
ForwardDiff, EnzymeCore and Mooncake extensions implementing the IFT through the
solved state; see [[solve]].
`DEQFactor(...; ift=DenseIFT())` keeps dense LU as the default. `DenseIFT(state_ad=AutoForwardDiff())`
takes the state Jacobian forward while Zygote differentiates the parameters (Q57; numbers in `bench/path_profiles.md`).
`ift=KrylovIFT(; rtol, atol, itmax, memory, precond)` selects matrix-free GMRES in all
solved-state AD rules through ImplicitSolvers. Load DifferentiationInterface to
prepare residual products. Failure to converge throws.
`deq_sensitivity` remains a dense reference regardless of this option. See [[solve]]
for the operator products, storage, backend choices and 200-dimensional oracle.
Its incoming state is fixed throughout iterations and advanced once at the root.

For $z^*=(I-W)^{-1}(Ux+b)$, a perturbation obeys

$$
\delta z^*=(I-W)^{-1}(\delta W z^*+\delta Ux+\delta b).
$$

`test/parameter_ad.jl` checks this parameter Jacobian against ForwardDiff, Zygote,
Enzyme, Mooncake and central differences, and checks a scalar loss on the solved state. `energy_gradient`
and `free_energy_gradient` instead score fixed incoming endpoints, so their DEQ
parameter derivatives need no root solve. Graph `parameter_step` uses this latter
objective with fixed messages; it does not backpropagate through message schedules.

Related: [[solve]], [[luxfactor]], [[neuralode]], [[DEQ as a Relation]],
[[The Equilibrium Family]], [[Scalar and Multivariate Energy]], [[Implicit Learners]]

## Incoming factor game and solved-point lens game (LP-009)

`free_energy(f, π, y, ps, st)` follows `GaussianFactor`'s fixed channel order:
`π` is the incoming point on the first channel (`x`), `y` the point on the second (`z`).
This corresponds to the reverse split, with `x` unobserved and `z` observed; the factor
method takes no polarity and does not reinterpret the arguments for a forward solve.
Both must be `DiracBelief`s. The method passes them to `local_free_energy`; entropy is
scalar zero. Other beliefs throw because no distributional residual expectation is defined.

`lens = first(assemble(f, p, ps, st))` restricts the relation to polarity `p`.
`free_energy(lens, π, inputs, ps, st)` runs that inversion and evaluates the residual at its
returned point, plus the prior cost on the unobserved channel. Here `inputs` is the named
Dirac observation (or that Dirac directly). A trivial prior costs zero, a Dirac costs zero
only at the same point and infinity elsewhere, and a proper Gaussian costs its quadratic
penalty relative to its mean. No normalizing constant is charged. This is where Definition
20's expectation under the inversion lives, with zero point-belief entropy. A finite channel
precision does not soften a Dirac prior; soft observations and singular Gaussian anchors
throw. The solver still uses the prior only as a warm start.

For residuals affine in the unknown `u`, with root `u*`,

$$
\tfrac12\|r(x,u_0)\|^2 = \tfrac12\|J_u(u_0-u^*)\|^2.
$$

Thus the incoming factor energy equals the solved residual energy (zero at a root) plus
an anchor of precision `J_u'J_u`. `energy_jacobian` supplies this metric; the caller chooses
it, and the lens game does not invent a prior. For `g(z,x)=z/2+x`, at `x=1,z₀=3`, the root
is `z*=2`, `Jz=1/2`, so both sides are `½(1/2)²=1/8`. In reverse at `z=3,x₀=1`, the root
is `x*=3/2`, `Jx=-1`, giving `½(1/2)²=1/8` again.

`test/conformance.jl` checks both full factor games without `game_gap`, solved-point lens
games, hard-prior infinity, and the exact linear identity. Its nonlinear cell has
`r= z+z²/4-x`, root `z*=2` at `x=3`, and `Jz=2`. At `z₀=2+h` the incoming energy is
`2h²+h³/2+h⁴/32`; the Gaussian anchor costs `2h²`. The gap is `h³/2+h⁴/32`, checked at
four halving step sizes. The residual approximation is first order (Gauss–Newton), with
cubic absolute energy error and, generically, first-order relative energy error near the root.

Scoring an arbitrary point uses `energy`/`scalar_energy`, the pointwise level of
[[L-ADR-0003 Pointwise energy and free energy are separate levels]], not a keyword on
`free_energy`. Shared implementation and limitations: [[point_game]].

Solved-state IFT AD accepts `AutoForwardDiff()`, `AutoZygote()`, `AutoEnzyme()` and
`AutoMooncake()`. Plain `AutoEnzyme()` works for these DEQ rules without runtime
activity; the built-in ODE stage fold requires an explicit runtime-activity mode
(see [[neuralode]]). Load DI, the backend and (for Enzyme/Mooncake) ForwardDiff; missing
extensions and other solve backends are rejected before solving. Pass the backend to
`solve_state` and the outer derivative. Enzyme outer closures that capture arrays
may need DI constant contexts or `function_annotation=Enzyme.Const`, both only for arrays that
are read: `Const` on a closure that writes into a captured array gives zero silently. See [[solve]]
for the limitation and reproducer. Hardware GPU execution remains untested; the JLArrays subset is described below. Second order uses the dedicated dense `deq_hvp` API below.


## Solver numerics and the other polarity (2026-10-27)

`LimitedBroydenSolver(; memory=20, maxiters=100, tol=Tolerance(), init_scale=1)`
is an opt-in primal with $O(mn)$ storage. The default stays dense `BroydenSolver()`.
No eviction reproduces its iterates up to roundoff; finite memory discards the
oldest rank-one correction. The first step is Picard at unit `init_scale`, and
damped Picard otherwise. [[solve]] gives the compact update and its limits.

LP-002's “reverse-input” item means `solve_input(...; ad)`: hold $z$ fixed and
solve for $x$, then differentiate that solution with respect to observed $z$ and
parameters. The input derivative of `solve_state` was already covered. For the
linear cell:

$$
x^*=U^{-1}((I-W)z-b),\qquad
\delta x^*=U^{-1}((I-W)\delta z-\delta Wz-\delta Ux^*-\delta b).
$$

ForwardDiff, ChainRules/Zygote, Enzyme forward/reverse and Mooncake now implement
this first-order IFT through the shared solve primitive, including dense and
preconditioned Krylov solves. An internal problem adapter changes which residual
coordinate is unknown. Warm starts, reports and returned Lux state have no tangent.
The AD equation holds incoming state fixed and advances it once at the root.
The existing no-AD reverse solve retains its legacy state threading, so stateful
AD and no-AD solves need not agree. Branch selection remains the solver's job;
the derivative is local to its converged, nonsingular branch. Nonsquare systems,
nonconvergence and singular residual Jacobians remain errors in AD.

`KrylovIFT` accepts a left operator or a factory returning an operator or
`(; left, right)`.
`ldiv=false` applies inverse preconditioners with `mul!`, and `ldiv=true` uses
`ldiv!`. Factories receive a `transposed` flag and must honor it. Built-in
`JacobiIFT()` probes the current operator diagonal in $n$ products and stores
$n$ entries. `on_solve` records each RHS's iteration count and actual residual.
The full contract, setup costs and final residual policy are in [[solve]].

For a scalar loss depending only on the forward fixed point, use
`deq_hvp(loss, f, x, ps, st, v; wrt=:ps, ad=AutoForwardDiff())`.
`:x` selects the input Hessian block and `:joint` includes input/parameter mixed
blocks in input-then-parameter order. The result is a flat vector in the selected
coordinates. A dedicated second-order adjoint differentiates residuals and loss
twice at one root; no solver trajectory is differentiated. Only dense CPU real
ForwardDiff residual/ loss derivatives are supported. The derivatives are taken along the direction and in the
selected coordinates only (L19, [[solve]]); the dense state Jacobian remains. The reverse polarity uses `solve_input_hvp` below.
Krylov HVPs and arbitrary AD nesting remain unsupported. Unsupported backend selections and detected
nested primitive derivatives throw `ArgumentError`; use the dedicated API.

`test/solver_numerics.jl` compares reverse derivatives to the closed form above,
a nonlinear selected branch and reference differences. HVP tests compare to the
analytic linear solve (including mixed blocks), scalar analytic second derivatives,
and finite differences of first-order IFT gradients. See LP-002 for run measurements.


## Batch A: reverse-input second order (2026-10-27)

`solve_input_hvp(loss, f, z, ps, st, v; wrt=:ps, ad=AutoForwardDiff(), x₀=...)`
uses the same dense second-order adjoint through the input-problem adapter.
`:z` selects observed state; `:joint` orders observed state before flattened
parameters. The loss is a function of solved input only. Incoming state is fixed;
branch selection uses `x₀`. Square dimensions, a converged root and nonsingular
input residual Jacobian are required. Backend, dense-storage and nesting limits
are identical to `deq_hvp`.

In the derivation in [[solve]], replace the unknown by x and observed coordinate
by z; the equations and signs are unchanged. `test/lp002_batch_a.jl` compares
linear mixed Hessian blocks to the closed-form inverse and finite differences of
first-order IFT gradients. For `x=sqrt(z-a*z²-b-bias)` it checks the analytic
second state derivative and the full joint Hessian product. No root iterations
are differentiated.


## Device first-order rules (2026-10-27)

`test/device_arrays.jl` covers Picard, dense Broyden and limited Broyden roots in
both polarities with JLArrays scalar indexing disabled. Device default warm starts
follow the observed array's storage and precision; explicit guesses still select
their own storage. CPU defaults are unchanged. Both observed-channel and parameter
IFT gradients match linear closed forms with opt-in KrylovIFT, including retained
Broyden and Jacobi preconditioning. Active warm starts have zero derivative.
DenseIFT has no working LU on JLArrays and gives a clear error; no host fallback
is supplied. Enzyme/Mooncake device rules, device HVPs and complex rules are not
supported. See [[solve]] for storage, tolerances and ForwardDiff directional costs.


Coupled Mycelium replay passes its selected AD backend to DEQ message solves via
the DI extension's private gradient-message hook. Both message directions now use
IFT rules, checked against nonzero downstream linear losses on JLArrays. Raw
ChainRules/Zygote inference replays the same primitive. Use the graph gradient
entry point with explicit `ad` for ForwardDiff; raw implicit `infer!` is not an
automatic backend-selection interface. Reverse-input message replay with nonempty
Lux state throws, since legacy primal state threading and fixed-state IFT define
different equations. Normal inference/default diagonal training are unchanged.

Raw ForwardDiff DEQ messages now reject dual-valued unannotated solves with an
ArgumentError pointing to the explicit graph gradient driver, preventing accidental
root-iteration differentiation. Ordinary primal messages are unchanged.

## Trained by its residual with the state observed (2026-11-05, LP-022)

$\tfrac12\lVert z - g(z, x)\rVert^2$ is not a density of $z$: with $z$ observed, a cell that is the identity in $z$ satisfies
every pair. `test/lp022.jl` (50 pairs of $z = 2x + 0.3 + 0.1\varepsilon$, a linear cell): $F = 0.237$ at the generating
relation, 0 at the identity cell, and on the line between the two the loss is $(1-t)^2F$. The gradient in $W$ alone is
0.62 (equal to the closed form and to finite differences), so that coordinate first moves away from 1. `Mycelium.learns_unnormalised(f::DEQFactor, observed)` is true when the
state channel is observed, so `free_energy_gradient` warns; an observed input alone does not.
Options: a residual $z - h(x)$ with $z$ outside $h$, a loss on the solved state, or the log-determinant
$\log\lvert\det(I - \partial_z g)\rvert$ that would make the factor a density of $z$ (not implemented). See
[[Why Learned Relations Do Not Collapse]].

Since 2026-12-27 (L13) there is also a loss for the residual energy itself, [[energy_discrepancy]] with only the state perturbed. The linear cell then learns the regression and, through $1-W$, the
precision of its noise; the identity cell has the loss $\log\frac{1+M}{M}$, above that of the fit (`lib/ImplicitLayers.jl/test/energy_discrepancy.jl`). Tested for that cell only.


## LP-113 regression checks

The primal solve, DI solve and ForwardDiff HVP validate the observed input
length before using it. This prevents a bad input length from shifting the
input/parameter split in the IFT rules, including under ChainRules and
ForwardDiff. The same check applies in the reverse polarity. With empty
parameters, the joint vector is the input as a float vector (`vec(float.(x))`
for an array, `float(eltype(x))` for a tuple or a scalar), so it keeps the
input's element type and array backend; a matrix input still gives a vector.
The checks are in `test/lp113.jl` (IL-H1 and IL-H7, with the cases of the Q33
review).

Each prepared Krylov system has a lock around the solves that use its mutable
DI preparation. This reuses the work of preparing the residual product while
preventing concurrent pullbacks from sharing its buffers at the same time.
The solve observer runs after releasing the lock. `test/lp113.jl` (IL-H2)
compares concurrent calls of one saved pullback with serial calls.

## Against DeepEquilibriumNetworks.jl (Q17)

`bench/ecosystem_layers/layers.jl`, parts 1 and 3 (2026-12-28; DeepEquilibriumNetworks 2.8.3, Julia 1.12, CPU only, one BLAS thread; the full output is in `results.txt` beside it). The cell is $z=\tanh(Wz+Ux+b)$ with $\lVert W\rVert_2=0.9$, the loss $\tfrac12\lVert z^*\rVert^2$, the gradient in $W$, $U$, $b$ by Zygote. Both stop at a residual 2-norm of $10^{-10}$. Errors are against the closed form; time is the least of repeated calls after compilation, in ms; bytes are those of a gradient. Their solver gets `alpha = -1`: its residual is $g(u)-u$, and with the identity instead of minus the identity their limited-memory Broyden does not converge.

| $n$, inputs | | solve | gradient | allocated | error of the gradient |
|---|---|---|---|---|---|
| 10, 1 | ours, ForwardDiff state Jacobian | 0.014 | 0.061 | 0.07 MB | 7e-11 |
| | theirs, Broyden | 0.014 | 0.59 | 0.18 MB | 6e-11 |
| 100, 1 | ours, ForwardDiff state Jacobian | 0.66 (dense adjoint: 0.40) | 2.1 | 3 MB | 1e-11 |
| | theirs, limited-memory Broyden | **0.11** | 3.5 | 4 MB | 1e-08 |
| | theirs, Broyden with GMRES adjoint | 0.53 | 4.0 | 5 MB | 6e-11 |
| 100, 32 | ours, limited Broyden, ForwardDiff Jacobian | 7.4 | 51 | 98 MB | 2e-11 |
| | theirs, limited-memory Broyden | **4.2** | **14** | 13 MB | 2e-08 |
| | theirs, Broyden | 1343 | 1418 | 586 MB | 2e-08 |
| | theirs, limited Broyden, one input at a time | 4.0 | 86 | 112 MB | 2e-08 |
| 300, 1 | ours, limited Broyden, ForwardDiff Jacobian | 1.9 | 26 | 26 MB | 2e-11 |
| | theirs, limited-memory Broyden | **0.74** | **11** | 26 MB | 1e-08 |

**Where ours is worse.** Their limited-memory Broyden on one system solves about 2 to 4 times faster from $n=100$ on (and on the batch at $n=10$), and with a batch of 32 or at $n=300$ its gradient is 2 to 4 times cheaper than our best, at a looser accuracy (their default adjoint stops at an error of $10^{-8}$; their GMRES adjoint with tight tolerances gives $10^{-10}$ to $10^{-11}$, and was measured with dense Broyden only). `DEQFactor` solves a batch one column at a time; they solve it as one system, which with limited memory is fast and with dense Broyden or Newton is not (seconds at $n=100$, 32 inputs). Our default `DenseIFT()` takes the state Jacobian from Zygote and allocates 640 MB there; `DenseIFT(; state_ad = AutoForwardDiff())` needs 100 MB and is the one to use for a small state. Why our GMRES adjoint allocates 600 MB was not examined.

**Where ours is better.** For one input of a small state the gradient is up to 10 times cheaper. Backends and arrays ($n=4$, part 3):

| | ours | theirs |
|---|---|---|
| Zygote, ForwardDiff | yes | yes |
| Enzyme reverse, Mooncake | yes | no (errors in these versions, as the script calls them) |
| JLArrays, solve and gradient | yes with `KrylovIFT()`; `DenseIFT()` no | solve with Broyden yes; gradient only with a GMRES adjoint; Newton no |

JLArrays refuses BLAS and LAPACK, so a "no" for a dense factorisation need not be a "no" on CUDA. No GPU was used.

**Why keep our own.** Not speed, except for small states. A `DeepEquilibriumNetwork` is solved in one direction; the factor keeps the residual and solves for either channel (§1, §3), with the same rules for both. Enzyme and Mooncake differentiate it. There is a second-order adjoint (`deq_hvp`; theirs was not tried for second order). The solvers and adjoints are [[roots]] and [[adjoint]], which the other packages share. A cell written as a Lux layer of `(z, x)` runs in both, as the script's does.

Left open: a batch solved and differentiated as one (their limited-memory numbers show what it is worth). Not measured: a GPU, Float32, a cell with layers that keep state, a contraction constant near or above 1.
