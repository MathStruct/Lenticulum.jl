#model

> A deep equilibrium model is defined by a relation and shipped as a function. This note is
> about the difference, and about what it costs to get the relation back.
>
> Implemented as `DEQFactor` in `lib/ImplicitLayers.jl/src/deq.jl`; see [[deq]].

> Sources: Bai, Kolter & Koltun (2019), *Deep Equilibrium Models*, NeurIPS 2019; original analysis of the bidirectional factor; code: `lib/ImplicitLayers.jl/src/deq.jl`, `solve.jl`.
> tests: `lib/ImplicitLayers.jl/test/runtests.jl` (linear oracle, Picard vs Broyden, polarity), `conformance.jl`, `solver_numerics.jl`, `parameter_ad.jl`
>
> Bibliography: [[Bibliography#^bai2019deq|Bai et al. 2019]]
>
> Theory (CT-ML wiki): [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 1. The model

$$
z^\ast = g_\theta(z^\ast, x)
\qquad\Longleftrightarrow\qquad
r(x,z) = z - g_\theta(z,x) = 0
$$

Bai, Kolter and Koltun's observation was that an infinitely deep weight-tied network is a
fixed point, that you can find it with a root solver instead of unrolling, and that you can
differentiate it with the implicit function theorem instead of storing activations — $O(1)$
memory regardless of iteration count.

For this vault the interesting sentence is the first equality. $R_\theta = \{(x,z) : r = 0\}$
is a **relation**, and the original table ([[The Table Revisited]]) is about exactly that object:

| | explicit | implicit |
|---|---|---|
| approximator | $f_\theta : X \to Y$ | $R_\theta \subseteq X_1\times\cdots\times X_n$ |
| inference | forward evaluation | **root-finding** |
| symmetry | fixed output direction | **no distinguished input/output** |

A DEQ scores "root-finding" on row two. It scores "fixed output direction" on row three,
because `DeepEquilibriumNetwork(cell, solver)` solves for $z$ and only for $z$.

## 2. Both directions, one residual

```julia
solve_state(f, x, ps, st)     # solve r(x, z) = 0 for z  — what SciML does
solve_input(f, z, ps, st)     # solve r(x, z) = 0 for x  — what it cannot be asked
```

Same residual, same `BroydenSolver`, different variable held fixed. Checked against the
closed form for a linear cell $g = Wz + Ux + b$:

$$
z^\ast = (I-W)^{-1}(Ux+b)
\qquad\qquad
x^\ast = U^{-1}\bigl((I-W)z - b\bigr)
$$

and checked to be mutually inverse.

What does the reverse direction *mean*? It is the question "which input would have produced
this equilibrium?" — inversion of a trained implicit layer. In a factor graph it is what lets
evidence at the output travel back to the input, which is the whole reason
[[Messages are Inversions]] exists.

> [!warning] It is conditional on a shape coincidence
> $\dim z$ equations in $\dim x$ unknowns is only square when $\dim x = \dim z$.
> `supports_polarity` refuses the reverse polarity otherwise, so a DEQ whose input is an
> embedding of a different width reports `isunidirectional == true` and gains nothing over
> [[luxfactor|`LuxFactor`]]. The common practical case is the unidirectional one.
>
> Least-squares for the over-determined case and a regularised solve for the under-determined
> one would fix this and are not implemented.

## 3. The contraction caveat, made testable

[[Implicit Learners]] §Equilibrium records the caveat and leaves it as prose:

> *this only works if the iteration converges, and unconstrained DEQs need not.*

With a linear cell it becomes arithmetic. Picard iteration $z \leftarrow Wz + Ux + b$
converges to the same fixed point for every start iff $\rho(W)<1$, since errors evolve by $W^j$. A unique fixed point requires only that $I-W$ be invertible. In the examples below:

| $\rho(W)$ | fixed point exists? | Picard | Broyden |
|---|---|---|---|
| $0.5$ | yes, unique | converges | converges, faster |
| $1.6$ | **yes, unique** | **diverges** | converges |

The middle column is the point. In the example with $\rho(W) = 1.6$ the fixed point $(I-W)^{-1}(Ux+b)$ exists and
is unique — nothing is wrong with the *model*. What fails is the *naive solver*, and a
quasi-Newton method has no trouble at all. Asserted in the test suite.

This is why `DEQFactor` defaults to `BroydenSolver` and why `PicardSolver` is present mainly
as the thing that demonstrates the problem. It is also what
`DeepEquilibriumNetworks.jl` concluded — Broyden and limited-memory Broyden are its
workhorses, and the whole point of routing through `NonlinearSolve.jl` is to get better
solvers than "apply the layer repeatedly".

> [!warning] Inspect the solve path
> In `solve_state` the ordinary path returns a report. The differentiated root path rejects a nonconverged solution. The point-message helper can discard the report before returning a Dirac site. A small change in messages therefore cannot certify the inner root. See [[deq]] and [[Backlog F Families]] F74.

## 4. The backward pass is where AD comes back

$$
(I - \partial_z g)\frac{\partial z^\ast}{\partial x} = \partial_x g
$$

One linear solve, no unrolling — see [[Backpropagation by the Implicit Function Theorem]].
And unlike [[The Diffusion Family]], which escaped automatic differentiation entirely via
RED-Diff's stop-gradient, **there is no version of this that skips the Jacobian.** The IFT is
the Jacobian.

In `lib/ImplicitLayers.jl`, `deq_sensitivity` computes dense Jacobians (by central finite
differences when `ad = nothing`, or via DifferentiationInterface when an AD backend is passed)
as a reference check against $(I-W)^{-1}U$. For training and larger states, `solve_state(...; ad)`
and `solve_input(...; ad)` provide first-order IFT AD rules (ForwardDiff, ChainRules/Zygote,
Enzyme, Mooncake) using either `DenseIFT()` or matrix-free `KrylovIFT()` (GMRES with optional
Jacobi/Broyden preconditioners), plus `deq_hvp`/`solve_input_hvp` for second-order HVPs
([[deq]], [[solve]] §4.1).

### The singular case contains the branch points

`ift_sensitivity` throws when $I - \partial_z g$ is singular. That is not a numerical edge
case: it says the implicit function theorem's sufficient condition fails, so the theorem no
longer guarantees a locally unique fixed point depending smoothly on $x$. It does **not** say
the relation branches. For $g(z, x) = z - z^3 + x$ the relation is $z^3 = x$, whose real root
$\sqrt[3]{x}$ is unique for every $x$; at $x = z = 0$, $I - \partial_z g = 3z^2 = 0$ and the IFT
fails because the root is not differentiable there (LP-019 item 12). Branch points lie inside
the singular locus, but the singular locus can be larger; showing a branch takes a separate
argument, such as a second solution nearby.

The algebraic family has a name for the singular locus: [[Branches and the Discriminant]]. So
two of the three [[Implicit Learners]] families fail at the same locus, in different
vocabulary. In the algebraic case the discriminant is computable in advance by elimination; in
the equilibrium case you find out when the linear solve fails.

## 5. What the factor cannot do

- **Return anything but a point.** The message is a `DiracBelief`. `deq_sensitivity` computes
  the linearisation for local covariance propagation. The Gaussian type exists in `LenticulumCore`. The missing step is a calibrated site rule.
- **Use its prior.** The message is the fixed point $z^\ast(x)$ as a `DiracBelief`; the prior
  on $z$ serves only as the solver's warm start. With the contractive cell $z = z/2 + x$ and
  $x = 1$ the message is $z = 2$ for priors $\mathcal N(0, 1)$, $\mathcal N(10, 1)$ and
  $\mathcal N(10, 0.01)$ alike (LP-019 item 11), so it is not a prior-conditioned posterior.
  Pooling a point with a prior requires compatibility. In a multiroot cell a warm start can select a branch even though no posterior weighting occurs.
- **Account for continuous entropy.** The point convention contributes only energy. See [[The Equilibrium Family]] §6.
- **Start from a learned guess.** `SkipDeepEquilibriumNetwork` exists because $z_0 = h_\phi(x)$
  converges much faster. That is a second parameter tree on the inversion — the
  `AmortisedInversion` case of [[Inversions and Bayesian Lenses]] — and would make this the first factor in the
  project with genuinely two parametrised halves. Not implemented.

Related: [[The Equilibrium Family]], [[NeuralODE as an Invertible Factor]],
[[Implicit Learners]], [[Backpropagation by the Implicit Function Theorem]],
[[Branches and the Discriminant]], [[Messages are Inversions]], [[deq]], [[solve]]
