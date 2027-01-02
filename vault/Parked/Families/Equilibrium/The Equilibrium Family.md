#model #overview

> Entry point for the second of the three [[Implicit Learners]] families, implemented in
> `lib/ImplicitLayers.jl`.
>
> The claim: **SciML already builds these models out of relations, and then hands you a
> function.** A `DeepEquilibriumNetwork` is $z = g_\theta(z,x)$ with one direction chosen and
> the solve sealed inside; a `NeuralODE` is a flow with the time direction fixed. Un-sealing
> them is what this package does, and the number of supported polarities is the measure of
> how much came back.

> Sources: Bai, Kolter, Koltun, *Deep Equilibrium Models*, NeurIPS 2019; Chen, Rubanova, Bettencourt, Duvenaud, *Neural Ordinary Differential Equations*, NeurIPS 2018; Grathwohl et al., *FFJORD*, ICLR 2019; [DeepEquilibriumNetworks.jl](https://docs.sciml.ai/DeepEquilibriumNetworks/stable/) and [DiffEqFlux.jl](https://docs.sciml.ai/DiffEqFlux/stable/layers/NeuralDELayers/); Broyden, *A class of methods for solving nonlinear simultaneous equations*, 1965
> tests: `tools/check_parked.py` (selected mathematical examples only)
>
> Bibliography: [[Bibliography#^bai2019deq|Bai et al. 2019]] · [[Bibliography#^chen2018neuralode|Chen et al. 2018]] · [[Bibliography#^grathwohl2019ffjord|Grathwohl et al. 2019]] · [[Bibliography#^broyden1965class|Broyden 1965]]
>
> Theory (CT-ML wiki): [Hypergraph Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Hypergraph-Category) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Parametric Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Parametric-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 1. What SciML gives you

Both packages produce an `AbstractLuxLayer`:

```julia
DeepEquilibriumNetwork(cell, solver)          # (x, ps, st) ↦ (z★, st) — solve info in st
NeuralODE(dynamics, tspan, Tsit5())           # (x, ps, st) ↦ (ODESolution, st)
```

That is excellent engineering and it is a *function*. [[Lux as a Parametric Lens]] explains
precisely what that costs: a Lux layer **is** a lens, so its direction is fixed at
construction, and a Lenticulum factor only *becomes* a lens once a polarity is chosen. A
wrapped SciML layer therefore has exactly one polarity.

The relation is still in there:

$$
\text{DEQ:}\quad r(x,z) = z - g_\theta(z,x)
\qquad\qquad
\text{NeuralODE:}\quad r(z_0,z_1) = z_1 - \Phi_{t_0\to t_1}(z_0)
$$

and $r = 0$ is [[README]]'s definition of an implicit learner, verbatim. Keeping $r$ rather
than the solved function is the whole intervention.

## 2. Three wrappers, and the number that distinguishes them

| wrapper | you supply | polarities | note |
|---|---|---|---|
| `LuxFactor` | the assembled layer | **1** | works on anything; see [[luxfactor]] |
| `DEQFactor` | the cell $g_\theta$ | **2** if $\dim x = \dim z$, else 1 | [[DEQ as a Relation]] |
| `NeuralODEFactor` | the dynamics $f_\theta$ | **2** declared directions, subject to solve checks | [[NeuralODE as an Invertible Factor]] |

The test suite makes the comparison on a single object: the same cell, wrapped as a
`LuxFactor`, has one polarity; as a `DEQFactor`, two — same network, same parameter count.
That pair of numbers is the shortest statement of what the package is for.

`LuxFactor` is not a straw man. It buys graph membership, parameter management, channel names
and free-energy accounting, and it works today on every model in the SciML ecosystem with no
dependency on any of them. It just does not buy bidirectionality, and bidirectionality is what
the rest of the project is about.

## 3. The two reverse directions are not equally cheap

This is the finding worth carrying away.

**A DEQ's reverse direction is a hard root-find.** Solving $z = g(z,x)$ for $x$ is a general
nonlinear problem with no contraction structure to lean on, it needs $\dim x = \dim z$ to be
square at all, and convergence is an open question on every call. `supports_polarity` refuses
it when the shapes disagree — so a DEQ whose input is an embedding of a different width is
*correctly* reported as unidirectional and gains nothing here.

**A NeuralODE's reverse direction is another integration.** The continuous flow is invertible
where solutions exist uniquely in both directions. Numerically, the same integrator runs
with the endpoints swapped. Built-in Euler/RK4 use equal stage counts, but do not invert the
discrete forward map exactly, even in exact arithmetic. They now use
`SolverInversion(integrator)`. Adaptive methods may need different work in each direction.

The optional SciML extension adds Tsit5 and fixed-step symmetric methods such as midpoint
and trapezoid. Only a symmetric method on matching time grids, with converged stages,
restricted solver options and empty Lux state can receive `ExactInversion`, up to nonlinear
solve tolerance and roundoff. [[flow]] documents these conditions and tests.

Euler's round trip is $O(h)$; RK4 has fourth-order forward error and a fourth-order
round-trip bound, with a sharper fifth-order round trip on the scalar linear oracle.
`examples/flow_roundtrip.jl` and `test/roundtrip.jl` in `ImplicitLayers` measure and test these:
Euler doubling ratios tend to 2; linear RK4 round-trip ratios to 32; RK4 forward-error ratios
to 16. [[neuralode]] §4.3 gives the table and derivation. At $a=-5,N=50,T=1$, Euler's relative endpoint
residual is 0.394994 and its inferred start is 20.9% off; these are not harmless roundoff.

What contracts forwards expands backwards. The inverse of $z'=az$, $a<0$, amplifies absolute
endpoint perturbations by $e^{|a|T}$, independently of discretisation. No solver removes that
conditioning, and an accurate inverse of the numerical map need not recover the continuous
initial point accurately. See [[NeuralODE as an Invertible Factor]].

## 4. Where the derivatives come back

[[The Diffusion Family]] got away without automatic differentiation: RED-Diff's stop-gradient
means the denoiser's Jacobian is never formed, so that package's entire inversion is forward
passes.

**The equilibrium family cannot do that.** Its backward pass *is* the implicit function
theorem,

$$
\frac{\partial z^\ast}{\partial x} = (I - \partial_z g)^{-1}\,\partial_x g
$$

which is a linear system built from the Jacobian. There is no version of this that skips the
derivative. In `lib/ImplicitLayers.jl`, dense finite differences remain only as the default
`ad = nothing` path of `deq_sensitivity`; first-order solved-state IFT AD rules (ForwardDiff,
Zygote, Enzyme, Mooncake), matrix-free `KrylovIFT`, DI-backed `deq_sensitivity(...; ad)`, and
second-order `deq_hvp`/`solve_input_hvp` are implemented. See [[solve]] §4.1 and [[deq]].

That is a real difference between the families and the vault had not previously noticed it:
**one family's approximation buys it independence from AD; the other's exactness costs it.**

### A cross-family connection

`ift_sensitivity` fails when $I - \partial_z g$ is singular, and that is not a numerical
accident: there the implicit function theorem no longer guarantees a locally unique, smooth
fixed point. It does not by itself mean the relation branches ($z^3 = x$ has a unique real root
everywhere and is singular at $0$; [[DEQ as a Relation]] §4). The algebraic family calls the
singular locus the discriminant ([[Branches and the Discriminant]]). Two of the three
[[Implicit Learners]] families therefore fail at the same locus, in different vocabulary.

## 5. From a point to uncertainty

In October 2026, `GaussianBelief` moved from the top-level `Lenticulum` package to `LenticulumCore`, making the type available to sibling packages without a circular dependency (see [[gaussian_belief]]). DEQ and NeuralODE point messages still require a rule to transport uncertainty. For a DEQ see [[Regular Branches Under Approximation]]. For a flow, `flow_logdet` integrates the continuous divergence correction. A discretised map has its own Jacobian. See [[NeuralODE as an Invertible Factor]].

## 6. Entropy depends on the reference measure

Discrete deterministic constraints can have exact Bethe accounting. For a binary equality factor with a uniform input the joint belief assigns mass $1/2$ to each diagonal entry. Its entropy is $\log 2$ and the conditional entropy is zero.

A continuous point mass has no density with respect to Lebesgue measure. Returning zero for a point entropy is an implementation convention. Before interpreting the resulting objective as evidence, specify a base measure and include the normalisers for deterministic pushforwards or eliminate the deterministic variables. See [[Residual Measures and Branch Weights]].

## Sources

- Bai, Kolter, Koltun, *Deep Equilibrium Models*, NeurIPS 2019 — the fixed-point layer and
  the $O(1)$-memory IFT backward pass.
- Chen, Rubanova, Bettencourt, Duvenaud, *Neural Ordinary Differential Equations*, NeurIPS
  2018 — the flow layer, the adjoint method, and the instantaneous change of variables.
- Grathwohl et al., *FFJORD*, ICLR 2019 — the Hutchinson trace estimator that makes the
  density correction affordable.
- [DeepEquilibriumNetworks.jl](https://docs.sciml.ai/DeepEquilibriumNetworks/stable/) and
  [DiffEqFlux.jl](https://docs.sciml.ai/DiffEqFlux/stable/layers/NeuralDELayers/) — the Julia
  implementations being wrapped.
- Broyden, *A class of methods for solving nonlinear simultaneous equations*, 1965.

Related: [[Implicit Learners]], [[DEQ as a Relation]],
[[NeuralODE as an Invertible Factor]], [[The Diffusion Family]],
[[Lux as a Parametric Lens]], [[Backpropagation by the Implicit Function Theorem]],
[[Bethe Free Energy]], [[ImplicitLayers]]
