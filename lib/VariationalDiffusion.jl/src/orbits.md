#implementation

> `implicit_infer(…; generators)` and `implicit_pullback(…; generators)`: answers that form an orbit of a known
> symmetry, tested for stability and differentiated across the orbit only.

> Sources: code: `orbits.jl`, `implicit.jl`; the theorem and its literature: [[Implicit Differentiation Modulo Latent Symmetries]]
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

## 1. The problem

If the energy of a query does not change under the rotations $e^{tA}$, its minimisers form orbits. $J_{FF}$ is singular
along an orbit, so `isposdef` and the condition number are decided by rounding. On the exact circle the library accepted
19 of 64 correct answers at $b=1$ and refused the dense pullback of all of them
([[Small Adversarial Cases for Relational Models]] §4).

## 2. What the generators do

`generators` holds skew-symmetric matrices $A_j$ on the full state. `orbit_tangents` returns an orthonormal basis $U$ of
the span of the $A_jz$ on the free coordinates. Its rank is found from the singular values: three rotations of
a sphere give two directions, and a fixed point gives none.

- **Stability.** `stable` is the test of before on $J_{FF}+\sigma UU^\top$, with $\sigma$ the size of $J_{FF}$. Since $J_{FF}U=0$ at a root,
  this matrix is positive definite exactly if the curvature is positive across the orbit.
- **Pullback.** $(J_{FF}+\sigma UU^\top)^\top\lambda=-\bar z_F$. For $U^\top\bar z_F=0$ its solution is orthogonal to $U$ and solves
  $J_{FF}^\top\lambda=-\bar z_F$. It is the solution $w$ of the bordered system of the theory note, up to its sign. The condition number is tested on
  the lifted matrix, so a singularity across the orbit is still refused.
- **Matrix-free** solves apply the same lift to the products.

The solver itself does not use the generators.

## 3. What is refused

All with an `ArgumentError`.

| case | test |
|---|---|
| not skew-symmetric, or moves a hard clamp | on the matrix |
| soft evidence breaks the symmetry | $DA=AD$ and $ADz_0=0$ with $D=\operatorname{diag}\rho^2$ |
| the relation does not have the symmetry | $J_{FF}Az=Ar(z)$ at the answer, which holds at every $z$ for a symmetry |
| the readout changes along the orbit | $U^\top\bar z_F\ne0$ |

The evidence is tested on its own because one point is not enough: a sensor tangent to a circle agrees with the
rotation to first order there. The other tests are made at one point. They catch most mistakes, and they are no
proof that the relation or the readout is invariant.

For a field that is no gradient, an input can also push along the orbit. Then there is no root near the old one, and
the derivative describes a circle on which the field still turns. This is not tested for.

A network that is only approximately symmetric is refused. Its answers are isolated points, and no orbit.

## 4. How it is tested

`test/f34_orbits.jl`. Random energies on $\mathbb R^3\times\mathbb R^2$ with a clamped input, invariant under the rotations of
$\mathbb R^3$: the answer and the gradients with respect to the input, the soft targets, the precisions and the parameters
agree with the same problem written in the radius, solved by a Newton method of its own, dense and matrix-free. A saddle
is not stable. Each refusal in the table has a test. A field that is no gradient, with roots on a circle, has the right derivative. Removing the lift, a
tangent, or the test of the evidence makes the tests fail.

## 5. Not covered

`implicit_roots` and `implicit_mixture` still count every point of an orbit as an answer of its own. A
`DiffusionFactor` has no option for generators, so a graph cannot say "somewhere on this circle" (backlog F48). ProxDM, the
batched solvers and `query_report` do not know the generators.

Related: [[implicit]], [[krylov]], [[answers]], [[Morse-Bott Critical Manifolds]]
