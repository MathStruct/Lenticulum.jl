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
| the curvature of an answer vanishes, as at the minimum of $t^4$ (LP-124) | the smallest curvature changes by more than a quarter over the distance residual / curvature |
| an answer can move in a direction that no generator gives (F57) | a curvature $\lvert\lambda\rvert\le 2\lVert r\rVert/\lVert z_F\rVert+\max(50\,\epsilon,10^{-12})\,\lVert J\rVert$ across $U$, after the answer is solved on until $r$ is rounding; in `implicit_roots`, and so in `implicit_mixture` and a factor |

For a rotation $B$ that was forgotten, $J_{FF}Bz=Br$, so its direction has a curvature of at most $\lVert Br\rVert/\lVert Bz\rVert$, and rounding. $B$ is not known, and $\lVert Bz\rVert$ is only the part of $z$ that $B$ moves, which can be much smaller than $\lVert z\rVert$: a small circle beside a large
fixed part. So the answer is first solved on until its residual is rounding, at most five steps. Measured on 20 pairs of circles each, the curvature is then at most $4\epsilon\lVert J\rVert$ for a radius of a tenth of the other, $25\epsilon$ for a hundredth and $330\epsilon$ for a thousandth. So in Float32 a forgotten circle much smaller than a hundredth can still pass. And in Float32 a circle of about a hundredth can be refused although its generator is given, because a movement that small counts as none.
Without this test the sign of the rounding decided: either the answer had a wrong
weight, or it was dropped while the other answers stayed. A coordinate that the query does not determine is refused in the same way. A real curvature below the bound is refused too, in Float32 one of about $6\cdot10^{-6}$ of the largest. A factor
leaves out the directions of the rotations that its evidence breaks, since weak evidence is handled by §5. Without `generators` nothing is tested, and `implicit_infer` alone does not test it either.

The evidence is tested on its own because one point is not enough: a sensor tangent to a circle agrees with the
rotation to first order there. The other tests are made at one point. They catch most mistakes, and they are no
proof that the relation or the readout is invariant.

For a field that is no gradient, an input can also push along the orbit. Then there is no root near the old one, and
the derivative describes a circle on which the field still turns. This is not tested for.

**Parameters that break the symmetry (V129).** The pullback returns a cotangent for every parameter. It is a derivative for a change that keeps the symmetry, such as a common change of $\rho$ on the rotated coordinates. For a change that breaks it, such as one $\rho_i$ alone or a soft target that leaves the centre, there is no guarantee, and the entry can depend on which
point of the orbit was found ([[Observable Derivatives at Constant Rank]] §7). This is not refused; `test/f34_orbits.jl` shows it for a soft target.

A network that is only approximately symmetric is refused. Its answers are isolated points, and no orbit.

## 4. How it is tested

`test/f34_orbits.jl`. Random energies on $\mathbb R^3\times\mathbb R^2$ with a clamped input, invariant under the rotations of
$\mathbb R^3$: the answer and the gradients with respect to the input, the soft targets, the precisions and the parameters
agree with the same problem written in the radius, solved by a Newton method of its own, dense and matrix-free. A saddle
is not stable. Each refusal in the table has a test. A field that is no gradient, with roots on a circle, has the right derivative. Removing the lift, a
tangent, or the test of the evidence makes the tests fail.

## 5. An orbit as one answer

With `generators`, `implicit_roots` keeps one point of each orbit, and `implicit_mixture` returns the orbit as equally weighted
Gaussians along it (F48). Every consumer of a mixture can then read it, a `DiffusionFactor` with a mixture as evidence too
([[implicit_factor]] §8).

- **Weight.** An isolated answer has the mass $e^{-E}(2\pi)^{n/2}\det(J)^{-1/2}$. For an orbit of length $\ell$ Laplace's
  approximation holds across it only, so its mass is
  $$e^{-E}\,\ell\,(2\pi)^{(n-1)/2}\det(J_\perp)^{-1/2},$$
  with $J_\perp$ the curvature on the $n-1$ directions orthogonal to $Az$. A circle twice as large counts twice.
- **Length.** $\ell=T\lVert Az\rVert$. The period $T$ follows from the frequencies of $A$ that occur in $z$. If they
  are not multiples of one frequency, up to 16 times, the orbit does not close, and the call throws.
- **Shape.** Each Gaussian has the mean and covariance of an arc, on which the angle is normally distributed. The average over
  the Gaussians is then the average over the orbit, so the mean and the covariance of the mixture are exactly those of the orbit with its width.
  The number of Gaussians grows with the square root of radius over width; between them the density varies by about 0.2 %.
- **Spheres (F49).** With the rotations of space as generators, three matrices or any three combinations of them, the answers can form a sphere $\{gz\}$.
  Its area is $4\pi\lVert L_1z\rVert^2$, where $L_1$ is the rotation of frequency 1 about an axis perpendicular to the one that keeps $z$. If a half turn about it
  gives $z$ again, as for a rod without a direction, the orbit is half a sphere and has half the area. The mass is
  $$e^{-E}\,\text{area}\,(2\pi)^{(n-2)/2}\det(J_\perp)^{-1/2}.$$
  The Gaussians lie on circles of latitude, with Gauss' nodes in $\cos\theta$. Their weights differ, and mean and covariance are again exactly those of the orbit.
  Their number grows with radius over width: about 230 for a ratio of 10. Generators count by what they do to the answer: one that keeps it, or repeats another, does no harm.
- **Tori (F52).** Generators that commute with each other, two or more, move an answer over a torus. A closed curve is the case of one. They share their eigenvectors, and each eigenvector $k$ has one frequency per generator, a
  vector $\omega_k\in\mathbb R^r$. The orbit closes if the $\omega_k$ that occur in $z$ span a lattice; with a basis $B$ of it, the generators $A'_i=\sum_j(B^{-1})_{ij}A_j$ have whole frequencies, and the angles in $[0,2\pi)^r$ meet every point once.
  (Full turns of the given generators can cover it several times: twice for the frequencies $(1,1)$ and $(1,-1)$.) The mass is
  $$e^{-E}\,(2\pi)^r\sqrt{\det D^\top D}\,(2\pi)^{(n-r)/2}\det(J_\perp)^{-1/2},\qquad D=(A'_1z,\dots,A'_rz).$$
  The Gaussians have equal weights and lie on a grid of angles; mean and covariance are again exact. Their number is a product over the directions, so it grows quickly: a torus of two radii 1 with a width of 0.1 takes well over a thousand.
- **Bodies (F58).** If no rotation about an axis keeps the answer, as for the pose of a rigid body, the three rotations of space move it over an orbit of three dimensions. Its mass is
  $$e^{-E}\,\frac{8\pi^2}{|G|}\sqrt{\det D^\top D}\,(2\pi)^{(n-3)/2}\det(J_\perp)^{-1/2},\qquad D=(L_1z,L_2z,L_3z),$$
  with $|G|$ the number of rotations that keep $z$: 1 for two vectors, 4 for a tensor with three different axes. It is counted by a search over all rotations. For half-integer frequencies, as of a quaternion, a full turn is $-1$ and the factor is $16\pi^2$.
- **Nearly symmetric answers (F58).** A rotation $g$ that almost keeps $z$ brings a second sheet of the orbit close to the first. With $\Delta=z-g^{-1}z$ at the nearest point, their distance in widths is $s=\sqrt{\Delta^\top J\Delta}$. For $s<0.2$ the sheets are one, and $g$ counts as a symmetry. For $s>4$ they are two. In between they
  overlap, neither count is right, and the call throws an `ArgumentError`. The same test holds for a rod with a weak direction, whose orbit is almost half a sphere, and for a body that is almost a rod. Images farther away than three quarters of $\lVert z\rVert$ are not tested.
- **Only the asked coordinates (F58).** The Gaussians are made in the smallest subspace that contains the asked coordinates and that the generators keep. The orbit there can be smaller: that of one point of a body is a sphere, and that of a point at the centre is itself.
  With a width of a tenth of the size, the test body needs 27436 Gaussians for all six coordinates and 226 for one of its two points. The rotations that keep the answer in the subspace still turn its covariance. The covariance is averaged over them, so mean and covariance of the
  mixture stay exact, but such an average of Gaussians is replaced by one Gaussian. The average goes over one generator after the other until nothing changes. The generators are made orthonormal first, since for nearly parallel ones this does not converge (LP-134, 3); if it still has not after 200 rounds, the call throws.
- **In a factor.** `ImplicitProx(…; message = :mixture, generators)` takes the symmetries of the relation, on the full state in the
  order of the blocks. Each query uses those that its evidence does not break. After a sensor is deleted, the graph
  returns the circle again and no longer refuses.

- **Weak evidence (F50).** A soft sensor breaks the symmetry however weak it is. If it does not select a point, the answers are
  long arcs, and Laplace's approximation at their centre is wrong. A factor tests this: the angle of an answer under the
  generator has the deviation $\sqrt{v^\top\Sigma v}/\lVert v\rVert^2$ with $v=Az$, times the fastest frequency of $A$. If it exceeds
  0.15 for some answer, or there is no stable answer, the query is solved without the evidence on the coordinates that the generator moves.
  The Gaussians along the orbit are then multiplied by that evidence, which is exact for each of them; the precisions are added, so that precise evidence does not cancel the variance (LP-134, 1). Sharp evidence keeps its exact roots.
- **Strong evidence near the centre (LP-124).** There the radius $\lVert v\rVert$ is small and the angle wide, but the answer is no arc. Let $q=\tfrac12 d^\top\Sigma^{-1}d$ say how far the
  evidence moves the Gaussians off the orbit in their widths, and $s=\lVert d\rVert/\lVert z\rVert$ in the size of the orbit, both averaged over the weights and on the coordinates that the rotation moves; $\lVert z\rVert$ is the size of the orbit to which the Gaussian belongs. For $q\le0.5$ or $s\le0.1$ the Gaussians along the orbit are used.
  Beyond that the answer keeps its single Gaussian if the field two deviations away along $v$ is the linear one up to a fifth. If it is not, the orbit is used up to $s=0.2$, and the factor throws an `ArgumentError` above. The limits come from circles $k(\lVert z\rVert^2-1)^2$ with $k$ from 1 to 2000 against quadrature: the largest error of a variance was 12 % for $q\le0.5$ or $s\le0.1$,
  and 24 % for $s\le0.2$. Rotations that move no coordinate in common are judged separately: one circle can be held at a point while another keeps its arc. The basis in which the generators are given does not matter: $A+B$ and $B$ are first separated into $A$ and $B$, and what the evidence keeps is found among all their combinations. If one rotation turns two circles at once, $s$ is the larger of the two values, each in the size of its own circle. The circles are told apart by the coordinates; in turned coordinates, where every coordinate belongs to both, the size of the whole orbit counts. On a circle of radius 1 and width 0.11 with equal evidence on both coordinates the variances that are returned are within 25 % of quadrature; for example, evidence of
  precision 40 at a tenth of the radius is refused.
- **Limits of these tests.** Evidence that is itself symmetric about the centre keeps the generator, and a flat well there is not noticed: precision 42 at the centre of that circle gives the variance 0.5 instead of 0.08. In Float32 the solver does not reach its tolerance under evidence of precision 300 or more, and the factor says that it found no stable answer.
  If two circles are coupled so weakly that the energy almost has a second symmetry, the angle between them is no Gaussian, with evidence or without: a variance of 0.010 instead of 0.016 in the test.
  A curvature that vanishes, as at the minimum of $t^4$, is looked for only when `generators` are given, and only in the direction of the smallest curvature.

Tests: `test/lp124_review.jl`: the counterexamples of a review. `test/f58_rigid_body.jl`: volume, moments, distance and order of symmetry for two vectors, a tensor, a tensor with an axis, and a quaternion; nearly symmetric tensors and rods, from equal through refused to apart; six orbits on some of the coordinates against all of them; a body and a single point against quadrature, the masses to 10 %; a factor on a body with evidence
of precision 0 to 5, variances to 10 %. All in Float32 too. `test/f57_flat_directions.jl`: spheres with too few generators, from many starts, and a small circle beside a larger one or a large fixed part, in both types. `test/f52_torus.jl`. Random energies with two tori and a single point: masses and covariance agree with quadrature to 1 %, the density to 20 %. Area, moments and distance for five tori, among them a skew lattice and one of three directions. A factor on a torus with
evidence of precision 0 to 10, in Float32 too. `test/f49_orbit_spheres.jl`. Random energies with two spheres and a single point: the masses agree with quadrature to 1 %, the covariance to 1 %, the density to 25 % in random directions.
Area, moments and distance for a vector, two parallel vectors, a rod without a direction and one with it. A factor on a sphere with evidence of precision 0 to 100: variances within 10 % of quadrature, in Float32 too. `test/f50_weak_evidence.jl`: a circle with a sensor of precision 0.01 to 100, also at its edge. Mean and variance of messages and
posteriors agree with quadrature to 0.05 and 10 %, for radius 1 and a width of 0.08 to 0.16. `test/f48_orbit_answers.jl`. Random energies with two rings of different radius and width and a single point: the three masses agree with quadrature
to 1e-3, mean and covariance to 1 %. An orbit with two frequencies agrees with its polygon. In a graph a sensor on a circle is
inserted and deleted. Float32 agrees with Float64.

## 6. Not covered

- **Weak evidence without a `DiffusionFactor`.** `implicit_mixture` throws if the evidence breaks a generator, and without `generators`
  it returns the wrong arcs of §5 without a warning. The same holds for a factor that is not told its symmetry.
- **Other surfaces.** The spheres of rotations in more than three dimensions, and a product of a sphere or a body with other rotations, such as two bodies that turn on their own:
  `implicit_roots` and `implicit_mixture` throw (backlog F59).
- **Translations.** A body in space also moves, but generators are rotations only. A free position must be fixed by evidence, or left out of the state.
- **Sharp bodies on all coordinates.** The number of Gaussians grows with (size over width)$^{3/2}$, and there is no limit or warning.
- **BigFloat.** Singular values and eigenvectors of a `BigFloat` need GenericLinearAlgebra.jl. Without it `generators` are refused (LP-134, 5).
- **Matrix-free.** An orbit in a mixture needs `DenseSolve()` (F59).
- `:point` and `:gaussian` messages, `implicit_factor_pullback`, ProxDM, the batched solvers and `query_report` do not know the generators.

Related: [[implicit]], [[krylov]], [[answers]], [[Morse-Bott Critical Manifolds]]
