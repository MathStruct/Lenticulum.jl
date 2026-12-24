#theorem #derivation

> A learner can approximate a whole orbit of equivalent answers without learning a preferred representative. Continuous approximation suffices for accepted sets. Preserving a stable critical orbit requires derivative control and exact invariance.

> Sources: Yarotsky, *Universal Approximations of Invariant Maps by Neural Networks*, Proposition 2.1, for group averaging. The two results below and their finite polynomial construction are derived for this vault. See [[Uniform Approximation of Compact Relations]] and [[Morse-Bott Critical Manifolds]].
>
> Bibliography: [[Bibliography#^yarotsky2018invariant|Yarotsky 2018]]
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

## 1. What is a correct answer?

Let a compact Lie group $G$ act orthogonally on a finite-dimensional latent vector $h$ and leave the query $x$ fixed. Require the observable to be invariant. For a different polarity use only the symmetries preserving the new evidence and readout. Write $[h]=Gh$ and

$$
d_G([h],[k])=\min_{g\in G}\|h-gk\|.
$$

Compactness gives a minimum. Changing representatives only reindexes the group by isometry. The distance is zero precisely on equal orbits, inversion gives symmetry and multiplying two minimisers gives the triangle inequality. For invariant compact sets the ordinary Hausdorff distance equals the Hausdorff distance of their images in this metric. Indeed minimising over the opposite set already minimises over each orbit in it.

For the circle in [[Morse-Bott Critical Manifolds]], all angles are equivalent under rotations. Here $d_G$ is absolute radius error. When the readout asks for the first coordinate, this identification is invalid.

## 2. An exactly invariant approximator

On a compact invariant domain $K$ let $f$ be invariant. Suppose $p$ approximates $f$ with uniform error $\epsilon$. Average over normalised Haar measure,

$$
\bar p(x,h)=\int_G p(x,gh)\,dg.
$$

Right invariance of the measure gives exact invariance. The average error is at most $\epsilon$. If $p,f$ are smooth on an invariant neighbourhood, the same statement holds for every derivative through order two measured in multilinear operator norm on $K$. Differentiate under the integral. The linear map $(x,h)\mapsto(x,gh)$ has norm one and contributes once per derivative slot. Apply the argument to $p-f$.

**Finite realisation.** For continuous targets on compact Euclidean sets use polynomial density by Stone–Weierstrass. For a $C^2$ target on a neighbourhood of a closed box, polynomials approximate values and all derivatives through order two there. One proof rescales to the unit cube and uses tensor Bernstein polynomials. Differentiating a Bernstein basis once replaces coefficients by $n$ times their forward differences and lowers the degree by one. Iterating for a multi-index $\alpha$ with $|\alpha|\le2$ replaces coefficients by

$$
\left(\prod_i\frac{n!}{(n-\alpha_i)!}\right)
\Delta_{1/n}^{\alpha} f(k/n)
$$

in the tensor basis of degrees $n-\alpha_i$. Repeated integration expresses $n^{|\alpha|}\Delta^\alpha f$ as a cell average of $D^\alpha f$ with shifts at most $2/n$ per coordinate. Uniform continuity makes the difference from $D^\alpha f(k/n)$ vanish uniformly. The factorial prefactor divided by $n^{|\alpha|}$ tends to one. The basis weights are independent binomial probabilities with $k_i/n$ of variance at most $1/(4n)$ and mean within $2/n$ of the evaluation point. Uniform continuity and Chebyshev's inequality finish the proof, including the boundary.

A second proof avoids the boxes and works for every order $m$ and every compact set. Cut $f$ off to a function of compact support. For a polynomial $q$ the integral
$\int q(x-y)f(y)\,dy$ is a polynomial in $x$, and its derivatives are the same integrals with $D^\alpha f$ in place of $f$. Choose $q$ uniformly close to a narrow bump of
integral one, on the compact set of the differences $x-y$ that occur. By Stone–Weierstrass this is possible, and no derivative of $q$ is needed.

In Lean: `exists_polyFun_close` and `denseC_polyFun` in `lean/Lenticulum/PolynomialDensity.lean`, by the second proof; `average_derivatives` and `exists_invariant_polynomial` in
`lean/Lenticulum/InvariantPolynomials.lean`, for every order $m$. The arithmetic network is not in Lean.

Choose a box covering $K$ on which the target has that extension. Only $K$ must be invariant for the averaging estimate. Averaging a polynomial integrates finitely many coefficients and does not raise the degree. It can lower it: over $h \mapsto -h$ the average of $h^3+h^2$ is $h^2$. The result is a finite arithmetic network since $ab=((a+b)^2-(a-b)^2)/4$ with affine operations and squares. This is an existence result. Computing the invariant coefficients efficiently or realising the same class in a specific diffusion architecture needs a separate argument. Finite random group sampling generally loses exact invariance.

## 3. Compact sets of answers

> [!theorem] compact sets of orbits
> Let $X,H$ be compact, with $H$ invariant. Let $F(x)$ be nonempty compact subsets of $H/G$ varying continuously in Hausdorff distance. For every $\epsilon>0$ there is an exactly invariant polynomial $u$ such that
>
> $$
> S(x)=\{[h]:h\in H,\ u(x,h)\le\epsilon\},
> \qquad \sup_{x\in X}d_H(S(x),F(x))\le2\epsilon.
> $$
>
> > [!proof]
> > Approximate $f(x,h)=d_G([h],F(x))$, where distance to a set means the infimum. This is continuous since its variation is bounded by the Hausdorff variation of $F$ plus $\|h-h'\|$. Apply §2. Every true answer passes the threshold. Every accepted answer has distance at most $2\epsilon$ from the target. $\square$

^thm-orbit-sets

In Lean: `exists_invariant_accepted` in `lean/Lenticulum/SymmetricMinima.lean`, for the average of a function from any uniformly dense class, and
`exists_invariant_polynomial_accepted` in `lean/Lenticulum/InvariantPolynomials.lean`, for the invariant polynomial.

The result needs no smooth quotient, even at a point with extra symmetry. It supplies no conditioning bound on a root.

## 4. Stable minima as orbits

Let $x$ range over compact $X$. For each $x$ choose one critical orbit of an invariant $C^2$ energy $E$ and a representative $p=p_x$. Let $Q$ have orthonormal columns spanning $(T_pGp)^\perp$. In the affine slice $p+Qz$ suppose the following hold uniformly.

- On $\|z\|\le r$ the restricted Hessian of $E$ is at least $\mu I$ with $\mu>0$.
- The slice directions and the group tangent directions at every slice point span the ambient space.
- The union of the group translates of the closed slices lies in a compact invariant set on which §2 applies with a $C^2$ extension to a surrounding box.

At one nondegenerate minimum orbit the first two conditions hold on a sufficiently small slice by continuity and the rank of a spanning family at $p$. Uniform radii and gaps over queries are additional assumptions.

> [!theorem] persistence of a minimum orbit
> Choose an invariant polynomial $\widehat E$ by §2 with gradient error at most $\delta$, where $0<\delta<\mu r$, and Hessian error at most $\mu/2$. For every query there is exactly one critical orbit in the open radius-$r$ tube about the selected orbit. Its orbit distance is at most $\delta/\mu$. It is a minimum with no extra Hessian kernel beyond the orbit tangents.
>
> > [!proof]
> > Write $e(z)=E(x,p+Qz)$ and similarly $\hat e$. The approximate slice Hessian is at least $\mu I/2$. On the boundary,
> >
> > $$
> > z^\top\nabla\hat e(z)\ge\mu r^2-r\delta>0
> > $$
> >
> > by integration from $\nabla e(0)=0$. Thus the minimum on the closed ball lies inside, and strict convexity gives a unique slice root $z_*$. Invariance kills the derivative along orbit directions. The spanning condition then makes the full gradient zero. Strong monotonicity of the true slice gradient yields
> >
> > $$
> > \mu\|z_*\|\le\|\nabla e(z_*)\|\le\delta.
> > $$
> >
> > Every point of the open tube has a nearest point $gp$ on the old orbit. The displacement is normal there, so applying $g^{-1}$ places it in the slice ball. A critical point must therefore belong to the orbit of $p+Qz_*$. The orbit minimises throughout the tube. At a critical point the Hessian kills group tangents by differentiation along the orbit. Positive definiteness on the complementary slice and the spanning property exclude any other kernel. $\square$

^thm-orbit-persistence

In Lean: `exists_persistent_minimum`, for one query and any invariant energy within these errors on the slice, and `exists_polynomial_persistent_minima`
in `lean/Lenticulum/InvariantPolynomials.lean`, for one invariant polynomial and all queries and branches at once. There $E$ is $C^2$ and invariant on the whole space.

No continuous global choice of $p_x$ or $Q_x$ was used. Apply the result to disjoint tubes for several branches. To exclude extra critical points on a compact remainder require a separate lower bound $\|\nabla_h E\|>\delta$ there. Saddle orbits and collisions need other arguments.

## 5. What can still fail?

For $E_b(h)=(\|h\|^2-b)^2/4$ the normal gap $2b$ collapses as $b\downarrow0$. The quotient metric still makes sense at zero but a uniform linear stability estimate need not survive. Conversely a small noninvariant tilt can select a single angle even for $b$ far from zero. Measure the full orbit coverage as well as readout error.

[[RQ-023 Approximating Orbits with Finite Learners]] asks for bounds on representation cost and symmetry error. [[Implicit Differentiation Modulo Latent Symmetries]] treats derivatives of the resulting branch.
