#definition #theorem #derivation

> A whole surface can minimise an energy while the energy still grows quadratically away from it. The Hessian then tells us how accurately we have reached the surface. The readout tells us whether we also have to locate a particular point on it.

> Sources: Banyaga and Hurtubise, *The Morse-Bott Inequalities via Dynamical Systems*, Definition 4 and Lemma 5. The proof below uses local matrix factorisation. The residual estimates and examples are derived here for Lenticulum.
>
> Bibliography: [[Bibliography#^banyaga2007morse|Banyaga & Hurtubise 2007]]
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

## 1. Start with a circle

Clamp a positive scalar $b$. For $h\in\mathbb R^2$ put

$$
E_b(h)=\tfrac14(\|h\|^2-b)^2,\quad
\nabla E_b=(\|h\|^2-b)h,\quad
H_b=2hh^\top+(\|h\|^2-b)I.
$$

On the circle of radius $\sqrt b$ the tangent eigenvalue is zero and the radial eigenvalue is $2b$. The readout $\|h\|^2$ is determined. The first coordinate is not. At the origin the gradient also vanishes, but the Hessian is $-bI$. A root finder can return a maximum with zero residual.

At $b=0$ the minimum is isolated and the whole Hessian vanishes. The distance from the minimum now scales as the cube root of the gradient norm. This is a useful failure case for a linear error estimate.

## 2. Definition and local normal form

Work in finite dimensions with a smooth energy $E$ and a connected embedded submanifold $M$ of critical points. Locally $E$ is **Morse–Bott along $M$** if

$$
\ker H(p)=T_p M,\qquad H(p)=D^2E(p),\quad p\in M.
$$

Differentiating $\nabla E=0$ along a curve in $M$ gives the inclusion from right to left. Equality means that the Hessian restricted to the normal space is invertible. This restriction may have negative eigenvalues. Their count is the normal index. An isolated nondegenerate critical point is the zero-dimensional case.

> [!lemma] Morse–Bott
> Near each $p\in M$ there are smooth coordinates $(s,u,v)$ with $M$ given by $u=v=0$ and
>
> $$
> E=E(p)+\|u\|^2-\|v\|^2.
> $$
>
> > [!proof]
> > First straighten $M$ to $z=0$ in coordinates $(s,z)$. The value there is constant since its differential vanishes. Taylor expansion in $z$ with integral remainder gives
> >
> > $$
> > E(s,z)-E(p)=z^\top A(s,z)z,\qquad
> > A(s,z)=\int_0^1(1-t)D^2_{zz}E(s,tz)\,dt.
> > $$
> >
> > At the base point $A$ is symmetric and invertible by the kernel condition. A fixed linear change makes it diagonal there with entries $\pm1$. Nearby, all leading principal minors stay nonzero. Symmetric elimination therefore gives $A=LDL^\top$ with smooth unit lower triangular $L$ and diagonal $D$ of fixed signs. Set $w=|D|^{1/2}L^\top z$. Its derivative in $z$ at the base point is invertible, since terms differentiating the matrices multiply $z=0$. The inverse function theorem makes $(s,w)$ local coordinates. Group the positive and negative entries of $w$ to obtain $u,v$. $\square$

^lem-morse-bott

The coordinates are local and need not preserve distances. The lemma also shows that no extra critical points occur sufficiently close to the given point. A global frame of the normal bundle is unnecessary.

In Lean ([[Formal Verification in Lean]]): `morseBott_lemma` in `lean/Lenticulum/MorseBottNormalForm.lean`, for an energy of class
$C^{n+2}$ and coordinates of class $C^n$, $n \ge 1$, with the statement on critical points. The proof there replaces the elimination by a smooth
square root: near $J = A(p)$ every symmetric $A$ is $R^\top J R$ with $R = (J^{-1}A)^{1/2}$ near the identity, so $w = Rz$, before a
fixed linear change that gives the signs.

## 3. What a small residual certifies

Suppose $M$ is compact without boundary in Euclidean space and the least singular value of the normal Hessian is at least $\mu>0$. Choose a small tube where a nearest point $p$ exists and the Hessian is $L$-Lipschitz along normal segments. Write $h=p+n$ and $r=\|n\|=d(h,M)$. Minimising distance gives $n\perp T_pM$. Integration along the segment yields

$$
\|\nabla E(h)-H(p)n\|\le Lr^2/2,
\qquad \|\nabla E(h)\|\ge \mu r-Lr^2/2.
$$

Hence if $Lr\le\mu$ then $r\le 2\|\nabla E(h)\|/\mu$. For an approximate field within $\delta$ and measured residual $\eta$, replace the numerator by $2(\eta+\delta)$. The point must already be in the tube. For a minimum with normal Hessian at least $\mu I$, a second integration gives

$$
E(h)-E(p)\ge \mu r^2/2-Lr^3/6\ge\mu r^2/3.
$$

A Lipschitz readout constant on $M$ inherits the distance bound multiplied by its Lipschitz constant. If the readout varies along $M$, even an exact root leaves that ambiguity unresolved.

In Lean: `infDist_le_of_residual`, `infDist_le_of_approx_residual`, `energy_ge_infDist_sq` and `readout_le_of_infDist` in
`lean/Lenticulum/MorseBott.lean`. The first three need only a nonempty compact set $M$ of zeros such that the kernel of $H(p)$ consists of velocities of curves in $M$, not
that $M$ is a manifold. The last needs only that $M$ is compact and nonempty. `sphere_isMorseBott` is the example of §1 in every dimension.

## 4. Which flat directions should survive?

For $E=\|r(h)\|^2/2$ with $r$ of class $C^1$ near $h$, at zero residual, $H=Dr^\top Dr$. Thus $\ker H=\ker Dr$ by the squared norm identity. Constant rank of $Dr$ nearby makes the zero set an embedded manifold with precisely this tangent space by the constant rank theorem. At nonzero residual the additional term $\sum_i r_iD^2r_i$ can change both rank and sign.

A symmetry is stronger information. A group preserving both energy and readout generates invisible tangent directions. Check that they span the entire Hessian kernel before treating the whole minimum manifold as a single answer. A discrete symmetry can identify several isolated minima without producing a single tangent direction.

Adding $\epsilon h_1$ to the circle energy restricts the perturbation to $\epsilon\sqrt b\cos\theta$ on the old circle. At a critical point of the perturbed energy the angular derivative forces $\sin\theta=0$ away from the origin. A tiny smooth perturbation can therefore destroy most representatives. Compare [[Universal Approximation Modulo Latent Symmetries]] for a way to preserve them and [[Implicit Differentiation Modulo Latent Symmetries]] for a backward solve.

In [[RQ-022 Certifying Critical Manifolds After Edits]] the test is whether the next factor preserves the visible answer, breaks the symmetry, or leaves an additional uncontrolled mode.
