#theorem #derivation #design

> A singular state Hessian can yield a unique training gradient. Solve on a transverse slice, then test whether the answer is independent of the chosen representative. This note gives a local theorem and a backward solve for energy models.

> Sources: Arbel and Mairal, *Non-Convex Bilevel Games with Critical Point Selection Maps*, Theorem 1 (the Morse–Bott lemma with parameters), Proposition 6 (the mixed derivative lies in the range of the Hessian) and Theorem 2, equation (4) (the pseudoinverse formula for the derivative of a selected local minimiser), and Proposition 4 (the resulting gradient of an outer objective). The treatment of invariant readouts below, including saddles, the bordered solve, its error estimate and the examples are derived in this vault.
>
> Bibliography: [[Bibliography#^arbel2022selection|Arbel & Mairal 2022]]
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

## 1. Differentiate the observation

Let $\theta$ denote parameters or continuous evidence. A fixed compact Lie group acts orthogonally on the latent state $h$. Assume $E(\theta,h)$ is $C^2$ and the scalar readout $L(\theta,h)$ is $C^1$, both invariant in $h$ for all nearby $\theta$. For a vector readout apply the argument componentwise, or after pairing with an output cotangent.

At $(\theta_0,p)$ suppose $E_h=0$ and write

$$
H=E_{hh},\quad B=D_\theta\nabla_h E,\quad
T=T_p(Gp),\quad \ker H=T.
$$

Gradients are columns. A minimum is useful for inference but the derivative argument also holds for a saddle. Let $Q$ have orthonormal columns spanning $T^\perp$. The matrix $Q^\top H Q$ is invertible since the symmetric $H$ maps $T^\perp$ bijectively to itself.

> [!theorem] gradient of an invariant readout
> Locally the critical orbit continues with a $C^1$ representative $h(\theta)$ through $p$. All nearby critical representatives of that orbit give the same function $\ell(\theta)=L(\theta,h(\theta))$, and
>
> $$
> \nabla_\theta\ell=\nabla_\theta L-B^\top H^\dagger\nabla_h L
> $$
>
> at the base point. Here $\dagger$ denotes the Moore–Penrose inverse. The formula requires neither differentiating that inverse nor choosing a global coordinate system for the quotient.
>
> > [!proof]
> > Keep $p,Q$ fixed. The equation
> >
> > $$
> > Q^\top\nabla_hE(\theta,p+Qz)=0
> > $$
> >
> > has invertible derivative $Q^\top H Q$ in $z$ at $(\theta_0,0)$. The implicit function theorem gives a unique local $C^1$ solution $z(\theta)$. For infinitesimal rotations $A_j$ choose $A_jp$ forming a basis of $T$. Together with $Q$, the vectors $A_j h$ still span near $p$ by continuity. Invariance makes $\nabla_h E$ orthogonal to them, so the slice solution is a full critical point.
> >
> > To see local uniqueness modulo the action, the map
> >
> > $$
> > (a,z)\longmapsto\exp\left(\sum_j a_j A_j\right)(p+Qz)
> > $$
> >
> > has invertible derivative at zero by the same basis test. Each nearby critical point can therefore be moved to the slice and must give the same $z(\theta)$. This uses a local group chart in the orbit directions only. It also works when some group elements fix $p$.
> >
> > Differentiate the slice equation to obtain
> >
> > $$
> > D_\theta h=-Q(Q^\top H Q)^{-1}Q^\top B=-H^\dagger B.
> > $$
> >
> > The last matrix inverse on the normal space extended by zero on $T$ is the pseudoinverse. In any other differentiable lift through $p$, the derivative differs by a vector in $\ker H$ in each column, since both lifts satisfy the full critical equation. Invariance gives $\nabla_h L\perp T$. The chain rule proves the formula. For a different representative $gp$, $H$ transforms to $gHg^\top$, $B$ to $gB$ and the readout gradient to $g\nabla_hL$. The contractions are unchanged. $\square$

^thm-invariant-gradient

In Lean: `exists_orbit_branch`, `readout_eq` and `hasGradientAt_readout` in `lean/Lenticulum/SymmetricImplicit.lean`. The proof there moves a nearby critical point to the slice without a group chart: take the point of its orbit nearest to $p$. At a nearest point $y$ the derivative along each generator gives $(y-p)^\top A_jy=0$, and since $A_j$ is skew this is $(A_jp)^\top(y-p)=0$, so $y$ is in the slice.

**What is not new.** The state derivative $-H^\dagger B$ is equation (4) of Arbel and Mairal, transposed to the convention here, and their Proposition 4 has the resulting gradient of an outer objective, direct term minus pseudoinverse term. They prove it for the limit of a gradient flow started at a local minimiser of a Morse–Bott family, without assuming a symmetry. The assumption of a group action gives a shorter proof by the implicit function theorem, covers saddles and shows that an invariant readout has the same gradient for every representative.

The invariance is needed for all nearby $\theta$. For a parameter that breaks the symmetry the formula still returns a number, and that number can depend on the representative ([[Observable Derivatives at Constant Rank]] §5). There the theorem is also extended to residuals of constant rank without a group.

A loss that selects a particular angle violates the hypothesis. A solver initialisation or a training trajectory can select an angle, but the derivative of that selection requires additional information. See [[Latent Variables and Identifiable Answers]] for the general compatibility equations.

## 2. A backward pass with a rank check

Let $U$ be an orthonormal basis for $T$. Differentiate $(Ah)^\top\nabla_hE=0$ in $\theta$ with $h$ fixed. Hence $U^\top B=0$. Likewise $U^\top\nabla_h L=0$. In exact arithmetic solve

$$
\begin{pmatrix}H&U\\ U^\top&0\end{pmatrix}
\binom{w}{\lambda}=\binom{\nabla_h L}{0},
\qquad \nabla_\theta\ell=\nabla_\theta L-B^\top w.
$$

For a homogeneous right-hand side, multiplying the first row by $U^\top$ gives $\lambda=0$. Then $w$ is both tangent and normal, hence zero. This proves invertibility. For invariant data the same multiplication gives $\lambda=0$ and $w=H^\dagger\nabla_h L$. A large multiplier is a warning that the readout or computed tangent basis needs inspection. An incomplete basis can leave the system singular.

Let $P=I-UU^\top$. With exact $H,B,U$ and smallest nonzero singular value at least $\mu$, an approximate adjoint $\hat w$ contributes gradient error bounded by

$$
\|B^\top(\hat w-w)\|\le
\frac{\|B\|}{\mu}\|P(H\hat w-\nabla_hL)\|.
$$

Indeed $B^\top$ kills the tangent error and the inverse normal Hessian has norm at most $1/\mu$. In Lean: `bordered_existsUnique`, `bordered_multiplier`, `adjoint_error_le`. This bound concerns only the linear solve at an exact critical point. It excludes errors from the forward solve and from estimating the symmetry. The implementation (`generators` of `implicit_pullback`, [[orbits]]) takes known generators and solves with $H+\sigma UU^\top$ in place of the bordered matrix, dense or by Hessian-vector products. For invariant data the solution is the same $w$. For a positive normal Hessian one may solve on the normal space with conjugate gradients. The full bordered matrix is indefinite.

## 3. An analytic check

Use $E_b$ from [[Morse-Bott Critical Manifolds]] with $b>0$. On a minimum $H=2hh^\top$, $B=-h$ and the fixed-angle lift has $dh/db=h/(2b)$. For $L=\|h\|^2$ the formula gives

$$
d\ell/db=2h^\top h/(2b)=1.
$$

A moving angle adds $\theta'(b)(-h_2,h_1)$ to the lift derivative and contributes zero to this readout. For $L=h_1$ it contributes $-\theta'(b)h_2$. At the point $(\sqrt b,0)$ even this noninvariant readout has zero tangent derivative. A pointwise orthogonality test alone does not establish invariance along an orbit.

Replacing $H$ by $H+\gamma I$ in the backward pass returns $2b/(2b+\gamma)$ for the squared-radius derivative. Adding $\gamma UU^\top$ instead changes only the tangent solve and gives exactly one for $\gamma>0$. Both procedures assume a fixed forward solution. Adding a regulariser to the forward model is a separate change.

At $b=0$ the tangent dimension drops, $H=0$ and the hypothesis fails. The minimum readout is $\max(b,0)$ if negative $b$ is allowed. No two-sided derivative exists there.

## 4. After graph edits

For two positive semidefinite Hessians at a common stationary state,

$$
\ker(H_1+H_2)=\ker H_1\cap\ker H_2.
$$

The quadratic forms are nonnegative, so their sum vanishes exactly when both vanish. Taking square roots of the matrices proves the claim. Embed local blocks in global coordinates before intersecting. For an indefinite pair $H_1=I,H_2=-I$ cancellation breaks the rule. A shifted solution requires recomputing the test.

For example, attach a sensor $(h_1-c)^2/2$ to the circle with $|c|<\sqrt b$. At each exact intersection the old tangent changes $h_1$, so the sensor removes the continuous null direction. Two isolated minima remain. A cached gauge choice can discard one of them. At tangency $|c|=\sqrt b$ the zero set is isolated but its Hessian still has a kernel. The linear test cannot guarantee a symmetry.

Freezing an old factor keeps its state derivatives in $H$. Detaching its messages can change the kernel. [[RQ-024 Gradients Across Symmetry Changes]] and [[RQ-022 Certifying Critical Manifolds After Edits]] specify tests before reusing a reduction. [[Universal Approximation Modulo Latent Symmetries]] gives a sufficient condition for persistence of a minimum orbit.
