#theorem #derivation #design

> A soft choice among convex energies loses curvature through disagreement between their gradients. For a small number of alternatives, a small matrix detects the loss exactly. It can also warn when a linear solve is close to singular.

> Sources: original derivations and proposed diagnostics for this vault. [[RQ-008 Overlays, Mixtures and Tropical Limits]] gives the product and switch semantics. [[Compositional Inference and Optimisation]] gives the solver context.
>
> code: `bench/adversarial/formulas.jl` checks the Hessian, the inertia test, the downdate and the residual bound on random instances.
>
> Theory (CT-ML wiki): [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## 1. Where negative curvature comes from

Fix $T>0$ and $K$ twice continuously differentiable branch energies on the same free coordinates. Absorb constant positive weights into their offsets. Put

$$
E=-T\log\sum_i e^{-E_i/T},\quad
p_i=\frac{e^{-E_i/T}}{\sum_j e^{-E_j/T}},\quad
g_i=\nabla E_i,\quad \bar g=\sum_i p_i g_i.
$$

Direct differentiation gives $\nabla E=\bar g$ and $\nabla p_i=-p_i(g_i-\bar g)/T$. Substitute in the product rule and use $\sum_i p_i(g_i-\bar g)=0$ to get

$$
H=\nabla^2E=A-UU^\top,\qquad
A=\sum_i p_i\nabla^2E_i,\qquad
U_i=\sqrt{p_i/T}\,(g_i-\bar g).
$$

Here $U_i$ is column $i$. Since $U\sqrt p=0$ the correction has rank at most $K-1$. If $A\succeq0$, $H$ is nonnegative on $\ker U^\top$. Every strictly negative subspace intersects that kernel trivially. Hence at most $\min(d,K-1)$ eigenvalues are negative in dimension $d$. No bound on their magnitude follows. A state-dependent gating probability must be differentiated inside its effective branch energy. The convex-branch assumption may then fail.

In Lean: `hasGradientAt_softMin`, `hasFDerivAt_meanGradient` and `negCount_hessian_le` in `lean/Lenticulum/SoftSwitch.lean`. The bound holds for every
$A\succeq0$, also where single branches are not convex.

**Two branches.** Take $E_\pm(x)=\lambda(x\mp a)^2/2$. Symmetry makes zero stationary and

$$
E''(0)=\lambda-\lambda^2 a^2/T.
$$

At $T=\lambda a^2$ for $a>0$ the quadratic term vanishes. The expansion of $\log\cosh$ gives the positive quartic coefficient $\lambda^4a^4/(12T^3)$. Zero is a flat minimum there. Below the threshold the origin is a maximum despite two strictly convex branches. The negative direction is physical. Removing it as a gauge would change the model. In Lean: `deriv_deriv_softPair_zero`, a global minimum at zero for $T\ge\lambda a^2$ (`softPair_zero_le`),
and a local maximum for $T<\lambda a^2$ (`isLocalMax_softPair`), and the quartic coefficient, at every temperature (`tendsto_softPair_quartic`).

## 2. A small inertia test

> [!proposition] inertia in switch space
> Assume $A\succ0$. Drop redundant columns by a thin factorisation preserving $UU^\top$ if worthwhile. Solve $AW=U$ and set $S=I-U^\top W$. Then
>
> $$
> n_-(H)=n_-(S),\quad n_0(H)=n_0(S),\qquad
> H\succ0\ \Longleftrightarrow\ S\succ0.
> $$
>
> > [!proof]
> > Complete the square in the block quadratic form
> >
> > $$
> > x^\top A x+2x^\top Uy+y^\top y
> > =x^\top Hx+\|y+U^\top x\|^2
> > =(x+Wy)^\top A(x+Wy)+y^\top S y.
> > $$
> >
> > Both triangular changes of coordinates are invertible. Inertia is preserved under congruence, and the extra identity and $A$ blocks are positive. $\square$

^prop-switch-inertia

Proved in Lean (`lean/Lenticulum/SwitchInertia.lean`: `negCount_downdate`, `finrank_ker_downdate`, `posDef_downdate_iff`), by the same square read in two ways. The count of
negative directions needs $A\succeq0$ and a solution $W$ of $AW=U$ only. The solve, the determinant, the margin $\gamma A$ and the check below are `downdate_solve`, `det_downdate`, `downdate_ge_of_margin` and
`negCount_eq_of_certificate`.

The eigenvalues themselves need not agree. For $S\succeq\gamma I$ with $0<\gamma\le1$, the squared operator norm of $A^{-1/2}U$ is at most $1-\gamma$. This implies $H\succeq\gamma A$. A small margin calls for a residual check on the solves for $W$.

When $S$ is invertible, solve $Ay=b$ and return

$$
x=y+WS^{-1}U^\top y .
$$

Indeed $HW=US$ and $Hy=b-UU^\top y$. This proves the downdate form of the Woodbury identity without forming any inverse. The same block factorisations give $\det H=\det A\det S$. For indefinite $S$, use a pivoted symmetric indefinite solve or an explicit eigendecomposition. The Newton step then needs a descent or trust-region check. Near a zero eigenvalue report uncertainty rather than trusting its floating-point sign.

**A posteriori check.** If $\lambda_{\min}(A)\ge\mu>0$, approximate $\widehat W$ has residual $R=U-A\widehat W$. Then

$$
\|S-\operatorname{sym}(I-U^\top\widehat W)\|_2
\le \|U\|_2\|R\|_2/\mu
$$

because $W-\widehat W=A^{-1}R$ and symmetrising is contractive in spectral norm. Eigenvalues farther from zero than this bound have certified signs in exact arithmetic with exact residuals. Account for rounding separately in a verified implementation.

## 3. Several switches and singular directions

For a sum of separately marginalised local energies with affine ports $P_j z+c_j$, pull back each $A_j$ by $P_j^\top A_jP_j$ and concatenate $P_j^\top U_j$. The rank budget is at most $\sum_j(K_j-1)$ (`negCount_sub_sum_le` in Lean, for $A\succeq0$). This can be much smaller than the joint assignment count. Summing local marginal energies assumes the discrete sums factorise at fixed $z$. A shared switch must be summed once using the combined branch energies. The outcome of eliminating continuous latents first can also couple switches.

A singular base needs special care. If $v\in\ker A$, then $v^\top H v=-\|U^\top v\|^2$. A nonzero value reveals genuine negative curvature. For instance $E_\pm(x)=\pm x$ have zero branch Hessians and a negative soft-switch Hessian at zero. Blindly substituting a pseudoinverse for $A^{-1}$ would miss it. If $\ker A\subseteq\ker U^\top$, the common null space decouples. Restrict to its orthogonal complement for the test. Before quotienting an actual model, check readout and energy invariance as in [[Implicit Differentiation Modulo Latent Symmetries]].

## 4. A proposed solver decision

1. Clamp evidence, whiten the residuals and determine whether the restricted base admits a positive lower bound. See [[Square-Root Factors and Gaussian Branches]].
2. If the branch rank is small, solve for $W$ using the same base factorisation across right-hand sides. Compare the smallest eigenvalues of $S$ with the error bound above.
3. For certified positive curvature reuse the base solve with the correction. For a negative direction use a safeguarded step or inspect explicit switch assignments. For an unresolved sign refine the solves or fall back to a direct inertia calculation.
4. Recompute responsibilities after the step. The certificate is pointwise. It cannot certify a global basin, the discrete optimum or the curvature of the entire training objective.

The method needs one base solve per retained column, storage for $W$ and a small dense factorisation. A cheap base solve and small effective rank are both important. Measured ([[Composition Experiments]] §14): for a dense base without a factor at hand, forming and factorising $H$ takes about the same time.
