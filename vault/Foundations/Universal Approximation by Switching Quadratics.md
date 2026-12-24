#theorem #derivation

> A product of convex factors with affine wiring stays convex. A switch between quadratics of identical curvature can approximate any continuous energy on a compact domain. The common curvature may depend on the requested accuracy.

> Sources: Nguyen et al., *Approximation of Probability Density Functions via Location-Scale Finite Mixtures in Lebesgue Spaces*, Theorem 2(a), for related density approximation. Amos, Xu and Kolter, *Input Convex Neural Networks*, Proposition 1, for a nonlinear convex branch class. The energy constructions, bounds and connection to the factor interface are derived here.
>
> Bibliography: [[Bibliography#^nguyen2020mixtures|Nguyen et al. 2020]] · [[Bibliography#^amos2017input|Amos et al. 2017]]
>
> code: `lib/Lenticulum.jl/src/switching.jl`, `lib/Mycelium.jl/src/overlay.jl`
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## 1. What is constrained?

Let $z$ collect the free channels after a clamp. A scalar energy $E$ has a symmetric Hessian when it is twice continuously differentiable. On a convex domain, positive semidefiniteness (PSD) of that Hessian is equivalent to convexity by restriction to lines. Positive definiteness (PD) implies strict convexity. A uniform lower bound $\mu I$ with $\mu>0$ gives strong convexity. On all of Euclidean space the resulting quadratic lower bound gives existence and uniqueness of a minimiser. On an open bounded domain the infimum might lie on the missing boundary.

If the learner instead emits a field $F$, ask about its **state Jacobian**. On a convex open set containing zero, symmetry gives a potential

$$
E(z)=\int_0^1 F(tz)^\top z\,dt.
$$

Indeed differentiation gives the integral of $F(tz)+t DF(tz)^\top z$. By symmetry this is the derivative of $tF(tz)$ with respect to $t$, hence $\nabla E=F$. Translate the origin if necessary. A PSD matrix of parameters alone gives no such guarantee. For example $E(z)=(z^2-1)^2/2$ has a positive residual weight but $E''(0)=-2$.

## 2. Why a product cannot do everything

For convex members on affine ports the ordinary unnormalised [[RQ-008 Overlays, Mixtures and Tropical Limits|overlay]] has energy

$$
E(z)=\sum_i E_i(A_i z+b_i),\qquad
\nabla^2E=\sum_i A_i^\top\nabla^2E_i A_i\succeq0.
$$

Each quadratic form in a direction $v$ is nonnegative by evaluating the member on $A_iv$. The same convexity claim without derivatives follows from Jensen's inequality. Clamping is an affine restriction. Partial minimisation $V(x)=\inf_h E(x,h)$ also preserves convexity when finite. Take two nearly optimal witnesses, interpolate them with the same weights as their queries, apply joint convexity and send the optimality errors to zero.

Consequently any nonempty set of global minima is convex. The energy $(z^2-1)^2$ on $[-1,1]$ cannot even be approximated uniformly within error strictly below $1/2$ by convex energies. Its midpoint exceeds the average of its endpoints by one. A convex approximant with error $\epsilon$ could account for at most $2\epsilon$.

In Lean: `convexOn_overlay`, `convexOn_partialMin`, `double_well_error` in `lean/Lenticulum/SwitchDensity.lean`.

These statements concern affine wiring and **joint** convexity. Convexity in a designated output alone need not survive a change of polarity. A conditional normaliser depending on the remaining inputs also changes the energy. For example, an arbitrary nonlinear $g$ can enter $\|y-g(x)\|^2$ while leaving the $y$ Hessian constant.

## 3. Hard switches

> [!theorem] hard switches
> For nonempty compact $K\subset\mathbb R^d$, continuous $f:K\to\mathbb R$ and $\epsilon>0$, there exist finitely many $a_i\in K$, offsets $c_i$ and a common $\lambda>0$ such that
>
> $$
> q_i(z)=c_i+\tfrac{\lambda}{2}\|z-a_i\|^2,\qquad
> \left\|\min_i q_i-f\right\|_{\infty,K}<\epsilon.
> $$
>
> > [!proof]
> > Choose $\delta>0$ giving oscillation below $\epsilon/2$ at distances below $\delta$. Choose $\lambda\delta^2/2>\max f-\min f$. Take a finite $r$-net with $r<\delta$ and $\lambda r^2/2<\epsilon/2$. Set $c_i=f(a_i)$. A nearest centre gives a value below $f(z)+\epsilon$. Every centre within $\delta$ gives at least $f(z)-\epsilon/2$. Farther centres cost more than $\max f$. Take the minimum and use compactness. $\square$

^thm-hard-switches

For an $L$-Lipschitz target with $L>0$, the lower error is at most $L^2/(2\lambda)$ by minimising $\lambda s^2/2-Ls$. The upper error is at most $Lr+\lambda r^2/2$. Thus $\lambda=L^2/\epsilon$ and $r=\epsilon/(2L)$ suffice. The net size can still grow exponentially with dimension. A constant target follows from the first proof. In Lean: `exists_hardSwitch`, `hardSwitch_lipschitz`.

## 4. Soft switches at two temperature regimes

Write $S_T=-T\log\sum_i\exp(-q_i/T)$. Factoring out the largest exponential gives

$$
\min_i q_i-T\log N\le S_T\le\min_i q_i.
$$

Use §3 at half the tolerance and choose $T\log N<\epsilon/2$. This gives smooth approximants but changes the temperature as the net grows.

> [!theorem] soft switches at fixed temperature
> For any prescribed $T>0$, the same uniform density holds for $S_T$ with arbitrary real offsets and centres in the ambient space. The common curvature is free to grow.
>
> > [!proof]
> > Put $g=\exp(-f/T)$ and $m=\min_K g>0$. Extend $g$ to a nonnegative continuous compactly supported function on $\mathbb R^d$ by the Tietze extension theorem followed by a continuous cutoff equal to one on $K$. Write $\phi_s$ for the centred Gaussian density of covariance $s^2I$.
> >
> > First $g*\phi_s\to g$ uniformly. Split the expectation of $g(z-sZ)-g(z)$ for standard normal $Z$ according to whether $\|sZ\|<\delta$. Uniform continuity controls the first part and $2\|g\|_\infty$ times the tail probability controls the second.
> >
> > Now fix $s$. Partition the compact support into finitely many small measurable cells. Replace each positive-mass cell by one point $a_i$ with mass $w_i=\int_{\text{cell }i}g(y)\,dy$. The convolution error on $K$ is bounded by the total mass times the largest oscillation of $\phi_s(z-y)$ in a cell, uniformly small by compactness. This gives
> >
> > $$
> > p(z)=\sum_i w_i\phi_s(z-a_i),\qquad
> > \|p-g\|_{\infty,K}<\eta.
> > $$
> >
> > Choose $\eta<m/2$ with $2T\eta/m<\epsilon$. The mean value theorem for the log gives $\|-T\log p-f\|_{\infty,K}<\epsilon$. Expand the Gaussian to obtain $S_T$ with $\lambda=T/s^2$ and $c_i=-T\log(w_i(2\pi s^2)^{-d/2})$. $\square$

^thm-fixed-temperature

**Why curvature must be allowed to change.** For both constructions $E(z)-\lambda\|z\|^2/2$ is concave, being a minimum of affine functions or a negative log-sum-exp of affine functions with positive temperature. This property survives uniform limits on a convex compact domain. A fixed upper curvature cap therefore excludes even steeper convex quadratics. Increasing the branch count alone cannot remove that restriction. Explicitly, with curvatures of at most $\Lambda$ the error against $\tfrac m2\|z\|^2$ is at least $(m-\Lambda)\|x-y\|^2/16$ for any $x,y$ in the convex domain, by comparing the midpoint with the ends. In Lean: `exists_softSwitch` for the theorem, `cap_hard`, `cap_soft` and `error_of_cap` for the cap.

## 5. Realisation and scope

In [[Switching Constraint Factors]] take a residual $Az-b_i$, shared noise $Q$ and switch weights proportional to $\exp(-c_i/T)$. Choose $A=\sqrt{\lambda/T}I$, $Q=I$ and $b_i=Aa_i$. Marginalising the switch and multiplying the negative log by $T$ yields $S_T$ up to a global additive constant. Retain that constant for absolute energy comparisons. A softmax removes a common logit offset, so use a separate scalar if the energy level itself matters. Hard minimisation is a different query. Changing temperature while holding the offsets fixed requires rescaling both logits and precision.

Apply the theorem to a distance target as in [[Uniform Approximation of Compact Relations]]. A threshold recovers the approximate set on $K$. This gives no guarantee that every desired point is a stable root, that the approximation is accurate outside $K$, or that branch probabilities are calibrated. For a common finite reference measure on $K$ with positive mass, an energy error $\epsilon$ bounds the ratio of normalised Gibbs densities at temperature $T$ between $e^{-2\epsilon/T}$ and $e^{2\epsilon/T}$ by bounding both numerator and partition function. A shrinking temperature makes this guarantee weaker.

[[RQ-025 Branch Complexity of Switching Quadratics]] asks how many branches are really needed. [[Curvature of Soft Switches]] explains where negative curvature enters. [[Square-Root Factors and Gaussian Branches]] treats exact inference after fixing the switches.
