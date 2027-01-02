#derivation #theorem

> The same feasible points can support different predictions. Choose the measure before assigning probabilities to roots.

> Sources: original calculations on regular charts. Compare [[Branches and the Discriminant]], [[Algebraic versus Geometric Distance]] and [[RQ-018 Compatible Conditional Measures]].
> tests: `tools/check_parked.py` (two unequal masses and scalar sensitivity).
> Theory (CT-ML wiki): [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## From a scalar energy back to a derivative

> [!proposition] Geometry at an exact root
> Let $r$ and the symmetric positive definite metric $M$ be $C^2$. The scalar energy $E=r^\top M r/2$ vanishes precisely on the feasible set. At a root, $\nabla^2 E=J^\top M J$ where $J=Dr$. Its kernel is $\ker J$, the tangent space at a regular level.
^prop-scalar-root

> [!proof]
> Positive definiteness gives the zero-set claim. In the product rule for the second derivative only terms differentiating both residual factors survive. The quadratic form on $v$ is $\|M^{1/2}Jv\|^2$, proving the kernel identity. Writing $H=\nabla^2 E$ and $S=Db$, with a square invertible target block $J_y$ one solves $H_{yy}S=-H_{yx}$ by cancelling $J_y^\top M$ to get $S=-J_y^{-1}J_x$.

Thus a scalar objective can recover regular sensitivity at second order. The vector residual gives it at first order and distinguishes the constraints. At a nonzero residual extra curvature terms survive. Even at zero, replacing $y$ by $y^2$ destroys regularity of the presentation.

## Three meanings of a constraint

1. Feasibility uses only the set $r^{-1}(0)$.
2. Residual noise uses a density in the coordinates of $r$ and a base measure on the variables.
3. Intrinsic volume uses the metric induced on the zero set, possibly multiplied by an explicit density.

> [!proposition] Regular chart weights
> Write $z=(x,y)$ with $k$ $C^1$ residuals $r$ and $k$ target coordinates, and let $dz=dx\,dy$ be Lebesgue measure. On a regular chart where $(x,y)\mapsto(x,r(x,y))$ is a diffeomorphism (so $J_y$ is invertible), the residual delta against $dz$ induces $dx/|\det J_y|$ along the graph. Multiplication by $\sqrt{\det(JJ^\top)}$ gives induced Euclidean graph volume.
^prop-chart-volume

> [!proof]
> Use $(x,r)$ as coordinates. The triangular derivative has determinant $\det J_y$. Integrate a continuous compactly supported test function in this chart against a normalised approximate identity in $r$ and take its zero-width limit. Continuity and compact support give the stated inverse determinant. For $S=-J_y^{-1}J_x$, factor $J=J_y[-S,I]$. Therefore
> $$
> \frac{\sqrt{\det(JJ^\top)}}{|\det J_y|}
> =\sqrt{\det(I+SS^\top)}
> =\sqrt{\det(I+S^\top S)}.
> $$
> The last equality follows from the common nonzero squared singular values. The last expression is the volume element of the graph parametrisation $(x,b(x))$.

For $\tilde r=A(z)r$ with smooth invertible $A$, on the locus $D\tilde r=AJ$. The residual delta gains $1/|\det A|$ and the volume multiplier gains $|\det A|$. They cancel for intrinsic volume. This proof assumes independent constraints. Duplicating an equation breaks the chart hypothesis.

## A two-root experiment

At fixed evidence take $r(y)=y^2-1$ with equal prior density at both roots. In order $(-1,1)$ the residual masses are proportional to $(1/2,1/2)$. Replace $r$ by $2^y r$. The inverse slopes become $(1,1/4)$ giving probabilities $(4/5,1/5)$. Intrinsic counting volume restores equal weights. A constant row transformation cancels in normalised weights at fixed evidence, but may still affect unnormalised evidence.

Conditioning the volume law of a positive-dimensional graph on $x$ can retain its graph-volume multiplier. It need not agree with assigning counting measure directly to the fibre. Specify which sampling process generates the evidence.

[[Geometry and Mass of a Relation]] derives the same weights as the small-noise limit of a learned precision, with the energy on the relation and the crossings where the formula fails.

## The noise sweep: what is expected

Written down and committed before the first run of `tools/conditional_mass.py` (F76). By hand; nothing in this section is measured.

The evidence is fixed, the prior is uniform on $K=[-2,2]$, $q(y)=y^2-1$, and the law is $p_\sigma\propto e^{-\|r\|^2/2\sigma^2}\,h$ on $K$ with $h=1$ or $h=|r'|$. The share is the mass of $[-2,0]$.

| $r$ | $h$ | limit of the share | expected at finite $\sigma$ |
|---|---|---|---|
| $q$ | $1$ | $1/2$ | $1/2$ at every $\sigma$ ($y\mapsto-y$) |
| $q$ | $\lvert r'\rvert$ | $1/2$ | $1/2$ at every $\sigma$ |
| $2^yq$ | $1$ | $4/5$ | $4/5+0.08\,\sigma^2(k_--k_+)\approx 0.8+0.01905\,\sigma^2$ |
| $2^yq$ | $\lvert r'\rvert$ | $1/2$ | exactly $A/(A+B)$, exponentially close to $1/2$ |

Here $k=(3r''^2-r'r''')/r'^4$ at a root is the $\sigma^2$ term of Laplace's method for the inverse branch of $r$: $k_-=3(1-3L+3L^2)$ and $k_+=\tfrac3{16}(1+3L+3L^2)$ with $L=\log 2$.
With $v=r$ as the variable, $A=\Phi(0.75/\sigma)-\Phi(-1/\sigma)$ and $B=\Phi(12/\sigma)+\Phi(-1/\sigma)-2\Phi(m/\sigma)$, where $\Phi$ is the normal distribution function and $m=\min_{[0,2]}2^yq<-1$.

Two cases break the assumption that $Dr$ has full rank, and the formulas above are not claimed for them.

- **Crossing**, $r=xy$ on $[-1,1]^2$, $h=1$: $Dr=0$ at the origin. Expected: $\sigma^{-1}Z=2\sqrt{2\pi}\,F(1/\sigma\sqrt2)$ with $F(a)=\int_0^a\operatorname{erf}(t)/t\,dt\approx\log 2a+\gamma/2$, which has no finite limit, and the share
  outside the box $[-\varepsilon,\varepsilon]^2$ is $1-F(\varepsilon^2/\sigma\sqrt2)/F(1/\sigma\sqrt2)$, which falls like $\log(1/\varepsilon^2)/\log(1/\sigma)$.
- **Duplicated constraint**, two equations for one unknown: $\det(Dr\,Dr^\top)=0$ everywhere, so $h=\sqrt{\det(Dr\,Dr^\top)}$ gives the zero measure and no law. With $h=1$ the two equations are one equation $\|r\|=0$: $(q,q)$ is $q$ at the width
  $\sigma/\sqrt2$, and $(q,2^yq)$ is $q\sqrt{1+4^y}$, whose share is near $2/3$. The mass $\sigma^{-2}Z$ grows like $1/\sigma$.

## A branch objective

For finitely many (at least one) regular roots with positive unnormalised masses $a_j$ and probability vector $w$, use
$$
F(w)=\sum_j w_j\log(w_j/a_j)
=\mathrm{KL}(w\Vert a/Z)-\log Z,\qquad Z=\sum_j a_j.
$$
This follows by expanding the logarithm with $0\log0=0$. Jensen's inequality gives nonnegative KL with equality at $a/Z$. Residual energy alone is zero at every root, so dropping unequal reference weights changes the optimum. For smooth masses on a fixed branch set, differentiating $w_j=a_j/Z$ gives $dw_j=w_j(d\log a_j-\sum_i w_i\,d\log a_i)$. A merge, vanishing mass or critical root needs separate analysis.

## Open question

Can a graph preserve a declared measure under elimination, duplication of constraints and changes of residual basis when strata of different dimensions meet? Start with F76 in [[Backlog F Families]]. Compare actual conditional masses with a specified small-noise process. At a singularity the regular formula is no longer a definition.
