#derivation #theorem

> How far can a regular root and its implicit derivative move when we replace a factor? A local estimate also gives a way to test a proposed replacement.

> Sources: original derivations using the contraction principle and the implicit function theorem. See [[RQ-017 Uniform Answers Under Composition]] and [[Backpropagation by the Implicit Function Theorem]].
> tests: `tools/check_parked.py` (shifted fold, loop, linear covariance and sparse counts).
> Theory (CT-ML wiki): [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## A certificate on one patch

Write $x$ for evidence, $y$ for a square target and $r(x,b(x))=0$. Let $x$ range over a compact set $K$ with a continuous branch $b$. Both residuals $r,s$ are $C^1$ on a neighbourhood of the closed fibrewise tube $\{(x,y):x\in K,\ \|y-b(x)\|\le a\}$ of radius $a>0$ about this graph. Use Euclidean operator norms. Set $A(x)=D_y r(x,b(x))$ and suppose $\|A^{-1}\|\le M$ uniformly.

> [!proposition] Persistence and sensitivity
> Suppose $\|s(x,b(x))\|\le e$, $\|I-A^{-1}D_y s(x,y)\|\le q<1$ throughout the tube and $Me<(1-q)a$. For each query there is exactly one root $c(x)$ of $s$ in the ball about $b(x)$ and $\|c-b\|_\infty\le Me/(1-q)$.
>
> At the corresponding roots let $\delta_x,\delta_y$ bound the differences of the two partial Jacobians and let $B$ bound $\|D b\|$. Then
> $$
> \|D c-D b\|_\infty\le \frac{M}{1-q}(\delta_x+B\delta_y).
> $$
^prop-persistence

> [!proof]
> At fixed $x$, the map $T(y)=y-A^{-1}s(x,y)$ moves the centre by at most $Me$ and contracts by $q$ on the convex ball by integration along line segments. It maps the ball strictly inside itself. Iteration is Cauchy by the geometric series, which gives the error bound. Contraction forces uniqueness.
>
> The Neumann series gives $\|(D_y s)^{-1}\|\le M/(1-q)$. The implicit function theorem provides local $C^1$ continuations. The strict interior margin and continuity of the centres identify them with the selected roots on $K$. Subtract the differentiated equations to get
> $$
> D_y s(Dc-Db)=-(D_xs-D_xr)-(D_ys-D_yr)Db.
> $$
> Taking norms proves the claim. Derivatives on the boundary refer to these local continuations.

If $\|Ds-Dr\|_\infty\le h$ and $Dr$ has modulus of continuity $\omega$, both differences are bounded by $h+\omega(Me/(1-q))$. The contraction hypothesis itself follows if $M(h+\omega(a))<1$. Uniform $C^1$ convergence therefore suffices on a sufficiently small fixed regular tube.

## From one root to an entire query

Take a compact search domain $D$ over $K$ containing disjoint closed fibrewise tubes for **all** branches. Let $V_j=\{(x,y)\in D:\|y-b_j(x)\|<a_j\}$ be the corresponding fibrewise open tubes (open relative to $D$). Because each $b_j$ is continuous on $K$, the complement $D\setminus\bigcup_j V_j$ is compact, so $\|r\|$ attains a positive minimum there if the complement is nonempty and contains no root. Any perturbation satisfying $\|s-r\|_\infty<\min_{D\setminus\bigcup_j V_j}\|r\|$ on that complement excludes extra roots there. This is the step needed to infer a root count. On an unbounded domain roots may escape, as in $y(1-\varepsilon y)=0$.

For finitely many requested polarities take the most restrictive margins. For a coupled solve apply the argument to the assembled Jacobian. Two equations $u=v$ and $v=u$ have unit local target derivatives but a singular joint system. Branches may need local charts. For the real two-coordinate map corresponding to $z^2=w$, lifting $w=e^{it}$ gives $z=e^{it/2}$. The determinant of the real derivative is $4|z|^2$, yet one circuit exchanges the two roots. Compare unordered solutions and record the permutation (F72).

## A DEQ uncertainty check

For $r=z-g(z,x)$, the regular-branch derivative is $S=(I-g_z)^{-1}g_x$. If $g=Wz+Ux+b$ and $I-W$ is invertible, solving explicitly gives $z=Sx+(I-W)^{-1}b$. Centring and taking second moments gives covariance $S\Sigma_x S^\top$ exactly, even when Picard iteration diverges. For nonlinear $g$ this is a first-order estimate. A branch switch, process noise or a prior on the target changes the problem. Compare with [[DEQ as a Relation]] and F74.

## Sparse supports

For $F$ scalar polynomials each using at most $s$ coordinates, counting exponent vectors of total degree at most $d$ by adding one slack exponent gives at most $F\binom{s+d}{d}$ stored coefficients. At $N=1000,d=3,F=1000,s=5$ this is 56,000 versus 167,668,501 features for **one** dense polynomial. The figures count storage only. A fair comparison holds output count and query error fixed. Shared parameters can reduce storage further. A sparse model can still have large separators. See F71 in [[Backlog F Families]].

## Open question

Which local margins and separator bounds imply a useful lower bound on the assembled smallest singular value after rewiring? A block diagonal preconditioner $D$ gives a starting point. If $J=D+E$ and $\|D^{-1}E\|<1$, the same geometric series bounds $\|J^{-1}\|$ by $\|D^{-1}\|/(1-\|D^{-1}E\|)$. Test how conservative this sufficient check becomes on long chains and loops.
