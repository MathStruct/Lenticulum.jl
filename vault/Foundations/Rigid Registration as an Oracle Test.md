#example

> Fitting a rigid motion to ordered point pairs has a closed solution. It serves here as an oracle for what the library's
> own pose queries do, including where the points approach a line and the pose stops being unique.

> Sources: original to this vault; the exact statements are in [[Invariant Relations and Equivariant Queries]]. The
> closed solution is the SVD solve with a determinant correction (Kabsch 1976; Umeyama 1991), neither in the bibliography.
> code: `bench/rigid_registration.jl`. Backlog row F80; question [[RQ-031 Equivariance of Approximate Queries]].

## 1. Problem and oracle

Minimise $\sum_i\lVert Rx_i+t-y_i\rVert^2$ over $R\in SO(3)$, $t\in\mathbb R^3$. The oracle takes the SVD
$\sum_i(x_i-\bar x)(y_i-\bar y)^\top=USV^\top$ and returns $R=V\operatorname{diag}(1,1,\det VU^\top)U^\top$, $t=\bar y-R\bar x$.
It is used only to check the library.

Two library routes are tested, with no new factor type:

- **Nonlinear factor.** `NonlinearFactor` with $f(\omega,t)=(\exp[\omega]_\times x_i+t)_i$, iterated linearisation (Gauss–Newton
  without damping), a broad Gaussian prior on $(\omega,t)$ that also gives the start.
- **Implicit relation.** A state $(q,t,x_1,\dots,x_n,y_1,\dots,y_n)$ with the exact energy
  $\sum_i\lVert R(q)x_i+t-y_i\rVert^2/2\sigma^2+(\lVert q\rVert^2-1)^2/4\sigma^2$, $q$ a quaternion, queried by `implicit_infer`,
  `implicit_pullback` and `implicit_mixture`. A query is a choice of clamps: a free $y_j$ is a masked target that the
  relation predicts, a free $x_j$ a reverse prediction. Near a line through the origin the stabiliser is right
  multiplication of $q$ by the rotations about it, which is linear and skew, so it can be given as a generator.

## 2. Criteria, written before the first measured run (2027-01-02)

Points are standard normal in $\mathbb R^3$, $n=6$ fitted and 3 held out; rotations have a uniform axis and an angle uniform
on $(0,\pi)$; translations are standard normal; $\sigma=0.05$. 50 instances (smoke size: 5). "Objective" is the sum of
squares above. Rotation error is the angle of $R_a^\top R_b$ in radians.

| id | what | passes if |
|---|---|---|
| C1 | exact pairs, identity start, implicit route | every instance: rotation and translation error $\le10^{-7}$, objective $\le10^{-12}$, `converged` and `stable` |
| C2 | noisy pairs, identity start, implicit route against the oracle | every instance: objective gap in $[-10^{-10},10^{-8}]$, pose difference $\le10^{-6}$ |
| C3 | the same two for the nonlinear factor, started 0.5 rad from the truth | as C1 and C2; from the identity start the share that reaches them is reported |
| C4 | mirrored targets, where the uncorrected SVD has determinant $-1$ | both routes (nonlinear factor from the oracle's neighbourhood) return a proper rotation with objective gap $\le10^{-8}$ |
| C5 | forward, reverse and masked queries of the implicit relation | prediction differs from the direct transform with the oracle's pose by $\le10^{-6}$; held-out error against the truth is reported |
| C6 | independent source and target frames $a,b$, noisy pairs, both routes | fitted pose of $(aX,bY)$ against $b\,h\,a^{-1}$: rotation and translation $\le10^{-6}$ |
| C7 | exact pairs, points $s_iu+\eta w_i$ with $\eta\in\{1,10^{-1},10^{-2},10^{-3}\}$ | rotation error $\le10^{-5}$, off-line probe error $\le10^{-5}$ |
| C8 | $\eta=0$ (line through the source origin), generator given | `stable`; pose error modulo the stabiliser $\le10^{-6}$; on-line probe error $\le10^{-6}$; `implicit_pullback` accepts the on-line readout and refuses the off-line one; `implicit_mixture`'s components put the off-line probe on a circle whose radius is right to $10^{-2}$ relative |
| C9 | readout gradient of a masked target with respect to the observed $y$, regular instances only ($\eta=1$) | `implicit_pullback` against central differences of the oracle: relative error $\le10^{-5}$ |

Reported without a criterion: $\eta\in\{10^{-4},10^{-6},0\}$ without generators, and with noise; the nonlinear factor's
covariance there; the answers from the three saddle points.
