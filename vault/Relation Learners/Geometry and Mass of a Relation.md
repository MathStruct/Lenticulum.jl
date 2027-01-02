#derivation #theorem

> A learned relation has a geometry (where the residual is zero), a transverse precision (how fast the energy grows away from it) and a mass along it. The three are different data, and the first does not
> determine the last. This note says which changes of the residual and of the energy leave each of them alone, gives the volume correction that turns an energy into a density along the relation, and shows
> where it fails.

> Sources: original to this repository; Laplace's method, the area and the coarea formula are standard. Asked for in V130; F62 ([[Backlog F Families]]) builds on it. It continues §2, O1 and O2 of
> [[RQ-009 Calibrated Samples from an Energy in Every Polarity]].
>
> In Lean: `lean/Lenticulum/GeometryMass.lean` (regular roots, gauges), `lean/Lenticulum/GeometryMassFibres.lean` (positive dimension, linear coarea formula), `lean/Lenticulum/GeometryMassSingular.lean`
> (singular roots, crossings). Numbers: `bench/geometry_mass.jl`. 2026-12-31; reviewed by Codex on the same day (the statements and this note, not the proofs), and corrected on 2027-01-02: hypotheses that the
> Lean statements have were missing here.

Every claim has one of four marks. **Lean**: proved, under the assumptions named here. **By hand**: argued here, with a numerical check where one is named. **Measured**: read off a run of the script.
**Expectation**: neither.

## 1. Setting: three objects

Let $r:\mathbb R^n\to\mathbb R^m$, $m\le n$, be the residual, $\Lambda(x)\succ0$ a precision, $U$ an energy, $\sigma>0$ a width, and

$$
E_\sigma(x)=\frac{1}{2\sigma^2}\,r(x)^\top\Lambda(x)\,r(x)+U(x),\qquad p_\sigma\propto e^{-E_\sigma},\qquad f=e^{-U}.
$$

- The **zero set** is $M=\{r=0\}$. A point of $M$ is *regular* if $Dr$ has rank $m$ there.
- The **ridge** is where $E_\sigma$ is stationary and minimal in the directions across the relation. It depends on $\sigma$, on $U$ and on the coordinates.
- The **support** of $p_\sigma$ is the whole space for every finite energy. Only the limit $\sigma\to0$ lives on $M$, and its support is the part of $M$ that gets mass. A rare branch belongs to $M$ no
  matter how little mass it has.

The **coarea factor** is $J=\sqrt{\det(Dr\,Dr^\top)}$. It is $|\det Dr|$ for $m=n$ and $|\nabla r|$ for $m=1$. *Mass* below means $\sigma^{-m}\int e^{-E_\sigma}$ over a region.

## 2. The volume correction at regular points

**As many equations as unknowns** (a query whose answers are isolated). Let $K$ be compact, $r$ and $f$ continuous on $K$, and the zeros of $r$ in $K$ finitely many interior points $c$ with
$\det Dr(c)\ne0$. Then, for $\Lambda=1$,

$$
\sigma^{-n}\int_K e^{-\|r\|^2/2\sigma^2}f\,dx\;\longrightarrow\;(2\pi)^{n/2}\sum_c\frac{f(c)}{|\det Dr(c)|}
$$

(**Lean**: `tendsto_mass`; `tendsto_share` for the share of a branch). For $x^3-x$ the shares are $\tfrac14,\tfrac12,\tfrac14$; the assumptions are checked in `cubic_regular`, and the middle share is
`cubic_share`.

**Fewer equations.** Split $x=(u,v)$ with $v\in\mathbb R^m$ and let the relation be a graph $v=c(u)$ there. The mass tends to

$$
(2\pi)^{m/2}\int\frac{f(u,c(u))}{|\det\partial_v r(u,c(u))|}\,du
$$

(**Lean**: `tendsto_tube`, stated as an integral over $u$ of one over $v$). The region, $r$ and $f$ are measurable, and for almost every $u$:

- the region contains a neighbourhood of $c(u)$ in the fibre over $u$. For $r=v$ on $[0,1]^2$ the relation is on the edge, and it gets half of the value above;
- $r(u,\cdot)$ is differentiable at $c(u)$ with $\det\partial_vr\ne0$, and $f(u,\cdot)$ is continuous there;
- $\|r(u,v)\|\ge\kappa(u)\|v-c(u)\|$ on the region with $\kappa(u)>0$, and $|f(u,v)|\le C(u)$ there, with $C/\kappa^m$ integrable over $u$.

This is the form that a polarity uses: at a fixed $u$ the integrand gives the shares of the branches.

**In terms of the volume of the relation.** With $D=Dc$,

$$
J^2=\det(\partial_v r)^2\,\det(1+D^\top D)
$$

(**Lean**: `coarea_eq_chart`), and $\sqrt{\det(1+D^\top D)}\,du$ is the volume element $d\mathcal H^{n-m}$ of a graph (standard area formula, not in the Lean files). So (**by hand**) the mass per volume of the relation tends to
$(2\pi)^{m/2}f/J$. The constant is the same everywhere, and from here on $\rho$ is the density without it. With a precision that is continuous at $M$

$$
\rho=\frac{e^{-U}}{J\sqrt{\det\Lambda}}=\frac{e^{-U}}{\sqrt{\det H_N}},\qquad H_N=Dr^\top\Lambda\,Dr\ \text{ on the normal space.}
$$

A compact regular $M$ is covered by finitely many such charts; far from $M$ the mass vanishes if $f$ is integrable and the **weighted** residual $r^\top\Lambda r$ is bounded below there
by a positive number (**Lean** for $m=n$, `tendsto_away`, applied to $\Lambda^{1/2}r$). A bound for $\|r\|$ together with a positive lower bound of $\Lambda$ is one way to get this, not the only one. A bound for $\|r\|$ alone is not enough. For $r=x$, $\Lambda=e^{-2x^2}$ and $f=1/(1+x^2)$ the mass
beyond $x=1/\sigma$ does not vanish: it stays above $e^{-1/2}\arctan(\sigma)/\sigma$ for small $\sigma$, and this tends to $e^{-1/2}$. On a compact region with continuous $r$ and $\Lambda\succ0$ the bound is automatic.

**Measured**: on an ellipse with $U\ne$ const the shares of four sectors agree
with $f/J$ to a TV of $1.0\cdot10^{-4}$, $2.5\cdot10^{-5}$ and $6\cdot10^{-6}$ at $\sigma=0.08,0.04,0.02$. For two equations in three unknowns the total mass is within $0.05\,\%$ at $\sigma=0.06$.

**Linear residuals**, exactly and at every width: for a surjective $A$ with any linear right inverse $s$

$$
\int F(x)\,dx=\frac{1}{\sqrt{\det AA^\top}}\int_{\mathbb R^m}\int_{\ker A}F(sw+k)\,dk\,dw
$$

(**Lean**: `linear_coarea`).

## 3. What changes what

The last column but one is about the limit of §2, so the assumptions of §2 have to hold before and after the change. In particular $L$, $\varphi$, $\Lambda$, $\Lambda'$ and $h$ are **continuous at $M$**, and $\psi$ is injective and differentiable.

| change | zero set | ridge | mass along the relation (limit) | evidence |
|---|---|---|---|---|
| $r\mapsto L(x)\,r$ with $\Lambda\mapsto L^{-\top}\Lambda L^{-1}$ | same | same | same, at every width | Lean, `energy_gauge` |
| $r\mapsto L(x)\,r$, $L$ continuous, $\Lambda$ kept | same | stationary points on $M$ stay so (§4) | divided by $\lvert\det L(x)\rvert$ | Lean for $m=n$, `Regular.gauge`, `tendsto_mass_gauge`; $m<n$ by hand |
| $r\mapsto\varphi(x)\,r$, $\varphi>0$ continuous | same | as above | divided by $\varphi^m$ | the case $L=\varphi\cdot1$ |
| $r\mapsto g(r)$, $g$ a diffeomorphism with $g(0)=0$ | same | as above | same up to a constant | by hand: $L=Dg(0)$ on $M$ |
| $\Lambda\mapsto\Lambda'$ | same | as above | multiplied by $\sqrt{\det\Lambda/\det\Lambda'}$ | the second row, by `energy_precision` |
| $U\mapsto U+h$ | same | moves if $h$ has a slope across $M$ (§4) | multiplied by $e^{-h}$ | Lean for $m=n$, as $f$ is any continuous function in §2 |
| coordinates $x=\psi(y)$, density with $\lvert\det\psi'\rvert$ | mapped | **can move** (§4) | same, at every width | Lean for $m=n$, `mass_reparam` |
| coordinates $x=\psi(y)$, density without it | mapped | a mode is mapped; a ridge in general not, since "across" changes | multiplied by $1/\lvert\det\psi'\rvert$ | by hand; [[Energies on Embeddings]] |

$L(x)$ is invertible at every point; a factor that vanishes on $M$ is another matter (§5). Without continuity the second row is false: for $r=x$, $f=1$, $L(0)=2$ and $L=1$ elsewhere the mass does not change, since one point has no volume, and
the table would halve it. The weights in the table are not normalised: a factor with the same $|\det L|$ at all branches multiplies every weight by the same number, which can be 1, and changes no share.

- **Scaling and precision are one freedom, not two.** $\Lambda=L^\top L$ is the residual $Lr$ (**Lean**: `energy_precision`). Only $H_N$ is meaningful.
- **When the shares survive.** The factor $L$ leaves the shares of the branches alone exactly if $|\det L|$ is the same at all of them (**Lean**: `shares_eq_iff`, for positive weights).
- **The relation says nothing about the mass.** In one dimension any positive shares of the roots come from a smooth positive factor $\varphi$ of the residual (**Lean**: `exists_factor`).
- **Nothing more is hidden.** Two smooth residuals with the same regular zero set differ near it by an invertible factor $L(x)$ (Hadamard's lemma, **by hand**). So, up to the exact gauge of the first row, the family
  $(p_\sigma)_\sigma$ near $M$ is described to leading order by three independent data: $M$, the normal precision $H_N$, and $\rho$ up to a constant. The covariance across $M$ over $\sigma^2$ gives $H_N^{-1}$, the mass gives $\rho$, and
  $U=-\log\rho-\tfrac12\log\det H_N$ on $M$ follows.
- **One width is not enough** to split an energy: $U$ and $U+a\,r^\top\Lambda r$ on one side, and a changed $\Lambda$ on the other, give the same $E_\sigma$ at that $\sigma$.

**Measured** (ellipse, $\sigma=0.02$): with a factor $\varphi=e^{\tanh(x+y)}$ the shares agree with $f/(\varphi J)$ to $1.1\cdot10^{-4}$, and miss $f/J$ by $0.207$. For the curve in space with $m=2$ they follow $1/(\varphi^2J)$ to
$3\cdot10^{-4}$ and miss $1/(\varphi J)$ by $0.119$ ($\sigma=0.06$). In other coordinates they are unchanged with the determinant and off by $0.042$ without it.

## 4. The ridge is not the zero set

- **On $M$ the slope of $E_\sigma$ is that of $U$**, for all differentiable $r$, $\Lambda$ and $U$ and every $\sigma$ (**Lean**: `hasFDerivAt_energy`). So a point of $M$ stays stationary across $M$ exactly if $U$ has no slope there in the normal directions
  (**Lean**: `stationary_across_iff`).
- **Otherwise the ridge moves** by $-\sigma^2H_N^{-1}\nabla_NU$ to leading order. For one equation of slope one and a linear $U$ this is exact (**Lean**: `ridge_shift`); in general it is **by hand**. **Measured** at two points of the
  ellipse: the ratio to the formula goes from $0.9988$ and $1.0034$ at $\sigma=0.08$ to $0.9999$ and $1.0002$ at $\sigma=0.02$.
- **A mode is not invariant under coordinates.** At the image of a mode of $p$ the density $p(\psi(y))\psi'(y)$ has the slope $p(\psi(y))\,\psi''(y)$ (**Lean**: `mode_moves`), so it
  stops being a mode where $\psi''\ne0$, if $p$ is differentiable and positive there. At a kink it can stay one: $p=e^{-|x|}$ with $\psi(y)=y+\tfrac14\log\cosh y$. A linear change such as $\psi(y)=2y$ keeps it. The zero set and the mass in §3 do not have this problem.

The volume correction of §6 is itself such a $U$: $-\log J$ usually has a slope across $M$, so the corrected energy has its ridge $O(\sigma^2)$ away from the zero set. The zero set of $r$ is still the exact one, so a report of
geometry should use $r$ and not the ridge.

## 5. Where it fails

1. **A singular root takes everything.** If $m=n$, $\det Dr(c)=0$, $f$ is continuous at $c$ with $f(c)>0$, and $f\ge0$ is bounded near $c$, the scaled mass near $c$ is unbounded as $\sigma\to0$, so every group of regular roots loses its
   share (**Lean**: `tendsto_singular_root`, `share_to_singular`). Continuity is needed: for $r=x^2$ with $f(0)=1$ and $f=x^2$ elsewhere the mass tends to zero.
   A residual $r^2$ or $r^3$ in place of $r$ has the same zero set and is singular on all of it.
2. **A fold of a regular relation.** The circle is regular at $(1,0)$, but on the clamp $x=1$ the residual in $y$ is $y^2$ (**Lean**: `circle_fold`). A correction by $|\det\partial_{x_F}r|$ belongs to one polarity and fails at the folds of that
   polarity. $J$ does not.
3. **A crossing.** For $r=xy$ in the square $[-1,1]^2$, $J=\sqrt{x^2+y^2}$ vanishes at the origin and $\int 1/J$ over the two lines diverges. The mass grows at least like $e^{-1/2}\log(1/\sigma)$, stays below
   $4\sqrt{2\pi}/\varepsilon$ on the points with $|x|\ge\varepsilon$ or $|y|\ge\varepsilon$, and the share of these goes to zero (**Lean**: `crossMass_ge`, `crossMass_away_le`, `cross_share_tendsto`). So the law tends to a point mass at the crossing while the
   zero set is both lines. The convergence is only logarithmic: the growth is $2\sqrt{2\pi}\log(1/\sigma)$ (**by hand**; the factor was **measured** as $1.00000$ per power of ten from $\sigma=10^{-1}$ to $10^{-5}$), so an experiment at one width
   sees a crossing that is too heavy and no point mass.
4. **An isolated point with the mass of a curve.** One equation $x^2+y^2=0$ in the plane has a single solution, of length zero. Its scaled mass is the same positive number at every width (**Lean**: `isolated_point`). For $f=1$ on the whole space the mass of a residual that is
   homogeneous of degree $d$ is $\sigma^{n/d-m}$ times that at $\sigma=1$ (**Lean**: `integral_homogeneous`, with $\sigma=t^d$; it says nothing if the integral is infinite, as for $xy$).

## 6. The factor $J$ in the energy

For a wanted density $q=e^{-U}$ per volume of the relation take

$$
E_\sigma(x)=\frac{1}{2\sigma^2}\|r(x)\|^2-\log J(x)+U(x).
$$

- At regular roots the weights are $q(c)$ (**Lean**: `tendsto_corrected`, $m=n$); for $m<n$ this is §2 with $f=qJ$ (**by hand**; **measured** on the ellipse, TV $1.3\cdot10^{-5}$ at $\sigma=0.02$). A continuously
  differentiable factor $\varphi>0$ of the residual no longer changes the limit. Away from $M$ the bound of §2 is still needed.
- **At any width, and also without regularity**, the coarea formula gives the mass as (**by hand**, for a continuously differentiable $r$)

$$
\sigma^{-m}\int e^{-\|r\|^2/2\sigma^2}\,q\,J\,dx=\sigma^{-m}\int e^{-\|v\|^2/2\sigma^2}\,\Big(\int_{r=v}q\,d\mathcal H^{n-m}\Big)\,dv .
$$

  So the limit is right exactly when the Gaussian averages of the inner integral over the levels $v$ tend to its value at $v=0$. If the inner integral is bounded, continuity at $v=0$ is enough.
- **This repairs the crossing.** The mass of the corrected energy for $xy$ in the square tends to $\sqrt{2\pi}\cdot4$, and $4$ is the length of the two lines (**Lean**: `crossMass_corrected`). It converges slowly: the hyperbola $xy=v$ is shorter than the two lines by
  something of the order $\sqrt{|v|}$. **Measured** with a density along the lines: the mass falls short by $17\,\%$, $12\,\%$ and $9\,\%$ at $\sigma=0.08,0.04,0.02$.
- It also gives the isolated point no mass, since the circles $r=v$ shrink. A root that is only touched, as in $x^2=0$, has two solutions on one side and none on the other and gets the average.
- For a polarity with $|F|=m$ the shares of the branches on a regular slice are $q\,J/|\det\partial_{x_F}r|$ (**by hand**, §2 on the slice). This is the ratio of the volume of the relation to that of the clamped coordinates, and it depends on the geometry only, not on the factor $L$.

**For F62.** Two assumptions have to be built in, since nothing in a fit enforces them: the weighted residual $r^\top\Lambda r$ is bounded below away from the relation, or mass can leak away from $M$ (§2; a positive lower bound of a learned precision, with one of $\|r\|$, is one way to get it), and the
factors of the residual and the precision are continuous (§3). Geometry: judge $r$ by its zeros, on every branch and without weights. Mass: judge $\rho$, or $q$ if $\log J$ is in the energy; an energy without it learns $U=-\log q-\log J$, whose shape depends on the arbitrary scale of the residual. It is an **expectation**, not tested, that training is easier
in the form of this section, since $U$ then does not have to follow $J$. $J$ needs the derivative of the residual in the forward pass.

[[Residual Measures and Branch Weights]] treats the same weights for a residual with a declared base measure, with a two-root example.

## 7. What is not covered

- Not in Lean: the area formula, the coarea formula for a nonlinear residual, the statements in terms of $\mathcal H^{n-m}$, Hadamard's lemma, and the leading order of the ridge shift.
- The limits have no rate. The rates above are measured on one or two examples each.
- For singular sets only the crossing $xy=0$ in the plane is proved. That the criterion of §6 holds at other singular sets, or at crossings that a network learns, is not claimed.
- $\sigma$ is one number. A width that varies along the relation is a $\Lambda(x)$, and widths that go to zero at different rates in different directions are not treated.

Related: [[Energies on Embeddings]], [[RQ-009 Calibrated Samples from an Energy in Every Polarity]], [[Implicit Diffusion Learners]], [[Training Energy-Based Models]], [[Formal Verification in Lean]], [[LP-127 Production readiness and compositional learning]]
