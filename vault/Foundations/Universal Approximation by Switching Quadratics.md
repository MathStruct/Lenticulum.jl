#theorem #derivation

> A product of convex factors with affine wiring stays convex. A switch between quadratics of identical curvature can approximate any continuous energy on a compact domain. The common curvature may depend on the requested accuracy.

> Sources: Nguyen et al., *Approximation of Probability Density Functions via Location-Scale Finite Mixtures in Lebesgue Spaces*, Theorem 2(a), for related density approximation. Amos, Xu and Kolter, *Input Convex Neural Networks*, Proposition 1, for a nonlinear convex branch class. The energy constructions, bounds and connection to the factor interface are derived here.
>
> Bibliography: [[Bibliography#^nguyen2020mixtures|Nguyen et al. 2020]] · [[Bibliography#^amos2017input|Amos et al. 2017]]
>
> code: `lib/Lenticulum.jl/src/switching.jl`, `lib/Mycelium.jl/src/overlay.jl`, `bench/switching_quadratics.jl` (§6–§7)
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

## 6. What a shared curvature costs

Here a hard switch has branches $q_i(z)=c_i+\frac\lambda2\|z-a_i\|^2$ with one $\lambda>0$, $f$ is continuous on a box $K$, and $\epsilon$ is the supremum of the error on $K$. A common offset is part of the $c_i$.

> [!theorem] offsets, curvature limit and number of branches
> 1. **Offsets.** For given centres and $\lambda$, the offsets $c_i^\ast=\max_K\bigl(f-\frac\lambda2\|\cdot-a_i\|^2\bigr)$, shifted together by half the remaining error, give the smallest possible $\epsilon$.
> 2. **Limit.** Put $\varphi=f-\frac\lambda2\|\cdot\|^2$ and let $\hat\varphi$ be the smallest concave function above it. Every switch of curvature $\lambda$, hard or soft, has $\epsilon\ge\frac12\max(\hat\varphi-\varphi)$. This is the infimum over hard switches: with enough branches they come arbitrarily close. Soft switches do so if the temperature may go to 0; at a fixed temperature they can stay strictly worse, see below. The infimum need not be attained. For $f(z)=\frac\lambda2z^2-z^4$ on $[-1,1]$ it is 0, but no finite minimum of affine functions equals $-z^4$.
> 3. **Count.** Let $f$ be concave on a convex $U\subset K$. Each branch serves a part of $U$ of diameter at most $4\sqrt{\epsilon/\lambda}$, so $N\ge\dfrac{|U|}{\omega_d}\Bigl(\dfrac{\lambda}{4\epsilon}\Bigr)^{d/2}$, with $\omega_d$ the volume of the unit ball.
>
> > [!proof]
> > 1. Let the switch $q$ with offsets $c_i$ have errors between $l$ and $u$. Then $q_i-l\ge f$ for every $i$, so $c_i-l\ge c_i^\ast$, and $f\le\min_i q_i^\ast\le q-l\le f+u-l$. The spread of the error is no larger than before.
> > 2. The switch minus $\frac\lambda2\|\cdot\|^2$ is concave (§4). At a convex combination $z$ of points $z_j$ it is at least the combination of its values there, hence $\varphi(z)+\epsilon\ge\sum_j w_j\varphi(z_j)-\epsilon$. For the converse, $\hat\varphi$ is an infimum of affine functions, and an affine function plus $\frac\lambda2\|z\|^2$ is a branch. On a box $\hat\varphi$ is continuous, so finite minima converge uniformly by Dini's theorem. Shift by half the gap.
> > 3. On $U$ the function $e=q_i-f$ is strongly convex with modulus $\lambda$, and $e\ge-\epsilon$ because $q_i$ is at least the switch. If the branch is the smallest one at $z$, then $e(z)\le\epsilon$. So all these $z$ lie in the ball of radius $2\sqrt{\epsilon/\lambda}$ around the point where $e$ is smallest on $\bar U$, since there $e(z)\ge\min e+\frac\lambda2\|z-z^\ast\|^2$. Its volume is $\omega_d(4\epsilon/\lambda)^{d/2}$. $\square$

^thm-shared-curvature

In Lean (`lean/Lenticulum/SharedCurvature.lean`): `best_offsets`; `error_limit_iff` on any compact convex set, `gap_soft`, `quartic_not_attained`; `cell_subset_ball`, `volume_le_branches`; `sphere_branches` for the bound below. There the limit reads: errors arbitrarily close to
$\epsilon$ are possible exactly when a concave function lies between $\varphi$ and $\varphi+2\epsilon$. The smallest concave function $\hat\varphi$ is then such a function, so this is part 2.

**At a fixed temperature the limit can be larger.** Take $\lambda=T=1$ and $f(z)=\frac12z^2-|z|$ on $[-1,1]$. Two hard branches with centres $\pm1$ are exact. For a soft switch $S$ put $M(z)=\exp(\frac12z^2-S(z))=\sum_iw_ie^{a_iz}$, $w_i>0$. By Cauchy–Schwarz
$(M(\frac12)+M(-\frac12))^2\le M(0)\,(M(1)+M(-1)+2M(0))$. An error of at most $\epsilon$ means $e^{|z|-\epsilon}\le M(z)\le e^{|z|+\epsilon}$, so $e^{4\epsilon}\ge\frac{2e}{e+1}$ and $\epsilon\ge0.0949$ for any number of branches. (From the review of V59, checked by hand, not in Lean.)

**The distance to a sphere needs $\epsilon^{-d}$ branches.** Let $f(z)=\bigl|\|z\|-1\bigr|$ on $[-\frac32,\frac32]^d$. Across the sphere $f$ has a kink of slope $\pm1$. By part 2 on a radial segment, $\epsilon\ge\frac1{4\lambda}$ for $\lambda\ge2$, and $\epsilon\ge\frac18$ below. So $\epsilon<\frac18$ forces $\lambda\ge\frac1{4\epsilon}$. Inside the ball $f$ is concave, and part 3 gives

$$
N\ \ge\ \Bigl(\frac{\lambda}{4\epsilon}\Bigr)^{d/2}\ \ge\ (4\epsilon)^{-d}.
$$

§3 needs $O(\epsilon^{-d})$ branches, so this is the right rate. The sphere has dimension $d-1$, but that does not help: the kink forces a large curvature, and because the curvature is shared, the flat parts of the energy need just as fine a net. For hard switches this points to branches with curvatures of their own (F35 in [[Backlog F Families]]).

## 7. Measured (F30)

`bench/switching_quadratics.jl`, 2026-12-24, Julia 1.12.7. Targets: the double well $(z^2-1)^2$ on $[-1.5,1.5]$, and on $[-1.5,1.5]^2$ the distance to the unit circle and to the crossing of the two axes, $\min(|x|,|y|)$. $\lambda$, starts and offset are chosen on training points. The errors in the tables are the largest **seen** on fresh points, so the uniform error can be larger. Where a uniform bound is needed, for the fibres and the count, the script computes one: it uses the concavity of §4 and the Lipschitz constant 1 of the distances between the points of a grid of spacing 0.005.

**The limit for any number of branches** (part 2). The first value is a lower bound from chords. The second is the error seen of a switch with a dense grid of centres; it is not an upper bound:

| $\lambda$ | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| double well | 0.481 | 0.331 | 0.145 | 0.012–0.013 | 0 |
| circle | 0.125–0.157 | 0.062–0.100 | 0.031–0.060 | 0.016–0.042 | 0.007–0.026 |
| crossing | 0.125–0.167 | 0.062–0.108 | 0.031–0.037 | 0.016–0.045 | 0.007–0.036 |

**A finite number of branches:**

| target | $N$ | net, best offsets | fitted from the net | fitted from three random starts | soft, $T=0.25$ |
|---|---|---|---|---|---|
| double well | 2 | 0.339 | 0.339 | 0.347–0.368 | 0.731 |
| | 4 | 0.582 | 0.156 | 0.156–0.157 | 0.614 |
| | 8 | 0.189 | 0.152 | 0.121–0.153 | 0.438 |
| | 32 | 0.043 | 0.014 | 0.015–0.017 | 0.114 |
| circle | 16 | 0.345 | 0.166 | 0.175–0.188 | 0.467 |
| | 64 | 0.184 | 0.105 | 0.106–0.118 | 0.240 |
| | 144 | 0.152 | 0.070 | 0.079–0.082 | 0.154 |
| crossing | 16 | 0.453 | 0.164 | 0.164–0.253 | 0.469 |
| | 64 | 0.227 | 0.091 | 0.097–0.117 | 0.222 |
| | 144 | 0.157 | 0.078 | 0.073–0.092 | 0.138 |

- **A product stays far off.** The best convex energy has error 0.5, 0.5 and 0.375 on the three targets, whatever the number of factors. A single quadratic has 0.52 to 0.64.
- **Fitting the centres saves branches.** On the circle and the crossing 16 fitted centres do better than a net of 64, and 64 better than a net of 144. How large the saving is at other sizes was not measured.
- **Fits do get stuck.** For the double well with 2 and 4 branches an exhaustive search over centres (for 4 branches over symmetric ones) gives 0.334 and 0.149 on the same fresh points; the fits come within 0.01 of it, but some random starts do not. With 8 branches one random start finds 0.121, the net only 0.152, no better than with 4.
- **On the circle the count bound asks for 24 branches** at the curvature of the fit with 144, whose uniform error is at most 0.087. So a factor of six is open between the bound and the fit.
- **Annealing costs little.** With $T\log N$ equal to the error of the hard switch, the soft one is between 0.035 better and 0.025 worse. Quadrature at the fixed temperature 0.25, on a regular net with weights read off the target, needs several times as many branches.
- **Thresholded fibres.** The set where the switch is at most $\epsilon$ misses no answer if $\epsilon$ bounds the uniform error, as §5 says. The largest error seen is not enough for that. With the computed bound nothing is missed, but the set is wide. With $N=144$ on the circle its worst point is a median 0.16 and at most 0.51 from a true answer, and 24 clamps outside the circle get an answer. On the crossing the fibre fills the whole segment near the crossing point (distance 1.5): there a small error of the energy does not bound the error of the fibre. At $\epsilon/4$ the set is empty for 224 of 242 clamps on the crossing, and for 13 of 162 on the circle.
- **A curvature cap.** For $16z^2$ on $[-1.5,1.5]$ with $\lambda=16$ the bound of §4 is 9; the errors with 4 to 1024 branches fall from 22.5 to 9.05. With $\lambda=40$ they fall to 0.

**Not covered.** Dimensions above two, branches with curvatures of their own, offsets fitted at a fixed temperature, and energies learned from samples instead of values.
