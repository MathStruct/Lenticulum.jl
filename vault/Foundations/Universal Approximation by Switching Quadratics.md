#theorem #derivation

> A product of convex factors with affine wiring stays convex. A switch between quadratics of identical curvature can approximate any continuous energy on a compact domain. The common curvature may depend on the requested accuracy.

> Sources: Nguyen et al., *Approximation of Probability Density Functions via Location-Scale Finite Mixtures in Lebesgue Spaces*, Theorem 2(a), for related density approximation. Amos, Xu and Kolter, *Input Convex Neural Networks*, Proposition 1, for a nonlinear convex branch class. The energy constructions, bounds and connection to the factor interface are derived here.
>
> Bibliography: [[Bibliography#^nguyen2020mixtures|Nguyen et al. 2020]] · [[Bibliography#^amos2017input|Amos et al. 2017]]
>
> code: `lib/Lenticulum.jl/src/switching.jl`, `lib/Mycelium.jl/src/overlay.jl`, `bench/switching_quadratics.jl` (§6–§7), `bench/switching_curvatures.jl` (§8), `bench/adaptive_switching.jl` (§9)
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

§3 needs $O(\epsilon^{-d})$ branches, so this is the right rate. The sphere has dimension $d-1$, but that does not help: the kink forces a large curvature, and because the curvature is shared, the flat parts of the energy need just as fine a net. Hard switches whose branches have curvatures of their own need fewer (§8).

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

**Not covered.** Dimensions above two, offsets fitted at a fixed temperature, and energies learned from samples instead of values.

## 8. Curvatures of their own (F35)

Let $f(z)=\bigl|\|z\|-1\bigr|$ on the disk of radius $\frac32$ in the plane, and consider hard switches with branches $q_i(z)=c_i+\frac12(z-a_i)^\top H_i(z-a_i)$. How many branches does a uniform error $\epsilon$ need?

> [!theorem] three rates for the circle
> As $\epsilon\to0$ the least number of branches is of the exact order
> 1. $\epsilon^{-2}$ if all branches share one $H=\lambda I$ (§3, §6);
> 2. $\epsilon^{-1}\log\frac1\epsilon$ if each has its own $H_i=\lambda_iI$. For $\epsilon<\frac1{12}$ at least $\frac1{12\epsilon}\log\frac1{12\epsilon}$;
> 3. $\epsilon^{-1}$ if each has its own symmetric matrix $H_i$. For $\epsilon\le\frac1{100}$ at least $\frac1{60\epsilon}$.
>
> > [!proof]
> > Let $q$ be a switch of error $\epsilon$. Every branch has $q_i\ge f-\epsilon$. It *serves* the points $p$ where it is the smallest, and there $q_i(p)\le f(p)+\epsilon$. Write $s=1-\|p\|$ for a point inside the circle.
> >
> > **Radial curvature.** Let $h$ be the curvature of $q_i$ along the radius through $p$. For $t$ with both points in the disk, $ht^2=q_i(p+tu)+q_i(p-tu)-2q_i(p)$, $u=p/\|p\|$. If $s\le t$, $t\le\|p\|$ and $\|p\|+t\le\frac32$, the right side is at least $(t-s)+(s+t)-2s-4\epsilon=2t-2s-4\epsilon$. For $4\epsilon\le s\le\frac13$ and $t=2s$ this gives $h\ge\frac1{4s}$.
> >
> > **Lower bound, isotropic.** On the unit disk $f$ is concave, so $q_i-f$ is strongly convex with modulus $\lambda_i$, and the points served there lie in a ball of area $4\pi\epsilon/\lambda_i$ (§6, part 3). Let $s_i$ be the infimum of $s$ over the served points with $4\epsilon\le s\le\frac13$. Then $\lambda_i\ge\frac1{4s_i}$, and the integral of $\frac1s$ over these points is at most $\frac1{s_i}\cdot16\pi\epsilon s_i=16\pi\epsilon$. Over the whole ring it is $\int_{4\epsilon}^{1/3}2\pi\frac{1-s}s\,ds\ge\frac{4\pi}3\log\frac1{12\epsilon}$. Divide.
> >
> > **Lower bound, full.** Let $s\le\frac1{40}$ and $\epsilon\le\frac1{100}$. With $t=0.15$ the radial curvature is at least $(0.3-0.05-0.04)/0.15^2>8$. For any unit vector $v$ choose $t>0$ such that the farther one of $p\pm tv$ has norm $\frac32$. Then $t^2\le\frac94-\|p\|^2<1.3$, and since $f\ge0$ at the other point, $v^\top H_iv\ge(\frac12-0.05-0.04)/1.3>0.315$. So $\det H_i\ge8\cdot0.315=2.52$. Since $q_i-f-\frac12z^\top H_iz$ is convex on the unit disk, the points served there lie in an ellipse of area $4\pi\epsilon/\sqrt{\det H_i}<2.52\,\pi\epsilon$. The ring $s\le\frac1{40}$ has area $0.049\,\pi$.
> >
> > **Branches from above.** Let $a$ be a radius, $s=|a-1|>0$, and $(x,y)$ the coordinates around the point at radius $a$, $x$ along the radius. Take the branch with the value and the slope of $f$ there: $s\pm x+\frac12(nx^2+ty^2)$, with $+$ outside. It is at least $f$ on the whole plane for $n=t=\frac1s$ (outside $\max(\frac1s,\frac1a)$), and also for $n=\frac1s+\frac1a$, $t=\frac1a$. For the sign of $f$ on the side of the point use $\|z\|\ge a+x$ inside and $\|z\|\le a+x+\frac{x^2+y^2}{2a}$ outside. For the other sign the difference is at least $\frac{(2s-\rho)^2}{2s}$, with $\rho=\sqrt{x^2+y^2}$ for the isotropic branch and $\rho=|x|$ for the full one.
> >
> > **Upper bounds.** At radius $r\le1$ and angle $\theta$ from the point $a<1$, the isotropic branch exceeds $f$ by at most $\frac{(r-a)^2+2\theta^2}{2s}$, which is at most $2\epsilon$ for $|r-a|\le\sqrt{2\epsilon s}$, $|\theta|\le\sqrt{\epsilon s}$. So a ring at distance $s$ needs at most $5/\sqrt{\epsilon s}$ branches. Start with $s_0=\epsilon$ and take $s_{j+1}=s_j+\sqrt{2\epsilon s_j}$, up to the first $s_j\ge1$, which is replaced by 1. Then $\sum_j\frac5{\sqrt{\epsilon s_j}}=\frac5{\sqrt2\,\epsilon}\sum_j\frac{s_{j+1}-s_j}{s_j}=O\bigl(\frac1\epsilon\log\frac1\epsilon\bigr)$. The rings outside go up to $s=\frac12$ in the same way, with other constants. With full matrices use the isotropic branches for $a<\frac3{10}$, where $s>\frac7{10}$, so $O(\frac1\epsilon)$ suffice. Elsewhere the curvature across the radius is $\frac1a$, so an angle of order $\sqrt\epsilon$ is served over a radial width of order $\sqrt{\epsilon s}$. That is $O(\epsilon^{-1/2})$ branches per ring and $O(\epsilon^{-1/2})$ rings, since $\int_0^1\frac{ds}{\sqrt{\epsilon s}}=\frac2{\sqrt\epsilon}$. Subtract $\epsilon$ from the switch. $\square$

^thm-own-curvatures

So the answer to the question of F35 is yes, up to a logarithm for one number per branch and exactly for a matrix per branch. The logarithm comes from the flat part: at the distance $s$ from the circle a round branch is $\sqrt{\epsilon s}$ wide in both directions, although the energy bends across the radius only.

**Not proved.** The same count in dimension $d\ge3$ suggests $\epsilon^{-(d-1)}$ for isotropic branches and $\epsilon^{-d/2}$ for full ones, against $\epsilon^{-d}$ for a shared curvature. This is an expectation.

**Measured.** `bench/switching_curvatures.jl`, 2026-12-25, Julia 1.12.7. Explicit switches from rings of branches as in the proof, with widths chosen greedily, so the numbers are upper bounds. In brackets the lower bounds of the theorem and of §6:

| $\epsilon$ | shared | one curvature each | full matrices |
|---|---|---|---|
| 0.05 | 113 (25) | 73 (1) | 40 (1) |
| 0.01 | 2863 (625) | 603 (18) | 231 (2) |
| 0.005 | 11259 (2500) | 1424 (47) | 463 (4) |
| 0.001 | – (62500) | 9952 (369) | 2315 (17) |

- **The rates show.** $N\epsilon^2$ stays at 0.28 to 0.31, $N\epsilon/\log\frac1\epsilon$ at 1.22 to 1.44, and $N\epsilon$ at 2.0 to 2.3. The lower bounds have the right order, but their constants are weak.
- **Every switch was checked** on 100 000 random points of the disk: it is within $\epsilon$ of $f$, up to 1 %.
- **Fits gain too.** Largest error seen on 10 000 fresh points of the square, with the best of 16 starts on the training points. In brackets the range over the three random starts:

| $N$ | shared | one curvature each | full matrices |
|---|---|---|---|
| 16 | 0.262 (0.262–0.559) | 0.154 (0.213–0.294) | 0.153 (0.157–0.217) |
| 64 | 0.100 (0.097–0.121) | 0.077 (0.077–0.086) | 0.047 (0.047–0.078) |
| 144 | 0.062 (0.069–0.076) | 0.046 (0.051–0.052) | 0.041 (0.041–0.048) |

The three kinds have 3, 4 and 6 numbers per branch. The shared column cannot be compared with the table of §7, since the starts differ and the curvature is trained here.

The explicit switches above are built for the disk of radius $\frac32$, not for the square: near a corner their error is larger. So the same fits were run on the disk (2026-12-26):

| $N$ | shared | one curvature each | full matrices |
|---|---|---|---|
| 16 | 0.146 (0.190–0.338) | 0.170 (0.214–0.253) | 0.084 (0.145–0.186) |
| 64 | 0.089 (0.103–0.137) | 0.092 (0.084–0.108) | 0.064 (0.047–0.095) |
| 144 | 0.077 (0.077–0.091) | 0.054 (0.054–0.094) | 0.058 (0.048–0.065) |

- **On the disk the fit, not the family, sets the limit.** With 144 branches the selected fits have the errors 0.077, 0.054 and 0.058, and the best of the random starts with full matrices has 0.048. The construction reaches 0.05 with 113 branches (shared), 73 (one each) and 40 (full matrices),
  and 0.02 with 107 full matrices. The error of a fit is the largest on the sample points, so its true error is at least that.
- For the square itself no explicit switch was built, so nothing is said there.
- The fits on the disk are not better than those on the square with 144 branches, although the domain is smaller. Both depend on the starts.

**Not covered.** Soft switches, dimensions above two, other targets, better fits, and a computed bound on the uniform error of the fits.

## 9. Composed again and again, under a budget (F63)

Composing $T$ links with two quadratics each gives $2^T$ quadratics. Which rule keeps the answers if only $K$ of them may stay after each step? Here the switch is soft and the inner state is integrated out, so the quadratics are the components of a Gaussian mixture.

**Result: no rule met the criterion, so the library was not changed.** Reductions chosen by the bound of [[Errors of Approximate Elimination]] §3 lose far more answers than merging by Runnalls' cost, which `reduce_mixture` already does.

**Setting.** `bench/adaptive_switching.jl`, 2027-01-02, Julia 1.13.4, 200 cases per family, scalar states, seeds 63000 and 263000 (the argument of the script). Four families: one link composed with itself 12 times (*free*), the same with an observation after every third link (*observed*), a rare branch of 1–5 % that the only observation, after the last link, speaks for (*late*), and a binary tree with 8 leaves (*tree*).
Most laws after 12 links have a single mode. So cases were drawn until the exact law, by enumeration, had a minority answer; the numbers hold for such cases only. This and a larger spread of the offsets were decided from the exact laws; until then the rules had run at full depth only to be timed, on 4 cases per family.

- An **answer** is a mode of the exact law of the last state, with its basin and a mass of at least 0.001. It is a *minority* answer up to 0.2.
- It is **lost** if the reduced law gives its basin less than half of its mass, and **blurred** if it has the mass but no mode there.
- A loss is **unseen** if the run reports less than the mass that went missing. The report is the sum over the steps of the change $\delta_t$ on events, relative to the mass of the message; for pruning that is the dropped mass.

**Rules.** *Prune* drops the lightest component. *Merge* takes the pair with the least Runnalls cost. *Change* takes the merge or the drop with the smallest $\delta$. *Nearest* merges the pair with the smallest $\delta$ relative to the lighter weight.
The adaptive rules (+) use one threshold for the whole run and keep at most as many components in total as the fixed rules really keep in the same graph, so some messages are split finer and others less. *Bound+* applies it to $B_t\delta_t$ with the cheap $B_t$ of [[Errors of Approximate Elimination]] §5. *Ahead+* weights the change with the likelihood of the later evidence. It is tabulated by an enumeration on a grid, exact up to interpolation inside the grid and wrong outside it. This rule is there for comparison only.

Sums over the four families and $K=2,4,8$, for two seeds. Each rule had 5619 and 5529 chances to lose an answer (*ahead+*, without the tree: 4347 and 4239). "Median error" counts the 12 cells of a family and a $K$ in which the median total variation is at most 1.1 times that of *merge*.

| rule | lost | blurred | unseen | median error |
|---|---|---|---|---|
| prune | 1255, 1148 | 4, 19 | 163, 179 | 0, 0 |
| merge | 133, 120 | 858, 833 | 4, 1 | – |
| change | 804, 779 | 51, 56 | 28, 40 | 9, 9 |
| nearest | 150, 158 | 1578, 1507 | 1, 1 | 1, 1 |
| merge+ | 174, 172 | 790, 777 | 0, 0 | 10, 9 |
| nearest+ | 158, 163 | 1381, 1330 | 0, 0 | 2, 2 |
| bound+ | 894, 891 | 126, 117 | 50, 61 | 9, 9 |
| ahead+ (9 cells) | 831, 832 | 109, 97 | 1, 1 | 7, 7 |

The criterion, written before the runs: in every cell no more answers lost than *merge* and a median error of at most 1.1 times its, fewer lost in half of the cells where *merge* loses any, and no unseen loss.

- **A small error is not a guard of minorities.** Dropping an answer of mass $m$ changes events by $m$ only. Merging it with a distant one changes them by more: 5.2 times $m$ for unit variances, distance 10 and $m=0.1$. So a rule that minimises the change drops light answers when the budget is short. *Ahead+* shows that knowing the later evidence does not cure this: it has small errors and loses as many.
- **Merging keeps the mass and blurs the answer.** With *free* and $K=2$ *merge* loses 27 of 607 answers, but 304 more have no mode of their own, and the median curvature of the energy at the modes that are not lost is 0.024 of the exact one. The criterion counts only lost mass, so it favours broad Gaussians. Counted together, lost and blurred, pruning is no worse in that cell (250 against 331).
- **The dropped mass does not show the losses.** With *late* and $K=2$ pruning loses 112 answers and reports less than the missing mass for 80 of them: the branch was light when it was dropped, and the evidence came later. The bound of V128 missed no loss, as the theorem says. But for pruning its median is above 1 in all 12 cells, and for *merge* in 7, where it says nothing.
- **Evidence kept.** The ratio $\hat Z/Z$ of pruning is 0.026 in the median for *free* and $K=2$, and below 0.0045 in a tenth of the cases. With merging and no later evidence it is 1 and says nothing about the blurring.
- **Spending the budget unevenly often lowers the error.** *Merge+* has a smaller median error than *merge* in 8 and 7 of 12 cells for the two seeds, for *observed* and $K=8$ 0.00054 against 0.0022. For *free* there is no gain with both seeds. It loses more answers in 4 and 3 cells, 3 of them *free*. Its largest message has up to 27 components instead of 8, and it needs the whole run several times, so it cannot run online.
- **Depth.** For *free* and $K=4$ *merge* has a median error of 0.029, 0.083 and 0.066 after 4, 8 and 12 links.
- **Run time.** Here enumeration is hard to beat: 0.18 ms for 12 links against 0.15 ms (*merge*, $K=4$) and 0.63 ms ($K=8$). At 16 links it takes 2.8 ms against 0.17 and 0.77, at 20 links 70 ms against 0.27 and 1.1. *Bound+* takes 55 ms and 340 ms at 20 links, and the time to compute its factors $B_t$ is not included. Nor are the reports of the merges. One thread, one case, scalar states.

**What follows.** Choose the reduction by Runnalls' cost, and do not read a small reported change as "no answer lost". If minority answers matter, a budget has to be at least as large as the number of answers that should survive, and nothing tested here tells that number in advance.

**The reference** is an enumeration with the same message operations as the rules (a link, an observation, a product), so an error in one of these would not show in the comparison.

**Not covered.** States of more than one dimension, switches with memory, more than two branches, hard minimisation over the inner state, loops, and the library's own nodes: the script has its own scalar version of `reduce_mixture`, without the threshold `prune`. Splitting a single Gaussian was not tried, since links of this kind map a Gaussian exactly. The quadrature of $\delta$ is not bounded (an allowance of $10^{-3}$ in the comparison of error and bound).
