#overview #comparison

> Small experiments on how errors of single factors show up in the answers of the wired relation, for
> [[RQ-017 Uniform Answers Under Composition|RQ-017]], [[RQ-018 Compatible Conditional Measures|RQ-018]], [[RQ-019 Calibrating Local Diffusion Clocks|RQ-019]] and [[RQ-020 Order and Adaptivity of Diffusion Clocks|RQ-020]]. So far nine: a line that crosses a line, or touches a
> parabola; one distance network asked in both directions; sets with infinitely many scales; conditional laws given rare evidence; two diffusion experts with different noise schedules; the path of two block clocks; the order of two directional steps; schedules that look at the sample; and a relation on strings whose factors are edited. The experiments on solvers, games and edits are in [[Composition Experiments]].

> Sources: original to this vault; code: `bench/tangent_intersection.jl`, `bench/fibre_errors.jl`, `bench/rough_relations.jl`, `bench/rare_evidence.jl`, `bench/port_clocks.jl`, `bench/block_clock_paths.jl`, `bench/directional_order.jl`, `bench/feedback_schedules.jl`, `bench/editable_strings.jl`

Each script stops when a checked statement fails and runs at small size in `bench/smoke.jl`. The numbers
are from 2026-12-24, Julia 1.12.7.

## 1. Transverse and tangent intersections (F21)

Two factors on $[-1,1]^2$: the line $y=0$ and the curve $y=x^k$. For $k=1$ they cross, for $k=2$ they touch,
and $k=3,4$ are higher contacts. The only answer is $x=0$. Each factor is right up to a vertical error $\delta$.

### The bound

> [!proposition] order of contact
> Let the factors be $y=f(x)$ and $y=g(x)$ on a box, let $x^*$ be the only common point, and suppose
> $|f(x)-g(x)|\ge m|x-x^*|^k$ with $m>0$. If some $y$ has $|y-f(x)|\le\delta$ and $|y-g(x)|\le\delta$, then
>
> $$
> |x-x^*|\le(2\delta/m)^{1/k}.
> $$
>
> The same bound holds for every common point of two functions $\tilde f,\tilde g$ within $\delta$ of $f,g$; its
> $y$ may lie up to $\delta$ outside the box. If $f,g,\tilde f,\tilde g$ are continuous on the interval of $x$ and
> $f-g$ takes a value above $2\delta$ and one below $-2\delta$, such a common point exists. If $f-g\ge0$
> everywhere, it can fail to exist for every $\delta>0$.
>
> > [!proof]
> > The triangle inequality through $y$ gives $|f(x)-g(x)|\le2\delta$, and so does
> > $\tilde f(x)=\tilde g(x)$. If $f-g$ passes $\pm2\delta$, then $\tilde f-\tilde g$ changes sign. If $f-g\ge0$, take
> > $\tilde f=f+\delta$ and $\tilde g=g-\delta$; their difference is at least $2\delta$. $\square$

The box in $y$ matters if the approximations must stay in it. On $[-1,1]^2$ the functions $f=1+\min(x,0)$ and
$g=1-\max(x,0)$ meet in $(0,1)$. With $0.1$ added to both they meet only in $(0,1.1)$.

^prop-contact

Proved in Lean (`lean/Lenticulum/ApproximateContact.lean`: `abs_sub_le_of_contact`, `abs_sub_le_of_common`, `exists_common_point`, `no_common_point`), for any real order $k>0$; the remark on the box in $y$ is not part of it. For the existence only
$\tilde f$ and $\tilde g$ have to be continuous.

The numbers $m$ and $k$ belong to the pair. Neither factor shows them alone: $y=x$ and $y=x^2$ both have one
regular answer $y$ for every $x$.

### Accepted sets

A search over boxes with interval bounds brackets the largest accepted $|x|$ to a relative width of
$10^{-4}$ without using the formula.

| $\delta$ | $k=1$ | $k=2$ | $k=3$ | $k=4$ |
|---|---|---|---|---|
| $2^{-4}$ | 1.250e-1 | 3.536e-1 | 5.000e-1 | 5.946e-1 |
| $2^{-12}$ | 4.883e-4 | 2.210e-2 | 7.875e-2 | 1.487e-1 |
| $2^{-20}$ | 1.908e-6 | 1.381e-3 | 1.240e-2 | 3.716e-2 |
| slope of log error over 17 halvings | 1.0000 | 0.5000 | 0.3333 | 0.2500 |

The expected slopes are $1/k$, and $(2\delta)^{1/k}$ lies in every bracket. If the line is moved to $y=-c$, below
the parabola, there is no answer. One is still accepted at $c=1.9\delta$ and none at $c=2.1\delta$, for all 17 tolerances.

### Exact zero sets of factors with an error

Here each factor is a function with a random smooth error, and the two curves are intersected exactly. The
errors are independent sums of four cosines with random weights that add to $\delta$, frequencies in $[0,6]$ and
uniform phases. 4000 pairs per row. For each pair counted as lost an interval bound, evaluated in floating point, shows that no root is left:

| $k$ | $\delta$ | no answer left | median distance | largest distance over $(2\delta)^{1/k}$ |
|---|---|---|---|---|
| 1 | $10^{-2}$ | 0 % | 3.9e-3 | 0.885 |
| 1 | $10^{-6}$ | 0 % | 4.1e-7 | 0.935 |
| 2 | $10^{-2}$ | 48.4 % | 7.0e-2 | 0.939 |
| 2 | $10^{-6}$ | 50.5 % | 6.4e-4 | 0.931 |
| 3 | $10^{-2}$ | 0 % | 1.6e-1 | 0.965 |
| 3 | $10^{-6}$ | 0 % | 7.4e-3 | 0.947 |
| 4 | $10^{-2}$ | 36.3 % | 2.7e-1 | 0.973 |
| 4 | $10^{-6}$ | 49.0 % | 2.6e-2 | 0.959 |

At even contact the share of pairs without an answer tends to one half as $\delta\to0$, and nearly all the others
have two. In the limit only the sign of the error at $x=0$ counts, and this distribution is symmetric with no mass at
0. For larger $\delta$ a pair with the wrong sign there can still have roots elsewhere, hence the 36.3 %. A fitted
model may be biased to one side. The accepted sets keep the true answer in every case. So a tolerance protects against
a lost answer, and a smaller $\delta$ alone does not.

### Retrieval

Now the factors are exact, and only the solver errs. The line $y=c$ meets $y=x^2$ in $\pm\sqrt c$, which merge as
$c\to0$. 2000 random starts per row, stopped at $|F|\le10^{-9}$ (the default `atol` of ImplicitSolvers'
`Tolerance`), Newton's method and the library's `Broyden`:

| $c$ | smallest singular value | median iterations | median error | largest error | certified |
|---|---|---|---|---|---|
| $2^{-2}$ | 6.2e-1 | 4 / 11 | 1.8e-13 / 3.0e-11 | 1.0e-9 / 1.3e-9 | 100 % |
| $2^{-10}$ | 4.4e-2 | 7 / 16 | 7.0e-11 / 1.4e-9 | 1.6e-8 / 2.2e-8 | 100 % |
| $2^{-22}$ | 6.9e-4 | 12 / 23 | 6.4e-8 / 2.3e-7 | 1.0e-6 / 1.4e-6 | 100 % |
| $2^{-28}$ | 8.6e-5 | 14 / 25 | 1.9e-6 / 3.9e-6 | 7.7e-6 / 1.3e-5 | 100 % |
| $0$ | 0 | 14 / 25 | 2.3e-5 / 2.5e-5 | 3.2e-5 / 3.7e-5 | 0 % |

Every start converged. The singular value falls like $\sqrt{c}$ (slope 0.5000). On the crossing lines it is
0.62 for every $c$, and no error exceeds $10^{-9}$.

- **A small residual is not a small error.** At the tangency both solvers report success with an error of about
  $\sqrt{\text{tol}}$: the exponent $1/2$ again, now in the solver's tolerance.
- **One answer looks like two.** At $c=0$ the starts end on both sides of the root, at distances up to 3.7e-5.
  Among 8 starts both signs occur in 99 % (Newton) and 100 % (`Broyden`) of the groups, as for two separate roots.
- **A local certificate notices it.** The Newton–Kantorovich test uses only the Jacobian and the residual at the
  returned point, and a Lipschitz constant of the Jacobian. It certified every answer for $c\ge2^{-28}$, with a radius
  that was never exceeded, and none at $c=0$. It assumes the exact factors: it says nothing about their error $\delta$.

### Not covered

Two factors in the plane, made by hand and not trained. No other polarity than "find $(x,y)$", no contact along a
curve, no intersection of more than two factors. The certificate ignores rounding.

## 2. The worst query of a distance network (F20)

A model $u$ within $\epsilon$ of the distance to a relation $R$ accepts $\{u\le\epsilon\}$. By
[[Uniform Approximation of Compact Relations#^thm-sublevel|the sublevel theorem]] every true answer is then
accepted, and the worst accepted answer of a query is at most $2\epsilon+\omega(2\epsilon)$ from a true one. Two relations:

- the **fold** $x=y^2$, $|y|\le1$: asked for $y$ it has two answers that merge, $\omega(r)=\sqrt r$; asked for $x$ it has one, $\omega(r)=2r-r^2$ (for $r\le1$);
- the **extra answer** $[-1,1]\times\{0\}\cup\{(0,1)\}$: asked for $y$ the answers jump at $x=0$, and $\omega(r)=1$ for every $r>0$.

### Exact tubes

For the exact tube $\{d\le r\}$ the bound is $r+\omega(r)$, and it is attained in all three directions: at $x=0$ by
$y=\sqrt r+r$, at $y=1$ by $x=(1-r)^2-r$, and for the extra answer at $x=r/2$ by $y=1+r$. Worst errors:

| $r=2^{-16}$ | at the worst query | 10 queries | 100 | 1000 |
|---|---|---|---|---|
| fold, ask $y$ | 3.92e-3 | 4.9e-5 | 1.2e-4 | 3.6e-4 |
| fold, ask $x$ | 4.58e-5 | 4.3e-5 | 4.5e-5 | 4.6e-5 |
| extra answer | 1.000 | 1.5e-5 | 1.5e-5 | 1.5e-5 |

The grids are $n$ evenly spaced queries at the midpoints of $n$ cells. They are nearly right where the answers are Lipschitz.
At the fold's merger they are too small by a factor of 11 with 1000 queries. The extra answer is wrong for the
queries $0<|x|\le r$ only. The grids see it exactly when $r\ge1/n$, for all 14 radii down to $2^{-16}$. A query at $r/2$ finds it at once,
but only if one knows where to put it.

### A fitted network

One network per relation, with random ReLU units and output weights fitted to the distance by least squares.
Both directions of the fold ask the same network. 400 evenly spaced queries and a few probes (the ends, the middle, and for the
extra answer $\pm\epsilon/4$ to $\pm2\epsilon$). Three things are exact up to rounding, because $u$ is piecewise linear:

- the largest value of $u$ on the relation (piecewise quadratic along the fold), so the threshold $\epsilon$ refuses no true answer at all;
- the accepted set of each query, from the values of $u$ at the kinks of all units on its fibre;
- hence the worst wrong answer and the lost branches of each query asked.

The number $\epsilon$ itself is the larger of that maximum and the largest error at the points evaluated. Elsewhere in the box the error may be larger, so
the bound is checked at the queries asked and not proved for all. Worst wrong answer at the threshold $\epsilon$:

| units | $\epsilon$ (fold) | fold, ask $y$ | bound | fold, ask $x$ | bound | $\epsilon$ (extra) | extra answer | bound |
|---|---|---|---|---|---|---|---|---|
| 100 | 6.49e-2 | 0.372 | 0.490 | 0.285 | 0.373 | 1.10e-1 | 1.143 | 1.219 |
| 400 | 3.46e-2 | 0.292 | 0.332 | 0.129 | 0.203 | 3.75e-2 | 1.042 | 1.075 |
| 1600 | 2.16e-2 | 0.172 | 0.251 | 0.086 | 0.128 | 1.80e-2 | 1.020 | 1.036 |

Asked for $y$, the worst query of the fold is the merger $x=0$ each time, and the evenly spaced queries alone report 0.337,
0.258 and 0.157. The error of the extra answer stays above 1 while $\epsilon$ falls by a factor of 6.

**Missed answers.** At the threshold $\epsilon$ none is missed. A lower threshold makes the worst wrong answer smaller, and loses true ones.
The fold with 1600 units, 401 queries for $y$ and 403 for $x$:

| threshold | ask | worst wrong | true answers refused | queries with no answer | one of two branches lost |
|---|---|---|---|---|---|
| $\epsilon$ | $y$ | 0.172 | 0 % | 0 % | 0 of 401 |
| $\epsilon/2$ | $y$ | 0.069 | 15.2 % | 0 % | 19 of 401 |
| $\epsilon/4$ | $y$ | 0.037 | 83.9 % | 49.0 % | 177 of 205 |
| $\epsilon/2$ | $x$ | 0.055 | 20.6 % | 9.2 % | – |
| $\epsilon/4$ | $x$ | 0.028 | 85.4 % | 75.7 % | – |

The last column counts among the queries with two true answers and an accepted one. At $\epsilon/2$ every query gets an answer, none is further than
0.069 from a true one, and still 5 % of the queries lose a whole branch. A score of the wrong answers alone does not show that.

### Not covered

Only output weights are fitted; no gradient training, one seed, two relations in the plane. Queries without any
true answer are not asked. The largest error of the network in the box is measured, not proved.

## 3. A figure eight, a Cantor set and a converging sequence (F19)

The sublevel theorem asks for no smoothness. How much does a model accept that is no answer? Three relations:
the figure eight $(\cos t,\sin t\cos t)$, asked for $y$; and $[0,1]\times K$ asked whether $y\in K$, for $K$ the Cantor set and for
$K=\{0\}\cup\{1/k:k\ge1\}$. In the last two $x$ plays no part and $K$ has length 0, so all accepted length is false.

### Exact tubes

| relation | falsely accepted length at radius $r$ | slope measured, $r=2^{-4}$ to $2^{-24}$ | expected |
|---|---|---|---|
| figure eight | $2r$, beyond the two ends $x=\pm1$ | – | 1 |
| sequence $1/k$ | $2r+\sum_k\min(\tfrac1{k(k+1)},2r)$ | 0.500 | $1/2$ |
| Cantor set | $2r+\sum_n2^{n-1}\min(3^{-n},2r)$ | 0.369 | $1-\log2/\log3=0.369$ |

A gap $g$ of $K$ contributes $\min(g,2r)$, which gives both sums. The expected slope is $1-D$ with $D$ the box dimension of $K$,
by the definition of $D$ through the length of tubes. For the Cantor set, halving a small tolerance removes only 20 to 25 % of the
false answers, depending on where $r$ lies between two scales (the slope alone gives 23 %), although every one of them is within $r$ of a true one.

### Truncation

> [!proposition] a model of a truncated relation
> Let $R,R'$ be nonempty and compact with Hausdorff distance at most $\rho$, and let $|u-d(\cdot,R')|\le\epsilon$. Then
>
> $$
> R\subseteq\{u\le\epsilon+\rho\}\subseteq\{d(\cdot,R)\le2(\epsilon+\rho)\}.
> $$
>
> If $R\subseteq R'$, the threshold $\epsilon$ is enough, and it accepts nothing beyond distance $2\epsilon+\rho$.
>
> > [!proof]
> > The triangle inequality gives $|d(\cdot,R)-d(\cdot,R')|\le\rho$. On $R$ therefore $u\le\rho+\epsilon$, and $u\le\epsilon$ if
> > $R\subseteq R'$. Where $u\le\tau$, $d(\cdot,R)\le\tau+\epsilon+\rho$. $\square$

^prop-truncation

Proved in Lean (`lean/Lenticulum/ApproximateContact.lean`: `accepted_truncated`, `accepted_of_subset`), for any two sets with a finite Hausdorff distance; $u$ has to be within $\epsilon$ everywhere.

The $n$-th step of the Cantor set contains it, and $\rho=3^{-n}/6$, half of the largest gap left out. The first $n$ branches of
the sequence with 0 lie inside it, and $\rho=1/(2n)$, reached at $1/(2n)$ between 0 and $1/n$. Both agree with the largest difference of the two distance
functions over the kinks of a much finer set, to a relative $10^{-6}$ ($n$ up to 10 and up to 1000).

### Fitted models on the line

A ReLU network with evenly spaced kinks, fitted by least squares to the distance to $K_n$. Its error is piecewise linear, so
$\epsilon$ is the exact maximum up to rounding, not a sampled one.

| set | $n$ | cells | $\epsilon$ | $\rho$ | accepted at $\epsilon+\rho$ | exact tube at $\epsilon+\rho$ | at $2(\epsilon+\rho)$ | answers refused at $\epsilon$ |
|---|---|---|---|---|---|---|---|---|
| Cantor | 3 | 100 | 5.0e-3 | 6.2e-3 | 0.478 | 0.476 | 0.624 | 0 |
| Cantor | 3 | 1000 | 4.1e-4 | 6.2e-3 | 0.402 | 0.402 | 0.507 | 0 |
| Cantor | 5 | 1000 | 5.1e-4 | 6.9e-4 | 0.208 | 0.208 | 0.274 | 0 |
| Cantor | 9 | 100,000 | 5.1e-6 | 8.5e-6 | 0.040 | 0.040 | 0.053 | 0 |
| sequence | 10 | 100 | 5.2e-3 | 5.0e-2 | 0.665 | 0.664 | 0.942 | 128 |
| sequence | 10 | 1000 | 5.0e-4 | 5.0e-2 | 0.636 | 0.636 | 0.904 | 1,395 |
| sequence | 100 | 1000 | 6.4e-4 | 5.0e-3 | 0.212 | 0.213 | 0.301 | 1,112 |
| sequence | 1000 | 100,000 | 7.6e-6 | 5.0e-4 | 0.064 | 0.064 | 0.090 | 107,429 |

- **The bounds hold** in all 14 fits: no answer is refused at $\epsilon+\rho$, and none is accepted beyond $2(\epsilon+\rho)$ (the
  farthest is at $1.14(\epsilon+\rho)$). The accepted length is close to that of the exact tube of radius $\epsilon+\rho$, and falls with the slopes 0.372 and 0.501.
- **Both errors have to fall.** Ten times more cells at the same $n$ make $\epsilon$ smaller by 10 and the accepted length by 4 % (sequence, $n=10$) to 16 % (Cantor, $n=3$).
- **The side of the truncation matters.** The Cantor steps lie outside the set, and the threshold $\epsilon$ alone loses nothing. The sequence is cut from inside. There
  $\epsilon$ alone refuses true branches, and the better the fit to the truncated target, the more: 128 become 1,395.

### The figure eight

Random ReLU units in the plane, as in §2; $\epsilon$ is the largest error over 160,801 grid points and 20,001 on the curve, so it is measured, not proved.
At 200,000 other points of the curve at most 0.004 % are refused at this $\epsilon$: between the points the error is a little larger.

| units | $\epsilon$ | farthest accepted over $\epsilon$ | accepted beyond $\lvert x\rvert=1$ by | curve refused at $\epsilon/2$ |
|---|---|---|---|---|
| 100 | 9.4e-2 | 1.74 | 0.125 | 26.5 % |
| 400 | 4.1e-2 | 1.61 | 0.047 | 53.6 % |
| 1600 | 2.0e-2 | 1.81 | 0.027 | 50.5 % |

At the points evaluated the third column is at most 2 and the fourth at most $2\epsilon$, by the choice of $\epsilon$. The crossing needs no special treatment.

### Not covered

The models on the line know the truncated set and have a kink in every cell; nothing was learned from samples of the relation. One seed for the figure eight.
Dimensions are compared for these sets only.

## 4. Branch weights under rare evidence (F22)

A joint table $p(x,y)$ and a model $q$ of it with total variation (TV) error $\delta$. The evidence $x$ has mass $m$, $y$ is one of two
branches. With swapped weights and in the fit without interaction every support is right, so only the weights can be wrong.

### The bound

> [!proposition] conditional error
> Let $p,q$ be probability measures with $|p(B)-q(B)|\le\delta$ for all events $B$, and let $p(A),q(A)>0$. Then
>
> $$
> \operatorname{TV}(p(\cdot\mid A),q(\cdot\mid A))\le\frac{\delta}{\max(p(A),q(A))}.
> $$
>
> If both conditional laws live on a set of diameter $D$, then $W_1\le D\,\delta/\max(p(A),q(A))$.
>
> > [!proof]
> > Let $q(A)\le p(A)$, otherwise exchange the two. For every $B$,
> >
> > $$
> > p(B\mid A)-q(B\mid A)\le\frac{p(A\cap B)-q(A\cap B)}{p(A)}\le\frac{\delta}{p(A)}.
> > $$
> >
> > The complement of $B$ gives the other sign. $W_1$ is at most the diameter times TV. $\square$

^prop-conditional

In Lean, `lean/Lenticulum/ConditionalVariation.lean`: `cond_real_sub_le_max`, for any two finite measures. `cond_bound_attained` attains the bound for every
$0\le\delta\le m\le1$ with $m>0$, with $p(A)=q(A)=m$ on three points. `integral_cond_sub_le` is the second statement in the dual form: the conditional expectations of a function whose values on
$A$ lie in an interval of length $D$, such as a Lipschitz function with constant 1 on a set of diameter $D$, differ by at most $D\,\delta/\max(p(A),q(A))$.

[[Uniform Approximation of Compact Relations]] §5 had $2\delta/m$ with $m\le p(A)$. The factor 2 is not needed, and 1 is the best constant: over all pairs of different $2\times2$ tables with
entries $k/8$ and $2\times3$ tables with entries $k/6$, in exact fractions, the bound holds for all 900,082 conditional laws given a row or a column that has mass in both.
It is attained in 76,620 of those with $q(A)\le p(A)$ (the others are not counted).

### Swapped weights

One table with the evidence $x=1,2,\dots$ of masses $1/2,1/4,\dots$ and branch weights $(0.9,0.1)$. The model swaps them at one $x$. Exact values:

| $m$ | joint $\delta$ | TV, ask $y$ | TV, ask $x$ given branch 1, 2 | $W_1$, branches at $\pm1$ | $W_1$, branches at $\pm m$ |
|---|---|---|---|---|---|
| $2^{-1}$ | 4.0e-1 | 0.8 | 4.0e-1, 4.0e-1 | 1.6 | 8.0e-1 |
| $2^{-5}$ | 2.5e-2 | 0.8 | 2.8e-2, 1.9e-1 | 1.6 | 5.0e-2 |
| $2^{-10}$ | 7.8e-4 | 0.8 | 8.7e-4, 7.7e-3 | 1.6 | 1.6e-3 |
| $2^{-20}$ | 7.6e-7 | 0.8 | 8.5e-7, 7.6e-6 | 1.6 | 1.5e-6 |

- **The joint error does not show it.** The swap attains the bound at every $m$: $0.8=\delta/m$. The support is right everywhere.
- **Only one direction is wrong.** Asked for $x$ given a branch, the error falls with $m$, since the branches are not rare. A test in that direction sees less and less of the swap.
- **Merging branches are harmless in $W_1$.** If the branches approach each other as fast as the evidence gets rare, $W_1=2\delta$. By the proposition $D(x)\le C\,m(x)$ for all $x$ gives
  $W_1\le C\delta$ for every query at once. This is a uniform bound without a lower bound on $m$, for finite tables.

### A fit that does it by itself

Common evidence has the weights $(0.9,0.1)$, rare evidence of mass $m$ has $(0.1,0.9)$. The model has $x$ and $y$ independent, and the
likelihood is maximised exactly (the product of the marginals).

| $m$ | joint $\delta$ | KL divergence | TV given the common | TV given the rare | $\delta/m$ |
|---|---|---|---|---|---|
| $2^{-2}$ | 3.0e-1 | 2.9e-1 | 0.200 | 0.600 | 1.20 |
| $2^{-7}$ | 1.2e-2 | 1.4e-2 | 0.006 | 0.794 | 1.59 |
| $2^{-17}$ | 1.2e-5 | 1.3e-5 | 6e-6 | 0.800 | 1.60 |

The likelihood gives up the rare evidence, at a cost that vanishes with $m$. In closed form $\delta=\tfrac85m(1-m)$ and the error given the rare evidence is $\tfrac45(1-m)$.

### Tables from samples

1000 tables fitted to 10,000 samples each of the table above, without a restriction on the model. The median joint error is 0.011.

| expected samples at $x$ | evidence never seen | seen, a branch lost | median TV, likelihood | median TV, 1/2 added to each count | median $\delta/m$ |
|---|---|---|---|---|---|
| 5000 | 0 % | 0 % | 0.003 | 0.003 | 0.022 |
| 312 | 0 % | 0 % | 0.011 | 0.011 | 0.35 |
| 19.5 | 0 % | 13.5 % | 0.049 | 0.042 | 5.6 |
| 4.9 | 0.5 % | 58.2 % | 0.100 | 0.050 | 22 |
| 1.2 | 29.9 % | 61.4 % | 0.100 | 0.150 | 90 |
| 0.6 | 55.7 % | 41.3 % | 0.100 | 0.400 | 179 |

The median TV of the likelihood leaves out the tables that never saw the evidence; the other two medians are over all 1000. Here the bound is far too pessimistic: the errors spread over all evidence, and below about 80 samples it says nothing ($\delta/m>1$).
TV and support miss different things. Losing the branch of weight 0.1 costs a TV of only 0.1. Adding 1/2 to every count keeps both branches always, and with 0.6 expected samples its weights
are typically $(1/2,1/2)$, off by 0.4.

### Not covered

Two branches and finite tables. The three fits are closed-form or counts; no network was trained. Conditioning on a continuous variable is treated in [[Rare Evidence and Shrinking Neighbourhoods]].

## 5. Two experts with different noise schedules (F24)

Two frozen Gaussian experts share a clean latent $y$. Expert $i$ sees its own noisy copy $y_i=a_iy+\xi_i$ at the integrated time $u_i$ and has
evidence $e_i=H_iy_i+\text{noise}$ of covariance $R_i$. One runs on the linear VP schedule with the default rates of `VPSDE()`, the other on the cosine schedule
$a=\cos(\pi t/2)$. These are the port clocks of [[Local Clocks for Diffusion Factors]] §3, and with a matrix $H_i$ the message of that note has the precision

$$
J_i=a_i^2H_i^\top(R_i+s_i^2H_iH_i^\top)^{-1}H_i,\qquad s_i^2=1-a_i^2.
$$

**The messages are exact.** Prior once plus both messages agrees with conditioning in the dense joint law of $(y,y_1,y_2,e_1,e_2)$ in 2000 random models
of dimension 1 to 4, up to a relative difference of 5e-14. In 1107 of them an expert sees fewer directions than $y$ has. Different times are no obstacle, as long as each message uses its own.

The mistakes below are measured with scalar experts, $H_i=1$, $R_i=0.1$, and a unit prior. "Claimed/true" is the variance the combination states against the mean squared error it
has on data from the model, "coverage" how often its 90 % interval contains $y$, KL the mean divergence of the exact posterior from the claimed one. All are computed from covariances;
a simulation with 200,000 draws agrees with every coverage in the tables for the repeated prior, the wrong clock and the common copy.

### The prior counted again

An expert that sends its posterior sends the prior with it. Adding one such posterior to the prior and a likelihood counts the prior twice, adding two counts it three times.

| $t$ | exact variance | twice: claimed/true, coverage, KL | three times: claimed/true, coverage, KL |
|---|---|---|---|
| 0.05 | 0.056 | 0.053/0.059, 88.2 %, 0.026 | 0.050/0.066, 85.1 %, 0.098 |
| 0.3 | 0.241 | 0.194/0.269, 83.7 %, 0.086 | 0.162/0.321, 75.8 %, 0.291 |
| 0.7 | 0.808 | 0.447/0.847, 76.8 %, 0.151 | 0.309/0.882, 67.0 %, 0.446 |
| no evidence | 1 | 0.500/1, 75.5 % | 0.333/1, 65.8 % |

The more noise, the less the evidence says and the more the extra prior matters. Dividing each posterior by the prior its expert was *trained* with repairs it exactly. If the experts were
trained with the prior variances 0.5 and 2 and one divides by the intended prior of variance 1 instead, coverage falls to 89.3 % at $t=0.05$ and 83.1 % at $t=0.7$. A port therefore has to know which prior is in the message.

### Matched by the number $t$

Both experts are at the same $t$, but one message is computed with the integrated time of the other schedule.

| $t$ | $u$ linear, cosine | cosine read as linear: claimed/true, coverage, KL | linear read as cosine: claimed/true, coverage, KL |
|---|---|---|---|
| 0.05 | 0.030, 0.006 | 0.063/0.057, 91.6 %, 0.008 | 0.051/0.057, 88.1 %, 0.008 |
| 0.3 | 0.925, 0.231 | 0.470/0.309, 95.8 %, 0.163 | 0.162/0.305, 76.9 %, 0.243 |
| 0.7 | 4.945, 1.579 | 0.987/0.931, 91.0 %, 0.072 | 0.684/0.901, 84.8 %, 0.075 |

Assuming too much noise is cautious here, assuming too little is overconfident. The error is largest in the middle of the schedule. Matched by integrated time the formula is right again: the linear schedule at $t=0.3$ corresponds to the cosine one at $t=0.566$.

### One noisy copy for both

If both experts look at the *same* noisy $y$, the noise of the copy is common to both and adding the messages counts it as two independent errors. The right precision is $a^2/(r/2+s^2)$ for evidence noise $r$.

| $u$ | $r$ | claimed/true | exact variance | coverage |
|---|---|---|---|---|
| 0.1 | 0.01 | 0.055/0.102 | 0.100 | 77.3 % |
| 0.1 | 1 | 0.377/0.397 | 0.397 | 89.1 % |
| 0.5 | 0.1 | 0.289/0.453 | 0.422 | 81.1 % |
| 2 | 0.1 | 0.781/0.934 | 0.871 | 86.7 % |

At a fixed $u$ it is worse the more precise the evidence is compared with the copy. The precision ratio alone does not order the rows: at $r=0.01$ coverage rises from 77.3 % at $u=0.1$ to 86.1 % at $u=2$, where the copy says little about $y$.
Both clocks are equal in every row, and that does not help; what counts is whether the copies are independent.

### Not covered

Gaussian laws and frozen, exact experts, so the messages carry no score error. The sizes of the mistakes are for scalar experts with one value of $R$ in the first two tables. No reverse sampler was run.

## 6. The path of two block clocks (F23)

A pair $(x_1,x_2)$ with unit variances and correlation $\rho$, each coordinate with its own VP clock. The reverse run goes from equal times
$(U,U)$ to $(u_{\min},u_{\min})$, the time $t=10^{-3}$. Four paths with the same number $n$ of denoiser calls, in steps uniform in $\log(\alpha/\sigma)$:

- **synchronous:** both clocks take $n$ steps together;
- **staggered:** $x_2$ follows $n/4$ steps behind $x_1$, each takes $3n/4$ steps;
- **alternating:** the clocks take turns, $n/2$ steps each;
- **held:** $x_1$ goes all the way while $x_2$ stays at $U$, then $x_2$ goes.

**Exact kernels.** With exact reverse kernels the law of the end given the start is the same on all paths, to 2.3e-15 ($\rho$ from 0 to 0.99, 8 and 32 steps). This is the exact reverse check of [[Local Clocks for Diffusion Factors]] §2.

### The usual step with the exact denoiser

DDPM's ancestral step inserts the denoised state $\hat x_0=\mathbb E[x_0\mid x_u]$ in the Gaussian $q(x_w\mid x_u,x_0)$ and samples each coordinate independently.

> [!proposition] mean and covariance of ancestral steps
> Let the clean law be Gaussian and the denoiser exact. On every path of the block clocks the composed ancestral steps have the exact conditional mean of the end given the start. Their conditional covariance is at most the exact one, in the
> order of positive semidefinite matrices.
>
> > [!proof]
> > For one step $u\to w$, $x_w=Px_u+Qx_0+\zeta$ with $P,Q$ diagonal and $\zeta$ independent of $(x_u,x_0)$ with diagonal covariance $D$. The exact kernel has mean $Px_u+Q\,\mathbb E[x_0\mid x_u]$, which is the mean of
> > the ancestral step, and covariance $D+Q\operatorname{Cov}(x_0\mid x_u)Q^\top$, while the step has $D$. The exact reverse chain is Markov. In both chains the means are affine maps, the same ones, with linear parts $M_k$, and the covariances obey $V_{k+1}=M_kV_kM_k^\top+C_k$, with $C_k$ larger
> > in the exact chain. Induction gives both claims. $\square$

^prop-ancestral

Proved in Lean (`lean/Lenticulum/AncestralSteps.lean`: `ancestral_chain`), with a clock for every coordinate and any number of steps, as long as every clock still has noise before each step; the last
step may end at the clean state. `denoise_exact`, `bridge_exact` and `exactStep_exact` say that the denoiser, the Gaussian $q(x_w\mid x_u,x_0)$ and the reverse kernel are the exact ones, and `exactStep_comp`
that exact steps do not see the path.

So with an exact denoiser the path changes only how much too narrow the answers are. Relative covariance error $\|V-V^*\|/\|V^*\|$ for $\rho=0.9$, computed exactly:

| start | path | $n=8$ | $n=32$ | $n=128$ | $n=256$ |
|---|---|---|---|---|---|
| $t=1$ | synchronous | 0.618 | 0.248 | 0.071 | 0.037 |
| | staggered | 0.691 | 0.311 | 0.093 | 0.048 |
| | alternating | 0.632 | 0.295 | 0.087 | 0.045 |
| | held | 0.752 | 0.417 | 0.136 | 0.071 |
| $t=0.3$ | synchronous | 0.603 | 0.206 | 0.056 | 0.028 |
| | staggered | 0.630 | 0.225 | 0.062 | 0.032 |
| | alternating | 0.747 | 0.261 | 0.073 | 0.037 |
| | held | 0.776 | 0.314 | 0.091 | 0.047 |

- **Synchronous is best at equal calls** in this norm in every case computed ($\rho=0,0.5,0.9,0.99$, both starts, $n$ from 8 to 256). It is no theorem: with only 4 calls, $\rho=0.9$ and $t=1$, alternating has 0.652 and synchronous 0.738. The other paths spend a call on one block. For $\rho=0$ the held path with $2n$ calls is exactly the synchronous one with $n$.
- **The error halves when $n$ doubles**, on every path, for large $n$. It is an error of the step's variance, not of the denoiser.
- **Correlation can be off as well.** Alternating from $t=1$ with 32 calls gives 0.934 instead of 0.900, the other three paths 0.900.

### A trained denoiser

A `NoisePredictor` with one noise block per coordinate, two hidden layers of width 64, 2500 Adam steps with batches of 512 at $\rho=0.9$. One version sees *equal* clocks in training, one *independent* clocks, uniform in $\log(\alpha/\sigma)$. 32 calls, 5000 starts with 16 runs each, from random numbers not used in training; medians of three trainings. "Mean" is the
rms error of the conditional mean in units of the exact posterior's standard deviation, "cov" the error of the conditional covariance, averaged over the starts.

| start | path | exact denoiser: cov | equal clocks: mean, cov | independent clocks: mean, cov |
|---|---|---|---|---|
| $t=0.3$ | synchronous | 0.206 | 0.027, 0.215 | 0.038, 0.204 |
| | staggered | 0.225 | 0.300, 0.463 | 0.039, 0.243 |
| | alternating | 0.261 | 0.046, 0.251 | 0.039, 0.269 |
| | held | 0.314 | 0.544, 0.628 | 0.042, 0.337 |
| $t=1$ | synchronous | 0.248 | 0.002, 0.261 | 0.003, 0.267 |
| | staggered | 0.311 | 0.267, 0.557 | 0.016, 0.299 |
| | alternating | 0.295 | 0.010, 0.208 | 0.005, 0.315 |
| | held | 0.417 | 0.623, 0.734 | 0.025, 0.421 |

- **The mean separates the two errors.** By the proposition the exact denoiser has no error of the mean on any path, so such an error comes from the denoiser, never from the path or the step size.
- **Trained at equal clocks, the model fails where the clocks differ.** The network sees both times, but was never shown unequal ones. Alternating keeps the clocks one step apart and survives.
- **Trained at independent clocks, it works on every path.** Its covariance error is that of the exact denoiser, up to 0.03. On the synchronous path both versions are equally good; at this size nothing is lost by the harder task.

**The query needs the unequal clocks.** To ask for $x_1$ given a clean $x_2$, the clock of $x_2$ stays at $t=10^{-3}$ while $x_1$ comes down from $t=1$. The exact answer has slope 0.900 and variance 0.190, to three digits those of a clean $x_2$.

| denoiser | slope | rms error of the mean | conditional variance |
|---|---|---|---|
| exact, 32 calls | 0.900 | 0 | 0.143 |
| independent clocks | 0.874 (0.872–0.884) | 0.066 (0.042–0.071) | 0.155 (0.151–0.157) |
| equal clocks | 1.654 (1.556–1.746) | 2.166 (1.654–2.772) | 0.484 (0.468–0.534) |

The slope is that of the best line through the origin. The mean of the model trained at equal clocks is far from a line as well.

### Not covered

One Gaussian pair, one network size and one training budget, three seeds. Only DDPM's step was measured, no deterministic sampler and no step with a corrected variance. The mean of the ancestral step is exact for Gaussian laws; for other laws the composed mean need not be.

## 7. The order of two directional steps (F25)

A VP step along the unit vector $a$ for the time $u$ diffuses that direction only: $x\mapsto\mathcal N(M_Ax,\,I-M_A^2)$ with $M_A=I-pA$, $A=aa^\top$, $p=1-e^{-u/2}$. The same with $b$, $v$, $B$, $q$. Let $\theta$ be the angle between $a$ and $b$.
The mean gap is the formula of [[Local Clocks for Diffusion Factors]] §4; the covariance gap is new here.

> [!proposition] gaps between the two orders
> Start at a point $x$ and take "$a$, then $b$" minus "$b$, then $a$". The gap of the means is $pq\,(BA-AB)x$ and the gap of the covariances is
>
> $$
> -pq\big[(q-p)(AB+BA)+p(2-q)ABA-q(2-p)BAB\big].
> $$
>
> For lines, $\|BA-AB\|=\tfrac12|\sin2\theta|$, and the mean gap has the same length for every unit vector $x$ in the plane of $a$ and $b$. For $u=v\to0$ the mean gap is $\tfrac18u^2|\sin2\theta|$ to leading order and the covariance gap has Frobenius norm $\tfrac{\sqrt2}4u^3\cos^2\theta\,|\sin\theta|$.
>
> > [!proof]
> > The means are products of $I-pA$ and $I-qB$. The covariance of "$a$, then $b$" is $M_B(I-M_A^2)M_B+I-M_B^2=I-M_BM_A^2M_B$, so the gap is $M_AM_B^2M_A-M_BM_A^2M_B$. Insert $M_A^2=I-p(2-p)A$ and $M_B^2=I-q(2-q)B$ and
> > expand. For lines $BA-AB=\cos\theta\,(ba^\top-ab^\top)$ is $\cos\theta\sin\theta$ times a rotation by a right angle in the plane. With $u=v$ the covariance gap is $p^3(2-p)(BAB-ABA)=p^3(2-p)\cos^2\theta\,(B-A)$, and $\|B-A\|_F=\sqrt2|\sin\theta|$. Now $p\approx u/2$. $\square$

^prop-order-gap

Proved in Lean (`lean/Lenticulum/StepOrder.lean`: `mean_gap`, `cov_gap` for any two orthogonal projections, `norm_commutator_apply`, `cov_gap_lines`, `frobenius_lines` for lines, `tendsto_mean_gap`,
`tendsto_cov_gap` for small times). The proof above had $p^2(2-p)$ for the factor at $u=v$; it is $p^3(2-p)$, as in the proposition.

Both gaps agree with these formulas to 1.3e-15 for 5000 random pairs in dimension 2 to 6, half of them projectors onto random subspaces instead of lines. For subspaces $\|BA-AB\|$ is the largest $\tfrac12|\sin2\theta_i|$ over the principal angles (to 2e-13).

| angle | $u=v$ | mean gap for $\lvert x\rvert=1$ | covariance gap |
|---|---|---|---|
| 0°, 90° | any | 0 | 0 |
| 1° | 1 | 0.0027 | 0.0024 |
| 15° | 1 | 0.039 | 0.033 |
| 45° | 0.01 | 1.2e-5 | 1.2e-7 |
| 45° | 0.1 | 1.2e-3 | 1.1e-4 |
| 45° | 1 | 0.077 | 0.049 |
| 45° | 4 | 0.374 | 0.367 |
| 75° | 1 | 0.039 | 0.009 |

For small steps the order shows in the mean first. The covariance gap is one order smaller, so a test on covariances alone sees much less.

### What a stationary start hides

$W_2$ between the laws of the end under the two orders, angle 45°, $u=v=1$:

| start | $W_2$ | gap of the cross-covariance with the start |
|---|---|---|
| the point $(2,0)$ | 0.158 | |
| $\mathcal N(0,0.5I)$ | 0.014 | 0.039 |
| $\mathcal N(0,0.9I)$ | 0.0025 | 0.070 |
| $\mathcal N(0,I)$ | 0 | 0.077 |
| $\mathcal N(0,1.1I)$ | 0.0024 | 0.085 |
| $\mathcal N(0,4I)$ | 0.047 | 0.310 |

From $\mathcal N(0,\kappa I)$ the end has the covariance $I+(\kappa-1)M_BM_A^2M_B$, so the difference of the orders carries the factor $\kappa-1$ and vanishes at the stationary law. The joint law of start and end still differs there:
its gap $\kappa\,pq\,(BA-AB)$ is not small. A test of order dependence should therefore start at fixed points, or compare start and end together. A simulation with $10^6$ draws agrees for the point and for the stationary start.

### Many small steps

Total times 2 and 2 at 45°, split in $n$ rounds, start $(1,0)$. $W_2$ between the two orders, and to the diffusion along both directions at once, whose mean map is $e^{-(uA+vB)/2}$:

| $n$ | $a$ first to $b$ first | $a$ first to both at once | symmetric rounds $a/2,b,a/2$ to both at once |
|---|---|---|---|
| 1 | 0.226 | 0.108 | 0.0234 |
| 4 | 0.055 | 0.027 | 0.0015 |
| 32 | 0.0069 | 0.0034 | 2.3e-5 |

The plain orders converge like $1/n$, the symmetric one like $1/n^2$: the usual orders of Lie and Strang splitting. Order dependence of oblique clocks is a splitting error that finer rounds remove.

### Not covered

Forward steps with exact kernels only: no reverse steps, no learned score, no data law other than Gaussians. Schedules that look at the sample are F26.

## 8. Schedules that look at the sample (F26)

A scheduler picks the block to update next from the current sample. Whether that biases the result depends on what an update promises.

> [!proposition] feedback with invariant kernels and with reverse kernels
> 1. **Invariant kernels.** Let $K_i$ change only block $i$ and preserve $\pi$. Update block $i$ with a probability $w_i(x_{-i})$ that does not depend on the block's own value, $\sum_iw_i\le1$, and else do nothing. Then $\pi$ is preserved. If only the updates are
>    counted, and $\sum_iw_i>0$ holds $\pi$-almost everywhere, the chain preserves the law proportional to $\pi\sum_iw_i$ instead.
> 2. **Reverse kernels.** Let the clocks of independent block noise run back from given times to given times in finitely many steps, each with the exact reverse kernel of the step: draw the clean state from its posterior, then the new state given both. The choice of the next step may depend on the current sample, the past and independent
>    randomness. The law of the end given the start is the exact one.
> 3. **Ancestral steps.** For a Gaussian law and the exact denoiser the ancestral steps of §6 keep the exact conditional mean of the end given the start under every choice as in 2.
>
> > [!proof]
> > 1. $K_i$ leaves $x_{-i}$ alone, so $\int\pi(dx)\,w_i(x_{-i})K_i(x,\cdot)=w_i\,\pi$. Waiting contributes $(1-\sum_iw_i)\,\pi$. The sum is $\pi$. The chain of updates has the kernel $\sum_iw_iK_i/\sum_iw_i$; put $\pi\sum_iw_i$ in front of it.
> > 2. Let $h(x,u)$ be the exact conditional expectation of $f(x_{\text{end}})$ given the state $x$ at the clocks $u$. For every admissible step $u\to w$, $h(x,u)=\int K_{u\to w}(x,dy)\,h(y,w)$ (§6: all paths agree). So $h$ along the run is a martingale however the step is chosen, and its last
> >    value is $f(x_{\text{end}})$.
> > 3. The same with $f(x)=x$. Then $h$ is affine in $x$, and an ancestral step has the exact conditional mean. $\square$

^prop-feedback

Proved in Lean: 1 for any spaces (`lean/Lenticulum/FeedbackSchedules.lean`: `invariant_feedbackKernel`, `invariant_updateKernel`); 2 for any exact steps that compose, so that all paths agree (`IsRun.law_end`),
and for independent block noise and every law of the data without that assumption (`lean/Lenticulum/BlockReverse.lean`: `reverse_exact`, `reverse_comp_apply`, `block_feedback`); 3 if the means along the run exist
(`lean/Lenticulum/GaussianFeedback.lean`: `ancestral_feedback`). In 2 every coordinate is still noisy before each step; the last step may end at the clean state. The reverse kernel draws the clean state from its posterior and then
the new state given both, so that exact steps compose at every state, not only at almost every one. This matters: a kernel changed on a null set of each fixed step is still a Bayesian inverse, but a choice that looks at the sample can
always hit that set. The Lean statements have a fixed number of steps.

The rule in 1 is sufficient, not necessary: some choices that look at the block's own value preserve $\pi$ too, for instance refreshing one of two independent fair bits, the first with probability 0.2 if they agree and 0.8 if not.

So feedback is a danger for correctors and Gibbs updates, and harmless for the order in which block clocks run back.

### Exact checks

- **A fair bit.** Always keep, always flip, and a coin leave it fair. Flipping exactly the ones gives 0 always, flipping exactly the zeros gives 1.
- **Two correlated bits, Gibbs updates,** 2000 random laws and policies, total variation (TV) of the stationary law from the target:

| choice of the block | TV |
|---|---|
| independent coin | below 1e-11 |
| depends on the state | mean 0.19, up to 0.66 |
| rule of the proposition, with waiting | below 1e-14 |
| the same, only updates counted | mean 0.12, up to 0.42 |
| the same, each state weighted by $1/\sum_iw_i$ | below 1e-13 |

- **Two bits, block noise, exact reverse kernels,** 300 random feedback policies, enumerated: the end has the law of the data, to 2e-16.

### A Gaussian pair with Gibbs updates

Correlation 0.9, start at $(3,3)$, 200,000 chains. Length of the mean and relative error of the covariance (exact: 1, 1, 0.9):

| schedule | 8 calls | 32 calls | 256 calls | last covariance: var, var, cov |
|---|---|---|---|---|
| in turns | 1.93, 0.219 | 0.156, 0.004 | 0.001, 0.001 | 1.00, 1.00, 0.90 |
| independent coin | 2.82, 0.392 | 0.821, 0.011 | 0.003, 0.002 | 1.00, 1.00, 0.90 |
| block with the larger residual | 1.28, 0.563 | 0.001, 0.947 | 0.001, 0.949 | 0.10, 0.10, 0.00 |
| block with the smaller residual | 4.59, 0.822 | 6.01, 0.647 | 10.4, 0.670 | 0.53, 0.53, 0.13 |
| rule, 256 rounds (142 calls) | | | 0.011, 0.001 | 1.00, 1.00, 0.90 |
| rule, stopped at 256 calls | | | 0.004, 0.511 | 1.49, 1.49, 1.39 |

"Residual" is $|x_i-\rho x_j|$, the distance from what the other block predicts. The rule updates block $i$ more often when the *other* block is far from 0.

- **Repairing the most surprising block looks fastest and is wrong.** Its mean is right after 32 calls, sooner than any other. The variances end at a tenth of the target and the correlation is lost. A test on the mean alone would prefer it.
- **The opposite choice does not settle within 256 calls;** its mean still moves away.
- **With the rule, a fixed budget of calls brings the bias back.** Stop at a number of rounds, waits included. Weights $1/\sum_iw_i$ repair the stationary law of the counted chain, not its law after a fixed number of calls, even from a start in $\pi$: for two independent fair bits with $w_1=\tfrac12$ where the second bit is 0, else 0, and $w_2=\tfrac12$, one counted update gives that bit the weighted probability $5/11$ of being 0.
- **In turns is the fastest correct schedule here.**

### A Gaussian pair with block clocks

Correlation 0.9, from $t=0.3$ to $t=10^{-3}$, one clock per call, ancestral steps with the exact denoiser, 400,000 samples. Relative error of the conditional covariance around the exact conditional mean, and the calls for an error of 0.05 by interpolation. Repeated runs differ by a few thousandths, so the calls are uncertain by about 10 %.

| next clock | $n=8$ | $n=32$ | $n=128$ | $n=256$ | calls for 0.05 |
|---|---|---|---|---|---|
| in turns | 0.747 | 0.263 | 0.071 | 0.036 | 184 |
| independent coin | 0.762 | 0.274 | 0.074 | 0.036 | 187 |
| larger change by the denoiser | 0.748 | 0.263 | 0.073 | 0.040 | 199 |
| smaller change by the denoiser | 0.775 | 0.310 | 0.089 | 0.047 | 241 |
| larger value | 0.767 | 0.300 | 0.085 | 0.043 | 221 |

The deviation $r$ from the exact conditional mean shows no dependence on the start $(x_1,x_2)$: for every schedule $|\mathbb E[rf]|$ is at most 0.0034 standard deviations of the exact answer, for $f=1$, $x_1$, $x_2$ and $|x_1|-|x_2|$, which is sampling noise. Feedback introduces no bias in the mean, but gains nothing visible either: none of the three rules beats taking turns beyond the noise. Other rules may win by a little.

**True uncertainty gives no feedback here.** The posterior covariance of a Gaussian does not depend on the sample, so a schedule driven by it is fixed in advance. The rules above use substitutes that do depend on the sample.

### Not covered

Symmetric pairs of one correlation in the two simulations. The part on reverse kernels needs them exact, or a Gaussian law with the exact denoiser; with a trained denoiser the choice of the path decides which of its errors enter. Laws whose uncertainty does depend on the sample, such as mixtures, are where feedback could save calls; that was not measured.

## 9. A relation on strings with factors that are edited (F17)

`bench/editable_strings.jl`. A string $a_1\dots a_L$ over $V$ symbols has the weight

$$
u^\top M_{a_1}M_{a_2}\cdots M_{a_L}v,
$$

with nonnegative $S\times S$ tables $M_a$ and nonnegative $u,v$. A free position takes $\sum_aM_a$, a clamped one its own table, and the contraction with all positions free normalises. An equality link between positions $p$ and $q$ is a factor of its own, $[a_p=a_q]$. A link of a position with itself is refused. The product is kept in a segment tree, which holds logarithms, so neither the size of the tables nor entries that drift apart cause an underflow. Checked for $L=256$ with tables of size $10^{-200}$ and $10^{200}$, and with $M=\operatorname{diag}(1,0.01)$, $u=v=(0,1)$, where the only path has the log mass $256\log0.01$ (LP-123, row 60). A range that contains one end of a link carries the symbol of that link as an extra index, and the symbol is summed out where both ends meet.

### How many states a repetition needs

> [!proposition] states and cuts
> Fix a position $t<L$. The matrix of weights, with the prefixes $a_1\dots a_t$ as rows and the suffixes as columns, is a product of an $\cdot\times S$ and an $S\times\cdot$ matrix. So its rank is at most $S$.

- **Names:** five symbols, two of them fillers; exactly one of three names occurs, and exactly twice. A prefix of length 3 has seen no name, one of the three once, or a pair. These five classes allow disjoint sets of suffixes, so $S\ge5$. Five states suffice if $u$ and $v$ may have zeros: start with nothing seen, end with the pair complete. The script checks this model.
- **Copies:** a word of two letters out of three, three times in a row. The nine words allow different suffixes after position 3, so $S\ge9$. Nine states suffice, holding the last two letters.

> [!proposition] strictly positive boundaries
> If all entries of $u$ and $v$ are positive, the names need $S\ge7$.

*Proof* (from the review by Codex, LP-123). Let $F$ be the sum of the two filler tables. A string of six fillers has weight zero, and $u,v>0$, so $F^6=0$. A name, four fillers and the same name have positive weight, so $F^4\ne0$. Hence there is a path $i_0\to i_1\to i_2\to i_3\to i_4$ in $F$, and its states are distinct because $F$ is nilpotent. After three fillers $i_3$ and $i_4$ have positive weight, since $u>0$. Before three fillers so have $i_0$ and $i_1$, since $v>0$. For each name $n$ choose a state $s_n$ that a prefix of length 3 with one $n$ reaches and from which a suffix with one $n$ has positive weight. The three $s_n$ differ, because otherwise a string with two different names would have positive weight. $s_n\notin\{i_3,i_4\}$, because three fillers followed by the suffix contain a single name. $s_n\notin\{i_0,i_1\}$, because the prefix followed by three fillers does too. So $i_0,i_1,i_3,i_4$ and the three $s_n$ are seven different states. ∎

The fits below use logarithms as parameters, so their boundaries are positive. With five states they can approach the law, by small entries, but not reach it. Whether seven states suffice with positive boundaries was not checked.

Strings have length 6. The fits use 1000 strings for training and 1000 for validation; of 6 starts the one with the best validation loss counts. The loss is the expectation over all strings, in bits above the entropy (9.492 and 2.971):

| names | table entries | excess | copies | table entries | excess |
|---|---|---|---|---|---|
| $S=1$ | 5 | 3.189 | $S=1$ | 3 | 5.944 |
| $S=3$ | 45 | 1.544 | $S=3$ | 27 | 3.120 |
| $S=4$ | 80 | 0.844 | $S=7$ | 147 | 0.989 |
| $S=5$ | 125 | 0.015 | $S=9$ | 243 | 1.053 |
| $S=6$ | 180 | 0.015 | $S=11$ | 363 | 0.155 |
| tied, $S=5$, rank 4 | 120 | 0.682 | tied, $S=9$, rank 2 | 168 | 1.961 |
| tied, $S=6$, rank 3 | 123 | 0.690 | tied, $S=11$, rank 2 | 248 | 1.956 |
| | | | $S=1$ and four links | 3 | 0.001 |

- **The fits of the names need the five states of the rank bound,** and with five they come close. Three of 6 starts do.
- **Tables tied through token vectors,** $M_a=\sum_rE_{ar}G_r$ with nonnegative $E,G$, do worse at about the same number of entries (120 to 138 against 125). The $2S$ entries of the boundaries are not counted. For $S=5$, rank 4 this is the training: the two fillers may share a table, so rank 4 can represent the names. With rank 3 the three names cannot each have a table that differs from the others and from the fillers in an independent way.
- **For the copies the training falls short too:** nine states could represent them, and the fits do not get there.
- **With four links one state is enough.** This is no fair race, since the links are given and not learned. It shows what a link saves when the places are known.

### Edits

300 random edits of the fitted names model with $S=4$: links inserted, moved and deleted (at most three at a time), positions clamped and freed. After each edit the mass and one conditional are compared with the sum over all $5^6$ strings.

- The largest relative error of the mass is $1.8\cdot10^{-14}$, of a conditional $5.0\cdot10^{-15}$. In 72 queries the evidence was impossible, and all were refused.
- **Deletion restores every probability bit for bit,** also after a clamp that made the evidence impossible in between, because a link is never written into the tables. The linked law itself could not give the old one back: in the example it keeps 0.27 of the mass, and the strings with different symbols are gone.
- **Samples,** drawn one conditional at a time with one link and one clamp: 20000 strings have a total variation of 0.0315 and 0.0319 from the exact law in two different orders. Exact draws have 0.0327 on average.

### Work

Products of two entries needed to clamp a middle position (sums of logarithms in the script), with $S=4$, $V=5$, and entries of the largest table. Only the products of tables are counted, not the refreshed leaves, each of which looks through all links:

| links | clamp, $L=16$ | $L=256$ | rebuild, $L=256$ | largest table |
|---|---|---|---|---|
| none | 256 | 512 | 16320 | 16 |
| one, from end to end | 768 | 1024 | 20160 | 80 |
| three, one after the other | 768 | 512 | 18624 | 80 |
| a word of three letters copied | 16128 | 16384 | 123072 | 2000 |

A clamp recomputes one path of the tree, inserting or deleting a link up to two, moving one up to four. So the products grow with $\log L$. Links open at the same place multiply: $k$ of them give tables of $S^2V^k$ entries. Links one after the other do not.

### Not covered

Strings longer than 6 in the comparison with enumeration; for long strings an edited tree is compared with a new one. Learning where the links belong, links with a strength, and more than one training sample.
