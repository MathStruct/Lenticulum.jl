#overview #comparison

> Small experiments on how errors of single factors show up in the answers of the wired relation, for
> [[RQ-017 Uniform Answers Under Composition|RQ-017]]. So far two: a line that crosses a line, or touches a
> parabola, and one distance network asked in both directions. The experiments on solvers, games and edits are in [[Composition Experiments]].

> Sources: original to this vault; code: `bench/tangent_intersection.jl`, `bench/fibre_errors.jl`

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
uniform phases. 4000 pairs per row. An interval bound proves for each pair counted as lost that no root is left:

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
Both directions of the fold ask the same network. $\epsilon$ is the largest error over every point evaluated, so the bound is checked at those points only; the true
maximum may be larger. 400 evenly spaced queries and a few probes (the ends, the middle, and for the extra answer
$\pm\epsilon/4$ to $\pm2\epsilon$). Worst wrong answer at the threshold $\epsilon$:

| units | $\epsilon$ (fold) | fold, ask $y$ | bound | fold, ask $x$ | bound | $\epsilon$ (extra) | extra answer | bound |
|---|---|---|---|---|---|---|---|---|
| 100 | 6.5e-2 | 0.370 | 0.490 | 0.283 | 0.373 | 1.1e-1 | 1.142 | 1.219 |
| 400 | 3.5e-2 | 0.290 | 0.332 | 0.127 | 0.202 | 3.8e-2 | 1.040 | 1.075 |
| 1600 | 2.1e-2 | 0.170 | 0.250 | 0.085 | 0.127 | 1.8e-2 | 1.020 | 1.036 |

Asked for $y$, the worst query of the fold is the merger $x=0$ each time, and the evenly spaced queries alone report 0.337,
0.257 and 0.155. The error of the extra answer stays above 1 while $\epsilon$ falls by a factor of 6.

**Missed answers.** At the threshold $\epsilon$ none is missed. A lower threshold makes the worst wrong answer smaller, and loses true ones.
The fold with 1600 units:

| threshold | ask | worst wrong | true answers refused | queries with no answer | one of two branches lost |
|---|---|---|---|---|---|
| $\epsilon$ | $y$ | 0.170 | 0 % | 0 % | 0 % |
| $\epsilon/2$ | $y$ | 0.068 | 15.9 % | 0 % | 6.2 % |
| $\epsilon/4$ | $y$ | 0.037 | 84.6 % | 51.5 % | 88.7 % |
| $\epsilon/2$ | $x$ | 0.054 | 21.3 % | 9.9 % | – |
| $\epsilon/4$ | $x$ | 0.027 | 85.9 % | 76.4 % | – |

The last column counts among the queries that have an accepted answer. At $\epsilon/2$ every query gets an answer, none is further than
0.068 from a true one, and still 6 % of the queries lose a whole branch. A score of the wrong answers alone does not show that.

### Not covered

Only output weights are fitted; no gradient training, one seed, two relations in the plane. Queries without any
true answer are not asked. The largest error of the network is measured, not proved.
