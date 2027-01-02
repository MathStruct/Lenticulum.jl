#theorem #open-problem

> A model of the joint law is asked for the answer at a point $x_0$ of continuous evidence, which has no mass. The usual way out is to condition on a
> small ball. That makes two errors: the ball is not a point (smoothing bias), and the model is not the truth (model error, divided by the mass of the ball).
> With enough evidence near $x_0$ and a conditional law that moves regularly, the best radius gives the error $\delta^{\beta/(\beta+d)}$ for a joint error $\delta$, and
> no method has a better exponent. Without either assumption the error need not vanish at all.

> Sources: original to this vault; code: `lean/Lenticulum/RareEvidence.lean`, `lean/Lenticulum/ConditionalVariation.lean`, `bench/rare_neighbourhoods.jl`. It extends [[Relation and Clock Experiments#^prop-conditional|the bound for rare evidence]] (F22) and answers part of [[RQ-018 Compatible Conditional Measures|RQ-018]] (backlog V127).

Each statement below is marked **Lean** (proved in `lean/Lenticulum/RareEvidence.lean`), **hand** (an argument in this note, checked numerically where said) or **expectation** (neither).
The rates resemble those of pointwise nonparametric regression. No comparison with that literature was made.

## 1. Setting

- The truth is $p=\mu\otimes\kappa$: evidence $x\sim\mu$ in a metric space $X$, answer $y\sim\kappa(x)$ in a metric space $Y$. The kernel $\kappa$ is part of the
  data, since $p$ alone fixes it only up to sets of evidence without mass.
- The model is any finite measure $q$ on $X\times Y$ with $|p(B)-q(B)|\le\delta$ for all events. It need not have a regular conditional law, or the right law of the evidence.
- $q_A$ is the law of the answer given $x\in A$ under $q$, and $B_r$ the closed ball of radius $r$ around the query $x_0$, of mass $m(r)=\mu(B_r)$.
- $D$ bounds the diameter of a set that holds all answers to $B_r$, of $p$ and of $q$.
- $W_1$ is meant in its dual form: $W_1(\nu,\nu')\le e$ if $|\int f\,d\nu-\int f\,d\nu'|\le e$ for all bounded $f$ with Lipschitz constant 1. A transport plan of cost $e$ gives this
  (**Lean**, `W1Le.of_coupling`). The converse, the duality theorem of Kantorovich and Rubinstein, is not in Mathlib and is not needed.

Two assumptions, both at the query only:

- **Coverage** with constants $c,d,R$: $m(r)\ge c\,r^d$ for $0<r\le R$. If $\mu$ has a density bounded below near $x_0$, $d$ is the dimension of the evidence. Rare evidence has a small $c$.
- **Regularity** with constants $L,\beta,R$: $W_1(\kappa(x),\kappa(x_0))\le L\,|x-x_0|^\beta$ for $|x-x_0|\le R$.

## 2. The two errors

> [!proposition] smoothing bias and model error
> Let $A$ have positive mass under $p$ and $q$.
>
> 1. If $W_1(\kappa(x),\kappa(x_0))\le\omega$ for all $x\in A$, then $W_1(p_A,\kappa(x_0))\le\omega$.
> 2. $W_1(q_A,p_A)\le D\,\delta/\max(p(A),q(A))$.
> 3. If $\delta<m\le\mu(A)$, then $q(A)>0$ and $W_1(q_A,\kappa(x_0))\le\omega+D\,\delta/m$.
>
> > [!proof]
> > $p_A$ is the mean of the laws $\kappa(x)$ over $A$, which gives 1. For 2, the total variation of $p_A$ and $q_A$ is at most $\delta/\max(p(A),q(A))$, and a function with
> > Lipschitz constant 1 has its values on the answers in an interval of length $D$. 3 is the triangle inequality. $\square$

^prop-two-errors

**Lean**: `smoothing_bias`, `model_error`, `total_error`. The bias contains neither the model nor the mass, and is there for an exact model. The model error contains no regularity.
A smaller radius lowers the first and raises the second.

## 3. The rate

> [!theorem] rate at a covered and regular query
> Let coverage and regularity hold at $x_0$, with $L,c,D,\delta>0$ and $\beta\ge0$, $\beta+d>0$.
>
> 1. In the mass $m=m(r)$ of the neighbourhood, if $r\le R$, $d>0$ and $\delta<m$:
>
> $$
> W_1(q_{B_r},\kappa(x_0))\le L\,(m/c)^{\beta/d}+D\,\delta/m .
> $$
>
> 2. At the radius $r=(D\delta/cL)^{1/(\beta+d)}$ both terms are equal for the mass $c\,r^d$. If $r\le R$ and $L\,(D\delta/cL)^{\beta/(\beta+d)}<D$:
>
> $$
> W_1(q_{B_r},\kappa(x_0))\le 2L\left(\frac{D\,\delta}{c\,L}\right)^{\beta/(\beta+d)} .
> $$
>
> 3. If coverage and regularity hold with the same constants at every $x_0$ of a set $K$, one radius gives this bound for all of $K$ at once.
>
> > [!proof]
> > Coverage gives $r\le(m/c)^{1/d}$, so 1 is the third part of the last proposition. For 2 insert the radius; the last condition is $\delta<c\,r^d$. $\square$

^thm-rate

**Lean**: `mass_error`, `rate`, `uniform_rate`, and `ball_error` for the bound with $r$ and $m(r)$. In 3 the diameter $D$ is that of the whole space $Y$.

- **Rarity enters through $\delta/c$.** Evidence that is a thousand times rarer needs a joint error a thousand times smaller.
- **For an error $e$ at the query** the joint error must be of the order $\frac{cL}{D}(e/2L)^{(\beta+d)/\beta}$. With $\beta=1$ and four evidence variables that is $e^5$.
- **Finite evidence is the case without bias.** If $x_0$ is an isolated point of mass $m$, a small ball contains nothing else, and what is left is $D\,\delta/m$ of F22.

### The exponent is the best one

> [!theorem] two worlds that look the same
> Let $m(r)\le C\,r^d$, $0<\beta$, and let $a,b$ be two answers at distance $D\ge L\,r^\beta$. There are two kernels with the evidence $\mu$ and answers in $\{a,b\}$, both regular
> at $x_0$ with constants $L,\beta$, whose joint laws are within $L\,C\,r^{\beta+d}/D$ of each other. Any answer $\nu$ at $x_0$ is wrong by at least $\tfrac12L\,r^\beta$ in one of them.
>
> > [!proof]
> > One kernel always answers $a$. The other gives $b$ the weight $L\,(r^\beta-|x-x_0|^\beta)/D$ inside the ball and 0 outside. The joint laws differ by at most the largest weight times
> > the mass of the ball. At $x_0$ the two laws are at the distance $L\,r^\beta$. $\square$

^thm-two-worlds

**Lean**: `lower_bound`, and `rate_optimal` with $\delta$ given: for every $\delta$ small enough the error is at least $\tfrac12L\,(D\delta/CL)^{\beta/(\beta+d)}$ in one of the worlds. Small enough means that the radius
$r=(D\delta/CL)^{1/(\beta+d)}$ satisfies $L\,r^\beta\le D$ and lies in the range where $m(r)\le C\,r^d$ holds. For a larger $\delta$ the expression can exceed $D$, which no error does. So for small $\delta$ and with $c\,r^d\le m(r)\le C\,r^d$ the ball reaches the best exponent, and
nothing that is computed from the model alone (a kernel smoother, an extrapolation, a trained network) can improve on it without more assumptions. The constants differ by $4\,(C/c)^{\beta/(\beta+d)}$.

### How sharp it is

`bench/rare_neighbourhoods.jl`, 2026-12-31, Julia 1.13.4, $L=1/2$, $D=1$, $m(r)=r^d$. The truth gives $b$ the weight $L|x|^\beta$, and for each radius the model moves the mass $\delta$ from $a$ to $b$ inside
the ball, which is the worst it can do by part 2 of the proposition. The radius is then the best one for this worst model.

| $d$ | $\beta$ | error, $\delta=10^{-2}$ | error, $\delta=10^{-5}$ | of it bias | half the scale, and twice, at $10^{-5}$ | slope | $\beta/(\beta+d)$ |
|---|---|---|---|---|---|---|---|
| 1 | 1/2 | 0.196 | 0.0196 | 0.0130 | 0.0068, 0.0271 | 0.333 | 0.333 |
| 1 | 1 | 0.100 | 0.0032 | 0.0016 | 0.0011, 0.0045 | 0.500 | 0.500 |
| 2 | 1 | 0.196 | 0.0196 | 0.0130 | 0.0068, 0.0271 | 0.333 | 0.333 |
| 4 | 1/2 | 0.413 | 0.192 | 0.171 | 0.0751, 0.301 | 0.111 | 0.111 |
| 4 | 1 | 0.315 | 0.0792 | 0.0634 | 0.0287, 0.115 | 0.200 | 0.200 |

The error lies between the two proved bounds in every case, and a joint error a thousand times smaller lowers it by a factor of 4 for $d=4$, $\beta=1$. In that row 80 % of the error is bias, which no better model removes at that radius.

## 4. Without the assumptions

**Without coverage** the joint error says nothing about the query.

- **Lean**, `any_answer_inside`: for every set $A$ of evidence and every law $\nu$ there is a model within $\mu(A)$ of the truth, with the right law of the evidence, that answers $\nu$ on $A$ and on every part of $A$ with
  mass. So a ball with $m(r)\le\delta$ is never informative, whatever the regularity.
- **Lean**, `two_point_counterexample`, a finite one: evidence 0 with mass $\delta$ and evidence 1 with mass $1-\delta$, and the answer is always 0. For every $\delta\in(0,1]$ some model within $\delta$ answers 1 in every ball of radius $r<1$ around 0. The smoothing bias is zero, $D=1$, the joint error is as
  small as one likes, and the error is 1 at every radius. `no_bound_without_coverage` is the same for any evidence.

A bound in terms of $\delta$, the regularity and $D$ alone therefore does not exist. Coverage with some $c>0$ holds here too, but not with the same $c$ for all $\delta$.

**With thin coverage** little is left (**hand**). Let $m(r)\ge e^{-1/r}$ for $r\le R$. The radius $r=2/\log(1/\delta)$ has mass at least $\sqrt\delta$, so by `ball_error` the error is at most
$L\,(2/\log(1/\delta))^\beta+D\sqrt\delta$ if $r\le R$ and $\delta<1$. For the other side take the two worlds with $C=m(r)$, $d=0$: if also $m(r)\le e^{1-1/r}$, a joint error $\delta$ allows a radius of the order $1/\log(1/\delta)$. So the
error falls like a power of $1/\log(1/\delta)$, not of $\delta$. In the script, for $m(r)=e^{1-1/r}$, $\beta=1$, it goes from 0.197 to 0.066 as $\delta$ goes from $10^{-2}$ to $10^{-5}$ (bound: 0.317 to 0.090).

**Without regularity** an exact model and full coverage are not enough. **Lean**, `no_bound_without_regularity`: if $\{x_0\}$ has no mass, let $\kappa$ answer $b$ at $x_0$ and $a$ elsewhere. The joint law is that of "always $a$", and the answer given any neighbourhood
stays at the distance $D$ from $\kappa(x_0)$.

**Regularity also says which conditional law is meant.** **Lean**, `version_unique`: if every ball around $x_0$ has mass, two versions of the conditional law that are both continuous in $W_1$ at $x_0$ agree there, tested on bounded Lipschitz
functions. Without mass near $x_0$ the question "what is the answer at $x_0$" has no answer in the joint law.

## 5. If the joint error is a Wasserstein distance

For continuous data the total variation can be useless: if the data lie on a curve, a model that shifts the curve a little has $\delta=1$. Let instead $W_1(p,q)\le\varepsilon$ on $X\times Y$, with the larger of the two distances as the distance of pairs.

- **A hard ball fails.** **Lean**, `hard_ball_jumps`: mass ½ on the edge of the ball, moved out by $\varepsilon$, changes the answer by ½ at the joint cost $\varepsilon/2$.
- **A soft neighbourhood works.** Weight the evidence with $w(x)=\max(0,1-|x-x_0|/r)$. The bias is at most $L\,r^\beta$ as before, and the model error

$$
|\langle f\rangle_{q,w}-\langle f\rangle_{p,w}|\le\frac{\varepsilon\,(1+D/r)}{\int w\,d\mu},\qquad \langle f\rangle_{q,w}=\frac{\int w(x)f(y)\,dq}{\int w(x)\,dq},
$$

for all $f$ with Lipschitz constant 1, **if the weight has positive mass under both laws**, $\int w\,d\mu>0$ and $\int w(x)\,dq>0$. The second does not follow from the first: if the evidence is uniform on $[0,1]$ and the model moves all of it to 1, the model has no weight
at $x_0=0$ for $r=1$, and its answer there is not defined. It does follow if $\varepsilon/r<\int w\,d\mu$, since $w$ has Lipschitz constant $1/r$. **Lean**: `soft_bias`, `soft_model_error` (any weight in $[0,1]$ with Lipschitz constant $1/r$), and `soft_error`, the sum of both, where coverage bounds the mass below by $\tfrac12c\,(r/2)^d$ and $\varepsilon$ has to be small enough, $\varepsilon/r<\tfrac12c\,(r/2)^d$. In Lean $D$ is the diameter of all of $Y$ here.

For $r\le D$ the model error is of the order $D\,\varepsilon/(c\,r^{d+1})$, and the best radius gives $\varepsilon^{\beta/(\beta+d+1)}$ for $\varepsilon$ small enough (**hand**: balance the two terms of `soft_error`; its condition on $\varepsilon$ then holds once $L\,r^\beta$ is small against $D$). Continuous data cost one more power of the radius, as if the evidence had one more dimension.

**This exponent is the best one too** (**hand**, for $d\ge1$ and $m(r)=r^d$ on the line $X=[0,1]$, $x_0=0$, answers $a,b$ at distance $D$). In one world $b$ has the weight ½ everywhere. In the other it has $\tfrac12+h$ with $h=L\,r^\beta/2D$ on $[0,r]$, and $\tfrac12-h/(2^d-1)$ on $(r,2r]$, for
$2r\le1$ and $L\,r^\beta\le D$. Both are regular at 0 with $L,\beta$: within the first piece nothing changes, on the second the weight differs from that at 0 by at most $2h$, and beyond by $h$. Each branch keeps its mass, so in each the mass $h\,r^d$ is moved by at most $2r$, and
$W_1\le4h\,r^{d+1}=2L\,r^{\beta+d+1}/D$. At 0 the worlds differ by $hD=L\,r^\beta/2$. The script moves the mass on a grid, for $d=1,2,4$ and $\beta=\tfrac12,1$, checks the regularity, the balance and the cost, and finds the slope $\beta/(\beta+d+1)$ to three digits.

The script also moves the atoms of 400,000 small random tables. It leaves out those where one law has no weight near the query or nothing was moved. The bound of `soft_model_error` holds in all 356,924 others, and the largest error is 0.79 of it. Conditioning on the hard ball breaks the same expression, with the mass of the ball, in 12,065 of them.

## 6. What it means for training

- **Weights on rare evidence change the coverage and nothing else** (**hand**). A weight that depends on $x$ only changes $\mu$ and leaves $\kappa$ as it is, so with the same joint error under the new law of the evidence the rate improves by the change of $c$. That fits the measurement in [[Training over Queries]], where such weights repaired the
  rare direction and sampled masks did not. That training reaches the same joint error under the new weights is an **expectation**, not part of the statement.
- **A report on a query should name the radius and its mass.** Below the mass $\delta$ the answer is not supported by the joint fit. $\delta$ itself is not known in practice; how to estimate it is open.
- **The constants $c$, $L$, $\beta$ cannot be read off the model** (**expectation**). A model that is wrong about rare evidence can be smooth there and confident.

## 7. Not covered

- Regularity is asked of $\kappa$ at the query. Which classes of models and wirings have it is open, and so is what coverage becomes when an answer of one factor is the evidence of the next ([[RQ-017 Uniform Answers Under Composition]]).
- Coverage by the training data. $\delta$ is the distance to the true law; how many samples give it, in which dimension, is a separate question.
- Evidence on a lower-dimensional set, such as an equation $g(x)=0$: the neighbourhood $|g|\le r$ is not a ball, and the limit depends on $g$, not only on its zero set. The bounds of §2 hold for it with $A=\{|g|\le r\}$, the rate does not follow.
- The first moment: all bounds need answers of bounded diameter. No network was trained.
