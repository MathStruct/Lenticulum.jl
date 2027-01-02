#overview #theorem

> How far off is an observable of a composed graph when every factor is slightly wrong? Where the relations meet transversally in an isolated answer, each factor has a gain, and one sparse transposed solve computes it (backlog V126).
> At contact of order $k\ge2$ no gain exists for the coordinate along the contact, though one can for a flatter observable, and at even contact the answer itself can vanish. Between the two the estimator says "unknown". Each statement below is marked as proved in Lean, argued by hand, measured or expected.

> Sources: original to this vault; the contact bound is [[Relation and Clock Experiments#^prop-contact|F21]], the certificate for linear readouts [[RQ-021 Observable Stability with Latent Variables#^prop-append|RQ-021]]. No literature was searched for this note. Code: `lean/Lenticulum/ObservableGain.lean`, `lean/Lenticulum/ApproximateContact.lean`, `bench/observable_gain.jl`.

## 1. Three errors

The state $w$ holds all variables that are not clamped, the shared interfaces included. For every factor $i$ there are three residuals:

- $F_i$, the true relation, with a true answer $w^*$: $F_i(w^*)=0$ for all $i$;
- $M_i$, the fitted model;
- $N_i$, what the inference scheme solves in place of $M_i$, for example after a truncation or a collapsed message.

The solver returns some $w$. Then

$$
M_i(w^*)-M_i(w)=\underbrace{M_i(w^*)-F_i(w^*)}_{\text{model}}+\underbrace{N_i(w)-M_i(w)}_{\text{inference}}+\underbrace{(-N_i(w))}_{\text{solver}}.
$$

**Proved in Lean** (`error_split`). It is an identity, with no linearisation, and shows where each error has to be known: the model error at the true answer, the other two at the returned state. The last two can
be computed. The model error cannot; a bound for it has to come from outside, from validation or from the fitting problem.

**Assumption.** The three errors are additive in the residuals. An inference scheme that does not solve equations of this form (a sampler, a mixture that loses a component) is not covered.

## 2. The gain

Let $A_i$ be the derivative of $M_i$ at $w$ and $C$ that of the observable $h$. A *certificate* is a family of maps $W_i$ with $\sum_iW_iA_i=C$, up to a defect $\eta$. The gain of factor $i$ is $\|W_i\|$.

> [!proposition] error of an observable
> Let $\delta_i$ bound the three errors of factor $i$ together and $\delta=(\sum_i\delta_i^2)^{1/2}$. Let $\|v\|\le K(\sum_i\|A_iv\|^2)^{1/2}$ for all $v$. Suppose that for $v=w^*-w$ the linearisation errors $\rho_i$ of the $M_i$ satisfy
> $(\sum_i\|\rho_i\|^2)^{1/2}\le\Lambda\|v\|^2$ and $\sum_i\|W_i\|\|\rho_i\|\le L\|v\|^2$, and that of $h$ is at most $L_0\|v\|^2$. If $\|w^*-w\|\le\rho$ with $2K\Lambda\rho\le1$, then
>
> $$
> \|w^*-w\|\le r:=2K\delta,\qquad \|h(w^*)-h(w)\|\le\sum_i\|W_i\|\,\delta_i+\eta r+(L_0+L)r^2 .
> $$

^prop-observable

**Proved in Lean** (`certified_bound`; with separate sums for the three errors `observable_error`, and with signs `observable_signed`). It bounds the answers within $\rho$. It does not say that there is one.

**Two relations.** Let $r_1,r_2$ be residuals on a shared state, continuously differentiable near a common point $w_0$, with the derivatives $A_1,A_2$ there, each onto. (Lean asks for a little less, a *strict* derivative at $w_0$. A derivative at $w_0$ alone is not enough: $x+x^2\sin(1/x^2)$ has the derivative 1 at 0 and no gain near it.) The relations are *transversal* there if $\ker A_1+\ker A_2$ is the whole space, and the answer is
*isolated to first order* if $\ker A_1\cap\ker A_2=0$. **Proved in Lean**, in finite dimensions:

- Transversality means that $(A_1,A_2)$ is onto (`transversal_iff`), isolation that it is injective (`isolated_iff`). With as many equations as unknowns they agree (`isolated_iff_transversal`).
- If the answer is isolated to first order and $h$ is continuously differentiable near $w_0$, there are $W_1,W_2$ such that for every $\varepsilon>0$ all $w,w'$ close to $w_0$ satisfy (`composition_gain`)

$$
\|h(w)-h(w')\|\le(\|W_1\|+\varepsilon)\|r_1(w)-r_1(w')\|+(\|W_2\|+\varepsilon)\|r_2(w)-r_2(w')\| .
$$

- For the stacked residual with an invertible derivative $A$ the constant is right: the gain is $\|CA^{-1}\|$, and no smaller number will do (`local_gain_le`, `le_local_gain`).
- A linear observable has a certificate exactly if it is constant along $\ker A_1\cap\ker A_2$ (`exists_certificate_iff`). So an observable can have a first-order gain where the state is not determined. The nonlinear bounds above do need the state.
- Transversality alone does not give every observable a gain: $r_1=x$ and $r_2=y$ in three dimensions are transversal and say nothing about $h=z$.
- If the relations are transversal, small constant shifts of both residuals leave an answer nearby (`answers_persist`).

**Two readings of the gain.** Both **proved in Lean**:

- In a chain, where $r(y)$ fixes the interface and $s(y,z)$ then fixes $z$, the gain of the first factor is at most the product of the local ones, $\|CT^{-1}\|\|S\|\|R^{-1}\|$ (`chain_certificate`).
- For two graphs $y=f(x)$ and $y=g(x)$ with the slopes $a$ and $b$ the observable $x$ has the gain $1/|b-a|$ for each of them, and none if $a=b$ (`graph_certificate_iff`). Each graph alone answers $y$ from $x$ with error gain 1. So the gain
  belongs to the pair, as the order of contact does.

## 3. Does the answer still exist?

**Proved in Lean** (`exists_answer`): if the *true* relations differ from an invertible linearisation $A$ by a map with the Lipschitz constant $c$ on the ball of radius $\rho$ around $w$, $K$ bounds $A^{-1}$, $Kc<1$ and
$K\|F(w)\|\le(1-Kc)\rho$, there is exactly one true answer in the ball. This asks for closeness of derivatives, which an error bound on values does not give.

**Hand argument**, with values only: let the state space have finite dimension, $A$ be square, and the true relations be continuous, on the whole ball of radius $r=2K\delta$ about $w$. Here $\delta_i$ has to be more than in
§2: a bound of the model error $\|M_i(x)-F_i(x)\|$ at *every* $x$ of that ball, plus the inference and the solver error. $\Lambda$ has to hold on the ball too. If
$4K^2\Lambda\delta\le1$, the ball contains a true answer. For the map $T(x)=w-A^{-1}(F(x)-A(x-w))$ has its fixed points at the answers. The bracket is the sum of the model error at $x$, of $M(w)$ and of the
linearisation error, so its norm is at most $\delta+\Lambda r^2$, and $\|T(x)-w\|\le K(\delta+\Lambda r^2)\le2K\delta=r$. $T$ maps the ball into itself and Brouwer's theorem gives a fixed point. It need not be the only one. With the model error
known at one point only the conclusion is false: $M=N=x$ near 0, bent to $M(1)=0$, and $F=1-x$ agree at the answer $x=1$, and with $w=0$, $\delta=0.1$ the ball of radius $0.2$ has no answer. Mathlib,
in the version used here, has no Brouwer theorem that a search for the name finds.

## 4. Contact of order $k$

At contact the derivatives of $f$ and $g$ agree and $1/|b-a|$ is infinite. The failure is not one of the method:

> [!proposition] no gain at contact
> Let $|f(x)-g(x)|\le m|x-x_0|^k$ near $x_0$, and let the observable satisfy $|h(x)-h(x_0)|\ge a|x-x_0|^j$ there with $a>0$ and $j<k$. Then for every $B$ and every $r>0$ there are a shift $s$ with $|s|<r$ and a point $x\ne x_0$ with
> $|x-x_0|<r$ and $f(x)-s=g(x)+s$, at which $|h(x)-h(x_0)|>B|s|$.
>
> > [!proof]
> > Every point $x$ becomes a common point if half of $f(x)-g(x)$ is taken from $f$ and added to $g$. That shift is at most $m|x-x_0|^k$, and the observable has moved by at least $a|x-x_0|^j$. The ratio grows without bound as $x\to x_0$. $\square$

^prop-no-gain

**Proved in Lean** (`no_gain_of_contact`; `no_gain_power` for $y=x^n$ and $y=0$, $n\ge2$). Three things go with it:

- **The other direction.** If $|f-g|\ge m|x-x_0|^k$ and $|h-h(x_0)|\le a|x-x_0|^k$, errors of $\delta$ in both relations move $h$ by at most $(2a/m)\delta$ at every common point that is left (`gain_of_contact`, Lean). So contact
  removes the gain of the coordinate along the contact and not of an observable that is as flat as the contact.
- **The power law.** For that coordinate the error is at most $(2\delta/m)^{1/k}$, which is F21 (`abs_sub_le_of_common`, Lean).
- **Lost answers.** If $f-g\ge0$ the same shift with the other sign leaves no common point, for every $\delta>0$ (`no_common_point`, Lean). Then no bound on "the answers that are left" helps.

## 5. A sparse estimator

For scalar factors, a linear observable $c^\top w$ and the sparse Jacobian $J$ of the model at the returned state:

1. Factorise $J$. One transposed solve $J^\top\lambda=c$ gives all gains $|\lambda_i|$ at once, and $\eta=\|c-J^\top\lambda\|$ is computed, not assumed.
2. Estimate $\sigma_{\min}(J)$ by inverse iteration. This is always too large. Therefore take a smaller $\tau$ and test whether $J^\top J-\tau^2I$ has a Cholesky factorisation. If so, $K=1/\tau$ is a bound (`sq_mul_le_of_gram`, Lean).
3. If factor $i$ has $|\rho_i|\le l_i\|v_i\|^2$ on its own states $v_i$, then with the maximum over the states $j$ and the sums over the factors that hold $j$, that is, whose *model* contains $j$, also where the derivative in $j$ vanishes at $w$ (**hand argument**: $\|v_i\|\le\|v\|$, and exchange the sums)

$$
\Lambda=\max_j\Big(\sum_{i\ni j}l_i^2\Big)^{1/2},\qquad L=\max_j\sum_{i\ni j}|\lambda_i|\,l_i .
$$

4. If $4K^2\Lambda\delta\le1$, report $\sum_i|\lambda_i|\delta_i+\eta r+Lr^2$ with $r=2K\delta$, valid for the answers within $\rho=1/(2K\Lambda)$.

**The gain is unknown** when $J$ is singular to working precision, when $\sigma_{\min}^2$ is not above the rounding level of $J^\top J$, or when $4K^2\Lambda\delta>1$. The third case includes everything too close to contact for the given errors. The
estimator needs the numbers $l_i$ and the model errors from outside. If either is missing the answer is "unknown" as well, or a first-order estimate without a guarantee.

The arithmetic is floating point. The script subtracts a heuristic allowance for rounding from $\tau^2$; nothing here is a rigorous enclosure.

## 6. Measurements

`julia bench/observable_gain.jl` (standard library only, fixed seeds, about 30 s on 4 shared cores, 2026-12-31). Factors $a_i^\top w+\beta_i\sin(b_i^\top w)-d_i$ on two to four states, chains, trees and grids with extra loops, 40 graphs per
row; one of the grids with $n=400$ and $\epsilon=10^{-2}$ was skipped, since Newton's method found no answer of the scheme's equations. A selection of the rows: Model, inference and solver errors are all of size $\epsilon$. The observable is one state in the middle.

| graph | $n$ | $\epsilon$ | certified | $K\sigma_{\min}$ | bound over the worst error found, median (largest) | $\lVert c\rVert\,2K\delta$ over the same |
|---|---|---|---|---|---|---|
| chain | 25 | $10^{-2}$ | 35/40 | 1.04–1.34 | 1.24 (1.98) | 18 |
| chain | 100 | $10^{-2}$ | 4/40 | 1.02–1.05 | 2.40 (3.09) | 30 |
| chain | 400 | $10^{-2}$ | 0/40 | – | – | – |
| chain | 400 | $10^{-4}$ | 39/40 | 1.04–1.05 | 1.35 (3.66) | 150 |
| chain | 400 | $10^{-6}$ | 40/40 | 1.04–1.05 | 1.00 (1.03) | 152 |
| tree | 400 | $10^{-4}$ | 40/40 | 1.03–1.35 | 1.10 (1.74) | 95 |
| grid | 100 | $10^{-4}$ | 40/40 | 1.05–1.31 | 1.05 (1.81) | 38 |
| grid | 400 | $10^{-4}$ | 30/40 | 1.02–1.05 | 1.38 (2.30) | 102 |

- **Against the dense reference.** The gains agree with the dense inverse to a relative $5\cdot10^{-16}$, and $K\sigma_{\min}\ge1$ in every case.
- **Against true answers.** No bound was violated: 4015 answers of true relations, random and with the worst constant signs of the model error, and for each certified graph two more with the worst signs of all three errors. Each lay within $2K\delta$ of the
  returned state. For small errors the bound is attained to the digits shown.
- **The refusals are cautious.** Of the 276 refusals 275 had a first-order estimate within a factor 2 of the errors found, or above them. The condition uses the Euclidean norm $\delta$, which grows like $\sqrt n$ for errors of a fixed size, so a long
  graph is refused for errors that never meet. The gain itself does not grow in this way.

**Towards contact.** $y=x^2$ and $y=c$, each known up to $\delta=10^{-4}$, behind a chain of 20 factors; the observable is $x$.

The worst error is taken over all shifts that leave an answer, for the answer $+\sqrt c$.

| $c$ | gain | $4K^2\Lambda\delta$ | bound | worst error | answers left by the full shift down |
|---|---|---|---|---|---|
| $10^{-2}$ | 5.0 | 0.08 | 1.06e-3 | 1.0e-3 | 2 |
| $10^{-3}$ | 15.8 | 0.76 | 4.9e-3 | 3.3e-3 | 2 |
| $3\cdot10^{-4}$ | 28.9 | 2.5 | unknown | 7.3e-3 | 2 |
| $2\cdot10^{-4}$ | 35.4 | 3.7 | unknown | 1.4e-2 | 1 |
| $10^{-4}$ | 50.0 | 7.4 | unknown | 1.0e-2, at half the shift down | 0 |
| 0 | none | – | unknown | 1.4e-2, upwards only | 0 |

The verdict changes before answers are lost. At exact contact of order 2, 3 and 4 the Jacobian is singular and the verdict is "unknown" for both $x$ and $x^k$, although $x^k$ keeps the gain 1: the estimator sees first derivatives only.

**A vanishing derivative** (found by the review of PR 298). 35 factors $x_i+\sin y-1$ and $y-\pi/2$, at the answer, where no factor $x_i$ has a derivative in $y$; the observable is $\sum_ix_i$, and the last factor is wrong by $e$. The first version
of the script read the states of a factor off the Jacobian and lost the curvature in $y$.

| $e$ | true error | bound, states from the model | bound, states from the Jacobian |
|---|---|---|---|
| 0.1 | 0.1749 | unknown | 0.0222, wrong |
| 0.05 | 0.0437 | 0.1939 | 0.0055, wrong |
| 0.01 | 0.0017 | 0.0078 | 0.0002, wrong |

The script keeps this as a control, and tests $\Lambda$ and $L$ on the random graphs against the linearisation errors of random steps. The graphs of the first table have no vanishing derivative, and their numbers did not change.

**Cost.** The gain with $K$ takes about as long as one to four factorisations of $J$: 0.2 s for a chain with $10^5$ states and 0.3 s for a grid with $4\cdot10^4$, a few runs on a shared machine.

## 7. Expected, not shown

- The refusals of long graphs should become fewer if $K\delta$ is replaced by a bound for each state, from a weight vector for $|J^{-1}|$ as in [[Compositional Inference and Optimisation]] §6. Not tried.
- For [[RQ-010 Composing Solver Guarantees]]: gains add up over the factors, but the $\lambda_i$ change when a factor is added. A summary of a component that gives its gains for every surrounding graph would need the
  derivative at the boundary, its curvature and its error budget. That these three suffice is a conjecture.
- For [[RQ-017 Uniform Answers Under Composition]]: a uniform rate over all queries needs $K$ and $\Lambda$ uniformly, hence a distance from contact over the whole set of queries. Nothing here gives it.

## 8. Not covered

No trained model: the errors were made by hand with known bounds. No nonlinear observable in the script, no clamped query that moves, no contact along a curve, no factors with several rows. The Jacobian is square; with redundant factors the
error bound still holds, but the script does not handle them and an answer need not exist. States that are not isolated belong to [[RQ-021 Observable Stability with Latent Variables]].
