#theorem #derivation

> A single scalar function can approximate all the answers of a relation in several query directions. Compactness suffices for the graph. For uniform control of individual answers we need to know how the fibres change when a query moves.

> Sources: original derivations for this vault. The only network hypothesis is uniform density as in Pinkus, *Approximation Theory of the MLP Model in Neural Networks*, Theorem 4.1 (order zero). Compare [[Universal Approximation for Implicit Diffusion Learners]] for stable roots. `bench/adversarial/formulas.jl` checks the bound of §5 on random tables.
>
> Bibliography: [[Bibliography#^pinkus1999mlp|Pinkus 1999]]
>
> Theory (CT-ML wiki): [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## 1. Which answers are close?

A polarity $P$ splits a compact product of Euclidean boxes $Z$ into queried coordinates $X_P$ and free coordinates $Y_P$. Use the maximum norm throughout. Let $R\subseteq Z$ be nonempty and closed. Write

$$
D_P=\pi_P R,\qquad R_P(x)=\{y:(x,y)_P\in R\}.
$$

Work over $x\in D_P$. Outside it, detecting that there is no answer is a separate task. For nonempty compact sets put

$$
d_H(A,B)=\max\{\sup_{a\in A}d(a,B),\sup_{b\in B}d(b,A)\}.
$$

The graph metric allows moving the query. A caller who clamps $x$ cannot make that move. For a finite set of polarities we therefore also report

$$
\max_P\sup_{x\in D_P}d_H(R_P(x),S_P(x)).
$$

This directed choice of query domains ignores any extra queries admitted by $S$. It need not be a metric on all relations. Report false feasibility separately.

## 2. A single sublevel set

> [!theorem] one sublevel set for several polarities
> Suppose scalar networks are uniformly dense in $C(Z)$. For every $\epsilon>0$ there is one network $u$ whose accepted set $S=\{z:u(z)\le\epsilon\}$ satisfies
>
> $$
> R\subseteq S\subseteq\{z:d(z,R)\le2\epsilon\}.
> $$
>
> If the fibres in polarity $P$ are Hausdorff-continuous on $D_P$, put
>
> $$
> \omega_P(r)=\sup_{\substack{x,x'\in D_P\\\|x-x'\|\le r}}d_H(R_P(x),R_P(x')).
> $$
>
> For that same network,
>
> $$
> \sup_{x\in D_P}d_H(R_P(x),S_P(x))
> \le 2\epsilon+\omega_P(2\epsilon).
> $$
>
> > [!proof]
> > The triangle inequality makes $d(\cdot,R)$ 1-Lipschitz. Choose $u$ within $\epsilon$ uniformly of this function. On $R$ we have $u\le\epsilon$. On $S$ we have $d(\cdot,R)\le u+\epsilon\le2\epsilon$. This proves both inclusions and the graph bound.
> >
> > Fix an accepted $(x,y)_P$ with $x\in D_P$. Compactness gives a nearest $(x',y')_P\in R$. Both coordinate errors are at most $2\epsilon$. Thus
> >
> > $$
> > d(y,R_P(x))\le\|y-y'\|+d(y',R_P(x))
> > \le2\epsilon+\omega_P(2\epsilon).
> > $$
> >
> > The opposite directed error vanishes by inclusion. Uniform continuity on compact $D_P$ gives $\omega_P(r)\to0$. Take the maximum over finitely many polarities. $\square$

^thm-sublevel

In Lean: `accepted_bounds`, `fibre_error_le` and, for all polarities at once, `exists_accepted_of_continuous` in `lean/Lenticulum/RelationApproximation.lean`. There $K\supseteq R$ can be any set on which the density holds.

A Lipschitz fibre map with constant $L$ yields $2(1+L)\epsilon$. The fold $x=y^2$ on $[-1,1]$ in $y$ gives $\omega(r)\le\sqrt r$ in the inverse direction since $|\sqrt x-\sqrt{x'}|\le\sqrt{|x-x'|}$. Both branches merge at zero. No regular inverse is required. A constant Cantor fibre has $\omega=0$ despite infinitely many components.

For a **single** polarity one can instead learn $d(y,R_P(x))$ on $D_P\times Y_P$. Its change is bounded by $\|y-y'\|+d_H(R_P(x),R_P(x'))$, so the same proof gives $2\epsilon$ directly. That target depends on the polarity.

## 3. When does thickening work?

> [!proposition] when the fibres vary continuously
> For compact $R$, Hausdorff continuity of the fibres is equivalent to the projection $R\to D_P$ being open in the relative topologies.
>
> > [!proof]
> > If the fibres vary continuously, each relative neighbourhood of $(x,y)$ contains a point over every sufficiently close $x'$ in $D_P$. Its projection contains a neighbourhood of $x$. Conversely, if the projection is open, cover the fibre at $x$ by finitely many balls of radius $\eta/2$ centred on it. Each ball meets every sufficiently nearby fibre by openness applied to the inverse image of the ball under the free-coordinate projection. This bounds the directed distance from the old fibre to the new by $\eta$. For the reverse direction, a sequence of nearby fibres with points staying $\eta$ away would have a convergent subsequence in $R$ with limit in the old fibre, a contradiction. $\square$

^prop-open-projection

In fact uniform fibre convergence of the **full** closed $r$-neighbourhoods $R^r$ as $r\downarrow0$ also implies the criterion. For $\|x-x'\|\le r$, $R_P(x')\subseteq (R^r)_P(x)$. Apply the uniform bound and interchange the two queries. This converse concerns thickening. An exact symbolic representation may handle discontinuities.

For example take $R=([-1,1]\times\{0\})\cup\{(0,1)\}$. Its $r$-neighbourhood contains $(r/2,1)$ for $0<r<1$, yet the true answer there is just zero. Graph error vanishes while the worst fibre error stays at least one (in the maximum metric it is $1 + r$ at $x = r/2$, and tends to one). In Lean: `fibresContinuous_iff_isOpenMap`, `fibresContinuous_of_thickening`, `thickening_fails`.

## 4. What survives composition?

Take finitely many closed constraints $R_i$ on coordinate subsets of a compact product. Pull them back to that product. Replace each by an outer approximation as in §2 with errors tending to zero. Let $C$ be their intersection and $C_n$ the approximate intersection.

If $C$ is nonempty then $C_n\to C$ in Hausdorff distance. Indeed $C\subseteq C_n$. A sequence of points in $C_n$ bounded away from $C$ would have a convergent subsequence satisfying every exact constraint, a contradiction. If $C$ is empty the same argument gives eventual infeasibility. Projecting out private variables cannot increase the graph error because coordinate projection is 1-Lipschitz. Apply §2's nearest-point argument to the projected composite if its fibres are continuous. Individual continuity alone gives no such guarantee. For instance the answers $\{0,1\}$ and $\{0,1-|x|\}$ both vary continuously on $[-1,1]$, but they meet in the relation $R$ at the end of §3, and the intersection of their neighbourhoods keeps a fibre error of at least one. In Lean: `tendsto_composite`, `eventually_composite_eq_empty`, `tendsto_fibre_composite`, `composition_fails`.

Tangency spoils a linear rate. Intersect $y=0$ with $y=x^2$ using vertical tolerances $\delta$. Then $|x|\le\sqrt{2\delta}$, attained at $y=\delta$. Measurements and other orders of contact: [[Relation and Clock Experiments]] §1. Compare [[RQ-017 Uniform Answers Under Composition]].

For a compact group acting on the free coordinates, [[Universal Approximation Modulo Latent Symmetries]] gives the corresponding orbit metric and a stronger result for smooth minimum orbits.

## 5. What is still missing?

The positive part $\max(0,u-\epsilon)$ turns the accepted set into an exact zero set. Its flat interior defeats any regular-root guarantee. The theorem supplies neither a sampler nor an algorithm to enumerate components. A model restricted to a particular diffusion potential must separately establish the density hypothesis. See [[Latent Variables and Identifiable Answers]] for singular derivatives.

Mass also matters. On the same two branches, swapping probabilities $0.99$ and $0.01$ leaves every support test unchanged. For a finite joint table $p$ and approximation $q$ with total variation error $\delta$, each query event $A$ with $p(A)\ge m>\delta$ satisfies

$$
\operatorname{TV}(p(\cdot\mid A),q(\cdot\mid A))\le \delta/m.
$$

Divide by the larger of $p(A)$ and $q(A)$: [[Relation and Clock Experiments#^prop-conditional|proof]], where a swap of the weights attains the bound. Until 2026-12-24 this note had $2\delta/m$; that weaker form is the one in Lean, for any two finite measures: `cond_real_sub_le` in `lean/Lenticulum/ConditionalVariation.lean`. This controls all positive-mass queries above the cutoff at once. Point conditioning on continuous variables requires different assumptions, as in [[RQ-018 Compatible Conditional Measures]].
