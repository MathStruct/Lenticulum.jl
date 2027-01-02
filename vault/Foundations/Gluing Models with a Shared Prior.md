#theorem #counterexample

> Two models that share a variable can be joined into one law exactly when they give it the same prior.
> The join divides once by that prior. If the priors differ, a posterior still supplies a likelihood after
> division by the prior of its own model, as long as the new prior stays inside the support of the old one.
> Around a cycle, agreement of neighbours is not enough.

> Sources: LP-127; *Hyper Markov Laws in the Statistical Analysis of Decomposable Graphical Models*, Lemma 2.5 (uniqueness of the Markov law with given marginals; the number as cited by Byrne & Dawid, arXiv:1403.5689, the paper itself was not read); *Consistent Families of Measures and Their Extensions* (the main theorem, read in the abstract only); code: `lean/Lenticulum/SharedPriors.lean`, `lean/Lenticulum/BeliefExchange.lean`.
>
> Bibliography: [[Bibliography#^dawid1993hyper|Dawid & Lauritzen 1993]] · [[Bibliography#^vorobev1962consistent|Vorob'ev 1962]]
>
> Theory (CT-ML wiki): [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

Everything in §1 to §4 is about finite sets and is proved in Lean, except where it says otherwise. §5 and §6 are not in Lean. The proofs were
not reviewed by another person or model. Another model read the definitions, the statements and this note (2026-12-31); its five corrections to the note are included.

## 1. The rule

The first model has the joint law $p(x,y)$, the second $q(y,z)$. Only $y$ is shared. Write $a(y)=\sum_x p(x,y)$ and $b(y)=\sum_z q(y,z)$ for the priors that
the two models give it. The **gluing** is

$$
w(x,y,z)=\frac{p(x,y)\,q(y,z)}{a(y)}\quad\text{if }a(y)>0,\qquad w(x,y,z)=0\quad\text{if }a(y)=0.
$$

> [!theorem] gluing along one shared variable
> 1. The laws $p$ and $q$ have a joint law with marginals $p$ and $q$ if and only if $a=b$ (`exists_joint_iff`).
> 2. If $a=b$, the gluing is such a law, and $x$ and $z$ are independent given $y$ (`glue_law`, `margXY_glue`, `margYZ_glue`, `condIndep_glue`).
> 3. It is the only one with this independence (`glue_unique`, `existsUnique_glue`).

^thm-gluing

**Zero mass.** The value 0 is forced: where $a(y)=0$, every nonnegative $w$ with the marginal $p$ vanishes (`eq_zero_of_margXY`). Conditional independence is written
$w(x,y,z)\,w(y)=w(x,y)\,w(y,z)$, so it asks for nothing at such a $y$.

**Independence is an assumption, not a consequence.** If $y$ takes one value only, two equal fair bits $x=z$ and two opposite ones have the same marginals (`not_unique_example`). Neither
model can tell them apart. Paired data can ([[Exchanging Beliefs Between Frozen Models]] §3).

**Incompatible marginals.** If one model takes a shared bit to be fair and the other gives it $(9/10,1/10)$, there is no joint law (`incompatible_example`).

## 2. When the priors differ

The formula can still be evaluated when $a\ne b$. Call $b$ **absolutely continuous** with respect to $a$, $b\ll a$, if $a(y)=0$ implies $b(y)=0$.

> [!theorem] exchanging the prior
> For two laws $p$ and $q$ the following are equivalent: the gluing is a law; its marginal on $(y,z)$ is $q$; $b\ll a$ (`glue_law_iff`, `margYZ_glue_iff`). In general
> $$
> \sum_z w(x,y,z)=\frac{p(x,y)}{a(y)}\,b(y),\qquad \sum_x w(x,y,z)=\begin{cases}q(y,z)&a(y)>0\\0&a(y)=0\end{cases}
> $$
> (`margXY_glue_eq`, `margYZ_glue_eq`). Here and in §3 a quotient by $a(y)$ is read as 0 where $a(y)=0$. Its numerator is 0 there too, so it is $0/0$, and Lean's division gives 0.

^thm-exchange

So the second model is kept, and of the first only the conditional $p(x\mid y)$. This is a decision: the denominator $a$ replaces the prior of $p$ by the one of $q$. In the example of the two
bits it gives a law that agrees with $q$ and no longer with $p$. Dividing by $b$ instead keeps $p$, if $a\ll b$. The mass that is lost if $b\not\ll a$ is that of $b$ on the states with $a(y)=0$.

## 3. When a posterior supplies a likelihood

Let $x$ and $z$ be observations with positive probability in their models. Then (`glue_eq_fused`)

$$
w(x,y,z)=p(x)\,q(z)\cdot\frac{p(y\mid x)}{a(y)}\cdot q(y\mid z).
$$

The posterior of the first model, divided by **the prior it was formed under**, enters as a likelihood of $y$. The posterior of the second enters as it is, and brings the prior $b$. What this needs:

| condition | without it |
|---|---|
| the prior $a$ of the sending model is known, and divided out once | the prior is counted again: $p(x,y)\,q(y,z)=a(y)\,w(x,y,z)$ (`mul_eq_prior_mul_glue`), with numbers in `echo_example` |
| $b\ll a$ | the likelihood need not be determined where $a(y)=0$ (`likelihood_undetermined`, below) |
| $p(x\mid y)$ is the same in the joint world | an assumption about the world; the two laws cannot show it when $a\ne b$ |
| $x$ and $z$ are independent given $y$ in the joint world | another joint law with the same marginals may be the right one (`not_unique_example`) |
| no observation is used twice: the second posterior was formed without $x$ | the evidence of $x$ is counted twice (example below) |

For the second row take two channels from $y$ to $x$: under both, $y=0$ gives $x=0$, and $y=1$ gives $x=0$ under the first and $x=1$ under the second. With the prior $(1,0)$ their joint laws are the same. Under a fair prior the
probability of $x=0$ is $1$ and $\tfrac12$. No processing of the first model recovers which one holds. An implementation should refuse here or ask for the likelihood itself.

The last two rows are separate conditions. Conditional independence does not say that the two sides hold different observations: if $x$, $y$ and $z$ are one fair bit, $x$ and $z$ are independent given $y$. It only says that an observation on both sides is determined by $y$, up to probability 0, because it is
independent of itself given $y$. Such a repetition changes no answer. Any other one can: let $x$ be a copy of a fair bit $y$ that is right with probability $9/10$, and let $z$ be the same observation $x$. After $x=z=0$ the formula gives $y=0$ the probability $81/82$, and the right answer is $9/10$. The two laws
$p$ and $q$ do not show that $z$ is $x$, so a composition has to track which observations each message contains. (This paragraph is not in Lean.)

If a model exposes a likelihood, nothing is divided. If it exposes only a posterior and its prior is unknown, the product is not defined by the two outputs.

## 4. Several shared variables, chains and cycles

**Two shared variables** are one shared variable with pairs as values. So the models must agree on the *joint* law of all that they share. Agreement on each variable is not enough: if the first model takes two shared fair bits to be equal and
the second takes them to be opposite, each bit is fair in both, and there is no joint law (`overlap_example`).

**A chain** needs nothing more: if neighbours in $x-y-z-v$ agree on the variable between them, gluing the first two and then the third gives a joint law with all three marginals (`chain_glue`).

**A cycle does.** Let three bits be fair, with $x=y$, $y=z$ and $x\ne z$. Each two of these laws agree on the bit they share, and there is no joint law (`cycle_example`). Even when there is one, dividing by each
shared prior does not give it. For $x=y$, $y=z$, $x=z$ three equal fair bits are a joint law, but

$$
\sum_{x,y,z}\frac{p(x,y)\,q(y,z)\,r(x,z)}{p(x)\,p(y)\,q(z)}=2
$$

(`cycle_formula`). One assumption that settles the cycle: let $p$ and $q$ give $y$ the same prior, $a=b$, and let $x$ and $z$ be independent given $y$. Then a joint law exists exactly when $r$ is the marginal $\sum_y w(x,y,z)$ of the gluing (`cycle_condIndep_iff`). The third model then adds nothing. Without $a=b$ there is none, whatever $r$ is (§1): for
$p=\operatorname{diag}(\tfrac12,\tfrac12)$ and $q=r=\operatorname{diag}(\tfrac9{10},\tfrac1{10})$ the formula still has the marginal $r$.

## 5. General measures (not in Lean)

Let $X,Y,Z$ be measurable spaces, $P$ a probability measure on $X\times Y$ and $Q$ one on $Y\times Z$, with marginals $a$ and $b$ on $Y$.

> [!proposition] gluing with a conditional law
> Suppose $P(dx,dy)=a(dy)\,\kappa(y,dx)$ for a Markov kernel $\kappa$; it exists if $X$ is standard Borel. If $a=b$, then $W(dx,dy,dz)=Q(dy,dz)\,\kappa(y,dx)$ has the marginals $P$ and $Q$, and it is the only law with
> these marginals under which $x$ and $z$ are independent given $y$.
>
> > [!proof]
> > $\kappa(y,\cdot)$ has mass 1, so the marginal on $(y,z)$ is $Q$. Integrating over $z$ gives $a(dy)\,\kappa(y,dx)=P$. Under $W$ the conditional law of $x$ given $(y,z)$ is $\kappa(y,\cdot)$, which depends on $y$ only: this is the
> > independence. Conversely, under a law with the marginal $P$ and the independence, the probability of $x\in A$ given $(y,z)$ is $\kappa(y,A)$ almost surely. With the marginal $Q$ this fixes the law on all products $A\times B$, $B\subseteq Y\times Z$, and these
> > generate the σ-algebra and are closed under intersection. $\square$

^prop-gluing-measures

- **Densities.** If $P$ and $Q$ have densities $p,q$ relative to products of σ-finite measures, $W$ has the density $p(x,y)\,q(y,z)/a(y)$ where $0<a(y)<\infty$, and 0 elsewhere. The set that is left out has mass 0 under $a$.
- **Absolute continuity.** The kernel is determined only up to a set of mass 0 under $a$. With another prior $b$ the law $Q(dy,dz)\,\kappa(y,dx)$ is therefore determined by $P$ and $Q$ if $b\ll a$. If not, it can depend on the version of $\kappa$ (not always: if $X$ has one point there is only one kernel). Then something outside the joint law has to choose the version, for example a continuous density.
- **Hard evidence.** A clamp $y=y_0$ is the prior $\delta_{y_0}$. It is not absolutely continuous with respect to a prior without atoms. So a posterior of a continuous model can be used at a clamped value only through such a choice.
- **Supports are not enough in general.** The Cantor distribution has its support inside $[0,1]$ and is not absolutely continuous with respect to the uniform law there. The condition is $b\ll a$. It can be read off the supports in these cases (in a second countable space, where the support has full measure): on a finite or countable discrete set, $b\ll a$ says that the support of $b$ lies in that of $a$;
  if both laws have densities relative to one reference measure and the density of $a$ is positive almost everywhere on its support, it is enough that the support of $b$ lies in that of $a$; two Gaussians with invertible covariances are always absolutely continuous with respect to each other, and with singular covariances exactly if their supports, two affine subspaces, are equal. For a
  learned model it has to be known that it has such a density.
- A finite likelihood ratio $b/a$ can still have infinite variance as an importance weight. This note says nothing about that.

## 6. Overlapping interfaces in general (not in Lean)

For more than three models let each know a set of variables, and let each two agree on the joint law of all variables they share.

- **Trees.** If the sets can be put on a tree such that each variable occupies a connected part, gluing along the edges gives a joint law: each step is §1 with all variables shared with the part already built, and those lie in the neighbour. Conversely a law from a factor graph without cycles is the product of its
  factor marginals over the powers of the variable marginals. That is in Lean (`junction_tree`, [[Bethe Free Energy]]), the general gluing along a tree is not.
- **Without a tree** it depends on the laws. Vorob'ev's theorem says for which systems of sets agreement always suffices: exactly for those he calls regular. The three pairs of a triangle are not such a system, by `cycle_example`.
- **What a cycle needs** is one of these, and each is a decision of the modeller: one model for all variables of the cycle, whose marginals are the given laws; or a check that a joint law exists, which on finite sets is a linear feasibility problem, and then a rule that chooses one; or a law that is dropped or
  weakened until the rest forms a tree. A fixed point of belief propagation is none of them: its beliefs agree on every shared variable, and `cycle_example` shows that such beliefs need not come from a law.

## 7. What a composition has to declare

For I56 and F64, from the above: which variables are shared, as one joint interface; whether a message is a likelihood, a posterior or a joint law; the prior a posterior was formed under, and where it is 0; which prior the result should have; and which observations each side has already used. Refuse if a prior is missing, if
$b\not\ll a$, or if the interfaces close a cycle without one of the choices of §6. These are proposals, not implemented.

**Not checked.** How to test $a=b$ or $b\ll a$ from samples, how errors of $a$ spread where it is small, and the learned internal prior of [[implicit_factor]].

Related: [[Exchanging Beliefs Between Frozen Models]], [[Messages are Inversions]], [[Bethe Free Energy]], [[LP-127 Production readiness and compositional learning]], [[Backlog V Formal Verification]]
