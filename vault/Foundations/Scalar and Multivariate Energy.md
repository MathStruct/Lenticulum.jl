#definition #theorem #design

> **This note is Lenticulum's own contribution, not the paper's.** AutoBayes has one
> $[0,\infty]$-valued energy. We keep two, and adapt the chain rule accordingly.
> Here is the construction, what is proved about it, and under which conditions.

> Sources: original to this vault (design and analysis; no single paper). §6 and §8 compare with Karwowski, Nielsen & Staton, *Compositional Information Geometry of Probabilistic Programs*, arXiv:2610.17886, 2026 (Definition 19, Theorem 2, Proposition 8, Example 1), and Perrone, *Markov Categories and Entropy*, IEEE Trans. Inf. Theory 70(3), 2024 (Corollary 4.7). Decision: [[L-ADR-0003 Pointwise energy and free energy are separate levels]].
>
> Bibliography: [[Bibliography#^karwowski2026compositional|Karwowski et al. 2026]] · [[Bibliography#^perrone2024entropy|Perrone 2024]]
>
> Theory (CT-ML wiki): [Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens) · [Fisher Information Metric](https://mathstruct.org/CategoryTheory-ML-Wiki/Fisher-Information-Metric) · [Natural Gradient](https://mathstruct.org/CategoryTheory-ML-Wiki/Natural-Gradient) · [Information Geometry of Probabilistic Programs](https://mathstruct.org/CategoryTheory-ML-Wiki/Information-Geometry-of-Probabilistic-Programs) · [Entropy in a Markov Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Entropy-in-a-Markov-Category)

**The results at a glance.** $\mathbf F$ is the vector loss, $\sigma$ the scalarisation, and $(y,b)$ a draw of the downstream inversion.

| claim | holds when | evidence |
|---|---|---|
| the vector losses obey the chain rule (§4) | the integrals exist | proof; Lean `Game.loss_comp`; random check |
| scalarising commutes with composing (§5) | the losses integrable, and $\sigma_c$ linear and continuous, or $\mathbf F^c$ almost surely constant in $(y,b)$ | proof; Lean for the linear case; random check |
| scalarising first gives at least as much (§5) | the losses integrable, $\sigma_c$ convex and continuous (at most as much if concave) | proof; Lean for the convex case; random check |
| the gap is $\tfrac12\operatorname{tr}(M\operatorname{Cov}\mathbf F^c)$ (§5) | $\sigma_c=\tfrac12\lVert\cdot\rVert_M^2$, finite second moment | Lean for $M=I$; random check |
| the gradients differ by the gradient of the gap (§6) | the sampling law fixed, derivative and mean exchangeable | derivation; random check |
| $\mathbb E[J^\top J]$ is the Fisher metric (§6) | components are regular conditional log-densities, mean under the model | derivation; random check |
| scalarisation is a (lax) morphism of games | not proved | [[RQ-015 Scalarisation Under Composition]] |

The random checks are in `bench/adversarial/formulas.jl`.

## 1. What the paper does, and what it costs

[Definition 20](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) types the energy as

$$l^c : X \times \llbracket c \rrbracket \times Y \longrightarrow [0,\infty]$$

and [Definition 22](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22) composes it by **addition**:

$$l^{dc}(x,a,y,b,z) = l^c(x,a,y) + l^d(y,b,z)$$

That composition law is precisely the statement that $([0,\infty], +, 0)$ is a commutative
monoid and $l$ is monoid-valued. Fine — but **addition is a lossy projection**. The moment
you add, you can no longer say:

- which factor contributed how much (per-factor loss attribution);
- *in which coordinates* a factor is wrong (the residual direction, not just its size);
- what the Jacobian of the residual is — and therefore no Gauss–Newton step, no Fisher
  metric, no implicit function theorem.

The last one is fatal for us, because [Definition 27](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#parameterized-statistical-games-and-their-gradients)
explicitly says the default semantics is gradient descent **with respect to the Fisher
information metric**, and because [[Implicit Learners|implicit inference]] is root-finding
on a vector residual. Both need the vector.

## 2. Energy spaces

> [!definition] energy space
> An *energy space* is a pair $(E, K)$ of a real topological
> vector space $E$ in which barycentres of the relevant measures exist, together with a
> closed convex cone $K \subseteq E$ with $K \cap -K = \{0\}$. $K$ induces the partial order
> $e \le e' :\Leftrightarrow e' - e \in K$. Energies take values in $K$.
>
> The **direct sum** is $(E_1 \oplus E_2,\; K_1 \oplus K_2)$, with unit $(0, \{0\})$.

The paper's case is $(\mathbb{R}, [0,\infty))$, and $(\mathbb{R}^k, \mathbb{R}^k_{\ge 0})$ is the
componentwise one. AutoBayes also allows the value $+\infty$. That is not a point of $E$, so here
energies are finite where the averages below are taken. The cone exists so that "energy is
non-negative" still means something and so that monotonicity of scalarisations is expressible. A
residual in $\mathbb{R}^k$ does not fit the definition: it is signed, and taking $K = \mathbb{R}^k$
(no order) violates $K \cap -K = \{0\}$. §8 says what changes for such an energy.

> [!definition] scalarisation
> A *scalarisation* of $(E,K)$ is a map
> $\sigma : E \to \mathbb{R}$ with $\sigma(0) = 0$, $\sigma(K) \subseteq [0,\infty]$, and
> $\sigma$ monotone for $\le_K$. It is **linear** if $\sigma \in K^*$ (the dual cone).
> Convexity is a separate hypothesis in §5. A linear scalarisation is convex, but a nonlinear
> one need not be: $\sqrt{x}$ is monotone and concave on the nonnegative half-line.

Two scalarisations do all the work:

| $\sigma$ | $E$ | reading |
|---|---|---|
| $\sigma_\lambda(e) = \langle \lambda, e\rangle$, $\lambda \in K^*$ | any | precision / temperature weighting; $\beta$-VAE; the $\rho$'s of [[ImplicitREDDiff]] |
| $\sigma_{\|\cdot\|}(e) = \tfrac12\|e\|_M^2$ | $\mathbb{R}^k$ | least squares on a residual; $M$ a precision matrix |

The second is a scalarisation in the wider sense of §8, for signed residuals. It is convex and
vanishes at zero, but it is not monotone on $\mathbb{R}^k$ for the componentwise order: $-1 \le 0$
while $\tfrac12 > 0$. On $\mathbb{R}^k_{\ge 0}$ it is monotone when $M$ has no negative entries.

## 3. The multivariate statistical game

> [!definition] multivariate statistical game
> A *multivariate statistical game*
> $c : X \multimap Y$ over an energy space $(E_c, K_c)$ consists of
>
> - a [[Inversions and Bayesian Lenses]] $(c, c')$,
> - a **vector energy** $\mathbf{l}^c : X \times \llbracket c \rrbracket \times Y \to K_c$,
> - a **vector entropy** $\mathbf{H}^c : \mathcal{P}X \times Y \to K_c$,
> - a scalarisation $\sigma_c : E_c \to \mathbb{R}$,
>
> with **vector loss** $\mathbf{F}^c : \mathcal{P}X \times Y \to E_c$
> $$\mathbf{F}^c(\pi, y) \;=\; \mathop{\mathbb{E}}_{(x,a)\sim c'_\pi(y)}\bigl[\mathbf{l}^c(x,a,y)\bigr] \;-\; \mathbf{H}^c(\pi, y)$$
> and **scalar loss** $F^c := \sigma_c \circ \mathbf{F}^c$.

Note the entropy is promoted to $E_c$ as well. It must be: otherwise $\mathbb{E}[\mathbf{l}] - H$
is a type error. In practice $\mathbf{H}^c$ is usually $H^c \cdot u$ for a fixed
$u \in K_c$ — the entropy is scalar but has to be told *which coordinate it regularises*.
That is not busywork: it is what lets you regularise one block of a factor and not another.

**The sign of the entropy.** Asking for $\mathbf{H}^c \in K_c$ is right for discrete latents, where the
entropy is nonnegative. A differential entropy can be negative, for example that of a narrow Gaussian,
and so can a negative log-density used as an energy. Then the values lie in $E_c$ only. Nothing in §4
and §5 uses the cone. The hypotheses there are integrability and, for the proposition, that $\sigma_c$ is
linear, convex or concave where the values lie, and continuous. What is lost is the reading "energies are nonnegative".

Recovering the paper: take $E_c = \mathbb{R}$, $K_c = [0,\infty)$, $\sigma_c = \mathrm{id}$.

## 4. The adapted chain rule

> [!definition] composition
> For $c : X \multimap Y$ over $E_c$ and $d : Y \multimap Z$
> over $E_d$, the composite $d \diamond c$ is over $E_{dc} := E_c \oplus E_d$, with
>
> $$\mathbf{l}^{dc}(x,a,y,b,z) \;=\; \bigl(\;\mathbf{l}^c(x,a,y),\;\; \mathbf{l}^d(y,b,z)\;\bigr)$$
> $$\mathbf{H}^{dc}(\pi,z) \;=\; \Bigl(\;\mathop{\mathbb{E}}_{(y,b)\sim d'_{c_*\pi}(z)}\bigl[\mathbf{H}^c(\pi,y)\bigr],\;\; \mathbf{H}^d(c_*\pi, z)\;\Bigr)$$
> $$\sigma_{dc}(e_c, e_d) \;=\; \sigma_c(e_c) + \sigma_d(e_d)$$

**The addition of Definition 22 has become a direct sum.** That is the entire change. The
entropy law is unchanged in shape — still averaged under the downstream inversion, still
evaluated at the pushforward prior — it just lands in a summand instead of being added in.

> [!theorem] multivariate chain rule
> $$\mathbf{F}^{dc}(\pi, z) \;=\; \Bigl(\;\mathop{\mathbb{E}}_{(y,b)\sim d'_{c_*\pi}(z)}\bigl[\mathbf{F}^c(\pi,y)\bigr],\;\; \mathbf{F}^d(c_*\pi, z)\;\Bigr) \;\in\; E_c \oplus E_d$$

^thm-multivariate-chain-rule

Three integrals are assumed to exist: that of $\mathbf{l}^c$ under the composite inversion, and those
of $\mathbf{l}^d$ and $\mathbf{H}^c$ under $d'_{c_*\pi}(z)$. The downstream entropy is a single value (proved in Lean, `Game.loss_comp`: [[Formal Verification in Lean]]).

> [!proof]
> Condition the upstream draw $(x,a)$ on the downstream draw $(y,b)$. They are in general
> dependent: $(x,a) \sim c'_\pi(y)$ depends on $y$, and on $b$ only through $y$. Componentwise linearity and the
> tower property give
> $$
> \mathbf{F}^{dc} = \mathop{\mathbb{E}}_{(x,a,y,b)}\bigl[\mathbf{l}^{dc}\bigr] - \mathbf{H}^{dc}
> = \Bigl(\mathop{\mathbb{E}}_{(y,b)}\bigl[\mathop{\mathbb{E}}_{(x,a)\mid(y,b)}[\mathbf{l}^c] - \mathbf{H}^c\bigr],\;\; \mathop{\mathbb{E}}[\mathbf{l}^d] - \mathbf{H}^d\Bigr)
> $$
> which is the claim. $\square$

Compare [Theorem 23](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22): same recursion, with $+$ replaced
by a pair. It is not a weaker theorem — it is the *same* theorem before the projection.

### Graded by the graph

Iterating, a graph $G$ of factors has

$$E_G \;=\; \bigoplus_{f \in \mathrm{Factors}(G)} E_f$$

**The total energy of a factor graph is a vector indexed by its factors**, and within each
factor by that factor's own residual coordinates. Per-factor loss attribution is not a
feature bolted on for logging; it is what the composite loss *is*, before you collapse it.

### Identities, brackets, and games side by side

In Lean: `lean/Lenticulum/GameCategory.lean`.

**The laws hold up to rewriting the latent space, and this changes no loss.** Write $c \cong c'$ if
$c'$ is $c$ with its latent variable replaced by a function of it, together with a linear equivalence of the
energy spaces that respects $\sigma$. The old latent variable has to be a function of the new one and the end points, for
every latent value. So $\cong$ has a direction: $c' \cong c$ need not hold. Then, if the energy of $c'$ is integrable, $\mathbf F$ is the same up to that equivalence, and $F$ is the same.

- $(e \diamond d) \diamond c \cong e \diamond (d \diamond c)$, by moving a bracket: $E_c \oplus (E_d \oplus E_e)$
  against $(E_c \oplus E_d) \oplus E_e$. The averaged entropies have to be integrable.
- $d \cong d \diamond \mathrm{id}$ and $c \cong \mathrm{id} \diamond c$, where $\mathrm{id}$ passes its input on, with
  zero energy and entropy. The second needs, for games, that the points of $Y$ are measurable (`MeasurableSingletonClass`). **This is not a renaming of the latent space.** The composite stores a second
  copy of $x$ (or of $y$) there, since every composition makes the shared variable latent. The new latent variable
  is a function of the old one *and the end point*. The other direction fails in general: the copy equals the end point only
  almost surely, and a latent value with another copy cannot be recovered. So the 2-cells of the
  bicategory that AutoBayes mentions have to see the end points; bijections of the latent spaces alone
  give no unit law.

The rewriting is preserved by composition on either side. For games, rewriting the second one needs $(y, b) \mapsto \mathbf H^c(\pi, y)$ to be measurable under the new
inversion of $d$ (`Game.whiskerRight`). The coherence laws hold for the lenses: pentagon, triangle, naturality of the bracket. They compare the maps from the old latent
space to the new one, which determine the maps back almost everywhere if the diagonal of the old latent space is measurable
(`lean/Lenticulum/GameCoherence.lean`). The unit laws remain one-directional, since the composite with an identity stores a second copy of an end point, so with
these rewritings as 2-cells they are not isomorphisms.

**Side by side**, $c \otimes d$ pairs energies and entropies and adds the scalarisations. Each inversion sees its
own marginal of the joint prior $\omega$. If both energies are integrable under these inversions,
$\mathbf F^{c \otimes d}(\omega, (y, y')) = \bigl(\mathbf F^c(\omega_X, y), \mathbf F^d(\omega_{X'}, y')\bigr)$. Composing
two such pairs is the same as pairing two composites, for every $\omega$ (for games, if the averaged entropies are integrable). Exact inversions stay
exact if $\omega$ is a product, and in general not otherwise: for two equal fair coins of which nothing is
observed, $c^\dagger \otimes d^\dagger$ answers with two independent coins. The error is a difference of mutual informations, with $\omega'$ the joint law of the
outputs: if both inversions are exact at their marginals,
$$
I(\omega) = I(\omega') + \mathrm{KL}\bigl(\text{true joint law} \,\Vert\, \text{joint law with the paired inversion}\bigr)
$$
(proved in Lean, `mutualInfo_eq_add` in `lean/Lenticulum/TensorInformation.lean`). So the pair is exact precisely when the outputs keep all the mutual
information of the inputs, if theirs is finite. For the two coins $I(\omega) = \log 2$ and $I(\omega') = 0$. This is why `TensorFactor` accepts
explicit independent products only.

## 5. When scalarisation commutes with composition

> [!proposition] scalarisation and composition
> Let $\sigma_{dc} = \sigma_c \oplus \sigma_d$ as above, and let $F^{dc}$ be the scalar loss
> that the recursion of Theorem 23 gives for the scalar losses $F^c$ and $F^d$. Assume that
> $\mathbf{F}^c$ and $\sigma_c(\mathbf{F}^c)$ are integrable under $d'_{c_*\pi}(z)$, and that $\sigma_c$ is
> continuous (automatic for a linear or a finite convex map on $\mathbb{R}^k$).
>
> 1. If $\sigma_c$ is **linear**, then $\sigma_{dc} \circ \mathbf{F}^{dc} = F^{dc}$: the
>    scalar chain rule of Theorem 23 holds exactly for this composite. For the further
>    coherence question see [[RQ-015 Scalarisation Under Composition]].
> 2. If $\sigma_c$ is **convex**, then $\sigma_{dc} \circ \mathbf{F}^{dc} \le F^{dc}$, with
>    $$
>    F^{dc}(\pi,z) \;-\; \sigma_{dc}\bigl(\mathbf{F}^{dc}(\pi,z)\bigr) \;=\;
>    \underbrace{\mathop{\mathbb{E}}_{(y,b)}\bigl[\sigma_c(\mathbf{F}^c)\bigr] - \sigma_c\Bigl(\mathop{\mathbb{E}}_{(y,b)}\bigl[\mathbf{F}^c\bigr]\Bigr)}_{\text{Jensen gap}} \;\ge\; 0
>    $$
> 3. If $\sigma_c$ is **concave** on a convex set containing the values of $\mathbf{F}^c$ and their mean,
>    the inequality of 2 is reversed.

^prop-scalarisation

> [!proof]
> $\sigma_{dc}(\mathbf{F}^{dc}) = \sigma_c\bigl(\mathbb{E}[\mathbf{F}^c]\bigr) + \sigma_d(\mathbf{F}^d)$
> by definition of $\sigma_{dc}$ and [[#^thm-multivariate-chain-rule]], while the scalar recursion gives
> $F^{dc} = \mathbb{E}[\sigma_c(\mathbf{F}^c)] + \sigma_d(\mathbf{F}^d)$. Subtract; the
> $\sigma_d$ terms cancel; linearity gives equality and Jensen gives the inequality,
> applied to $-\sigma_c$ in the concave case. $\square$

Parts 1 and 2 are proved in Lean, under the assumptions of the chain rule and these, for $\sigma_c$
continuous and, in part 2, convex on all of $E_c$ (`scalarLoss_comp_of_linear`, `scalarLoss_comp_le_of_convex`: [[Formal Verification in Lean]]).
A scalarisation that is neither convex nor concave can give either sign.

Linearity is sufficient for equality, not necessary. Equality also holds when $\mathbf{F}^c$ is
almost surely constant under the downstream inversion, for example when that inversion is a point
mass. For a strictly convex $\sigma_c$ this is the only case. Equality for *every* downstream
law forces $\sigma_c$ to be affine, hence linear since $\sigma_c(0)=0$ ([[RQ-015 Scalarisation Under Composition]]).

**What this does not say.** Part 1 is an equality of losses for one composite. An earlier version
called scalarisation a *strict morphism of games*, and *lax* in the convex case. That needs more:
comparison maps with their direction, and unit and regrouping laws for them, which are not proved
([[RQ-015 Scalarisation Under Composition]]). The laws of §4 are about composites of games; they say nothing about
these maps. Below, "laxness" means the size of the gap.

**The only place the two chain rules can disagree is $\sigma(\mathbb{E}[\cdot])$ versus
$\mathbb{E}[\sigma(\cdot)]$** — i.e. the expectation over the *downstream* inversion. Nowhere
else. That is a tight and checkable statement.

### The gap, computed

For $\sigma_c = \tfrac12\|\cdot\|^2$ on $E_c = \mathbb{R}^k$ the Jensen gap is exactly a
variance:

$$F^{dc} \;=\; \sigma_{dc}\bigl(\mathbf{F}^{dc}\bigr) \;+\; \tfrac12 \operatorname{tr}\operatorname{Cov}_{(y,b)\sim d'_{c_*\pi}(z)}\bigl(\mathbf{F}^c(\pi,y)\bigr)$$

This needs a finite second moment of $\mathbf{F}^c$ (`jensenGap_sq_norm` in Lean). For $\sigma_c = \tfrac12\|\cdot\|_M^2$ with $M \succeq 0$ it is
$\tfrac12\operatorname{tr}\bigl(M\operatorname{Cov}(\mathbf{F}^c)\bigr)$. A singular $M$ ignores the
variance in its kernel.

So, up to the factor $\tfrac12$, the multivariate composite has the **squared mean** of the upstream
loss and the scalar composite its **mean square**; the difference is its variance under the downstream
inversion. This is a genuine bias/variance decomposition of the composite objective,
and the variance term is a first-class diagnostic: *how much does the downstream posterior
disagree with itself about what the upstream factor should be doing?*

> [!note] Compare Remark 26
> AutoBayes measures the laxness of the *tensor* by mutual information. We measure the
> laxness of *scalarisation* by a variance. Both are "the amount of structure destroyed by
> a projection, quantified". Report them; do not hide them.

## 6. The gradient, adapted

For a [parameterized](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#parameterized-statistical-games-and-their-gradients) multivariate game the derivative of
$\mathbf{F}^c$ is not a gradient but a **Jacobian**

$$J^c_\theta \;:=\; D_\theta \mathbf{F}^c(\pi, y; \theta) \;\in\; \mathrm{Hom}(\Theta, E_c)$$

and the scalar gradient is obtained by pulling back along the scalarisation's differential:

$$\nabla_\theta F^c \;=\; \bigl(J^c_\theta\bigr)^{\!*}\, \mathrm{d}\sigma_c\bigl(\mathbf{F}^c\bigr)$$

For $\sigma = \tfrac12\|\cdot\|^2$ this is the familiar $J^\top r$.

**Composite.** By the multivariate chain rule the full derivative is

$$
D_{(\theta,\varphi)}\mathbf{F}^{dc} \;=\;
\begin{pmatrix}
\mathbb{E}_{(y,b)}\bigl[J^c_\theta\bigr] + \ast_0 & \ast_1 \\[4pt]
\ast_2 & J^d_\varphi
\end{pmatrix}
\;:\; \Theta \times \Phi \longrightarrow E_c \oplus E_d
$$

- $\ast_0$: $\theta$ also moves the sampling distribution, because the downstream inversion
  $d'_{c(\theta)_*\pi}(z)$ is taken at the pushforward prior. It is the derivative of
  $\mathbb{E}_{(y,b)\sim d'_{c(\theta)_*\pi}(z)}[\mathbf{F}^c]$ with $\mathbf{F}^c$ held fixed;
- $\ast_1 = D_\varphi \mathbb{E}_{(y,b)\sim d'(\cdot\,;\varphi)}[\mathbf{F}^c]$ — $\varphi$ moves the sampling distribution;
- $\ast_2 = D_\theta \mathbf{F}^d(c(\theta)_*\pi, z; \varphi)$ — $\theta$ moves the pushforward prior.

[Definition 29](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#parameterized-statistical-games-and-their-gradients)
keeps $\mathbb{E}[J^c_\theta]$ and $J^d_\varphi$ and drops the three starred terms. Which terms it drops does
not change by going multivariate. (Earlier versions of this note left out $\ast_0$.)

What the terms are worth does depend on when one scalarises. With the sampling distribution fixed,
the kept block for $\theta$ is, before and after,

$$
\mathbb{E}_{(y,b)}\bigl[(J^c_\theta)^{*}\,\mathrm{d}\sigma_c(\mathbf{F}^c)\bigr]
\qquad\text{and}\qquad
\mathbb{E}_{(y,b)}\bigl[J^c_\theta\bigr]^{*}\,\mathrm{d}\sigma_c\bigl(\mathbb{E}_{(y,b)}[\mathbf{F}^c]\bigr).
$$

They are equal for a linear $\sigma_c$. Otherwise they differ by the $\theta$-gradient of the Jensen gap,
for $\sigma_c=\tfrac12\|\cdot\|^2$ by $\sum_i\operatorname{Cov}(\nabla_\theta\mathbf{F}^c_i,\mathbf{F}^c_i)$.
The dropped terms $\ast_0$ and $\ast_1$ differ in the same way, by the derivative of the gap through the
sampling distribution. So the two approximations are independent for linear scalarisations and can
interact for the others. They do not where $\mathbf{F}^c$ is the same for every $(y,b)$, also for nearby
parameters, since the gap is then zero under every law. (An earlier version said that they never interact.)

### Why the Jacobian is the point

Once you have $J^c_\theta$ rather than only $\nabla_\theta F^c$, you get for free:

1. **Gauss–Newton / Levenberg–Marquardt.** For $\sigma=\tfrac12\|\cdot\|_M^2$,
   $\nabla^2_\theta F \approx J^\top M J$, positive semidefinite for $M\succeq0$, no second derivatives
   of $\mathbf{F}$ needed. For another smooth convex $\sigma$ the metric is $J^\top(\nabla^2\sigma)J$. In both
   cases the omitted term of the Hessian is $\sum_i \partial_i\sigma\,\nabla^2_\theta\mathbf{F}_i$, which vanishes at a perfect
   fit $\mathbf{F}=0$ if $\mathrm{d}\sigma(0)=0$, as for a squared norm. $J^\top r$ alone cannot produce it —
   **scalarising early loses the metric** (the Hessian of the scalar
   loss equals it only where the omitted term below vanishes).
2. **The Fisher metric of Definition 27.** Let the components of $\mathbf{l}^c$ be the *conditional*
   negative log-densities $-\log p_\theta(a_i \mid a_{<i})$, and $J$ the Jacobian of $\mathbf{l}^c$ at one
   draw. Its rows are $-s_i^\top$ and the score of the joint density is $s=\sum_i s_i$. Under the model at
   $\theta$ each $s_i$ has mean zero given $a_{<i}$, so the cross terms vanish and
   $$\mathcal{I}(\theta) = \mathbb{E}[s s^\top] = \sum_i\mathbb{E}[s_i s_i^\top] = \mathbb{E}[J^\top J].$$
   Three conditions matter. The scores are square-integrable and each conditional normalisation can
   be differentiated under the integral; for draws from $\mathrm{Uniform}(0,\theta)$ it cannot, and the
   scores do not have mean zero. For another split of the log-density the last equality fails: two
   equal halves give half the metric. And the mean is over the model of the pointwise $J^\top J$. Neither
   the Jacobian $J^c_\theta$ of the averaged loss nor a mean under the posterior gives it in general. For
   $a\sim\mathcal{N}(\mu(\theta),Q)$ with fixed $Q\succ0$ the metric is $(D\mu)^\top Q^{-1}D\mu$, with the
   Jacobian of the mean, that is of the residual $a-\mu(\theta)$ up to sign.
   With these conditions, and where the metric is invertible or its null directions are treated
   explicitly, the natural gradient of the **Bayesian learning rule** can be assembled from
   per-factor Jacobians, which a summed energy no longer has. This is the strongest single argument
   for the design. "Compositionally" needs a caveat, which Karwowski, Nielsen & Staton make precise for
   probabilistic programs. There the metric of a composite is
   $g^{G \circ F} = g^F + F^\sharp g^G$ (their Proposition 8): the local Fisher metric plus the
   downstream metric pulled back, the same shape as the chain rule of §4. The assignment is a
   *lax* monoidal functor (Theorem 2), and it depends on how a model is presented, not only on
   the distribution it defines (Example 1: randomness that is drawn and discarded still adds
   Fisher information). See the CT-ML wiki's
   [Information Geometry of Probabilistic Programs](https://mathstruct.org/CategoryTheory-ML-Wiki/Information-Geometry-of-Probabilistic-Programs).
   In the code, `energy_jacobian` gives the pointwise Jacobian and `gauss_newton_metric` gives
   $J^\top MJ$ for one factor whose pointwise scalarisation is a `SquaredNorm`, or becomes one with its
   metric frozen at the point ([[energy]]). The composition of Fisher metrics is not implemented
   ([[LP-002 The Jacobian side is not implemented]]).
3. **The implicit function theorem.** For a residual factor $r_\theta(x) = 0$ split by
   [[Channels and Polarity|polarity]] into $x = (x_{obs}, x_{unobs})$,
   $$\frac{\partial x_{unobs}}{\partial x_{obs}} = -\Bigl(\frac{\partial r}{\partial x_{unobs}}\Bigr)^{-1}\frac{\partial r}{\partial x_{obs}}$$
   which needs $r$ continuously differentiable near a root and an invertible square Jacobian block of
   the *vector* residual there. A scalar energy cannot
   even express the shape requirement $\dim E_c = \dim x_{unobs}$. It has an implicit function theorem
   of its own, for the stationarity condition $\nabla_{x_{unobs}}\Phi=0$, but that one needs
   $\Phi$ twice continuously differentiable and an invertible Hessian block.
4. **Post-hoc reweighting.** $\sigma_\lambda$ can be changed without recomposing the graph:
   $\beta$-annealing, precision scheduling, curriculum weights, Pareto fronts. A
   scalar energy can take $\lambda$ as an argument, but its value for one $\lambda$ does not give that for
   another, while a stored $\mathbf{F}$ does. The stored $\mathbf{F}$ is that of the beliefs it was
   computed with: if inference depends on $\lambda$, the beliefs have to be computed again.

## 7. Interface consequences

```julia
energyspace(f[, p])             # -> AbstractEnergySpace, the E_f of the free energy 𝐅
scalarisation(f[, p])           # -> AbstractScalarisation σ_f on E_f
pointwise_energyspace(f[, p])   # -> where `energy` lands; default energyspace(f)
pointwise_scalarisation(f[, p]) # -> its σ; default scalarisation(f)
energy(f, x, a, y, ps, st)      # -> the pointwise vector 𝐥
entropy(f, π, y, ps, st)        # -> the vector 𝐇, in E_f
scalarise(σ, e)                 # -> Real
islinear(σ)                     # -> Bool: sufficient test for equality (§5)
scalar_energy(f, x, a, y, ps, st; polarity, σ)   # σ(𝐥), σ defaulting to the factor's
scalar_free_energy(f, π, y, ps, st; polarity, σ) # σ(𝐅)
```

`p` is an optional polarity; without one, or for a factor that does not distinguish them, the
answer is the polarity-free one. The two levels and the polarity argument are §8.

`islinear` says whether `scalarise ∘ compose == compose ∘ scalarise` may be assumed, and therefore
whether the scalar loss may be accumulated eagerly (cheap) without further checks. If it is
false, waiting until the vector loss is assembled is the safe order, though the two can still agree (§5). Today only `jensen_gap` uses it, to return zero at once; no composition switches
on it. See [[energy]] for the implementation and its difficulties.

> [!important] A scalarisation is not a loss functional
> `σ : E_c → ℝ` takes an energy **value**. LeCun's loss functionals take the energy
> **function** over the whole answer space, because shaping a surface requires knowing what it
> does away from the correct answer. Lenticulum has no slot for one, and the consequence —
> its free energy is LeCun's "energy loss", the collapsing one — is [[Energy-Based Learning]]
> §3.

## 8. Choices, and where the theory forks

The definitions above leave several choices open. Each is a parameter of the interface rather
than a decision taken once, and each has consequences, listed here with what checks them.

**One space or two.** AutoBayes has the energy, the entropy and the free energy in one space,
and §3 keeps that: $\mathbf{F}^c = \mathbb{E}[\mathbf{l}^c] - \mathbf{H}^c \in E_c$. A
residual factor (`GaussianFactor`, `LinearConstraintFactor`, `NonlinearFactor`) has two levels
instead:

| level | value | space | scalarisation |
|---|---|---|---|
| pointwise, `energy` | the residual $r$ | $\mathbb{R}^k$, signed | $\rho(r) = \tfrac12 r^\top Q^{-1} r$ |
| free energy | (fit, complexity, negentropy) | graded $\mathbb{R}^3$ | the identity on each summand |

They meet in the fit summand,

$$
\mathrm{fit} \;=\; \mathop{\mathbb{E}}_{b_c}\bigl[\rho(r)\bigr] \;=\; \rho(\bar r) + \tfrac12\operatorname{tr}\bigl(Q^{-1}\operatorname{Cov}(r)\bigr),
$$

so $F_c = \mathbb{E}_{b_c}[\rho(r)] + \tfrac12\log\det(2\pi Q) - H(b_c)$. For the affine factors this is exact.
`NonlinearFactor` evaluates it for its local linear model, with the noise enlarged by the
linearisation's residual covariance, so away from a point its fit approximates
$\mathbb{E}[\rho(r)]$ ([[nonlinear]]). The free energy is
built from the *scalarised* pointwise energy, not from the vector. The vector stays available
for what needs it (§6: Jacobians, Gauss–Newton, the implicit function theorem). Tested: at a
point, `scalar_energy` equals the fit summand for all four of Lenticulum's residual and
likelihood factors (`test/runtests.jl`, "pointwise energy and free energy: one contract"); the
identity with a covariance is "the two energies differ by exactly ½·tr(Q⁻¹ Cov r)". The
interface keeps one space as the default (`pointwise_energyspace(f) = energyspace(f)`), so a
factor written against the paper needs neither.

**A cone, or a minimum at zero.** A residual has no cone. What replaces monotonicity is a
gauge: $\sigma \ge 0$ with $\sigma(e) = 0$ exactly at $e = 0$, so minimising the energy means
bringing it to 0, coordinate signs irrelevant. Proposition §5 needs only that $\sigma$ is linear
or convex, not the cone, so the equality and the Jensen gap carry over; non-negativity holds for
$\sigma \circ \mathbf{l}$, not for $\mathbf{l}$.

**Which scalarisation, and its parameters.** A scalarisation is chosen like the $p$ of a norm:
the factor supplies a default (for a residual factor the metric $Q^{-1}$, derived from the noise
model), and `scalar_energy(...; σ)` and `scalar_free_energy(...; σ)` take another. The forks:

- *linear or convex* — equality or Jensen bound, §5;
- *the metric* $M$ of $\tfrac12\|r\|_M^2$ — every positive definite $M$ has the same zeros, so
  the exact solutions of a consistent system do not depend on it; when the equations cannot all
  hold, $M$ decides the compromise (weighted least squares). A positive multiple of $Q^{-1}$ makes it the
  maximum-likelihood one for Gaussian noise with $Q$ fixed; another metric does so only in special cases;
- *the weights* $\lambda$ of $\langle \lambda, e\rangle$ on a graded energy — annealing and
  curricula (§6, "Post-hoc reweighting"), changed without recomposing the graph.
- *the risk measure*, once the energy is uncertain — every scalarisation above takes an
  energy value; a belief over energies adds the expectation (today's implicit choice), the
  entropic risk and CVaR, which differ most for heavy-tailed energies ([[Unusual Wirings]] §4,
  planned in [[L-SPEC-003 Exposed Parameters and Energy Channels]] §3).

**Normalised or not.** $\rho(r) = \tfrac12 r^\top Q^{-1} r$ is zero at a perfect fit; the
negative log-density $-\log \mathcal{N}(y; Ax+b, Q) = \rho(r) + \tfrac12\log\det(2\pi Q)$
is not. They differ by a constant while $Q$ is fixed (the default). `GaussianFactor` and `GaussianPrior` now support
opt-in covariance learning ([[LP-005 Learning the noise covariance]]). Once
$Q$ is learned, the constant matters: $\rho$ alone decreases as $Q$ grows and drives $Q \to \infty$,
and the normaliser, which the free energy keeps as the complexity summand, is what penalises
that; so only the free energy is a valid objective. (At an exact fit it does not stop $Q \to 0$;
that needs a prior on $Q$, [[LP-005 Learning the noise covariance]].)

**Relative to which measure.** The free energies of continuous beliefs contain differential
entropies, finite only relative to a reference measure (Lebesgue, in each variable's
coordinates). Intrinsically, the categorical KL entropy of every continuous distribution is
infinite (Perrone, Corollary 4.7; the CT-ML wiki's
[Entropy in a Markov Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Entropy-in-a-Markov-Category)).
So free energies compare between models over the same coordinates, and a change of variables
must add its log-Jacobian ([[LP-006 Gaussian entropies are relative to Lebesgue measure]]).

**Per polarity.** Every function above takes an optional polarity. For the factors that exist
the energies do not depend on it: a residual is the same whichever channels are unknown. What
does depend on it is the *shape* condition of the implicit function theorem,
$\dim E = \dim x_{unobs}$ (§6, "The implicit function theorem"): a `LinearConstraintFactor` with one-dimensional channels and a
one-dimensional residual supports exactly the polarities with one unknown. That a learned factor
trained in one direction should carry a different energy, or a different scalarisation, per
polarity is an expectation, not yet a case in the code.

Related: [[Factors are Parameterized Statistical Games]], [Composition of Statistical Games](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22), [Composition of Gradients](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#parameterized-statistical-games-and-their-gradients),
[[Implicit Learners]], [[energy]], [[Energy-Based Learning]]
