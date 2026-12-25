#theorem #annotation

> **Is there a "no deep learning theorem" — can a flat graph always do what a deep one does?**
>
> Short answer: the vault already contains the answer twice, written as a complexity argument
> rather than an expressivity one. **The theorem holds on the linear-Gaussian fragment
> and fails in general beyond it**: composites need not be polynomial relations, and for some chains
> the flat degree is $d^L$, the upper bound of [[Composition is Elimination]].
>
> The longer answer is more interesting: in implicit learning, *depth-as-computation* and
> *depth-as-expressivity* come apart. They are the same thing in explicit deep learning, which
> is why the question feels strange.

> Sources: original to this vault (design and analysis; no single paper).
>
> Theory (CT-ML wiki): [Gaussian Relations](https://mathstruct.org/CategoryTheory-ML-Wiki/Gaussian-Relations) · [Parametric Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Parametric-Lens) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 1. What depth is, in a factor graph

A "deep" graph is one with **intermediate variables**. Flattening it means eliminating them:

$$R_2 \circ R_1 \;=\; \bigl\{(x,z) : \exists\, y,\ (x,y)\in R_1 \wedge (y,z)\in R_2\bigr\}$$

So the question "can a flat graph do what a deep one does?" is exactly the question **"can
latent variables always be eliminated, and at what cost?"** — and that has a literature, three
theorems, and three different answers.

## 2. Three elimination theorems, three costs

| family | eliminable? | cost | in the vault |
|---|---|---|---|
| linear / Gaussian relations | **yes, exactly** | **none** | [[The Linear Gaussian Chain]] |
| linear differential (Willems) | yes | the differential **order** rises | [[ModelingToolkit as an Acausal Relation]] §3 |
| polynomial / semialgebraic | only up to **closure** | degree up to $d^L$; information can be lost | [[Composition is Elimination]] |

Willems' elimination theorem is the cleanest statement of the shape: *the latent variables of a
linear differential system can always be eliminated — at the cost of raising the differential
order.* Eliminable, but not free.

The bottom row is worse than "not free", and it is worth being precise about why.

## 3. Where the theorem is true

**On the linear-Gaussian fragment, the claim is correct.** A chain of `GaussianFactor`s or
`LinearConstraintFactor`s eliminates to a single linear-Gaussian relation. Marginalising a
Gaussian gives a Gaussian; composing linear relations gives a linear relation; the class is
closed and nothing grows.

And that fragment is most of what is implemented, so the observation bites. The odometry chain
of [[The Linear Gaussian Chain]] is *expressively* a single joint Gaussian over three poses —
its depth buys no model class that a flat one lacks.

What the depth buys instead is **sparsity**:

> The chain's joint precision is block-tridiagonal. Flattening it means forming the dense
> inverse. Same model, different representation — and the sparse one is the reason inference is
> $O(n)$ rather than $O(n^3)$.

So on this fragment, depth is a *computational* property, not a modelling one. That is the
precise, true version of the intuition, and it is the same fact as **deep linear networks being
no more expressive than shallow ones**.

> [!note] One caveat, and it is the same one as in the linear case
> A deep linear network with *narrow* hidden layers expresses only low-rank maps: through an
> intermediate variable with $\dim x_1 = k$ the composite has $\operatorname{rank} \le k$. This is a
> statement about **maps**. The dimension of a composite of linear *relations* has no such bound:
> $R=X\times Y$ and $S=Y\times Z$ compose to all of $X\times Z$, however small $Y$ is.
>
> So bottlenecked depth is not free even here — but it **restricts** the class rather than
> enriching it. That is the opposite of what depth does in explicit deep learning.

## 4. Where it fails, in two independent ways

From $d = 2$ on both failures can appear. [[Composition is Elimination]] has them
already; the point here is only that they are *expressivity* statements.

**Failure 1 — the class is not closed.** By Chevalley, the projection of a variety is
constructible, not a variety; over $\mathbb{R}$, Tarski–Seidenberg gives semialgebraic — sets
defined by equations *and inequalities*. Over an algebraically closed field elimination computes the
Zariski **closure**, which can be strictly bigger:

$$V(I_{12}) \;=\; \overline{R_2 \circ R_1} \;\supseteq\; R_2 \circ R_1$$

Over $\mathbb R$ even the first equality can fail ([[Composition is Elimination]]). So flattening a
two-factor algebraic graph can **produce a different relation**, with spurious solutions. In those cases the flat
model cannot express what the deep one expressed, at any size.

**Failure 2 — degree can be exponential in depth.** A chain of $L$ factors of degree $d$ eliminates
to degree **up to** $d^L$. The chain of powers $y=x^d$ needs exactly that degree. Other chains need
less: $y=x^2$ and $y=z^2$ compose to $x^2=z^2$, of degree 2 and not 4. A *dense* template of degree $D$
in $N$ variables has $\binom{N+D}{D}$ coefficients. That counts the template and not what a given
relation needs: $z-x^4$ has two monomials, the template for $N=2$, $D=4$ has 15.

> [!important] The chain of powers gives a depth-separation theorem
> For the chain of powers the degree of the flattened relation is $d^L$: exponential in depth, and
> $1$ when $d = 1$. At $d = 1$ depth buys nothing, which is the proposed theorem. At $d \ge 2$ **there
> are** chains whose flat model needs an exponentially higher degree. It is a statement about these
> chains, not about every chain.
>
> The vault derived this as a *cost* argument for keeping factors separate. It is simultaneously
> an *expressivity* argument, and nobody had read it that way.

The same shape appears in explicit deep learning: shallow networks are universal approximators,
so depth adds no *representable functions*, but the depth-separation results show it saves
exponentially in width. For the chain of powers implicit learning has the same trade, with degree in place of width.

In Lean (`lean/Lenticulum/Flattening.lean`): linear relations compose to linear relations (`mem_compose`). A narrow intermediate variable bounds the rank of composed linear **maps** (`finrank_range_comp_le`), but not the
dimension of composed relations (`compose_top`). For $L$ factors $y=x^d$ in a chain, every **nonzero** polynomial that vanishes on the composite has degree at least $d^L$, and one of that degree describes it
(`flat_degree`, `flat_degree_attained`). This is no bound for all chains (`folded_squares`). Two composites that no
polynomial relation describes: `projection_hyperbola`, `projection_square`. Not in Lean: the parameter count, the theorems of Chevalley and Tarski–Seidenberg, and the closure as an elimination ideal.

## 5. The real distinction: two things called depth

Here is why the question is subtle rather than merely answerable.

In explicit deep learning the computation graph **is** the function. The forward pass, the
hypothesis class and the architecture are one object, so "depth" means all three at once.

In implicit learning they come apart:

| the graph is | which means depth is | is it collapsible? |
|---|---|---|
| a **hypothesis class** — which relations are representable | an expressivity property | **no** (§4) |
| an **elimination order** — how to compute the answer | a computational property | **yes, freely** |

The second row is a theorem the vault already states: on a tree, message passing *is*
elimination, reorganised — *"BP is not an approximation to elimination; it **is** elimination"*
([[The Linear Gaussian Chain]] §3). Any valid elimination order gives the same answer, so for
**inference** the arrangement of the graph carries no semantic content at all. It is a schedule.

So the proposed theorem is:

- **true of the graph as a computation** — flat and deep compute the same thing, and this is
  exactly what makes [[Schedules]] a free choice;
- **false of the graph as a hypothesis class** — flattening changes what is representable, or
  its size, or both.

Conflating them is natural because explicit deep learning gives no reason to separate them.

## 6. Depth does not vanish — it converts

The observation about wrapping a Lux model is the right one and generalises further than it
looks.

If a factor's residual is a deep network, its depth is invisible to the graph: the graph is
flat, the model is deep, and the depth has moved from the *wiring* into a *node*. Since
relational composition collapses (up to §4's costs) while functional composition does not, this
is not a coincidence — **in the implicit setting, depth is naturally a factor-level phenomenon
rather than a graph-level one.**

The sharpest illustration is in the repository. A `DEQFactor` wraps the fixed point
$z = g_\theta(z, x)$, and Bai, Kolter and Koltun's founding observation is that this *is* an
infinitely deep weight-tied network. So:

> A DEQ is a **flat graph node that is infinitely deep inside**, and the mechanism converting
> one into the other is exactly the move from a function to a relation.

Depth and implicitness are two currencies for the same thing, and the DEQ is the exchange rate
made explicit. Which suggests the slogan is not "implicit learning has no depth" but:

> **Implicit learning trades depth for latency of a different kind.** Explicit models pay in
> layers; implicit models pay in solver iterations, in eliminated latents, or in degree.

## 7. Summary

| question | answer |
|---|---|
| Can a flat graph express what a deep one does? | On the linear-Gaussian fragment, yes exactly. Beyond it not always — the class of polynomial relations is not closed. |
| Then what does depth buy on that fragment? | **Sparsity**, hence cheap inference — not expressivity. |
| And off it? | For some chains an exponential saving in degree: $d^L$ flat versus $L$ factors of degree $d$. |
| Is the graph's shape ever semantically free? | Yes — for **inference**. Any elimination order computes the same answer. |
| Where does depth go if the graph is flat? | Into the factors. A DEQ is the extreme case. |

The one-line version: **the theorem is the $d = 1$ case of a degree bound the vault already
derived for another purpose**, and the reason it feels like it might be true in general is that
the implemented core is entirely $d = 1$.

Related: [[Composition is Elimination]], [[The Linear Gaussian Chain]],
[[Implicit Learners]], [[Three Senses of Implicit]], [[DEQ as a Relation]],
[[The Veronese Parametrisation]], [[Branches and the Discriminant]],
[[ModelingToolkit as an Acausal Relation]], [[Schedules]], [[Lux as a Parametric Lens]]
