#theorem #design

> The categorical foundation under [[ModelingToolkit as an Acausal Relation]], and the answer
> to a question the vault has been circling since [[Open Models and Latent Channels]]: *how much
> structure does it take to wire factors into an arbitrary graph rather than a DAG?*
>
> **Answer: a special commutative Frobenius algebra on every object.** Compact closure — what
> [[Open Models and Latent Channels]] buys — is strictly less than that, and the difference is exactly
> the difference between bending one wire and joining $d$ of them.
>
> The payoff is a justification of `beliefs.jl` that is stronger than the numerical one:
> **improper Gaussian beliefs are not a convenience: without them the merge has no unit.** Hard
> constraints need a further belief type (§4).

> Sources: Fong & Spivak, *Hypergraph Categories*, [arXiv:1806.08304](https://arxiv.org/abs/1806.08304); Fong, *The Algebra of Open and Interconnected Systems*, [arXiv:1609.05382](https://arxiv.org/abs/1609.05382); Baez & Courser, *Structured Cospans*; Stein & Samuelson, *A Category for Unifying Gaussian Probability and Nondeterminism*, CALCO 2023, [arXiv:2204.14024](https://arxiv.org/abs/2204.14024); Stein, Zanasi, Piedeleu & Samuelson, *Graphical Quadratic Algebra*, [arXiv:2403.02284](https://arxiv.org/abs/2403.02284); Bonchi, Sobociński & Zanasi, *Interacting Hopf Algebras*; Fritz, *A synthetic approach to Markov kernels, conditional independence and theorems on sufficient statistics*; Di Lavore, Román & Sobociński, *Partial Markov Categories*, [arXiv:2502.03477](https://arxiv.org/abs/2502.03477); code: `beliefs.jl`
>
> Bibliography: [[Bibliography#^fong2019hypergraph|Fong & Spivak 2019]] · [[Bibliography#^fong2016algebra|Fong 2016]] · [[Bibliography#^baez2020structured|Baez & Courser 2020]] · [[Bibliography#^stein2023gaussian|Stein & Samuelson 2023]] · [[Bibliography#^stein2024gqa|Stein et al. 2024]] · [[Bibliography#^bonchi2017ihopf|Bonchi et al. 2017]] · [[Bibliography#^fritz2020synthetic|Fritz 2020]] · [[Bibliography#^dilavore2025partial|Lavore et al. 2025]]
>
> Theory (CT-ML wiki): [Hypergraph Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Hypergraph-Category) · [Frobenius Monoid](https://mathstruct.org/CategoryTheory-ML-Wiki/Frobenius-Monoid) · [Markov Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Markov-Category) · [Partial Markov Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Partial-Markov-Category) · [Compact Closed Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Compact-Closed-Category) · [Decorated Cospan](https://mathstruct.org/CategoryTheory-ML-Wiki/Decorated-Cospan) · [Structured Cospan](https://mathstruct.org/CategoryTheory-ML-Wiki/Structured-Cospan) · [Operad](https://mathstruct.org/CategoryTheory-ML-Wiki/Operad) · [Undirected Wiring Diagram](https://mathstruct.org/CategoryTheory-ML-Wiki/Undirected-Wiring-Diagram) · [Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Gaussian Relations](https://mathstruct.org/CategoryTheory-ML-Wiki/Gaussian-Relations)

## 1. What a lens cannot do

$\mathbf{Lens}(\mathcal{C})$ composes by function composition ([Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens) §"Reading the
composition formula"). To compose $(f,f^*)$ and $(g,g^*)$ you need $f$'s codomain to be $g$'s
domain: an *output* meeting an *input*. Two consequences, both recorded in
[[Lux as a Parametric Lens]]:

1. the wiring must be a DAG, because function composition around a cycle does not terminate;
2. each morphism knows which side is input, at construction time.

An acausal `connect` violates both. It joins two wires with no direction, and it does not care
how many wires meet — a Kirchhoff node with five branches is one interconnection, not four
nested binary ones. Whatever `connect` is, it is not composition in a lens category.

## 2. The structure that does it: Frobenius

A **hypergraph category** (Fong–Spivak) is a symmetric monoidal category in which every object
$X$ carries a *special commutative Frobenius algebra*:

$$
\mu : X\otimes X \to X,\quad
\eta : I \to X,\quad
\delta : X \to X\otimes X,\quad
\epsilon : X \to I
$$

with $(\mu,\eta)$ a commutative monoid, $(\delta,\epsilon)$ a cocommutative comonoid, plus

$$
\underbrace{(\mu\otimes 1)(1\otimes\delta) = \delta\mu = (1\otimes\mu)(\delta\otimes 1)}_{\text{Frobenius}},
\qquad
\underbrace{\mu\,\delta = 1_X}_{\text{special}}
$$

and these are required to be compatible with $\otimes$. In pictures, $\delta$ is a wire
splitting and $\mu$ is two wires merging.

### The spider theorem is the point

The Frobenius axioms have a striking consequence: **any connected diagram built from
$\mu,\eta,\delta,\epsilon$ with $m$ inputs and $n$ outputs equals the canonical
$(m,n)$-spider.** The internal structure collapses; only the number of legs survives.

```tikz
\usepackage{tikz}
\begin{document}
\begin{tikzpicture}[every node/.style={font=\small}, dot/.style={circle,fill=black,inner sep=1.6pt}]
\node[dot] (s) at (0,0) {};
\foreach \a in {150,180,210} \draw (s) -- ++(\a:1.1);
\foreach \a in {-30,0,30} \draw (s) -- ++(\a:1.1);
\node at (0,-1.35) {\footnotesize the $(3,3)$-spider};
\node at (3.1,0) {$=$};
\node[dot] (a) at (4.4,0.35) {};
\node[dot] (b) at (5.4,-0.35) {};
\draw (a)--(b);
\foreach \a in {150,180,210} \draw (a) -- ++(\a:0.9);
\foreach \a in {-30,0,30} \draw (b) -- ++(\a:0.9);
\node at (4.9,-1.35) {\footnotesize any connected wiring of it};
\end{tikzpicture}
\end{document}
```

> [!important] A variable node in a factor graph is a Frobenius spider
> A variable of degree $d$ in a `FactorGraph` is a $d$-legged spider. That is the formal
> content of "a variable is a wire with no content of its own"
> ([[Everything is a Factor]]): the spider theorem says a $d$-way junction has no internal
> structure to have content *with*.
>
> And it is the formal reason the wiring may be an arbitrary graph. Composition in a lens
> category is a binary operation with a direction; a spider is a $d$-ary operation with none.

> [!warning] One spider is not the whole story for a physical connector
> The spider models **across** variables — voltage, temperature, position — which are equal at
> a junction. MTK's `@connector` also declares **through** variables (current, force, heat
> flow), and those do not copy: they **sum to zero**.
>
> So a physical port carries a *copying* structure and an *adding* structure on the same
> object, which is an **interacting Hopf algebra** in the sense of Bonchi–Sobociński–Zanasi
> (cited below) — strictly richer than the single special commutative Frobenius algebra
> described above. A Mycelium variable node supplies only the first.
>
> That is exactly why Kirchhoff's law has to be written as an explicit
> `LinearConstraintFactor` in [[ModelingToolkit as an Acausal Relation]] §7 rather than coming
> for free from the variable node. See [[The Structural Gap to ModelingToolkit]] §3 for the
> full comparison, and note that the fix is cheap: a `through`/`across` flag on `Channel`.

This is not decoration. It makes two pieces of `Mycelium` into named categorical operations:

| Mycelium | Frobenius |
|---|---|
| `combine(a, b)` | the multiplication $\mu$ |
| `TrivialBelief()`, the unit of `combine` | the unit $\eta$ |
| `marginal(store, g, v)` — fold `combine` over all $d$ incident edges | the spider at $v$ with $d$ legs in, and one more for the readout |
| `excluded_marginal(store, g, v, e)` — fold over $d-1$ of them | the $d$-legged spider: $d-1$ legs in, and the edge $e$ out |

`messages.md`'s claim that `combine` is "the hardest operation in the package" is, in this
light, the statement that **the Frobenius multiplication is the hard part of being a
hypergraph category**. It is exact for Gaussians, extended Gaussians, Diracs, categorical beliefs
and log-potentials. Samples can only be reweighted by a belief with a density, and two sample
beliefs cannot be merged at all, so `combine` throws there.

## 3. Where the vault already was: compact closed $\subsetneq$ hypergraph

[[Open Models and Latent Channels]] lifts the DAG restriction using cups and caps — compact closure. A
cup $I \to X\otimes X$ lets you bend an input wire into an output wire, so a cycle becomes a
straight line with a bent end. That is real and it is enough for [[Inversions and Bayesian Lenses]].

But compact closed is *weaker* than hypergraph. Every hypergraph category is compact closed
(take the cup to be $\delta\,\eta$ and the cap $\epsilon\,\mu$), and the converse fails: a
cup is a binary operation, and it does not give you a $d$-way merge for $d > 2$.

| structure | what you can wire | vault note |
|---|---|---|
| monoidal | a DAG | [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens), [Para](https://mathstruct.org/CategoryTheory-ML-Wiki/Para-Construction) |
| compact closed | a DAG with feedback loops (bend a wire) | [[Open Models and Latent Channels]] |
| **hypergraph** | an arbitrary undirected (hyper)graph; $d$-way junctions | this note |

So the reading of the vault's own history: [[Open Models and Latent Channels]] got Lenticulum out
of the DAG, and this note says that what it actually needs — because a factor graph variable
has arbitrary degree — is one rung further up.

## 4. Gaussians: the punchline for `beliefs.jl`

Here the theory says something concrete and slightly surprising about code already in this
repository.

**Gaussian *maps* do not form a hypergraph category.** A Gaussian conditional $x\mapsto
\mathcal{N}(Ax+b,\Sigma)$ is a morphism in a *Markov* category: it has copy and delete, and
delete is natural because every kernel is normalised. But there is no $\mu$ — **you cannot
merge two probability wires.** Merging means "these two are equal", and conditioning two
independent Gaussians to be equal gives a product of densities whose integral is in general not one.
It can be one by accident: for two centred Gaussians of the same variance $v$ it is $1/\sqrt{4\pi v}$, which is $1$
at $v=1/(4\pi)$ (`integral_gaussian_sq_eq_one_iff` in Lean). What obstructs the multiplication is that no
normalised kernel $X\otimes X\to X$ does this for all inputs: the event $x_1=x_2$ has probability zero for
continuous variables, and conditioning on it needs a likelihood that is normalised afterwards.

The fix, worked out by Stein and Samuelson, is to enlarge the category:

- **Gaussian relations** — Gaussian distributions together with *linear relations* — do form a
  hypergraph category. The extra objects needed are precisely the **improper / uninformative
  priors** and the totally-undetermined relations.
- **Graphical Quadratic Algebra** axiomatises this diagrammatically, and it is complete: the
  string-diagram equations characterise the category of quadratic relations exactly.
- The papers name Willems' theory of open systems and uninformative priors in Bayesian
  statistics as the two phenomena this unifies — which are §3 and §4 of
  [[ModelingToolkit as an Acausal Relation]] respectively.

Now compare `beliefs.jl`:

```julia
struct GaussianBelief{V,M} <: LenticulumCore.AbstractBelief
    η::V      # information vector
    Λ::M      # precision — MAY BE SINGULAR OR ZERO, and that is not an error
    improper::Bool    # added later: declared improper
end
```

and its docstring: *"`Λ` may be **singular or zero**, and that is not an error… The moment
form cannot represent this at all."* The note argues for canonical form on two numerical
grounds — pooling becomes addition, and rank-deficient likelihoods become representable. The
categorical statement is stronger and subsumes both:

> [!important] The canonical form supplies the merge and its unit for potentials
> - $\Lambda$ singular is an **improper belief**, no distribution, and flat along $\ker\Lambda$ if $\eta$ has no part there (otherwise it grows like $e^{\eta x}$). Admitting
>   these gives $\mu$ its unit. It is not a linear relation: $\Lambda=\operatorname{diag}(1,0)$, $\eta=0$ is the
>   potential $e^{-x_1^2/2}$, positive everywhere. Only $\Lambda=0$, $\eta=0$ is a relation, the one that constrains nothing
>   (`potential_eq_indicator_iff` in Lean).
> - A **hard constraint** such as $x_1=x_2$ is a relation that no finite $(\eta,\Lambda)$ gives. The library has
>   `DiracBelief` for the case with every direction hard, and `ExtendedGaussian` for flat, hard and Gaussian
>   directions in one belief, after Stein and Samuelson.
> - `combine` being *addition of canonical parameters* is $\mu$ being **unnormalised**. In
>   moment form there is no such operation; in canonical form it is $+$, total and
>   associative.
> - `uninformative(n) = GaussianBelief(zeros(n), zeros(n,n))` is the Frobenius **unit**
>   $\eta$: the relation that constrains nothing.
> - `combine` returns the belief alone and discards the scale. For proper beliefs it can be recovered: the log overlap is
>   `logpartition` of the result minus those of the two inputs. An improper belief has no `logpartition`. That is
>   why the free-energy bookkeeping of [[Bethe Free Energy]] is a distinct concern from
>   message passing rather than a detail of it.
>
> `beliefs.jl` was written for numerical reasons and landed on the right object for
> structural ones. The improper beliefs are not a tolerated degeneracy; they are one half of what
> the category adds to Gaussians, and the hard constraints are the other.

This also explains, after the fact, why `LinearConstraintFactor` cost so little to add
(`constraint.md`): a softened constraint is a potential with a singular precision, which the belief
type already held. An exact one is a message of `ExtendedGaussian`.

> [!note] As a type discipline, this is neither linear nor cartesian
> Linear types forbid duplication; cartesian ones allow duplication and deletion; a Frobenius
> object allows duplication **and merging**. No standard substructural discipline covers a
> factor-graph variable — and the spider theorem says a junction's type is nothing but its
> connectivity. See [[The Type Discipline of a Factor Graph]] §1.

## 5. Markov vs hypergraph: what acausality costs

The trade is worth stating as a table, because it is the reason directed graphical models and
acausal models are different subjects.

| | Markov category | hypergraph category |
|---|---|---|
| copy $\delta$ | yes | yes |
| delete $\epsilon$ | yes, **natural** (everything normalised) | yes, not natural |
| merge $\mu$ | **no** | yes |
| morphisms are | normalised kernels | relations / unnormalised |
| models | directed generative models, Bayes nets | acausal equations, circuits, behaviors |
| composition needs | a direction | nothing |

You cannot have both naturally: naturality of delete is what forces normalisation, and
normalisation is what forbids merge. (Proved for finite distributions only; for densities see §4.)
Lenticulum sits on the right-hand column and pays the price in bookkeeping — a message is known up to a
factor. Where `combine` can, it normalises the result, as for categorical beliefs, and discards that factor; the
partition function is tracked separately through the free energy. **That is not an implementation shortcut; it is the cost of
merging messages at a variable at all**, which begins with two of them.

Work reconciling the two — *partial Markov categories*, and the conditioning-as-comb
constructions — is the current research answer, and it is the right place to look when
[[Bethe Free Energy]]'s normaliser bookkeeping starts to hurt.

In Lean (`lean/Lenticulum/SpiderRelations.lean`), for linear relations between real vector spaces: the category (`compose_assoc`, `id_compose`, `compose_id`), the special commutative Frobenius structure of
§2 (`copy_merge`, `frobenius_left`, `frobenius_right`, `merge_unit`, `unit_merge`, `copy_delete`, `copy_comm`, `copy_assoc`, `merge_comm`, `merge_assoc`), the tensor as a functor (`compose_tensor`, `tensor_wire`),
a wire bent twice, in both orientations (`snake`, `snake'`), and the spider theorem for every connected wiring (`spider`). For through variables:
two nodes joined by a wire are one node (`through_fuse`), the currents of a node sum to zero exactly if they do no work against a common potential (`through_iff_annihilates`), and `copy_add`. For the table above:
deleting and copying are both natural exactly for the graphs of linear maps (`delete_natural_iff`, `copy_natural_iff`, `map_iff`), and the merge of two finite distributions is normalised only if both are the same
point mass (`merge_normalised_iff`); for densities that is false (`integral_gaussian_sq_eq_one_iff`). Not in Lean: the coherence of the tensor and wirings as a functor, Gaussian relations as a category (only linear relations, without noise), the completeness of Graphical Quadratic Algebra, decorated cospans, the compatibility of the four operations with
$\otimes$, and that `combine` implements $\mu$.

## 6. Decorated cospans: where the graph itself lives

One more layer, mentioned because it is the standard construction and because
[[Composition is Elimination]] is secretly about it.

An **open system** is a system with a boundary: a cospan $L \to S \leftarrow R$ in a category
of "interfaces", *decorated* by the system's actual content. Composition is a pushout — glue
along the shared boundary. Fong's decorated cospans and Baez–Courser's structured cospans are
the two standard ways to make this precise, and the theorem is that the result is a hypergraph
category, which closes the circle with §2.

The dictionary for this repository:

| decorated cospans | Lenticulum |
|---|---|
| the apex $S$ | a subgraph of the factor graph |
| the legs $L \to S \leftarrow R$ | its boundary variables — the channels it exposes |
| the decoration | the factors and their parameters |
| pushout along a shared leg | joining two subgraphs at a variable |
| the resulting hypergraph category | the algebra of factor graphs |

And the operation this makes precise is **collapsing a subgraph into a single factor**: an
open system with a boundary *is* a factor whose channels are the boundary variables. That is
[[Composition is Elimination]] read categorically, and it is what an `MTKFactor`
([[ModelingToolkit as an Acausal Relation]] §8) would be — a hard subsystem, eliminated down
to its interface, presented as one factor.

> [!important] This structure is already implemented in Julia
> `Catlab.jl` and `AlgebraicDynamics.jl` realise hypergraph categories as algebras of the
> operad of **undirected wiring diagrams**, with ports for channels, **junctions** for shared
> variables, a `@relation` macro for the wiring, and **`oapply`** for composing primitives
> along a pattern.
>
> `oapply` is precisely the subgraph-as-factor operation §6 formalises and
> [[The Structural Gap to ModelingToolkit]] §4 records as missing here. What AlgebraicJulia
> lacks is the probabilistic layer — no beliefs, no free energy, no learned components. See
> [[Related Julia Projects]] §9.

## 7. What this note does not claim

> [!warning] None of this is implemented as category theory
> `Mycelium` has no `Frobenius` type, no cospans, no pushouts. §2's table is an
> *identification* of existing code with existing mathematics, not a description of an
> abstraction layer. The value is diagnostic: it says which operations are load-bearing
> (`combine`, and the improper beliefs it needs) and which absences are structural rather than
> accidental.

Specific gaps:

1. **`combine` is a partial $\mu$.** It is exact for Gaussians, extended Gaussians, categorical
   beliefs on one support, log-potentials and Diracs. It refuses contradictory categorical beliefs and Diracs, but not every contradiction: a Dirac
   wins against a potential or samples that give its point no weight, and two log-potentials with disjoint supports give the potential zero. Mixtures grow under it,
   samples are reweighted, and two sample beliefs have no product. `messages.md` §1 reaches the same
   conclusion from the other direction.
2. **Marginals do not represent a copied state.** The special axiom $\mu\delta = 1$ holds for
   potentials: $\delta$ applied to a state $b$ is the joint on $X \times X$ supported on the
   diagonal, and merging that joint gives $b$ back. What `combine(b, b)` computes is something
   else, $\mu\circ(b \otimes b)$, the merge of two *independent* copies, which squares the density
   ($\Lambda \mapsto 2\Lambda$ for a Gaussian). Message passing stores a copied variable as
   separate marginals, i.e. it replaces $\delta(b)$ by $b \otimes b$, and merging those counts
   the evidence twice. The exclusion principle of [[Messages are Inversions]] and the counting
   numbers $1 - d_v$ of [[Bethe Free Energy]] are the corrections for that representation, the
   same ones as the separator potentials of a junction tree. (An earlier version of this item
   read the squaring as a failure of the special axiom; review of 2026-11-10.)
3. **No hyperedges.** A `FactorGraph` variable has arbitrary degree, so the *spider* part is
   there; but factors connect to variables one channel at a time and there is no notion of a
   factor sharing one channel with several variables.
4. **Nothing here addresses laxness.** The Frobenius story is about wiring, not about the
   inexactness of inversions — that is [Composition of Bayesian Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens#the-chain-rule-bayesian-inversion-is-functorial) Remark 16 and
   [[Scalar and Multivariate Energy]], and the two concerns are orthogonal.

## Sources

- Fong & Spivak, *Hypergraph Categories*, [arXiv:1806.08304](https://arxiv.org/abs/1806.08304)
  — definition, the spider theorem, and the relationship to compact closure.
- Fong, *The Algebra of Open and Interconnected Systems*,
  [arXiv:1609.05382](https://arxiv.org/abs/1609.05382) — decorated cospans; open circuits and
  dynamical systems as the motivating examples.
- Baez & Courser, *Structured Cospans* — the variant that avoids decorated cospans' technical
  hypotheses.
- Stein & Samuelson, *A Category for Unifying Gaussian Probability and Nondeterminism*, CALCO
  2023, [arXiv:2204.14024](https://arxiv.org/abs/2204.14024) — Gaussian relations; improper
  priors as the completion.
- Stein, Zanasi, Piedeleu & Samuelson, *Graphical Quadratic Algebra*,
  [arXiv:2403.02284](https://arxiv.org/abs/2403.02284) — a complete diagrammatic axiomatisation
  of quadratic relations, with Willems' open systems and uninformative priors named as the
  unified phenomena.
- Bonchi, Sobociński & Zanasi, *Interacting Hopf Algebras* — the prop of linear relations, the
  non-probabilistic ancestor of the above.
- Fritz, *A synthetic approach to Markov kernels, conditional independence and theorems on
  sufficient statistics* — Markov categories, and why delete's naturality matters.
- Di Lavore, Román & Sobociński, *Partial Markov Categories*,
  [arXiv:2502.03477](https://arxiv.org/abs/2502.03477) — reconciling normalisation with
  conditioning.

Related: [[Open Models and Latent Channels]], [[ModelingToolkit as an Acausal Relation]],
[[Related Julia Projects]],
[[Probabilistic Types]], [[The Type Discipline of a Factor Graph]],
[[The Structural Gap to ModelingToolkit]], [[Time as a Base]], [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens),
[[Factor Graphs]], [[Everything is a Factor]], [[Messages are Inversions]],
[[Composition is Elimination]], [[Bethe Free Energy]]
