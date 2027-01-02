#comparison

> **"The Prolog of machine learning"** — how apt is that, and where does it fall short?
>
> Modes describe which arguments are supplied. A logical program can also specify recursion, substitutions and alternative answers beyond the scope of a single grounded factor graph.
>
> The slogan is also, in its most literal reading, already taken — see §8.

> Sources: Somogyi, Henderson & Conway, *The execution algorithm of Mercury*; Dechter, *Bucket Elimination: A Unifying Framework for Reasoning*, Artificial Intelligence 113, 1999 (and Constraints 2(1), 1997); Bistarelli, Montanari & Rossi, *Semiring-Based Constraint Satisfaction and Optimization*, JACM 44(2):201–236, 1997; with Fargier, Schiex & Verfaillie, *Semiring-based CSPs and Valued CSPs*, Constraints 4:199–240, 1999; Richardson & Domingos, *Markov Logic Networks*, Machine Learning 62, 2006; De Raedt, Kimmig & Toivonen, *ProbLog*, IJCAI 2007; Sato & Kameya, *PRISM*; Poole, *First-order probabilistic inference*, IJCAI 2003; code: `messages.jl`
> tests: `tools/check_parked.py` (selected mathematical examples only)
>
> Bibliography: [[Bibliography#^somogyi1996mercury|Somogyi et al. 1996]] · [[Bibliography#^dechter1999bucket|Dechter 1999]] · [[Bibliography#^bistarelli1997semiring|Bistarelli et al. 1997]] · [[Bibliography#^fargier1999valued|Bistarelli et al. 1999]] · [[Bibliography#^richardson2006mln|Richardson & Domingos 2006]] · [[Bibliography#^deraedt2007problog|De Raedt et al. 2007]] · [[Bibliography#^sato1997prism|Sato & Kameya 1997]] · [[Bibliography#^poole2003first|Poole 2003]]
>
> Theory (CT-ML wiki): [Hypergraph Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Hypergraph-Category) · [Frobenius Monoid](https://mathstruct.org/CategoryTheory-ML-Wiki/Frobenius-Monoid) · [Rig (semirings)](https://mathstruct.org/CategoryTheory-ML-Wiki/Rig) · [Cospan](https://mathstruct.org/CategoryTheory-ML-Wiki/Cospan)

## 1. The scorecard

| Prolog has | here |
|---|---|
| relations, not functions | ✓ the whole design |
| modes | a useful analogue of `Polarity` |
| unification as the merge operation | ≈ `combine`, closely |
| a declarative/procedural split | compare search with scheduling |
| execution in the **boolean** semiring | ✓ same framework, different semiring |
| **quantification, recursion, schemas** | ✗ — the real gap |
| enumeration of all solutions by backtracking | ✗ |
| negation as failure | ✗ |

## 2. Modes and polarities

Both interfaces specify which arguments are available to a call.

A Prolog predicate has no fixed direction: `append(X, Y, Z)` can be called as
`append([1,2], [3], Z)` to concatenate, or as `append(X, Y, [1,2,3])` to enumerate every way of
splitting a list. Which arguments are bound at the call site is the **mode**, and asking whether
a predicate can be run in a given mode is **mode analysis**.

`supports_polarity` declares the availability of a factor algorithm. It does not establish termination, completeness or the number of answers.

> [!important] Mercury is the precedent for what `supports_polarity` should become
> [[The Type Discipline of a Factor Graph]] §3.4 records that polarity legality is currently
> *declared by the factor author* and ought to be *decided*. The logic-programming community
> hit that exactly and answered it: **Mercury** is Prolog with a **statically checked mode
> system** and **determinism declarations** (`det`, `semidet`, `nondet`, …), verified at compile
> time rather than trusted.
>
> Mercury's contribution over Prolog is precisely the ambition of that §3.4 — so if the
> question is "what would a well-typed version of this look like", the answer has existed since
> the 1990s and it is worth reading rather than re-deriving.

Direction and determinism are independent. $y=x+1$ works uniquely in either direction. A solver supporting only $x\mapsto\{y:y^2=x\}$ can return two answers. A Mercury mode also tracks instantiation information richer than an observed flag.

## 3. Unification is close to `combine`

Both operations pool constraints from two sources about the same object, and the
correspondence runs surprisingly deep:

| Prolog | here |
|---|---|
| unbound variable | `TrivialBelief` — the unit of `combine` |
| ground term | `DiracBelief` |
| partially instantiated term | a proper belief with finite precision |
| unification | `combine` |
| **unification failure** | `combine` **throwing** on contradictory `DiracBelief`s |
| most general unifier — least commitment | the pooled belief |

That fifth row is both illuminating and subtly different operationally. `messages.jl` throws
on two disagreeing Diracs (*"Two Dirac beliefs disagreeing is a wiring error"*), which
identifies the same contradiction as unification failure — except that Prolog catches
unification failure and **backtracks** to alternative clauses, whereas `combine` aborts the
inference call.

Where it differs: unification is **exact and idempotent**; `combine` is graded and, for
Gaussians, *sharpening* (precisions add, so combining a belief with itself is not that belief —
see [[Acausal Composition is a Hypergraph Category]] §7's note that the special Frobenius axiom
fails). Prolog's idempotence is a consequence of its boolean semiring, which is §4.

## 4. Boolean elimination for finite constraints

This is the technical statement that makes the comparison precise rather than suggestive.

[[Energy-Based Factor Graphs]] §3 sets up two semirings and shows they are endpoints of a
temperature: sum-product at $T=1$, min-sum at $T=0$. There is a **third**, and it is
Prolog's:

| semiring | eliminate / combine | is |
|---|---|---|
| $(\vee, \wedge)$ | disjunction / conjunction | **constraint satisfaction — Prolog** |
| $(\min, +)$ | minimise / add | energy minimisation — min-sum |
| $(+, \times)$ | marginalise / multiply | probability — sum-product |

Dechter's **bucket elimination** is the unifying framework: one algorithm parameterised by the
operators, covering constraint satisfaction, constraint optimisation and probabilistic
inference. Bistarelli, Montanari and Rossi's **semiring-based constraint solving** makes the
same point from the constraint side — hard CSP, weighted CSP, fuzzy and probabilistic
constraints are one framework with different semirings.

Finite grounded constraint satisfaction and sum-product inference share an elimination pattern. Boolean conjunction is idempotent while multiplication of general likelihoods is not. Full Prolog execution also handles substitutions, control and recursion.

## 5. Declarative versus procedural

Distinguish the relation specified from the procedure used to query it.

[[Depth in Implicit Learning]] §5 draws exactly this distinction here without naming the
precedent:

| the graph is | reading | order-dependent? |
|---|---|---|
| a hypothesis class — which relations hold | **declarative** | no |
| an elimination order — how to compute | **procedural** | yes |

A recursive search may loop. Loopy BP may diverge or converge to inaccurate beliefs. Exact means under convergence require additional Gaussian hypotheses. These are different failure mechanisms.

## 6. The real shortfall: schemas versus ground instances

Here is where the slogan overreaches, and it is one thing rather than several.

A Prolog program is a **schema over an unbounded domain**:

```prolog
append([],     Y, Y).
append([H|T],  Y, [H|Z]) :- append(T, Y, Z).
```

Two clauses define a relation on lists of *any* length. Variables range over an unbounded
universe; recursion generates an unbounded family of ground relations; and the *structure* of
the answer is produced by unification rather than fixed in advance.

A factor graph has a **fixed, finite** set of variables and factors, built by hand before
inference starts. There is no quantifier, no recursion, no way to write "for every adjacent pair
of poses, this relation holds" as a schema that instantiates itself against the data.

> [!important] Related structural gaps in the vault
> - [[The Structural Gap to ModelingToolkit]] §4: subsystems are not first-class nested
>   components. `Mycelium` now supports flat finite replication with tied parameters via
>   `plate!` and explicit weight tying via `factor!(...; params = :key)`, which closes the
>   earlier weight-tying gap ([[GANs as Two Factors]] §2), but nested composable components
>   remain missing.
> - [[Acausal Composition is a Hypergraph Category]] §6: the decorated-cospan formalisation of
>   subgraph-as-factor, unimplemented — with `oapply` in Catlab as the existing answer
>   ([[Related Julia Projects]] §9).
>
> Both point to **"there is no full language for nested or data-dependent graph generation"**,
> and Prolog is the most ambitious version of what such a language could be.

Two levels of ambition are worth separating. MTK-style components are *macro* instantiation —
finitely many copies, known before you start. Prolog's recursion is *unbounded and
data-dependent* — the graph depends on the input. The second is much harder, and if it were
ever wanted, the relevant technology is **lifted inference**: doing message passing on the
first-order structure without grounding it out.

## 7. Also missing, and worth being clear about

**Enumeration.** Prolog returns *all* solutions by backtracking, if the search ends. Message passing returns one
belief or one argmin — sum-product gives marginals, min-sum gives the best configuration,
neither enumerates. Even though `Mycelium` now supports `MixtureBelief` pooling ([[messages]] §1),
message passing does not enumerate all branches by backtracking, and [[Branches and the Discriminant]]
is where the vault records that a branch point is where continuous local machinery fails.

**Negation.** Prolog has negation as failure under a closed-world assumption. This project has
no negation at all, and it is awkward to add: $-E$ is not a valid energy, since energies are
bounded below. The nearest thing is a negative weight in a sum of energies — which is what
contrastive decoding does ([[Language Models]] §6) — and that is a weighting, not a negation.

## 8. The slogan is taken, in its most literal reading

"Prolog plus weights" exists and is mature. **Markov Logic Networks** (Richardson & Domingos)
are exactly that: first-order formulas with weights, grounded into a Markov random field —
*i.e.* into a factor graph — with the weights as energies and inference by message passing or
MCMC. **ProbLog** and **PRISM** do the probabilistic-Prolog version directly, and the field is
**Statistical Relational Learning**.

So the honest position:

> **MLN and SRL already occupy "the Prolog of machine learning"** — for *discrete, symbolic*
> relations over logical atoms, with the schema-and-grounding story this project lacks entirely
> (§6).

What is left that is genuinely different is the other fragment. MLN factors are weighted
formulas over discrete atoms; here a factor may be a **continuous residual, a solver, an ODE, a
diffusion prior or a neural network**, over $\mathbb{R}^n$. The logic side has the
quantification and lacks the continuous learned relations; this side has the continuous learned
relations and lacks the quantification.

## 9. A more accurate slogan

Two candidates, both more defensible than the original:

- **"The Mercury of differentiable modelling."** Mercury's advance over Prolog is the
  statically-checked mode and determinism system, which is precisely what `supports_polarity`
  and `isunidirectional` are reaching for and precisely what
  [[The Type Discipline of a Factor Graph]] §3.4 wants decided rather than declared.
- **"Statistical relational learning over continuous, learned relations."** Longer, unlovely,
  and it names the gap it fills relative to the existing field.

The original slogan is not wrong so much as *ambitious in the direction the project is weakest*.
It claims the schema-and-quantification half, which is absent, rather than the modes-and-graded-
truth half, which is the actual contribution.

## Sources

- Somogyi, Henderson & Conway, *The execution algorithm of Mercury* — the mode and determinism
  system.
- Dechter, *Bucket Elimination: A Unifying Framework for Reasoning*, Artificial Intelligence
  113, 1999 (and Constraints 2(1), 1997) — one algorithm across CSP, optimisation and
  probabilistic inference.
- Bistarelli, Montanari & Rossi, *Semiring-Based Constraint Satisfaction and Optimization*,
  JACM 44(2):201–236, 1997; with Fargier, Schiex & Verfaillie, *Semiring-based CSPs and Valued
  CSPs*, Constraints 4:199–240, 1999.
- Richardson & Domingos, *Markov Logic Networks*, Machine Learning 62, 2006.
- De Raedt, Kimmig & Toivonen, *ProbLog*, IJCAI 2007; Sato & Kameya, *PRISM*.
- Poole, *First-order probabilistic inference*, IJCAI 2003 — lifted inference.

Related: [[Channels and Polarity]], [[The Type Discipline of a Factor Graph]],
[[Energy-Based Factor Graphs]], [[Depth in Implicit Learning]],
[[Branches and the Discriminant]], [[The Structural Gap to ModelingToolkit]],
[[Acausal Composition is a Hypergraph Category]], [[Related Julia Projects]],
[[Loopy Message Passing]], [[messages]]
