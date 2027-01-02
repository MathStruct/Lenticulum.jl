#design

> Two frozen models can only be multiplied if it is known what their messages mean. A factor declares, per channel,
> the meaning of its message, the coordinates, the reference measure, the prior it was formed under and the
> observations it has seen. A check compares the declarations before the graph is wired. What nobody declared is
> `unknown`, and conditional independence is never `verified`.

> Sources: original to this vault (I56). The rules are those of [[Exchanging Beliefs Between Frozen Models]] §2 and of the note of V125 on gluing with a shared prior (pull request #289: `glue_law_iff`, `mul_eq_prior_mul_glue`, `likelihood_undetermined`, `not_unique_example`, `overlap_example` and `cycle_example` in `SharedPriors.lean`). code: `lib/Mycelium.jl/src/provenance.jl`; tests: `lib/Mycelium.jl/test/provenance.jl`.
>
> Theory (CT-ML wiki): [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## 1. The problem

A variable $y$ of a factor graph multiplies the messages it receives. Model $i$ has the prior $a_i(y)$ and has seen the observations $e_i$. Write $L_i(y)=p_i(e_i\mid y)$. With a wanted prior $\pi$,
and observations that are distinct and independent given $y$, the right answer is

$$
p(y\mid e_1,\dots,e_n)\propto\pi(y)\prod_i L_i(y).
$$

The numbers in a message do not show whether it is $L_i$ or $a_iL_i$. So the graph cannot see that a prior was multiplied in twice, nor that two messages hold the same observation.

## 2. What a factor declares

`Provenance(meaning; coordinates, reference, prior, evidence)`, for one channel of one factor. Every field may be left out, and is then *not declared* (`nothing`).

| field | content |
|---|---|
| `meaning` | `:likelihood` for $L_i$; `:posterior` for $a_iL_i$ up to scale; `:joint` for $a_iL_i$ with its scale. The last two *carry* their prior. A prior is a `:posterior` with `evidence = ()` |
| `coordinates` | an identity of the coordinate system, compared with `isequal`: a name, or the vector of the state labels in order |
| `reference` | an identity of the measure that a density is relative to (`:lebesgue`, `:counting`). A likelihood is a function of $y$ and needs none |
| `prior` | the prior the message was formed under: a `CategoricalBelief` or a `GaussianBelief`, or any other value, of which only the identity can be compared. For a likelihood it is the prior that was divided out, or `:none` if the model gives $p(e\mid y)$ directly |
| `evidence` | the identities of the observations in the message at query time; `()` for none. Not the training data |

**Where it lives.** In Mycelium, beside the graph: the beliefs come from LenticulumCore, and every package that defines factors to be composed depends on both. A factor type declares with a method of
`declared_provenance(factor, channel)`, whose default is `nothing`. A frozen model whose type says nothing is declared at the call, `check_composition(g; declarations = (encoder = (y = Provenance(…),),))`, which takes precedence.
Nothing is stored in the graph and no message computation calls either, so a graph without declarations runs as before.

The structural factors declare nothing by themselves. A `PriorFactor` is also used to feed in a stored message, whatever that means, so its type does not settle the question.

## 3. The check

`check_composition` takes a graph, a `GraphBuilder` (before `build`), or a list of named declarations that meet in one variable. It returns a `CompositionReport` of `PropertyCheck`s ([[checks]]). An optional `target`, itself a `Provenance`, says which
prior, coordinates and measure the result should have.

For each variable with at least two messages, or with a target:

| property | `violated` | `verified` |
|---|---|---|
| `message_meaning` | never | every meaning is declared |
| `coordinates` | two declarations differ, or two priors live on different spaces | all declared and equal |
| `reference_measure` | two messages that carry a prior differ | all of these declared and equal |
| `priors_agree` | two carried priors differ and no target decides (then no joint law has both models as marginals) | all carried priors are the same |
| `prior_counted_once` | the product of the carried priors is not proportional to the target prior; without a target, to the common prior | it is |
| `prior_support` | the wanted prior has mass where a model's prior has none (its likelihood is $0/0$ there) | it has not |
| `stable_conditionals` | never | never: `unknown` if a model was trained under another prior than the wanted one, `inapplicable` if not |

Counting is a statement about functions, not about how many messages carry a prior: a prior that is constant on its support can be counted twice without harm, and that is `verified`.

For each connected part of the graph with two factors or a cycle (one factor can close a cycle with itself):

| property | `violated` | `verified` |
|---|---|---|
| `evidence_distinct` | two factors declare the same observation, or two messages of one factor to one variable do | all declared and disjoint |
| `conditional_independence` | never | never: `unknown` as soon as two factors bring evidence or further variables, or one factor sends a variable two messages |
| `acyclic_interfaces` | never | the part is a tree. On a cycle `unknown`: agreement of neighbours is not enough |

Two rules keep a gap from passing. A field that is not declared makes its property `unknown`, unless the other declarations already show a violation. And priors are only compared as arrays, so if the coordinates or the measure are
`violated`, the three prior properties are `unknown`, and if they are undeclared, these can be `violated` but not `verified`.

So `all_verified(report)` is `false` in every composition that brings two pieces of evidence together. A caller who accepts the independence asks for the rest by name, `all_verified(report, (:coordinates, :priors_agree, …))`.

## 4. What it cannot know

- **Conditional independence.** Two worlds with the same declarations, and even the same pairwise laws, can have different joint answers.
- **Whether a declaration is true.** The check reads names. Two names for one observation, or one name for two coordinate systems, go unnoticed; one coordinate system with two names is reported as violated.
- **Whether a violation matters for this query.** A repeated observation that $y$ determines changes nothing, nor does a missing support at a state that other evidence excludes. The declarations do not hold the likelihoods. `violated` says that a condition fails, and that the answer is wrong for likelihoods in general position.
- **Which world.** `stable_conditionals` is an assumption about $p(e\mid y)$ under another prior; no declaration can show it.
- **Evidence that is shared through training**, and errors of an estimated prior beyond the tolerance.
- **An internal prior.** [[implicit_factor]] divides out the anchor that comes in, and the learned prior stays in the message. Such a message is a `:posterior` whose prior is not known; without a declared one the answer is `unknown`.

## 5. First version

Finite tables and Gaussians with a precision matrix. Extended Gaussians, mixtures and learned priors are compared by identity only. Two models that share several variables form a cycle and get `unknown`; one joint interface has to be made one variable by hand.
Not included: a repair (the report names what to divide out, and does not do it), and a use of the declarations during inference. F64 uses the check on two learned models ([[Exchanging Beliefs Between Frozen Models]] §8).

Related: [[Exchanging Beliefs Between Frozen Models]], [[Messages are Inversions]], [[Everything is a Factor]], [[LP-127 Production readiness and compositional learning]]
