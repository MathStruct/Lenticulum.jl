#overview

> Section V of the [[Feature Backlog]]: the vault's theorems in Lean, and the theory they still need. What is
> proved, and how it differs from the notes, is in [[Formal Verification in Lean]]. Open rows only; a row
> that is done moves to [[Backlog Done 2026-12]] with its id. Status, priority, ids and the column *needs*
> are explained in [[Feature Backlog]], which also holds the dependency graph.

> Sources: original to this repository; the sources of each row are in its *source* column.

All rows were asked for by Daniel on 2026-12-22 ("a lot of theory that is yet to be formalized. And also
quite some theoretical problems to be solved"); *source* names the note that holds the statement. The
judgements of difficulty are expectations, not measurements.

## The diffusion learner

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|

## Games and factor graphs

The rows V49 to V51 come from comparing the propositions of the vault, and the promises in the docstrings of the packages, with the table of [[Formal Verification in Lean]]
(2026-12-24; V47, the cost of a mixture reduction, and V48, mean-field nodes, are done). V52 is the rest of V48.

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| V52 | The free energy of a hybrid graph in terms of the marginals (eq. 17 of Riegler et al.) is the one of V48 when the belief-propagation part is a forest and the beliefs are locally consistent; its stationary points are the fixed points of the hybrid message passing (their Theorem 2) | proposed | – | M | [[L-SPEC-005 The Hybrid Free Energy]] | `free_energy_gradient` relies on Theorem 2; the discrete case can reuse `junction_tree` and `isStationary_iff_exists_isFixedPoint` |
| V49 | Order of contact of two approximate relations, and the thresholds of a truncated relation | proposed | – | S | [[Relation and Clock Experiments#^prop-contact\|Relation and Clock Experiments]], [[Relation and Clock Experiments#^prop-truncation\|the same, truncated relations]] | which answers a model with a known error may accept |
| V50 | Ancestral steps with an exact Gaussian denoiser: exact conditional mean, covariance at most the exact one, on every path of the clocks | proposed | – | M | [[Relation and Clock Experiments#^prop-ancestral\|Relation and Clock Experiments]] | the only error of a sampler with block clocks and an exact denoiser |
| V51 | The gaps of mean and covariance between the two orders of two projections | proposed | – | S | [[Relation and Clock Experiments#^prop-order-gap\|Relation and Clock Experiments]] | used by the schedules of F25 and F26 |

## The theory of PR 55

Proposed on 2026-12-24 after reading the notes that came with PR 55 (Daniel: "Do that!"). The Morse–Bott lemma ([[Morse-Bott Critical Manifolds]]) is done (V43), and so is the
answer in [[RQ-004 Is the Bethe Criterion Consistent for Structure Learning|RQ-004]] (V44). The answer in [[RQ-002 Shift Deconvolution with Three or More Noise Draws|RQ-002]] is proved too (V46).

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|

## The link to the code

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
