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

The rows V48 to V51 come from comparing the propositions of the vault, and the promises in the docstrings of the packages, with the table of [[Formal Verification in Lean]]
(2026-12-24, with V47, the cost of a mixture reduction, which is done).

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| V48 | Mean-field nodes: the normalised product of the messages $\exp\mathbb E_q[\log f]$ of all factors at a variable is the best update of its marginal with the others fixed. If the belief-propagation part is a forest and the mean-field nodes split it into independent clusters, the merged free energy is $\operatorname{KL}(q\Vert p)-\log Z$ for the factorised $q$, so at least $-\log Z$. Without these conditions it can be lower: a loopy triangle of spins with the factors $1-xy/2$ has $-\log8<-\log7$ at uniform messages | proposed | – | M | [[L-SPEC-005 The Hybrid Free Energy]], docstring of `bethe_free_energy` | the library promises an upper bound on $-\log Z$ under these conditions |
| V49 | Order of contact of two approximate relations, and the thresholds of a truncated relation | proposed | – | S | [[Relation and Clock Experiments#^prop-contact\|Relation and Clock Experiments]], [[Relation and Clock Experiments#^prop-truncation\|the same, truncated relations]] | which answers a model with a known error may accept |
| V50 | Ancestral steps with an exact Gaussian denoiser: exact conditional mean, covariance at most the exact one, on every path of the clocks | proposed | – | M | [[Relation and Clock Experiments#^prop-ancestral\|Relation and Clock Experiments]] | the only error of a sampler with block clocks and an exact denoiser |
| V51 | The gaps of mean and covariance between the two orders of two projections | proposed | – | S | [[Relation and Clock Experiments#^prop-order-gap\|Relation and Clock Experiments]] | the closed forms measured in F25 |

## The theory of PR 55

Proposed on 2026-12-24 after reading the notes that came with PR 55 (Daniel: "Do that!"). The Morse–Bott lemma ([[Morse-Bott Critical Manifolds]]) is done (V43), and so is the
answer in [[RQ-004 Is the Bethe Criterion Consistent for Structure Learning|RQ-004]] (V44). The answer in [[RQ-002 Shift Deconvolution with Three or More Noise Draws|RQ-002]] is proved too (V46).

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|

## The link to the code

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
