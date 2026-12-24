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

The row V53 was found by comparing the statements of the vault with the table of [[Formal Verification in Lean]] (2026-12-24). The rows of the comparison before, V47 to V52, are done.

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| V53 | Schedules that look at the sample: invariant kernels chosen by weights that do not see their own block keep the law, and counting only the updates changes it to $\pi\sum_i w_i$; exact reverse steps chosen with feedback keep the law of the end; ancestral steps keep its mean | open | — | 2 | [[Relation and Clock Experiments#^prop-feedback\|Relation and Clock Experiments]] §8 | the samplers of several blocks may choose their clocks by the state; the statement says which choices are safe |

## The theory of PR 55

Proposed on 2026-12-24 after reading the notes that came with PR 55 (Daniel: "Do that!"). The Morse–Bott lemma ([[Morse-Bott Critical Manifolds]]) is done (V43), and so is the
answer in [[RQ-004 Is the Bethe Criterion Consistent for Structure Learning|RQ-004]] (V44). The answer in [[RQ-002 Shift Deconvolution with Three or More Noise Draws|RQ-002]] is proved too (V46).

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|

## The link to the code

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
