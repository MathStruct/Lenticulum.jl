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

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|

## The theory of PR 55

Proposed on 2026-12-24 after reading the notes that came with PR 55 (Daniel: "Do that!"). The Morse–Bott lemma ([[Morse-Bott Critical Manifolds]]) is done (V43), and so is the
answer in [[RQ-004 Is the Bethe Criterion Consistent for Structure Learning|RQ-004]] (V44). The proposed answer in [[RQ-002 Shift Deconvolution with Three or More Noise Draws|RQ-002]] is V46.

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| V45 | The error of a conditional law is at most $\delta/\max(p(A),q(A))$; `cond_real_sub_le` in `lean/Lenticulum/ConditionalVariation.lean` has $2\delta/m$ | proposed | — | medium | [[Relation and Clock Experiments]] §4 (F22) | the sharp constant, with the proof written down |
| V46 | The proposed answer to [[RQ-002 Shift Deconvolution with Three or More Noise Draws\|RQ-002]]: read the argument, then prove it or name the gap | proposed | — | medium | RQ-002 | an open question of the vault with a proposed proof that nobody has checked |

## The link to the code

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
