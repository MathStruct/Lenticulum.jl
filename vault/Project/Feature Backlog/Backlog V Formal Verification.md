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

The rows V47 to V54, found by comparing the statements of the vault with the table of [[Formal Verification in Lean]] (2026-12-24), are done, and so is V55, which came with L27. V56 to V58 are gaps that the notes themselves name (Daniel: "Add all three"); V56, the smooth dependence of converged beliefs with mean-field nodes, V57, pruned mixtures, and V58, the quartic coefficient of the soft switch, are done. V59, the cost of a shared curvature, came with F30 and is done. V62, Gaussian branches through a QR factorisation, is done; V61 is a row from elsewhere.

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| V60 | A switching Gaussian chain: the law of the switches after the latents are integrated out, and the categorical chain as a special case | open | F31 | 3 | [[Square-Root Factors and Gaussian Branches]] §6 (with F31) | the comparison of the two chains rests on it; so far checked in numbers only |
| V63 | The gradient of the log evidence of a Gaussian branch in its rows and offsets | open | — | 2 | [[Square-Root Factors and Gaussian Branches]] §4 | `log_evidence_adjoint` of `RowQR` returns it; the note only mentions that the normaliser has to be differentiated |

## The theory of PR 55

Proposed on 2026-12-24 after reading the notes that came with PR 55 (Daniel: "Do that!"). The Morse–Bott lemma ([[Morse-Bott Critical Manifolds]]) is done (V43), and so is the
answer in [[RQ-004 Is the Bethe Criterion Consistent for Structure Learning|RQ-004]] (V44). The answer in [[RQ-002 Shift Deconvolution with Three or More Noise Draws|RQ-002]] is proved too (V46).

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|

## The link to the code

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
