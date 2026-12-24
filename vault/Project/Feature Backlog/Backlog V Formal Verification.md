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

Proposed on 2026-12-24 after reading the notes that came with PR 55 (Daniel: "Do that!"). Not a row yet: the Morse–Bott lemma ([[Morse-Bott Critical Manifolds]]), which none of these
needs, and the proposed answers in [[RQ-002 Shift Deconvolution with Three or More Noise Draws|RQ-002]] and [[RQ-004 Is the Bethe Criterion Consistent for Structure Learning|RQ-004]], whose arguments are to be read closely first.

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|

## The link to the code

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| V15 | An executable reference in Lean: sum-product on discrete trees over $\mathbb Q$, proved to give the marginals and $Z$, run on random trees to write cases that Mycelium's suite reads and compares with | proposed | — | low | [[Formal Verification in Lean]], "What a proof here does and does not give" | the nearest thing to verifying the Julia code: an oracle that is itself proved. The suites already compare with enumeration, so its gain is to be weighed first. The mathematics is done: on a graph without cycles belief propagation gives the marginals (`lean/Lenticulum/BetheTreeFixed.lean`, for real potentials $> 0$). Left: the program over $\mathbb Q$, its equality with that statement, and the reader in Mycelium's suite |
| V42 | Theorem 4 of [[Universal Approximation for Implicit Diffusion Learners]] without time features that separate a level, for $\alpha_k > 0$: the node sum maps the polynomials of degree at most $d$ onto themselves | proposed | — | low | the remark in §4 of that note; `denseC_polyFun`, `pinkusDensity` | drops a hypothesis on the predictor; the argument is written down but not reviewed |
