#overview

> Section S of the [[Feature Backlog]]: edits, moves, gates, scores and a search driver. Open rows only; a row that is
> done moves to [[Backlog Done 2026-11]] with its id. Status, priority, ids and the column *needs*
> are explained in [[Feature Backlog]], which also holds the dependency graph.

> Sources: original to this repository; the sources of each row are in its *source* column.

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| S1 | Template edits of plated graphs, stable ids | planned | — | low | [[L-SPEC-011 Plate Edits]] | edits and `as_plate` take about 15% of a search today |
| S2 | Moves and warm starts as library code (beam search, final refit) | proposed | — | low | `lib/Lenticulum.jl/examples/structure_clusters.md` | the example's beam with refit reaches the best fit in 62% of the gradient search's time; a reusable driver would serve other families |
| S7 | A structure-search driver in the library: move sets (edits, gates, cluster merges), the scores above, beams, restarts and a final refit | proposed | S2, S6 | medium | [[The Regulariser and the Loss]] §5–§6; `lib/Lenticulum.jl/examples/structure_clusters.md` | every search today is example code; merges the "moves and warm starts" row above |
| S8 | **Gates beyond one linear variable**: candidate edges between latent variables (weight times latent variable, both unknown), learning $\pi$ and the slab by the evidence, and the marginals of the other variables averaged over the gates | proposed | S4 | low | [[edge_gates]], limits | S4 covers weights that enter linearly with known inputs; factor analysis and the structure examples have products of two unknowns |
