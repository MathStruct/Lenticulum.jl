#implementation

> One search loop for all structures: moves, a fit and a score go in, the best structure comes out. Greedy or with a beam, with a cheap screen before the
> fits and restarts at the end.

> Sources: original to this repository; the beam is that of `lib/Lenticulum.jl/examples/structure_clusters.jl` ([structure_clusters](../../Lenticulum.jl/examples/structure_clusters.md)), [[The Regulariser and the Loss]] §6; code: `structure_search.jl`; tests: Lenticulum `test/structure_search.jl`; measurement: `bench/structure_search.jl`

## The parts

```julia
search = structure_search(m -> [name => (() -> build_model(set)) for (name, set) in subset_moves(m.set, candidates)],
                          fit,                     # candidate -> (fitted model, score)
                          build_model(Symbol[]); key = m -> m.set, beam = 3, patience = 1)
```

The driver does not know what a model is. That keeps out of it what differs between searches: how a graph is built or edited, how a new part is warm started,
and how it is fitted. It does need a `key`, because several moves can lead to one structure, and warm starts of one structure are candidates for the same place.

- **Moves.** `subset_moves` for models that are a set of parts, edges for instance: add, remove, swap. For edits of a graph use `GraphBuilder(g)` and `transfer` ([[edits]]), for parameters `without_edge` ([[edge_diagnostics]]). A move may change several things at once.
- **Score.** BIC, or a sharper one ([[structure_scores]]).
- **Screen.** A cheap estimate for each candidate, and only the best `keep` over all moves and beams are fitted. The posterior probabilities of `edge_gates` ([[edge_gates]]) or the net value in `edge_diagnostics` can serve. Estimates of additions and removals must be on
  one scale: an estimate that always ranked removals first left no room for additions, and lost more than half a nat on average in the benchmark below.
- **Refit.** Fits have several optima. `refit` starts the chosen structure again from elsewhere; it does not change the choice of the structure.
  With `refit_rounds = true` it runs on every kept structure in every round, so it does (S9, 2026-12-25). The reason was the beam of `structure_clusters.jl`: it held the structure (3, 2) at a poor local
  optimum (BIC 1438 instead of 1299) and went on to (3, 3). That run was not repeated with the option. It costs `beam` times the number of starts in fits per round.

## What a structure is worth more than once

A structure is expanded once, but it can be *fitted* again in a later round, from another parent and so another warm start; the better fit counts. For fits that do not depend on the start `repeat_fits = false` saves
these. A fit whose structure turns out to be one already expanded (a part that vanished) is dropped.

## Beam and swaps

Linear regressions with 10 candidate columns and 60 data, the score BIC/2, all 1024 structures enumerated for comparison, 500 random problems per block (`bench/structure_search.jl`, 2026-12-25). *Gap*: how much worse the score is than the best.

| | independent columns: found, fits | correlated columns: found | gap in nats | fits |
|---|---|---|---|---|
| greedy, additions only | 99.4 %, 36 | 75.4 % | 0.448 | 34 |
| greedy | 99.6 %, 39 | 83.8 % | 0.258 | 38 |
| greedy, screened to 3 | 99.6 %, 14 | 83.2 % | 0.274 | 14 |
| greedy with swaps | 99.6 %, 68 | 87.0 % | 0.214 | 63 |
| beam 3 | 99.6 %, 80 | 94.6 % | 0.057 | 76 |
| beam 3, patience 1 | 100 %, 99 | 97.8 % | 0.030 | 97 |
| beam 3 with swaps | 99.6 %, 127 | 96.0 % | 0.046 | 119 |

With correlated columns a beam finds more than swaps for a similar number of fits. The screen here is nearly exact, which it will not be for latent variables. *Found* means the best score, not the true structure.

## Limits

- No guarantee: the search is local, and it is as good as the fits. In `structure_clusters.md` the warm start decided, not the moves.
- The best of many scores is biased downwards: the more structures are compared, the more likely one looks good by chance. Judge the result on data that the search has not seen.
- Merges of Mycelium's cluster nodes are no ready-made move. They change the approximation and not the model, so their free energies are not on one scale with a penalty for parameters.
- `map = OhMyThreads.tmap` runs the fits of a round in parallel; not measured, and the fits must then not share state (a random generator, a store).
