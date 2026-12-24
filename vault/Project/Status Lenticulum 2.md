#overview

> What the cloud session "Lenticulum 2" does next, what it finished, and what it asks. The session keeps this note itself. The rules
> are in `AGENTS.md`, "The cloud sessions". Its field: experiments with relations, diffusion clocks and implicit diffusion.

> Sources: original to this repository; [[Feature Backlog]], [[Status]], `AGENTS.md`

**Sections of the backlog:** [[Backlog F Families]]; then the rows on energies in [[Backlog L Learning]] (L13, L14, L16, L17, L23).

## Next, in this order

1. **F16**, **F17**, **F18**: exact switch overlays, an editable categorical relation, and frozen models exchanging beliefs.
2. **F2**, then what needs it: the calibration benchmark.
3. **F33** and **F34**, both from F32 and both changes to the library; **F35**, from F30.

A row that turns out to be too large is split: do the first part, and write the rest as a row of its own.

## Done, not yet moved to the done note

- **F31** (2026-12-24, next in the list; branch `claude/f31-switching-chain`, on top of F30; not reviewed). A switching Gaussian chain on strings against a bigram and a categorical chain (`bench/switching_chain.jl`, standard library only; text in `bench/data/prose.txt`), [[Square-Root Factors and Gaussian Branches]] §6. At equal parameters it is not better than the categorical chain, which it contains, and its exact table is $K^L$ instead of $K^2$. Copy is learned through the coupling; parity by no model, although two can represent it. For a reviewer: the embedding of the categorical chain, and whether the training of the two chains is a fair comparison. Checks: the script in full (`-t 4`) and at smoke size, `check_notes.py`, the vault build. Not run: package suites (no library code changed), Julia 1.13, Lean.
- **F30** (2026-12-24, Daniel: "Watch PR 84, start F30"; branch `claude/f30-switching-quadratics`, on top of `claude/f32-review`; reviewed by Codex, the four findings answered in the same pull request, the answers not reviewed). Switches between quadratics of one shared curvature (`bench/switching_quadratics.jl`, standard library only), [[Universal Approximation by Switching Quadratics]] §6–§7. The best offsets in closed form, the infimum of the error for any number of branches, and a lower bound on their number: the distance to a sphere in dimension $d$ needs $\epsilon^{-d}$ up to a constant. On the two targets in the plane 16 fitted centres do better than a net of 64. New row F35. For a reviewer: the uniform bound between grid points (`uniform` in the script). Checks: the script in full (`-t 4`) and at smoke size, `check_notes.py`, the vault build. Not run: package suites (no library code changed), Julia 1.13, Lean.
- **F32** (2026-12-24, Daniel: "Start F32"; branch `claude/f32-symmetry-learner`; reviewed by Codex, the five findings answered in `claude/f32-review`, LP-123 rows 27–31, the answers not reviewed). The library and trained networks on the symmetry fixtures: adapter `circle` (`bench/adversarial/circle.jl`, `families.jl`) and `bench/symmetry_learner.jl`; [[Small Adversarial Cases for Relational Models]] §4. On the exact energy F27 and L29 pass; F29, L28 and L30 miss where the curvature vanishes. A plain network keeps 3 to 8 isolated minima of the circle, a network of the squared radius keeps the orbit. A graph with the sensor as a factor does not return the intersections by default, because a channel without evidence is anchored at 0. New rows F33 and F34. Checks: the script in full (`-t 3`) and at smoke size, `bench/adversarial/runtests.jl` with and without `--families`, `check_notes.py`, the vault build. Not run: package suites (no library code changed), Julia 1.13, Lean.
- **F26** (2026-12-24, next in the list; branch `claude/f26-feedback-schedules`; not reviewed). Schedules that look at the sample (`bench/feedback_schedules.jl`, standard library only), [[Relation and Clock Experiments]] §8. With exact reverse kernels of block clocks the choice of the next step may depend on the sample. With invariant kernels it can bias the law; choosing a block by the values of the other blocks only, with waiting counted, is safe. On a Gaussian pair none of the three feedback rules tried beats taking turns beyond the noise. For a reviewer: the three parts of the proposition. Checks: the script in full and at smoke size, `check_notes.py`, the vault build. Not run: package suites (no library code changed), Julia 1.13, Lean.
- **F25** (2026-12-24, next in the list; branch `claude/f25-directional-order`, on top of F23; not reviewed). The order of two directional VP steps (`bench/directional_order.jl`, standard library only), [[Relation and Clock Experiments]] §7. Closed forms for the gaps of the mean (second order in the step) and the covariance (third order), zero for parallel and orthogonal directions. A stationary start hides the gap in the law of the end, not in the joint law with the start. Rounds of small steps remove it like $1/n$, symmetric ones like $1/n^2$. For a reviewer: the formula of the covariance gap. Checks: the script in full and at smoke size, `check_notes.py`, the vault build. Not run: package suites (no library code changed), Julia 1.13, Lean.
- **F23** (2026-12-24, Daniel: "Watch PR 67, start F23"; branch `claude/f23-block-clock-paths`; not reviewed). Synchronous, staggered, alternating and held block clocks on a correlated Gaussian pair (`bench/block_clock_paths.jl`), [[Relation and Clock Experiments]] §6. With an exact denoiser the ancestral sampler has the exact conditional mean on every path and a covariance that is too small, least on the synchronous path. A predictor trained at equal clocks fails when the clocks differ, one trained at independent clocks does not. For a reviewer: the proposition on ancestral steps, and whether the training of the two predictors is a fair comparison. Checks: the script in full (`-t 4`) and at smoke size, `check_notes.py`, the vault build. Not run: package suites (no library code changed), Julia 1.13, Lean.

## For a GPU

Nothing yet.

## Questions

None. The orchestrator merges this session's pull requests.
