#problem

> **Status: closed (2026-12-23).** Astra 6.3 reviewed the definitions and theorem statements of PR 54 (V2, V4, V12–V14, V17, V19, V25–V27), not the proofs. It found no
> wrong theorem. It found an operator with the wrong name, a damping value that does not work, and claims in the notes that were stronger than the theorems. Every finding was
> checked again and was right; all are fixed. A recheck of the fixes found two sentences to correct (12, 13) and nothing in the Lean statements. All are answered, except the follow-ups listed at the end.
> Related: [[Backlog V Formal Verification]] (V28), [[RQ-003 When Local Gradients Are Exact]], [[Loopy Message Passing]].

> Sources: three comments on GitHub PR 54 by Daniel (2026-12-23, headed "Codex"; at `047e8a2af` for all but V27, at `8e9640550` for V27, the recheck at `76551329f`); AutoBayes,
> arXiv:2503.18608, Definitions 20 and 27–29, read again; scratch computations of the answering session. Code: `lean/Lenticulum/`.
>
> Bibliography: [[Bibliography#^stclere2025autobayes|St Clere Smithe & Perin 2025]]

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | **V17:** `localGradient` was called AutoBayes' Definition 29, but it freezes each game's own inversion, which Definition 29 does not. Exact inversions make the frozen operator exact and not Definition 29: $-\tfrac38$ against $-0.272$ on a binary example | right; recomputed by differences | renamed to `frozenLocalGradient`; [[RQ-003 When Local Gradients Are Exact]] tells the two apart; the example is proved in Lean; four other notes corrected |
| 2 | **V26:** "damping $0.2$ is enough" is wrong for Mycelium's `damping` | right: radius $1.033$ at $0.2$, and the run diverges. The session had damped the whole round trip, while flooding damps the factor messages only | the note gives $0.5$, with the radii |
| 3 | **V19, V13:** second moments do not make the entropy finite; the summaries left that condition out | right | all three conditions stated in the Lean headers and in [[Formal Verification in Lean]] |
| 4 | **V4:** "not for data on a curve" is wrong as an exclusion: on the circle $\Phi$ is convex for smoothing above $1$ | right, by the Hessian | [[Implicit Diffusion Learners]] §4 corrected |
| 5 | **V26:** `precisions_converge` does not apply to `triples`, whose factors do not vanish at zero; `exact_of_fixed` does not take a fixed point of `step` | right | said in Lean and in the note, with the missing steps |
| 6 | **V13:** `freeEnergy_eq_kl` was a bare identity for any $Z_f$; the free energy is a **shifted** divergence; the converse of the closure lemma for several channels is false at single points | right | the identity is now `freeEnergy_eq_shift`, and `freeEnergy_eq_kl` has the hypotheses; the counterexample is in [[Switching Constraint Factors]] |
| 7 | **V12:** half log-odds, not log-odds; $J$ symmetric with a zero diagonal | right | said in Lean and in the note |
| 8 | **V27:** without priors an uninformative start can stay flat although the matrix condition holds; the practical guidance left the start out | right, by hand | example and restriction in the note, the guidance and V28 |
| 9 | **V27:** the convention for stored messages, the clause for zero rows in `Start`, "enters the range" | right: the run of one factor with unit priors stays at $-\tfrac12$ | convention in the Lean header; the remark on the uninformative start rewritten |
| 10 | **V27:** what a step reads, the pairs without a coupling, bounded gaps | right | said in Lean and in the note |
| 11 | **V27:** `StaysNonneg` concerns the quadratic part only; the damping example lacked its units and linear terms | right | wording changed; prior precisions, linear terms and radii given |
| 12 | (recheck of the fixes at `76551329f`) **V4:** the circle's Hessian lacked the node's weight $\lambda s^2$ | right, also by differences; the conclusion for $s > 1$ stands | [[Implicit Diffusion Learners]] §4 |
| 13 | (recheck) **V27:** "positive semidefinite with the same weights" does not say what one sweep needs: one vector $d$ that makes every factor diagonally dominant | right: in the reviewer's example the bound fails after one and two sweeps | condition and example in [[Loopy Message Passing]] |

Confirmed by the reviewer: the signs and definitions of V2, V14, V25 and the Gaussian elimination in V27 (12 small graphs, against a dense solve), and the graph on which no
damping helps.

Left for V28, all done since (V29 has since done Definition 29 and the link from a fixed point of `step` to `exact_of_fixed`; V30 the rest): Definition 29 as an operator on games; the two links between `step` and the statements of V26; existence and uniqueness of the exact mean as part of V27's
corollary is not stated either, but follows from the condition.
