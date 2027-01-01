#overview

> Q62, 2027-01-01. First correction pass over the original 32 notes. Independent review and the remaining implementation checks are open.

> Sources: [[Refactor 2026-11]], [[Backlog Q Quality and Engineering]], [[Map of Content]].
> tests: `python3 tools/check_parked.py` checks the mathematical examples. It does not exercise Julia dispatch or certify a paper.

| Group | Finding and disposition | Remaining check |
|---|---|---|
| Algebraic (18) | Keep the local derivations. Correct the claims about singularities, degree bounds, conditioning, structure learning, compositional closure and identifiability. [[Regular Branches Under Approximation]] and [[Residual Measures and Branch Weights]] supply proofs. | Compare the local and homotopy paths with independent roots and finite sums. F62, F70–F73. |
| Equilibrium (3) | Keep the two factor notes. Replace obsolete package history in the overview with measure conventions. | Audit discarded solve reports, derivative paths and density transport. F74. |
| Adversarial (2) | Keep density-ratio estimation separate. Refer game semantics to [[Objectives and Owners in Statistical Games]] and retain the counterexamples. | Compare gradients and unilateral gains under G6 and G9. |
| Comparisons (3) | Keep as comparisons. Separate determinism from direction, matching from message targets, and symmetry from conservation. | Verify external API claims against pinned versions before promotion. |
| Applications (6) | Keep as proposals. Route language experiments to LenticulumLM. Add [[Electrical Impedance Tomography]] as a separate T5 design. | Measure the physics examples before claiming practical value. T5 and F75. |

No original page needs deletion. Keep existing links. For further review, split by family and record claim-level evidence, including negative results. No promotion or package release follows from these checks.
