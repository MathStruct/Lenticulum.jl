#problem

> **Status: closed (2026-12-24).** `master` and `dev` had different versions of [[Scalar and Multivariate Energy]]. The note now holds what is right in both, and corrects errors that all versions shared. Written by Claude Opus 5.6, reviewed read-only by Codex `gpt-6.2-sol` with a recheck. The review found nothing correct in either version that is missing.
> Related: [[LP-118 Findings of the review of PR 55]], [[RQ-015 Scalarisation Under Composition]], [[Formal Verification in Lean]].

> Sources: the review and its recheck (2026-12-24). Code: `bench/adversarial/formulas.jl` (testsets "gradient of the scalarisation gap", "Fisher metric from conditional log-densities").

`master` had the theorem and proof callouts, `dev` the corrected statements on convexity, conditioning and morphisms of games. The merge of 2026-12-23 joined them. Errors in all versions, corrected since:

| # | error | now |
|---|---|---|
| 1 | §6: the full derivative of a composite left out that $\theta$ moves the downstream sampling law, through the pushforward prior | the term $\ast_0$; a random check that misses without it |
| 2 | §6: dropping off-diagonal terms and scalarising early "do not interact" | true for linear scalarisations; otherwise the terms differ by derivatives of the Jensen gap |
| 3 | §6: $\mathbb E[J^\top J]$ was called the Fisher metric for any per-component split | needs regular conditional log-densities and the mean under the model |
| 4 | §3: the entropy lies in the cone | false for differential entropies; nothing in §4 and §5 needs it |
| 5 | §7: `islinear` was said to steer composition | only `jensen_gap` uses it |

The review also found missing hypotheses: continuity and integrability for §5, the Gauss–Newton remainder, both implicit function theorems, maximum likelihood. The recheck found three new sentences too strong and two assertions that could not fail. All were right and are fixed; the wording of these last fixes was not reviewed again.
