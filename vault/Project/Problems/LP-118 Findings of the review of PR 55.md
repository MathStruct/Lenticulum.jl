#problem

> **Status: closed (2026-12-23).** Claude Opus 5.6 read the notes, the benchmark code and the backlog rows of PR 55 (written by Codex) at `957c04b1a`. It found no mathematical error.
> It found prior work credited too weakly, reference fixtures filed as if they measured the library, and one measurement that could not fail. These are fixed. Daniel decided
> the order of the proposals and the scope of two research questions the same day.
> Related: [[Backlog F Families]] (F32), [[Small Adversarial Cases for Relational Models]], [[Implicit Differentiation Modulo Latent Symmetries]].

> Sources: the review of GitHub PR 55 (2026-12-23); Arbel & Mairal, *Non-Convex Bilevel Games with Critical Point Selection Maps*, Theorems 1 and 2, Propositions 4 and 6, read for finding 1. Code: `bench/adversarial/symmetry.jl`, `bench/adversarial/formulas.jl`.
>
> Bibliography: [[Bibliography#^arbel2022selection|Arbel & Mairal 2022]]

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | [[Implicit Differentiation Modulo Latent Symmetries]] cited Arbel and Mairal "for comparison", but their equation (4) is the note's formula for the state derivative at a local minimiser | right, by reading the paper | the note says what is theirs and what it adds |
| 2 | F27–F29 and L28–L30 were filed as done, though they compare analytic formulas with themselves and every family adapter skips them; no open row asked for a measurement of the library | right: the adapters return no result for these ids | called reference fixtures in the done note, the README, the catalogue and [[Status]]; new row F32 |
| 3 | `restored_kernel` of L28 added the sensor's Hessian and subtracted it again, so it passed whatever an edit did. The point chosen has a kernel with and without the sensor | right, by reading | the Hessian is summed from the edited factor list at a point where the sensor had removed the kernel; the control keeps the deleted factor and gets 0, tested in `runtests.jl` |
| 4 | The formulas for clocks, square-root factors and soft switches had no test in the repository, only scratch runs named in the pull request | right | `bench/adversarial/formulas.jl`, run by `runtests.jl`; the formulas hold on random instances |
| 5 | Theorems and proofs in bold, while `master` has callouts since PR 52 and PR 53 | right; `dev` did not have the convention yet | converted, with ids; wording as before apart from the split of statement and proof in [[Local Clocks for Diffusion Factors]] |
| 6 | The F row of [[Feature Backlog]] stopped at F18 | right | extended |
| 7 | 16 open proposals (the review said 15), all of medium priority | a judgement | Daniel, 2026-12-23: go through all of them, order proposed by the session. It is in [[Feature Backlog]], starting with I45 |
| 8 | RQ-026 and RQ-028 read more like engineering experiments than research questions | a judgement | Daniel, 2026-12-23: they can be both. Each names its backlog rows and says when a row is done and when the question is answered |
| 9 | (Codex `gpt-6.2-sol`, on the fixes) the new L28 check took the first interior sensor: it stopped with an error when that one was almost tangent, and failed on an index when there was none | right, reproduced | the sensor farthest from tangency is used, and a clear error when there is none or when all are too close to tangency for the rank test (the recheck's one remark); tested |
| 10 | (Codex) the total variation test also passed without renormalising by the event | right: that distance is at most $\delta$ | the test requires cases where the conditional distance exceeds $\delta$ |
| 11 | (Codex) Proposition 4 of Arbel and Mairal already has the gradient of the outer objective, not only the state derivative | right, by reading the paper | credited in the note |
| 12 | (Codex, on the merge with `master`) [[Scalar and Multivariate Energy]], errors older than the merge: the whole space listed as a pointed cone and $+\infty$ as a real number; the squared norm called monotone; integrability left unspecified; the exact fit formula claimed for `NonlinearFactor` | right, by the definitions, `lean/Lenticulum/StatisticalGame.lean` and `local_free_energy` in `nonlinear.jl` | corrected in the reconciled note |
| 13 | (Codex) the first test of that note checked the upstream coordinate only and accepted a zero gap in the concave case | right | the downstream coordinate, the pushforward prior and a strict concave gap are tested, with controls |

Checked in the review: the derivations by reading, and the main formulas on 400 random systems in a scratch script, of which `formulas.jl` is the version kept.

**Not checked:** the section numbers cited for Dellaert & Kaess, Bao et al. and Du et al., and the number of Pinkus's theorem. The random checks support the formulas; they do not prove the theorems. No package suite was run, since no package code changed.
