#overview

> Where the work stands, for the next session to start from: the branch,
> what is next with the facts it needs, and what is open. A session that ends updates it; a
> session that starts reads it after `AGENTS.md`. History belongs in git and the notes it points
> to, not here: replace what is stale rather than appending.

> Sources: original to this repository; [[Feature Backlog]], [[Refactor 2026-11]], `AGENTS.md`

**2026-12-31.** The cloud leads. L35, Q58, Q60, Q63, Q67, L37, the first part of T4 and a proposal for the supported release (Q64, [[Supported Release]]) are merged. Eleven pull requests wait for checks or for a review by another model family, #284 is on hold. The most serious open finding: `tree_schedule` reports wrong means as exact on nearly noiseless chains (found by #291, LO-15 works on it); then Q70, gradients of `implicit_infer` that are wrong without a warning on badly conditioned curved relations.
What each needs, and what is next: [[Status Orchestrator]], "Running now".

**Proposed on 2026-12-29.** [[Backlog F Families]] F65–F69 place finite-field factors in an optional Mycelium package, `FiniteFieldFactors.jl`. FiniteFields R67–R68 supply reference cases and rule learners. Implementation awaits approval.

**Now (2026-12-28).** The ten tasks of 2026-12-27 are merged ([[Status Orchestrator]]), and nothing of that batch is running. Codex and Gemini have read the work that was merged since 2026-12-25 without a review: [[LP-124 Findings of the reviews of December 2026]] has 92 findings, and all are corrected or stated as limits (70 to 87 by Lenticulum 1 in #255 and #256, 88 to 92 by the orchestrator).
The three old sessions ("Lenticulum 1", "2", "Lean") start no new task until Daniel asks them to. Their finished rows are in [[Backlog Done 2026-12]].

**History.** Finished rows are in [[Backlog Done 2026-12]] and [[Backlog Done 2026-11]], review findings in the problem notes
([[Problem Log]]), research proposals in the notes under `vault/Research Questions/`.

## Waiting for a review

What Codex or Gemini read is in [[LP-124 Findings of the reviews of December 2026]]; what the orchestrator checked itself before that is in the history of this note (`56a7fa885`). Codex has a new week from 2027-01-02. Still unread by another model family:

| what | commit | state |
|---|---|---|
| #230, #232, #234, the changes of the site | `56a7fa885` | tests pass |
| the last version of the corrections 1 to 10 of LP-124 | this pull request | three rounds by Gemini and two by Codex, each corrected; nobody has read the corrections after the last one |
| the second round of corrections of F56 | #228 | 887 tests pass on Julia 1.13.1; Codex read the first round |
| the corrections 66 to 69 of LP-124 | #248 | scripts and notes only |
| the corrections 88 to 92 of LP-124 (`hypergradient`, `edge_gates`, the check of the energy edges) | #257 and the next | small, each with a test |
| the last corrections of #263 (`_check_end`) and #265 (`energy_discrepancy`) | #263, #265 | tests pass; the orchestrator read them |
| Q17, the rest, and L23 | #264, #266 | scripts and notes |
| T4, first part, L37, Q60 and Q64 | #291, #293, #295, #297 | scripts, tests and notes |
| the last correction of Q63 (`_residual_sweep_scan!`) | #288 | the reference scan of a test follows the NaN rule of the schedule; tests pass |

## Branches and worktrees

| checkout | branch | state |
|---|---|---|
| `~/Code/CategoryTheory/Lenticulum.jl` | `dev-danielb` | the maintainer's checkout. The orchestrator keeps `master`, `dev` and `dev-danielb` at one commit on GitHub; this checkout has to be brought along with `git pull --ff-only` |
| `~/Code/CategoryTheory/Lenticulum.jl-i53` | `claude/integrate-*` | the orchestrator's merges and corrections |
| `~/Code/CategoryTheory/Lenticulum.jl-i45`, `-s3`, `-l32`, `-review2`, `-audit`, `-q28base` | detached | the orchestrator's test runs (`-review2`: the GPU tests, `-audit`: the type audit) |
| `~/Code/CategoryTheory/Lenticulum.jl-review` | detached | read-only reviews, and runs of the scripts under review |
| `~/Code/CategoryTheory/Lenticulum.jl-codex` | `codex/q48` | Q48 uncommitted, merged by patch since: reset before the next package |
| `~/Code/CategoryTheory/Lenticulum.jl-gemini` | `gemini/review-q33` | Q33 uncommitted, for a review that is done: reset before the next package |
| `~/Code/CategoryTheory/Lenticulum.jl-glm` | `mistral/review-q11a` | only `scratch/` untracked |
| `~/Code/CategoryTheory/Lenticulum.jl-mistral` | `glm/q44` | Q44 uncommitted, merged since; reports and probes in `scratch/q44/`: reset as the Codex one |
| `~/Code/CategoryTheory/Lenticulum.jl-claude` | `claude/neon-review` | only `scratch/` untracked |

Resetting a helper's checkout: look at what is uncommitted first, then `git reset -q && git checkout -- . && git clean -fd lib`
and `git switch -c <family>/<topic> dev-danielb`. `master`,
`dev` and `dev-danielb` were brought to one commit on 2026-12-24. PR 54 (Lean, V2 to V31 without V15,
V16, V18, V24) was merged into `master` on 2026-12-24 (`02782ceae`). The later Lean work, with small corrections to V11 and V30,
followed the same day with PR 56 (`19767d527`).

Pushing: a plain `git push origin dev-danielb` works from every shell (`~/.ssh/config` maps
`github.com` to the `mathstruct` key). If GitHub itself rejects the key, push over HTTPS with `gh`'s
credentials (`git -c credential.helper= -c credential.helper='!gh auth git-credential' push https://github.com/MathStruct/Lenticulum.jl.git dev-danielb`).

Running one Lenticulum test file alone: since Q49(b) (2026-12-21), `lib/Lenticulum.jl` uses `[workspace] projects = ["test"]` with `lib/Lenticulum.jl/test/Project.toml` like the other eight packages, so `julia --project=lib/Lenticulum.jl/test ...` runs individual test files directly after `Pkg.instantiate()` in `lib/Lenticulum.jl` (include the `runtests.jl` header when a file relies on it).

## Production readiness (2026-12-29)

[[LP-127 Production readiness and compositional learning]] sets out the proposed CPU release and research tracks. See [[Feature Backlog]] for the revised order. This planning pass changes no package or session assignment.

## Next

**Next (2026-12-26): the reviews.** Everything in "Waiting for a review", by Codex from 2026-12-28, 0:37. Then the lists of the three sessions, when Daniel says so.

## Open

Open rows are in the [[Feature Backlog]] (one note per section), open limits of finished work in its done notes and in the problem notes. What
this note held alone until 2026-12-27 is now L35 and Q59 to Q61; what it had on running the helper agents is at the end of [[Backlog Done 2026-12]].
