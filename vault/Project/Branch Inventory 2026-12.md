#overview

> Inventory of the remote branches of MathStruct/Lenticulum.jl, taken 2026-12-27 after `git fetch origin` (the clone was unshallowed first). Nothing was deleted and no branch was changed. Of the 279 remote branches, 268 are merged into `origin/master`; 11 are not. Of the unmerged ones, 2 have patches that are not on master, none has all its patches on master, and 9 are kept. The keep rule takes precedence: 44 merged branches are kept as well, because they are in the keep list or have a last commit within two days.

> Sources: `git branch -r --merged origin/master`, `git branch -r --no-merged origin/master`, `git cherry origin/master <branch>`, `git rev-list --count`, `git log`, `gh api repos/MathStruct/Lenticulum.jl/pulls?state=all` (224 pull requests, 3 pages); the keep rule of `AGENTS.md`, "The orchestrator" and "Lenticulum Orchestrator" task brief.

## Counts

| Group | Branches |
|---|---|
| Remote branches | 279 |
| Merged into `origin/master` | 268 |
| Merged, group "merged" (not kept) | 224 |
| Merged, kept (keep rule) | 44 |
| Not merged | 11 |
| Not merged, all patches on master | 0 |
| Not merged, has patches not on master | 2 |
| Keep (unmerged) | 9 |
| Keep, total (merged and unmerged) | 53 |

Definitions used: "merged" is ancestry (`--merged origin/master`). "All patches on master" means every commit of the branch has an equivalent patch on master in `git cherry` ("-"). "Last two days" means the branch's last commit is after 2026-12-25 23:19 UTC.

## Merged (not kept)

Every commit of these is on `origin/master`. Plain list:

- `backlog/jepa-rows`
- `claude/ce-review-fixes-2`
- `claude/compassionate-bell-63k4me`
- `claude/elegant-fermi-kbqbqo`
- `claude/f11-learned-shares`
- `claude/f11-solve-sampler`
- `claude/f12-clean-energy`
- `claude/f12-sampling`
- `claude/f16-overlay-sampling`
- `claude/f17-editable-categorical`
- `claude/f18-frozen-models`
- `claude/f2-calibration`
- `claude/f22-rare-evidence`
- `claude/f23-block-clock-paths`
- `claude/f24-port-clocks`
- `claude/f25-directional-order`
- `claude/f26-feedback-schedules`
- `claude/f3-energy-threshold`
- `claude/f30-switching-quadratics`
- `claude/f31-f16-review`
- `claude/f31-switching-chain`
- `claude/f32-review`
- `claude/f32-symmetry-learner`
- `claude/f33-free-channels`
- `claude/f34-orbit-pullback`
- `claude/f35-own-curvatures`
- `claude/f45-gaussian-states`
- `claude/f46-redundant-arm`
- `claude/f47-mixture-evidence`
- `claude/f48-orbit-answers`
- `claude/f49-orbit-spheres`
- `claude/f4f-twisted`
- `claude/f50-weak-evidence`
- `claude/f51-smc-level`
- `claude/f52-torus`
- `claude/f53-clean-energy-dims`
- `claude/f55-twisted-more`
- `claude/f57-flat-bound`
- `claude/f57-flat-directions`
- `claude/f58-rigid-body`
- `claude/i14-sweep-spectrum`
- `claude/i34-chain-scan`
- `claude/i36-graph-batch`
- `claude/i47-curvature-threshold`
- `claude/i47-review-fixes`
- `claude/i48-device-spectrum`
- `claude/i49-iterated-smoother`
- `claude/i50-kalman-covariance`
- `claude/i52-trajectory-start`
- `claude/integrate-2026-12-24`
- `claude/integrate-f11`
- `claude/integrate-f16`
- `claude/integrate-f17`
- `claude/integrate-f18`
- `claude/integrate-f22`
- `claude/integrate-f25`
- `claude/integrate-f26`
- `claude/integrate-f30`
- `claude/integrate-f47`
- `claude/integrate-gpu-ad`
- `claude/integrate-l25`
- `claude/integrate-l26-v39`
- `claude/integrate-q54`
- `claude/integrate-q55`
- `claude/integrate-rows`
- `claude/integrate-stack1`
- `claude/integrate-stack2`
- `claude/integrate-stack3`
- `claude/integrate-stack5`
- `claude/integrate-stack7`
- `claude/integrate-v42`
- `claude/integrate-v46`
- `claude/integrate-v47`
- `claude/integrate-v52`
- `claude/integrate-v53`
- `claude/integrate-v63`
- `claude/integrate-v67`
- `claude/integrate-v70`
- `claude/integrate-v74`
- `claude/integrate-v79`
- `claude/integrate-v83`
- `claude/integrate-v84`
- `claude/integrate-v86`
- `claude/integrate-v87`
- `claude/integrate-v92`
- `claude/integrate-v94`
- `claude/l1-l6-checks`
- `claude/l19-deq-hvp`
- `claude/l2-map-noise`
- `claude/l20-minibatch-weights`
- `claude/l27-latent-edits`
- `claude/l31-precision-parameterisations`
- `claude/l32-splitting-branches`
- `claude/l33-frozen-gradient`
- `claude/l7-train`
- `claude/l8-evidence`
- `claude/lean-reconciled`
- `claude/lean-review-54`
- `claude/lean-review-v31`
- `claude/lean-rq004`
- `claude/lean-theory`
- `claude/lean-v10`
- `claude/lean-v100`
- `claude/lean-v101`
- `claude/lean-v102`
- `claude/lean-v103`
- `claude/lean-v104`
- `claude/lean-v105`
- `claude/lean-v106`
- `claude/lean-v107`
- `claude/lean-v108`
- `claude/lean-v109`
- `claude/lean-v11`
- `claude/lean-v110`
- `claude/lean-v111`
- `claude/lean-v112`
- `claude/lean-v113`
- `claude/lean-v12`
- `claude/lean-v13`
- `claude/lean-v14`
- `claude/lean-v15`
- `claude/lean-v16`
- `claude/lean-v17`
- `claude/lean-v18`
- `claude/lean-v19`
- `claude/lean-v2`
- `claude/lean-v22`
- `claude/lean-v23`
- `claude/lean-v24`
- `claude/lean-v25`
- `claude/lean-v26`
- `claude/lean-v27`
- `claude/lean-v28`
- `claude/lean-v29`
- `claude/lean-v30`
- `claude/lean-v31`
- `claude/lean-v32`
- `claude/lean-v33`
- `claude/lean-v36`
- `claude/lean-v39`
- `claude/lean-v4`
- `claude/lean-v42`
- `claude/lean-v43`
- `claude/lean-v45`
- `claude/lean-v46`
- `claude/lean-v47`
- `claude/lean-v48`
- `claude/lean-v49`
- `claude/lean-v50`
- `claude/lean-v51`
- `claude/lean-v52`
- `claude/lean-v53`
- `claude/lean-v54`
- `claude/lean-v55`
- `claude/lean-v56`
- `claude/lean-v57`
- `claude/lean-v58`
- `claude/lean-v59`
- `claude/lean-v60`
- `claude/lean-v61`
- `claude/lean-v62`
- `claude/lean-v63`
- `claude/lean-v64`
- `claude/lean-v65`
- `claude/lean-v66`
- `claude/lean-v67`
- `claude/lean-v68`
- `claude/lean-v69`
- `claude/lean-v70`
- `claude/lean-v71`
- `claude/lean-v72`
- `claude/lean-v73`
- `claude/lean-v74`
- `claude/lean-v75`
- `claude/lean-v76`
- `claude/lean-v77`
- `claude/lean-v78`
- `claude/lean-v79`
- `claude/lean-v80`
- `claude/lean-v81`
- `claude/lean-v82`
- `claude/lean-v83`
- `claude/lean-v84`
- `claude/lean-v85`
- `claude/lean-v86`
- `claude/lean-v87`
- `claude/lean-v88`
- `claude/lean-v89`
- `claude/lean-v90`
- `claude/lean-v91`
- `claude/lean-v92`
- `claude/lean-v93`
- `claude/lean-v94`
- `claude/lean-v95`
- `claude/lean-v96`
- `claude/lean-v97`
- `claude/lean-v98`
- `claude/lean-v99`
- `claude/lean-verification`
- `claude/lenticulum1-stack`
- `claude/q14-profiles`
- `claude/q15-first-call-latency`
- `claude/q26-host-round-trips`
- `claude/q51-first-call-rest`
- `claude/q53-device-gradients`
- `claude/q54-float32-tolerance`
- `claude/q55-plate-schedule-graph`
- `claude/q56-one-relation`
- `claude/reconcile-branches`
- `claude/s3-collapsed-m-step`
- `claude/s4-gated-edges`
- `claude/s5-edge-diagnostics`
- `claude/s6-structure-scores`
- `claude/s7-structure-search`
- `claude/s9-refit-rounds`
- `claude/u1-data-loader`
- `claude/u5-glue-factors`
- `claude/u6-data-at-call-time`
- `claude/u7-start-per-datum`
- `codex/compact-relations-local-clocks`
- `codex/generative-relations`
- `codex/solver-composition`
- `vault/chip-firing-backlog`
- `vibe/vault-zh-translation-b16a9b`

## Not merged, all patches on master

None. Every unmerged branch has at least one commit that is not on master (`git cherry` "+").

## Not merged, has patches not on master

| Branch | Last commit | Ahead of master | Equivalent (-) | Not on master (+) | Pull request | Subjects of "+" commits (up to three) |
|---|---|---|---|---|---|---|
| `backlog-f9-f10-generative` | 2026-12-18, Daniel Boigk | 1 | 0 | 1 | #46 closed, not merged | Backlog: F9 state-dependent gates and F10 nonlinear latent switching factor, each with experiments |
| `claude/probe-julia-1.12` | 2026-12-22, Claude | 2 | 0 | 2 | none | Throwaway: probe Julia 1.12 in shards<br>Throwaway: probe the residual report |

## Keep

Unmerged branches in this group, with the reason. Their patches are not all on master, but they stay:

| Branch | Last commit | Ahead of master | Equivalent (-) | Not on master (+) | Pull request | Reason | Subjects of "+" commits (up to three) |
|---|---|---|---|---|---|---|---|
| `claude/lean-v116` | 2026-12-26, Claude | 1 | 0 | 1 | #223 closed, not merged | last commit within two days | Shorten the chain of Lean imports, so that lake needs less memory |
| `claude/lean-v117` | 2026-12-26, Claude | 2 | 0 | 1 | #224 closed, not merged | last commit within two days | Shorten the chain of Lean imports, so that lake needs less memory |
| `claude/lean-v118` | 2026-12-26, Claude | 3 | 0 | 1 | #225 closed, not merged | last commit within two days | Shorten the chain of Lean imports, so that lake needs less memory |
| `claude/lean-v119` | 2026-12-26, Claude | 4 | 0 | 1 | #227 closed, not merged | last commit within two days | Shorten the chain of Lean imports, so that lake needs less memory |
| `claude/lp-124` | 2026-12-26, DanielBoigk | 2 | 0 | 2 | none | last commit within two days | LP-124: the findings of the reviews of December 2026<br>LP-124: findings 47 to 53, the last two reviews |
| `claude/q17-rest` | 2026-12-27, Claude | 2 | 0 | 2 | none | last commit within two days | Q17: the trust region for columns beside Optim.jl<br>Q17, unfinished: DEQs and neural ODEs beside the SciML layers |
| `experiment-qm` | 2026-11-01, DanielBoigk | 19 | 0 | 19 | none | named in the keep list | Add the measurement-factor toy and the Minimal Stochastic Factors design note<br>Correct Minimal Stochastic Factors after ChatGPT's review<br>Correct Minimal Stochastic Factors after Gemini's review; add checked references |
| `gh-pages` | 2026-12-27, github-actions[bot] | 734 | 2 | 732 | none | named in the keep list | build based on e723a80<br>build based on bbf85c7<br>build based on 53ec0e9 |
| `mail/cloud` | 2026-12-27, Claude | 1 | 0 | 1 | none | named in the keep list | Mailbox: the protocol, the watcher and the first two tasks |

Merged branches kept (plain list). Each is merged into master; the keep rule, not the merge state, puts it here:

- `benchmarks-aa` (named in the keep list)
- `claude/awesome-brahmagupta-3h47fj` (last commit within two days)
- `claude/done-notes-1227` (last commit within two days)
- `claude/f4-posterior-samplers` (last commit within two days)
- `claude/f56-twisted-products` (last commit within two days)
- `claude/fix-mooncake-energy-check` (last commit within two days)
- `claude/gpu-results-1227` (last commit within two days)
- `claude/i35-grouped-kernels` (last commit within two days)
- `claude/i37-typed-store` (last commit within two days)
- `claude/i51-square-root-smoother` (last commit within two days)
- `claude/integrate-stack10` (last commit within two days)
- `claude/integrate-stack8` (last commit within two days)
- `claude/integrate-stack9` (last commit within two days)
- `claude/l5-gradient-semantics` (last commit within two days)
- `claude/l9-hypergradient` (last commit within two days)
- `claude/lean-v114` (last commit within two days)
- `claude/lean-v115` (last commit within two days)
- `claude/lean-v120` (last commit within two days)
- `claude/lean-v121` (last commit within two days)
- `claude/lean-v122` (last commit within two days)
- `claude/lean-v123` (last commit within two days)
- `claude/lean-v124` (last commit within two days)
- `claude/lp-124-lean` (last commit within two days)
- `claude/lp-124-round-3` (last commit within two days)
- `claude/lp124-last-findings` (last commit within two days)
- `claude/lp124-lenticulum1` (last commit within two days)
- `claude/lp124-lenticulum1-c` (last commit within two days)
- `claude/lp124-lenticulum1-d` (last commit within two days)
- `claude/lp124-lenticulum1-e` (last commit within two days)
- `claude/lp124-lenticulum2` (last commit within two days)
- `claude/notes-lp124-81` (last commit within two days)
- `claude/q17-ecosystem` (last commit within two days)
- `claude/q52-plate-dispatch` (last commit within two days)
- `claude/q57-flat-parameters` (last commit within two days)
- `claude/review-orbits-evidence` (last commit within two days)
- `claude/s8-gate-evidence` (last commit within two days)
- `claude/sharp-cannon-8yw2cq` (last commit within two days)
- `claude/tidy-notes` (last commit within two days)
- `claude/u4-shared-statistics` (last commit within two days)
- `dev` (named in the keep list)
- `dev-danielb` (named in the keep list)
- `master` (named in the keep list)
- `refactor` (named in the keep list)
- `vibecode` (named in the keep list)

## Notes and what was not checked

- `origin/mail/local` and any `claude/lo*` branch other than the new `claude/lo5-branches` do not exist on the remote; the keep rule covers only what exists. `claude/lo5-branches` is this task's branch.
- The `+`/`-` check is patch equivalence by `git cherry`. Squash-merged work with changed text shows as "+", so a "+" can be work that was merged under another commit. Nothing here checks the content of the "+" commits.
- Pull requests were matched to branches by head name only (224 pull requests, all states). Six unmerged branches have no pull request under their name: `claude/lp-124`, `claude/probe-julia-1.12`, `claude/q17-rest`, `experiment-qm`, `gh-pages` and `mail/cloud`. Their patches are not on master by ancestry; whether any of them was merged another way was not checked.
- `gh-pages` has 732 "+" commits (automated builds); its subjects are only the first three in `git cherry` order.
- The keep rule of "two days" uses the branch's last commit, not every commit in its history.
- Not run: no branch was deleted, so no check of deletion was needed. Not checked: whether any branch should be deleted (the decision is the maintainer's).
