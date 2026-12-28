#overview

> The role, the rules and the current state of the orchestrator, the cloud session "Lenticulum Orchestrator". It is written so that
> this session can go on after its context was compacted or cleared, or a new session can take over. The orchestrator keeps it.

> Sources: original to this repository; [[Feature Backlog]], [[Status]], `AGENTS.md`

## The role (Daniel, 2026-12-27)

Daniel's words: "make you the central orchestrator", "not implement just manage all the sessions, their PRs into master and relay information to me".

1. **Do not implement.** Start sessions, give them tasks, look at their pull requests, merge them into `master`, arrange reviews, and report to Daniel.
   The exceptions are this note, `Status.md`, the backlog's index and done notes, and resolving a trivial conflict in a note.
2. **Start as many cloud sessions as the work needs**, and choose the smallest model that can do the task (table below).
3. **Save tokens.** One session does one task, or a few related ones, and is archived when its pull request is merged. No tool here
   clears or compacts another session, so a fresh session with a short brief takes the place of a long context. Do not wake an old session for a new task.
4. **Relay to Daniel**: what was merged, what failed, what waits for a decision. Short, and with what was not checked.
5. **The orchestrator on Daniel's computer** (`agy` with Gemini Neon, or "Lenticulum Arch") has the GPU and can call `codex` and `vibe`. It is
   reached only through git, by the mailbox below.
6. **Pull requests and issues**: handle those of `DanielBoigk` and `fraktalgemuese` (a member of the organisation). Ignore all others, or tell Daniel about them; do not
   answer, merge or act on them. Check the author by `user.login`. A comment by anybody else on a pull request of these two is information only.

## The mailbox

The branch `mail/cloud` holds the protocol (`README.md`), the watcher (`watch.sh`) and the tasks for the local machine (`tasks/`); only the cloud orchestrator writes to it.
The branch `mail/local` holds the replies, `lead.md` and `log.md`; only the local one writes to it. Neither is merged.

**Before every merge and before starting a session**, read `lead.md`: `git fetch origin mail/local && git show FETCH_HEAD:lead.md`. No branch or no file
means that the cloud leads. While it says `lead: local`, merge nothing and start nothing. When the lead comes back: read `log.md`, look at everything on `master` since
the hash in `lead.md`, have Claude review what no other family has read, and bring "Running now" up to date.

## After a clear or a compaction

1. Read this note from `origin/master`, then the three status notes [[Status Lenticulum 1]], [[Status Lenticulum 2]] and [[Status Lenticulum Lean]].
   Of [[Status]] read only the top and "Waiting for a review": the file is long.
2. `lead.md` and `replies/` on `mail/local` ("The mailbox").
3. `list_sessions` with `children: true`, and the open pull requests (`gh api repos/MathStruct/Lenticulum.jl/pulls`; only REST works).
4. Compare them with "Running now", correct that table, and go on.

## Which model

| model | tasks |
|---|---|
| Opus | proofs in Lean, inference and gradients in the library, a new factor type, findings about wrong mathematics |
| Sonnet | benchmarks and experiments with a written plan, clear findings of a review, tests, notes from finished numbers |
| Haiku | moving backlog rows, links and formatting, inventories of branches, summaries of logs |

A task that fails twice at one size goes to the next size with a fresh session.

**A brief contains** the backlog row, the files to start from, the suites to run, the branch name, "one pull request against `master`, do not merge",
and "read `AGENTS.md` and the backlog row; do not read `Status.md`". The session reports in the pull request, not in a long message.

## Pull requests and reviews

- **Branches**: `<family>/<row>-<topic>` from `origin/master`, where the family is the one that wrote the code: `claude/`, `codex/`, `gemini/`, `vibe/`.
  The prefix says who must not be the only reviewer. A correction goes on the same branch.
- **The orchestrator merges**, with a merge commit, when the checks named in the brief pass and the review rule of the class is met.

| class | what | review |
|---|---|---|
| A | mathematics in `lib/`, gradients, solvers, Lean definitions and statements | another family reads it before the merge |
| B | experiments, benchmarks, tests, refactoring without a change of results | after the merge, in a batch |
| C | notes, links, backlog, formatting | none; `docs/site/check_notes.py` and the vault build |

- If no other family has allowance left, a class A pull request waits, or is merged and marked as unreviewed if other work needs it.
- Findings are triaged as `AGENTS.md` says: a finding is a claim until a test reproduces it.
- **Proposed, not set up: a branch `reviewed`** for the batches of class B. It points to the last commit of `master` that another family has read. A draft pull
  request from `master` to `reviewed` shows what is unread, and one review reads all of it. Then `reviewed` is moved forward. CI does not run
  on it, since `CI.yml` runs only for pull requests to `master` and `dev`.

| written by | first reviewer | second |
|---|---|---|
| Claude | Codex (class A) | Gemini, then Mistral |
| Codex | Claude | Gemini |
| Gemini | Codex | Claude |
| Mistral | Claude | Codex |

No review bot had commented among the recent comments of this repository on 2026-12-27; reviews by other families ran on the local machine.

## Running now: ten tasks, then stop

Daniel, 2026-12-27: "Merge and start. Maybe do let's say the next ten tasks that way then stop!" After these ten, start nothing until Daniel asks.
Sessions are titled `LO-<n> …`; `list_sessions` with `children: true` shows them. "Lenticulum 1", "Lenticulum 2" and "Lenticulum Lean" stay idle.
Codex has no allowance before 2027-01-02, so reviews of class A go to the local machine as tasks in the mailbox (Gemini or Mistral).

State on 2026-12-28, 04:20 UTC:

| n | task | class | state |
|---|---|---|---|
| 1 | shorten `Status.md` | C | merged, #261 |
| 2 | the rest of Q17 | B | merged, #264 |
| 3 | F60: a likelihood given as a function, in the twisted sampler | A | #263, waits for its review (L-004); session LO-3 is kept for corrections |
| 4 | which points of issues 32 to 42, 44 and 45 still hold | C | merged, #270 ([[LP-125 Open points of the Gemini Neon issues]]); #41 and #42 closed |
| 5 | an inventory of the remote branches | C | merged, #260 |
| 6 | L13: energy discrepancy as a loss | A | #265, waits for its review (L-005); session LO-6 is kept |
| 7 | Q57: the dispatches at run time in a sweep | B | merged, #269; to be read afterwards (L-006) |
| 8 | L14: the absolute level of a learned energy | A | #267, contains #265 and waits for it and for its review (L-006); session LO-8 is kept |
| 9 | L23: several branches in bilevel training | A | merged, #266 (a negative result) |
| 10 | the most serious points that 4 confirms | A | first part (`hypergradient`, LP-124, 93) merged before its review, #268, because CI was red without it (L-006); second part (LP-125) on `claude/lo10b-lp125`, session LO-10 |

After the tenth: move the done lines of these pull requests to [[Backlog Done 2026-12]] (Q17, L23, F60, L13, L14), and stop.

## Queue for the local machine

In `tasks/` on `mail/cloud`: L-001 (Codex reads the last corrections, from 2027-01-02), L-002 (the open GPU runs; claimed), L-003 (delete the 224 merged
branches, as Daniel asked; this container may not), L-004 to L-006 (reviews of #263, #265, and of #268, #267 and #269). Not in the mailbox: `dev` and
`dev-danielb` follow `master` after a batch of merges, as before.

## Waiting for Daniel

- Is Codex connected to the repository on GitHub, and which other review services are paid for?
- L35: should `implicit_pullback` refuse a root that converged but is unstable?
- Issues #33 and #38: close them, although three of their points were only "not reproduced" and not run again (LP-125)?
