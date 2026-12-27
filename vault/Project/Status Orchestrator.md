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
5. **The local session "Lenticulum Arch" cannot be reached from here.** It has the GPU and can call `codex`, `vibe` and `agy`. Work for it is
   listed under "Queue for the local machine"; Daniel starts it there, and it answers with a pull request.

## After a clear or a compaction

1. Read this note from `origin/master`, then the three status notes [[Status Lenticulum 1]], [[Status Lenticulum 2]] and [[Status Lenticulum Lean]].
   Of [[Status]] read only the top and "Waiting for a review": the file is long.
2. `list_sessions` with `children: true`, and the open pull requests (`gh api repos/MathStruct/Lenticulum.jl/pulls`; only REST works).
3. Compare them with "Running now", correct that table, and go on.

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

## Running now

No session was started by the orchestrator yet. "Lenticulum 1", "Lenticulum 2" and "Lenticulum Lean" are idle and start nothing new until
Daniel asks (2026-12-27).

## Queue for the local machine

1. **Review**: the table "Waiting for a review" in [[Status]]. Codex has a new week from 2027-01-02.
2. **GPU**: the commands under "For a GPU" in [[Status Lenticulum 1]] and [[Status Lenticulum 2]].
3. **Branches**: bring `dev` and `dev-danielb` to `master` after a batch of merges, as before, and stop CI runs that a change does not need.

## Waiting for Daniel

- May the sessions start new tasks again?
- Which review services are connected to the repository?

## Next

1. Shorten `Status.md`: it has 94 kB, and `AGENTS.md` asks every session to read it (Sonnet).
2. The rest of Q17: script and numbers are on `claude/q17-rest`, the note is missing (Sonnet).
3. F60 (Opus).
4. An inventory of the remote branches: which can be deleted (Haiku). Deleting is for Daniel to approve.
