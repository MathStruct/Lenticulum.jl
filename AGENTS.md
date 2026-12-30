# AGENTS.md

Instructions for AI coding agents working in this repository. Humans: see
[CONTRIBUTING.md](CONTRIBUTING.md); everything here applies to you too.

## Read this first

`vault/Project/Status.md` says where the work stands: the branch, what is next and with which
facts, what is open. Read it after this file; update it before a session ends (a cloud session updates its own
status note instead, see below).

The author moved fast and did not check everything. Much of the code and many of the notes were
written quickly, a lot of it with AI agents, and not all of it has been reviewed by a person.

- Treat a claim in a note as unverified unless a test or a measurement in the repository backs
  it. Check before you build on it.
- When you find something wrong (a wrong formula, a stale number, a note that overstates a
  result, a test that does not test what it says), fix it or say so plainly. Do not work around
  it silently.
- Do not add claims you have not checked. A result goes into a note with the test or the run
  that produced it; anything else is labelled as a conjecture or an expectation.

Branches: `master` is what the site publishes (mathstruct.org/Lenticulum.jl: the vault at the
root, the API docs under `api/dev/`); `dev` is the shared branch where others' work comes
together, by pull request; `dev-danielb` is the maintainer's own branch, and a
push to it deploys a preview of the site, to `<site>/preview/`, with the API docs under
`<site>/preview/api/dev/` (`docs/make.jl` chooses from the branch; `docs/site/README.md`).
Working for the maintainer, use `dev-danielb`; working for anyone else, use a branch of your
own and target `dev`. The restructured repository (`refactor`, November 2026) is merged into
`dev-danielb`; `master` follows when the maintainer merges it. An agent working in the
maintainer's checkout commits its work to `dev-danielb` at the end of each task, without being
asked, once the task's gates pass (see Commits); it does not push or merge unless asked.

## The orchestrator (Daniel, 2026-12-27)

The orchestrator is the cloud session "Lenticulum Orchestrator". **If you are that session, read
`vault/Project/Status Orchestrator.md` now, and again after every compaction or clear**: it holds your role, your rules and the current state. You manage the other
sessions and their pull requests, and do not implement. A session with another title is not the orchestrator.

The orchestrator on Daniel's computer works by the protocol in `README.md` on the branch `mail/cloud`. It leads, and merges, only while
`lead.md` on `mail/local` says so.

Pull requests and issues of `DanielBoigk` and `fraktalgemuese` are handled. Leave all others alone and tell Daniel about them.

A session that the orchestrator started does the task in its brief, opens one pull request against `master`, does not merge it, does
not watch its checks (rules 3 and 6 of the next section hold for it too) and does not take another task by itself. It does not need to read `Status.md`.

## The cloud sessions (Daniel, 2026-12-24, until further notice)

This section holds for the sessions "Lenticulum 1", "Lenticulum 2" and "Lenticulum Lean". Where it
differs from the rest of this file, it takes precedence. Do not stop to ask whether to open a pull request
or whether to go on: the answer is yes, unless your status note says that you are paused.

1. **Take the next task** from the list in your own status note: [[Status Lenticulum 1]], [[Status Lenticulum 2]] or
   [[Status Lenticulum Lean]] (`vault/Project/`). Only take a task whose *needs* are done and that nobody else has: look
   first whether an open pull request or another session's status note already names it. When your list is empty, take
   an open row of your sections of the [[Feature Backlog]] in the same way. When no such row is left, say so in your
   status note and stop.
2. **One task, one branch, one pull request.** Start the branch from the current `origin/master` and open the
   pull request against `master`, with the row's id in the title.
3. **Run the tests of what you changed** before the pull request, and leave the rest to GitHub (Daniel, 2026-12-29): your new tests
   and the test files of the code you changed, not whole suites and not the packages that depend on it. GitHub runs those on the pull
   request. Run here what GitHub does not: `lake build` and the axiom check, a script in full and at smoke size, Julia 1.12 where it matters.
   For notes, `docs/site/check_notes.py`. A task whose checks fail is not merged. Say in the pull request what was not run.
4. **Do not merge it.** The orchestrator merges into `master`, after a review by another model family where one is needed. Do not wait for that: go
   on with the next task. If `master` has moved and conflicts, merge `master` into your branch. Never force-push, and leave `dev`,
   `dev-danielb` and the branches of other sessions alone. Work that needs an open pull request starts from its branch.
5. **Update your own status note** in the same pull request, and continue with the next task. In it: what was done
   and with which checks, "not reviewed", what is next, and questions for Daniel or the orchestrator.
   A question does not stop you: write it down, choose the sensible default or take another task.
6. **Do not watch CI** (Daniel, 2026-12-29). Every wake-up reads the whole conversation again. After opening a pull request do not subscribe
   to it, poll, sleep or schedule a check, even if your tools suggest it. Before each new task look once at all of yours that are open, and at the ones merged
   since you last looked: comments, failed checks, conflicts with `master`. Fix what concerns your work first, on the same branch, or in
   a new pull request if it is merged already. Then go on with the next task. If the orchestrator has put your
   commits into a pull request of its own (`claude/integrate-…`), leave yours as it is; it closes when that one is merged.

**To avoid conflicts**, edit neither `Status.md`, nor another session's status note, nor the done notes, nor the problem log, nor the ordered
lists in the index [[Feature Backlog]], where every finished task changes the same lines. Remove the finished row from its section of the backlog and write its done line in your status note. The orchestrator moves it on.

**The orchestrator** merges, arranges the reviews, puts findings into the problem notes and at the top of your list, and keeps `Status.md`.
**"Lenticulum Arch"** on Daniel's computer runs what needs a GPU and calls Codex, Gemini and Mistral for reviews; its tasks are on the branch `mail/cloud`
(`README.md` there). For a GPU run, write "GPU" and the command into your status note. Read your list again before each task.

## Parallel work

Use separate sibling worktrees for writers and reviewers running probes. Start from the assigned dev-danielb revision and include pending changes under review. Check existing branches before reuse. Instantiate each untracked environment. Keep probes isolated and raw reviews in private scratch. Helpers leave changes for integration without committing or pushing.

## Julia and Lean in a cloud container

Neither is installed there, but Nix is. Do not download them by hand:

```bash
bash tools/cloud_setup.sh julia   # about 5 s; packages then come from GitHub, since the network refuses the package server
bash tools/cloud_setup.sh lean    # elan, Lean and Mathlib's prebuilt files: about 1 min, 8 GB; only for work in lean/
```

Afterwards `julia`, `lake` and `lean` are on the `PATH` of every shell. On a computer of your own use the installed ones, or `nix develop`.

## Evidence and checks

Distinguish proofs, conjectures and measured results. Record assumptions and scope. Numerical agreement alone cannot establish a theorem.

Read AGENT-ENGINEERING.md for the package map, benchmarks and Julia pitfalls before implementation. Follow AGENT-TESTING.md for each touched package and its dependants, including slow, device and type checks where applicable. Use AGENT-DOCS.md when updating notes, references or generated outputs.

**A new factor type, or a new message path, comes with an oracle test on random instances.**
The defects of the reviews so far sat where a feature was added without one
(`lib/Lenticulum.jl/test/gaussian_oracle.jl` is the model: random trees against the dense joint
solve). A known limit is recorded as `@test_broken`, not only in a note.

**Reviews.** The findings of a review, by a person or a model, are triaged in a problem note
under `vault/Project/Problems/` (LP-023 and LP-024 are the model): each finding, whether it was
right, what was done, and the test that shows it. A finding is a claim until a test reproduces
it; one that cannot be reproduced is recorded as such, not fixed. The test of a fix stays as its
regression test. Of the Lean files a reviewer reads the definitions and the statements, not the proofs.

**Feature backlog.** `vault/Project/Feature Backlog/` is kept current without being asked:
`Feature Backlog.md` is the index (conventions, the dependency graph), each section has its own
note (`Backlog P The Three Paths.md`, … one per id letter), and done rows go to the month's
`Backlog Done <yyyy-mm>.md`. A feature asked for by a specification, a problem, a review or a
measurement gets a row in its section's note, and the row moves to the done note with the commit
that implements it. Read the index and the section you need, not the whole folder.

**Say what you did not check.** A commit message or a note that reports results ends with what
was not run or not read.

**Commits.** A task ends with a commit: the suites of the packages it touched (and of those
that depend on them) pass, the review is triaged, `Status.md` and the backlog are updated, and
then the change is committed, together with those notes. For work that goes into a pull request, the tests of what
changed are enough before the commit: GitHub runs the suites. A task whose gates fail is not committed;
say so instead. Helpers leave changes uncommitted for the orchestrator.
Write what changed and why; an agent's commit names it as a co-author. The bibliography,
`CITATION.cff` and `.zenodo.json` are generated: commit them together with the `refs.bib` change
that produced them.

## Credit

Contributors are credited as described in CONTRIBUTING.md. Do not add anyone to
`CITATION.cff` or `contributors.toml` without their consent.

<!-- graphicle:start (added by graphicle setup; graphicle disconnect removes it) -->
## Graphicle
Graphicle indexes the code, the notes and their history into a graph that answers questions with
file and line citations. It is optional: `.mcp.json` registers its MCP server, which starts only where
`graphicle` is installed; `graphicle setup` in a checkout indexes it and connects the agents
(`graphicle status` shows the index, `graphicle sync` updates it).
Use the `graphicle` MCP server for where or how something works, for questions across files or history, and before changing unfamiliar code: `recall_project` or `query_graph` with the question, then `get_node` and `get_neighbors` for one symbol; answers cite file and lines. For an exact identifier you already know, grep is enough.
Without the server, run `graphicle context "<question>"` in a terminal. A helper's brief can start from
its output instead of hand-listed starting points.
<!-- graphicle:end -->
