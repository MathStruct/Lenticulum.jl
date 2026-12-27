#overview

> What the cloud session "Lenticulum Lean" does next, what it finished, and what it asks. The session keeps this note itself. The rules
> are in `AGENTS.md`, "The cloud sessions". Its field: the theorems of the vault in Lean.

> Sources: original to this repository; [[Feature Backlog]], [[Status]], `AGENTS.md`

**Sections of the backlog:** [[Backlog V Formal Verification]].

## Next, in this order

0. The session "Lenticulum Arch" asked on 2026-12-26 for no new tasks until the user says otherwise. The user then asked for V115 to V124. After them the session starts a task only when the user asks for it.
1. After V124: one inequality per edge for the whole loss of a round, which could give a damping of about 1/200 with the present weight and 1/70 with another one; whether the damping 1/2 is enough, which needs another idea and has little room, because about 0.6025 is not enough when the orders change; and a rate that does not depend on the model ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]).
   After V103: whether the full covariances of random covers are bounded in the mean with probability tending to one ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]). With a margin this needs a theorem like that of Bordenave and Collins, which is far from Mathlib.
2. New rows for derivations without Lean proofs, found by a search for notes without a Lean pointer.
3. Every labelled theorem, proposition and lemma of the vault has a row in the table (compared on 2026-12-24).
4. Look for theorems of the vault without a row in [[Formal Verification in Lean]]. Add a row to the backlog for each one worth proving, with the most used first, and go on with those. Theorems that a solver or a certificate in the library relies on come before the others.

A row that turns out to be too large is split: do the first part, and write the rest as a row of its own.

## Done, not yet moved to the done note

Everything up to 2026-12-27 is in [[Backlog Done 2026-12]].

## For a GPU

Nothing yet.

## Questions

- **Merging** (2026-12-24): this session's permission mode refuses the merge into `master`. Its pull requests stay open until the orchestrator or Daniel merges them.
