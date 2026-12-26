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

V114 and everything before it is in [[Backlog Done 2026-12]].

- **Corrections after the reviews** (2026-12-26, branch `claude/lp-124-lean`, on top of `claude/integrate-stack10` and `claude/lean-v124`, not reviewed): the numbers 29 to 53 of LP-124, in RQ-005, RQ-006, RQ-014, RQ-016, RQ-019, [[Energies and Entropies]], [[Energies on Embeddings]],
  [[The Implicit Diffusion Factor as a Statistical Game]], the table of [[Formal Verification in Lean]], docstrings in sixteen Lean files, the headers of three scripts and ten new references. No statement or proof in Lean is changed.
  Not checked: the papers of Engwerda, Ran and Rijkeboer (1993), Orchard and Woodbury (1972), Louis (1982), Kesten (1959), McKay (1981), Nica (1994), Su and Wu (2015) and the book of Nesterov (2004) were not read, only what other texts and search results say of them.
- **V124** (2026-12-26, branch `claude/lean-v124`, on top of `claude/lean-v123`, not reviewed): larger numbers for the damping of single updates with the same energies, 1/750 in the place of 1/2500 for couplings up to 7/20, 1/160 in the place of 1/500 up to 1/4, and 1/150 in the place of 1/500 up to 1/8 ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean
  (`Splits.bound`, `Splits.change` and `bounded` in `SingleRate.lean`, `Energy.round` in `FixedDamping.lean`; the numbers in `fixed_damping`, `quarter_damping` and `range_damping`; `some_le` is gone, `wide_damping` and `damping_number` are unchanged) and in `bench/bp_damping_vector.jl`.
  For a reviewer, definitions and statements only: `Splits`, `Splits.change`, `bounded`, `Energy.round`, `from_energy`, the three theorems, and the paragraph "The order only decides signs" of the note. Also the paragraph "A damping of 0.61 is not enough", an example from a search (`changing` in the script), not in Lean.
  Checks: `lake build`, the axiom check, `check_notes.py`, the vault build, the script in full and at smoke size.
  Not checked: the Julia suites were not run (no package changed), the API docs were not built, and no other model family has read the statements. The numbers 1/200 and 1/70 of the note are from a scan that is not in the repository.
- **V123** (2026-12-26, branch `claude/lean-v123`, on top of `claude/lean-v122`, not reviewed): the damping 1/2500 for updates of one message at a time, with couplings up to 7/20, in the place of 1/10⁸ ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean
  (`lean/Lenticulum/RangeDamping.lean`, `RangeEdge.lean`, `RangeNumbers.lean`, `RangeBounds.lean`; no older Lean file is changed) and in `bench/bp_damping_vector.jl`.
  For a reviewer, definitions and statements only: `range_damping`, `edge_weight`, `weight`, `weight_len`, `weigh`, `edge`, `certificate`, `weight_ge`, `weight_le`, and the paragraph "The damping 1/2500 for couplings up to 7/20" of the note.
  Checks: `lake build`, the axiom check, `check_notes.py`, the vault build, the script in full and at smoke size.
  Not checked: the Julia suites were not run (no package changed), the API docs were not built, and no other model family has read the statements.
- **V122** (2026-12-26, branch `claude/lean-v122`, on top of `claude/lean-v121`, not reviewed): the damping 1/500 for updates of one message at a time, with couplings up to 1/4 ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean
  (`lean/Lenticulum/QuarterDamping.lean`, `QuarterEdge.lean`, `QuarterNumbers.lean`; `force` and `energy` in `WideDamping.lean` are stated for any weight, `wide_damping` is unchanged) and in `bench/bp_damping_vector.jl`.
  For a reviewer, definitions and statements only: `quarter_damping`, `edge_weight`, `height`, `weigh`, `certificate`, `force`, `energy`, and the paragraph "The damping 1/500 for couplings up to 1/4" of the note.
  Checks: `lake build`, the axiom check, `check_notes.py`, the vault build, the script in full and at smoke size.
  Not checked: the Julia suites were not run (no package changed), the API docs were not built, and no other model family has read the statements.
- **V121** (2026-12-26, branch `claude/lean-v121`, on top of `claude/lean-v120`, not reviewed): the damping 1/10⁸ for updates of one message at a time, under the whole condition of `damping_vector`, so with couplings up to 7/20 ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean
  (`lean/Lenticulum/WideDamping.lean`, `WideEdge.lean`, `FrequencyNumbers.lean`, `WeightExists.lean`; proofs in `DampingEdge.lean`, `SingleRate.lean` and `FixedDamping.lean` are split or stated more generally for the new files, the main theorems there are unchanged) and in `bench/bp_damping_vector.jl`.
  For a reviewer, definitions and statements only: `wide_damping`, `force`, `spread`, `reply`, `frequency`, `weight`, `exists_weight`, `bounded_weight`, `edge_frequency`, `Settled`, `Lows`, and the paragraph "The same for couplings up to 7/20" of the note.
  Checks: `lake build`, the axiom check, `check_notes.py`, the vault build, the script in full and at smoke size.
  Not checked: the Julia suites were not run (no package changed), the API docs were not built, and no other model family has read the statements.
- **V120** (2026-12-26, branch `claude/lean-v120`, on top of `claude/lean-v119`, not reviewed): the damping 1/500 for updates of one message at a time, for all models with couplings of at most 1/8 under the matrix condition of `damping_vector` ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean
  (`lean/Lenticulum/FixedDamping.lean`; proofs in `SingleRate.lean` are split into parts that both files use, its theorems `damping_number` and `order_tamed` are unchanged; `Eigenvectors.lean` is a part of `CoverSpectrum.lean`, and three imports are smaller, because `lake` stopped again with a stack overflow) and in `bench/bp_damping_vector.jl`. For a reviewer, definitions and statements only: `fixed_damping`, `form`, `belief`, `answer`,
  `Energy`, `Steady`, `Energy.round`, and the paragraph "A damping of fixed size for single updates" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build, the script in full and at smoke size.
  Not checked: the Julia suites were not run (no package changed), the API docs were not built, and no other model family has read the statements.
- **V119** (2026-12-26, branch `claude/lean-v119`, on top of `claude/lean-v118`, not reviewed): a number for the damping of updates of one message at a time, `(1 - r / p) / 50`, under a condition of its own ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean
  (`lean/Lenticulum/SingleRate.lean`; `from_rounds` in `SingleUpdates.lean` is a part of the old proof of `single_converge`; `LevelBound.lean` is the first part of the old `SweepRate.lean`, because `lake` stopped with a stack overflow when
  `SingleRate.lean` imported `SweepRate.lean`) and in `bench/bp_damping_vector.jl`. For a reviewer, definitions and statements only: `blend`, `size`, `damping_number`, `order_tamed`, `Cavities`, `Splits`, `margin`,
  and the paragraph "A number for the damping of single updates" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build, the script in full and at smoke size.
  Not checked: the Julia suites were not run (no package changed), the API docs were not built, and no other model family has read the statements.
- **V118** (2026-12-26, branch `claude/lean-v118`, on top of `claude/lean-v117`, not reviewed): updates of one message at a time, and an order that does not converge without damping ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean
  (`lean/Lenticulum/SingleUpdates.lean`; `clm` and `adapted` in `DampingTogether.lean` are parts of the old proof of `perturbed`) and in `bench/bp_damping_vector.jl`. For a reviewer, definitions and statements only: `put`, `single`, `singles`, `Rounds`, `one_at_a_time`, `single_converge`,
  `precisions_single`, `rounds`, `order_matters` with `K₄`, `order` and `start`, and the paragraph "One message at a time" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build, the script in full and at smoke size.
  Not checked: the Julia suites were not run (no package changed), the API docs were not built, and no other model family has read the statements.
- **V117** (2026-12-26, branch `claude/lean-v117`, on top of `claude/lean-v116`, not reviewed): the constant in the rates of V114 and V116 is 1/20 instead of 1/1350 ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean
  (`lean/Lenticulum/DampingRate.lean`, new `RateNumbers.lean`) and in `bench/bp_damping_vector.jl`. For a reviewer, statements only: `gap`, `damping_rate`, `together_rate`, `near`, `lower`, `number`, and "Idea of the proof" under "How fast the damped sweeps converge" in the note.
  Checks: `lake build`, the axiom check, `check_notes.py`, the vault build, the script in full and at smoke size. Not checked: the Julia suites were not run (no package changed), the API docs were not built, and no other model family has read the statements.
- **V116** (2026-12-26, branch `claude/lean-v116`, on top of `claude/lean-v115`, not reviewed): how fast sweeps converge that update precisions and potentials together, and an example without a geometric rate
  ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean (`lean/Lenticulum/SweepRate.lean`) and in `bench/bp_damping_together.jl`. For a reviewer, definitions and statements only: `level`, `together_rate`, `precision_rate`, `precision_step`,
  `follow_rate`, `mean_rate`, `critical` with `a₅`, `R₅` and `flat`, and the paragraph "How fast these sweeps converge" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build, the script in full and at smoke size.
  Not checked: the Julia suites were not run (no package changed), the API docs were not built, and no other model family has read the statements.
- **V115** (2026-12-26, branch `claude/lean-v115`, from `master`, not reviewed): damping while the precisions still change ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean (`lean/Lenticulum/DampingTogether.lean`) and
  `bench/bp_damping_together.jl`. For a reviewer, definitions and statements only: `dampNext`, `sweep`, `together`, `follow`, `perturbed`, `precisions_damped`, `sweep_converge`, `mean_tendsto`, and the paragraph "Damping while the precisions still
  change" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build, the new script in full and at smoke size. Not checked: the Julia suites were not run (no package changed), the API docs were not built, and no
  other model family has read the statements.

## For a GPU

Nothing yet.

## Questions

- **Merging** (2026-12-24): this session's permission mode refuses the merge into `master`. Its pull requests stay open until the orchestrator or Daniel merges them.
