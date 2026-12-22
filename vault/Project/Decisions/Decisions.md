#overview

> The decisions recorded for Lenticulum.jl, numbered `L-ADR-nnnn`; the `L-` keeps them apart from Moonkale's ADRs and Sophia's `S-ADR`s. A decision is `proposed` until Daniel accepts it. An accepted decision is not reopened without a new ADR that supersedes it. Use the ADR template (`vault/templates/ADR Template.md`) for a new one.

The log starts on 2026-10-22. Decisions taken before then and recorded retrospectively say so in their status line, and point to the notes where they were first written down. Longer design discussions stay in `Design/`; an ADR records the choice and links to them.

| # | Decision | Status |
|---|---|---|
| [[L-ADR-0001 Julia]] | Julia, not PyTorch, JAX, C++, Rust or Mojo | accepted (retrospective) |
| [[L-ADR-0002 Energies are vectors, scalarised late]] | Vector energies in energy spaces, composed by direct sum, scalarised late | accepted (retrospective) |
| [[L-ADR-0003 Pointwise energy and free energy are separate levels]] | Separate spaces and scalarisations for the pointwise and the free energy; σ and polarity as parameters | accepted 2026-10-22 |
| [[L-ADR-0004 The vault builds with the shared MathStruct Quartz]] | The vault is built with MathStruct/quartz, not a vendored copy | accepted 2026-10-21 |
| [[L-ADR-0005 Branches]] | `master` publishes, `dev` collects pull requests, `dev-danielb` is the maintainer's preview | accepted (retrospective) |
| [[L-ADR-0006 Separate likelihood_message from invert]] | `likelihood_message` returns the BP likelihood; `invert` returns the AutoBayes posterior | accepted 2026-10-24 |
| [[L-ADR-0007 Point-dependent scalarisations are localised before use]] | `localise(σ, f, x, a, y, ps, st)` turns a point-dependent scalarisation (Sampson) into an ordinary one before `scalarise` | accepted 2026-10-25 |
| [[L-ADR-0008 A Python wrapper, if any, lives outside the Julia library]] | A Python package, if ever, is separate (`Lenticulum.py`, juliacall), never constrains the Julia library, and waits for a stable interface and demand | proposed 2026-10-29 |
| [[L-ADR-0009 Factor nodes carry a message rule]] | Each factor node has a message rule (`BeliefPropagation()` default, `MeanField()`); new rules are types plus opt-in message functions; the graph free energy refuses rules it does not cover (mean field covered since 2026-11-02, L-SPEC-005) | accepted 2026-11-01 |
| [[L-ADR-0010 Plates get batched message blocks]] | Plate edges hold one batched block per template edge (shared or stacked precisions), with per-replica views for everything else; batched `factor_messages` and variable → factor combines; batched energies as a second step | accepted 2026-11-03 |
| [[L-ADR-0011 Lean for the vault's theorems]] | The vault's own theorems are formalised in `lean/`, optional for everyone else; an unproved ingredient is a hypothesis, never a `sorry`; the Julia code is not verified | proposed 2026-12-22 |
