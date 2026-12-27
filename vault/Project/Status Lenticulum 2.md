#overview

> What the cloud session "Lenticulum 2" does next, what it finished, and what it asks. The session keeps this note itself. The rules
> are in `AGENTS.md`, "The cloud sessions". Its field: experiments with relations, diffusion clocks and implicit diffusion.

> Sources: original to this repository; [[Feature Backlog]], [[Status]], `AGENTS.md`

**Sections of the backlog:** [[Backlog F Families]]; then the rows on energies in [[Backlog L Learning]] (L13, L14, L16, L17, L23).

## Next, in this order

**Paused** (2026-12-26, asked for by Lenticulum Arch for Daniel): no new task until Daniel says so. Open pull requests are still corrected.

1. **F56**, the twisted sampler for products.
2. **F59**, the rest of F58: orbits matrix-free, two bodies. Low priority.

A row that turns out to be too large is split: do the first part, and write the rest as a row of its own.

## Done, not yet moved to the done note

Everything up to 2026-12-26 is in [[Backlog Done 2026-12]].

- **LP-124, numbers 22 to 28** (branch `claude/lp124-lenticulum2`; not reviewed). All seven were right. F11 finds two roots in one grid interval (no number changes), F3 counts a branch once where two meet (all recalls of [[calibration]] and [[nodes_calibration]] measured again; noise-free nodes recall as much or more in all nine settings, not eight), F12 measures the cost per effective draw and has
  its gate X3 open again (composition is not improved), F35 compares fits and construction on the disk, F4 has wider grids (ΠGDM 0.094 instead of 0.250 at $d=8$, $\rho=10$), F45 ranks by the likelihood of the relation it returns (no number changes), F46 reports the
  largest distances of the roots. The scripts were run in full. The done lines of F3, F4, F12 (b), F46 and P10 still have the old numbers.

## For a GPU

- Q54: the messages of a `DiffusionFactor` in Float32 on the device, with the default tolerance (`test/q54_float32.jl` runs on the CPU only).


## Questions

None. The orchestrator merges this session's pull requests.
