#overview

> What the cloud session "Lenticulum 2" does next, what it finished, and what it asks. The session keeps this note itself. The rules
> are in `AGENTS.md`, "The cloud sessions". Its field: experiments with relations, diffusion clocks and implicit diffusion.

> Sources: original to this repository; [[Feature Backlog]], [[Status]], `AGENTS.md`

**Sections of the backlog:** [[Backlog F Families]]; then the rows on energies in [[Backlog L Learning]] (L13, L14, L16, L17, L23).

## Next, in this order

Daniel asked for F56 on 2026-12-26. Whether to go on after it is for Daniel to say.

1. **F60**, the rest of F56: a likelihood as a function, draws as a message in the graph.
2. **F59**, the rest of F58: orbits matrix-free, two bodies. Low priority.

A row that turns out to be too large is split: do the first part, and write the rest as a row of its own.

## Done, not yet moved to the done note

- **F56**, the twisted sampler on products (2026-12-26, asked for by Daniel; branch `claude/f56-twisted-products`; the corrections are not reviewed). `implicit_sample(product, ...; twisted = true)` draws from a product of relations, with soft evidence, hard clamps or none, and needs no energy ([[product]] §5). On the two problems of [[product]] §5 it is as good as `smc`, which needs one, at 2.5 to 5 times the time. The rest is row F60. For a reviewer: `_twist`, `_proposal` and `_capped` in `twisted.jl`. Codex reviewed it twice; its points are corrected, refused or named as limits, except that a field that belongs to no diffusion cannot be recognised ([[product]] §5). Tests: `f56_twisted_products.jl` (64 in Float64, 58 in Float32, 602 for the edges); of the first version, without the weights 16 of the then 49 fail, without the cap 2 of 55, with $B=1$ in all places 9 of 41 (some stop at the first error). Checks: see the pull request. Not checked: trained networks, a device.

Everything up to 2026-12-26 is in [[Backlog Done 2026-12]].

## For a GPU

- Q54: the messages of a `DiffusionFactor` in Float32 on the device, with the default tolerance (`test/q54_float32.jl` runs on the CPU only).


## Questions

None. The orchestrator merges this session's pull requests.
