#overview

> F61 on `codex/f61-twisted-variance`, 2026-12-30. Reviewed and corrected the same day.

> Sources: [[Backlog F Families]], [[LP-126 Findings of the reviews of the ten tasks]], [[twisted]].

## Done, not yet moved to the done note

**F61** (read by Claude, [[LP-126 Findings of the reviews of the ten tasks]]; its corrections are not read by another model). The twisted sampler refuses a strong separator when it detects
large cancellation of the evidence precision. The cutoff is empirical. F60 can use the
same check before passing weighted draws to the graph.

Checked on Julia 1.12.7 with the nine F61 assertions in `test/f60_likelihood.jl`, the
VariationalDiffusion type audit and the note checker. The note checker still lists 15
missing file references. The full suite, Reactant, GPU and site build were not run locally.
