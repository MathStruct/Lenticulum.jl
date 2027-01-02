#implementation

> Sources: code: `answers.jl`, [[implicit]] §5

Root scoring uses the prior energy and the soft-clamp penalty. The trust-region
solver also takes the state returned by the prior energy evaluation.

Round-trip distances use the solution type for the zero sentinel (nothing to
reverse) and the infinite sentinel (the reversed solve failed).

Two solutions are one answer if they differ by less than `unique_tol` on the free coordinates, relative to one plus their norm. The clamped coordinates
are left out, since a large clamp would hide how far apart two answers are ([[LP-134 Large clamps hid different answers]]; tests: `test/lp134.jl`).
The solver's own tolerance is relative to the whole state, so pairs within `unique_tol` of that larger scale are compared again after a Newton step.
