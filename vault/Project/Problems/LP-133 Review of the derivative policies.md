#problem

> **Status: closed (2027-01-02); the corrections themselves are not reviewed.** Review of pull request 318 (L36, `implicit_gradient` and its policies). Two readers found the formulas of the four policies right; nine findings are
> numerical, at the edges or in the note. All nine were right.
> Related: [[derivatives]], [[implicit]], [[LP-127 Production readiness and compositional learning]].

> Sources: review L-023 (Codex and Mistral, apart from each other, checked by "Lenticulum Arch"), 2027-01-02, at `7a74307a2e`; code: `lib/VariationalDiffusion.jl/src/derivatives.jl`; tests: `lib/VariationalDiffusion.jl/test/l36_review.jl`

Each testset carries the number of its finding. It was written first and run against the reviewed code, where all seven testsets of findings 1 to 6 and 8 failed (37 assertions failed and 2 raised an error, of 131).

| # | source | finding | right? | what was done | test |
|---|---|---|---|---|---|
| 1 | review, high | A loss that fills one buffer and returns it: the selection and the expectation ask it for all answers first, so every cotangent is the last one. Wrong gradient, no warning | yes | `_loss_at` copies the cotangent | testset 1 |
| 2 | review, medium | The guards add squares in the input's type. In Float32 a small loss underflows: a tie is not refused, nor a loss whose gradient depends on the point of the orbit (the latter was read only; it is reproduced too) | yes | `_tree_norm`, which scales. Also, the loss at another point of the orbit was compared with the absolute tolerance `tol·(1 + abs(ℓ))`; it is now relative to the loss and its slope, in Float64 too | testset 2 |
| 3 | review, medium | The step of the determinant's slope ignores how fast the curvature changes. Float32: −0.803 in place of −1/2, no warning | yes | The slope is taken with the step and its half, the latter is used, and a change of the gradient above 1 % warns, unless it is rounding. Costs twice the field calls of this part, and one adjoint solve more per answer | testset 3 |
| 4 | review, medium | The unrolled iteration runs in the type of the start: a Float64 clamp was rounded to Float32 | yes | It runs in the widest type of start, query and field; its buffers also take in the loss gradient's | testset 4 |
| 5 | review, medium | Two answers 2 apart count as one beside a clamp of 10⁴ | yes | The free coordinates are compared, and the tolerance is `ExpectationDerivative(; unique_tol)` | testset 5 |
| 6 | review, low | `:lowest_energy` with one answer of a field without an energy returns a gradient; the note says refused | yes | Refused | testset 6 |
| 7 | review, low | The note: the direct dependence of the loss on the input is not in the gradient, and it does not say so; two bounds were stated too tight or too widely | yes | [[derivatives]] §4 and §5 corrected | none, wording |
| 8 | review, low | A constant loss gets a small gradient in Float32, in proportion to what all energies share | yes | The loss and the slopes are taken relative to the heaviest answer before they are multiplied | testset 8 |
| 9 | review, low | Weights below 10⁻⁴⁵ become zero in Float32 | yes, by calculation | Not changed: it matters only for a loss above 10²⁰. [[derivatives]] §5 says so | none |

**Limits.** The check of finding 3 compares two steps of one rule; it can miss a change so fast that both steps are wrong alike. Not run with Reactant or on a device.
