#implementation

> Sources: code: `answers.jl`, [[implicit]] §5

Root scoring uses the prior energy and the soft-clamp penalty. The trust-region
solver also takes the state returned by the prior energy evaluation.

Round-trip distances use the solution type for the zero sentinel (nothing to
reverse) and the infinite sentinel (the reversed solve failed).
