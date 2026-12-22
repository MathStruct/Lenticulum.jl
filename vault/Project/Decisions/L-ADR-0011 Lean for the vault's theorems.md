#design

> **Status: accepted (2026-12-22, Daniel: "Accept L-ADR-0011"; proposed the same day by Claude, after Daniel's "Establishing lean within the repository seems like a good idea").** Related: [[Formal Verification in Lean]], [[Backlog V Formal Verification]], [[Research Questions]].

> Sources: original to this repository; code: `lean/`, `.github/workflows/Lean.yml`

## Context

The vault states theorems of its own: the multivariate chain rule, the conservative field and universal
approximation of the diffusion learner, the closure of the switching factors. They are marked "original
to this vault, not peer reviewed", much of the text was written with AI agents, and reviews have found
errors in them (Q46 corrected a constant in Theorem 4 and a missing case in Lemma 1). A numerical test
catches a wrong identity, not a missing hypothesis.

## Options

1. **A Lean project in this repository** (`lean/`), with its own CI job. A note and its proof change in
   one commit. Costs a second toolchain and about 8 GB of prebuilt Mathlib for whoever builds it.
2. **A separate repository.** Keeps this one Julia only, but the statements drift from the notes, which
   is the error the proofs are meant to prevent.
3. **No formal proofs**, reviews and numerical tests as today.

## Decision

Option 1, accepted by Daniel on 2026-12-22, with these limits.

- Lean is optional. No Julia package, test or documentation build depends on it, and a theorem in a
  note does not need a Lean proof.
- The Julia code is not verified, and no text says it is ([[Formal Verification in Lean]]).
- No `sorry` and no added axiom on a published branch; an unproved ingredient is a hypothesis.

## Consequences

- Mathlib changes quickly, so raising its version will break proofs now and then. It is pinned and
  raised on purpose.
- The CI job runs only when `lean/` changes and leaves the Actions cache to the Julia jobs.
- Formalising finds missing hypotheses: the chain rule needs integrability, which its note did not say.
