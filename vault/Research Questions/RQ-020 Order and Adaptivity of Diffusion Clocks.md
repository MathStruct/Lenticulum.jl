#open-problem

> **Status: open (2026-12-23).** Area: Markov kernels. Related: [[Local Clocks for Diffusion Factors]].

> Sources: original to this vault. The linked note gives the derivations and references.

## Question

When can a scheduler select the next block from current uncertainty without biasing the requested law?

## Setting

Compare deterministic paths with identical endpoints, then allow the current sample to affect the path. Separate forward corruption from reverse inference.

## What is known

Independent block kernels commute. Oblique directional VP kernels can disagree in conditional mean. State-dependent selection can break invariance even when all candidate kernels preserve the law.

## What would count as an answer

Give a verifiable path-independence or correction rule with explicit assumptions. Bound discretisation and score error separately from genuine order dependence.

## Why it matters here

Updating uncertain blocks first might reduce network calls but requires a distributional check.

## Leads

F25 is done ([[Relation and Clock Experiments]] §7): closed forms for the gaps of mean and covariance, a stationary start that hides them, and rounds of small steps that remove them. F26 is done (§8 there), with a rule and proof for each kind of kernel: with exact reverse kernels the choice may depend on the sample; with invariant kernels a block may be chosen by the values of the other blocks only, with waiting counted. Open: laws whose uncertainty depends on the sample, and trained denoisers. Compare deterministic paths, random schedules independent of the sample and feedback schedules at equal cost.

[[Backlog F Families]] records the experiment design.
