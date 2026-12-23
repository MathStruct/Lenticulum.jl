#open-problem

> **Status: open (2026-12-23).** Area: implicit differentiation. Related: [[Latent Variables and Identifiable Answers]].

> Sources: original to this vault. The linked note gives the derivations and references.

## Question

Can a graph edit be certified safe for a specified readout without demanding a unique latent solution?

## Setting

A clamped graph with a parameterised residual, a readout and possibly rank-deficient hidden states. Include edits that break a symmetry.

## What is known

In linear least squares the readout must kill the null space. A compatible implicit tangent and an adjoint give a unique directional derivative at one representative.

## What would count as an answer

Give a compositional test for constant-rank branches, including invariance across representatives and a threshold on readout sensitivity. Exhibit failures at rank changes.

## Why it matters here

A solver may reject a well-defined answer or silently return gradients that depend on the representative it selected.

## Leads

L27 sweeps weak coupling and latent width. Compare null-space elimination with damping and a proper prior. Test a new sensor that sees the previously hidden difference.

[[Backlog L Learning]] records the experiment design.
