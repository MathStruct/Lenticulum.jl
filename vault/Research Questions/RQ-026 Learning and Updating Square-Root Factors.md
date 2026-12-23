#open-problem

> **Status: open (2026-12-23).** Area: numerical linear algebra and learning. Related: [[Square-Root Factors and Gaussian Branches]]. Also backlog work: I45, I46 ([[Backlog I Inference and Graph Execution]]) and L31 ([[Backlog L Learning]]).

> Sources: original to this vault. The linked notes give the derivations and references.

## Question

Which local representation and update strategy preserve the observable solution and its gradient most cheaply as rows and clamps change?

## Setting

Use affine whitened factors at fixed switch assignments. Separate trainable residual parameters from query-specific elimination data. Compare full rank, a known invariant null space and a rank-changing edit.

## What is known

Stacking rows adds information. QR solves the full-rank least-squares problem and gives the branch volume. SPD Cholesky coordinates need no eigenvector choices, but their diagonal alone cannot control conditioning. Rectangular roots have redundant row rotations.

## What would count as an answer

The rows I45, I46 and L31 are done when their measurements are recorded. The question is answered by the general rule below, which they inform.

Give an update rule with explicit rank, residual and readout checks. Quantify when retriangularisation wins over refactoring, including backward and evidence costs. Reject a cached reduction after a symmetry-breaking edit.

## Why it matters here

A small forward residual can coexist with a biased evidence score, a wrong readout or an unstable gradient.

## Leads

L31 in [[Backlog L Learning]] compares training coordinates. I45 and I46 in [[Backlog I Inference and Graph Execution]] test updates and null spaces. Compare [[RQ-022 Certifying Critical Manifolds After Edits]].
