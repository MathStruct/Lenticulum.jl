#open-problem

> **Status: open (2026-12-23).** Area: numerical linear algebra and learning. Related: [[Square-Root Factors and Gaussian Branches]]. Also backlog work: I45, I46 ([[Backlog I Inference and Graph Execution]]) and L31 ([[Backlog L Learning]]).

> Sources: original to this vault. The linked notes give the derivations and references.

## Question

Which local representation and update strategy preserve the observable solution and its gradient most cheaply as rows and clamps change?

## Setting

Use affine whitened factors at fixed switch assignments. Separate trainable residual parameters from query-specific elimination data. Compare full rank, a known invariant null space and a rank-changing edit.

## What is known

Stacking rows adds information. QR solves the full-rank least-squares problem and gives the branch volume. SPD Cholesky coordinates need no eigenvector choices, but their diagonal alone cannot control conditioning. Rectangular roots have redundant row rotations.

I45 (done 2026-12-23, [[row_qr]]) measured dense updates at 4 to 64 coordinates. Appending always beat refactoring; removing did up to about one row in 16, except at 4 coordinates with many rows. The gradient of the evidence with respect to the rows costs several refactorisations when there are many rows, so in training the reused forward factorisation saves little. A drift estimate decides when to refactor; it is a heuristic, not a certified bound. Sparse storage is open.

I46 (done 2026-12-23, [[row_qr]] §6) read out rank-deficient systems. A readout that vanishes on the kernel has the same value and the same offset gradient in every gauge. The gradient in the rows agrees between gauges only after projection on the changes that keep the kernel; a change that breaks it can make the readout jump. Isotropic damping biases readouts, more on longer chains.

L31 (done 2026-12-24, [[Composition Experiments]] §15) compared training coordinates on small dense precisions. Triangular and rectangular roots trained equally well; bounded eigenvalues took several times the evaluations and could not reach a target outside the bound. Solves from the root stay accurate near rank loss, solves from the formed precision do not.

## What would count as an answer

The rows I45, I46 and L31 are done when their measurements are recorded. The question is answered by the general rule below, which they inform.

Give an update rule with explicit rank, residual and readout checks. Quantify when retriangularisation wins over refactoring, including backward and evidence costs. Reject a cached reduction after a symmetry-breaking edit.

## Why it matters here

A small forward residual can coexist with a biased evidence score, a wrong readout or an unstable gradient.

## Leads

L31, I45 and I46 are done, see above. I45 and I46 in [[Backlog I Inference and Graph Execution]] test updates and null spaces. Compare [[RQ-022 Certifying Critical Manifolds After Edits]].
