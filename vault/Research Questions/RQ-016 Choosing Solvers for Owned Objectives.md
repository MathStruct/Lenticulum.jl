#open-problem

> **Status: open (2026-12-23).** Area: variational inequalities and optimisation. Related: [[Objectives and Owners in Statistical Games]], [[Compositional Inference and Optimisation]].

> Sources: original to this vault. The linked foundation notes give the background and references.

## Question

Can a planner select a solver for an owned objective using local derivative bounds and the wiring, with a certificate for the requested solution concept?

## Setting

Let $g$ stack the owners' own-action gradients. Specify the feasible product set, information pattern, timing and whether gradients include the response of inferred variables. Start with simultaneous, smooth, own-action convex games on boxes. Use the projected residual $\|x-\Pi(x-\eta g(x))\|/\eta$ for a fixed positive step. Compare it with the largest cost reduction by a unilateral feasible change.

## What is known

For differentiable own-action convex problems the first-order inequality for each block is necessary and sufficient. Summing the inequalities gives the product variational inequality. Conversely vary just one block. Under strong monotonicity and a Lipschitz bound, [[Objectives and Owners in Statistical Games]] §4 gives a contracting projected step. A purely skew field can defeat the same forward method.

Drop own-action convexity and minimise $-x^2$ on $[-1,1]$. At zero the projected residual vanishes but the unilateral improvement is one. A small residual also cannot decide whether the intended timing was simultaneous or hierarchical.

## What would count as an answer

Provide sound sufficient rules and an explicit undecided outcome. Compare the selected plan to dense small-game solutions and reject false equilibrium claims. Measure certificate cost separately from iteration cost. Use the derivative of the deployed update when testing stability and that of the stated game when testing incentives.

## Why it matters here

A successful numerical solve of a detached field may answer the wrong game. The classification should tell a user whether the result is a stationary point, an equilibrium or a certified minimum.

## Leads

G15 ([[Composition Experiments]] §4) compared descent, projected forward steps and extragradient, G12's incompatible loop included. Which method wins depends on $\mu$, $L$ and the step. A selection rule with an undecided outcome is not written.
