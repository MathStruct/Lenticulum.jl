#open-problem

> **Status: open (2026-12-23).** Area: variational inequalities and optimisation. Related: [[Objectives and Owners in Statistical Games]], [[Compositional Inference and Optimisation]].

> Sources: original to this vault. The linked foundation notes give the background and references.
>
> Bibliography: [[Bibliography#^nesterov2004introductory|Nesterov 2004]]

## Question

Can a planner select a solver for an owned objective using local derivative bounds and the wiring, with a certificate for the requested solution concept?

## Setting

Let $g$ stack the owners' own-action gradients. Specify the feasible product set, information pattern, timing and whether gradients include the response of inferred variables. Start with simultaneous, smooth, own-action convex games on boxes. Use the projected residual $\|x-\Pi(x-\eta g(x))\|/\eta$ for a fixed positive step. Compare it with the largest cost reduction by a unilateral feasible change.

## What is known

For differentiable own-action convex problems the first-order inequality for each block is necessary and sufficient. Summing the inequalities gives the product variational inequality. Conversely vary just one block. Under strong monotonicity and a Lipschitz bound, [[Objectives and Owners in Statistical Games]] §4 gives a contracting projected step. A purely skew field can defeat the same forward method.

Drop own-action convexity and minimise $-x^2$ on $[-1,1]$. At zero the projected residual vanishes but the unilateral improvement is one. A small residual also cannot decide whether the intended timing was simultaneous or hierarchical.

**What the residual certifies** (2026-12-25, not reviewed). Fix the other players. Let one player have the cost $f$ on a closed convex set $C$ whose points are at most $D$ apart, the own gradient $g$ at $x\in C$, and the
projected residual $r$ for the step $\eta>0$.

- If $f$ is **convex**, no feasible change of this player gains more than $r\,(\eta\lVert g\rVert+D)$. With this at most $\epsilon$ for every player, a feasible point is an $\epsilon$-Nash equilibrium. (`nash_of_residuals` does not ask that $x$ is feasible; then it says only that no feasible change gains more than $\epsilon$.)
- If $f$ is **$L$-smooth**, convex or not, the projected step of this player alone gains at least $\eta(1-\eta L/2)\,r^2$. So for $\eta<2/L$ a large residual refutes an equilibrium.
- Without convexity and with a small residual the planner has to answer *undecided*: that is the example above.

Both bounds need the own gradient with the other players fixed, so they are about simultaneous play. In Lean (`lean/Lenticulum/ResidualCertificate.lean`): `improvement_le`, `nash_of_residuals`, `improvement_ge`,
`nonconvex_example`. The residual is the length of the *gradient mapping* of Nesterov ([[Bibliography#^nesterov2004introductory|2004]], §2.2.3; the book was not read, only its table of contents), so bounds of this kind are known. There convexity and smoothness enter as the first-order inequalities at $x$. Both bounds held for 200 000 random quadratic costs on $[-1,1]$ (script not in the repository); the gain reached $0.91$ of the
upper bound, with a median of $0.25$.

## What would count as an answer

Provide sound sufficient rules and an explicit undecided outcome. Compare the selected plan to dense small-game solutions and reject false equilibrium claims. Measure certificate cost separately from iteration cost. Use the derivative of the deployed update when testing stability and that of the stated game when testing incentives.

## Why it matters here

A successful numerical solve of a detached field may answer the wrong game. The classification should tell a user whether the result is a stationary point, an equilibrium or a certified minimum.

## Leads

G15 ([[Composition Experiments]] §4) compared descent, projected forward steps and extragradient, G12's incompatible loop included. Which method wins depends on $\mu$, $L$ and the step. A selection rule with an undecided outcome is not written.
