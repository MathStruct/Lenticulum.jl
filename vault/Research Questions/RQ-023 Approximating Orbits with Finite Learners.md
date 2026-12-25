#open-problem

> **Status: open (2026-12-23).** Area: approximation and symmetry. Related: [[Universal Approximation Modulo Latent Symmetries]].

> Sources: original to this vault. The linked notes give the derivations and references.

## Question

Which finite learner families approximate a stable critical orbit with a quantitative cost bound and a verifiable guarantee of exact invariance?

## Setting

Start with a fixed orthogonal action on latent coordinates and a compact query family with a uniform normal gap. Compare exact invariant features, integrated polynomials and finite group sampling.

## What is known

Polynomial averaging gives existence under the stated extension hypothesis. A uniform gradient error controls displacement on a transverse slice if the approximate energy stays invariant and its slice Hessian stays positive. A small tilt can leave a single minimum of an entire circle, and moves it slightly off the circle.

In Lean (`lean/Lenticulum/OrbitCollapse.lean`): for the sphere of minima above and a linear tilt $\epsilon\langle u,h\rangle$ with *any* $\epsilon>0$ there is at most one global minimiser (`tilted_unique`). For every energy
that depends on $\lVert h\rVert$ only, a minimiser of the tilted one is $0$ or points exactly against the tilt (`tilted_direction`). For a smaller symmetry group this fails: $x^2+2y^2$ is invariant under a reflection, and tilted
along $(1,1)$ its minimum is at a multiple of $-(2,1)$. So the error of the approximation bounds how deep the wrong minima are, not how many points are lost.

## What would count as an answer

Bound width or degree and derivative errors in terms of target regularity, the action and the gap. If invariance is approximate, state which guarantee survives for approximate stationary sets and which fails for exact minima.

## Why it matters here

One accurate representative may look successful despite loss of all other equivalent states. A different polarity can make their loss visible.

## Leads

F28 compares exact and sampled averages. F29 drives the normal gap to zero. Connect these tests to [[RQ-017 Uniform Answers Under Composition]].

[[Small Adversarial Cases for Relational Models]] §4 gives the manual Julia experiments, and measurements on trained networks (F32): a plain network keeps 3 to 8 isolated minima of the circle, its mean over 8 rotations keeps 8, a network of $\lvert h\rvert^2$ keeps the orbit but lets it collapse too early.
