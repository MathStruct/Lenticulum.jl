#open-problem

> **Status: open (2026-12-23).** Area: local geometry and graph edits. Related: [[Morse-Bott Critical Manifolds]].

> Sources: original to this vault. The linked notes give the derivations and references.

## Question

Which local factor data certify that the current Hessian kernel consists exactly of observable-preserving symmetry directions after a graph edit?

## Setting

Start with zero-residual least squares. Clamp the requested evidence and expose local Jacobian actions and candidate Lie algebra generators. Then allow incompatible data and a shifted optimum.

## What is known

Positive semidefinite Hessians at one state have a sum kernel equal to the intersection of their kernels. A tangent sensor can leave a zero Hessian direction even when the solution is isolated. The kernel alone cannot certify an orbit.

In Lean (`lean/Lenticulum/OrbitCollapse.lean`): the kernel of the sum (`sum_kernel`), and the unit circle with a sensor on its tangent $y=1$ (`tangent_sensor`): the solution $(0,1)$ is isolated, and along the
tangent the energy is $t^4/4$.

## What would count as an answer

Give a sufficient test combining invariance on a neighbourhood, a lower bound on transverse curvature and a radius for reusing the certificate. Specify when a new solve or an explicit ambiguity report is necessary.

## Why it matters here

An old reduction may exclude a new solution or identify states that the newly attached sensor can distinguish.

## Leads

F27 checks local distance estimates. L28 invalidates a cached tangent basis after a sensor edit. Compare with [[RQ-012 Reusing Guarantees After Graph Edits]] and [[Implicit Differentiation Modulo Latent Symmetries]].

[[Small Adversarial Cases for Relational Models]] §4 gives the manual Julia experiments, and measurements of the library (F32): on the exact circle the solver's stability flag is decided by rounding, and a graph with a sensor does not return the intersections by default, because it anchors channels without evidence at 0.
