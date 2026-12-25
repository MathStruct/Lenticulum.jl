#open-problem

> **Status: open (2026-12-23).** Area: differentiable inference. Related: [[Curvature of Soft Switches]].

> Sources: original to this vault. The linked notes give the derivations and references.

## Question

When can a small switch-space calculation safely replace a full inertia calculation along an inference trajectory?

## Setting

Begin with an SPD weighted branch Hessian and a small set of alternatives. Compare separated, overlapping and tied branches. Then introduce shared switches, dependent gradient differences and a singular base.

## What is known

The weighted gradient covariance is a negative update of rank at most the outcome count minus one. For an SPD base a Schur complement gives the negative and zero counts exactly. A residual bound encloses the small matrix error.

In Lean: `lean/Lenticulum/SwitchInertia.lean` (`negCount_downdate`, `finrank_ker_downdate`, `posDef_downdate_iff`, `negCount_eq_of_certificate`); see [[Curvature of Soft Switches]] §2.

## What would count as an answer

Provide a sign certificate including roundoff, a fallback near a zero crossing and a cost model accounting for all base solves. For approximate compression include the discarded covariance norm. Establish whether a region around the iterate can be certified.

## Why it matters here

A negative direction may separate two valid explanations. Treating it as a numerical null space can remove a branch.

## Leads

I47 is done ([[Composition Experiments]] §14): no false certificate on 2000 random models, unresolved signs near the threshold, and a clear gain in time where the factor of the base is reused or sparse. Open: rounding with a proof, a trajectory on which the base changes, a region around the iterate. See [[RQ-010 Composing Solver Guarantees]].
