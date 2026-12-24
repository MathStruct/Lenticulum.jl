#open-problem

> **Status: open (2026-12-23).** Area: ordered objectives and risk. Related: [[Scalar and Multivariate Energy]], [[RQ-007 Risk Scalarisations and Local Decomposition]].

> Sources: original to this vault. The linked foundation notes give the background and references.

## Question

When can a planner move scalarisation across an inversion, a parallel combination or a change of grouping without changing values, preferred actions or best responses?

## Setting

Take a finite random cost vector $Z$ after conditioning, and one fixed scalarisation $\sigma$ per owner. Compare $\mathbb E[\sigma(Z)]$ with $\sigma(\mathbb E[Z])$. For independent components of the objective specify separately whether their scalarisations combine by addition or by a joint rule. No probabilistic independence is assumed.

## What is known

Equality for every two-point mixture implies affinity on a convex domain by the defining segment identity. For a convex function the first expression is at least the second. For a concave function the inequality reverses. For a quadratic with positive semidefinite metric $M$ and factor $1/2$, the difference is $\operatorname{tr}(M\operatorname{Cov}Z)/2$.

Let action A yield cost zero or two fairly and action B yield $1.2$ surely. For $\sigma(z)=z^2$ the expected scalar costs are $2,1.44$ and the scalarised mean costs are $1,1.44$. The preferred action reverses. A monotone nonlinear map need not be convex, as $\sqrt z$ on nonnegative costs shows.

In Lean: `exists_affine` (on a whole vector space), `map_mean_of_pairs` (on a convex domain: equality for two-point laws gives equality for all finite laws), `quadratic_gap` and `preference_reversal` in `lean/Lenticulum/Scalarisation.lean`.

## What would count as an answer

Specify the comparison maps and check their direction, unit and regrouping laws on three composable games. A Jensen inequality alone is insufficient to assert lax functoriality. Give conditions for unchanged best responses, for example a uniform error smaller than half a strict action gap.

## Why it matters here

An owner may need a second moment as a message even when another owner needs only the mean. In the quadratic case retaining the second moment recovers the exact expected cost.

## Leads

G14 ([[Composition Experiments]] §2) compared the placements of $\sigma$ with direct enumeration: the decision reverses at the root, the second moment restores it, and the half-gap condition was never violated on 4,410 small problems.
