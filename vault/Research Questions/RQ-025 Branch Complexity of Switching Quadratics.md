#open-problem

> **Status: open (2026-12-23).** Area: approximation theory. Related: [[Universal Approximation by Switching Quadratics]].

> Sources: original to this vault. The linked notes give the derivations and references.

## Question

How many shared-curvature branches are needed for accurate energies and answers at a given noise level?

## Setting

Compare hard minima and soft switches on compact domains. Vary curvature, temperature and intrinsic dimension independently. Use a fixed common additive offset for energy comparisons across queries.

## What is known

A finite net gives uniform energy approximation. Gaussian smoothing and positive quadrature give density at fixed positive temperature when curvature can grow. A fixed curvature cap bounds midpoint curvature. Uniform value error alone does not control stationary points.

## What would count as an answer

Give upper and lower bounds on branch count under explicit geometric hypotheses. Identify sufficient derivative or margin bounds for recovering clamped branches. Distinguish representational error from error due to fitting.

## Why it matters here

A universal learner whose switch count grows with ambient covering number may lose the computational advantage of a cheap branch solve.

## Leads

F30 in [[Backlog F Families]] compares analytic nets with fitted switches and a fixed-curvature negative control. Relate the results to [[RQ-017 Uniform Answers Under Composition]].
