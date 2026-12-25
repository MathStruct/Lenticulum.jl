#open-problem

> **Status: open (2026-12-23).** Area: approximation theory. Related: [[Universal Approximation by Switching Quadratics]].

> Sources: original to this vault. The linked notes give the derivations and references.

## Question

How many shared-curvature branches are needed for accurate energies and answers at a given noise level?

## Setting

Compare hard minima and soft switches on compact domains. Vary curvature, temperature and intrinsic dimension independently. Use a fixed common additive offset for energy comparisons across queries.

## What is known

A finite net gives uniform energy approximation. Gaussian smoothing and positive quadrature give density at fixed positive temperature when curvature can grow. A fixed curvature cap bounds midpoint curvature. Uniform value error alone does not control stationary points.

For hard switches with a shared curvature $\lambda$ the infimum of the error over any number of branches is half the largest gap between $f-\frac\lambda2\|z\|^2$ and its concave envelope. The distance to a sphere in dimension $d$ needs at least $(4\epsilon)^{-d}$ branches for an error $\epsilon<\frac18$, and $O(\epsilon^{-d})$ suffice: the dimension of the space counts, not that of the set ([[Universal Approximation by Switching Quadratics]] §6, 2026-12-24, not reviewed).

With curvatures of their own the branches follow the set. For the distance to a circle, hard switches need $\epsilon^{-1}\log\frac1\epsilon$ branches with one curvature each and $\epsilon^{-1}$ with full matrices, both up to constants and with matching lower bounds ([[Universal Approximation by Switching Quadratics]] §8, 2026-12-25, not reviewed).

## What would count as an answer

Give upper and lower bounds on branch count under explicit geometric hypotheses. Identify sufficient derivative or margin bounds for recovering clamped branches. Distinguish representational error from error due to fitting.

## Why it matters here

A universal learner whose switch count grows with ambient covering number may lose the computational advantage of a cheap branch solve.

## Leads

F30 compared analytic nets with fitted switches and a fixed-curvature negative control ([[Universal Approximation by Switching Quadratics]] §7). Open: the same count for soft switches at a fixed temperature, for branches with their own curvatures in dimensions above two, and margin conditions under which clamped answers are recovered. Relate the results to [[RQ-017 Uniform Answers Under Composition]].
