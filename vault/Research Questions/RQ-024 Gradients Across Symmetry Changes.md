#open-problem

> **Status: open (2026-12-23).** Area: implicit differentiation. Related: [[Implicit Differentiation Modulo Latent Symmetries]].

> Sources: original to this vault. The linked notes give the derivations and references.

## Question

When do readout gradients extend continuously as a symmetry changes or a critical orbit collapses?

## Setting

Follow a one-parameter family of clamped energies. Compare invariant readouts with branch-specific observations. Separate changes in orbit dimension from vanishing curvature transverse to the orbit.

## What is known

On a fixed regular orbit a transverse solve gives a unique invariant gradient. For the circle the squared radius has unit derivative for positive b, but its minimum value as a readout across both signs is max(b,0). A pseudoinverse at zero returns 0, the slope from the side of negative b, and misses the slope 1 from the other side.

In Lean (`lean/Lenticulum/OrbitCollapse.lean`) for the energy $\frac14(\lVert h\rVert^2-b)^2$ in every dimension from one on: the minimisers for both signs of $b$ (`isMin_iff`), one value of the readout for all of them
(`readout_eq`), the slopes $1$ and $0$ on the two sides (`readout_right`, `readout_left`), and that no derivative exists at the collapse (`readout_not_differentiable`). The pseudoinverse of the zero Hessian returns
$0$ there, so it matches the side without an orbit and misses the other one.

On a branch of constant rank the gradient is settled: [[Observable Derivatives at Constant Rank]] says which perturbations it covers. Two limits follow. A perturbation that breaks the symmetry can change the rank, and its linearised gradient can then depend on the representative even for an invariant readout (`tilted_circle`).
At a change of rank all linear tests can pass at every solution although there is no derivative (`quartic_fold`). For one parameter, equal limits of the gradient from both sides are sufficient; a condition at the transition itself is open.

## What would count as an answer

Give sufficient hypotheses on the mixed derivative and readout couplings to the vanishing modes, with branch agreement at the transition. When differentiability fails, specify a one-sided report or abstention test.

## Why it matters here

Damping may conceal genuine nondifferentiability. Assuming every small eigenvalue is a gauge direction can also discard finite learning signal.

## Leads

L29 compares adjoint formulations on regular branches. L30 distinguishes a kink from a smooth extension. See [[RQ-021 Observable Stability with Latent Variables]] for the fixed-rank case.

[[Small Adversarial Cases for Relational Models]] §4 gives the manual Julia experiments, and measurements of the library's adjoint (F32): the Krylov pullback agrees with the bordered system on the exact circle, the dense one refuses or answers depending on rounding.
