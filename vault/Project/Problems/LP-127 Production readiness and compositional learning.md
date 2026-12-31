#problem #overview

> **Status: open, 2026-12-29.** Release a tested CPU subset first. For learned relations the central question is whether independently trained factors still give reliable answers when wired together. The work is tracked in [[Feature Backlog]].

> Sources: review of `master` at `5cf1ad0`. Code: `lib/Mycelium.jl/src/passing.jl`, `lib/VariationalDiffusion.jl/src/report.jl`, `lib/VariationalDiffusion.jl/test/f60_likelihood.jl`. Measurements: [[product]] §5, [[MNIST in Both Directions]], `bench/structure_compile.md`.
> Theory (CT-ML wiki): the relevant statements and open questions are in this vault, linked below.

## What could ship first?

`20261229-proto`, released and registered on the same day, is a snapshot of the whole repository. It names known limits but no supported subset. The subset below is for a later release.

Start with fixed linear Gaussian trees on CPU in Float64. Admit a factor and schedule only after a randomized comparison with a dense joint solve. Check means, covariance and evidence where defined. Include ill-conditioned systems and contradictory hard evidence, with an explicit unsupported result where appropriate. Then add enumerable categorical trees and a small set of tested learning paths.

This boundary follows the evidence. The graph already distinguishes convergence from exact marginals in `ConvergenceReport`. A tree with a mixture collapsed to its moments can still be approximate. An iterated schedule can converge while its variance is wrong. Keep each claim tied to the combination of factor, representation and schedule that the tests cover.

| Decision | Evidence required before widening support |
|---|---|
| Publish the CPU subset | Q64–Q65. Install from a clean depot, run a public example, compare against an independent oracle and publish the compatibility matrix. Q60 targets gaps where the selected paths use blocks, plates or acceleration. |
| Support saved models | O2 and Q66. Load an older fixture in a fresh process, reproduce its predictions and resume a training step with the documented tolerance. |
| Support implicit training | L35, Q63, Q68 and L36. Identify the derivative being returned. Compare against analytic gradients on regular branches and exercise refusal at a fold. |
| Support changing graphs | I1, I2, I10, I53–I54 and T6. Compare edits with fresh solves and report compilation, steady-state latency, allocations and numerical error separately. |
| Support learned products | V125, I56, F61, F60 and F64. Check prior accounting and uncertainty against exact joints before passing weighted draws to another factor. |
| Support a GPU configuration | I32, Q26 and Q67. Repeat numerical and performance checks on named hardware with synchronization and memory measurements. |

These are separate decisions. A limitation of a learned product need not delay a Gaussian release. A new combination remains experimental until someone can reproduce the corresponding check.

## Findings to resolve first

1. **F61.** The strong-separator example in [[product]] §5 reports only 82–83% of the analytic variance. The test records the failure with `@test_broken`. Reproduce the discrepancy across seeds, then fix the proposal or refuse the affected regime. Keep a nearby supported case to catch over-rejection. The infinite-second-moment diagnosis in [[LP-126 Findings of the reviews of the ten tasks]] remains a hypothesis.
2. **Q58.** In Float32 the rounding floor of a high-precision anchor can exceed the stopping tolerance. Vary precision and coordinate scale against a Float64 reference. A scaled criterion must also reject a deliberately wrong weakly constrained coordinate.
3. **L35.** An unstable regular root can have a branch derivative. Allow an explicit branch request and make the stable-solution policy reject it. Daniel agreed on 2026-12-29: refuse by default, allow on explicit request. Test both on the same root. A singular fold requires a separate diagnosis.
4. **Q63.** In [[report]], `trusted` means the flag list is empty. A missing reference, a missing tolerance or an unavailable condition estimate can leave a property unchecked. Report each requested property as verified, violated, unknown or inapplicable. Record the test and its assumptions. Multiple roots violate uniqueness only when the caller requires it.

## What is being composed?

Suppose two frozen models describe joint laws on $(X,Z)$ and $(Z,Y)$ with the same marginal $p_Z$. If the intended joint makes $X$ and $Y$ conditionally independent given $Z$, then on positive-mass states

$$
p(x,z,y)=\frac{p_1(x,z)p_2(z,y)}{p_Z(z)}.
$$

Summing out either private coordinate recovers the other model. Multiplying without the denominator weights the shared state by its prior twice. If the marginals disagree, no joint preserves both. A bridge, an explicitly chosen replacement prior or a refusal then becomes part of the model. The same division cannot simply be repeated around a cycle.

V125 and I56 should distinguish a constraint, residual, potential, joint law, conditional law, likelihood, density ratio, score and player objective. Declare the operations each supports. For example, [[implicit_factor]] divides out an incoming anchor but a learned internal prior can remain. Track which observation each message already contains. F64 extends [[Exchanging Beliefs Between Frozen Models]] to learned nonlinear states, both directions and deliberate prior mismatch.

## When does a good factor give a good answer?

**Geometry.** Intersect $y=x^2$ with $y=0$. Moving the line up by $ε$ moves the roots by $\sqrt{ε}$. Moving it down removes both. A small error on each factor cannot by itself certify existence or branch recall. At a regular isolated root of a differentiable square residual $F$, a first-order perturbation of a readout $h$ is

$$
\Delta h \approx -Dh\,(D_zF)^{-1}(e_{\rm model}+e_{\rm inference}+e_{\rm solve}).
$$

This assumes the three errors can be represented as additive residual perturbations on the same branch. It gives no global guarantee. V126 asks for local bounds and sparse estimates. See [[RQ-010 Composing Solver Guarantees]] and [[RQ-017 Uniform Answers Under Composition]].

**Latent states.** If the linearized equation is consistent, a readout has the same first-order change for all solutions exactly when $Dh$ kills the kernel of $D_zF$. V129 asks how far this extends along nonlinear fibres. L36 should distinguish following a branch, differentiating a finite solver, differentiating an expectation including its changing weights, and differentiating an invariant observable. See [[RQ-021 Observable Stability with Latent Variables]] and [[RQ-024 Gradients Across Symmetry Changes]].

**Probability.** The finite conditional bound in [[RQ-018 Compatible Conditional Measures]] scales as joint total variation divided by query mass. A rare query can therefore fail despite excellent average fit. L37 varied the distribution of masks and scored rare queries separately ([[Training over Queries]]): on a small learner the joint fit hides the failure, and weights on rare evidence repair it where sampled masks do not. V127 asks for the continuous analogue with smoothing bias exposed.

**Representation.** A stable root of a smoothed field need not lie on the data support. The initial single-seed two-ring experiment in `lib/VariationalDiffusion.jl/examples/calibration.md` missed the minority ring at default levels. Later filters trade recall for rejection. Compare two alternatives on the same held-out queries.

- V130 and F62 separate a residual defining admissibility from transverse precision and a density along the relation. Check volume corrections before interpreting energies as probabilities.
- V128 and F63 start from [[Universal Approximation by Switching Quadratics]]. Track what component pruning costs in mass and answers as the graph grows. Compare small graphs with exact elimination before using the result to choose an inference method (I55).

## What would justify the extra machinery?

Measure compilation separately. In the December run of `bench/structure_compile.md`, the first Zygote call through `infer!` took 4.5 s at 31 factors and 9.5 s at 121 on a shared machine. These are first calls on new structures. Compare a declarative graph, a reusable typed plan and independent workspaces before investing in Q16. Use the same problems to choose the P40 backend and evaluate learned warm starts (L38).

T4 should publish failures alongside accuracy, latency and memory. [[MNIST in Both Directions]] already separates classification accuracy from solver stability. A stronger demonstration would keep the graph fixed and change the question.

- **T5, ModularEIT.** Fit a physical model once. Predict voltages, reconstruct conductivity and fill missing electrode readings on held-out simulations. Compare each direction to a dedicated solver. Include a mismatch in contact impedance to expose overconfident answers.
- **T6, streaming estimation.** Change one observation at a time. Compare incremental inference with a full recomputation, including after a dropped sensor returns. Ask an external user to reproduce one pilot from the installed package.

This assessment uses the repository's recorded runs. No Julia benchmark, GPU measurement or proof was independently rerun for this note.
