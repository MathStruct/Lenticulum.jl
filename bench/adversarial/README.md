# Manual adversarial benchmarks

Run from the repository root with Julia 1.12. This is a correctness benchmark.
Timing includes Julia compilation if you measure the process externally.
The directory is deliberately outside the nonrecursive smoke discovery in
`bench/smoke.jl`. No workflow or package tests invoke it.

```sh
# Standard library only
julia bench/adversarial/run.jl
julia bench/adversarial/runtests.jl

# Local packages, with a separate environment
julia --project=bench/adversarial -e 'using Pkg; Pkg.instantiate()'
julia --project=bench/adversarial bench/adversarial/run.jl --families > results.tsv
julia --project=bench/adversarial bench/adversarial/runtests.jl --families

# The same two-offset mixture evaluated three ways
julia --project=bench/adversarial bench/adversarial/run.jl --families RQ008
```

Pass case IDs to select a subset. IDs are case sensitive. With no IDs,
`LENTICULUM_SMOKE=true` selects six cases for a shorter manual run.
`ADVERSARIAL_SEED` defaults to 42. Each case gets its own reproducible RNG,
independent of evaluation order. The CLI writes TSV to stdout and provenance
and coverage counts to stderr. It reads no datasets and trains no neural nets.

## Reading the results

The reference implementation computes the requested statistics independently of
the expected vectors. Controls deliberately drop information or omit a correction.
A control should miss. A family miss measures disagreement with the target. For
example, on RQ006 converged pairwise BP gets the first mean right but gives
variance 1/√5 where the exact answer is 1/2. The harness tests both numbers.

Rows report labels, values, expected values, maximum absolute error and tolerance.
A missing or extra root has infinite error. A nonfinite value, malformed output
or thrown exception is an error. Unsupported cases are skipped and counted in
the summary. Compare methods on shared cases only. The CLI exits nonzero for
adapter errors, reference failures or a control unexpectedly passing. The local
tests also check the expected coverage and the known BP discrepancy.

## What runs

See [the catalogue](../../vault/Research%20Questions/Small%20Adversarial%20Cases%20for%20Relational%20Models.md)
for the mathematics. `cases()` lists inputs and the ordered labels for every query.
The 35 fixtures cover RQ001–RQ009, T1–T11, the two-switch example, six language
cases, the [F18 coupling](../../vault/Foundations/Exchanging%20Beliefs%20Between%20Frozen%20Models.md),
a two-branch ring slice and six latent symmetry experiments. The theory probes test small necessary conditions.
They do not establish the corresponding general conjectures.

| Adapter | Cases | Measurement |
|---|---|---|
| bp | RQ006 | Gaussian priors and pair constraints, flooding to convergence |
| switching | RQ008 | Difference of clamped free energies at 0.5 and 0 |
| regime | RQ008, RQ009 | Same energy difference, then equal-height branch masses and variances |
| diffusion | RQ008, ring | Analytic mixture density at zero noise, then implicit roots on a discretised noisy circle |
| solver | T1, T8, T11 | Multi-start Picard, Broyden and damped Picard |
| categorical | T10, duplicate, impossible | Mycelium pooling with explicit prior correction and observation-ID deduplication in the adapter |
| circle | F27, F29, L28, L29, L30 | The solver and the adjoint of VariationalDiffusion on the exact circle energy ([circle.jl](circle.jl)); three known misses, below |
| table | T9, labels, correlation, deletion, copy, bridge | Exact TableFactor messages from joint counts or fitted coupling |

For RQ008 the hard-envelope control has the opposite energy ordering. The ring
tolerance allows smoothing displacement from the clean radius. T2 checks the
small-noise approximation at two specified widths. T5 tests a support flag for
a known training arc. The table adapter uses observed joint endpoint counts,
including for T9 where the intervening letter is hidden. Deletion rebuilds the
table and supplies a baseline for a future cached implementation. The bridge
uses 500 EM steps on exact population counts, then predicts in both directions
given the first symbol. Its reference conditions the observed counts directly.

## Latent symmetry experiments

Run just these six without installing packages. With `--families`, the adapter `circle`
measures five of them.

```sh
julia bench/adversarial/run.jl F27 F28 F29 L28 L29 L30
```

All six use the circle energy `(dot(h,h)-b)^2/4`. See [symmetry.jl](symmetry.jl)
for the ordered measurements. The expected values are analytic.
The reference checks the formulas and the harness. The controls
each change one assumption and should all report `miss`.

The adapter `circle` runs the solver, the stability test and the adjoint of
VariationalDiffusion on the same energy, written down exactly. It passes F27 and L29 and
misses three cases, which `runtests.jl` pins. In F29 and L30 the curvature vanishes at
one value of `b`. There the default tolerance on the gradient, 1e-9 times one plus the norm of the
state, leaves a radius of about 1e-3
where the exact radius is zero. In L28 the answer at tangency lies about 1e-4 beside the
tangent point for the same reason. F28 fits learners. Trained networks, the averaged
network and the sensor as a factor of a graph are measured in
[symmetry_learner.jl](../symmetry_learner.jl).

| ID | Reference experiment | Deliberate mistake |
|---|---|---|
| F27 | Compare 12 normal offsets with the residual bound, classify two stationary points and estimate the quartic gradient order | Declare every stationary point a minimum |
| F28 | Fit radial and tilted polynomials, average exactly and with two rotations, check derivatives and coverage | Report radius error as full Hausdorff error |
| F29 | Sweep a quadratic perturbation through orbit collapse and check the slice hypotheses | Certify every positive target radius |
| L28 | Insert a coordinate sensor, solve for intersections, test infinitesimal and finite rotations, delete the sensor from the factor list | Keep the old fixed-angle representative and the deleted factor |
| L29 | Compare bordered, projected and pseudoinverse adjoints against finite differences and quantify damping bias | Replace the bordered answer with isotropic damping |
| L30 | Compare one-sided slopes for the squared radius and its square and track the normal gap | Infer smoothness from a finite pseudoinverse at zero |

F28 uses the same training target with a controlled linear tilt for both fits.
The random phase rotates a pair of samples separated by 120 degrees. This
halves the tilt amplitude for every seed. The residual tilt of 0.231 gives
a unique minimiser of radius 1.1 since `1.1*(1.1^2-1) = 0.231`. The farthest
point on the original circle is 2.1 away. F29 and L30 use a scalar numerical
minimisation independent of the closed-form radius oracle. L30's step
comparison is a diagnostic on these examples, not a proof of smoothness.

## Formula checks

`formulas.jl` runs with `runtests.jl`. It compares formulas of five vault notes
with finite differences or dense solves on random instances: diffusion clocks,
square-root factors, soft-switch curvature, scalarised losses and conditional total variation. It
tests the notes, not the library.

## Adding a learner

Include the module once. A callable receives the case ID, a private copy of
the inputs and a seeded RNG. Return a real vector in label order or `nothing`
for unsupported queries. A closure can capture a trained model. Reset mutable
model state between cases unless the fixture specifies a sequence of edits.

```julia
include("bench/adversarial/Adversarial.jl")
using .Adversarial
function independent(id, d, rng)
    id == :RQ005 || return nothing
    [sum(1 / d.cov[i,i] for i in axes(d.cov,1))]
end
rows = evaluate(independent; seed=42)
report(stdout, "independent", rows)
```

The example intentionally overcounts information. For CLI comparisons add a
named callable to `families` in `families.jl` and declare its supported IDs in
`runtests.jl`. For a new task add a fixture, an independent numerical reference
and a test that can distinguish a plausible wrong answer. For stochastic learners
repeat across seeds and estimate uncertainty before interpreting a tolerance miss.
