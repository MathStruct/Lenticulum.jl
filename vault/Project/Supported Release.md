#overview

> **A proposal (Q64), 2026-12-31. Daniel decides; nothing here is in force.** What a first release could promise,
> per factor, schedule, precision, derivative, platform and Julia version, what backs each promise, and what happens
> outside it. The public symbols are in [[Supported Release Symbols]]. Brought up to date 2027-01-02. A model (vibe, on
> #297) reviewed it; the corrections of that review are not reviewed.

> Sources: the test files listed under *Evidence*, `.github/workflows/`, [[LP-127 Production readiness and compositional learning]].
> Code: `tools/support_matrix.py`, `tools/public_api.jl`.

`python3 tools/support_matrix.py` fails when a factor or schedule is added without a row, a cited test file is gone or
no longer included, the runners or Julia versions of the workflows change, or the AD matrices change
(`--write` rewrites that table). It cannot tell whether a test shows what a cell says: that was read by hand, from
test names, headers and the cited parts, not from every line.

## Words

| word | meaning here |
|---|---|
| supported | on CPU, run by CI on pull requests that change it, compared with an oracle that does not use the code under test (dense joint solve, closed form, enumeration, quadrature), and in the proposed scope |
| experimental | a passing test, but the oracle is narrow (fixtures, one instance, another path of the same code), the method is an approximation, the run is emulated or weekly, or it is outside the proposed scope |
| refused | throws on purpose, and a test asserts it |
| untested | no test found |

**Proposed scope:** linear Gaussian trees with fixed structure, and enumerable categorical trees, on CPU.
"Supported" on a learned or iterative component is not proposed, however well it is tested.

## Factors

The device column is JLArrays, which runs on the CPU. No CI job has a GPU; see *Platforms*.

| factor | CPU Float64 | CPU Float32 | JLArrays | reviewer |
|---|---|---|---|---|
| `GaussianFactor`, `GaussianPrior` | supported [oracle] | supported [f32] | experimental [dev] | |
| `DataFactor` | supported [oracle] | supported [f32] | experimental [devg] | |
| `InputFactor` | experimental [input] | untested | experimental [devg] | |
| `LinearConstraintFactor` | supported [hard] [spanning] | supported [f32] | experimental [dev] | |
| `HardConstraintFactor` | supported [hard] [hardF] | supported [f32] | experimental [dev] | |
| `SumFactor` | supported [glue] | experimental [elt] | experimental [dev] | |
| `SplitFactor` | supported [split] | experimental [split] | experimental [dev] | |
| `ScaleShiftFactor` | supported [scale] | experimental [elt] | experimental [dev] | |
| `SharedNormalFactor`, `NormalGammaPrior` | supported [ng] | experimental [elt] | experimental [dev] | |
| `TableFactor` | supported [table] | untested | untested | |
| `ClusterFactor` | supported [cluster] | experimental [mel] | experimental [devg] | |
| `RelayFactor` | supported [relay] | experimental [mel] | untested | |
| `SwitchingConstraintFactor` | experimental [switch] [cluster] | experimental [f32b] | experimental [dev] | |
| `RegimeFactor` | experimental [regime] | experimental [f32b] | experimental [dev] | |
| `NonlinearFactor` | experimental (linearised) [nl] | experimental [f32b] | experimental [dev] | |
| `FunctionFactor` | experimental (linearised) [glue] | experimental [elt] | experimental [dev] | |
| `LikelihoodFactor` | experimental (Laplace, EP) [lik] | experimental [elt] | experimental [dev] | |
| `PriorFactor`, `LossFactor`, `OptimiserFactor` | experimental [conf] | untested | untested | |
| `OverlayFactor` | experimental [overlay] | untested | untested | |
| `ExposedFactor` | experimental [exposed] | untested | untested | |
| `ComposedFactor`, `TensorFactor` | experimental [game] | experimental [elt] | experimental [dev] | |
| `StraightThroughFactor` | experimental [st] | untested | untested | |
| `ToricFactor`, `PolynomialFactor`, `PluckerFactor` | experimental [alg] | experimental [aelt] | experimental [adev] | |
| `GeneratorFactor`, `RatioFactor`, `NoiseSource` | experimental [adv] | experimental [advl] | experimental [advl] | |
| `DEQFactor`, `NeuralODEFactor` | experimental [layers] | untested | experimental (weekly) [ldev] | |
| `LuxFactor` | experimental [layers] | untested | untested | |
| `DiffusionFactor` | experimental [vd] | experimental [q54] [q58] | experimental [vdev] | |

`ImplicitLayers`' device tests run in the weekly job only (`Weekly.yml`, since Q72): a pull request does not run them.
They passed locally on 2027-01-02 in a full `Pkg.test()` (Julia 1.13.4, Enzyme 0.13.247, JLArrays 0.5.2: 3458 assertions, about 23 of
79 min); `LuxFactor` is not in them.

## Schedules and solvers

"Loopy" means Gaussian means only: the variances of loopy belief propagation are approximate by construction, and
`ConvergenceReport` leaves `exact_marginals` unknown for an iterated schedule ([report]).

| schedule or solver | Gaussian tree | loopy Gaussian | mixtures, switching | reviewer |
|---|---|---|---|---|
| `TreeSchedule` | supported [oracle] | refused by `tree_schedule` [mrun] | experimental (collapsed, reported inexact) [exact] | |
| `SequentialSchedule` | experimental [coupled] [adjoint] | experimental [coupled] | experimental [switch] | |
| `FloodingSchedule` | experimental [pflood] | experimental [p9] | experimental [mix] | |
| `ResidualSchedule` | experimental [queue] | experimental [p9] | experimental [queue] | |
| `spanning_tree_schedule` | supported [spanning] | experimental [spanning] [p9] | untested | |
| `AndersonSchedule` | experimental [anderson] | experimental [spanning] [p9] | untested | |
| `ForwardBackwardSchedule` | experimental [alg] | untested | untested | |
| `HybridSchedule` | experimental [mplates] | untested | experimental [switch] | |
| `PlateSchedule` | supported [plates] | experimental [plates] | experimental [regplate] | |
| `GroupedSchedule` | experimental [grouped] | experimental [grouped] | untested | |
| `ChainSchedule`, `smooth_chain` | supported [chain] | refused (not a chain) [chain] | untested | |
| `kalman_smoother` | supported [kalman] | not applicable | not applicable | |
| `smooth_trajectory` | experimental [traj] | not applicable | not applicable | |
| `GibbsSampler` | experimental [gibbs] | untested | experimental [gibbs] | |
| `fit_em` | experimental [em] | untested | experimental [em] | |

`AndersonSchedule` of a `ResidualSchedule` is refused (`lib/Lenticulum.jl/test/runtests.jl`). The loopy column is
outside the proposed scope, so nothing in it says "supported".

Schedule by factor by precision is not crossed: most schedule tests use a handful of factors, so a factor and a
schedule that each say "supported" need not have been run together.

## Derivatives

| target | status | reviewer |
|---|---|---|
| envelope gradient of the free energy (fixed factor beliefs), Gaussian trees | supported [oracle] [zkeys] | |
| the named meaning of `free_energy_gradient` (`gradient_semantics`) | supported [semantics] | |
| implicit graph adjoint and replay through sweeps | experimental [adjoint] | |
| DEQ implicit solve, Euler and RK4 flows | experimental [lpar] | |
| `implicit_pullback` of a diffusion relation | experimental [vd] [l35]; refuses unstable and singular roots [l35] [sing] | |
| `implicit_gradient`: a branch, an unrolled descent, an expectation over answers or an observable, by name | experimental [l36]; refuses ties of the selection, broken symmetries and folds | |
| reverse mode through `infer!` with plate, hybrid or grouped schedules | refused [lp114ml] | |

By backend, one fixture per row against finite differences, operation by operation. "passes" is experimental evidence,
not support. "fails" is a recorded `@test_broken`: in the recorded runs the backend threw; if it returns instead, a
wrong value fails the test and a right one is reported as an unexpected pass. "not run" is a row that the matrix skips,
because there is nothing to differentiate or because Enzyme did not finish compiling it. An operation that a cell does
not name has no row. Many rows run in the slow tier only.

The rows of a whole graph are not in the table. Recorded failures there: `free_energy` (Enzyme) and `infer!` (Zygote,
Enzyme, Mooncake) in `Mycelium`; the free energy after `infer!` of a Kalman chain (Enzyme, Mooncake) and the regime
statistics (Zygote, Enzyme, Mooncake) in `Lenticulum`.

<!-- generated: derivatives -->
| factor | ForwardDiff | Zygote | Enzyme | Mooncake | file |
|---|---|---|---|---|---|
| `GaussianFactor` | passes: energy, message, free energy | passes: energy, message, free energy | fails: message, free energy; passes: energy | passes: energy, message, free energy | `lib/Lenticulum.jl/test/ad_matrix.jl` |
| `GaussianPrior` | passes: energy, message, free energy | passes: energy, message, free energy | fails: free energy; passes: energy, message | passes: energy, message, free energy | `lib/Lenticulum.jl/test/ad_matrix.jl` |
| `HardConstraintFactor` | not run: energy; passes: message, free energy | not run: energy; passes: message, free energy | fails: message, free energy; not run: energy | fails: message, free energy; not run: energy | `lib/Lenticulum.jl/test/ad_matrix.jl` |
| `LikelihoodFactor` | passes: energy, message, free energy | fails: message; passes: energy, free energy | fails: message, free energy; passes: energy | fails: message; passes: energy, free energy | `lib/Lenticulum.jl/test/ad_matrix.jl` |
| `LinearConstraintFactor` | passes: energy, message, free energy | passes: energy, message, free energy | fails: energy, message, free energy | fails: message; passes: energy, free energy | `lib/Lenticulum.jl/test/ad_matrix.jl` |
| `NonlinearFactor` | passes: energy, message, free energy | fails: message, free energy; passes: energy | fails: message, free energy; passes: energy | fails: message, free energy; passes: energy | `lib/Lenticulum.jl/test/ad_matrix.jl` |
| `RegimeFactor` | not run: energy; passes: message, free energy | fails: message; not run: energy; passes: free energy | fails: message, free energy; not run: energy | not run: energy; passes: message, free energy | `lib/Lenticulum.jl/test/ad_matrix.jl` |
| `ScaleShiftFactor` | not run: energy; passes: message, free energy | not run: energy; passes: message, free energy | fails: free energy; not run: energy, message | fails: message, free energy; not run: energy | `lib/Lenticulum.jl/test/ad_matrix.jl` |
| `SplitFactor` | not run: energy; passes: message, free energy | fails: message, free energy; not run: energy | fails: message, free energy; not run: energy | fails: message, free energy; not run: energy | `lib/Lenticulum.jl/test/ad_matrix.jl` |
| `SwitchingConstraintFactor` | passes: energy, message, free energy | passes: energy, message, free energy | fails: energy, message, free energy | passes: energy, message, free energy | `lib/Lenticulum.jl/test/ad_matrix.jl` |
| `ClusterFactor` | passes: message, free energy | fails: message; passes: free energy | fails: message, free energy | passes: message, free energy | `lib/Mycelium.jl/test/ad_matrix.jl` |
| `DataFactor` | not run: free energy; passes: message | not run: free energy; passes: message | not run: free energy; passes: message | not run: free energy; passes: message | `lib/Mycelium.jl/test/ad_matrix.jl` |
| `ExposedFactor` | passes: message, free energy | passes: message, free energy | passes but changes captured data: message, free energy | passes: message, free energy | `lib/Mycelium.jl/test/ad_matrix.jl` |
| `LossFactor` | not run: message; passes: free energy | not run: message; passes: free energy | not run: message; passes: free energy | not run: message; passes: free energy | `lib/Mycelium.jl/test/ad_matrix.jl` |
| `OptimiserFactor` | not run: free energy; passes: message | not run: free energy; passes: message | not run: free energy; passes: message | not run: free energy; passes: message | `lib/Mycelium.jl/test/ad_matrix.jl` |
| `OverlayFactor` | passes: message, free energy | fails: message, free energy | fails: message, free energy | passes: message, free energy | `lib/Mycelium.jl/test/ad_matrix.jl` |
| `PriorFactor` | passes: message, free energy | passes: message, free energy | passes: message, free energy | passes: message, free energy | `lib/Mycelium.jl/test/ad_matrix.jl` |
| `RelayFactor` | passes: message, free energy | fails: free energy; passes: message | passes: message, free energy | passes: message, free energy | `lib/Mycelium.jl/test/ad_matrix.jl` |
| `TableFactor` | not run: free energy; passes: message | not run: free energy; passes: message | not run: free energy; passes: message | not run: free energy; passes: message | `lib/Mycelium.jl/test/ad_matrix.jl` |
<!-- end generated -->

## Platforms

| platform | status | CI job | reviewer |
|---|---|---|---|
| Linux x86_64 (`ubuntu-latest`) | supported [ci] | `CI.yml` test, `Slow.yml` | |
| macOS, Windows | untested | none (Q65) | |
| Linux aarch64 | untested | none | |
| CUDA GPU | experimental, by hand | none; `gpu/check.sh` on the maintainer's computer (Q67) | |
| other GPUs | untested | none | |
| Reactant, CPU backend (`VariationalDiffusion`) | experimental [reactant] | `Weekly.yml` reactant | |

## Julia versions

`[compat]` says `julia = "1.12"`, so Pkg refuses anything older. `1` is the newest release when the job runs.

| package | `1` on pull requests | 1.12, weekly | note |
|---|---|---|---|
| `ImplicitSolvers` | tested | tested | |
| `LenticulumCore` | tested | tested | |
| `Mycelium` | tested | tested | no device tests on 1.12 |
| `MyceliumLearning` | tested | tested | no device tests on 1.12 |
| `Lenticulum` | tested | **no green run** | the last 1.12 run (2026-12-29, run 52497227829) failed two tests of `grouped_schedule.jl`; `699884b` changed the test afterwards and says it was checked by hand |
| `VariationalDiffusion` | tested | tested | |
| `AlgebraicFactors` | when code changes | untested | |
| `AdversarialFactors` | when code changes | untested | |
| `ImplicitLayers` | when it or a dependency changes | untested | |

The slow tier of `Lenticulum` runs on `1` only, and so do [f32] and [f32b].

## What happens outside the supported set

**A wrong answer with no error or warning.** These block a promise in the area they touch.

| case | where |
|---|---|
| draws too narrow where a strong separator outweighs the relations: since F61 (2027-01-02) refused, or with fewer than 30 draws a warning that nothing was decided | limits `@test_broken` [f60] |
| weak evidence on an orbit whose generator is not given | the test asserts the wrong answer; that no warning comes is only in its name, no log is checked [f50] |
| a weakly coupled pair of circles: the variance is off (Float64) | `@test_broken` [lp124] |
| Float32 extended Gaussian with variances $10^6$ apart: a direction is taken for hard, the free energy is wrong | Q71; `@test_broken` [split]. Since LP-130 the sweep warns and is not called exact; `scalar_free_energy` says nothing |
| mixtures collapsed to moments, and loopy variances: approximate. Only the report says so (`exact_marginals`) | [exact] [report] |
| nearly noiseless trees: a report that says exact rests on an estimate of the rounding. Of random trees with exact relations 19 of 3,079 are wrong and called exact | LP-130; `@test_broken` [lp130] |
| `tree_schedule` in Float32: the log evidence off by 0.62 beside a report of exact marginals, which is no claim about the evidence | measured, no test: [[Compositional Benchmark]] |
| `smooth_chain` in Float32: wrong in 124 of 180 runs, 84 of them without a warning | measured, no test: [[Compositional Benchmark]] |
| loopy belief propagation on binary grids: converged, and probabilities off by up to 1 | measured: [[Compositional Benchmark]] |
| `implicit_pullback` near a fold, on a curved relation solved to the default tolerance, or without an AD backend when badly conditioned: a wrong gradient | Q70 (open); `@test_broken` [q68] |
| the implicit graph adjoint at a fold or an unstable fixed point: a number; with `:gmres` and a flat loss a zero gradient where there is no derivative | `@test_broken` [q68g] |
| `energy_level`: a mode that neither points nor reference reach | L14; `@test_broken` [elevel] |
| energy discrepancy: no slope in the weight of modes that lie apart | L13; `@test_broken` [ediscr] |
| ForwardDiff through a zero-step warm start of a root solver gives tangent 0 | `@test_broken` [roots] |
| Enzyme changes the caller's captured messages for `ExposedFactor` | LP-090 (upstream) |
| the matrix-free pullback with `allow_unstable` does not detect a fold | `@test_broken` [l35] |
| `AndersonSchedule` keeps an out-of-date message to a mean-field node (no wrong answer found) | I57 |

**Refused, with a test.** `tree_schedule` on a loopy graph [mrun]; an exact relation on a `MeanField()` node
[hplates]; `grouped_schedule` of a `ResidualSchedule` [grouped]; Zygote through plate, hybrid or grouped replay, and
Zygote in `sample_gradient` through inference [lp114ml]; BigFloat without `GenericLinearAlgebra` [bigfloat];
`implicit_pullback` at a singular or unstable root [sing] [l35]; incremental Gibbs under a flooding schedule [gsamp].

**Refused although correct.** `implicit_pullback` with `generators` at a regular root in Float32 with very unequal precisions (a spread of the precisions alone is accepted without them, Q69).
A determined row that `RowQR` cannot tell apart (`@test_broken` [rowqr]).

**Warns.** A skipped expectation-propagation update [mix]; the Laplace covariance of a non-conservative field [sing].

**Fails without a promise of how.** The "fails" cells of the backend table. Zygote 0.7.24 or newer with SciMLBase's
extension throws a `MethodError` in gradients through `solve` (only the test environment of `ImplicitLayers` bounds
Zygote; a user's environment is not protected).

**Not run.** Every "untested" cell above: nothing is known about what happens there.

Production items that are still open: installed-package tests (Q65), implicit gradient
validation (Q68).

## Public symbols

[[Supported Release Symbols]] lists them per package. 48 names have no docstring: 22 in `Mycelium`, 11 in
`ImplicitLayers`, 8 in `LenticulumCore`, 6 in `AdversarialFactors`, 1 in `VariationalDiffusion`; `ImplicitSolvers` has
no module docstring. `Mycelium` makes 226 names public and `LenticulumCore` 137. A release cannot promise all of them.

## Compatibility bounds

**Missing.** No package bounds its sibling packages `LenticulumCore`, `Mycelium`, `MyceliumLearning` (only
`ImplicitSolvers = "0.2"` is there). The Aqua tests ignore exactly these, "their compat entries come with
registration". The README says the packages are registered; unless the registry adds bounds (not read here), any
version of one can be installed with any version of another. All other dependencies and weak dependencies have a bound.

**Not backed by a run.**

| bound | what is not tested |
|---|---|
| `ForwardDiff = "0.10, 1"`, `SciMLBase = "2, 3"`, `OrdinaryDiffEqCore = "3, 4"`, `OrdinaryDiffEqSDIRK = "1, 2"`, `CUDA = "5, 6"` | no job asks for the older major version |
| every lower bound (`Mooncake = "0.5.60"`, `Reactant = "0.2.289"`, `SciMLSensitivity = "7.106"`, `HomotopyContinuation = "2.22.4"`, …) | no job resolves to the lowest versions |

**Unexplained.** The exact floors above have no reason in the files. `julia = "1.12"` is explained (`Weekly.yml`).

## Versions, deprecations, changelog (proposed)

Now: `Lenticulum` is `20261229.0.0-proto`, `ImplicitSolvers` `0.2.0`, the others `0.0.x-dev`. A date as a major
version tells Pkg that every release breaks every other one.

1. Semantic versioning per package, as Julia reads it: before 1.0 a change of the minor number is breaking, a change of
   the patch number is not (from 0.1 on: for `0.0.x` every patch number is breaking, `0.0.3` does not admit 0.0.4). `Lenticulum` goes back to `0.y.z` if the registry permits it (not checked: a number below a
   registered one may need a new registry entry). Dates stay as names of git tags.
2. The promise covers supported cells only. Names outside them may change in a minor release.
3. A supported name is removed only after one minor release in which it works and calls `Base.depwarn`.
4. A change of a number that a user can rely on (a supported cell) is a fix or is breaking, and the changelog says which.
5. `CHANGELOG.md` at the root, one section per release, the entries named by package. It is started.

## Decisions for Daniel

| | question | recommendation |
|---|---|---|
| 1 | Is the scope "linear Gaussian and enumerable categorical trees on Linux CPU"? | Yes. Everything learned stays experimental. |
| 2 | Float32 in the first promise? | Yes, only for the four factor rows with [f32]. |
| 3 | Julia 1.12 and 1? | Yes, after a green 1.12 run of `Lenticulum`. |
| 4 | Sibling bounds and a version scheme | `0.y` for all, bound siblings, before the next registration. |
| 5 | Which names are public API? | Only those the supported cells need; document them; say the rest may change. |
| 6 | Reviewers for the supported paths | Yours to assign; the column is empty. |
| 7 | Run `tools/support_matrix.py` in CI? | Yes, in the `tooling` job of `CI.yml`. |

## Evidence

- [oracle] `lib/Lenticulum.jl/test/gaussian_oracle.jl`
- [f32] `lib/Lenticulum.jl/test/p30_element_type.jl`
- [f32b] `lib/Lenticulum.jl/test/p31_element_type.jl`
- [elt] `lib/Lenticulum.jl/test/eltypes.jl`
- [dev] `lib/Lenticulum.jl/test/device_arrays.jl`
- [devg] `lib/Lenticulum.jl/test/device_graphs.jl`
- [input] `lib/Lenticulum.jl/test/input_data.jl`
- [hard] `lib/Lenticulum.jl/test/hard_constraint.jl`
- [hardF] `lib/Lenticulum.jl/test/hard_free_energy.jl`
- [hplates] `lib/Lenticulum.jl/test/hard_plates.jl`
- [glue] `lib/Lenticulum.jl/test/glue.jl`
- [split] `lib/Lenticulum.jl/test/split.jl`
- [lp130] `lib/Lenticulum.jl/test/lp130.jl`
- [scale] `lib/Lenticulum.jl/test/scale_shift.jl`
- [ng] `lib/Lenticulum.jl/test/normal_gamma.jl`
- [table] `lib/Mycelium.jl/test/cluster.jl`
- [cluster] `lib/Lenticulum.jl/test/cluster.jl`
- [mel] `lib/Mycelium.jl/test/element_type.jl`
- [relay] `lib/Mycelium.jl/test/lp019.jl`
- [switch] `lib/Lenticulum.jl/test/switching_constraint.jl`
- [regime] `lib/Lenticulum.jl/test/regime.jl`
- [regplate] `lib/Lenticulum.jl/test/regime_plate.jl`
- [nl] `lib/Lenticulum.jl/test/p28_no_input.jl`
- [lik] `lib/Lenticulum.jl/test/lp018.jl`
- [conf] `lib/Mycelium.jl/test/conformance.jl`
- [overlay] `lib/Lenticulum.jl/test/overlay.jl`
- [exposed] `lib/Mycelium.jl/test/p36_exposure.jl`
- [game] `lib/LenticulumCore.jl/test/statistical_game.jl`
- [st] `lib/MyceliumLearning.jl/test/gradient_couplings.jl`
- [alg] `lib/AlgebraicFactors.jl/test/runtests.jl`
- [aelt] `lib/AlgebraicFactors.jl/test/eltypes.jl`
- [adev] `lib/AlgebraicFactors.jl/test/device_arrays.jl`
- [adv] `lib/AdversarialFactors.jl/test/runtests.jl`
- [advl] `lib/AdversarialFactors.jl/test/lp114.jl`
- [layers] `lib/ImplicitLayers.jl/test/conformance.jl`
- [ldev] `lib/ImplicitLayers.jl/test/device_arrays.jl`
- [lpar] `lib/ImplicitLayers.jl/test/parameter_ad.jl`
- [vd] `lib/VariationalDiffusion.jl/test/runtests.jl`
- [vdev] `lib/VariationalDiffusion.jl/test/device_arrays.jl`
- [q54] `lib/VariationalDiffusion.jl/test/q54_float32.jl`
- [q58] `lib/VariationalDiffusion.jl/test/q58_precise_evidence.jl`
- [exact] `lib/Lenticulum.jl/test/exact_report.jl`
- [report] `lib/Mycelium.jl/test/report_checks.jl`
- [mrun] `lib/Mycelium.jl/test/runtests.jl`
- [plates] `lib/Lenticulum.jl/test/plates.jl`
- [coupled] `lib/Lenticulum.jl/test/coupled_spec.jl`
- [p9] `lib/Lenticulum.jl/test/p9_relative_tol.jl`
- [spanning] `lib/Lenticulum.jl/test/i3_spanning_trees.jl`
- [mix] `lib/Lenticulum.jl/test/mixture_rules.jl`
- [queue] `lib/Lenticulum.jl/test/residual_queue.jl`
- [anderson] `lib/Mycelium.jl/test/anderson.jl`
- [mplates] `lib/Mycelium.jl/test/plates.jl`
- [pflood] `lib/Mycelium.jl/test/parallel_flooding.jl`
- [grouped] `lib/Lenticulum.jl/test/grouped_schedule.jl`
- [chain] `lib/Lenticulum.jl/test/chain_schedule.jl`
- [kalman] `lib/Lenticulum.jl/test/kalman_smoother.jl`
- [traj] `lib/Lenticulum.jl/test/trajectory.jl`
- [gibbs] `lib/Lenticulum.jl/test/gibbs_incremental.jl`
- [gsamp] `lib/Mycelium.jl/test/sampling.jl`
- [em] `lib/Lenticulum.jl/test/em.jl`
- [zkeys] `lib/Lenticulum.jl/test/zygote_keys.jl`
- [semantics] `lib/MyceliumLearning.jl/test/gradient_semantics.jl`
- [adjoint] `lib/MyceliumLearning.jl/test/graph_adjoint.jl`
- [l35] `lib/VariationalDiffusion.jl/test/l35_unstable_pullback.jl`
- [l36] `lib/VariationalDiffusion.jl/test/l36_derivative_policies.jl`
- [q68] `lib/VariationalDiffusion.jl/test/q68_implicit_gradients.jl`
- [q68g] `lib/MyceliumLearning.jl/test/q68_implicit_gradients.jl`
- [sing] `lib/VariationalDiffusion.jl/test/review_singular.jl`
- [lp114ml] `lib/MyceliumLearning.jl/test/lp114.jl`
- [ci] `.github/workflows/CI.yml`
- [reactant] `lib/VariationalDiffusion.jl/test/reactant/runtests.jl`
- [f60] `lib/VariationalDiffusion.jl/test/f60_likelihood.jl`
- [f50] `lib/VariationalDiffusion.jl/test/f50_weak_evidence.jl`
- [lp124] `lib/VariationalDiffusion.jl/test/lp124_review.jl`
- [elevel] `lib/MyceliumLearning.jl/test/energy_level.jl`
- [ediscr] `lib/MyceliumLearning.jl/test/energy_discrepancy.jl`
- [roots] `lib/ImplicitSolvers.jl/test/roots.jl`
- [bigfloat] `lib/Lenticulum.jl/test/lp094.jl`
- [rowqr] `lib/LenticulumCore.jl/test/row_qr.jl`
