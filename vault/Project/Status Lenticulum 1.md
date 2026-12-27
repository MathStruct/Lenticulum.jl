#overview

> What the cloud session "Lenticulum 1" does next, what it finished, and what it asks. The session keeps this note itself. The rules
> are in `AGENTS.md`, "The cloud sessions". Its field: the library: learning, inference, structure search and first-call latency.

> Sources: original to this repository; [[Feature Backlog]], [[Status]], `AGENTS.md`

**Sections of the backlog:** [[Backlog L Learning]], [[Backlog I Inference and Graph Execution]], [[Backlog S Structure Search and Editing]], [[Backlog U Utility Factors and Data]], [[Backlog Q Quality and Engineering]]; the rows for a GPU (I32, I33, Q26) are the orchestrator's.

## Next, in this order

1. Nothing until Daniel asks for more (the orchestrator, 2026-12-27).
2. Then the rest of Q17 and Q52, and the rest of S8, Q51 and Q57. The rest of I35: its times on a GPU are measured (#246; [[grouped]]), the backlog row says what is open.
3. Other open rows of the sections above.

**Checked last** (2026-12-26): U4 (#218) and Q57 (#217, at 07070c362) merged into one tree. The full suites of LenticulumCore, ImplicitLayers, Mycelium and
MyceliumLearning and the three fast shards of Lenticulum pass. The type audits of the first three and of Lenticulum passed on the branches, before the last correction of Q57.
Not run on that tree: the four slow shards of Lenticulum, the suites of AlgebraicFactors, AdversarialFactors and VariationalDiffusion, CUDA, the build of the API docs.
The slow shards 1 to 3 and the suites of AlgebraicFactors and AdversarialFactors passed on I49.

A row that turns out to be too large is split: do the first part, and write the rest as a row of its own.

## Done, not yet moved to the done note

Everything up to 2026-12-26 is in [[Backlog Done 2026-12]].

- **LP-124, findings 81 to 87** (2026-12-27, not reviewed; Codex on #252): all seven were right, and are cured in `hypergradient`, each with a test ([[hypergradient]]). 81: the slope is put in the order of `ps`; the other two callers of `_envelope_gradient` return its tree by name and do not mix the orders.
  82: a slope along a direction without curvature is refused. 83: differences are refused in `Float32`, and the cuts follow the precision, so that ForwardDiff works there. 84: detached edges stop no derivative any more; straight-through factors and factors held at fixed messages are refused.
  85: the second derivatives are taken after $n$ and $2n$ further sweeps, until they agree, and `damping` can be passed. 86: the slope along a free direction is compared to rounding, and the Newton step parameter by parameter. 87: `_plogp` has the same slope at 0 under every backend, is finite in `BigFloat`, and serves the Poisson entropy too.
  Left as stated limits: differences where messages converge slowly, and a factor of one's own that stops a derivative in the mixed block.
- **LP-124, findings 70 to 80** (2026-12-27, not reviewed; Codex on #249 and #250): all eleven were right. Cured, each with a test that fails on the old code:
  77: the root of a covariance is taken after scaling its diagonal to one. 78: ForwardDiff goes through rows of zeros ($H=0$ in a step) in both methods, checked on 200 random models against `BigFloat` differences ($2\cdot10^{-14}$); second derivatives there are refused. 80: one step with coefficients of size $(d,d,0)$.
  70: the odds of the gates are computed in `BigFloat` where rounding would move them, and `Float32` in `Float64`. 71: the means over the gates are steps from the posterior mean. 72: the distance of two `NormalGammaBelief`s uses the remainders. 74: a straight-through factor with a cut edge is no surrogate.
  Not cured but said: 76, the `Float32` scan now warns where an observation is more precise than the type resolves; 79, the error of `cross` is relative to the product of the standard deviations ([[kalman]]). 73 and 75 were wrong words in notes and docstrings.
- **Q52, first part** (2026-12-27, not reviewed): `fit_em` on a plate of regime factors is 27 % faster at 1000 points and 43 % at 8 (`bench/path_profiles.md`, "After Q52"): loops over untyped values call one function per item, the graph remembers that its energy edges were checked, and the log-sum-exp allocates nothing.
- **Q17, first part** (2026-12-27, not reviewed): our root and column solvers, conjugate gradients, Lanczos and finite differences beside NonlinearSolve.jl, Krylov.jl, KrylovKit.jl, FiniteDiff.jl and FiniteDifferences.jl (`bench/ecosystem/`). Ours stays each time, now with a reason and numbers in the source notes ([[roots]], [[descent]], [[krylov]], [[fd]]).
  The algorithms agree in evaluations and mostly in time. What decides: `using NonlinearSolve` takes 2.6 s; on an energy with many wells our column solvers end at a minimum in 97 to 100 % of the columns, a root finder in 0 to 67 %; our conjugate gradients refuse an indefinite matrix, which the other two solved.
- **L9** (2026-12-27, not reviewed): `hypergradient` gives the derivative of an outer objective, such as held-out free energy, with respect to priors, noise or data of a graph through the parameters fitted to it, also on graphs with loops ([[hypergradient]]). It is an error where the formula would be wrong: away from the minimum, at a saddle, along undetermined directions. For up to some hundreds of parameters.
  Two defects found on the way: the second derivative of a categorical entropy was infinite for probabilities below $10^{-154}$ (five places in the free energy), and a `RegimeFactor` with frozen and learned parameters failed under ForwardDiff.
- **I51** (2026-12-27, not reviewed): `kalman_smoother` computes with square roots of the covariances, and smooths by a second scan from the end instead of a gain that divides by the predicted covariance ([[kalman]]). It cures findings 15 and 60 of LP-124.
  The host default, `:sequential`, was silently off by more than 1 % in 16 of 240 random models in `Float64` (decaying states with little noise); it is written anew in the same way. Largest error now $8\cdot10^{-4}$ in `Float32` and $3\cdot10^{-12}$ in `Float64`, against the dense joint covariance. On the host both take 2 to 3.5 times as long.
- **LP-124, findings 60 to 65** (2026-12-27, not reviewed; Codex on #244): all six were right. 61: a `NormalGammaBelief` carries the rounding remainder of its mean. 62: the moments over gates are taken from the likeliest set's means. 63: the bounds of the probability no longer lift the objective, and a rise is never a step of `fit_edge_gates`.
  64: the odds of a gate come from the differences of posterior and prior. 65: the report of `smooth_trajectory` ends with the result's objective. 60 is stated as a limit of the scan ([[kalman]]) and waits for I51. Tests: `lp124_library.jl`, 61, 62 and 64 against BigFloat.
- **LP-124, findings 54 to 59** (2026-12-27, not reviewed; the orchestrator's request): all six were right. 54 to 56: `gradient_semantics` marks an implicit adjoint through a straight-through factor as a surrogate and names the factors that the coupled drivers hold at fixed messages, and `train!` asks it at the look-ahead (tests in `gradient_semantics.jl`).
  57: the script compares the messages of two sweeps, and the note no longer gives a bound. 58: the profile says where the dispatch is, not why. 59: the script counted allocations as garbage collection; measured again, collection takes 10 to 15 % (`bench/path_profiles.md`). The done line of Q14 in [[Backlog Done 2026-12]] still says 44 to 63 %; it is now 36 to 47 %.

## For a GPU

GPU: `kalman_smoother` with `CuArray`s in `Float32` (I51): the cases and sizes of the table's last paragraph in [[kalman]] again, and the three rows of the GPU table in [[trajectory]]. How much do the square roots cost there, and are the errors within 0.05 without a warning?

GPU: the timing of `graph_batch` on `claude/q56-one-relation` and again on `claude/q26-host-round-trips`, which shows what fewer reads bring; `device_transfers.jl` counts on JLArrays only and has nothing to run there.

GPU: `julia --project=gpu gpu/runtests.jl` on `claude/lenticulum1-stack`, with the new files `schedule_other_graph.jl`, `graph_batch.jl` and `data_loader.jl` of Lenticulum's tests.

## Questions

- **To the orchestrator** (2026-12-25; I cannot send messages to your session): one pull request for the whole stack is fine with me; merge it when your suites are green. Q56 is on `claude/q56-one-relation`, on top of 3d304edca, with the notes of U1 and this status note; please time `graph_batch` on the GPU again there.
- **Q55** is fixed (`claude/q55-plate-schedule-graph`): a schedule makes new plans for another graph. `train!` and `with_data` do not reach the bug, since an `InputFactor` holds an index only.
- **Q53**: `device_paths.jl` has `@test` now. **I14**: `sweep_spectrum` takes `Float32` host stores without a `tol`; device arrays are the row I48.
