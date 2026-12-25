#implementation

> Closed-form M-steps from cluster beliefs: `em_step` collects each clustered factor's moment
> statistics from the exact beliefs and asks the factor for its maximiser (`m_step`); `fit_em`
> alternates inference and M-steps, optionally SQUAREM-accelerated. With every learned factor in a
> cluster node this is EM, and it reproduces hand-written EM step for step.

> Sources: Varadhan & Roland, *Simple and Globally Convergent Methods for Accelerating the Convergence of Any EM Algorithm*, Scand. J. Statist. 35(2), 2008 (SQUAREM, scheme S3); Delyon, Lavielle & Moulines, *Convergence of a Stochastic Approximation Version of the EM Algorithm*, Ann. Statist. 27(1), 1999 (stochastic EM); Cappé & Moulines, *On-Line Expectation–Maximization Algorithm for Latent Data Models*, J. R. Stat. Soc. B 71(3), 2009 (its recursion). code: `em.jl`; Lenticulum `src/m_steps.jl` (the constraint factors' `m_step`); tests: Lenticulum `test/em.jl`, `test/plate_weights.jl`
>
> Bibliography: [[Bibliography#^varadhan2008squarem|Varadhan & Roland 2008]] · [[Bibliography#^delyon1999saem|Delyon et al. 1999]] · [[Bibliography#^cappe2009online|Cappé & Moulines 2009]]

## 1. What an M-step needs

At a fixed belief $b$ the free energy is $F(b, \theta) = \sum_f \mathbb E_b[-\log f(\theta_f)] - H(b)$, and its
parameter-dependent part separates over parameter keys. For a factor stated by a `cluster_form`
(a residual $r = \sum_c A_c x_c - C_{:,k}$, noise $Q$, weight $w_k$), $\mathbb E_b[-\log f]$ depends on $b$ only
through the moments of its continuous channels $x$ (stacked) per outcome $k$:

$$
n_k = \sum_a q_a [k(a) = k], \qquad m_k = \sum_a q_a\, \mathbb E[x \mid a]\, [k(a) = k], \qquad S_k = \sum_a q_a\, \mathbb E[x x^\top \mid a]\, [k(a) = k].
$$

`MomentStats` holds them. `_moment_stats` reads them from a `FrozenClusterBelief`: the means
per assignment, the covariance of the assignment's precision class (points have none), and the
weights $q_a$. `em_step` sums them over the tied nodes and the plate's replicas of a parameter key,
then calls `m_step(factor, stats, ps, frozen)`, the factor's minimiser of $\mathbb E_b[-\log f]$, with the
key's frozen paths (a cluster node's paths with the factor's key stripped). A factor without a
method keeps its parameters. A node outside a cluster takes part when its `factor_belief` is a
`FrozenClusterBelief` (Lenticulum's `RegimeFactor`, a one-factor cluster).

With exact beliefs (every learned factor in a cluster node, inference converged) one `em_step` is
one step of EM: the free energy is $-\log p$ of the data, and it does not increase.

## 2. `fit_em` and acceleration

`fit_em(g, ps, st; schedule)` alternates `sweeps` sweeps (the E-step), the free energy and
`em_step`, until $F$ falls by less than `tol`. It ends with an E-step at the returned parameters, so
the store and `Fs[end]` belong to them.

**EM is slow when a latent variable is almost determined by the parameters.** A switch with
noise $10^{-3}$ feeding a sum of noise 0.09 pins its $u$ to the current offset $b_k$, and each M-step moves
$b$ by little. Measured in a scratch run (one data set, 60 points, two switches, the
`test/em.jl` model):

| switch noise | plain EM | SQUAREM |
|---|---|---|
| $10^{-3}$ | 2306 steps to $\Delta F < 10^{-9}$, contraction 0.990 per step, 18.3 s | 86 cycles, 2.3 s, the same $F$ (70.534082) |
| 0.05 | 57 steps, contraction 0.650, 0.5 s | 7 cycles |

`accelerate = true` runs SQUAREM's S3 cycle on the learnable subtrees (θ₁ = M(θ₀), θ₂ = M(θ₁),
θ′ = θ₀ − 2αr + α²v with α = −‖r‖/‖v‖ ≤ −1, one stabilising step from θ′), falling back to θ₂ when the cycle
raises $F$. `test/em.jl` checks that it reaches plain EM's fixed point in under 200 cycles where plain
EM takes over 1000.

## Stochastic EM on minibatches (L20)

On a batch whose plate has the weight $N/B$ (`plates.md` of Mycelium), `moment_statistics` gives an
unbiased estimate $\hat s$ of the dataset's statistics at the current parameters. An `em_step` on it
alone maximises for the batch, and in general the parameters keep moving with the batches. `em_step!(running, store, g, ps, st)` keeps the
average

$$\bar s_t = \bar s_{t-1} + \gamma_t(\hat s_t - \bar s_{t-1}),\qquad \gamma_t = t^{-\kappa},\quad \tfrac12<\kappa\le1,$$

in a `RunningStatistics(; decay = κ)` and maximises for $\bar s_t$: the recursion of online EM (Cappé & Moulines 2009, there with independent observations from a stream), a
stochastic approximation as in Delyon, Lavielle & Moulines (1999), whose random part is a simulation of the latent variables. $\kappa$ in that range gives
$\sum\gamma_t=\infty$ and $\sum\gamma_t^2<\infty$, the usual condition on the steps; the other conditions of either
theorem are not checked here. A step may raise the free energy, so there is no stopping rule and `fit_em` does not
use it: the caller loops over the batches, runs inference at the current parameters and takes a step.

Measured in `test/plate_weights.jl`: factor analysis with one latent and five channels, 60 points, batches
of 20 from 8 random splits, $\kappa = 0.7$. The relative distance to full EM's fixed point falls
from 0.88 to 0.071 after 96 steps and 0.014 after 1440, about as fast as $\gamma_t$; `em_step` on single batches stays
between 0.10 and 0.26. At that fixed point the statistics of the batches of one split average to
statistics whose maximiser it is.

## 3. Measured on the structure search

`examples/structure_edits.jl` with `STRUCTURE_FIT=em` (`structure_edits.md`) uses `fit_em` with
SQUAREM in place of 300 Momentum steps. One fit of the generating structure (three switches, 200
points) from a perturbed start, measured in a scratch run after compilation: 1.0 s against 7.7 s,
both reaching $F = 504.6574$. Per call: an E-step (two sweeps and $F$) 0.017 s, `em_step` 0.03 s, a
ForwardDiff gradient 0.01 s. `em_step` builds every replica's belief on its own; the gradient uses
the plate's batched beliefs.

The whole search improved less at first, 177 s against 192–200 s on the same day with the same path
and scores. Fitting was not the bottleneck there: the first fit of every new structure spent 11–22 s
compiling (each `L` is a new parameter type, and the message loop was specialised on it), and the
over-parameterised `L = 4` candidates needed 130–170 SQUAREM cycles to $\Delta F < 10^{-6}$ (30–50 s; their $F$,
504.879, is lower than the gradient fit's). Per-fit timings from an instrumented scratch copy.
The message loop no longer specialises on the parameter tree (`passing.md`, "Compilation per
structure"), and the example stops EM at $\Delta F < 10^{-4}$ (BIC to $10^{-3}$): the search takes **58.0 s**
with EM against 163.8 s with gradient steps, the same path and scores.

**`examples/structure_clusters.jl`** (`structure_clusters.md`): the per-factor M-step built on
`moment_statistics` crawled (the same small-noise switches; 1 143 s, a worse structure), and a
collapsed M-step, the $u$'s integrated out given the assignment, takes the search to 181 s against
1 121 s with gradient steps, on another path into a worse local optimum of the generating
structure. `fit_em(...; mstep)` takes such a caller-supplied M-step. Where the offsets are unconstrained the library has it: `collapsed_em_step` ([[collapsed_em]], S3).

**Batched statistics (2026-11-04).** A plate row of cluster nodes whose replicas share their
structure is read from its stacked beliefs (`FrozenClusterBeliefs`, the same the batched free
energy uses): per factor and outcome, $n_k$, $m_k$ and $S_k$ are a few matrix products over all
replicas' assignments, instead of a belief per replica and a loop over its assignments. Rows that do
not batch (per-outcome forms, replicas of different input shape) and nodes outside plates take the
per-node path; `moment_statistics(...; batched = false)` forces it, and `test/em.jl` checks that both
give the same statistics to $10^{-12}$. On the graph of §3, `em_step` fell from 0.03 s to 0.003 s and a warm
fit from 1.0 s to 0.4 s (7.1 s for 300 gradient steps; a scratch timing); the `structure_edits`
search with EM from 58.0 s to 34.9 s, the same path and scores.

## 4. What it does not do

- **Factors outside clusters**, except one-factor clusters, have no statistics: a learned factor
  on approximate (loopy) beliefs is not fitted by EM here.
- **Only closed forms.** Factors without `m_step` keep their parameters; mixing M-steps with
  gradient steps for the others is the caller's (generalised EM).
- **Compilation per structure** dominates a structure search's first fits; that is a property of
  the typed inference code, not of EM (LP-023's "typed execution plans").

## 5. Difficulties

1. **The first test compared one step too many.** `fit_em` runs an M-step after every E-step, so
   `iters = steps + 1` performed `steps + 1` M-steps, and the graph looked a step ahead of the hand
   EM. With the count fixed the iterates agree to $10^{-10}$.
2. **Plain EM did not converge in the switch test** (500 steps, $F$ still falling by 0.002): the
   tiny switch noise, §2. Hence SQUAREM.
3. **The first accelerated fit took 12 s.** The extrapolation rebuilt the parameters from a flat
   vector as views (`ReshapedArray`), a new parameter type that recompiled inference; they are
   materialised as plain arrays then (1.6 s for the first fit, 1.0 s after); since Q37 there is no
   flat vector, and the extrapolation broadcasts on each leaf.

## 6. Review of 2026-11-05 (Mistral via `vibe`)

A read-only review of `em.jl` and `src/m_steps.jl` checked the statistics, the batched layout and the
M-step's minimiser numerically and found them correct. It reported three silent errors, all
confirmed and fixed:

1. Batched statistics with an observed discrete input that differs between replicas (the
   batching shape, `cluster.md` "Review of 2026-11-05"); tested.
2. `fit_em` read any rise of $F$ as convergence (`Fs[end-1] - F < tol`). It now needs $|\Delta F| <$ `tol`;
   with exact beliefs $F$ does not rise, with approximate ones a rise is not convergence.
3. Tied factors that differ in fixed structure (a different `output_coeff`) pooled their
   statistics under the first factor's. `m_step_signature(factor)` names that structure, and
   `em_step` refuses to pool unequal signatures; tested (`test/em.jl`).

Codex was tried first. Every model, the configured default included, was refused with "not
supported when using Codex with a ChatGPT account".

## Detecting an `m_step` with the call site's arguments (GH-22, 2026-11-17)

`_has_m_step(f)` asked `which(m_step, Tuple{typeof(f), MomentStats, Any, Any})`, so a method
specialised on the parameter type (`ps::NamedTuple`, say) was invisible — `which` with `Any` for
those arguments finds only the fallback — and the factor was silently skipped instead of having
its M-step used. Detection now queries with the concrete parameter tree and freeze list of the call
(`_has_m_step(f, ps, frozen)`), which is what `m_step` itself will dispatch on. Tests:
MyceliumLearning `test/m_step_detection.jl` — a typed-parameter extension is detected for its own
parameter type and not for another, the plain fallback is not.

## Element type

P32 makes `MomentStats{T}` store masses, means and second moments in `T`.
`MomentStats(channels, dims, K)` retains its Float64 default; the explicit
`MomentStats{T}(channels, dims, K)` constructor chooses storage. Collectors select the
floating promotion of belief means and weights, including empty moment buffers and covariances.
No data or parameters are narrowed. `_add!(a, b)` mutates and returns `a` when it can
represent the promoted type; otherwise it returns a promoted copy. Callers must retain the
return value, as `_push_stats!` now does. Existing `::MomentStats` M-step methods accept all
parameterisations.

The free-energy history starts with the first energy's type and widens by promotion if
necessary. SQUAREM's bound uses `one(nv)` instead of a Float64 constant.
`test/element_type.jl` checks collected Float32 statistics and mixed pooling against an
exactly representable Float64 reference; Lenticulum's `test/p31_element_type.jl` checks a real
Float32 EM update and history against a weighted-regression oracle.
The shared stacked cluster beliefs remain Float64; Float32 uses per-replica collection.
These changes do not extend the supported differentiation or device paths of EM.

A limit recorded here before, that SQUAREM's flat vector widened to Float64 when a learnable cluster
also held a fixed factor with empty parameters, is gone with the flat vector (Q37);
`test/element_type.jl`'s P33 testsets check the Float32 parameters and history.

## Device arrays (Q7)

MomentStats holds abstract arrays for outcome masses, mean sums and second-moment sums. Adapt
moves all three and retains the channel order and dimensions. Device M-step fixtures construct
these statistics directly and check the parameter updates in Lenticulum.

The statistics are accumulated on the host. `_moment_stats` copies a frozen cluster belief on a
device (`FrozenClusterBelief`, `FrozenClusterBeliefs`) to the host first, one transfer per array;
its loops index the belief per assignment and per class, which on a device was scalar indexing
(LP-113, ML-H10). The M-step then returns parameters on the device of `ps`. Lenticulum's
`test/lp113.jl` runs `moment_statistics` (batched and per replica) and `em_step` on a JLArrays
cluster plate against the host run; CUDA is not tested.

## The problem/cache form of EM (Q11c, C9)

`EMProblem(g, ps, st)` is the problem, `EM(schedule; sweeps = 2, accelerate = false, mstep =
em_step)` the algorithm, and `fit_em(g, ps, st; kw...)` the wrapper
`solve(EMProblem(g, ps, st), EM(...); iters, tol, store)`. `init` holds the store (the caller's
when `store` is given — a warm start), `iters`, `tol`, the current parameters, the learnable keys
computed once (`lkeys`, not per call), and the energy history. The acceleration's trees
(`θ0`, `r`, `v`) stay locals of each step, as in `fit_em`: buffers sized at `init` would be wrong
after a `reinit!` with parameters of another size or type (the session's review of Q11c). The history is the same growing vector
`fit_em` always used — it starts at `Union{}[]` and widens by promotion in `_push_energy!`, so
the returned `Fs` keeps its type (pre-typing it at `init` would change that type under duals and
break the bitwise rule); parameters stay immutable named trees, so an M-step still allocates its
new parameters by design.

`step!(cache)` is one iteration of `fit_em`'s loop body — E-step (the free energy pushed onto the
history), the `|ΔF| < tol` check (a rise is not convergence), then the M-step or the SQUAREM
cycle — plus `fit_em`'s post-loop E-step exactly when the iteration budget is exhausted
unconverged, so `step!` k times on a cache with `iters = k` equals `fit_em(...; iters = k)` for
every k, `iters = 0` included, and `solve!(init(...))` equals `fit_em(...)` bitwise. `solve!`
loops `step!` until convergence or the budget and returns `(ps, Fs, store)`.
`reinit!(cache; ps, st, reset = true)` resets the loop state always and the store's messages
only when `reset` is true (pins kept), mirroring `fit_em`'s warm `store`. Tests: Lenticulum
`test/solver_caches.jl` (bitwise against `fit_em` on `em.jl`'s fixtures, with and without
`accelerate`, `step!` k times against `iters = k`, a custom `mstep`, `iters = 0`, a graph with no
learnable factor).

**After Codex's review of Q11c (2026-11-27).** `reinit!` with new parameters recomputes the learnable
keys (a tree without one of the old keys made the SQUAREM flattening throw); `reset = true` also drops
an `AndersonSchedule`'s memory for the store; the cache takes any store type, as `fit_em` did (a
store of another type needs `sweep!` and `scalar_free_energy`, and `reset!` for `reset = true`). A
`step!` that throws leaves the cache in the iteration it was in: `reinit!` it before solving again
(the old `fit_em` had no state to leave). Tests: `test/em_cache.jl`, against the loop of before Q11c
frozen in `test/support/fit_em_reference.jl`.

## LP-113 fixes (Q30b)

- **Trait-frozen factors in EM (`ML-H3`).** `moment_statistics` and `_learnable_keys` checked
  `islearnable` and `freeze === :all` on nodes, but did not check `LenticulumCore.isfrozen`, so a
  factor with `isfrozen(f) == true` and `freeze = ()` still had its parameters updated (and flattened
  by SQUAREM). Both `moment_statistics` (batched and unbatched, standalone and clustered) and
  `_learnable_keys` now skip `isfrozen` factors. Test: `LP-113 ML-H3` in `test/lp113.jl`.
- **SQUAREM extrapolation guards and device arrays (`ML-H4`).** At the extrapolated point `pext`,
  `_em_estep` was guarded by `_try_estep` while `alg.mstep` was unguarded, so a domain failure in
  the M-step aborted `fit_em`. `_try_mstep` now catches `DomainError`, `PosDefException` and
  `SingularException` at `pext` and falls back to the plain EM step `p2` (plain EM steps and all
  other exceptions still propagate). In addition, `_dense(::AbstractArray)` called `Array(x)`,
  moving device arrays to the host; it now calls `copy(x)` so views from `_unflatten` materialise
  on the input array's own backend (`Array` on host, `JLArray`/`CuArray` on device); Q37 removed
  `_dense` with the flat vector. Test: `LP-113 ML-H4` in `test/lp113.jl`.
- **A key tied to a frozen factor (review of Q30b, Codex).** Tied nodes share one parameter
  subtree, so a key that any frozen factor uses is pinned for all of them (`_frozen_keys`), also when
  a learnable factor shares it. Test: `LP-113 ML-H3: a key shared with a frozen factor is pinned`.

## SQUAREM leaf by leaf, and the store after a rejection (Q37)

The review of Q30b (Codex, its probes in `../Lenticulum.jl-Review-2026-12-06/q30/review-q30b/`) left
three limits, all from SQUAREM's flat vector or its fallback:

- The flattening promoted the learned subtrees to one element type, so a Float32 leaf next to a
  Float64 leaf came back Float64, the leaf of a frozen factor inside a mixed cluster too (`-0.0`
  became `0.0`).
- Concatenating a host leaf and a device leaf scalar-indexed; plain EM worked.
- After a rejected extrapolation (the M-step throws, or `Fnew > F`) the store held the messages of
  the rejected point, and the next E-step started from them: with too few `sweeps` to converge, the
  next M-step saw the rejected point's cavities (one sweep on two unary factors: cavity mean 1.0
  where plain EM has -0.5).

Now the extrapolation works on the trees: `r = θ₁ − θ₀` and `v = (θ₂ − θ₁) − r` are broadcast leaf
by leaf, `‖r‖` and `‖v‖` are combined from the leaves' norms with `hypot`, each leaf's norm scaled by
its largest entry and reduced on its own device, and each leaf is extrapolated by broadcasting with
α converted to its own element type (a Float64 α would widen a Float32 leaf). A leaf with `r` and
`v` both zero, which neither M-step changed, is returned as it was. The scaling and the form of `v`
came from the review (below): plain sums of squares underflowed at 1e-30 and overflowed at 1e20 in
Float32, where `LinearAlgebra.norm` of the flat vector did not, and `2θ₁` overflowed for a leaf at
`floatmax`. Lenticulum's `test/solver_caches.jl` still finds the accelerated EM bitwise equal to the
frozen loop of before Q11c on its mixture-of-regressions fixture; in general the last bits may
differ.

Before the extrapolated E-step, the store's messages are copied (`_em_snapshot`: the vectors of
beliefs, iteration tags and blocks of both directions, not the beliefs, which sweeps replace and
never change in place); when the cycle falls back to θ₂ they are put back, and so is an
`AndersonSchedule`'s memory for the store (its history vectors copied; their entries are replaced,
never changed). The next E-step then starts where plain EM's would, with the same Anderson history. The copy costs two pointer vectors per cycle, against the
E-step a rerun would cost. Only a `MessageStore` is restored; another store type (the caller's own)
keeps the rejected point's messages as before.

Tests: `LP-113 Q37` in `test/lp113.jl` (the three cases, each failing before; the norms, the leaf at
`floatmax` and the Anderson memory, each failing on the first version of this change).

What it does not do (review of Q37, Codex, both reproduced and left):
- A leaf that is an array view (a `SubArray`) comes back from the extrapolation as a plain array, as
  it did through `_dense` before; the extrapolated point is a new array, so it cannot stay a view of
  the caller's parent.
- A store other than `MessageStore` (a wrapper with its own `sweep!`) is not restored after a
  rejection: its messages are those of the rejected point, as before Q37. A store type that wants it
  adds methods of `_em_snapshot` and `_em_restore!`; only Anderson's memory is restored among the
  schedules' states.

Each E-step threads the current factor state through its sweeps and energy evaluation. The M-step reads that state. SQUAREM evaluates its trial with a separate copy and restores the accepted state on rejection. Read the final state from `cache.st`.

EM requires at least one sweep per E-step and a nonnegative iteration budget.
