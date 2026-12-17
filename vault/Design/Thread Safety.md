#design #reference

> Tasks can share a built graph, schedule and factor values with read-only parameters and state.
> Each task owns its store, inference and EM caches, solver workspaces and random stream.
> The storage layout defines which writes Q10 can partition after adding a sweep-level barrier.

> Sources: original to this vault. code: `lib/Mycelium.jl/src/graph.jl`, `lib/Mycelium.jl/src/blocks.jl`, `lib/Mycelium.jl/src/passing.jl`, `lib/Mycelium.jl/src/plates.jl`, `lib/Lenticulum.jl/src/gaussian.jl`, `lib/ImplicitLayers.jl/src/solve.jl`, `lib/VariationalDiffusion.jl/src/reddiff.jl`, `bench/jit_latency.jl`.
>
> Theory (CT-ML wiki): —

## State inventory

Tests named by package below are that package's `test/thread_safety.jl` unless a path is
given. The guard column describes repository code. A source inspection is identified where
there is no direct parallel test.

| State | File and definition | Shared or owned | Guard or ownership | Test |
|---|---|---|---|---|
| `FactorGraph` topology, adjacency and name lookup, plate/cluster metadata and factor values | `lib/Mycelium.jl/src/graph.jl` (`FactorGraph`); `lib/Mycelium.jl/src/cluster.jl` (`ClusterFactor`) | Shared | Read only after construction. Constructors and wrappers can retain references to arrays. | Mycelium plate and Gibbs, MyceliumLearning EM, VariationalDiffusion |
| Graph `polarities` and `emit_plans` | `lib/Mycelium.jl/src/polarity_resolution.jl` (`resolve_polarity`); `lib/Mycelium.jl/src/passing.jl` (`_emit_plan`) | Shared | `polarity_lock` on all dictionary reads and writes. The outer polarity vector has a fixed layout. Entries are read only after publication. | Mycelium cold graphs |
| Graph `energy_rows` and `repeatable` | `lib/Mycelium.jl/src/free_energy.jl` (`_energy_rows`); `lib/Mycelium.jl/src/passing.jl` (`_repeatable_graph_messages`) | Shared | `polarity_lock` for each read and publication. Concurrent energy cache misses can build equivalent results outside the lock. Only the latest layout is cached. | Mycelium free energy and residual, MyceliumLearning EM |
| `_INDEX_CACHE` | `lib/Mycelium.jl/src/graph.jl` (`_INDEX_CACHE`) | Shared | `_INDEX_LOCK` covers lookup and insertion. Published index vectors are read only. | Mycelium frozen nodes and cold shape keys |
| `_RANK_MEMO` | `lib/Lenticulum.jl/src/gaussian.jl` (`_RANK_MEMO`) | Shared | `_RANK_MEMO_LOCK` covers lookup, insertion and clearing at capacity. Lookup checks live weak-reference identity and an immutable-by-use matrix snapshot. SVD runs outside the lock. | Lenticulum concurrent hits, misses and capacity clearing, `lib/Lenticulum.jl/test/i18.jl` for collected and reused weak references |
| Static schedule task lists, plate group plans and Gibbs sampler configuration | `lib/Mycelium.jl/src/schedules.jl` (`SequentialSchedule`); `lib/Mycelium.jl/src/plates.jl` (`_group_plan`); `lib/Mycelium.jl/src/sampling.jl` (`GibbsSampler`) | Shared | Lists, group indices and plans are read only during execution. | Mycelium flooding, plate, Anderson and Gibbs |
| Residual weak map, snapshot, pins copy and heap | `lib/Mycelium.jl/src/schedules.jl` (`_TaskHeap`, `_ResidualMemory`); `lib/Mycelium.jl/src/passing.jl` (`_take_residual_memory!`) | Shared map, owned entries | `WeakKeyDict` locks table operations, including cleanup of finalized keys. Only the store's task takes, changes or replaces its snapshot and heap. | Mycelium residual and MyceliumLearning EM |
| Anderson weak map, history, scales and restart count | `lib/Mycelium.jl/src/anderson.jl` (`_AndersonMemory`, `AndersonSchedule`) | Shared map, owned entries | `WeakKeyDict` locks table operations, including cleanup of finalized keys. The store's task owns its history and restart reads and resets. | Mycelium Anderson |
| `_RELATIVE_TOL` | `lib/Mycelium.jl/src/messages.jl` (`_RELATIVE_TOL`) | Shared binding | `ScopedValue` resolves the immutable tolerance tuple in the current dynamic scope. | Mycelium propagation tests and source inspection |
| `MessageStore`, pin dictionary and `EdgeMessages`, including plate block slots | `lib/Mycelium.jl/src/messages.jl` (`MessageStore`); `lib/Mycelium.jl/src/blocks.jl` (`EdgeMessages`) | Owned | One task at a time. Iterations, pins and message slots mutate during a sweep; replicas can alias block storage. | Mycelium uses independent stores |
| `InferenceCache`, `_StateBuffer`, `_IndexedTree`, flooding results/skip flags, cluster and free-energy assembly dictionaries | `lib/Mycelium.jl/src/passing.jl` (`_IndexedTree`, `_StateBuffer`, `sweep!` on a `FloodingSchedule`, `InferenceCache`); `lib/Mycelium.jl/src/cluster.jl` (`_ClusterJoint`); `lib/Mycelium.jl/src/cluster_batch.jl` (`factor_messages` of a cluster vector) | Owned | One task runs each cache or invocation. State writeback changes the local tree/buffer, and frozen coordinates use call-local copies. | Mycelium sweep, inference and free energy |
| `GibbsState`, `SampleBuffer` | `lib/Mycelium.jl/src/sampling.jl` (`GibbsState`, `SampleBuffer`) | Owned | Each chain owns its pins, counters, buffer and RNG. | Mycelium Gibbs, existing `lib/Mycelium.jl/test/sampling.jl` covers buffer behavior |
| `GraphBuilder`, `PlateBuilder` | `lib/Mycelium.jl/src/graph.jl` (`GraphBuilder`); `lib/Mycelium.jl/src/plates.jl` (`PlateBuilder`) | Owned | The building task owns the vectors, indices, and replica template bookkeeping. | Mycelium constructs independent graphs, then shares the built graphs |
| `EMCache`, `MomentStats` and its reductions | `lib/MyceliumLearning.jl/src/em.jl` (`MomentStats`, `EMCache`) | Owned | Each EM cache owns its store, current state and energy history. Statistics allocate call-local accumulators. | MyceliumLearning EM |
| Differentiation and coupling scratch | `lib/LenticulumCore.jl/ext/LenticulumCoreForwardDiffDIExt.jl` (`_graph_ad`); `lib/MyceliumLearning.jl/src/gradient_couplings.jl` (`_replay_forward`); `lib/MyceliumLearning.jl/src/graph_adjoint.jl` (`_CoordinateStore`); `lib/Lenticulum.jl/src/coupling.jl` (`coupling_weights`) | Owned | The traversal dictionary, replay temporaries, adjoint work and coupling accumulators are local to the call. | Source inspection and existing gradient and coupling tests |
| Factor data, beliefs, `ps`, `st` and callbacks used by queries | `lib/LenticulumCore.jl/src/statistical_game.jl` (the `LuxCore.initialparameters`/`initialstates` of a factor); `lib/Mycelium.jl/src/passing.jl` (`_step!`); `lib/VariationalDiffusion.jl/src/predictor.jl` (`_apply`) | Shared | Reads only. An application or layer returns new state if needed and is responsible for any mutation behind its callbacks. Arrays can alias caller data. | Mycelium, MyceliumLearning EM, VariationalDiffusion |
| `DenseIFTSystem` cached factorization and scratch | `lib/ImplicitLayers.jl/src/solve.jl` (`DenseIFTSystem`) | Shared | Per-system lock covers cache selection, reinit, solve and copying out the result. The input matrix is read only. | ImplicitLayers cold systems, mixed RHS types and transpose |
| ImplicitLayers DEQ and ODE state cells and saved AD preparations | `lib/ImplicitLayers.jl/src/deq.jl` (`solve_input`); `lib/ImplicitLayers.jl/src/neuralode.jl` (`vectorfield`); `lib/ImplicitLayers.jl/ext/ImplicitLayersDifferentiationInterfaceExt.jl` (`_ift_prepare` for `KrylovIFT`) | Owned | Cells are call local. Backend preparations and arbitrary saved pullbacks are outside the shared dense-system guarantee. | Source inspection and existing numerical tests |
| `LinearCache`, `DenseWorkspace`, GMRES/MINRES and extension workspaces, correction caches and operator counters | `lib/ImplicitSolvers.jl/src/linsolve.jl` (`LinearCache`, `DenseWorkspace`, `GMRESWorkspace`, `MINRESWorkspace`); `lib/ImplicitSolvers.jl/ext/ImplicitSolversKrylovExt.jl` (`CountedProduct`); `lib/ImplicitSolvers.jl/ext/ImplicitSolversForwardDiffExt.jl` (`FirstProduct`) | Owned | Reused by the cache owner. Solution arrays can alias workspace; the shared dense IFT wrapper copies each result. | ImplicitLayers covers the guarded wrapper, existing solver tests cover the workspaces |
| `RootCache`, `BroydenState`, `LimitedBroydenState`, optional history ref and `ColumnCache` | `lib/ImplicitSolvers.jl/src/roots.jl` (`BroydenState`, `LimitedBroydenState`, `RootCache`, `solve_root`'s `history`); `lib/ImplicitSolvers.jl/src/descent.jl` (`ColumnCache`) | Owned | Each solver invocation owns its scratch, or borrows it from its task's cache. Callers own an explicit history ref and column callbacks. | Existing solver tests and source inspection |
| Diffusion single-query `_state_cell`, ProxDM iterate/state cells, batched trial Jacobian and active column refs | `lib/VariationalDiffusion.jl/src/implicit.jl` (`_implicit_solve`, `_state_cell`); `lib/VariationalDiffusion.jl/src/proxdm.jl` (`prox_infer`); `lib/VariationalDiffusion.jl/src/many.jl` (`implicit_infer_many`) | Owned | Created per invocation and captured by its solver callbacks. No cell is stored on the factor. | VariationalDiffusion implicit factor query, existing ProxDM and batch tests |
| RED-Diff configured RNG, local optimizer state and score draws | `lib/VariationalDiffusion.jl/src/reddiff.jl` (`REDDiff`, `_reddiff_draw`); `lib/VariationalDiffusion.jl/src/factor.jl` (`_score_term` for `REDDiff`) | Configured RNG shared, scratch owned | RNG lock per config around each time/noise pair. The lock is not part of the value: `==`, `isequal` and `hash` leave it out (LP-111). Explicit call-site RNG and `Random.default_rng()` are task owned. | VariationalDiffusion checked RNG and seeded queries |
| `OnlineKDE` | `lib/VariationalDiffusion.jl/src/kernel.jl` (`OnlineKDE`) | Owned | Updates and reads of centres, weights and counters are made by its owner. | Existing KDE tests and source inspection |
| Optional Reactant `COMPILED` memo | `lib/VariationalDiffusion.jl/ext/VariationalDiffusionReactantExt.jl` (`COMPILED`) | Shared | Memo lock covers lookup and compilation. Invocation proceeds outside the lock with call-local arguments. | `lib/VariationalDiffusion.jl/test/reactant/thread_safety.jl` |
| Generated channel/polarity helpers and value comparison | `lib/Mycelium.jl/src/cluster_batch.jl` (`_same_fields`); `lib/Lenticulum.jl/src/constraint.jl` (`_other_channels`) | Shared methods | Generation uses type information, with no mutable package-global state. | Source inspection |
| AdversarialFactors `NoiseSource` RNG | `lib/AdversarialFactors.jl/src/generator.jl` (`NoiseSource`, `_draw`) | Configured RNG shared, task-local default | A stored explicit RNG is drawn under the source's lock, as RED-Diff's (Q44, ADV-M1); the lock is left out of `==`, `isequal` and `hash`. The task-local default takes no lock. `GeneratorFactor` stores no RNG (its `rng` keyword is deprecated). | AdversarialFactors `test/lp114.jl` (four tasks, one seeded `Xoshiro`: no lost or duplicated draw) |
| AlgebraicFactors model tables and algebra scratch | `lib/AlgebraicFactors.jl/src/veronese.jl` (`ExponentTable`); `lib/AlgebraicFactors.jl/src/toric.jl` (`ToricFactor`); `lib/AlgebraicFactors.jl/src/polynomial.jl` (`PolynomialFactor`) | Read-only factor data and call-local scratch | Shared input arrays are read-only by convention. Package code has no global mutable memo. | Inventory only |

## Contract

Share built graphs, factors and schedules, and keep their topology, factor data, parameters and
input states read only during concurrent calls. Also share a `DenseIFTSystem` over a fixed
matrix. Construct, sweep, reset, inspect mutable per-store history and collect samples from one
task at a time per store. Give each EM or inference run, chain or online learner its own cache.
Graph and plate builders and the standalone solver caches each have one owner.

Pass each sampling task its own `rng`, such as a seeded `Xoshiro`. This applies to Gibbs,
sampling and coverage helpers in VariationalDiffusion, and explicit random draws such as
`sample_belief`. Defaults are task-local or created afresh per call. Existing RED-Diff graph
calls can use the configuration's stream. A configured explicit RNG belongs exclusively to
that configuration and its draws are serialized. The order of draws across tasks depends on
scheduling. Use call-site RNGs when results must be tied to particular seeds. The other stored
explicit RNG located in the inventory, `NoiseSource`'s, is serialized the same way. No module-level shared RNG
object was found.

## What Q10 can rely on

Q10a uses the sweep barrier in Mycelium flooding. An OhMyThreads scheduler can run repeatable
message probes on the default pool against stable edge messages and a read-only state snapshot.
The workers write separate result slots and byte-addressed skip flags. The owner reduces
residuals and commits in task order, including any block-row materialisation. When a probe changes
factor state, the owner recomputes the sweep serially to preserve tied-state reads.

- **Distinct unblocked edges of one `EdgeMessages`.** A write assigns one slot of
  `Vector{Any}` and one slot of `Vector{Int}`. The vectors are allocated at construction and
  `_put!` does not replace, resize or widen either one. Disjoint slots can be written concurrently
  when both edges are unblocked for the entire phase. Readers of the newly published messages
  must wait for both fields to be written.
- **Distinct edges of the same live block row.** Unsafe. `_put!` can call `_unblock!`, which
  clears the row slot and writes every edge in that row. One worker can overwrite another's update
  or see incomplete materialisation. Materialise such rows serially before the parallel edge phase,
  or give each entire row a single worker. For mixed block and edge readers, take a stable previous
  view and publish after the barrier.
- **Distinct block rows.** `_set_block!` replaces exactly one `Any` slot and
  `EdgeMessages(n, rows)` rejects an edge in two rows. Row writes, including materialisation,
  can be independent with frozen row metadata, exclusive row ownership and no reader of a row
  undergoing a write. A block can be backed by views of arrays. Keep its belief data immutable
  after publication and coordinate any reuse of the underlying buffers.
- **The sweep is still task-owned.** Fix the iteration before workers run, keep pins read only and
  keep the old messages stable until all reads complete. Give workers private state and EM
  accumulators, then reduce in a fixed order. Use byte-addressed flags or chunk-local flags when workers write
  skip flags; a `BitVector` packs several flags into one word. A shared `_StateBuffer` is mutable and tied factors can read a prior
  contribution's state within a sweep. Preserve that order or restrict parallel updates to work
  with independent states. Residual heaps and Anderson histories remain specific to their stores.
- **Independent chains and stochastic restarts.** Keep stores and streams task owned. Assign
  seeds by logical chain or restart index so running the same batch on different thread counts
  leaves the mapping from seed to result unchanged. A configured shared RED-Diff stream gives
  a serial sequence of draws with task assignment dependent on execution order.

## The interactive pool

Since Julia 1.12 the main thread can run in the interactive pool. Spawn compute on
`:default`. `Threads.@spawn` from the main thread already targets that pool. Never use
`@spawn :interactive` for compute, which can starve the interactive main task.
See [[Parallelism and Compilation]] §5 and `bench/jit_latency.jl`.

## What is outside the audit

The tests exercise independent stores, cold graph and memo creation, and shared factors. They
run on a single default thread as an interleaving check, and require several default threads
to exercise simultaneous execution. They are regression tests, so their success samples only
the tested paths and schedules. Q10's same-store phase partition is a source-level conclusion.
GPU execution, backend internals, arbitrary user callbacks and shared optimizer updates are
outside the coverage.
A factor's `issink` and `supports_polarity` run while the graph's `polarity_lock` is held
(`_emit_plan`, `lib/Mycelium.jl/src/passing.jl`), and so does its `repeatable_messages`
(`_repeatable_graph_messages`, same file); a method of a user's factor must not wait
on another task that uses the same graph ([[LP-111 Findings of the review of Q9|LP-111]]). AdversarialFactors and AlgebraicFactors received only an inventory.
