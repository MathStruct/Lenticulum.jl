#design #open-problem

> How compatible is this library with parallel execution, GPUs, and ahead-of-time compilation
> (XLA/MLIR via Reactant.jl) — particularly in a **dynamic SLAM setting** where variables and
> factors are added and deleted as you go?
>
> Two assumptions in the question do not hold, one **measured complexity bug** turned up while
> checking, and the compile-versus-dynamic tension has a clean resolution that nobody has to
> choose between. Compiling while running stalls the running loop only through the garbage
> collector (§5). Benchmarks in `bench/scaling.jl` and `bench/jit_latency.jl`.
>
> **State on 2026-11-29.** The complexity bug is fixed (I5; §2, re-measured). The untyped store is
> kept on purpose and costs about 3 % of a sweep on the CPU (Q2). Plates now batch their replicas as
> message blocks, and every factor runs on device arrays (Q7, Q8, Q20, Q21). On a GPU, though, one
> message at a time is slower than the CPU (§4). Still open: typed execution plans (I2), threads
> (Q10), the chain's parallel scan, grouped kernels outside plates, and batches of graphs. §8 maps
> each step to its backlog row.

> Sources: Särkkä & García-Fernández, *Temporal Parallelization of Bayesian Smoothers*, IEEE TAC **66**(1):299–306, 2021 — [arXiv:1905.13002](https://arxiv.org/abs/1905.13002); Kaess et al., *iSAM2: Incremental smoothing and mapping using the Bayes tree*, IJRR 2012; [IncrementalInference.jl](https://github.com/JuliaRobotics/IncrementalInference.jl); [Reactant.jl](https://github.com/EnzymeAD/Reactant.jl); code: `schedules.jl`
>
> Bibliography: [[Bibliography#^sarkka2021temporal|Särkkä & García-Fernández 2021]] · [[Bibliography#^kaess2012isam2|Kaess et al. 2012]]
>
> Theory (CT-ML wiki): [Reverse Derivative Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Reverse-Derivative-Category) · [Cospan](https://mathstruct.org/CategoryTheory-ML-Wiki/Cospan) · [Traced Monoidal Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Traced-Monoidal-Category)

## 1. Two things that are not there

The [[Thread Safety]] audit specifies what independent tasks can share today and what Q10 must coordinate.

**There is no junction tree.** `istree(g)` *checks* whether the factor graph happens to be a
tree; nothing *builds* one from a loopy graph. There is no triangulation, no clique
construction, no elimination ordering — `schedules.jl` offers `SequentialSchedule`,
`FloodingSchedule`, `TreeSchedule`, `ForwardBackwardSchedule` and `ResidualSchedule`, all of
which are orders over the *existing* edges.

**There is no parallelism.** `sweep!` is `for t in tasks(sched)`. `FloodingSchedule`'s own
docstring calls it *"the classical parallel BP update"* — and it is, semantically: all messages
at iteration $k$ depend only on iteration $k-1$, double-buffered. It is simply executed
sequentially. **The parallel structure was declared and unexploited** until 2026-12-02: since Q10a
a `FloodingSchedule` given an OhMyThreads scheduler computes its tasks in parallel before it
commits them (`_flooding_threaded!` in `passing.jl`, [[LP-112 Findings of the review of Q10a|LP-112]]);
without one it still runs the plain loop.

## 2. What the measurements say

### The untyped store costs two orders of magnitude

`MessageStore` holds `Vector{Any}` for each direction, which `messages.md` §5 already concedes
means "message passing will not be fast". The size of that concession, on the same access
pattern with and without concrete types:

| store | 20 passes over 200k messages | allocated |
|---|---|---|
| `Vector{Any}` | 327 ms | 19.2 MB |
| concretely typed | 2.5 ms | **0 bytes** |

**130× slower, and allocation-free becomes 19 MB.** Every message access is a dynamic dispatch
and a heap-boxed load.

Still the case: `EdgeMessages.beliefs` and `.blocks` are `Vector{Any}` (`blocks.jl`), and
`FactorGraph.factors` is a `Vector{FactorNode}` of a `UnionAll` (`graph.jl`), so each message is a
dynamic dispatch (I2). `bench/scaling.jl` measured the same access pattern again on 2026-11-29
(Julia 1.13.1, one thread, Ryzen 7 7800X3D): 339 ms and 28.8 MB against 2.57 ms and 0 bytes,
132×.

That ratio is for store access alone, and it overstates what a sweep pays. Q2 kept the store
erased on purpose: one edge's message changes type during a run. Each factor's typed emit plan
(`_EmitPlan`) is the function barrier, so the kernels run on concrete types. Measured in real
sweeps on grids of 460 and 1 920 edges, the erasure is 2.7–2.9 % of the time samples (dynamic
dispatch) and about 9 % of the bytes. Q22 has since removed the `Message` boxes behind those bytes
(`lib/Mycelium.jl/src/blocks.md`, "The erased message store"). **On the CPU the untyped store is
not where the time goes.** It matters for a GPU because a heterogeneous vector cannot be one
device array; the plate blocks below are the answer to that.

### And a sweep was quadratic in the number of factors (fixed: I5)

This was not previously recorded anywhere. Chain of $n$ poses, `tree_schedule` (measured before I5):

| n | edges | messages | time (ms) | alloc/msg (B) |
|---|---|---|---|---|
| 10 | 19 | 38 | 0.11 | 2 058 |
| 50 | 99 | 198 | 0.52 | 5 046 |
| 100 | 199 | 398 | 1.22 | 8 958 |
| 200 | 399 | 798 | 4.72 | 16 021 |
| 400 | 799 | 1 598 | 8.68 | 30 420 |

Per-message cost *grows with graph size*, which it must not. The mechanism is confirmed:

> `ps` is a `NamedTuple` keyed by factor name, and the scheduler resolves a factor's parameters
> with a **runtime `Symbol`**. `getfield(nt, ::Symbol)` on a runtime symbol is **linear in the
> number of fields** — measured at 27 ns for 10 fields, 161 ns for 100, 1198 ns for 800, dead
> linear.

So each message pays $O(\text{factors})$ to find its own parameters, and a sweep is
$O(n^2)$. In a SLAM setting — where the graph grows without bound — this is precisely the
wrong asymptotic, and it is invisible at test scale.

> [!important] This is the cheapest fix in the project
> Resolve factor names to integer indices once at `build`, and index a `Vector` instead of a
> `NamedTuple`. `FactorGraph` already carries `factor_index`; the parameters just are not
> travelling that way. It is a small change, it commits to no design, and it removes an
> asymptotic.

**Done as I5** ([[Backlog Done 2026-11]]): each sweep builds the trees' key positions once
(`_indexed` in `passing.jl`) and reads parameters and state by position. Re-measured with
`bench/scaling.jl` on 2026-11-29 (the setup above), the cost per message no longer grows:

| n | edges | messages | time (ms) | alloc/msg (B) |
|---|---|---|---|---|
| 10 | 19 | 38 | 0.060 | 839 |
| 50 | 99 | 198 | 0.144 | 830 |
| 100 | 199 | 398 | 0.287 | 794 |
| 200 | 399 | 798 | 0.584 | 819 |
| 400 | 799 | 1 598 | 1.172 | 789 |

## 3. Where the parallelism actually is

Four independent levels, in increasing order of what they would cost to obtain:

| level | granularity | available today? (2026-11-29) | row |
|---|---|---|---|
| **within a flooding sweep** | every message at iteration $k$ is independent | semantics yes, execution no | Q10, I35 |
| **across sibling subtrees** | in `tree_schedule`, independent branches | on a device, as the levels of `grouped_schedule` ([[grouped]], 2026-12-26); on the CPU no | I35 |
| **across junction-tree cliques** | independent cliques of a triangulated graph | no junction tree exists | I10 |
| **across the replicas of a plate** | one template, $n$ copies | yes, as message blocks, one template task for all replicas (`blocks.md`); on the CPU only, never timed on a GPU | I32 |
| **across a batch of graphs** | same topology, different data | yes, `graph_batch` ([[graph_batch]]): a plate whose template is the whole model; 4 to 8 times a loop on one CPU thread for 100 and more small chains, not timed on a GPU | I32 |

The first is free: `FloodingSchedule` is already double-buffered, so `sweep!`'s loop over
independent tasks is a `Threads.@threads` away once §2's store is typed. Nothing conceptual is
in the way.

### But a SLAM trajectory is a chain, and a chain is the worst case

Worth stating clearly because it is not obvious. `tree_schedule`'s critical path is twice the
tree depth. For a chain of $N$ poses the depth is $N$, so **there is no parallelism along a
trajectory at all** — the exact structure a SLAM problem has.

That is not a dead end; it is a solved problem elsewhere. Särkkä and García-Fernández showed
that Bayesian filtering and smoothing recursions can be written in terms of **associative
operators**, so the whole sweep becomes an all-prefix-sums problem and a parallel scan gives
$O(\log N)$ span instead of $O(N)$.

> [!important] The chain has a known logarithmic-depth parallel form
> [[The Linear Gaussian Chain]] is exactly the linear/Gaussian case those authors specialise
> to, and `forward_backward_schedule` is exactly the RTS smoother they parallelise. So the
> single most important graph shape in this project has an $O(\log N)$ GPU formulation in the
> literature, and the current schedule is the $O(N)$ one.
>
> This is the highest-value parallelism result available, and it needs no junction tree.

## 4. GPUs: the obstruction is upstream of any kernel

Three structural problems, none of which is about kernel design:

1. **`Vector{Any}`** — type instability forecloses fusion, vectorisation and tracing alike (§2).
2. **Heterogeneous beliefs per edge** — a `GaussianBelief` here, a `DiracBelief` there, so
   there is no array of like things to batch.
3. **Tiny dense matrices** — a 1×1 or 3×3 solve per message. On a GPU that is pure overhead
   unless thousands are batched into one call.

What GPU message passing needs is the standard answer from graph neural networks, and it is
worth saying that a **factor graph is a GNN with hand-written message functions**:

> Store messages **struct-of-arrays, grouped by (factor type, channel dimension)**, and
> represent topology as **index arrays** consumed by gather/scatter. Then one message update
> for all `GaussianFactor`s of dimension $d$ is a single batched kernel, and the graph is
> *data* rather than *code*.

That single representational change unlocks levels 1 and 4 of §3, GPU execution, and §5's
compilation story simultaneously. It is the load-bearing refactor.

### Since then: the factors run on devices, one message at a time

Q7, Q8, Q20 and Q21 made every message path generic in the array type: the factor code calls
storage hooks that dispatch on the array type (`lib/LenticulumCore.jl/src/device_arrays.md`); a CUDA
extension factorises with cuSOLVER; the device tests of every package pass on an RTX 3080. That
settles correctness, not speed. On the Kalman chain, inference on the device is 160× slower than on
the CPU at dimension 2, 46× at 16, 9.5× at 64 and 2.9× at 256 (Float64; `gpu/device_benchmarks.md`),
because each message is a handful of small kernels and synchronisations of about 20 µs each. Point 3
above is thus measured. Point 2 is solved inside plates: a template edge's messages form one block
($d \times n$ means, a shared precision), which is the struct-of-arrays layout this section asks
for, but only for replicas of one template. What remains for a GPU:

- **grouped kernels outside plates**: the factors of one type and shape anywhere in the graph,
  gathered into blocks by index arrays (I2, then I35; since 2026-12-26 `grouped_schedule` does it for
  linear-Gaussian relations and sums of Gaussian messages, [[grouped]], not timed on a GPU);
- **batched factorisations** for blocks whose precisions differ per replica (I33);
- **no host round trips inside a sweep**: `_entry` reads used as control flow, `DenseSolve`'s host
  factorisation, GMRES's host Hessenberg matrix (Q26). They cost little per message (5–15 µs) but
  once messages are batched they are what remains, and they stop Reactant from tracing a sweep (Q16).

## 5. The compile-versus-dynamic tension, and why it is not real

The concern is right in general and dissolves under one design decision.

**Reactant/XLA wants** static shapes, static control flow, compile once and run many times.
**Dynamic SLAM wants** to add and delete variables and factors continuously. Compile the graph
and you recompile every step, which would indeed be ruinous.

So do not compile the graph:

> [!important] Compile the factor *types*, not the graph
> The compiled artifact is one batched kernel per **(factor type, dimension)** pair — of which
> there are a handful, fixed at model-design time. The graph enters as **index arrays** telling
> that kernel which edges to gather from and scatter to.
>
> Adding a pose and an odometry factor then **appends to an index array**. No new code, no new
> shapes, no recompilation. Deleting is a mask.

Two supporting techniques, both standard:

- **Capacity and masking.** Preallocate to a capacity, mask the unused tail, grow by doubling.
  Shapes change $O(\log n)$ times over a run rather than every step, and each growth costs one
  recompile — which is the bucketing strategy used for dynamic batch sizes in ML serving.
- **Recompilation only on novelty.** A new *kind* of factor triggers a compile. In SLAM, after
  the first few frames there are no new kinds.

The residual honest cost: the first frame of each new factor type pays a compile, and the
masked capacity is wasted work proportional to slack. What adding and deleting mean for the
beliefs, and when to do them, is [[Dynamic Graphs]].

### Compiling while running: the compiler is not the problem, the GC is

A new factor type must be compiled while the graph runs. Can that happen on another thread
without interrupting the loop that runs the graph? `bench/jit_latency.jl` measures it: one
thread runs a control loop that does not allocate and records the longest gap between its
iterations; another thread idles, compiles 300 fresh functions, or compiles them with the GC
switched off. Julia 1.12.6, `-t 2,1 --gcthreads=2,1`, a Ryzen 7 7800X3D, three runs:

| other thread | worst gap in the loop | typical window maximum | GC time |
|---|---|---|---|
| idle | 0.07–1.7 ms | 0.008 ms | 0 |
| compiling (1.7 s) | **23–25 ms** | 0.007–0.05 ms | 0.055 s |
| compiling, GC disabled meanwhile (1.5 s) | 0.06–0.35 ms | 0.008–0.02 ms | 0.003 s |

Compilation on another thread does not block the loop: Julia's compiler runs in parallel tasks,
and the loop's typical iteration is unchanged. What stalls it is the **garbage collector**.
Compilation allocates heavily; an allocation on any thread can start a collection, and Julia's
collector stops every thread for it. With the GC off during compilation the stall disappears.

The collector is stop-the-world, generational and non-moving. `--gcthreads=N,M` parallelises
its mark phase over $N$ threads and sweeps concurrently on $M \le 1$ more; neither removes the
pause. But it only runs when something allocates. So the recipe for a loop with a latency
budget is:

- **Allocate nothing in the loop**: preallocated buffers, `StaticArrays`, a bump allocator
  (Bumper.jl) for scratch memory; check it statically with AllocCheck.jl.
- **Compile before running**: warm up or precompile every factor type at start-up
  (PrecompileTools, package images; `juliac --trim` for a static binary is experimental in
  1.12). With the index-array design above, the running graph then only appends to arrays.
- **Compile novelty in the background with the GC held off** for that window, collecting at a
  moment of the loop's choosing; or accept one stall of about 20 ms, which is one frame of a
  10–30 Hz SLAM front end and too long for a kHz control loop.
- **Mind the thread pools**: since Julia 1.12 the main thread belongs to the `:interactive`
  pool, and a busy task spawned there can land on it and starve it. The benchmark spawns its
  tasks on `:default`.

BorrowChecker.jl does not change this: as far as we know it checks ownership at runtime, as a
debugging aid that can be compiled out, and does not manage memory. Reactant's compiles were
not measured (§9).

## 6. Autodiff: the implicit structure is an asset here, not a liability

No package has an AD **dependency** — deliberately. `VariationalDiffusion` avoids one via
RED-Diff's stop-gradient, and where it does need network derivatives (the implicit learner) the
backend is a user choice supplied by a package extension: any DifferentiationInterface backend,
or `AutoReactant()` for XLA-compiled forward and Enzyme VJPs ([[backends]]). `ImplicitLayers`
differentiates through package extensions (ChainRulesCore, ForwardDiff, DifferentiationInterface,
EnzymeCore, Mooncake, SciMLSensitivity), not finite differences (corrected 2026-12-06, LP-113).

The path to keeping AD under XLA/MLIR is Reactant tracing plus Enzyme, and it imposes the same
requirement §4 already imposes: no type instability, no `Vector{Any}`, no dynamic dispatch in
the traced region. One refactor serves both.

One rule matters more than the rest:

> **Never trace through a solver.** A Broyden loop or a Picard iteration has a data-dependent
> trip count, which is exactly what a static-shape compiler cannot express. Put the solve behind
> a **custom rule** derived from the implicit function theorem —
> $\partial z^\ast/\partial x = (I - \partial_z g)^{-1}\partial_x g$, one linear solve — and
> the traced program contains a `solve`, not a loop.

Which flips the usual intuition. An unrolled deep network has a fixed but long trace; an
implicit layer has an *unbounded* loop that the IFT collapses to a single well-shaped linear
solve. **Implicit layers are more compile-friendly than explicit ones, provided the solver is
behind a rule** — see [[DEQ as a Relation]] §4 and [[solve]] §3, which derive the IFT already.

RED-Diff is the easy case: forward passes only, fixed step count, no branching. It is traceable
as written.

## 7. What a junction tree would buy — three things at once

The structure the question assumed exists is worth building, because it answers three separately
recorded problems with one construction:

1. **Exactness on loopy graphs.** [[Loopy Message Passing]] and the resistive-divider result —
   exact means, variances inflated by a stable factor — are properties of loopy *belief
   propagation*, not of the model. Junction-tree message passing is exact.
2. **A parallel schedule.** Independent cliques process concurrently; the critical path becomes
   the tree height rather than the edge count.
3. **Incremental update.** This is the SLAM requirement directly: iSAM-style **clique
   recycling** re-solves only the cliques affected by a new measurement rather than the whole
   graph.

`IncrementalInference.jl` does all three, on the Bayes (junction) tree, with clique recycling —
see [[Related Julia Projects]] §6. Anything built here should be measured against it.

## 8. An ordering

Roughly by value per unit of work, and each step is useful on its own:

1. **Integer-index the parameter lookup.** Removes an $O(n^2)$ (§2). No design commitment.
2. **Type the message store**, grouped by factor type. Unlocks everything below, and is worth
   ~130× on message access by itself (§2).
3. **Thread the flooding sweep.** Nearly free once (2) is done; the semantics are already right.
4. **Associative-scan the chain.** $O(\log N)$ on the shape that matters most (§3).
5. **Index-array topology and batched kernels.** GPU, and the precondition for (6).
6. **Reactant + Enzyme**, with solvers behind IFT rules (§6).
7. **Junction tree**, for exactness, clique parallelism and incremental updates (§7).

Nothing above (1)–(3) requires a GPU to be worth doing, and (1) and (2) are the two that make
the current numbers embarrassing rather than merely modest.

Where each step stands (2026-11-29; rows in the [[Feature Backlog]]):

| step | state | row |
|---|---|---|
| 1. integer-indexed lookup | done | I5 |
| 2. typed message store | partial: plates hold blocks, each factor's emit plan is typed (Q2); the store and the factor list stay erased by decision, at 3 % of a sweep | I2 |
| 3. threaded flooding sweep | open, after the thread-safety audit | Q9, Q10 |
| 4. associative scan of the chain | done 2026-12-25 ([[chain]]); not timed on a GPU or on several threads | I34 |
| 5. index-array topology, batched kernels | inside plates, and for linear-Gaussian relations outside them ([[grouped]]); not timed on a GPU | I32, I33, I35, I36 |
| 6. Reactant and Enzyme | open; the solvers' IFT rules exist, a traceable sweep does not | Q16, Q26 |
| 7. junction tree | open | I10 |

## 9. What was not measured, and why

**Reactant compiles while running.** XLA compiles in C++, outside Julia's heap, but tracing
allocates in Julia, so the stalls of §5 are expected there too; and a long foreign call that is
not marked GC-safe could hold up a collection on every other thread. Many small networks of one
architecture are better compiled once, as one batched kernel over stacked parameters, than once
each. Not measured yet.

When this note was written no CUDA benchmark had been run: measuring kernel throughput on
type-unstable scalar code would say nothing useful, since the obstruction is at the
representation level (§4). Q8 has since measured the device paths one message at a time
(`gpu/device_benchmarks.md`, §4 above). It confirmed this: the per-message overhead dominates.
Plate blocks were timed on a GPU on 2026-12-31 (I32, `gpu/device_benchmarks.md`, "Plates"): with a shared precision the kernels per message do not depend on the number of replicas, and the GPU overtakes one CPU thread only at many replicas: between 10⁴ and 10⁵ for factor analysis with $d\le8$ (for chains with $d\le8$ above 10⁴, the largest count timed), near 10⁴ for $d=32$ and for factor analysis with $d=64$, between 10³ and 10⁴ for chains with $d=64$; with a precision per replica the time grows in proportion, and the CPU is 9 to 670 times as fast.

## Sources

- Särkkä & García-Fernández, *Temporal Parallelization of Bayesian Smoothers*, IEEE TAC
  **66**(1):299–306, 2021 — [arXiv:1905.13002](https://arxiv.org/abs/1905.13002). Filtering and
  smoothing as associative operators; $O(\log T)$ span by parallel scan.
- Kaess et al., *iSAM2: Incremental smoothing and mapping using the Bayes tree*, IJRR 2012 —
  clique recycling for incremental factor graphs.
- [IncrementalInference.jl](https://github.com/JuliaRobotics/IncrementalInference.jl) — Bayes
  tree, clique recycling, non-parametric beliefs, in Julia.
- [Reactant.jl](https://github.com/EnzymeAD/Reactant.jl) — tracing Julia to MLIR/XLA, with
  Enzyme for differentiation.

Related: [[Related Julia Projects]], [[The Linear Gaussian Chain]], [[Schedules]],
[[Loopy Message Passing]], [[messages]], [[DEQ as a Relation]], [[solve]],
[[Energy-Based Factor Graphs]], [[The Inferencer and the Optimizer]]
