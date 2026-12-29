#overview

> The features Lenticulum.jl should get, in one list: what each is for, where it was asked for,
> what measurement motivates it, and how far it is. A feature is added here when a
> specification, a problem, a review or a measurement asks for it, and moved to "done" with the
> commit that implemented it. The rows are in one note per section, listed below; this note holds
> the conventions, the dependency graph and the proposed order. Priorities are proposals until Daniel sets them.

> Sources: original to this repository; the open lists of [[Specifications]] and [[Problem Log]], [[LP-023 Findings of the external reviews of 2026-11-04]].

Status: *planned* (specified or asked for, not started), *proposed* (an idea with a reason, no
specification), *partial*, *done*. Priority: **critical** (resolve or explicitly exclude before supporting the affected path),
**high** (next release or core research question), **medium** (follow-up), **low** (deferred).

**Ids and dependencies.** Every open row has an id: P (the three paths), I (inference), O
(out-of-core), S (structure), L (learning), U (utility factors), G (decisions and games), F (families), T (tooling), Q (quality and engineering), V (formal verification). The
column *needs* names the rows that must be done first, because the row builds on them; a row that
only goes better after another says so in its text, not there. Ids are stable: a row that is done
moves to the done note with its id, and a new row takes the next free number of its section. A row with
`—` in *needs* can start now.

## Current order (2026-12-29)

[[LP-127 Production readiness and compositional learning]] gives the reasons and the checks for each release decision. This order supersedes the older proposals below. Priority applies within a track. The *needs* column still determines what can start.

| Track | Start here | Follow through |
|---|---|---|
| Correctness | F61 variance, Q58 stopping rule, L35 unstable roots, Q63 unchecked properties | Q68 gradient review and F60 sampled messages after the affected regimes are safe |
| CPU release | Q64 supported combinations, Q60 coverage, O2 portable nodes | Q65 installed-package tests, Q66 restart and migration |
| Execution | I1, I2, I32, Q59 and I54. Give P40 high priority alongside I54. | I53 plans, I35 grouped kernels and Q6 adjoints. I10 and T6 test repeated edits. |
| Compositional learning | T4 benchmarks and V125–V130 theory. Start L37 with existing fixtures. | I56 then F64 frozen models, F62 geometry, F63 switching, L36 derivatives and I55 method selection |
| External validation | T5 physical inverse problems and T6 streaming estimation | Q67 hardware checks before claiming device support. L38 tests acceleration against fixed solvers. |

Keep O2 for persistence. Defer the out-of-core engine, Q16 Sophia compilation, new games, broad structure search, sandpiles and the F9 baseline. Prioritize proofs tied to an inference claim and benchmark existing learners before adding more variants.

## Sections

| id | section | what |
|---|---|---|
| P | [[Backlog P The Three Paths]] | the three paths from the refactor review of 2026-11-10 and the P40 solver decision |
| I | [[Backlog I Inference and Graph Execution]] | compilation, execution plans, schedules, batching, and inference as dynamics on the free energy |
| O | [[Backlog O Out-of-Core Graphs]] | a graph kept in a store and loaded where a query reaches; planned as its own package |
| S | [[Backlog S Structure Search and Editing]] | edits, moves, gates, scores and a search driver |
| L | [[Backlog L Learning]] | M-steps, gradient semantics, `train!`, hyperparameters, and losses for energy factors; the training and collapse of joint-embedding energies (L34) |
| U | [[Backlog U Utility Factors and Data]] | data loading and the small exact factors written by hand today (asked for 2026-11-05) |
| G | [[Backlog G Decisions, Control and Games]] | control as inference, owned scalarisations in games, open games, beliefs over hypotheses (asked for 2026-11-16) |
| F | [[Backlog F Families]] | implicit diffusion: calibration and posterior samplers; generative implicit relations and switching gates (F11–F14, conditional on experiments, 2026-12-21); multi-directional implicit reasoning (F15, F15a, 2026-12-21); likelihoods, polynomial and algebraic factors; energy-based reasoners (F9, comparison baseline only), exact switch overlays and editable categorical models (F16–F17), frozen models exchanging beliefs (F18), fibre and probability guarantees (F19–F22), diffusion clocks (F23–F26), switching quadratics (F30–F31), a learner on the symmetry fixtures (F32); joint-embedding energies read as factors (F36–F39) |
| T | [[Backlog T Tooling]] | benchmarks for optimiser design, regression tracking, composition and application pilots |
| Q | [[Backlog Q Quality and Engineering]] | the SciML/JuliaHub standard across the repository: types for dispatch, any AD backend, any array type, parallel execution, benchmarks and profiles as gates, and the factor graph compiled ahead of time with Sophia (asked for 2026-11-24) |
| V | [[Backlog V Formal Verification]] | the vault's theorems in Lean, and the theory they still need: the diffusion learner, games, the Bethe free energy, switching factors (asked for 2026-12-22); latent energies (V61) |

Done rows: [[Backlog Done 2026-12]], [[Backlog Done 2026-11]] (newest first, one note per month).

**Keeping it current.** A new row goes into its section's note with the next free number of that
section. A row that is done is removed from its section's note and written, with its id, at the top
of the current month's done note under the day's heading. If the row is in the dependency graph
below, mark it done there or remove it.

## Switching quadratics

[[Backlog F Families]] F31 covers language modelling; F30, approximation, is done (2026-12-24, [[Universal Approximation by Switching Quadratics]] §6–§7) and led to F35. [[Backlog I Inference and Graph Execution]] I45–I47 cover incremental QR, gauge freedom and curvature. [[Backlog L Learning]] L31–L32 cover parameterisations and adaptive splitting. Start with I45, see the order of 2026-12-23 below. RQ-026 and RQ-028 are both research questions and backlog work. See RQ-025 to RQ-028 and [[Universal Approximation by Switching Quadratics]].

## Latent symmetries

F27–F29 and L28–L30 exist as reference fixtures ([[Backlog Done 2026-12]]). F32 (done 2026-12-24) measured the solver and trained networks on them and led to F33 and F34. Run them from [[Small Adversarial Cases for Relational Models]] §4. RQ-022 to RQ-024 remain open. Start with [[Morse-Bott Critical Manifolds]].

## Relations, clocks and latent states

[[Backlog F Families]] F19–F22 (done, [[Relation and Clock Experiments]]) tested graph, fibre and probability guarantees (RQ-017–018). F23–F26 compare block clocks, port calibration and scheduler bias (RQ-019–020; done, [[Relation and Clock Experiments]] §5–§8). [[Backlog L Learning]] L27 (done) tested latent sensitivity under graph edits (RQ-021).

## Learners and statistical games

G12–G15 (done 2026-12-24, [[Composition Experiments]]) tested potential preservation, probability assignments to relations, scalarisation and solver choice on finite examples from RQ-013 to RQ-016, before implementing the multiplayer interface proposed in [[Objectives and Owners in Statistical Games]].

## Compositional inference and optimisation

[[Compositional Inference and Optimisation]] links the open questions to experiments.
I39–I44 are done ([[Composition Experiments]]), and V22, the first proof obligations, too. So is L25 (one new
factor in a frozen graph) and L26 (gradient cuts). The numbers are stable across the sections above.

## Joint-embedding energies

[[Backlog F Families]] F36–F39 (2026-12-24) read a JEPA as a Lenticulum factor: one energy on a joint embedding, the encoders part of the factor, the polarity chosen at query time, so the reasons F9 was demoted (one-way conditioning, unrolled descent) do not apply. [[Backlog L Learning]] L34 trains it four ways and asks which one makes collapse explicit; [[Backlog V Formal Verification]] V61 states the density question behind it. Proposed order: F37 and L34 first, they reuse the F11/F12 benchmarks and their decision gates; F36 is the only row that would change the library; F38 and F39 are a baseline and an extension. The LenticulumLM item of the same discussion (denoising token embeddings with the readout through a frozen embedding table, against F31) belongs to that repository's backlog.

## Finite-field factors

[[Backlog F Families]] F65–F69 (2026-12-29) propose finite-field inference (`lib/FiniteFieldFactors.jl`), equilibrium cellular automata, local rule learning and language experiments. F65 feeds F66 and F67, which join at F68 before the transfer test F69.

## What depends on what

The *needs* columns are authoritative. For the production work the open prerequisites are:

```mermaid
graph TD
  F61 --> F60
  Q64 --> Q65
  O2 --> Q66
  L35 --> Q68
  L35 --> L36
  V129 --> L36
  I2 --> I53
  I2 --> I37
  I2 --> I35
  I32 --> I35
  I10 --> T6
  V125 --> I56 --> F64
  V128 --> F63
  V128 --> I55
  Q63 --> I55
  V130 --> F62
```

Earlier dependencies, including completed prerequisites:

```mermaid
graph LR
  F2[F2 calibration<br/>benchmark] --> F3[F3 calibration<br/>remedies]
  F2 --> F4[F4 posterior samplers]
  F2 --> L15[L15 time-independent<br/>energy]
  F2 --> F11[F11 sample calibration<br/>and coarea oracle]
  F11 --> F12[F12 clean energy<br/>and mixing]
  F12 --> F14[F14 latent switching<br/>conditional]
  I15[I15 belief-space<br/>interface] --> I12[I12 Langevin on F]
  I15 --> I13[I13 mirror descent on F]
  T1[T1 optimiser<br/>benchmark] --> I13
  O2[O2 nodes as<br/>description + arrays] --> O3[O3 store interface]
  O2 --> O1[O1 lazy nodes]
  O3 --> O1
  O1 --> O5[O5 parameters on demand]
  I5[I5 integer-slot<br/>store, done] --> O5
  S2[S2 moves and<br/>warm starts] --> S7[S7 structure-search<br/>driver]
  S6[S6 scores<br/>beyond BIC] --> S7
  L7[L7 train!] --> L12[L12 learned optimisers]
  L9[L9 hypergradients] --> L12
  G1[G1 reward and<br/>policy factors] --> G2[G2 posterior that<br/>keeps the dynamics]
  L3[L3 stop gradient] --> G4[G4 Bellman residual<br/>as a loss]
  P16[P16 owned<br/>scalarisations] --> G5[G5 payoff gradient<br/>through beliefs]
  P16 --> G6[G6 joint update<br/>rules]
  P16 --> G7[G7 graphs with owners:<br/>what F's readers do]
  P16 --> G8[G8 entropy-regularised<br/>games]
  G1 --> G10[G10 Markov games]
  G9[G9 open games] --> G10
  T3[T3 JET on<br/>kernels, done] --> Q3[Q3 type stability<br/>as a gate, done]
  T3 --> Q23[Q23 the dispatches<br/>JET left, done]
  Q3 --> Q24[Q24 Float64 constants<br/>in Float32 paths, done]
  Q3 --> Q25[Q25 boxes behind<br/>the JET budgets, done]
  Q5[Q5 AD backend<br/>matrix, done] --> Q6[Q6 native rules for<br/>implicit adjoints]
  Q4[Q4 element type<br/>from the input, done] --> Q7[Q7 device-generic<br/>factors, done]
  Q4 --> Q19[Q19 element types on<br/>every message path, done]
  Q7 --> Q20[Q20 devices on<br/>every message path, done]
  Q19 --> Q20
  Q20 --> Q21[Q21 device tests<br/>on JLArrays 0.5, done]
  Q7 --> Q8[Q8 hardware<br/>GPU job, done]
  Q9[Q9 thread safety, done] --> Q10[Q10 parallel<br/>execution]
  Q28[Q28 small kernels<br/>without LAPACK, done] --> Q10
  Q1[Q1 the standard] --> Q11[Q11 init/solve!<br/>caches, done]
  Q11 --> Q12[Q12 allocation<br/>budgets, done]
  I2[I2 typed execution<br/>plans] --> Q16[Q16 graph compiled<br/>with Sophia]
  Q7 --> Q16
  I2 --> I35[I35 grouped kernels<br/>outside plates]
  U6[U6 data at<br/>call time] --> U1[U1 minibatches<br/>from a DataLoader]
  L20[L20 minibatch<br/>scaling] --> U1
  I32[I32 plate blocks<br/>on a GPU] --> I33[I33 batched small<br/>factorisations]
  F15a[F15a combinatorial<br/>benchmarks] --> F15[F15 implicit<br/>reasoning]
  F9a[F9a latent energy] --> F9b[F9b transformer<br/>energy]
  F9a --> F9d[F9d projected<br/>descent]
  F9c[F9c spheres] --> F9d
  F9d --> F9e[F9e lowest of N]
  F9d --> L21[L21 truncated<br/>backprop]
  L21 --> L22[L22 convergence<br/>loss]
  L22 --> L24[L24 training loop]
  F9b --> F9f[F9f EBR baseline<br/>runs]
  F9e --> F9f
  F15a --> F9f
  L24 --> F9f
  F9f --> F9[F9 energy-based<br/>reasoners baseline]
  I15 --> F36[F36 joint-embedding<br/>energy factor]
  L14[L14 NCE and<br/>absolute level] --> F36
  L14 --> L34[L34 collapse vs<br/>reference training]
  F36 --> L34
  F36 --> F37[F37 latent vs data<br/>calibration]
  F12 --> F37
  F15a --> F38[F38 masked-latent<br/>prediction baseline]
  F18[F18 frozen models<br/>exchanging beliefs] --> F39[F39 target encoder<br/>as frozen source]
```

F2 is *partial*; its present problems (circle, lemniscate, rings) suffice for F3, F4, F11 (with the D-curve added there) and L15.

**Proposed order (2026-11-11, until Daniel sets one):** of that list one thing is open, the energy
threshold of F3 (off-relation detection), which needs an energy network. The rest is done (I5, P1,
P17, P18, P19, I18, P11, I6, I19, I20, I21, and the round trip and ridge residual of F3:
[[Backlog Done 2026-11]]; the later measurements against RxInfer are in [[Benchmark against RxInfer]]).
No order is proposed for the other open rows, except the following.

**Order of the rows from PR 55 (2026-12-23).** Daniel: go through all of them, the session proposes the order.

1. **Gaussian linear algebra:** I45 (incremental QR, done 2026-12-23), then I46 (null spaces and gauges, done 2026-12-23). Closest to the existing code, with exact oracles. The later groups need their rank checks.
2. **Latent states and symmetries:** L27 (done 2026-12-24, [[Composition Experiments]] §13); F32, the first measurement of the library on the symmetry fixtures, done 2026-12-24 ([[Small Adversarial Cases for Relational Models]] §4), with F33 and F34 as its follow-ups.
3. **Switching quadratics:** I47 (done 2026-12-24, [[Composition Experiments]] §14), F30 (done 2026-12-24, [[Universal Approximation by Switching Quadratics]] §7), L31 (done 2026-12-24, [[Composition Experiments]] §15).
4. **Relations and probabilities:** F21, F20, F19 and F22, done 2026-12-24 ([[Relation and Clock Experiments]]).
5. **Diffusion clocks:** F24 and F23 (done 2026-12-24, [[Relation and Clock Experiments]] §5–§6), F25 and F26 (done 2026-12-24, §7–§8).
6. **Learned switch graphs:** L32, F31, both done (2026-12-24).
