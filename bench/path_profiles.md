# Where the three paths spend their time (Q14)

> Sources: original to this repository.

`path_profiles.jl` profiles one warm workload per path, on one thread:

- **A**, inference: one sequential sweep over a Kalman chain of 800 steps.
- **B**, an implicit relation: a DEQ with 32 states is solved and differentiated in its input and parameters by Zygote.
- **C**, learning with switches: 5 iterations of `fit_em` on a plate of 1000 regime factors.

Run it with `julia --project=bench bench/path_profiles.jl [A B C]`. It writes flat and tree profiles to
`~/.cache/lenticulum/path_profiles/`; the tables below are what it prints. Repeat it when a path changes.

Measured on 2026-12-25 with Julia 1.13.4 on a 4-core cloud machine (Xeon, 2.3 GHz), on 6bfb35c7f, while test
suites were running on the other cores. The times are therefore upper bounds. In three runs of A the shares moved
by at most 3 points; B and C ran once at full size. The packages came from the test environments of Lenticulum and ImplicitLayers,
not from `bench/Project.toml`.

| | A | B | C |
|---|---:|---:|---:|
| time of one run | 24 ms | 1.3 ms | 57 ms |
| allocated | 8.5 MiB | 1.6 MiB | 44.9 MiB |

The kinds of work were measured again on 2026-12-27 (37b34d709, after Q57, 2.1 GHz, one run):

| | A | B | C |
|---|---:|---:|---:|
| time of one run | 13.5 ms | 0.8 ms | 40 ms |
| Julia code | 49 % | 39 % | 37 % |
| allocation | 14 % | 12 % | 11 % |
| garbage collection | 10 % | 15 % | 14 % |
| types and tuples built at run time | 13 % | 15 % | 22 % |
| dynamic dispatch | 11 % | 14 % | 15 % |
| BLAS and LAPACK | 3 % | 5 % | 2 % |

The first version of this table gave garbage collection 19, 30 and 26 %. That was wrong: the script counted every allocation as a collection, because the names of Julia's allocation functions
contain `gc_` as well (LP-124, 59).

The shares are of the samples that have a frame in `lib/`; the script leaves out the others, so time that Julia spends without such a frame, compiling for example, is not in them. Each sample is counted by its innermost frame. In all three paths the numerical libraries take next to nothing, and
memory (allocation and collection) and run-time types take 36 to 47 %: at these sizes the cost is in the bookkeeping, not in the linear algebra.

## A: the sweep

The rules of the factors take 23 % (`factor_message`), the products of the other messages 16 % (`excluded_marginal`),
the comparison with the previous message 10 %. The lines with most dispatch and run-time types
are those that combine a message with the others (`messages.jl:492`, 5 to 6 %) and that call a factor's rule (`passing.jl:288` and the lines after it, 3 to 4 %).
The profile says where, not why. The store holds beliefs of any type, but the product of the messages so far has no fixed type
either, and with a typed store most of the time of that loop stays ([[blocks]], "What a typed store would save"; LP-124, 58).

## B: the implicit relation

The state Jacobian for the implicit-function rule takes 52 % (`_root_jacobian`), nearly all of it inside
Zygote. Joining the parameters into one vector takes 22 % (`_flatten_active`): it copies every array, then
copies again for each further array it appends. The root finding itself does not appear among the largest entries.

## C: EM with switches

The E-step takes 85 %: the sweep 47 %, the free energy 38 %. The joint tables of the clusters are the
largest single function (`_batch_joint`, 27 % with what it calls). The checks before the free energy cost 6 %
(`_check_energy_edges`); they look at every factor of the graph in every iteration.

## Limits

One size per path; nothing here says how the shares change with size or threads. The allocation profiler cannot name
the type of some objects and reports them as `Profile.Allocs.BufferType` (54 % of the bytes in B, 62 % in C), so
the tables by type are incomplete there; those by line are not affected. PProf.jl is not used: it would be a new dependency, and the tree profile holds
the same data.

What to do about it: Q52 (path C) in the [[Feature Backlog]]; path A is under "After Q57: the graph" below.

## After Q57 (path B)

The shares above are from before Q57. It changed two things: joining the parameters has a reverse rule of its own, and
`DenseIFT(state_ad = AutoForwardDiff())` takes the state Jacobian forward. Microseconds, best of 2000, one
thread, on the same machine, 2026-12-26:

| states | gradient of the joining, before | after | query with gradient | with `state_ad` |
|---:|---:|---:|---:|---:|
| 8 | 98 | 14 | 208 | 107 |
| 32 | 134 | 26 | 598 | 212 |
| 64 | 153 | 59 | 1346 | 635 |

The first two time columns were measured while test suites ran, the last two on an idle machine, with a slightly faster
way of joining (`vcat(parts...)`) that was taken back because Enzyme refuses it. The default stays `state_ad = nothing`,
the backend of the solve: ForwardDiff may not be loaded, and a cell need not accept dual numbers.

## After Q52 (path C)

`fit_em` with 5 iterations on the plate of path C, best of 60, one thread, interleaved runs before and after on a cloud host that also ran test suites (2026-12-27; read the ratios):

| points | before | after | allocated before | after |
|---:|---:|---:|---:|---:|
| 8 | 9.3 ms | 5.3 ms | 2.79 MB | 2.34 MB |
| 1000 | 40.6 ms | 29.7 ms | 47.1 MB | 37.4 MB |

What changed, by what it saves:

- **Loops over values without a type** now call a function per item, which costs one dispatch instead of one per line: the groups of the stacked joint (`_batch_group!`) and the replicas' energies (`_graded_replicas`, 7.7 % at 1000 points).
- `regime_covariances` joined its matrices with `cat(Q...; dims = 3)`; `reduce(hcat, Q)` and a `reshape` do the same without the splatting.
- `_check_energy_edges` looked at every factor in every iteration (5 % at 1000 points). The graph now knows from its construction whether it passes.
- `_lse` and the switch messages allocate no array per replica and state.

At 8 points 43 % of the time is still dispatch and run-time types, spread over many lines, none above 3 %: the enumeration of the assignments and the building of the one-factor cluster, which are repeated for every message although they depend on the graph only; `cluster_form` of a `RegimeFactor`,
whose type depends on the values of `learn_noise` and `output`; `_has_m_step`, which asks for the method in every iteration.

## After Q57: the graph (path A, 2026-12-28)

The sweep's dispatch at run time, and what causes it. Julia 1.13.4, one thread, a 4-core cloud machine (Xeon, 2.1 GHz),
on 5be20ccbe, nothing else running. One sequential sweep of the chain of 800 steps.

**Causes**, per message:

| what is not known when `_step!` is compiled | what is dispatched | caused by |
|---|---|---|
| the node: `g.factors` holds nodes of any factor type | its factor, rule and parameters | the graph |
| the plan: `g.emit_plans` holds values of any type | `_emit(plan, …)` | the graph |
| the message: the store holds beliefs of any type | `combine`, the residual, building the rule's inputs and calling the rule | the store |

The first two come with a list of factors of different types (I2). For the third, a throwaway patch declared the store's reads to
be a small union of the chain's three belief types: on its own the sweep's mean fell by about 2 % (two rounds each, alternating);
on top of the change below the two rounds disagreed (2 % more, 4 % less). So the store's type is the smaller part, and a typed store (I37) would not remove the dispatch.

**Changed**: the second row also copied the immutable `FactorGraph` to the heap at each call ([[graph]], "The graph is passed by
reference"); it is now a `mutable struct` with `const` fields. The dispatch itself stays. Six rounds each, alternating, of 600
sweeps of 800 steps and 4000 of 100 steps (times in ms, the mean over the rounds of each round's figure):

| steps | | minimum | median | mean | allocations | allocated |
|---:|---|---:|---:|---:|---:|---:|
| 800 | before | 9.54 | 10.73 | 11.99 | 214 714 | 8.59 MiB |
| 800 | after | 9.27 | 10.41 | 11.61 | 210 713 | 8.11 MiB |
| 100 | before | 1.01 | 1.12 | 1.27 | 25 443 | 1.08 MiB |
| 100 | after | 0.98 | 1.07 | 1.23 | 24 942 | 1.01 MiB |

About 3 % of the sweep (two earlier rounds gave 7 and 11 % on the mean at 800 steps; six rounds of `path_profiles.jl A`, best of 5,
gave 10.89 ms before and 10.49 ms after). Path C, `fit_em` with 5 iterations on 1000 points, 150 runs a round, six rounds each:
mean 31.87 ms before, 31.84 ms after, the same result.

First calls (`first_call.jl none`, `em` and `first_call_paths.jl switches`, three processes each) took the same or less, and
precompiling Lenticulum took 86 and 82 s before, 84 and 83 s after. Nothing is specialised anew: the types in every signature are the same.
