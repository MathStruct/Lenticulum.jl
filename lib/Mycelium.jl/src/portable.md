#implementation

> Whole models in one file: a graph with its parameters and state, and what a training needs to go on (schedule, messages, rule, optimiser state, random generator). `save_model` and `load_model`, backlog row Q66.

> Sources: original to this repository. The format, its versions and the rules for registering a type are LenticulumCore's ([portable.md](../../LenticulumCore.jl/src/portable.md)). code: `portable.jl`; tests: `test/portable.jl` (graphs, schedules, messages, damaged files), Lenticulum `test/portable_models.jl` (trainings that go on in another process)

```julia
r = train!(store, g, ps, st; schedule, steps = 1000, rule, sweeps = 2, ad)
save_model("model.safetensors", g, r.ps, r.st; schedule, messages = store, rule, r.optimiser_state, settings = (; sweeps = 2), step = 1000)

m = load_model("model.safetensors")                 # (; graph, ps, st, schedule, messages, rule, optimiser_state, settings, step)
train!(m.messages, m.graph, m.ps, m.st; m.schedule, m.rule, m.optimiser_state, steps = 1000, m.settings..., ad)
```

The model alone is `save_model(path, g, ps, st)`. Everything after `st` is a **part** with a name of your choice: plain data (numbers, strings, arrays, tuples, named tuples, `Vector{Any}`), a schedule, a `MessageStore`, an update rule, a belief, a `Xoshiro`, `RunningStatistics` of stochastic EM, or a value of a type that you register.

## What is stored, and what is made again

| | stored | made again when loading |
|---|---|---|
| graph | the variables with their spaces; the nodes with factor, parameter key, freeze and message rule; the edges with direction, coupling and detach; the plates with their tables and weights | the adjacency, the indices by name, the polarities, the checks of the energies. The caches fill as in a new graph |
| schedule | the order of the tasks and the settings | the plans of a `PlateSchedule`, the levels of a `GroupedSchedule`, the spine's tables of a `ChainSchedule` |
| messages | the beliefs of both directions, the blocks of plate rows, the number of the sweep that made each, the pins | |
| `AndersonSchedule` | its memory for the one store in the same file (without a store, no memory; with two stores the schedule is refused). One AndersonSchedule within another has a memory for each | |

- **Through the builder.** A graph is put together by `GraphBuilder`, so names, ports, ties and weights are checked as for a graph made in code. A `Plate` is stored as its tables, and they are checked: each row is the same template node or edge in every replica.
- **Shared objects.** Every factor object is stored once, and the nodes point to it: replicas that share a factor share it again, which the batched messages test by identity. The same holds for rules and couplings. Tied nodes have one entry in `ps`, as in memory.
- **Shared arrays** are one array again: in `ps`, `st`, the parts and the messages, and the values of `DataFactor`s and `TableFactor`s. Other constants of factors (a covariance) come back as arrays of their own. A `Vector{Any}` in two places comes back as two lists; the arrays of numbers in them stay shared. One that contains itself is refused, and so are lists of shared lists that would become more than five million elements in the file.
- **The factors inside** a `ClusterFactor`, `OverlayFactor` or `ExposedFactor` are objects of the file with their own versions, and a migration of one finds its parameters under the cluster's key.
- **Views.** `train!` returns parameters that are views of one flat vector. They are stored as arrays and come back as `Array`s.
- `st` may name only some nodes, as `with_data` on an empty state makes it; the others come back with an empty entry.

`save_model` runs the reader before it makes the file, so what could not be read is refused while the original is still there.

## Going on with a training

The next step of `train!` depends on `g`, `ps`, `st`, the schedule (with an Anderson memory), the messages, the rule, its state, the generator where a gradient is sampled, and the data. With all of these in the file the training goes on **bit for bit** as it would have without the stop: same machine and Julia version, on the CPU.
The test does this in a new process for plates, loops, each kind of schedule with something to rebuild, `Float32`, batches from a shuffling loader, sampled gradients and stochastic EM, and shows for each that leaving out a part changes the numbers.
On another processor or Julia version the sums may round differently.

What the file does not hold, and what to do:

- **The AD backend** (`ad`) and callbacks are code: pass them again.
- **The data and the loader.** Arrays can be a part; an iterator is refused. A shuffling `MLUtils.DataLoader` moves its generator when an epoch starts, and `train!` starts one with its first step. So stop at the end of an epoch, and store the loader's `rng` (a `Xoshiro`), as the test does. A training stopped within an epoch starts a new one.
- **`remember`** keeps the messages of each point inside one call of `train!`; they start from nothing in the next call, with or without a file. With `keep_outside`, the same holds if the last batch was smaller than the plate.
- **A generator of the running task** is refused (`copy(rng)` is a `Xoshiro`), and so are `MersenneTwister` and `RandomDevice`.
- **Your own rule** (a subtype of `AbstractUpdateRule`) is a type of yours: register it with three short methods, [as a factor](../../LenticulumCore.jl/src/portable.md). Until then it is refused with that advice. The state of a rule is plain data for the rules of this package. If yours is an object, register its type as well.
- **An OhMyThreads scheduler with settings** (a number of chunks) is refused, since it belongs to a machine. `SerialScheduler()`, `DynamicScheduler()` and `StaticScheduler()` are stored by name.
- The reused messages of a `ResidualSchedule` or `GroupedSchedule` are not stored. They are a cache: the next sweep computes them again, with the same result.

## Refused

`PriorFactor` and `LossFactor` hold a function, and so do some factors of other packages; the error names the node and the function. Messages and schedules that are not of this graph, a store in two places (it would come back as two), arrays on a device.

## Files that are not trusted

LenticulumCore's rules hold: no code, no names looked up outside the registry, every size compared with the file before anything is allocated. Of its own this package checks the ids in every table (nodes, edges, plates, tasks, blocks, pins), the wiring of clusters, and that schedules and messages fit the graph.
The test replaces each of the more than fifty numbers in the description of a model in turn, cuts the file at 40 places and damages 300 copies at random: a `PortableError` or a valid model each time, and less than 200 MB allocated.

## Versions

Each type has version 1. When a factor type's version rises, its `portable_migrate` gets the parameters of each node key that reads it. Tied nodes and replicas have one entry, which is migrated once; if two objects under one key would make different parameters of it, the file is refused.

A **frozen path** (`freeze = (:W,)`) stands in the graph. If a new version of a factor renames that parameter, the migration of the factor cannot change the path, and the file is refused with the name of the node. Such a version needs a step for the graph, too.

The fixtures: `test/fixtures/model_affine1.safetensors` (a factor type of the tests at version 1, which has version 2 there) and Lenticulum's `test/fixtures/training2.safetensors` (a training in format 2, which every later version must be able to go on with).
