#implementation

> This package's types in portable files: `RunningStatistics` and its `MomentStats`, so that stochastic EM can go on after a restart. Backlog row Q66.

> Sources: original to this repository. Whole models and trainings: Mycelium's note `lib/Mycelium.jl/src/portable.md`; the format: `lib/LenticulumCore.jl/src/portable.md`. code: `portable.jl`; tests: Lenticulum `test/portable_models.jl`

`RunningStatistics` is a part of a model file like any other: `save_model(path, g, ps, st; running, …)`. Stored are the decay, the number of steps and, for each learned factor, the factor, its averaged statistics and its frozen blocks. The factor is stored again beside the graph's own, because the next step compares its fixed structure with that of the batch.
The test "stochastic EM" stops after three steps, goes on in another process and gets the same parameters and free energies bit for bit; with fresh statistics it gets others.

`train!` needs nothing from here: its rule, the rule's state and the messages belong to Mycelium. `StraightThroughFactor` holds two functions and is refused.
