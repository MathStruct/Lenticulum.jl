# Changelog

One section per release, entries named by package. The policy proposed for versions and deprecations is in
[Supported Release](vault/Project/Supported%20Release.md) (not yet decided). Releases before this file are
described on the [releases page](https://github.com/MathStruct/Lenticulum.jl/releases).

## Unreleased

- All packages: a proposed support matrix and an inventory of the public symbols (Q64). No code change.
- LenticulumCore: portable files have format 2: lists, arrays that are views without gaps, beliefs, the state of a
  `Xoshiro`, and arrays that an object shares with the parameters (`portable_shared`). Files of format 1 are read (Q66).
- Mycelium: `save_model` and `load_model` store a graph with its parameters and what continues a training (Q66).
- MyceliumLearning: `RunningStatistics` can be a part of a model file (Q66).
