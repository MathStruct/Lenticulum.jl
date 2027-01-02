#implementation

> Which factors of this package can be written to a file with `save_node` and read back with `load_node`, and which cannot. Backlog row O2.

> Sources: original to this repository. The format, the versions and the rules for registering a type are in LenticulumCore's note `lib/LenticulumCore.jl/src/portable.md`. code: `portable.jl`; tests: `test/portable_nodes.jl`.

```julia
f = GaussianFactor(2 => 3; learn_noise = true)
ps, st = LuxCore.setup(rng, f)
save_node("encoder.safetensors", f, ps, st)
n = load_node("encoder.safetensors")          # (; factor, ps, st); mmap = true maps the parameters, read-only
```

## Covered

| type | stored besides `ps` |
|---|---|
| `GaussianFactor` | sizes, channels, the (initial) covariance, the noise learning with its prior and floor |
| `GaussianPrior` | channel, mean, covariance (also `Diagonal`), the noise learning |
| `LinearConstraintFactor`, `SwitchingConstraintFactor`, `RegimeFactor` | dimensions, covariance(s), the output channel and its fixed coefficient |
| `HardConstraintFactor` | dimensions, noise |
| `SumFactor`, `SplitFactor`, `ScaleShiftFactor` | channels, weights, index sets, groups |
| `NormalGammaPrior`, `SharedNormalFactor` | the prior's belief with its rounding remainder, channels |
| `LikelihoodFactor` with a `PoissonLikelihood`, `BivariatePoissonLikelihood` or `OrdinalProbitLikelihood` | the likelihood, `A`, `b`, `x0`, the method and its settings |
| `ComposedFactor`, `TensorFactor` (LenticulumCore) of these | the members and the gradient coupling |

`WishartPrecisionPrior`, `LogNormalVariancePrior`, `NormalGammaBelief`, `Laplace` and `ExpectationPropagation` are registered because these hold them. None of these factors has a state, so `st` must be empty.

## Refused

- `NonlinearFactor` and `FunctionFactor` hold the function of the model (and a Jacobian). Build them in code; a table of named functions that a file could refer to would be possible, and is not planned.
- A `LikelihoodFactor` with a likelihood of your own, until its type is registered; it is a type and not a closure, so that is three methods.
- Factors of Mycelium: `DataFactor`, `InputFactor`, `RelayFactor`, `TableFactor`, `ClusterFactor`, `OverlayFactor`, `ExposedFactor` and `OptimiserFactor` with one of Mycelium's rules hold data or other factors and only lack a registration, which is left to Q66 (whole graphs). `PriorFactor` and `LossFactor` hold a function.

## Initialisers

`GaussianFactor`, the three constraints and `RegimeFactor` hold functions that draw the initial parameters. The file says for each whether it is the constructor's default, which is then restored, or one of your own, which is lost: the loaded factor has its parameters, and `initialparameters` throws.

Difficulty: Julia compiles a constructor's default closure twice, once for the call without any keyword and once for the call with keywords, and the two are not `===`. Both are compared. The loaded factor always gets the second, so its *type* can differ from that of `GaussianFactor(2 => 3)`; its behaviour does not.
If a default is not recognised after a change of the constructor, the test "round trip" fails, since the loaded factor then cannot draw parameters.

## What the tests compare

For random instances of every row, in `Float32` and `Float64`, read and mapped: the description, `ps` and `st` bit for bit, every message and the local free energy (for the composites the game's free energy) before and after, equal without a tolerance. One test puts a loaded prior and a loaded relation into a graph.
One test changes the integers and arrays of every registered type's description and bounds what loading may allocate (LenticulumCore's note, "Loading data that is not trusted"): a covariance or coefficient must be stored as the full matrix, since the constructors would build one from a number.
A new factor type in the table `_PORTABLE` without an instance fails a test.
