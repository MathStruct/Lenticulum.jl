#implementation

> Sources: code: `VariationalDiffusionReactantExt.jl`, [[backends]]

Forward and derivative calls share dense, typed preparation of the point, time
and optional seed. The noise predictor VJPs convert the seed to the output
element type before tracing. Reactant supports layers that preserve the input state.
Each call checks that state on ordinary Julia values first. An update raises
`ArgumentError` without becoming part of the compiled program.

The cache holds strong references to a program and its predictor for each
combination of operation, predictor and shapes. A global lock covers lookup,
insertion and clearing. Only callers of the same key wait for its compilation.
Call `clear_reactant_cache!()` to release the cache's references. In-flight calls
can finish using their existing entries, and subsequent calls can repopulate
the cache.
