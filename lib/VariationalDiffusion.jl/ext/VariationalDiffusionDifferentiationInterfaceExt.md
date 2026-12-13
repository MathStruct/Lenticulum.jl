#implementation

> Sources: code: `VariationalDiffusionDifferentiationInterfaceExt.jl`, [[backends]]

The parameter VJP first obtains the predictor output's layout, device and
element type. Its seed is materialised as a dense array on that device with
that type before invoking DifferentiationInterface. This handles view seeds
and seeds whose type differs from the output.

The batched solver chooses Jacobian columns or rows using the backend's ADTypes
mode trait. The Reactant extension provides the same trait for its backend.
