# Predictor fixtures shared by the package and CUDA device tests.
const SCHED = VPSDE()
const HARDX = [Inf, 0.0]                      # x clamped, y free
const FREQ = [0.5, 1.0, 2.0, 4.0]
const MLP = Chain(Dense(10 => 32, swish), Dense(32 => 32, swish), Dense(32 => 2))
_f64(x::AbstractArray) = Float64.(x); _f64(x::NamedTuple) = map(_f64, x); _f64(x) = x
_batch_input(x, t) = vcat(x, vcat(sin.((2π .* t) .* FREQ), cos.((2π .* t) .* FREQ)) .* ones(eltype(x), 1, size(x, 2)))
const ENERGY_MLP = Chain(Dense(10 => 32, swish), Dense(32 => 32, swish), Dense(32 => 1))
