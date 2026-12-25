# ---------------------------------------------------------------------------
# SumFactor and FunctionFactor (backlog U5): exact relations without parameters, y = Σᵢ wᵢ xᵢ and
# y = g(x). Both hand their messages and free energy to `HardConstraintFactor`: the first with fixed
# coefficients, the second with those of the local linear model of g. See `glue.md`.
# ---------------------------------------------------------------------------

"""
    SumFactor(total::Symbol, terms::Tuple{Vararg{Symbol}}, dim::Int; weights = ones)

The exact relation ``y = \\sum_i w_i x_i`` between the channel `total` (``y``) and the channels
`terms` (``x_i``), all of dimension `dim`. `weights` is a tuple with one number per term, or `:mean`
for the average. No noise and no parameters. Any one channel can be the target, so the factor also
gives a term from the total and the other terms. Messages and free energy are those of
[`HardConstraintFactor`](@ref) for this relation.

```julia
f = SumFactor(:y, (:trend, :season), 3)               # y = trend + season
m = SumFactor(:mean, (:a, :b, :c), 1; weights = :mean)
d = SumFactor(:d, (:a, :b), 1; weights = (1, -1))      # d = a − b
```
"""
struct SumFactor{names,N,W<:NTuple{N,Real}} <: LenticulumCore.AbstractLenticulumFactor
    total::Symbol
    terms::NTuple{N,Symbol}
    weights::W
    dim::Int
end
function SumFactor(total::Symbol, terms::Tuple{Vararg{Symbol}}, dim::Integer; weights = nothing)
    n = length(terms)
    n >= 1 || throw(ArgumentError("SumFactor needs at least one term"))
    allunique((total, terms...)) || throw(ArgumentError("SumFactor: the channels $((total, terms...)) are not distinct"))
    dim >= 1 || throw(ArgumentError("dim must be a positive integer; got $dim"))
    w = weights === nothing ? ntuple(_ -> 1, n) : weights === :mean ? ntuple(_ -> 1 // n, n) : weights
    w isa Tuple{Vararg{Real}} && length(w) == n ||
        throw(ArgumentError("weights must be :mean or a tuple of $n numbers; got $weights"))
    all(x -> isfinite(x) && !iszero(x), w) || throw(ArgumentError("weights must be finite and not zero; got $w"))
    return SumFactor{(total, terms...),n,typeof(w)}(total, terms, w, Int(dim))
end

# y − Σ wᵢ xᵢ = 0 as a `HardConstraintFactor` with its parameters, in the type T and on the device of `device`
function _sum_relation(f::SumFactor{names}, ::Type{T}, device) where {names,T}
    eye = Matrix{T}(LinearAlgebra.I, f.dim, f.dim)
    A = NamedTuple{names}(map(w -> _on_device(device, T(w) .* eye), (-1, f.weights...)))
    return _exact_relation(NamedTuple{names}(map(_ -> f.dim, names)), _on_device(device, zeros(T, f.dim, f.dim))), (A = A, c = _on_device(device, zeros(T, f.dim)))
end
_exact_relation(dims, Q) = HardConstraintFactor(dims, size(Q, 1), Q, nothing, nothing)

# the float type of the inputs that carry something; without any, that of the target's cavity, else Float64
function _input_eltype(inputs, prior = nothing)
    T = mapreduce(b -> _no_information(b) ? Union{} : _split_belief_eltype(b), promote_type, values(inputs); init = Union{})
    T === Union{} || return float(T)
    return _no_information(prior) ? Float64 : float(_split_belief_eltype(prior))
end

function Mycelium.factor_message(f::SumFactor{names}, target::Symbol, polarity, inputs, prior, ps, st) where {names}
    target in names || throw(ArgumentError("channel :$target is not a channel of this factor ($names)"))
    others = inputs[filter(!=(target), keys(inputs))]
    hard, hps = _sum_relation(f, _input_eltype(others, prior), _first_device((others, prior)))
    return first(Mycelium.factor_message(hard, target, polarity, inputs, prior, hps, NamedTuple())), st
end
function Mycelium.local_free_energy(f::SumFactor, msgs, ps, st)
    hard, hps = _sum_relation(f, _input_eltype(msgs), _first_device(msgs))
    return first(Mycelium.local_free_energy(hard, msgs, hps, NamedTuple())), st
end

"""
    FunctionFactor(g, nin => nout; channels = (:x, :y), method = Linearization(), jacobian = nothing, x0 = nothing)

The exact relation ``y = g(x)`` for a given function `g`: [`NonlinearFactor`](@ref) without its noise.
The arguments are that factor's. The messages use the linear model ``y = Ax + b`` of `g` around the
incoming belief on ``x`` (forwards) or the cavity, else `x0` (backwards):

- a point ``x`` gives the point ``g(x)``, exactly, and a Gaussian ``x`` the Gaussian ``\\mathcal N(Am + b, ASA^\\top)``,
  hard where that covariance is singular;
- backwards, a point ``y`` fixes ``x`` along the rows of ``A`` and says nothing along its null space.
  `method.iterations > 1` repeats this at the current posterior mean: Newton's method for ``g(x) = y``
  when `g` is invertible, Gauss–Newton for the most probable point of ``\\{x : g(x) = y\\}`` otherwise. Neither need converge from a start
  far from the solution, compared with the radius of curvature of the solution set.

Exact when `g` is affine. `method` must be a [`Linearization`](@ref): the unscented transform has an error covariance, which
would be a noise again.
Use `NonlinearFactor` when a small noise is meant: with none, a ``y`` that `g` does not reach is a
contradiction and throws. No parameters.

```julia
f = FunctionFactor(x -> [x[1] * cos(x[2]), x[1] * sin(x[2])], 2 => 2; channels = (:polar, :xy))
```
"""
struct FunctionFactor{N<:NonlinearFactor} <: LenticulumCore.AbstractLenticulumFactor
    map::N      # its noise is never read
end
function FunctionFactor(g, dims::Pair{Int,Int}; method = Linearization(), kw...)
    haskey(kw, :noise) && throw(ArgumentError("FunctionFactor has no noise; use NonlinearFactor"))
    method isa Linearization || throw(ArgumentError("FunctionFactor needs method = Linearization(...); got $(typeof(method))"))
    return FunctionFactor(NonlinearFactor(g, dims; noise = 1.0, method, kw...))
end

# y − g(x) = 0 as a `HardConstraintFactor`: −A x + y = b around (x̄, P)
function _function_relation(f::FunctionFactor, x̄, P, T)
    m = f.map
    A, b, _ = map(v -> _at_eltype(promote_type(T, eltype(v)), v), linearize(m, x̄, P))
    names = (m.in_channel, m.out_channel)
    return _exact_relation(NamedTuple{names}((m.nin, m.nout)), _zeros_like(A, eltype(A), m.nout, m.nout)), (A = NamedTuple{names}((-A, _eye(A, eltype(A), m.nout))), c = b)
end

function Mycelium.factor_message(f::FunctionFactor, target::Symbol, polarity, inputs, prior, ps, st)
    m = f.map
    target in (m.in_channel, m.out_channel) || throw(ArgumentError("channel :$target is not a channel of this FunctionFactor"))
    T = _input_eltype(inputs)
    message(x̄, P) = ((hard, hps) = _function_relation(f, x̄, P, T);
        first(Mycelium.factor_message(hard, target, polarity, inputs, prior, hps, NamedTuple())))
    if target === m.out_channel
        x̄, P = _function_expansion(m, _get(inputs, m.in_channel))
        return (x̄ === nothing ? LenticulumCore.TrivialBelief() : message(x̄, P)), st
    end
    x̄, P = _function_expansion(m, prior)
    (x̄ === nothing || _no_information(_get(inputs, m.out_channel))) && return LenticulumCore.TrivialBelief(), st
    msg = message(x̄, P)
    # without a cavity the message alone need not fix a point: the next one is the closest to the last that it allows
    for _ in 2:m.method.iterations
        x̄, P = _next_expansion(prior, msg, x̄, P)
        msg = message(x̄, P)
    end
    return msg, st
end
# the point to linearise at: the belief's moments, or `x0` when it has none (flat in some direction)
_function_expansion(m, b) = _expansion(m, _partly_flat(b) ? nothing : b)
function _next_expansion(prior, msg, x̄, P)
    post = _no_information(prior) || _partly_flat(prior) ? msg : Mycelium.combine(prior, msg)
    _partly_flat(post) || return _moments(post, length(x̄))
    # hard along H = I − DDᵀ (msg.μ lies there): move x̄ to the solution set along H only
    return post.D * (post.D' * x̄) .+ post.μ, P
end

function Mycelium.local_free_energy(f::FunctionFactor, msgs, ps, st)
    m = f.map
    x̄, P = _function_expansion(m, _get(msgs, m.in_channel))
    x̄ === nothing && throw(ArgumentError("local_free_energy: no belief on :$(m.in_channel) to linearise at"))
    hard, hps = _function_relation(f, x̄, P, _input_eltype(msgs))
    return first(Mycelium.local_free_energy(hard, msgs, hps, NamedTuple())), st
end

"""
    residual(f::FunctionFactor, x, y) -> Vector

``y - g(x)``, zero on the relation.
"""
residual(f::FunctionFactor, x, y, ps = NamedTuple()) = residual(f.map, x, y)

const _GlueFactor = Union{SumFactor,FunctionFactor}
LuxCore.initialparameters(::AbstractRNG, ::_GlueFactor) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::_GlueFactor) = NamedTuple()
LuxCore.parameterlength(::_GlueFactor) = 0
LenticulumCore.islearnable(::_GlueFactor) = false
LenticulumCore.energyspace(::_GlueFactor) = LenticulumCore.energyspace(HardConstraintFactor((x = 1,), 1))
LenticulumCore.scalarisation(::_GlueFactor) = LenticulumCore.scalarisation(HardConstraintFactor((x = 1,), 1))
Mycelium.uses_cavity(::_GlueFactor) = true
Mycelium.repeatable_messages(::_GlueFactor) = true
coupling_precision(::_GlueFactor, ps) = :hard

LenticulumCore.channels(f::SumFactor{names}) where {names} = map(n -> LenticulumCore.Channel(n, f.dim), names)
LenticulumCore.supported_polarities(::SumFactor{names}) where {names} = _one_unobserved_polarities(names)
LenticulumCore.hasnopolarity(::SumFactor) = false
LenticulumCore.isunidirectional(::SumFactor) = false
LenticulumCore.supports_polarity(::SumFactor{names}, p::LenticulumCore.Polarity) where {names} =
    Set(keys(p)) == Set(names) && length(LenticulumCore.unobserved_channels(p)) == 1 &&
    all(n -> p[n] isa Union{LenticulumCore.Unobserved,LenticulumCore.Observed,LenticulumCore.Latent}, names)
Mycelium.exact_messages(::SumFactor) = true

LenticulumCore.channels(f::FunctionFactor) = LenticulumCore.channels(f.map)
LenticulumCore.supported_polarities(f::FunctionFactor) = LenticulumCore.supported_polarities(f.map)
LenticulumCore.supports_polarity(f::FunctionFactor, p::LenticulumCore.Polarity) = LenticulumCore.supports_polarity(f.map, p)
Mycelium.message_uses_cavity(::FunctionFactor) = true
Adapt.@adapt_structure FunctionFactor
