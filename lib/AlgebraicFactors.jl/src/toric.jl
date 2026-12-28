"""
    ToricFactor(names::Tuple, alphabets::Tuple, A::AbstractMatrix{<:Integer};
                normalised = false, labels = nothing)

Finite potential `exp(dot(ps.η, A[:, x]))`, with one channel per name. Joint states
follow `CartesianIndices(alphabets)`: the first variable varies fastest. `A` has one
column per joint state; its rows need not be independent or contain a constant.
Parameters are `(η = zeros(size(A, 1)),)` initially (Float64); state is empty.
The normalised distributions agree exactly when `A' * (η - η′)` is constant.

States are `1:alphabets[i]`, or `labels[i]` when a tuple of unique-label vectors is
provided. Pointwise tuples and Diracs match labels by `isequal`, never by interpreting
an integer label as a position. Unlabelled categorical inputs are positional; labelled
ones must have exactly the channel's support and are reordered by label. Outgoing
categoricals use the factor's label order (`labels = nothing` for default states).

Every polarity with one unobserved channel and all others observed or latent is supported.
Missing, `nothing`, `missing`, `TrivialBelief()` and `Latent()` inputs have unit weight.
Messages exclude both the target input and its prior. Enumeration visits all
`prod(alphabets)` states; scoring also costs `size(A, 1)` per state. See [`fit_mle`](@ref)
for fitting and [`inmodel`](@ref) for positive model membership.
"""
struct ToricFactor{N,S,M,L} <: LenticulumCore.AbstractLenticulumFactor
    names::N
    alphabets::S
    A::M
    labels::L
    customlabels::Bool
    normalised::Bool
    ToricFactor(::Val{:checked}, names::N, alphabets::S, A::M, labels::L, custom, normalised) where {N,S,M,L} =
        new{N,S,M,L}(names, alphabets, A, labels, custom, normalised)
    function ToricFactor(names::Tuple, alphabets::Tuple, A::AbstractMatrix{<:Integer};
                         normalised::Bool = false, labels = nothing)
        sizes, nstates = _sizes(names, alphabets)
        size(A, 2) == nstates || throw(ArgumentError("A needs $nstates columns"))
        labs = if labels === nothing
            map(n -> collect(1:n), sizes)
        else
            labels isa Tuple && length(labels) == length(names) ||
                throw(ArgumentError("labels must be a tuple with one vector per channel"))
            all(i -> labels[i] isa AbstractVector && length(labels[i]) == sizes[i] &&
                     allunique(labels[i]), eachindex(names)) ||
                throw(ArgumentError("each label vector must have the alphabet's size and unique labels"))
            map(collect, labels)
        end
        mat = copy(A)
        new{typeof(names),typeof(sizes),typeof(mat),typeof(labs)}(
            names, sizes, mat, labs, labels !== nothing, normalised)
    end
end

function _sizes(names, alphabets)
    !isempty(names) && all(n -> n isa Symbol, names) && allunique(names) ||
        throw(ArgumentError("names must be nonempty, unique Symbols"))
    length(names) == length(alphabets) || throw(ArgumentError("one alphabet per name is required"))
    all(n -> n isa Integer && !(n isa Bool) && n > 0, alphabets) ||
        throw(ArgumentError("alphabet sizes must be positive integers"))
    try
        sizes = map(Int, alphabets)
        return sizes, foldl(Base.Checked.checked_mul, sizes; init = 1)
    catch err
        err isa Union{InexactError,OverflowError} || rethrow()
        throw(ArgumentError("joint alphabet size does not fit in Int"))
    end
end

"""
    hierarchical(names, alphabets, generators) -> Matrix{Int}

Design matrix with one block of marginal-cell indicator rows per generator, in the
supplied order. Each generator is a tuple of distinct channel names or 1-based indices.
Within a block, cells follow the generator's order, first listed variable fastest.
Columns follow `CartesianIndices(alphabets)`. Empty generators give a constant row;
an empty generator collection gives a zero-row (uniform) model. Redundant blocks are kept.
"""
function hierarchical(names::Tuple, alphabets::Tuple, generators)
    sizes, nstates = _sizes(names, alphabets)
    blocks = map(collect(generators)) do gen
        gen isa Tuple || throw(ArgumentError("each generator must be a tuple"))
        inds = map(gen) do g
            i = g isa Symbol ? findfirst(isequal(g), names) :
                g isa Integer && !(g isa Bool) ? g : nothing
            i !== nothing && 1 <= i <= length(names) ||
                throw(ArgumentError("unknown generator channel $g"))
            Int(i)
        end
        allunique(inds) || throw(ArgumentError("generator channels must be distinct"))
        inds
    end
    rows = [prod(i -> sizes[i], inds; init = 1) for inds in blocks]
    A = zeros(Int, sum(rows; init = 0), nstates)
    offset = 0
    for (inds, nrows) in zip(blocks, rows)
        dims = map(i -> sizes[i], inds)
        for (col, state) in enumerate(CartesianIndices(sizes))
            cell = LinearIndices(dims)[map(i -> state[i], inds)...]
            A[offset + cell, col] = 1
        end
        offset += nrows
    end
    return A
end

"""
    independence(names, alphabets) -> Matrix{Int}

The hierarchical design with singleton generators in channel order. For a 2×3 table
there are five rows: two indicators for the first variable, then three for the second.
"""
independence(names::Tuple, alphabets::Tuple) =
    hierarchical(names, alphabets, map(n -> (n,), names))

LenticulumCore.channels(f::ToricFactor) =
    map((n, s) -> LenticulumCore.Channel(n, s), f.names, f.alphabets)
LenticulumCore.islearnable(::ToricFactor) = true
# Unnormalised, the potential is not a distribution of its channels: learning η on observed states
# lowers −η'a_x without bound (LP-022, `vault/Energy-Based/Why Learned Relations Do Not Collapse.md`);
# `free_energy_gradient` warns.
Mycelium.learns_unnormalised(f::ToricFactor) = !f.normalised
LuxCore.initialparameters(::AbstractRNG, f::ToricFactor) = (η = zeros(size(f.A, 1)),)
LuxCore.initialstates(::AbstractRNG, ::ToricFactor) = NamedTuple()
LuxCore.parameterlength(f::ToricFactor) = size(f.A, 1)
LuxCore.statelength(::ToricFactor) = 0

function LenticulumCore.supported_polarities(f::ToricFactor)
    n = length(f.names)
    return Tuple(LenticulumCore.Polarity(NamedTuple{f.names}(ntuple(n) do i
        i == t ? LenticulumCore.Unobserved() :
        iszero(mask & (1 << (i < t ? i - 1 : i - 2))) ?
        LenticulumCore.Latent() : LenticulumCore.Observed()
    end)) for t in 1:n for mask in 0:(2^(n - 1) - 1))
end
function LenticulumCore.supports_polarity(f::ToricFactor, p::LenticulumCore.Polarity)
    keys(p) == f.names && length(LenticulumCore.unobserved_channels(p)) == 1 &&
        all(n -> p[n] isa Union{LenticulumCore.Observed,LenticulumCore.Unobserved,
                               LenticulumCore.Latent}, f.names)
end

function _logits(f, ps, T = float(eltype(ps.η)), inputs = ())
    ps.η isa AbstractVector{<:Real} && length(ps.η) == size(f.A, 1) ||
        throw(ArgumentError("ps.η must be a real vector with one entry per row of A"))
    all(isfinite, ps.η) || throw(ArgumentError("ps.η must be finite"))
    device = _first_device((ps, f.A, inputs))
    A = device === nothing ? f.A : _on_device(device, T.(f.A))
    l = float.(transpose(A) * _on_device(device, LenticulumCore._at_eltype(T, ps.η)))
    all(isfinite, l) || throw(ArgumentError("logits must be finite"))
    return l
end

function _lognormalise(l)
    m = maximum(l)
    # by sign, not `== ±Inf`, which is false for a ForwardDiff dual with partials
    isinf(m) && m < 0 && throw(ArgumentError("evidence has zero weight on every joint state"))
    (isnan(m) || isinf(m)) && throw(ArgumentError(
        "log weights are invalid: a NaN or positive-infinity entry cannot be normalised"))
    shifted = l .- m
    return shifted .- log(sum(exp, shifted))
end
_outlabels(f, i) = f.customlabels ? f.labels[i] : nothing
function _labelindex(f, i, x)
    k = findfirst(isequal(x), f.labels[i])
    k === nothing && throw(ArgumentError("unknown label $x on channel :$(f.names[i])"))
    return k
end

"""
    LenticulumCore.energy(f::ToricFactor, x::Tuple, a, y, ps, st)

Pointwise scalar energy `-dot(ps.η, a_x)` (plus log partition when normalised).
`x` contains all channel labels in channel order; `a` and `y` are unused. The shorter
`energy(f, x, ps, st)` is equivalent. Both return `(energy, st)`.
"""
function LenticulumCore.energy(f::ToricFactor, x::Tuple, a, y, ps, st)
    length(x) == length(f.names) || throw(ArgumentError("one label per channel is required"))
    inds = map(i -> _labelindex(f, i, x[i]), eachindex(f.names))
    col = LinearIndices(f.alphabets)[inds...]
    l = _logits(f, ps)
    return (f.normalised ? -_entry(_lognormalise(l), col) : -_entry(l, col), st)
end
LenticulumCore.energy(f::ToricFactor, x::Tuple, ps, st) =
    LenticulumCore.energy(f, x, nothing, nothing, ps, st)

_incoming(msgs::NamedTuple, n) = get(msgs, n, nothing)
_incoming(::Nothing, n) = nothing
function _weights(f, i, b, l)
    T = eltype(l)
    if b === nothing || b === missing || b isa Union{LenticulumCore.TrivialBelief,LenticulumCore.Latent}
        return LenticulumCore._zeros_like(l, T, f.alphabets[i])
    elseif b isa LenticulumCore.DiracBelief
        k = _labelindex(f, i, b.value)
        return [j == k ? zero(T) : T(-Inf) for j in 1:f.alphabets[i]]
    elseif b isa LenticulumCore.CategoricalBelief
        length(b.logp) == f.alphabets[i] || throw(ArgumentError("categorical alphabet size mismatch"))
        b.labels === nothing && return b.logp
        allunique(b.labels) || throw(ArgumentError("categorical labels must be unique"))
        inds = [_labelindex(f, i, x) for x in b.labels]
        return b.logp[invperm(inds)]
    end
    throw(ArgumentError("expected Dirac, categorical, or latent input on :$(f.names[i]); got $(typeof(b))"))
end

function _joint_logweights(f, msgs, l; skip = 0)
    weights = map(eachindex(f.names)) do i
        i == skip ? LenticulumCore._zeros_like(l, eltype(l), f.alphabets[i]) :
        _weights(f, i, _incoming(msgs, f.names[i]), l)
    end
    # Remove a common logit before adding evidence: even a huge constant potential
    # must not round away finite log-probabilities supplied by incoming messages.
    m = maximum(l)
    device = _device_leaf(l)
    if device !== nothing
        joint = l .- m
        grid = CartesianIndices(f.alphabets)
        for i in eachindex(weights)
            inds = [x[i] for x in grid]
            joint .+= _on_device(device, weights[i])[vec(inds)]
        end
        return joint
    end
    return [(l[k] - m) + sum(i -> weights[i][x[i]], eachindex(f.names))
            for (k, x) in enumerate(CartesianIndices(f.alphabets))]
end

"""
    Mycelium.factor_message(f::ToricFactor, target, polarity, inputs, prior, ps, st)

Exact sum-product site on `target`, integrating every other channel. `prior` and any
target entry in `inputs` are excluded. `normalised` changes only a constant and hence
does not affect the returned categorical probabilities. Returns `(belief, st)`.
"""
function Mycelium.factor_message(f::ToricFactor, target::Symbol, polarity, inputs, prior, ps, st)
    LenticulumCore.supports_polarity(f, polarity) &&
        LenticulumCore.unobserved_channels(polarity) == (target,) ||
        throw(ArgumentError("unsupported target/polarity"))
    t = findfirst(isequal(target), f.names)
    l = _logits(f, ps, LenticulumCore._compute_eltype(Float64, ps, inputs), inputs)
    joint = _joint_logweights(f, inputs, l; skip = t)
    # Shift once before marginalising so a large common logit never overflows.
    joint = _lognormalise(joint)
    device = _device_leaf(joint)
    if device !== nothing
        grid = vec(collect(CartesianIndices(f.alphabets)))
        out = _on_device(device, [Mycelium._lse(joint[findall(x -> x[t] == k, grid)]) for k in 1:f.alphabets[t]])
        return LenticulumCore.CategoricalBelief(Val(:log), _lognormalise(out), _outlabels(f, t)), st
    end
    # Grouped log-sum-exp without array mutation, so reverse-mode AD can differentiate
    # the marginalisation (AF-M2-zygote); values match the sequential accumulation.
    grid = CartesianIndices(f.alphabets)
    out = [Mycelium._lse([joint[k] for k in eachindex(joint) if grid[k][t] == j])
           for j in 1:f.alphabets[t]]
    return (LenticulumCore.CategoricalBelief(Val(:log), _lognormalise(out), _outlabels(f, t)), st)
end

_energies(f, l) = f.normalised ? -_lognormalise(l) : -l
# `isinf(v) && v < 0`, not `v == -Inf`: a ForwardDiff dual equals a number only if its partials are zero too, so the
# derivative at an observed state was 0 · Inf = NaN (found with L13). `+Inf` is no log-probability and stays visible.
_expected_energy(logq, energies) =
    _device_leaf(logq) !== nothing ? sum(ifelse.(isinf.(logq) .& (logq .< 0), zero(eltype(energies)), exp.(logq) .* energies)) :
    sum(isinf(logq[k]) && logq[k] < 0 ? zero(eltype(energies)) : exp(logq[k]) * energies[k] for k in eachindex(energies))
_shannon(logq) = _device_leaf(logq) === nothing ?
    -sum(isinf(v) && v < 0 ? zero(v) : exp(v) * v for v in logq) :
    -sum(v -> isinf(v) && v < 0 ? zero(v) : exp(v) * v, logq)

function _factor_statistics(f, msgs, ps)
    l = _logits(f, ps, LenticulumCore._compute_eltype(Float64, ps, msgs), msgs)
    logq = _lognormalise(_joint_logweights(f, msgs, l))
    return _expected_energy(logq, _energies(f, l)), _shannon(logq)
end

Mycelium.uses_cavity(::ToricFactor) = true

"""
    Mycelium.local_free_energy(f::ToricFactor, msgs, ps, st)

`E_q[energy] - H(q)` for the joint factor belief
`q ∝ exp(A'η) * prod(msgs)`. These are variable-to-factor messages, not variable
marginals. No incoming-message energy is charged. Mycelium separately adds
`sum((degree(v)-1) * H(b_v))`; adding that correction here would count it twice.
Returns a scalar and the unchanged state.
"""
function Mycelium.local_free_energy(f::ToricFactor, msgs, ps, st)
    U, H = _factor_statistics(f, msgs, ps)
    return (U - H, st)
end

"""
    ToricBelief(logq)

A frozen joint factor belief of a [`ToricFactor`](@ref): log-probabilities over the joint
states, in `CartesianIndices(alphabets)` order. Returned by `Mycelium.factor_belief` and read
by `Mycelium.belief_free_energy`, which re-scores it at the current parameters.
"""
struct ToricBelief{V<:AbstractVector}
    logq::V
end

"""
    Mycelium.factor_belief(f::ToricFactor, msgs, ps, st) -> ToricBelief
    Mycelium.belief_free_energy(f::ToricFactor, b::ToricBelief, ps, st)

The joint belief `q ∝ exp(A'η) * prod(msgs)` of `local_free_energy`, frozen, and
`E_q[energy_η] - H(q)` at that `q` for the current `η`. At the belief they were evaluated
at the two free energies agree, and the parameter derivative of the second is the envelope
gradient of the Bethe free energy (LP-020): `E_q[-a_x]` plus, when `normalised`,
`E_{p_η}[a_x]`. Holding the messages fixed instead differentiates `q` too, which is not
that gradient once the messages are not points.
"""
Mycelium.factor_belief(f::ToricFactor, msgs, ps, st) =
    ToricBelief(vec(_lognormalise(_joint_logweights(f, msgs,
        # the messages' type, as `factor_message` and `local_free_energy` do: an integer η must not
        # widen a Float32 call (LP-094 finding 8)
        _logits(f, ps, LenticulumCore._compute_eltype(Float64, ps, msgs), msgs)))))
function Mycelium.belief_free_energy(f::ToricFactor, b::ToricBelief, ps, st)
    length(b.logq) == size(f.A, 2) ||
        throw(DimensionMismatch("a ToricBelief needs one entry per joint state ($(size(f.A, 2)))"))
    return (_expected_energy(b.logq, _energies(f, _logits(f, ps,
            LenticulumCore._compute_eltype(Float64, ps, b.logq), (b.logq,)))) - _shannon(b.logq), st)
end

function Mycelium.belief_free_energies(fs::AbstractVector{<:ToricFactor}, bs::AbstractVector{<:ToricBelief}, ps, st)
    # `map` truncates vectors of different lengths; say so instead (AF-M3).
    length(fs) == length(bs) || throw(DimensionMismatch(
        "belief_free_energies needs one ToricBelief per ToricFactor ($(length(fs)) factors, $(length(bs)) beliefs)"))
    energies = map((f, b) -> first(Mycelium.belief_free_energy(f, b, ps, st)), fs, bs)
    device = isempty(bs) ? nothing : _first_device((ps, first(bs).logq))
    return _on_device(device, energies), st
end

function _game_messages(f, π, y)
    f.normalised || throw(ArgumentError("game quantities require normalised = true"))
    y === nothing && (y = NamedTuple())
    y isa NamedTuple || throw(ArgumentError("game observations must be a NamedTuple of channel beliefs or labels"))
    all(n -> n in f.names, keys(y)) || throw(ArgumentError("unknown observation channel"))
    obs = map(v -> v isa LenticulumCore.AbstractBelief || v === nothing || v === missing ||
                   v isa LenticulumCore.Latent ? v : LenticulumCore.DiracBelief(v), y)
    if π isa NamedTuple
        all(n -> n in f.names, keys(π)) || throw(ArgumentError("unknown prior channel"))
        isempty(intersect(keys(π), keys(y))) || throw(ArgumentError("prior and observation channels must be disjoint"))
        return merge(π, obs)
    elseif π === nothing || π isa LenticulumCore.TrivialBelief
        return obs
    elseif π isa LenticulumCore.AbstractBelief
        remaining = filter(n -> !(n in keys(y)), f.names)
        length(remaining) == 1 || throw(ArgumentError("a single prior needs exactly one channel omitted from y; use a NamedTuple otherwise"))
        return merge(NamedTuple{remaining}((π,)), obs)
    end
    throw(ArgumentError("prior must be a belief, NamedTuple of beliefs, or nothing"))
end

"""
    LenticulumCore.free_energy(f::ToricFactor, π, y, ps, st)
    LenticulumCore.entropy(f::ToricFactor, π, y, ps, st)

Exact scalar game quantities for `normalised = true`, using the same joint factor
belief as `local_free_energy`. `π` is a NamedTuple of incoming channel beliefs and `y`
a disjoint NamedTuple of observations (beliefs or labels). A single belief `π` is
assigned to the sole channel omitted from `y`. `nothing` supplies no evidence;
unspecified channels are summed with unit weight. Entropy is positive Shannon entropy.
"""
LenticulumCore.free_energy(f::ToricFactor, π, y, ps, st) =
    Mycelium.local_free_energy(f, _game_messages(f, π, y), ps, st)
function LenticulumCore.entropy(f::ToricFactor, π, y, ps, st)
    _, H = _factor_statistics(f, _game_messages(f, π, y), ps)
    return (H, st)
end

Adapt.@adapt_structure ToricBelief

Adapt.adapt_structure(to, f::ToricFactor) = ToricFactor(Val(:checked),
    f.names, f.alphabets, Adapt.adapt(to, f.A), f.labels, f.customlabels, f.normalised)
