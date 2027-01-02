# ---------------------------------------------------------------------------
# Structural factors: data, priors, losses, optimisers, relays.
#
# Everything in a Lenticulum graph is a factor. That is not a slogan — it follows from
# AutoBayes Remark 24, which shows that a PRIOR must be a separate factor (with trivial
# inversion, energy -log p, zero entropy) for the composite loss to be the true variational
# free energy. Once priors are factors, data (a Dirac prior) and losses (a factor with energy
# and no inversion) are too; and once parameters can be exposed as channels (Example 3),
# optimisers are factors as well.
#
# See `factors.md` and `Everything is a Factor.md`.
# ---------------------------------------------------------------------------

"""
    local_free_energy(factor, beliefs::NamedTuple, ps, st) -> (𝐅, st)

The factor's **vector** free energy, evaluated using incoming variable-to-factor messages
(keyed by channel), as supplied by [`messages_into`](@ref), rather than variable marginals.
Methods that read these messages must implement [`uses_cavity`](@ref) as `true`.

This is the graph-level entry point corresponding to
`LenticulumCore.free_energy(factor, π, y, ps, st)`; it differs in taking *all* the factor's
channels at once rather than a prior/observation split, because in a graph there is no
distinguished split until a polarity is chosen — and the free energy is a property of the
factor, not of any one message.
"""
function local_free_energy end

local_free_energy(f, beliefs, ps, st) = throw(ArgumentError(
    "no `local_free_energy` for $(typeof(f)). Every factor in a graph must be able to \
     report its own vector free energy; see factors.md."))

"""
    uses_cavity(factor) -> Bool

Whether [`local_free_energy`](@ref) reads incoming variable-to-factor messages. Defaults to
`false`; implement as `true` for factors that use them, including those forming the Bethe
factor belief ``b_a \\propto f_a \\prod_i \\mu_{i\\to a}``.

Graph free-energy evaluation requires every edge of such a factor to carry variable-to-factor
messages (`Absorbing()` or `Bidirectional()`). An `Emitting()` edge raises `ArgumentError`;
use `Bidirectional()` if the factor also sends messages. A missing message on an edge that
can carry one is still passed as `nothing` to `local_free_energy`.
"""
uses_cavity(factor) = false

"""
    factor_belief(factor, msgs, ps, st) -> belief or nothing

The factor's own Bethe belief ``b_c \\propto f_c \\prod_i \\mu_{i\\to c}`` from its incoming messages, in
a form [`belief_free_energy`](@ref) accepts. The graph parameter gradient evaluates it once,
outside automatic differentiation, and differentiates `belief_free_energy` with it held fixed
(LP-020; `free_energy.md`, "Fixed beliefs, not fixed messages").

`nothing` (the default) means the factor has no such form. Its gradient then holds the incoming
messages fixed instead, which is the same thing when every incoming message is a point and in
general is not.
"""
factor_belief(factor, msgs, ps, st) = nothing

"""
    belief_free_energy(factor, belief, ps, st) -> (𝐅, st)

The factor's local free energy ``F_c(b, \\theta) = \\mathbb E_b[-\\log f_\\theta] - H(b)`` at a **given**
belief `b`, graded like [`local_free_energy`](@ref). At `b = factor_belief(factor, msgs, ps, st)`
the two agree. Its parameter derivative at fixed `b` is the derivative of the Bethe free energy
at a belief-propagation fixed point, by the envelope theorem, since the Bethe free energy is
stationary in the beliefs there.

Required with [`factor_belief`](@ref); there is no default.
"""
function belief_free_energy end
belief_free_energy(f, b, ps, st) = throw(ArgumentError(
    "no `belief_free_energy` for $(typeof(f)); a factor that implements `factor_belief` must implement it too"))

"""
    issink(factor) -> Bool

A factor with **no** supported polarity: it contributes energy but never sends a message.

Uses `LenticulumCore.hasnopolarity`; capped factors can answer this without a list.

Losses, monitors and pure observations are sinks. This is a third case beyond
`LenticulumCore.isunidirectional` (exactly one polarity) and bidirectional (two or more), and
it is the one that corresponds to Cruttwell et al.'s *learning-rate cap* — the lens
`(L,L') → (1,1)` that terminates a wire.
"""
issink(f) = LenticulumCore.hasnopolarity(f)

"""
    point(belief)

The value of a `DiracBelief`. Energy functions are pointwise
(`Statistical Game.md`, Definition 20), so they need a point, and only a Dirac provides one
unambiguously. Anything else throws rather than silently taking a mean.
"""
point(b::LenticulumCore.DiracBelief) = b.value
point(b) = throw(ArgumentError(
    "cannot extract a point from $(typeof(b)). Pointwise energies need a sample; draw one \
     from the belief, or use an energy that accepts a distribution."))

_polarity(names::Tuple, vals::Tuple) = LenticulumCore.Polarity(NamedTuple{names}(vals))

# =========================================================================== #
# Data
# =========================================================================== #

"""
    DataFactor(channel, value)

A clamped observation: arity one, **emitting only**, non-learnable.

This is the categorical **cup** of `Copiers Cups and Caps.md` and the ``\\rho_{in} = \\infty``
hard clamp of `Channels and Polarity.md`, and it is why `README.md`'s "training data are
variables" is refined here to *training data are factors attached to variables*: a variable
is a wire and has no content of its own, whereas data is evidence, and evidence is a factor.

Energy is `0` and entropy is `0`: a Dirac prior contributes ``-\\log p_\\pi`` which vanishes
at its own point.
"""
struct DataFactor{T} <: LenticulumCore.AbstractLenticulumFactor
    channel::Symbol
    value::T
end

LenticulumCore.channels(f::DataFactor) = (LenticulumCore.Channel(f.channel, nothing),)
LenticulumCore.supported_polarities(f::DataFactor) =
    (_polarity((f.channel,), (LenticulumCore.Unobserved(),)),)
LenticulumCore.supports_polarity(f::DataFactor, p::LenticulumCore.Polarity) =
    keys(p) == (f.channel,) && p[f.channel] isa LenticulumCore.Unobserved
LenticulumCore.islearnable(::DataFactor) = false

factor_message(f::DataFactor, ::Symbol, _, _, _, ps, st) =
    (LenticulumCore.DiracBelief(f.value), st)
# `false`, the strong zero: a data factor's energy does not widen the graph's total (P8)
local_free_energy(::DataFactor, _, ps, st) = (false, st)
local_free_energies(fs::AbstractVector{<:DataFactor}, ::NamedTuple, ps, st) = (falses(length(fs)), st)
# On blocks (a plate sweep): the points of real-vector data as one block.
function factor_messages(fs::AbstractVector{<:DataFactor}, ::Symbol, _, ::NamedTuple, ::AbstractVector, ps, st)
    v1 = first(fs).value
    v1 isa AbstractVector{<:Real} && all(f -> f.value isa AbstractVector{<:Real} && length(f.value) == length(v1), fs) ||
        return belief_block([LenticulumCore.DiracBelief(f.value) for f in fs]), st
    return PointBlock(_gather_vectors([f.value for f in fs])), st        # on a device one call for all of them (I58)
end

"""
    InputFactor(channel, index = nothing)

An observation whose value is not in the graph but given at each call, in the state tree: the entry
`(value = X,)` under the node's parameter key, which [`with_data`](@ref) writes and checks. With an
`index` the node observes column `index` of a matrix `X`, or element `index` of a vector (of vectors, of
class indices, …); without one, `X` itself. In every other respect it is a [`DataFactor`](@ref) of that value: arity
one, emitting only, not learnable, energy `0`.

In a [`plate!`](@ref), `factor!(p, :data, InputFactor(:x, i))` lets all replicas read one entry `:data`, so
a new batch is a new state and the graph, its schedules and its compiled code are used again.
"""
struct InputFactor <: LenticulumCore.AbstractLenticulumFactor
    channel::Symbol
    index::Union{Nothing,Int}
end
InputFactor(channel::Symbol) = InputFactor(channel, nothing)

LenticulumCore.channels(f::InputFactor) = (LenticulumCore.Channel(f.channel, nothing),)
LenticulumCore.supported_polarities(f::InputFactor) =
    (_polarity((f.channel,), (LenticulumCore.Unobserved(),)),)
LenticulumCore.supports_polarity(f::InputFactor, p::LenticulumCore.Polarity) =
    keys(p) == (f.channel,) && p[f.channel] isa LenticulumCore.Unobserved
LenticulumCore.islearnable(::InputFactor) = false

# The factors that observe their variable.
const _Observation = Union{DataFactor,InputFactor}

_input_entry(f::InputFactor, st) = st isa NamedTuple && haskey(st, :value) ? st.value : throw(ArgumentError(
    "an InputFactor on channel :$(f.channel) has no data; give it with `with_data(g, st; key = value)`"))
_input_item(X, ::Nothing) = X
_input_item(X::AbstractMatrix, i::Int) = X[:, i]
_input_item(X::AbstractVector, i::Int) = X[i]
# Data is a constant: no tangent reaches the state (`MyceliumChainRulesCoreExt`).
_input_value(f::InputFactor, st) = _input_item(_input_entry(f, st), f.index)

factor_message(f::InputFactor, ::Symbol, _, _, _, ps, st) =
    (LenticulumCore.DiracBelief(_input_value(f, st)), st)
local_free_energy(::InputFactor, _, ps, st) = (false, st)
local_free_energies(fs::AbstractVector{<:InputFactor}, ::NamedTuple, ps, st) = (falses(length(fs)), st)
function factor_messages(fs::AbstractVector{<:InputFactor}, ::Symbol, _, ::NamedTuple, ::AbstractVector, ps, st)
    X = _input_entry(first(fs), st)
    if X isa AbstractMatrix{<:Real} && all(f -> f.index !== nothing, fs)
        # copied, so that a caller who refills `X` does not change stored messages
        whole = length(fs) == size(X, 2) && all(((i, f),) -> f.index == i, enumerate(fs))
        return PointBlock(whole ? copy(X) : X[:, [f.index::Int for f in fs]]), st
    end
    return belief_block([LenticulumCore.DiracBelief(_input_value(f, st)) for f in fs]), st
end

# The parameter keys whose nodes read their data from the state.
_input_keys(g) = Set{Symbol}(f.params for f in g.factors if f.factor isa InputFactor)
# Whether a state holds nothing but data: what evolves (Lux state, optimiser state) is then empty.
function _only_data(g, st)
    st isa NamedTuple || return _empty_graph_state(st)
    inputs = _input_keys(g)
    return all(k -> k in inputs || _empty_graph_state(getfield(st, k)), keys(st))
end

"""
    with_data(g, st; key = X, ...) -> st′

The state `st` with the data of the [`InputFactor`](@ref)s that read `key`: `st′[key] = (value = X,)`. `X`
is a matrix with one column per index (`d × n` for a plate of `n`), a vector with one element per index, or
for nodes without an index the observed value itself. The number of columns or elements must be the largest
index, and vectors must have the dimension their variable declares; otherwise this throws.

`X` is not copied into the state. Give new data as a new array and a new state rather than by refilling `X`:
schedules that keep memory between calls compare the state by identity.

```julia
st = LuxCore.initialstates(rng, g)
for X in batches
    st = with_data(g, st; data = X)
    _, _, st, store = infer!(g, sched, ps, st)
    ps, st, opt = parameter_step(store, g, ps, st; ad, optimiser_state = opt)
end
```
"""
function with_data(g, st; data...)
    entries = map(keys(data)) do key
        nodes = [f for f in g.factors if f.params === key && f.factor isa InputFactor]
        isempty(nodes) && throw(ArgumentError(
            "with_data: no InputFactor reads :$key; the keys that take data are $(sort!(collect(_input_keys(g))))"))
        X = data[key]
        _check_input(g, key, nodes, X)
        return (value = X,)
    end
    old = st === nothing ? NamedTuple() : st
    return merge(old, NamedTuple{Tuple(keys(data))}(Tuple(entries)))
end

function _check_input(g, key, nodes, X)
    indices = [f.factor.index for f in nodes if f.factor.index !== nothing]
    if !isempty(indices)
        length(indices) == length(nodes) || throw(ArgumentError(
            "with_data: the nodes that read :$key are partly indexed; give the others a key of their own"))
        X isa Union{AbstractMatrix,AbstractVector} || throw(ArgumentError(
            "with_data: :$key is read by index, so it must be a matrix or a vector; got a $(typeof(X))"))
        minimum(indices) >= 1 || throw(ArgumentError("with_data: :$key is read at index $(minimum(indices))"))
        n = X isa AbstractMatrix ? size(X, 2) : length(X)
        n == maximum(indices) || throw(DimensionMismatch(
            "with_data: :$key has $n $(X isa AbstractMatrix ? "columns" : "elements"), but its nodes read $(maximum(indices))"))
    end
    for f in nodes, e in g.edges_of_factor[f.id]
        v = g.variables[g.edges[e].variable]
        v.space isa Integer || continue
        d = X isa AbstractMatrix && f.factor.index !== nothing ? size(X, 1) :
            (x = _input_item(X, f.factor.index); x isa AbstractVector ? length(x) : nothing)
        d === nothing || d == v.space || throw(DimensionMismatch(
            "with_data: :$key gives $d values to variable :$(v.name) of dimension $(v.space)"))
    end
    return nothing
end

# =========================================================================== #
# Prior
# =========================================================================== #

"""
    PriorFactor(channel, belief, nlogp)

A prior over one variable: emits `belief`, and charges energy `nlogp(x)` at the variable's
current point.

This is AutoBayes Remark 24 exactly: give the prior a trivial inversion, set
``l^\\pi(x) = -\\log p_\\pi(x)`` and ``H^\\pi \\equiv 0``, and the composite with a downstream
factor has the **true variational free energy** as its loss. Without a prior factor you get
an "open free energy", missing the ``-\\log p_\\pi(x)`` term.

Learnable if `nlogp` carries parameters — set `learnable = true` and implement
`initialparameters`.

`local_free_energy` takes the expectation of `nlogp` under the factor belief `belief ⋅ incoming`
exactly for Dirac and categorical beliefs. For a Gaussian belief it uses
`nlogp(mean) + tr(Λ₀ Σ)/2`, which is exact **only if `nlogp` is the negative log-density of
`belief`** (precision `Λ₀`); for any other `nlogp` it is a second-order approximation.

`uses_cavity` is `true`: use `Bidirectional()` for its edge when evaluating graph free energy.
"""
struct PriorFactor{B,E} <: LenticulumCore.AbstractLenticulumFactor
    channel::Symbol
    belief::B
    nlogp::E
    learnable::Bool
end
PriorFactor(channel, belief, nlogp; learnable::Bool = false) =
    PriorFactor(channel, belief, nlogp, learnable)

LenticulumCore.channels(f::PriorFactor) = (LenticulumCore.Channel(f.channel, nothing),)
LenticulumCore.supported_polarities(f::PriorFactor) =
    (_polarity((f.channel,), (LenticulumCore.Unobserved(),)),)
LenticulumCore.supports_polarity(f::PriorFactor, p::LenticulumCore.Polarity) =
    keys(p) == (f.channel,) && p[f.channel] isa LenticulumCore.Unobserved
LenticulumCore.islearnable(f::PriorFactor) = f.learnable

factor_message(f::PriorFactor, ::Symbol, _, _, _, ps, st) = (f.belief, st)
uses_cavity(::PriorFactor) = true
function local_free_energy(f::PriorFactor, beliefs, ps, st)
    incoming = haskey(beliefs, f.channel) ? getfield(beliefs, f.channel) : nothing
    bel = incoming === nothing ? f.belief : combine(f.belief, incoming)
    if bel isa LenticulumCore.DiracBelief
        return (f.nlogp(bel.value), st)
    elseif bel isa LenticulumCore.CategoricalBelief
        p = LenticulumCore.probabilities(bel)
        states = bel.labels === nothing ? (1:length(p)) : bel.labels
        U = sum((q = _entry(p, i); q == 0 ? zero(q) : q * f.nlogp(s)) for (i, s) in enumerate(states))
        return (U - variable_entropy(bel), st)
    elseif bel isa LenticulumCore.GaussianBelief && f.belief isa LenticulumCore.GaussianBelief
        U = f.nlogp(LenticulumCore.belief_mean(bel)) +
            LinearAlgebra.tr(f.belief.Λ * LenticulumCore.belief_cov(bel)) / 2
        return (U - variable_entropy(bel), st)
    end
    return (f.nlogp(point(bel)), st)
end

"""
    LenticulumCore.free_energy(f::PriorFactor, π, y, ps, st)
    LenticulumCore.entropy(f::PriorFactor, π, y, ps, st)

Exact scalar game quantities for a Dirac or categorical factor belief. The incoming belief is
`y[f.channel]` for a named observation, `y` for a belief, a Dirac for a point, or `π` when
`y === nothing`; it is combined with the source belief. Free energy is the finite expectation
of `nlogp` minus entropy. Both values lie in `ScalarEnergySpace()`.

Other beliefs throw: an arbitrary `nlogp` has no exact expectation interface. In particular,
this does not use the Gaussian approximation documented for `local_free_energy`.
"""
function LenticulumCore.free_energy(f::PriorFactor, π, y, ps, st)
    bel = _exact_prior_game_belief(f, π, y)
    if bel isa LenticulumCore.DiracBelief
        return (f.nlogp(bel.value), st)
    end
    p = LenticulumCore.probabilities(bel)
    states = bel.labels === nothing ? (1:length(p)) : bel.labels
    U = sum((q = _entry(p, i); q == 0 ? zero(q) : q * f.nlogp(s)) for (i, s) in enumerate(states))
    return (U - variable_entropy(bel), st)
end

function LenticulumCore.entropy(f::PriorFactor, π, y, ps, st)
    return (variable_entropy(_exact_prior_game_belief(f, π, y)), st)
end

function _exact_prior_game_belief(f::PriorFactor, π, y)
    incoming = y === nothing ? π :
               y isa NamedTuple ? get(y, f.channel, nothing) :
               y isa LenticulumCore.AbstractBelief ? y : LenticulumCore.DiracBelief(y)
    bel = incoming === nothing ? f.belief : combine(f.belief, incoming)
    bel isa Union{LenticulumCore.DiracBelief,LenticulumCore.CategoricalBelief} ||
        throw(ArgumentError("exact PriorFactor game quantities require a Dirac or categorical belief; got $(typeof(bel))"))
    return bel
end

# =========================================================================== #
# Loss
# =========================================================================== #

"""
    LossFactor(channels, loss)

A **sink**: absorbs on every channel, emits nothing, is not learnable, and contributes
`loss(values...)` as its energy.

`loss` may return a scalar **or a vector** — the latter being the multivariate energy of
`Scalar and Multivariate Energy.md`. Pair it with a non-identity `scalarisation` to control
how the vector collapses.

Note that Cruttwell et al.'s Definition 3.3 makes the *label* the loss map's parameter; here
the label is simply another absorbed channel, which is the same statement with the graph
doing the bookkeeping.
"""
struct LossFactor{L,S<:LenticulumCore.AbstractScalarisation,E,C<:Tuple{Vararg{Symbol}}} <:
       LenticulumCore.AbstractLenticulumFactor
    chans::C
    loss::L
    scalarisation::S
    energyspace::E
end
function LossFactor(chans, loss;
                    scalarisation = LenticulumCore.IdentityScalarisation(),
                    energyspace = LenticulumCore.ScalarEnergySpace())
    return LossFactor(Tuple(chans), loss, scalarisation, energyspace)
end

LenticulumCore.channels(f::LossFactor) =
    Tuple(LenticulumCore.Channel(c, nothing) for c in f.chans)
LenticulumCore.supported_polarities(::LossFactor) = ()   # a sink
LenticulumCore.supports_polarity(::LossFactor, ::LenticulumCore.Polarity) = false
LenticulumCore.islearnable(::LossFactor) = false
LenticulumCore.scalarisation(f::LossFactor) = f.scalarisation
LenticulumCore.energyspace(f::LossFactor) = f.energyspace

uses_cavity(::LossFactor) = true
local_free_energy(f::LossFactor, beliefs, ps, st) =
    (f.loss(map(c -> point(getfield(beliefs, c)), f.chans)...), st)

# =========================================================================== #
# Relay (the identity game)
# =========================================================================== #

"""
    RelayFactor(a, b)

A bidirectional pass-through: whatever arrives on one channel leaves on the other.

This is the **identity game** of AutoBayes Remark 24 — the identity lens with constantly zero
energy and entropy — and it is the sanity check that inserting a node into a graph changes
nothing. It is also the smallest factor that genuinely has two polarities, so it is what the
polarity machinery is tested against.
"""
struct RelayFactor <: LenticulumCore.AbstractLenticulumFactor
    a::Symbol
    b::Symbol
end

LenticulumCore.channels(f::RelayFactor) =
    (LenticulumCore.Channel(f.a, nothing), LenticulumCore.Channel(f.b, nothing))
function LenticulumCore.supported_polarities(f::RelayFactor)
    O, U = LenticulumCore.Observed(), LenticulumCore.Unobserved()
    return (_polarity((f.a, f.b), (O, U)), _polarity((f.a, f.b), (U, O)))
end
function LenticulumCore.supports_polarity(f::RelayFactor, p::LenticulumCore.Polarity)
    keys(p) == (f.a, f.b) || return false
    pa, pb = p[f.a], p[f.b]
    return (pa isa LenticulumCore.Observed && pb isa LenticulumCore.Unobserved) ||
           (pa isa LenticulumCore.Unobserved && pb isa LenticulumCore.Observed)
end
LenticulumCore.islearnable(::RelayFactor) = false

function factor_message(f::RelayFactor, target::Symbol, _, inputs, _, ps, st)
    src = target === f.a ? f.b : f.a
    haskey(inputs, src) || return (LenticulumCore.TrivialBelief(), st)
    return (getfield(inputs, src), st)
end
# An equality factor: zero energy, but its Bethe belief q(a)δ(a = b), with q the pooled
# incoming messages, has the entropy of q (relative to the measure on the diagonal). Without
# that −H(q) the relayed variable's extra degree is left uncounted and F rises by H(q)
# (LP-019 item 1).
uses_cavity(::RelayFactor) = true
function local_free_energy(f::RelayFactor, beliefs, ps, st)
    ms = filter(!isnothing, (get(beliefs, f.a, nothing), get(beliefs, f.b, nothing)))
    isempty(ms) && return (false, st)
    return (-variable_entropy(foldl(combine, ms)), st)
end

# =========================================================================== #
# Optimisers as reparametrisations
# =========================================================================== #

"""
    abstract type AbstractUpdateRule

A stateful parameter update: Cruttwell et al.'s Definition 3.14, a lens
``U : (S\\times P,\\ S\\times P) \\to (P, P')``.

Implement [`rule_get`](@ref) (the lens's `get`, ``U``) and [`rule_put`](@ref) (its `put`,
``U^*``).
"""
abstract type AbstractUpdateRule end

"""
    rule_get(rule, state, p)

``U(s,p)`` — the parameter value handed *down* to the factor.

For plain gradient descent and momentum this is just `p`, which makes it look like dead
weight. Nesterov is the counterexample that justifies the whole formulation: its `get` is
`p + γs`, the look-ahead point. "Evaluate the gradient at the look-ahead point" *is*
"the forward part of the optimiser lens is not the identity".
"""
function rule_get end

"""
    rule_put(rule, state, p, p̄) -> (state', p')

``U^*(s,p,p')`` — the new state and the new parameter.
"""
function rule_put end

"""
    GradientDescent(η)

`get`: `p`. `put`: `(s, p - η·p̄)`.

Cruttwell's Definition 3.11 writes `G*(p,p') = p + p'`, with the sign and step size supplied
by the *learning-rate cap* `α*(l) = -ε`. Folding `η` in here is the same map with the cap
absorbed, which is what every real optimiser API does.
"""
struct GradientDescent{T} <: AbstractUpdateRule
    η::T
end
rule_get(::GradientDescent, state, p) = p
rule_put(r::GradientDescent, state, p, p̄) = (state, p .- r.η .* p̄)

"""
    Momentum(η, γ)

`get`: `p`. `put`: `s' = γ s - η p̄`, then `p + s'`. Recovers gradient descent at `γ = 0`.

This is Cruttwell et al., Example 3.16 (arXiv:2103.01931v1), whose velocity is `v = -s`:
`v' = γ v + η p̄` and `p - v'`. Heavy-ball momentum needs `0 ≤ γ < 1`.
"""
struct Momentum{T} <: AbstractUpdateRule
    η::T
    γ::T
end
rule_get(::Momentum, state, p) = p
function rule_put(r::Momentum, state, p, p̄)
    s′ = r.γ .* state .- r.η .* p̄
    return (s′, p .+ s′)
end

"""
    Nesterov(η, γ)

`get`: `p + γ s` — **a non-trivial forward part**. `put`: as [`Momentum`](@ref).
"""
struct Nesterov{T} <: AbstractUpdateRule
    η::T
    γ::T
end
rule_get(r::Nesterov, state, p) = p .+ r.γ .* state
function rule_put(r::Nesterov, state, p, p̄)
    s′ = r.γ .* state .- r.η .* p̄
    return (s′, p .+ s′)
end

"""
    OptimiserFactor(channel, rule)

An optimiser, as a **factor attached to an exposed parameter variable**.

Cruttwell et al. present optimisers as *reparametrisations* — boxes sitting above the
parameter wire. In a factor graph a "wire" is a variable, so the box above it is a factor, and
the reparametrisation is an ordinary node. This is only possible because a factor may expose
its parameters as channels rather than hiding them in `ps`, which is exactly the move AutoBayes
Example 3 (VBEM) makes when ``\\Theta`` "migrates from the parameter space into the wire".

Bidirectional by nature: it **emits** the current parameter (`rule_get`) and **absorbs** the
update (`rule_put`). Not learnable — it *holds* state, it does not *have* parameters.
"""
struct OptimiserFactor{R<:AbstractUpdateRule} <: LenticulumCore.AbstractLenticulumFactor
    channel::Symbol
    rule::R
end

LenticulumCore.channels(f::OptimiserFactor) = (LenticulumCore.Channel(f.channel, nothing),)
LenticulumCore.supported_polarities(f::OptimiserFactor) =
    (_polarity((f.channel,), (LenticulumCore.Unobserved(),)),)
LenticulumCore.supports_polarity(f::OptimiserFactor, p::LenticulumCore.Polarity) =
    keys(p) == (f.channel,) && p[f.channel] isa LenticulumCore.Unobserved
LenticulumCore.islearnable(::OptimiserFactor) = false

"""
    optimiser_step(f::OptimiserFactor, state, p, p̄) -> (state', p')

Apply the rule. Separated from message passing because a parameter update is not a belief
message: it happens once per *training* step, whereas messages happen once per *inference*
sweep, and conflating the two schedules is a classic source of silent bugs.
"""
optimiser_step(f::OptimiserFactor, state, p, p̄) = rule_put(f.rule, state, p, p̄)

function factor_message(f::OptimiserFactor, ::Symbol, _, _, _, ps, st)
    (haskey(st, :p) && haskey(st, :state)) || throw(ArgumentError(
        "OptimiserFactor on channel :$(f.channel) requires state fields `:p` and `:state` in `st`"))
    return (LenticulumCore.DiracBelief(rule_get(f.rule, st.state, st.p)), st)
end
local_free_energy(::OptimiserFactor, _, ps, st) = (false, st)

# Game quantities for structural sources and the terminal loss. A sink has no inferred
# variables: game_y supplies all its channels as point observations.
LenticulumCore.energy(::DataFactor, x, a, y, ps, st) = (0.0, st)
LenticulumCore.energy(::InputFactor, x, a, y, ps, st) = (0.0, st)
LenticulumCore.energy(f::PriorFactor, x, a, y, ps, st) = (f.nlogp(x), st)
LenticulumCore.energy(::RelayFactor, x, a, y, ps, st) = (0.0, st)
for T in (DataFactor, InputFactor, RelayFactor)
    @eval begin
        LenticulumCore.free_energy(::$T, π, y, ps, st) = (0.0, st)
        LenticulumCore.entropy(::$T, π, y, ps, st) = (0.0, st)
    end
end
function LenticulumCore.free_energy(f::LossFactor, π, y::NamedTuple, ps, st)
    observations = map(y) do v
        v isa LenticulumCore.AbstractBelief ? v : LenticulumCore.DiracBelief(v)
    end
    return local_free_energy(f, observations, ps, st)
end
function LenticulumCore.entropy(f::LossFactor, π, y::NamedTuple, ps, st)
    F, st = LenticulumCore.free_energy(f, π, y, ps, st)
    return (zero(F), st)
end
for op in (:free_energy, :entropy)
    @eval LenticulumCore.$op(::OptimiserFactor, π, y, ps, st) = throw(ArgumentError(
        "OptimiserFactor is a stateful update rule, not a statistical game; game-level quantities are undefined"))
end

# A point, a fixed belief and a copy are their exact messages (`exact_messages`, P13).
exact_messages(::_Observation) = true
exact_messages(::PriorFactor) = true
exact_messages(::RelayFactor) = true
repeatable_messages(::Union{DataFactor,InputFactor,PriorFactor,RelayFactor}) = true

Adapt.@adapt_structure DataFactor
Adapt.@adapt_structure PriorFactor
Adapt.@adapt_structure LossFactor
Adapt.@adapt_structure OptimiserFactor
