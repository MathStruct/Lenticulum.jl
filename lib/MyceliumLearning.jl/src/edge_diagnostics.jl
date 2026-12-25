# ---------------------------------------------------------------------------
# What each edge of a fitted structure is worth (S5).
#
# An edge is described by the parameters without it (a zero coefficient, a switch state of weight zero). For the
# replicas i of a plate, vᵢ = Fᵢ(without) − Fᵢ(with) is what the edge gains on datum i, all else held. Usage, the
# gain where it is used, the value net of its parameters and the stability of its sign under resampling the data are
# read from v and the posterior of the switch.
#
# See `edge_diagnostics.md`.
# ---------------------------------------------------------------------------

"""
    EdgeCandidate(off; nparameters, switch = nothing, states = nothing)

An edge (or any other part) for [`edge_diagnostics`](@ref). `off` gives the parameters without it: a function of the parameter tree,
or pairs `path => value` ([`without_edge`](@ref)). `nparameters` is what the edge adds to the parameter count. If a discrete
variable says for each datum whether the edge is used, name it as `switch`, `:k` for a variable of the plate's template or `(:c, :k)` for one
inside the cluster nodes `:c`, and the `states` in which it is used.
"""
struct EdgeCandidate{F,S,T}
    off::F
    nparameters::Int
    switch::S
    states::T
end
function EdgeCandidate(off; nparameters::Integer, switch = nothing, states = nothing)
    nparameters >= 0 || throw(ArgumentError("EdgeCandidate: nparameters must not be negative"))
    (switch === nothing) == (states === nothing) || throw(ArgumentError("EdgeCandidate: give `switch` and `states` together"))
    f = off isa Pair ? (ps -> without_edge(ps, off)) : off isa Union{Tuple,AbstractVector} ? (ps -> without_edge(ps, off...)) : off
    return EdgeCandidate(f, Int(nparameters), switch, states === nothing ? nothing : collect(Int, states))
end

"""
    without_edge(ps, path => value, …) -> ps′

`ps` with the entries at the paths replaced: `without_edge(ps, (:mix, :sum, :A, :u2) => zero)` or `(:mix, :sw, :logw) => w -> [w[1], -Inf]`. A
function is applied to the old value.
"""
without_edge(ps, changes::Pair...) = foldl((p, c) -> _replace_at(p, Tuple(first(c)), last(c), first(c)), changes; init = ps)
function _replace_at(p, path::Tuple, value, whole)
    isempty(path) && return value isa Function ? value(p) : value
    p isa NamedTuple && haskey(p, first(path)) || throw(ArgumentError("without_edge: the parameters have no entry $whole"))
    return merge(p, NamedTuple{(first(path),)}((_replace_at(p[first(path)], Base.tail(path), value, whole),)))
end

"""
    EdgeDiagnostics

One edge's entry in the result of [`edge_diagnostics`](@ref), in nats:

- `usage`: the mean posterior probability that a datum uses the edge, or without a switch the share of data that it helps (`values .> 0`).
- `gain_when_used`: the mean value weighted by that probability.
- `value`: the sum of `values`, the free energy without the edge minus that with it, the other parameters held.
- `cost`: of its parameters; `net = value - cost`.
- `stability`: the share of bootstrap resamples of the data in which `net > 0`.
- `values`, `used`: per datum.
"""
struct EdgeDiagnostics{T<:AbstractFloat}
    name::Symbol
    usage::T
    gain_when_used::T
    value::T
    cost::T
    net::T
    stability::T
    values::Vector{T}
    used::Vector{T}
end
function Base.show(io::IO, d::EdgeDiagnostics)
    r(x) = round(x; sigdigits = 4)
    print(io, "EdgeDiagnostics(:", d.name, ": usage ", r(d.usage), ", gain when used ", r(d.gain_when_used), ", value ", r(d.value),
          ", net ", r(d.net), ", stability ", r(d.stability), ")")
end

"""
    edge_diagnostics(g, ps, st, edges; schedule, plate = nothing, sweeps = 2, cost = nothing,
                     resamples = 1000, rng = Xoshiro(0)) -> Vector{EdgeDiagnostics}

What each of the `edges` (pairs `name => EdgeCandidate(…)`) is worth to the fit `ps` of `g`, whose data are the replicas of a plate. An edge
that few data use may be worth more than one that all use: `usage` and `gain_when_used` keep the two apart, and
`net` and `stability` say whether to keep it.

`value` holds all other parameters. Refitting without the edge can only lower that free energy, so `value` is an
**upper bound** of what the edge gains over the refitted structure, given `ps` is a minimum with the edge: a negative `net` says prune, a
positive one is a reason to refit and compare. Two edges that can replace each other both look worthless, so remove one at a time.

`cost(nparameters, n)` is by default BIC's, ``\\tfrac p2 \\log n`` with ``n`` the number of data (the plate's weight included).
The bootstrap resamples data at fixed parameters; it does not refit. It needs separate replicas: a graph
with latent variables outside the plate is refused. On graphs with loops the free energies are Bethe's.
"""
function edge_diagnostics(g::FactorGraph, @nospecialize(ps), @nospecialize(st), edges; schedule, plate = nothing, sweeps::Int = 2,
                          cost = nothing, resamples::Int = 1000, rng::AbstractRNG = Random.Xoshiro(0))
    sweeps >= 1 || throw(ArgumentError("edge_diagnostics needs at least one sweep"))
    resamples >= 1 || throw(ArgumentError("edge_diagnostics needs at least one resample"))
    pl = Mycelium._plate(g, plate)
    energies(p) = _replica_energies(g, p, st, schedule, sweeps, plate)
    s, F = energies(ps)
    T = eltype(F); w = T(pl.weight)
    price = cost === nothing ? (p, n) -> p * log(n) / 2 : cost
    draws = [rand(rng, 1:pl.n, pl.n) for _ in 1:resamples]            # the same resamples for every edge
    return map(collect(edges)) do (name, e)
        e isa EdgeCandidate || throw(ArgumentError("edge_diagnostics: :$name needs an EdgeCandidate"))
        v = energies(e.off(ps))[2] .- F
        used = e.switch === nothing ? T.(v .> 0) : T[_switch_mass(s, g, ps, st, pl, e, i) for i in 1:pl.n]
        c = T(price(e.nparameters, w * pl.n))
        total = sum(used)
        gain = total > 0 ? sum(used .* v) / total : zero(T)
        value = w * sum(v)
        stable = count(d -> w * sum(@view v[d]) > c, draws) / T(resamples)
        EdgeDiagnostics{T}(name, total / pl.n, gain, value, c, value - c, stable, v, used)
    end
end

# the store after `sweeps` sweeps from empty messages, and each replica's free energy
function _replica_energies(g, @nospecialize(ps), @nospecialize(st), schedule, sweeps, plate)
    s = MessageStore(g)
    for _ in 1:sweeps
        _, st = sweep!(s, g, schedule, ps, st)
    end
    return s, replica_free_energies(s, g, ps, st; plate)
end

# the posterior mass of the states in which replica i uses the edge
function _switch_mass(s, g, ps, st, pl, e, i)
    if e.switch isa Symbol
        name = Mycelium.replica_name(e.switch, i)
        haskey(g.variable_index, name) || throw(ArgumentError("edge_diagnostics: plate :$(pl.name) has no variable :$(e.switch)"))
        b = marginal(s, g, g.variable_index[name])
    else
        node, v = e.switch
        b = Mycelium.cluster_marginal(s, g, Mycelium.replica_name(node, i), v, ps, st)
    end
    b isa LenticulumCore.CategoricalBelief || throw(ArgumentError("edge_diagnostics: the switch $(e.switch) is not a discrete variable"))
    p = exp.(_host(b.logp))
    all(k -> k in eachindex(p), e.states) || throw(ArgumentError("edge_diagnostics: the switch $(e.switch) has $(length(p)) states, not $(e.states)"))
    return sum(p[k] for k in e.states)
end
