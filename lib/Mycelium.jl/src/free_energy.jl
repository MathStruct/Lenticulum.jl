# ---------------------------------------------------------------------------
# Free energy on a graph.
#
# The Bethe free energy:
#
#     U = Σ_f U_f                                    energies add
#     H = Σ_f H_f  -  Σ_v (d_v - 1) H_v              entropies add with a counting correction
#
# On a tree with exact beliefs this is −log Z (the junction-tree factorisation); AutoBayes'
# chain rule (Theorem 23) folded along an elimination order of the tree gives the same sum.
# On a loopy graph it is the Bethe approximation. The parameter gradient is in MyceliumLearning.
#
# See `free_energy.md` and `Bethe Free Energy.md`.
# ---------------------------------------------------------------------------

"""
    counting_number(g, vid) -> Int

The counting number ``1 - d_v`` of a variable, where ``d_v`` counts its edges to
[`BeliefPropagation`](@ref) nodes, and to [`ExpectationPropagationRule`](@ref) nodes, which count the
same way. With every node on belief propagation that is the degree, and this is the Bethe
counting number.

A variable of degree 1 counts `0` (nothing to correct: only one factor mentions it). A
variable of degree 2 counts `-1` (its entropy was counted twice, so subtract one copy). And
so on.

Edges to [`MeanField`](@ref) nodes do not count: a mean-field node contributes an average energy
and no entropy, so the variable's own entropy is counted ``1 - |N_{BP}(v)|`` times, as in the
merged free energy of Riegler et al. (2013), eq. (17). A variable with mean-field neighbours only
counts `1`: its full entropy, as in naive mean field.
"""
counting_number(g::FactorGraph, vid::Int) = 1 - bp_degree(g, vid)

"""
    bp_degree(g, vid) -> Int

The number of edges from variable `vid` to [`BeliefPropagation`](@ref) and
[`ExpectationPropagationRule`](@ref) nodes, the nodes the Bethe free energy counts with an entropy.
"""
bp_degree(g::FactorGraph, vid::Int) =
    count(ei -> _cavity_rule(factornode(g, g.edges[ei].factor).rule), g.edges_of_variable[vid])

"""
    counting_numbers(g) -> NamedTuple

Every variable's counting number, keyed by name.
"""
counting_numbers(g::FactorGraph) = NamedTuple{Tuple(v.name for v in g.variables)}(
    Tuple(counting_number(g, v.id) for v in g.variables))

"""
    total_counting_number(g) -> Int

``\\sum_f 1 + \\sum_v (1 - d_v)``.

> **This equals the Euler characteristic** ``|F| + |V| - |E|``, because
> ``\\sum_v d_v = |E|``. So it is `1` exactly when the graph is a connected tree, and
> `1 - L` when it has `L` independent loops.
>
> That single integer measures how badly the Bethe bookkeeping can be wrong: on a tree the
> counting is exact, and the deficit from `1` is the number of loops the approximation has
> to pretend are not there.

With [`MeanField`](@ref) nodes the counting numbers are those of the merged free energy
([`counting_number`](@ref)), and this sum is no longer the Euler characteristic.

Asserted against [`euler_characteristic`](@ref) in the test suite, since it is the cheapest
possible check that the graph and the free-energy accounting agree.
"""
total_counting_number(g::FactorGraph) =
    nfactors(g) + sum(v -> counting_number(g, v.id), g.variables; init = 0)

"""
    variable_entropy(belief) -> Real

The entropy ``H(b_v)`` of a variable's marginal, needed for the counting correction.

Implemented only where it is unambiguous: a `DiracBelief` has entropy `0` (differential
entropy of a point mass is ``-\\infty``, but the *correction term* it contributes is zero
because a clamped variable carries no free bits — this is the convention BP uses for
observed nodes). Anything else throws rather than guess.
"""
# `false` is Julia's strong additive zero: `false + x === x` for every number type, so an entropy
# that is identically zero does not widen a Float32 or dual total (P8).
variable_entropy(::LenticulumCore.DiracBelief) = false
variable_entropy(::LenticulumCore.TrivialBelief) = false
variable_entropy(b::LenticulumCore.CategoricalBelief) =                  # Shannon entropy, 0 log 0 = 0
    _device_leaf(b.logp) === nothing ? -sum(_isimpossible(l) ? zero(l) : exp(l) * l for l in b.logp) :
    -sum(l -> _isimpossible(l) ? zero(l) : exp(l) * l, b.logp)   # a reduction on the device (LP-092)
function variable_entropy(m::LenticulumCore.MixtureBelief{<:LenticulumCore.CategoricalBelief})
    # Exact Shannon entropy of the marginalized categorical distribution
    isempty(m.components) && return false
    c1 = first(m.components)
    all(c -> _same_support(c1, c), m.components) || throw(ArgumentError("mixture components must share support"))
    w = LenticulumCore.mixture_weights(m)
    device = _first_device((w, map(c -> c.logp, m.components)))
    weights = _on_device(device, w)
    p = sum(eachindex(m.components)) do k
        view(weights, k:k) .* _on_device(device, LenticulumCore.probabilities(m.components[k]))
    end
    return -sum(LenticulumCore._plogp, p)
end
variable_entropy(b) = throw(ArgumentError(
    "no `variable_entropy` for $(typeof(b)). The Bethe counting correction needs the \
     entropy of each variable marginal; implement it for your belief representation."))

"""
    factor_free_energies(store, g, ps, st) -> (GradedEnergy, st)

Each factor's **vector** free energy ``\\mathbf{F}^f``, graded by factor name.

This is ``E_G = \\bigoplus_f E_f`` from `Scalar and Multivariate Energy.md`, realised: the
composite energy of a graph *is* the per-factor breakdown, not a number that a logger later
decomposes.

A [`BeliefPropagation`](@ref) or [`ExpectationPropagationRule`](@ref) node contributes its [`local_free_energy`](@ref) at its incoming
messages; a [`MeanField`](@ref) node its [`mean_field_energy`](@ref) at the marginals of its
variables, an average energy with no entropy (Riegler et al. 2013, eq. 17).

Throws `ArgumentError` if a factor with [`uses_cavity`](@ref) has an `Emitting()` edge:
its local free energy needs variable-to-factor messages. Use `Bidirectional()` on that edge.
Missing messages on edges that can carry them remain `nothing`.

These are the terms of the nodes the graph holds: a [`Plate`](@ref)'s weight is not in them, since it
applies after the scalarisation, in `scalar_free_energy`.
"""
function factor_free_energies(s::AbstractMessageStore, g::FactorGraph, @nospecialize(ps), @nospecialize(st))
    results, stnew = _factor_terms(s, g, ps, st)
    names = Tuple(f.name for f in g.factors)
    return LenticulumCore.GradedEnergy(NamedTuple{names}(Tuple(results))), stnew
end

# Each node's free energy, in node order, and the threaded state. A vector, not a NamedTuple:
# `scalar_free_energy` sums it without a type with one field per node (`plates.md`). A plate
# factor row whose messages are held as blocks is evaluated in one `local_free_energies` call.
function _factor_terms(s::AbstractMessageStore, g::FactorGraph, @nospecialize(ps), @nospecialize(st))
    _check_energy_edges(g)
    _check_tied_state(g, st)
    rows = _energy_rows(s, g)
    isempty(rows) || return _factor_terms_rows(s, g, ps, st, rows)
    # Each result is (energy, new state, the state read), so the write-back can skip an unchanged
    # state without looking the key up again; no array is written, for Zygote. Every factor here
    # reads the original tree, so for a key that may be shared (`params` other than the factor's
    # name) the last factor writes, changed or not, as before. The trees are read by position
    # (`passing.md`, "The trees by position").
    # `ps` is read once for all nodes (`_subtrees`), so that Zygote's backward pass stays linear (I16).
    nodes = _factor_nodes(g)
    # So are the state (`_states`; one field per stateful node was quadratic, review of I16, Codex
    # finding 3) and the store (`_local_stores`).
    locals = _local_stores(s, _node_reads(g, nodes))
    results = map(nodes, _subtrees(ps, nodes), _states(st, nodes), locals) do f, pst, stf0, sl
        psf = _factor_parameters(f, pst)
        stf = something(stf0, NamedTuple())
        Ff, stnew = f.rule isa MeanField ? mean_field_energy(f.factor, marginals_into(sl, g, f.id), psf, stf) :
                    local_free_energy(f.factor, messages_into(sl, g, f.id), psf, stf)
        (Ff, stnew, stf0)
    end
    return map(first, results), _written_states(g, st, results)
end

# The state after the factor terms' write-backs, with one `merge` (a `merge` per write was O(keys)
# each). A key is written when its factor changed the state it read, or always when the key may
# be shared; the last write wins, and a new key goes after the old ones in the order of its first
# write: what the write-backs one by one gave. Functional, for Zygote.
function _written_states(g, @nospecialize(st), results)
    st isa NamedTuple || return foldl(zip(g.factors, results); init = st) do acc, item
        f, (_, new, old) = item
        _writeback(acc, f.params, f.params === f.name ? old : nothing, new)
    end
    w = _state_writes(g, results)
    isempty(w) && return st
    return merge(st, NamedTuple{Tuple(first.(w))}(Tuple(map(p -> results[p[2]][2], w))))
end

# (key, the factor whose state is kept) per written key, in the order of the first write.
function _state_writes(g, results)
    last = Dict{Symbol,Int}(); order = Symbol[]
    for (i, (f, (_, new, old))) in enumerate(zip(g.factors, results))
        (f.params !== f.name || new !== old) || continue
        haskey(last, f.params) || push!(order, f.params)
        last[f.params] = i
    end
    return [(k, last[k]) for k in order]
end

# --- Plate weights (L20) ----------------------------------------------------------------
#
# A plate of B points with weight N/B stands for N: each scalarised term of its factors and
# variables is multiplied by the weight. The graded energies are not, as a scalarisation need not
# be linear. `nothing` when every plate has weight 1, so that such a graph takes the paths it took.
function _node_weights(g::FactorGraph)
    all(pl -> isone(pl.weight), g.plates) && return nothing
    fw, vw = fill(1//1, nfactors(g)), fill(1//1, nvariables(g))
    for pl in g.plates
        fw[vec(pl.factors)] .= pl.weight
        vw[vec(pl.variables)] .= pl.weight
    end
    return (factors = fw, variables = vw)
end
_node_weight(::Nothing, kind::Symbol, id::Int) = 1//1
_node_weight(W::NamedTuple, kind::Symbol, id::Int) = getfield(W, kind)[id]
# a strong zero stays one (P8)
_weigh(w::Rational, t) = isone(w) || t === false ? t : w * t
_weigh_terms(::Nothing, kind, nodes, terms) = terms
_weigh_terms(W::NamedTuple, kind, nodes, terms) = map((n, t) -> _weigh(_node_weight(W, kind, n.id), t), nodes, terms)
_refuse_weights(g, what) = _node_weights(g) === nothing ? nothing : throw(ArgumentError(
    "$what is not defined on a graph with a weighted plate, whose terms stand for replicas it does not hold; build it with weight 1"))

# --- Batched energies over plates (L-ADR-0010, step 2) -------------------------------

"""
    local_free_energies(factors, msgs::NamedTuple, ps, st) -> (energies::AbstractVector, st)

The [`local_free_energy`](@ref) of each of several tied replicas at once: `factors[i]` is replica
`i`'s factor, sharing the parameters `ps`, and `msgs` holds one [`BeliefBlock`](@ref) of incoming
messages per channel (or `nothing` where no message is stored). `energies[i]` must be what
`local_free_energy` returns for replica `i`. The graph free energy calls this for each plate
factor row whose messages are held as blocks. The default evaluates each replica's column; a
factor type overrides it to share the work that depends only on the parameters.
"""
function local_free_energies(factors::AbstractVector, msgs::NamedTuple, ps, st)
    out = Vector{Any}(undef, length(factors))
    for i in eachindex(factors)
        out[i], st = local_free_energy(factors[i], _column(msgs, i), ps, st)
    end
    return out, st
end

"""
    factor_beliefs(factors, msgs::NamedTuple, ps, st) -> beliefs or nothing
    belief_free_energies(factors, beliefs, ps, st) -> (energies::AbstractVector, st)

The batched forms of [`factor_belief`](@ref) and [`belief_free_energy`](@ref), for the parameter
gradient over a plate: `factor_beliefs` evaluates the replicas' factor beliefs once, outside AD,
from message blocks as in [`local_free_energies`](@ref), and `belief_free_energies` returns each
replica's free energy at them, differentiable in `ps`. The defaults go replica by replica (a
vector of `factor_belief`s, `nothing` if a replica has none). A factor type overrides both
together, with a batched belief type of its own. `nothing` from `factor_beliefs` makes the
gradient take the per-replica path, including its LP-020 warning.
"""
function factor_beliefs(factors::AbstractVector, msgs::NamedTuple, ps, st)
    bs = [factor_belief(factors[i], _column(msgs, i), ps, st) for i in eachindex(factors)]
    return any(b -> b === nothing, bs) ? nothing : bs
end
"""
    belief_free_energies(factors, beliefs, ps, st) -> (energies::AbstractVector, st)

Each replica's [`belief_free_energy`](@ref) at the beliefs [`factor_beliefs`](@ref) returned,
differentiable in `ps`; see there.
"""
belief_free_energies(factors::AbstractVector, beliefs::AbstractVector, ps, st) =
    (map((f, b) -> first(belief_free_energy(f, b, ps, st)), factors, beliefs), st)

_column(msgs::NamedTuple, i) = NamedTuple{keys(msgs)}(map(b -> b === nothing ? nothing : replica(b, i), values(msgs)))

# `_EnergyRow` is defined in `graph.jl`, before the `FactorGraph` that caches the rows.

# The rows depend on the graph and on the store's block layout only, not on its messages, so they
# are found once per layout and kept in the graph (I21: rebuilding them was 14% of `fit_em` on a
# plate of 3 000). A store with another layout (`EdgeMessages` built by hand) finds them again.
function _energy_rows(s, g::FactorGraph)
    _has_rows(s, g) || return _EnergyRow[]
    layout = s.to_factor.rows
    hit = lock(g.polarity_lock) do
        c = g.energy_rows[]
        c !== nothing && (c[1] === layout || c[1] == layout) ? c[2] : nothing
    end
    hit === nothing || return hit
    out = _find_energy_rows(s, g)
    lock(() -> (g.energy_rows[] = (layout, out)), g.polarity_lock)
    return out
end
function _find_energy_rows(s, g::FactorGraph)
    out = _EnergyRow[]
    for pl in g.plates
        F::Matrix{Int} = pl.factors
        for k in axes(F, 1)
            r = _energy_row(g, s.to_factor, F[k, :])
            r === nothing || push!(out, r)
        end
    end
    return out
end

function _energy_row(g::FactorGraph, idx::EdgeMessages, fids::Vector{Int})
    f1 = g.factors[first(fids)]
    _cavity_rule(f1.rule) || return nothing          # local free energies at incoming messages
    E1 = g.edges_of_factor[f1.id]
    rows = Int[idx.row[e] for e in E1]
    all(!=(0), rows) || return nothing
    tied = all(fid -> g.factors[fid].params === f1.params, fids)
    tied || all(fid -> !LenticulumCore.islearnable(g.factors[fid].factor), fids) || return nothing
    for (col, fid) in enumerate(fids)
        f = g.factors[fid]
        f.rule === f1.rule || return nothing
        Ei = g.edges_of_factor[fid]
        length(Ei) == length(E1) || return nothing
        for j in eachindex(Ei)
            e = g.edges[Ei[j]]
            idx.row[Ei[j]] == rows[j] && idx.col[Ei[j]] == col && !e.detach &&
                e.channel === g.edges[E1[j]].channel || return nothing
        end
    end
    return _EnergyRow(fids, Tuple(g.edges[e].channel for e in E1), rows, tied ? nothing : [g.factors[i].params for i in fids])
end

# The row's incoming messages as blocks, or `nothing` when a row of edges is partly filled.
function _row_messages(s, row::_EnergyRow)
    bs = map(r -> _row_block(s.to_factor, r), row.rows)
    any(b -> b === missing, bs) && return nothing
    return NamedTuple{row.channels}(Tuple(bs))
end

# The rows' energies in one call each and the other nodes' one by one. With `scalar = true` the
# result is the sum of the scalarised terms instead of the vector. A row's key is stateless when
# tied (`_check_tied_state`), and its state is set once.
function _factor_terms_rows(s, g, @nospecialize(ps), @nospecialize(st), rows; scalar::Bool = false)
    ps = _indexed(ps)
    # Keep scalar write-backs functional for Zygote, including when a factor adds a missing key.
    st = scalar ? _indexed(st) : _statebuffer(st)
    results = scalar ? nothing : Vector{Any}(nothing, nfactors(g))
    covered = falses(nfactors(g))
    total = false                                 # the strong zero: the sum keeps the terms' type (P8)
    W = _node_weights(g)                          # used by the scalar sum only
    for row in rows
        msgs = _row_messages(s, row)
        msgs === nothing && continue
        f1 = g.factors[first(row.fids)]
        trees = _group_trees(f1, row.keys, ps, st)
        trees === nothing && continue                # untied with parameters or state: node by node
        psf, stf0, stf = trees
        factors = identity.([g.factors[i].factor for i in row.fids])
        if scalar
            Fr, stf = _row_scalar_energy(factors, msgs, psf, stf)
            row.keys === nothing || _empty_graph_state(stf) || continue
            total += _weigh(_node_weight(W, :factors, first(row.fids)), Fr)
        else
            E, stf = _row_energies(factors, msgs, psf, stf)
            row.keys === nothing || _empty_graph_state(stf) || continue
            for (i, fid) in enumerate(row.fids)
                results[fid] = E[i]
            end
        end
        _mark!(covered, row.fids)
        st = _group_writeback(st, f1, row.keys, stf0, stf)
    end
    for f in g.factors
        covered[f.id] && continue
        psf = _factor_parameters(f, _subtree(ps, f.params))
        stf0 = _stored(st, f.params); stf = something(stf0, NamedTuple())
        Ff, stf = f.rule isa MeanField ? mean_field_energy(f.factor, marginals_into(s, g, f.id), psf, stf) :
                  local_free_energy(f.factor, messages_into(s, g, f.id), psf, stf)
        scalar ? (total += _weigh(_node_weight(W, :factors, f.id), LenticulumCore.scalarise(LenticulumCore.scalarisation(f.factor), Ff))) : (results[f.id] = Ff)
        st = _writeback(st, f.params, stf0, stf)
    end
    return scalar ? total : results, _tree(st)
end

# A row's energies, one per replica, checked for their number.
function _row_energies(factors, msgs, ps, st)
    E, st = local_free_energies(factors, msgs, ps, st)
    length(E) == length(factors) || throw(ArgumentError(
        "local_free_energies of $(nameof(typeof(first(factors)))) returned $(length(E)) energies for $(length(factors)) replicas"))
    return E, st
end

# A row's scalarised free energy, `(F, st)`. Reverse-mode AD runs through `_columns_scalar` instead
# (`rrule` in `MyceliumChainRulesCoreExt`), since the factors' batched code mutates (P20).
function _row_scalar_energy(factors, msgs, ps, st)
    E, st = _row_energies(factors, msgs, ps, st)
    return _row_scalar(factors, E), st
end

# The same sum replica by replica, from the row's columns `cols[i] = _column(msgs, i)`, each with
# the incoming state (a row's state is empty). What reverse-mode AD differentiates.
_columns_scalar(factors, cols, ps, st) =
    sum(map((f, m) -> LenticulumCore.scalarise(LenticulumCore.scalarisation(f), first(local_free_energy(f, m, ps, st))), factors, cols))

# Marks `ids` as done in a mask of covered nodes. A separate function so that it can be marked
# `@non_differentiable` (`MyceliumChainRulesCoreExt`): Zygote refuses the mutation otherwise,
# although the mask carries no gradient (P20).
_mark!(mask::BitVector, ids) = (mask[ids] .= true; mask)

# The sum of a row's scalarised energies; `factors` concretely typed, so this compiles per type.
# `sum(map(...))`, not `sum(f, itr; init)`: ChainRules has no rule for the keyword, so Zygote
# failed here (P20). A row has at least one factor, so the sum needs no `init`.
_row_scalar(factors::AbstractVector, E::AbstractVector) =
    sum(map((f, e) -> LenticulumCore.scalarise(LenticulumCore.scalarisation(f), e), factors, E))

# The variable terms of a plate's variable rows in one block operation each: the marginal block
# (the combine of the rows of to-variable messages) and its entropies. Returns the total and the
# variables it covered; a row with a pinned variable, a detached edge, a partly filled row,
# or edges outside block rows is left to the per-variable path.
function _variable_terms_rows(s, g)
    total, done = false, falses(nvariables(g))
    _has_rows(s, g) || return total, done
    bp = BitVector([_cavity_rule(f.rule) for f in g.factors])
    for pl in g.plates
        V::Matrix{Int} = pl.variables
        for k in axes(V, 1)
            vids = V[k, :]
            t = _variable_row_term(s, g, s.to_variable, bp, vids)
            t === nothing && continue
            total += _weigh(pl.weight, t)
            _mark!(done, vids)
        end
    end
    return total, done
end

# The edges of every variable of the row in the same block rows, replica i in column i, so that
# they also have one counting number (their factors are in the same factor rows).
function _variable_row_term(s, g::FactorGraph, idx::EdgeMessages, bp::BitVector, vids::Vector{Int})
    isempty(s.pins) || any(v -> _pin(s, v) !== nothing, vids) && return nothing
    E1 = g.edges_of_variable[first(vids)]
    rows = Int[idx.row[e] for e in E1]
    all(!=(0), rows) || return nothing
    for (i, v) in enumerate(vids)
        Ei = g.edges_of_variable[v]
        length(Ei) == length(E1) || return nothing
        for j in eachindex(Ei)
            e = g.edges[Ei[j]]
            idx.row[Ei[j]] == rows[j] && idx.col[Ei[j]] == i && !e.detach && bp[e.factor] == bp[g.edges[E1[j]].factor] ||
                return nothing
        end
    end
    c = counting_number(g, first(vids))
    c == 0 && return false
    acc, nhard = TrivialBlock(length(vids)), 0
    for r in rows
        b = _row_block(idx, r)
        b === nothing && continue
        b === missing && return nothing
        # two rows with exact directions need the overlap term (I26): the per-variable path
        b isa VectorBlock && any(x -> _hard_basis(x) !== nothing, b.beliefs) && (nhard += 1) >= 2 && return nothing
        acc = combine_blocks(acc, b)
    end
    return c * sum(-, _block_entropies(acc))
end

# The entropy of each column, `variable_entropy` of its belief; one evaluation for a shared precision.
_block_entropies(b::PointBlock) = falses(nreplicas(b))
_block_entropies(b::TrivialBlock) = falses(nreplicas(b))
function _block_entropies(b::GaussianBlock)
    _shared(b) && all(==(b.improper[1]), b.improper) && return fill(variable_entropy(replica(b, 1)), nreplicas(b))
    return [variable_entropy(replica(b, i)) for i in 1:nreplicas(b)]
end
_categorical_plogp(l) = _isimpossible(l) ? zero(l) : exp(l) * l
_block_entropies(b::CategoricalBlock) = vec(-sum(_categorical_plogp.(b.logp); dims = 1))
_block_entropies(b::BeliefBlock) = [variable_entropy(replica(b, i)) for i in 1:nreplicas(b)]

# The gradient's scalar for a plate row on batched beliefs: the replicas' scalarised free energies.
function _beliefs_scalar(ps, factors, beliefs, st)
    E, _ = belief_free_energies(factors, beliefs, ps, st)
    return sum(map((f, e) -> LenticulumCore.scalarise(LenticulumCore.scalarisation(f), e), factors, E))
end

"""
    messages_into(store, g, fid) -> NamedTuple

The **incoming messages** ``\\mu_{i \\to a}`` of each variable this factor touches, keyed by
channel. `nothing` when no message is stored, including on edges that cannot carry one.
[`factor_free_energies`](@ref) rejects such edge directions for factors with
[`uses_cavity`](@ref); it does not reject a missing message on a permitted edge.

> [!warning] These are messages, not marginals — and the difference is the whole formula
> The Bethe factor belief is ``b_a \\propto f_a \\prod_{i \\in a}\\mu_{i\\to a}``: the
> factor's own potential times the messages *into* it. Using the variable marginals instead
> would multiply in the factor's own outgoing message as well, counting its evidence twice.
>
> An earlier version of this file did exactly that. It was invisible until a factor with a
> non-trivial entropy existed to expose it — see `free_energy.md` §7.
"""
function messages_into(s::AbstractMessageStore, g::FactorGraph, fid::Int)
    chans = Tuple(g.edges[ei].channel for ei in g.edges_of_factor[fid])
    vals = Tuple(
        (b = _belief(s.to_factor, ei); b === nothing ? nothing :
            g.edges[ei].detach ? LenticulumCore.stop_gradient(b) : b)
        for ei in g.edges_of_factor[fid]
    )
    return NamedTuple{chans}(vals)
end

"""
    marginals_into(store, g, fid) -> NamedTuple

The current **marginals** of the variables a factor touches, keyed by channel: what a
[`MeanField`](@ref) node reads, both for its messages and for its [`mean_field_energy`](@ref).
Contrast [`messages_into`](@ref), the cavity messages a belief-propagation node reads.
"""
function marginals_into(s::AbstractMessageStore, g::FactorGraph, fid::Int)
    chans = Tuple(g.edges[ei].channel for ei in g.edges_of_factor[fid])
    return NamedTuple{chans}(Tuple(marginal(s, g, g.edges[ei].variable) for ei in g.edges_of_factor[fid]))
end

# --- The store read once per node (I16; `passing.md`, "The backward pass by key") ---------------
#
# Under Zygote, a read of one message from the store gives a cotangent as long as the store, and
# the reads of all nodes are added up: O(nodes × edges). The free energy therefore reads the store
# once, into a small store per node holding only the messages that node reads (`_local_stores`),
# and each node's term is computed from its own; the `rrule` (`MyceliumChainRulesCoreExt`) writes
# the nodes' cotangents back into one cotangent of the store, O(edges). The per-node code
# (`messages_into`, `marginals_into`, `marginal`, `_hard_overlap`) is the same code on either store.

# Some messages of one direction, `msgs[j]` the message of edge `edges[j]` (or `nothing`).
struct _EdgeSlice{V<:AbstractVector}
    edges::Vector{Int}
    msgs::V
end
Base.getindex(sl::_EdgeSlice, ei::Int) = sl.msgs[_slice_slot(sl.edges, ei)]
_isset(sl::_EdgeSlice, ei::Int) = sl[ei] !== nothing
function _slice_slot(edges::Vector{Int}, ei::Int)
    j = findfirst(==(ei), edges)
    j === nothing && throw(ArgumentError("edge $ei is not in this node's local store"))
    return j
end

# The messages one node reads, and the pins of its variables (`pins[k]` that of `vids[k]`, or `nothing`).
struct _LocalStore{A<:_EdgeSlice,B<:_EdgeSlice,P<:AbstractVector} <: AbstractMessageStore
    to_variable::A
    to_factor::B
    vids::Vector{Int}
    pins::P
end
_pin(s::_LocalStore, vid::Int) = (k = isempty(s.pins) ? 0 : _slot_of(s.vids, vid); k == 0 ? nothing : s.pins[k])
_slot_of(v::Vector{Int}, x::Int) = something(findfirst(==(x), v), 0)

# What each node reads: (edges read to the factor, edges read to the variable, variables whose pin is
# read). A belief-propagation node reads its incoming messages; a mean-field node the marginals of
# its variables; a variable its marginal and its incoming messages.
function _factor_reads(g, f)
    f.rule isa MeanField || return (g.edges_of_factor[f.id], Int[], Int[])
    vids = unique!([g.edges[ei].variable for ei in g.edges_of_factor[f.id]])
    return (Int[], reduce(vcat, (g.edges_of_variable[v] for v in vids); init = Int[]), vids)
end
# A variable of degree 1 counts 0 and reads nothing (`_variable_term`).
_variable_reads(g, v) = counting_number(g, v.id) == 0 ? (Int[], Int[], Int[]) : (Int[], g.edges_of_variable[v.id], [v.id])
_node_reads(g, nodes) = [_factor_reads(g, f) for f in nodes]
_variable_reads_of(g, vs) = [_variable_reads(g, v) for v in vs]
_remaining_variables(g, done) = [v for v in g.variables if !done[v.id]]

# One local store per read, `reads[j] = (to_factor edges, to_variable edges, vids)`. The messages go
# through `_local_messages`, whose `rrule` scatters their cotangents back; the pins are read here, by
# code Zygote differentiates itself: it keeps a `Dict`'s cotangent in its own context, out of reach of
# an `rrule` (a pin set inside AD lost its gradient otherwise; review of I16, Codex finding 1).
_local_stores(s::AbstractMessageStore, reads) =
    map((m, p, r) -> _LocalStore(m[1], m[2], r[3], p), _local_messages(s, reads), _local_pins(s, reads), reads)
_local_messages(s::MessageStore, reads) = _message_slices(s, reads)
_message_slices(s, reads) =
    Any[(_EdgeSlice(tv, Any[s.to_variable[e] for e in tv]), _EdgeSlice(tf, Any[s.to_factor[e] for e in tf]))
        for (tf, tv, _) in reads]
# Where no rule applies (another store here, a tree other than a `NamedTuple` in `_subtrees` and
# `_states`), Zygote differentiates the code itself, which it can through `map` but not through a typed
# comprehension (it writes). The typed forms are kept where a rule applies: `map` gives vectors of
# varying element types, and the free energy without AD took 1.8 times as long.
_local_messages(s::AbstractMessageStore, reads) =
    map(r -> (_EdgeSlice(r[2], map(e -> s.to_variable[e], r[2])), _EdgeSlice(r[1], map(e -> s.to_factor[e], r[1]))), reads)
# `map`: a typed comprehension writes, which Zygote refuses. A store without pins (the usual case) gives
# every node the same empty vector, which `_pin` reads as no pin.
_local_pins(s::AbstractMessageStore, reads) = _has_pins(s) ? map(r -> map(v -> _pin(s, v), r[3]), reads) : _no_pins(reads)
_has_pins(s::MessageStore) = !isempty(s.pins)
_has_pins(s::AbstractMessageStore) = true
_no_pins(reads) = (none = Any[]; Any[none for _ in reads])

# `acc + terms[1] + terms[2] + …` from the left, as the loops it replaces added them (`sum` is
# pairwise and changed Float32 values; review of I16, Codex finding 2). Its `rrule` hands each term
# the cotangent of the sum: a loop that indexes `terms` gave a cotangent as long as `terms` per index.
function _sum_onto(acc, terms)
    for t in terms
        acc += t
    end
    return acc
end

"""
    variable_free_energy(belief) -> Real

``F_v = -H(b_v)``. A variable has no energy of its own — it is a wire, not a node with a
potential — so its free energy is *minus* its entropy.

The Bethe free energy is ``F_\\beta = \\sum_\\alpha c_\\alpha F_\\alpha`` over factors and variables, with
``c_f = 1`` and ``c_v = 1 - d_v``. Because ``F_v = -H_v``, the variable term is
``\\sum_v (1-d_v)(-H_v) = +\\sum_v (d_v - 1)H_v``: it adds back the entropy that the factor terms
subtracted ``d_v`` times. (The sign matters only once a belief has non-zero entropy; see
`free_energy.md` §6.)
"""
variable_free_energy(b) = _negate(variable_entropy(b))
# `-false` is the Int 0, which would lose the strong zero of a point's entropy (P8, P30)
_negate(h) = -h
_negate(h::Bool) = h ? -1 : false

"""
    variable_corrections(store, g) -> GradedEnergy

The per-variable counting terms ``c_v F_v = (1 - d_v)\\,(-H(b_v))``, graded by variable name, with
``d_v`` counting belief-propagation neighbours only ([`counting_number`](@ref)). As in
[`factor_free_energies`](@ref), without the weight of a [`Plate`](@ref).
"""
function variable_corrections(s::MessageStore, g::FactorGraph)
    names = Tuple(v.name for v in g.variables)
    vals = Tuple(_variable_term(s, g, v.id) for v in g.variables)
    return LenticulumCore.GradedEnergy(NamedTuple{names}(vals))
end

# A variable of degree 1 counts 0, so its entropy is not needed, and is not evaluated: its
# marginal may be one with no entropy in closed form, such as a Gaussian mixture.
function _variable_term(s, g, vid)
    c = counting_number(g, vid)
    c == 0 && return false
    h = variable_free_energy(marginal(s, g, vid))
    t = h === false ? false : c * h   # an Int count times a strong zero is an Int 0 (P30)
    _pin(s, vid) === nothing || return t
    o = _hard_overlap(s, g, vid)
    return o === false ? t : t + o
end

# I26: the finite part of the Bethe free energy where exact messages meet. Every term of the
# graph measures entropy relative to Lebesgue measure on its own support (`variable_entropy` is
# `support_entropy`; a factor substitutes its cavity's hard directions out). That is the
# ε → 0 limit of the graph with noise ε on its exact relations only if the dropped divergent
# parts cancel, and at a variable where p ≥ 2 messages are hard (orthonormal bases Bᵢ of their
# hard directions) they leave
#
#     −½ [ (p − 1) log det G − Σᵢ log det G₋ᵢ ],     G = BᵀB,  B = [B₁ … B_p],
#
# G₋ᵢ the Gram matrix without Bᵢ (for two scalar projections at an angle θ: −log sin θ). Points
# are clamps, not limits, and carry no divergent part: they are not counted. Only the messages
# of belief-propagation nodes, the nodes the counting numbers count. `false` when p < 2.
# Derivation: `free_energy.md`, "Exact messages that meet at a variable".
function _hard_overlap(s, g, vid)
    Bs = ()
    for ei in g.edges_of_variable[vid]
        _cavity_rule(factornode(g, g.edges[ei].factor).rule) || continue
        b = _belief(s.to_variable, ei)
        b === nothing && continue
        B = _hard_basis(b)
        B === nothing && continue
        Bs = (Bs..., g.edges[ei].detach ? LenticulumCore.stop_gradient(B) : B)
    end
    length(Bs) < 2 && return false
    return _overlap_of_bases(Bs, g.variables[vid].name)
end

# A function of its own: `Bs` is rebound in the loop above, and a closure over it there is boxed,
# which Zygote cannot accumulate a cotangent for (review of I26, Codex finding 3).
function _overlap_of_bases(Bs::Tuple, name)
    p = length(Bs)
    G = _gram_logdet(reduce(hcat, Bs), name)
    Gi = sum(i -> _gram_logdet(reduce(hcat, Bs[[j for j in 1:p if j != i]]), name), 1:p)
    return -((p - 1) * G - Gi) / 2
end

_hard_basis(b) = nothing
function _hard_basis(b::LenticulumCore.ExtendedGaussian)
    H = LenticulumCore.hard_directions(b)
    return size(H, 2) == 0 ? nothing : H
end

# log det BᵀB = 2 Σ log σᵢ(B) for B with orthonormal blocks, from the singular values of B rather
# than the eigenvalues of BᵀB, which square them: two independent directions at an angle t have
# σ_min ≈ t/√2, and BᵀB's eigenvalue t²/2 fell below the rank tolerance at t = 1e-7 (review of I26,
# Codex finding 1). Singular, two messages exact along a common direction, the free energy is
# infinite (δ(0)). B may carry derivatives (P4): the SVD is of the values, and full column rank, an
# open condition, moves Σ log σᵢ by tr(B⁺Δ), Δ the tangent of B (as `HardConstraintFactor`'s
# ½ log det(G̃G̃ᵀ)).
function _gram_logdet(B, name)
    U0, S0, V0, _ = LenticulumCore._value_svd(B)
    w = size(B, 2)
    tol = maximum(size(B)) * eps(float(eltype(S0))) * LenticulumCore._scale(S0)
    (length(S0) == w && minimum(S0) > tol) || throw(ArgumentError(
        "variable $name: its incoming messages are exact along a common direction (the smallest \
         singular value of their stacked hard directions is $(length(S0) == w ? minimum(S0) : 0)); \
         the free energy is infinite"))
    Bp = V0 * (U0[:, 1:w]' ./ S0)                            # B⁺ at the value
    return 2 * (LenticulumCore._logsum(S0) + sum(Bp' .* LenticulumCore._tangent(B)))
end

"""
    bethe_free_energy(store, g, ps, st) -> (GradedEnergy, st)

The graph free energy, graded into `(factors = …, variables = …)`:

```math
\\mathbf{F}_{\\text{Bethe}} = \\bigoplus_f \\mathbf{F}^f \\ \\oplus\\ \\bigoplus_v (1-d_v)\\,(-\\mathbf{H}^v)
```

**Exact on a tree.** On a loopy graph it is the Bethe approximation, whose stationary points
are exactly the fixed points of loopy belief propagation (Yedidia–Freeman–Weiss) — so running
BP and minimising this quantity are the same activity, which is a genuinely useful thing to
know when the two appear to disagree.

**With [`MeanField`](@ref) nodes** it is the merged free energy of Riegler et al. (2013), eq. (17):
mean-field nodes contribute [`mean_field_energy`](@ref) and the variable counting numbers
count belief-propagation neighbours only. Its stationary points are the fixed points of the
hybrid message passing (their Theorem 2). When the belief-propagation part is a forest and the
mean-field nodes split it into independent clusters, with no mean-field node at two variables
of one cluster, it is ``\\mathrm{KL}(q \\| p) - \\log Z``
for the factorised ``q``, an upper bound on ``-\\log Z``. Otherwise it can be lower.

Contrast [`chain_free_energy`](@ref), which follows AutoBayes Theorem 23 literally and is
**schedule-dependent**.

Uses [`factor_free_energies`](@ref), including its cavity edge-direction check. A graph with a
weighted [`Plate`](@ref) is refused: its scalar is `scalar_free_energy`, its nodes' own terms are
[`factor_free_energies`](@ref) and [`variable_corrections`](@ref).
"""
function bethe_free_energy(s::MessageStore, g::FactorGraph, @nospecialize(ps), @nospecialize(st))
    _refuse_weights(g, "the graded Bethe free energy")
    F, st = factor_free_energies(s, g, ps, st)
    V = variable_corrections(s, g)
    return LenticulumCore.GradedEnergy((; factors = F, variables = V)), st
end

"""
    chain_free_energy(Fs) -> GradedEnergy

AutoBayes Theorem 23 applied along a linear order:
``\\mathbf{F}^{dc} = (\\mathbb{E}[\\mathbf{F}^c],\\ \\mathbf{F}^d)`` folded right to left.

`Fs` is the ordered vector of per-factor vector free energies. Uses
`LenticulumCore.compose_free_energy`, so the nesting matches what
`Composition of Statistical Games.md` describes.

> [!warning] This is schedule-dependent and Bethe is not
> Theorem 23's recursion refers to "downstream", which on a graph is a property of the
> *message order*, not of the wiring. Two different schedules give two different
> decompositions of the same total. Bethe's form has no order in it at all.
>
> They agree when every belief is a `DiracBelief` (deterministic inference: all
> expectations are evaluations and all variable entropies vanish), which is exactly the
> regime the test suite checks. Off it, prefer Bethe for reporting and the chain form for
> reasoning about a specific message path.
"""
function chain_free_energy(Fs::AbstractVector)
    isempty(Fs) && throw(ArgumentError("no factors"))
    length(Fs) == 1 && return Fs[1]
    acc = Fs[end]
    for i in (length(Fs) - 1):-1:1
        acc = LenticulumCore.compose_free_energy([Fs[i]], acc)
    end
    return acc
end

"""
    LenticulumCore.scalar_free_energy(store, g, ps, st) -> (Real, st)

The scalarised Bethe free energy: what an optimiser minimises.

This **extends** `LenticulumCore.scalar_free_energy` rather than defining a new function of
the same name: "the scalar free energy" of a graph and of a factor are the same concept at
two scales, and having two exported bindings with that name would force every downstream user
to disambiguate. (The test suite caught exactly that.)

Each factor's own `scalarisation` is applied to its own summand, per
`GradedScalarisation` — so a residual factor can use a squared norm while a
likelihood factor uses the identity, in the same graph. See
`Scalar and Multivariate Energy.md` §5 for when that is strict and when it is lax.

The terms of a weighted [`Plate`](@ref) are multiplied by its weight, so on a minibatch this is an
estimate of the whole dataset's free energy, not that of the points in the graph (`show(g)` names
the weighted plates).

Uses [`factor_free_energies`](@ref), including its cavity edge-direction check.
"""
function LenticulumCore.scalar_free_energy(s::MessageStore, g::FactorGraph, @nospecialize(ps), @nospecialize(st))
    rows, W = _energy_rows(s, g), _node_weights(g)
    total = false                                 # the strong zero: the sum keeps the terms' type (P8)
    if isempty(rows)
        F, st = _factor_terms(s, g, ps, st)
        # `map` and `_sum_onto`, not a loop indexing `F`: under Zygote each index gave a cotangent as
        # long as `F` (I16).
        fs = _factor_nodes(g)
        total = _sum_onto(total, _weigh_terms(W, :factors, fs,
            map((f, Ff) -> LenticulumCore.scalarise(LenticulumCore.scalarisation(f.factor), Ff), fs, F)))
    else
        _check_energy_edges(g)
        _check_tied_state(g, st)
        total, st = _factor_terms_rows(s, g, ps, st, rows; scalar = true)
    end
    vtotal, done = _variable_terms_rows(s, g)
    total += vtotal
    # Each variable reads its own local store, and the terms are summed by `map` (I16).
    vs = _remaining_variables(g, done)
    total = _sum_onto(total, _weigh_terms(W, :variables, vs,
        map((v, sl) -> _variable_term(sl, g, v.id), vs, _local_stores(s, _variable_reads_of(g, vs)))))
    return float(total), st                       # a graph of exact zeros only gives 0.0, not `false`
end

# --- Checks shared with the gradient drivers (`MyceliumLearning`) ------------------------

# Tied nodes read one state entry; with a non-empty one, which node's update is kept would depend
# on evaluation order, so it is refused (`plates.md`).
function _check_tied_state(g, @nospecialize(st))
    st isa NamedTuple || return nothing
    # One pass over the factors: counting per key made this O(keys × factors), half the cost of
    # the free energy of a 2 401-factor chain (`bench/state_scaling.jl`).
    nodes = Dict{Symbol,Int}()
    for f in g.factors
        nodes[f.params] = get(nodes, f.params, 0) + 1
    end
    sti = _indexed(st)
    inputs = _input_keys(g)                   # data in the state is read, never written
    for k in parameter_keys(g)
        get(nodes, k, 0) > 1 && !(k in inputs) || continue
        _empty_graph_state(_subtree(sti, k))::Bool || throw(ArgumentError(
            "the factors tied to parameters :$k have a non-empty state; tied factors must be stateless"))
    end
    return nothing
end

# `mean_field = false` for the paths that differentiate through inference or record residual
# moments from cavity messages; they are written for belief propagation only. The default paths
# also take mean-field nodes and expectation-propagation nodes (counted like belief propagation:
# their free energy is the expectation-consistent Bethe free energy, `passing.md`); MixtureReduction()
# nodes are refused everywhere, since no free energy has their fixed points as stationary points.
# Whether a graph passes is found once, when it is built (Q52): looking at every factor in every free energy took 5 % of an EM step. No lock and no cache here, since
# backends differentiate through this call and Mooncake refuses the try/finally of `lock`.
function _check_energy_edges(g; mean_field::Bool = true, what = "this computation")
    g.energy_ok[1 + mean_field] && return nothing
    fault = _energy_fault(g.factors, g.edges, g.edges_of_factor, mean_field)
    fault === nothing && return nothing
    f, ei = fault
    ei == 0 && throw(ArgumentError(
        "factor :$(f.name) uses $(nameof(typeof(f.rule)))() messages; $what is implemented for \
         belief-propagation $(mean_field ? ", mean-field and expectation-propagation " : "")nodes only, \
         so it is refused rather than misreported"))
    edge = g.edges[ei]
    throw(ArgumentError(
        "factor :$(f.name) ($(typeof(f.factor))) uses cavity messages for its free energy, " *
        "but channel :$(edge.channel) on variable :$(g.variables[edge.variable].name) " *
        "has an Emitting() edge; use Bidirectional() (LP-014)"))
end
# The first factor without a free energy: `(factor, 0)` for its message rule, `(factor, edge index)` for an edge without a cavity message; or `nothing`.
function _energy_fault(factors, edges, edges_of_factor, mean_field)
    for f in factors
        f.rule isa BeliefPropagation || (mean_field && (f.rule isa MeanField || f.rule isa ExpectationPropagationRule)) || return f, 0
    end
    for f in factors
        f.rule isa MeanField && continue      # reads marginals, which every edge direction has
        uses_cavity(f.factor) || continue
        for ei in edges_of_factor[f.id]
            absorbs(edges[ei].direction) || return f, ei
        end
    end
    return nothing
end

# --- Flat-vector helpers for frozen coordinates (device methods in the GPUArraysCore extension) ---

_gather_active(θ, indices) = θ[indices]
_mask_gradient(θ, indices) = (mask = _active_mask(length(θ), indices); [mask[i] ? θ[i] : zero(θ[i]) for i in eachindex(θ)])
_index_metadata(θ, indices) = indices


# --- Learned factors that are not densities of their data (LP-022) -----------------------

"""
    learns_unnormalised(factor) -> Bool

Whether `factor`, with its parameters learned, is normalised in something other than its
channels, so that on data its free energy can be lowered without fitting (Lenticulum's
constraint factors without an `output`: ``A = 0`` puts every point on the relation, LP-022).
[`free_energy_gradient`](@ref LenticulumCore.free_energy_gradient) warns, once, when such a node
is learnable, not frozen, and reaches a variable that carries data (a `DataFactor`). `false` by
default.
"""
learns_unnormalised(::Any) = false

"""
    learns_unnormalised(factor, observed) -> Bool

The same, given which of the factor's channels a `DataFactor` observes (`observed`, a set of
channel names): by default `learns_unnormalised(factor)` when any is. A factor that collapses only
when particular channels are observed (a DEQ, when its state is) overrides this method.
"""
learns_unnormalised(f, observed) = learns_unnormalised(f) && !isempty(observed)
