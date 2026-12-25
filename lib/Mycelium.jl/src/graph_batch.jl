# Many problems of one structure solved as one graph: a plate whose template is a whole model (I36). See `graph_batch.md`.

"""
    graph_batch(graphs; name = :batch, untied = ()) -> FactorGraph

One graph that holds every graph of `graphs` as a separate component, as the replicas of a plate `name`. The graphs must have the same
variables, factors and edges in the same order; their data and other factor fields may differ. The nodes of graph `i` are named
[`replica_name`](@ref)`(node, i)`.

Inference on the batch gives each problem the messages it would get alone, but computes the same message of all problems in one call. Lift a
schedule of the first graph:

```julia
gb = graph_batch(graphs)
marginals, report, st, store = infer!(gb, plate_schedule(gb, tree_schedule(graphs[1])), ps, st)
marginals[replica_name(:x, 3)]                      # variable :x of the third problem
replica_free_energies(store, gb, ps, st)[3]         # its free energy
```

The parameters are shared: `ps` and `st` are those of one graph. The factors whose parameter key is in `untied` read their own entry in each
problem, `replica_name(key, i)`; [`batch_parameters`](@ref) builds that tree. Factors with a state cannot be shared.

A sweep runs until the slowest problem has converged. A model that has plates of its own is allowed: its plates are unrolled, so their
messages are batched over the problems and not over the inner replicas.
"""
function graph_batch(graphs; name::Symbol = :batch, untied = ())
    gs = collect(graphs)
    isempty(gs) && throw(ArgumentError("graph_batch: no graphs"))
    all(g -> g isa FactorGraph, gs) || throw(ArgumentError("graph_batch needs FactorGraphs"))
    own = untied isa Symbol ? (untied,) : Tuple(untied)
    for k in own
        k in parameter_keys(gs[1]) || throw(ArgumentError("graph_batch: no factor reads the parameters :$k"))
    end
    g1 = gs[1]
    describe(g) = ([v.name for v in g.variables], [(f.name, f.params, f.freeze, f.rule) for f in g.factors],
                   [(e.factor, e.channel, e.variable, e.direction, e.coupling, e.detach) for e in g.edges])
    d1 = describe(g1)
    for (i, g) in enumerate(gs)
        d = i == 1 ? d1 : describe(g)
        for (what, a, b) in zip(("variables", "factors", "edges"), d, d1)
            isequal(a, b) || throw(ArgumentError("graph_batch: the $what of graph $i are not those of graph 1 (names, order, parameter keys, rules, channels, directions, couplings)"))
        end
    end
    b = GraphBuilder()
    plate!(b, name, length(gs)) do p, i
        g = gs[i]
        for v in g.variables
            variable!(p, v.name, v.space)
        end
        for f in g.factors
            factor!(p, f.name, f.factor; freeze = f.freeze, rule = f.rule, params = f.params, tie = !(f.params in own))
        end
        for e in g.edges
            connect!(p, g.factors[e.factor].name, e.channel, g.variables[e.variable].name; direction = e.direction, coupling = e.coupling, detach = e.detach)
        end
    end
    return build(b)
end

"""
    batch_parameters(trees; untied) -> NamedTuple

The parameters (or states) of a [`graph_batch`](@ref) with the same `untied`, from the tree of each problem: the shared entries of the first
tree, and for each key in `untied` one entry per problem.
"""
function batch_parameters(trees; untied = ())
    ts = collect(trees); own = untied isa Symbol ? (untied,) : Tuple(untied)
    isempty(ts) && throw(ArgumentError("batch_parameters: no trees"))
    ks = Symbol[]; vs = Any[]
    for k in keys(ts[1])
        k in own && continue
        push!(ks, k); push!(vs, ts[1][k])
    end
    for k in own, (i, t) in enumerate(ts)
        haskey(t, k) || throw(ArgumentError("batch_parameters: tree $i has no entry :$k"))
        push!(ks, replica_name(k, i)); push!(vs, t[k])
    end
    return NamedTuple{Tuple(ks)}(Tuple(vs))
end

"""
    replica_free_energies(store, g, ps, st; plate = nothing) -> Vector

The Bethe free energy of each replica of a plate: entry `i` sums the terms of its factors and variables. For a [`graph_batch`](@ref) this is the
free energy of each problem, and the entries sum to `scalar_free_energy`. The replicas must be separate components with nothing outside the plate
connected to them; otherwise a shared node's term belongs to no replica, and this is an error.
"""
function replica_free_energies(s::AbstractMessageStore, g::FactorGraph, @nospecialize(ps), @nospecialize(st); plate = nothing)
    pl = _plate(g, plate)
    inV = Dict(v => i for i in 1:pl.n for v in view(pl.variables, :, i))
    inF = Dict(f => i for i in 1:pl.n for f in view(pl.factors, :, i))
    for e in g.edges
        get(inF, e.factor, 0) == get(inV, e.variable, 0) || throw(ArgumentError(
            "replica_free_energies: the edge from :$(g.factors[e.factor].name) to :$(g.variables[e.variable].name) leaves its replica of plate :$(pl.name); \
             the replicas have no free energies of their own"))
    end
    F, _ = _factor_terms(s, g, ps, st)
    f(id) = LenticulumCore.scalarise(LenticulumCore.scalarisation(g.factors[id].factor), F[id])
    return [sum(f, view(pl.factors, :, i); init = 0.0) + sum(v -> _variable_term(s, g, v), view(pl.variables, :, i); init = 0.0) for i in 1:pl.n]
end
