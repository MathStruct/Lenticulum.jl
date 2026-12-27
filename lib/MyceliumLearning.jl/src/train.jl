# ---------------------------------------------------------------------------
# The training loop (L7): inference sweeps and parameter steps in turn, over one state or over batches.
#
# Parameters change only between inferences (`factors.md` of Mycelium, §5): a step runs the sweeps at
# the current parameters and then applies the rule once, as the loops written by hand do. `check_rule`
# tests condition (O) of the vault's *The Regulariser and the Loss*, §3: a rule rests at a parameter
# exactly when the gradient there is zero.
#
# See `train.md`.
# ---------------------------------------------------------------------------

"""
    check_rule(rule, θ = [0.5, -2.0, 1e-3]; steps = 200) -> nothing

Test the condition that the fixed points of an update rule are the stationary points of its objective, at the
parameter vector `θ`. From a zero state, zero gradients must leave `θ` where it is; and a nonzero gradient must not
come to leave a coordinate of `θ` unmoved, tried with gradients of size 1 and 1e-4 held for up to `steps` steps. Throws
an `ArgumentError` that says which of the two fails.

Weight decay inside a rule fails the first (it minimises another objective: use a [`PriorFactor`](@ref Mycelium.PriorFactor)); a rule that
ignores small gradients fails the second. These are tests at a point, not a proof: a rule that passes may still diverge, and a rule on a
manifold, which rightly ignores the normal part of a gradient, fails and needs `check = false` in [`train!`](@ref).
"""
function check_rule(rule, θ::AbstractVector = [0.5, -2.0, 1e-3]; steps::Int = 200)
    s, p = zero(θ), θ
    for _ in 1:3
        rule_get(rule, s, p) == p || throw(ArgumentError(
            "check_rule: $(nameof(typeof(rule))) hands down other parameters at rest than the current ones"))
        s, p = rule_put(rule, s, p, zero(θ))
        p == θ || throw(ArgumentError(
            "check_rule: $(nameof(typeof(rule))) moves the parameters where the gradient is zero, so it does not minimise the " *
            "free energy; put a penalty into the graph as a factor, not into the rule"))
    end
    signs = [isodd(i) ? 1 : -1 for i in eachindex(θ)]
    for size_ in (1.0, 1e-4)
        ḡ = oftype(θ, size_ .* signs)
        s = zero(θ)
        for k in 1:steps
            s, p = rule_put(rule, s, θ, ḡ)          # θ held: the state comes to rest, if it does
            k == 1 || k == steps || continue
            # a step too small for the floating-point numbers near θ is no fixed point of the rule
            moved = rule_put(rule, s, zero(θ), ḡ)[2]
            all((p .!= θ) .| (moved .!= 0)) || throw(ArgumentError(
                "check_rule: $(nameof(typeof(rule))) leaves a parameter unmoved under a gradient of size $size_, so it can rest " *
                "where the free energy is not stationary"))
        end
    end
    return nothing
end

"""
    train!([store,] g, ps, st; schedule, steps, rule = GradientDescent(0.01), data = nothing,
           sweeps = 2, ad = nothing, optimiser_state = nothing, tol = 0, check = true,
           callback = nothing, keep_outside = false, remember = nothing, kwargs...)
        -> (; ps, st, optimiser_state, free_energies, converged, gradient)

At most `steps` rounds of `sweeps` sweeps of `schedule` and one [`parameter_step`](@ref) with `rule`, to which `ad` and
the remaining keywords go. `free_energies[t]` is the free energy after the sweeps of step `t`, before its update.
`gradient` says which derivative the steps followed ([`gradient_semantics`](@ref), at the first step; `nothing` without a step).

`data` gives minibatches: any iterable of `NamedTuple`s, each passed to [`with_data`](@ref Mycelium.with_data) before the sweeps of
one step, and iterated again from its start when it ends (one epoch is `length(data)` steps). An `MLUtils.DataLoader` of a `NamedTuple` is such an
iterable, and with `shuffle = true` gives new batches in each epoch. Give the batches' plate the weight ``N/B`` ([`plate!`](@ref Mycelium.plate!)) to follow
an unbiased estimate of the whole dataset's gradient.

A batch may be smaller than its plate, as the last one of an epoch: its step runs on the graph with that many replicas
([`first_replicas`](@ref Mycelium.first_replicas)), whose weight is ``N/b`` for ``b`` points, with a store of its own. That graph is built once per size.

The messages of the last batch are cleared before each batch. With `keep_outside = true` those on edges that touch no replica are kept, as a start for the
part of the graph that the batches share. With `remember = :id` the loader's entry `id` numbers the points of a batch, as in `DataLoader((data = X, id = 1:N))`; it is not
passed to the graph. The messages of each point's replica are then kept, and start the replica that holds the point next. That helps where a start from nothing needs
many sweeps (loops, mean field), and costs the memory of all points' messages. On a tree, where two sweeps are exact, it is of no use, and sweeps batched over the plate become slower with it (`train.md`). Without `data` all messages carry over from step to step.

`rule` is first tested with [`check_rule`](@ref) at the parameters it will train (`check = false` skips it). The loop
stops early, `converged = true`, once no trained parameter and no coordinate of the rule's state changes by more than `tol > 0` in a step; for a
rule that passes the check and exact messages this is near a stationary point of the free energy. With several batches it is
refused, since a step on one batch says nothing about the others. `callback(t, ps, F)` runs after each update; returning `true` stops the loop.

The returned `ps`, `st` and `optimiser_state` continue the training when passed on. `st` holds the last batch, whatever its size. `store` is overwritten.
"""
train!(g::FactorGraph, ps, st; kwargs...) = train!(MessageStore(g), g, ps, st; kwargs...)
function train!(s::MessageStore, g::FactorGraph, ps, st; schedule, steps::Int, rule = GradientDescent(0.01),
                data = nothing, sweeps::Int = 2, ad = nothing, optimiser_state = nothing, tol::Real = 0,
                check::Bool = true, callback = nothing, keep_outside::Bool = false, remember::Union{Nothing,Symbol} = nothing, kwargs...)
    sweeps >= 1 || throw(ArgumentError("train! needs at least one sweep per step"))
    steps >= 0 || throw(ArgumentError("train!: steps must not be negative"))
    tol >= 0 || throw(ArgumentError("train!: tol must not be negative"))
    tol > 0 && data !== nothing && length(data) > 1 && throw(ArgumentError(
        "train!: with several batches a small step is no sign of convergence; use a callback instead of tol"))
    _check_parameter_keys(g, ps)
    keys_ = Tuple(k for k in parameter_keys(g) if !isempty(_active_indices(_key_node(g, k), _subtree(ps, k))))
    isempty(keys_) && throw(ArgumentError("train!: the graph has no free parameters"))
    trained(p) = map(k -> _gather_active(LenticulumCore._flatten(_subtree(p, k)), _active_indices(_key_node(g, k), _subtree(p, k))), keys_)
    check && foreach(θ -> check_rule(rule, θ), trained(ps))
    Fs = Float64[]
    batch = data === nothing ? nothing : iterate(data)
    data !== nothing && batch === nothing && throw(ArgumentError("train!: `data` holds no batch"))
    converged, semantics = false, nothing
    whole = (; g, schedule, store = s)
    smaller = Dict{Int,Any}()           # the graph for each batch size below the plate's
    now = whole
    remember !== nothing && data === nothing && throw(ArgumentError("train!: `remember` needs `data`"))
    kept = Dict{Any,Vector{Any}}()      # the messages of each point, with `remember`
    for t in 1:steps
        ids = points = nothing
        if data !== nothing
            batch === nothing && (batch = iterate(data))
            batch === nothing && throw(ArgumentError("train!: `data` can be iterated only once, and ended after $(t - 1) steps"))
            last = now
            points = batch[1]
            if remember !== nothing
                haskey(points, remember) || throw(ArgumentError("train!: the batches have no entry :$remember"))
                ids, points = points[remember], points[filter(!=(remember), keys(points))]
            end
            now = _for_batch!(smaller, whole, points)
            _clear_batch!(now, last, points, keep_outside)
            st = with_data(now.g, st; points...)
            ids === nothing || _recall!(now, kept, ids, _batch_plate(now.g, points))
            batch = iterate(data, batch[2])
        end
        for _ in 1:sweeps
            _, st = sweep!(now.store, now.g, now.schedule, ps, st)
        end
        ids === nothing || _remember!(kept, now, ids, _batch_plate(now.g, points))
        F = first(LenticulumCore.scalar_free_energy(now.store, now.g, ps, st))
        push!(Fs, F)
        old, olds, before = ps, optimiser_state, st
        ps, st, optimiser_state = parameter_step(now.store, now.g, ps, st; ad, rule, optimiser_state, kwargs...)
        # where the step took its gradient (the rng of a score estimate has moved on: the kind of its messages has not)
        t == 1 && (semantics = gradient_semantics(now.store, now.g, _look_ahead(now.g, old, rule, olds), before; kwargs...))
        if tol > 0
            Δ(a, b) = maximum(abs, a .- b; init = 0.0)
            moved = maximum(map(Δ, trained(ps), trained(old)))
            state = olds === nothing ? maximum(map(x -> maximum(abs, x; init = 0.0), values(optimiser_state))) :
                    maximum(map(Δ, values(optimiser_state), values(olds)))
            converged = max(moved, state) <= tol
        end
        callback !== nothing && callback(t, ps, F) === true && break
        converged && break
    end
    return (; ps, st, optimiser_state, free_energies = Fs, converged, gradient = semantics)
end

# The plate whose nodes read `batch`, and its number of points; `nothing` if no indexed node of a plate reads it.
function _batch_plate(g, batch)
    for (key, X) in pairs(batch), f in g.factors
        f.params === key && f.factor isa InputFactor && f.factor.index !== nothing || continue
        for pl in g.plates
            f.id in pl.factors && return pl, X isa AbstractMatrix ? size(X, 2) : length(X)
        end
    end
    return nothing
end

# The graph, schedule and store for a batch: the given ones, or for a smaller batch those of its size.
function _for_batch!(smaller, whole, batch)
    found = _batch_plate(whole.g, batch)
    found === nothing && return whole
    pl, n = found
    1 <= n < pl.n || return whole                  # a batch that is too large is refused by `with_data`
    return get!(smaller, n) do
        g = first_replicas(whole.g, n; plate = pl.name)
        parameter_keys(g) == parameter_keys(whole.g) || throw(ArgumentError(
            "train!: plate :$(pl.name) has parameters of its own for each replica, so a batch smaller than the plate would leave some out"))
        (; g, schedule = transfer(whole.schedule, whole.g, g), store = MessageStore(g))
    end
end

function _clear_batch!(now, last, batch, keep_outside)
    found = keep_outside ? _batch_plate(now.g, batch) : nothing
    found === nothing && return reset!(now.store)
    if now !== last
        old = transfer(last.store, last.g, now.g)
        for e in 1:nedges(now.g)
            now.store.to_variable[e] = old.to_variable[e]; now.store.to_factor[e] = old.to_factor[e]
        end
    end
    pl, _ = found
    vs, fs = Set(pl.variables), Set(pl.factors)
    for (i, e) in enumerate(now.g.edges)
        (e.variable in vs || e.factor in fs) && (now.store.to_variable[i] = nothing; now.store.to_factor[i] = nothing)
    end
    return nothing
end

# `remember` (U7): `kept[id]` holds the messages on the edges of the point's replica, both directions, in the order of the plate's template.
function _recall!(now, kept, ids, found)
    found === nothing && throw(ArgumentError("train!: `remember` needs a plate that reads the batch"))
    pl, n = found
    length(ids) == n || throw(ArgumentError("train!: $(length(ids)) numbers for a batch of $n points"))
    for (i, id) in enumerate(ids)
        ms = get(kept, id, nothing)
        ms === nothing && continue
        for (r, e) in enumerate(view(pl.edges, :, i))
            now.store.to_variable[e], now.store.to_factor[e] = ms[2r - 1], ms[2r]
        end
    end
    return nothing
end
_remember!(kept, now, ids, (pl, _)) = for (i, id) in enumerate(ids)
    kept[id] = Any[m[e] for e in view(pl.edges, :, i) for m in (now.store.to_variable, now.store.to_factor)]
end
