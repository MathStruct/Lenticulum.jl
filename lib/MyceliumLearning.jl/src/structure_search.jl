# S7, S2: a beam search over structures, for any moves, fit and score; see `structure_search.md`.

"""
    StructureSearch

The result of [`structure_search`](@ref): the best fitted `model` and its `score`, the `path` of moves that led to it, one entry per round
in `rounds` (`(best, kept, fitted)`: the best score so far, the `move => score` of the structures kept, the number of fits), the number
of `fits` in all, and `stopped`: `:no_improvement`, `:no_moves`, `:maxrounds` or `:maxfits`.
"""
struct StructureSearch{M,T<:Real,R}
    model::M
    score::T
    path::Vector{Any}
    rounds::Vector{R}
    fits::Int
    stopped::Symbol
end
Base.show(io::IO, r::StructureSearch) =
    print(io, "StructureSearch(score ", r.score, " after ", length(r.rounds), " rounds and ", r.fits, " fits, stopped: ", r.stopped, "; path ", join(r.path, " → "), ")")

"""
    structure_search(moves, fit, start; key = identity, beam = 1, screen = nothing, keep = 8, refit = nothing, refit_rounds = false, repeat_fits = true,
                     patience = 0, maxrounds = 100, maxfits = typemax(Int), tol = 0, map = map, on_round = nothing) -> StructureSearch

Search for the structure with the lowest score. `start` is an unfitted model, in any form that the functions share.

- `moves(model)` gives `name => candidate` pairs for a fitted model. A candidate is an unfitted model, warm started from it or not; or a function without
  arguments that makes it.
- `fit(candidate)` returns `(model, score)`: BIC, [`laplace_evidence`](@ref) or [`predictive_free_energy`](@ref), lower is better. A score that is NaN
  counts as `Inf`.
- `key(model)` names the structure, of fitted and unfitted models alike. Of several candidates with one key the best fit is kept, and a structure is expanded once.

In every round the moves of all kept models are fitted, and the `beam` best structures not expanded before are kept; `beam = 1` is a greedy search.
It stops after `patience + 1` rounds in a row that do not lower the best score by more than `tol`.

`screen(model, name, candidate)` gives a cheap estimate of a candidate's score, lower is better, and only the `keep` best of each round are fitted.
`repeat_fits = false` fits no structure twice; use it if a fit does not depend on the warm start. `refit(model)` gives further starts of the best structure, which are fitted
at the end; a better one replaces the model. With `refit_rounds = true` this is done in every round instead, for each structure kept, before
the best score is compared and the next moves start from it: a structure held at a poor local optimum is then neither passed over nor expanded from there. `map` runs the fits of a round, `OhMyThreads.tmap` for instance. `on_round(round, best)` is called after each.
"""
function structure_search(moves, fit, start; key = identity, beam::Integer = 1, screen = nothing, keep::Integer = 8, refit = nothing,
                          refit_rounds::Bool = false, repeat_fits::Bool = true, patience::Integer = 0, maxrounds::Integer = 100, maxfits::Integer = typemax(Int),
                          tol::Real = 0, map = map, on_round = nothing)
    beam >= 1 && keep >= 1 && patience >= 0 && maxfits >= 1 || throw(ArgumentError(
        "structure_search: beam, keep and maxfits must be at least 1, patience at least 0"))
    refit_rounds && refit === nothing && throw(ArgumentError("structure_search: refit_rounds needs `refit`"))
    model, score = _fitted(fit, start)
    best = (model = model, score = score, path = Any[])
    kept, expanded, fitted = Any[best], Set{Any}((key(model),)), Set{Any}((key(model),))
    rounds, fits, idle, stopped = NamedTuple{(:best, :kept, :fitted)}[], 1, 0, :maxrounds
    for _ in 1:maxrounds
        jobs = _proposals(moves, kept, key, expanded, repeat_fits ? nothing : fitted, screen, keep)
        isempty(jobs) && (stopped = :no_moves; break)
        fits >= maxfits && (stopped = :maxfits; break)
        jobs = first(jobs, maxfits - fits)
        results = collect(map(j -> _fitted(fit, j.candidate), jobs))
        fits += length(jobs)
        pool = Dict{Any,Any}()                              # the best fit of each structure
        for (j, (m, s)) in zip(jobs, results)
            k = key(m); push!(fitted, k)
            k in expanded && continue                       # a fit may simplify its structure
            haskey(pool, k) && pool[k].score <= s && continue
            pool[k] = (model = m, score = s, path = [j.path; j.name], order = length(pool))
        end
        ranked = sort!(collect(values(pool)); by = c -> (c.score, c.order))
        kept = Any[(; c.model, c.score, c.path) for c in first(ranked, beam)]
        foreach(c -> push!(expanded, key(c.model)), kept)
        again = 0
        if refit_rounds
            for (i, c) in enumerate(kept)
                fits < maxfits || break
                kept[i], n = _refitted(fit, first(refit(c.model), maxfits - fits), c, key, map)
                fits += n; again += n
            end
            sort!(kept; by = c -> c.score)
        end
        improved = !isempty(kept) && kept[1].score < best.score - tol
        idle = improved ? 0 : idle + 1
        !isempty(kept) && kept[1].score < best.score && (best = kept[1])
        push!(rounds, (best = best.score, kept = Pair{Any,Any}[last(c.path) => c.score for c in kept], fitted = length(jobs) + again))
        on_round === nothing || on_round(rounds[end], best.model)
        idle > patience && (stopped = :no_improvement; break)
    end
    if refit !== nothing && !refit_rounds
        best, n = _refitted(fit, refit(best.model), best, key, map)
        fits += n
    end
    return StructureSearch(best.model, best.score, best.path, rounds, fits, stopped)
end

# the best of `c` and the fits from further starts that keep its structure, and their number
function _refitted(fit, starts, c, key, map)
    results = collect(map(x -> _fitted(fit, x), collect(starts)))
    for (m, s) in results
        s < c.score && key(m) == key(c.model) && (c = (model = m, score = s, path = c.path))
    end
    return c, length(results)
end
function _fitted(fit, candidate)
    model, score = fit(candidate isa Function ? candidate() : candidate)
    return model, isnan(score) ? oftype(score, Inf) : score
end

function _proposals(moves, kept, key, expanded, fitted, screen, keep)
    jobs, asked = NamedTuple[], Set{Any}()
    for parent in kept, (name, candidate) in moves(parent.model)
        c = candidate isa Function ? candidate() : candidate
        k = key(c)
        k in expanded && continue
        fitted === nothing || (!(k in fitted) && !(k in asked)) || continue
        push!(asked, k)
        estimate = screen === nothing ? 0.0 : screen(parent.model, name, c)
        push!(jobs, (; name, candidate = c, path = parent.path, estimate = isnan(estimate) ? Inf : estimate))
    end
    screen === nothing || (jobs = first(sort!(jobs; by = j -> j.estimate), keep))       # a stable sort
    return jobs
end

"""
    subset_moves(current, candidates; add = true, remove = true, swap = false) -> Vector{Pair}

The neighbours of a set of parts, for [`structure_search`](@ref): each of the `candidates` that is missing added, each of those present removed, and with
`swap` each present one exchanged for a missing one. Pairs `(:add, part) => set`, `(:remove, part) => set` and
`(:swap, old, new) => set`, the sets as sorted vectors, so that equal sets have equal keys. Parts of `current` that are no candidates always stay.
"""
function subset_moves(current, candidates; add::Bool = true, remove::Bool = true, swap::Bool = false)
    now = sort!(unique(current))
    out, inn = [c for c in unique(candidates) if !(c in now)], [c for c in unique(candidates) if c in now]
    without(c) = filter(!isequal(c), now)
    moves = Pair{Any,typeof(now)}[]
    add && append!(moves, ((:add, c) => sort!([now; c]) for c in out))
    remove && append!(moves, ((:remove, c) => without(c) for c in inn))
    swap && append!(moves, ((:swap, a, b) => sort!([without(a); b]) for a in inn for b in out))
    return moves
end
