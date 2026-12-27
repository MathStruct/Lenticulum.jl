# What a typed message store saves (I37) in two parts of a flooding sweep: those that read the store and combine what they read, over a
# `Vector{Any}` as the store has it and over a vector of the small union of the types that occur. No store is changed: both are copies of
# `excluded_marginal` and of the residual, on the messages of a converging sweep. The residual compares the messages with those
# of two sweeps before: from empty messages, flooding changes the messages to the variables in every second sweep only.
# This is no bound for the whole sweep: the reads of the factors' side (`messages_into`), and what a known type would save behind them, are not measured (LP-124, 57).
#
# Recorded in `lib/Mycelium.jl/src/blocks.md`, "What a typed store would save".
# Run:  julia -t 1 --project=bench bench/typed_store.jl
# Smoke: LENTICULUM_SMOKE=true (bench/smoke.jl) runs one small grid.

@isdefined(provenance) || include(joinpath(@__DIR__, "provenance.jl"))
abspath(PROGRAM_FILE) == (@__FILE__) && provenance()
include(joinpath(@__DIR__, "grouped_schedule.jl"))        # `untied_grid`
const LC = LenticulumCore
struct Typed{B}; v::Vector{Union{Nothing,B}}; end
struct Loose; v::Vector{Any}; end
function excl(v, g, vid, skip)               # `excluded_marginal` without pins and block rows
    acc = LC.TrivialBelief()
    for ei in g.edges_of_variable[vid]
        ei == skip && continue
        b = v[ei]; b === nothing && continue
        acc = Mycelium.combine(acc, b)
    end
    acc
end
function side!(out, x, g)
    v = x.v
    for e in eachindex(g.edges); out.v[e] = excl(v, g, g.edges[e].variable, e); end
end
function resid(x, y); r = 0.0; for e in eachindex(x.v); a, b = x.v[e], y.v[e]; (a === nothing || b === nothing) && continue; r = max(r, Mycelium.belief_distance(a, b)); end; r end
best(f, n = 200) = (f(); f(); minimum(@elapsed(f()) for _ in 1:(SMOKE_GS ? 1 : n)))
for (k, d) in (SMOKE_GS ? ((3, 2),) : ((12, 1), (12, 2), (12, 4), (12, 16)))
    g, ps = untied_grid(Xoshiro(1), k, d, Float64); fl = flooding_schedule(g)
    s = MessageStore(g); foreach(_ -> sweep!(s, g, fl, ps, NamedTuple()), 1:5)
    last_ = Any[Mycelium._belief(s.to_variable, e) for e in eachindex(g.edges)]; foreach(_ -> sweep!(s, g, fl, ps, NamedTuple()), 1:2)
    next_ = Any[Mycelium._belief(s.to_variable, e) for e in eachindex(g.edges)]
    whole = best(() -> sweep!(s, g, fl, ps, NamedTuple()), 60)
    raw = Any[Mycelium._belief(s.to_variable, e) for e in eachindex(g.edges)]
    Ts = unique(typeof.(raw)); B = Union{filter(!=(Nothing), Ts)...}; B2 = Union{B,LC.TrivialBelief}
    A, T = Loose(raw), Typed{B2}(Vector{Union{Nothing,B2}}(raw))
    oa, ot = Loose(Vector{Any}(nothing, length(raw))), Typed{B2}(Vector{Union{Nothing,B2}}(nothing, length(raw)))
    ta, tt = best(() -> side!(oa, A, g)), best(() -> side!(ot, T, g))
    typed(v) = Typed{B2}(Vector{Union{Nothing,B2}}(v)); la, na, lt, nt = Loose(last_), Loose(next_), typed(last_), typed(next_)
    resid(la, na) == resid(lt, nt) > 0 || error("the residuals differ, or the messages do not move: $(resid(la, na)), $(resid(lt, nt))")
    ra, rt = best(() -> resid(la, na)), best(() -> resid(lt, nt))
    all(e -> oa.v[e] == ot.v[e] || oa.v[e].η == ot.v[e].η && oa.v[e].Λ == ot.v[e].Λ, eachindex(raw)) || error("the messages differ")
    aa, at = @allocated(side!(oa, A, g)), @allocated(side!(ot, T, g))
    @printf("d=%2d types=%d sweep %.3f ms | variable side Any %.3f typed %.3f ms (%d / %d B) | residual Any %.4f typed %.4f | saved %.1f %% of a sweep\n",
        d, length(Ts), 1e3whole, 1e3ta, 1e3tt, aa, at, 1e3ra, 1e3rt, 100 * (ta - tt + ra - rt) / whole)
end
