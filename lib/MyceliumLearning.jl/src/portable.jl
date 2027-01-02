# ---------------------------------------------------------------------------
# This package's part of portable files (backlog Q66): the averaged statistics of stochastic EM, which
# a training needs to go on. The format is LenticulumCore's, whole models are Mycelium's. See `portable.md`.
# ---------------------------------------------------------------------------

import LenticulumCore: portable_description, portable_construct, portable_refusal

portable_description(s::MomentStats) = (; channels = Tuple(s.channels), dims = copy(s.dims), s.n, s.m, s.S)
function portable_construct(::Type{MomentStats}, d::NamedTuple)
    d.channels isa Tuple{Vararg{Symbol}} && allunique(d.channels) && d.dims isa Vector{Int} && length(d.dims) == length(d.channels) && all(>=(0), d.dims) ||
        throw(ArgumentError("the statistics need a size for each channel"))
    k, n = length(d.n), sum(widen, d.dims; init = widen(0))
    size(d.m) == (n, k) && size(d.S) == (n, n, k) || throw(DimensionMismatch("the statistics do not fit their channels and outcomes"))
    return MomentStats(collect(Symbol, d.channels), copy(d.dims), d.n, d.m, d.S)
end

function portable_description(r::RunningStatistics)
    order = sort!(collect(keys(r.statistics)); by = k -> (string(k[1]), string(k[2]), k[2] === nothing))
    return (; r.decay, r.t, statistics = Any[(k..., r.statistics[k]...) for k in order])
end
function portable_construct(::Type{RunningStatistics}, d::NamedTuple)
    d.t isa Int && d.t >= 0 && (d.t == 0) == isempty(d.statistics) || throw(ArgumentError("there must be statistics after the first step, and none before"))
    r = RunningStatistics(; d.decay)
    for (node, inner, factor, stats, frozen) in d.statistics
        factor isa LenticulumCore.AbstractLenticulumFactor && stats isa MomentStats || throw(ArgumentError("expected a factor with its statistics"))
        haskey(r.statistics, (node, inner)) && throw(ArgumentError("the statistics of one factor twice"))
        r.statistics[(node, inner)] = (factor, stats, frozen)
    end
    r.t = d.t
    return r
end

portable_refusal(::StraightThroughFactor) = "it holds its forward function and its surrogate, and functions are not stored; build the graph again in code"

function __init__()
    LenticulumCore.register_portable!("MyceliumLearning.MomentStats", MomentStats)
    LenticulumCore.register_portable!("MyceliumLearning.RunningStatistics", RunningStatistics)
end
