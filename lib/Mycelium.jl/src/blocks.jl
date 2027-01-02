# ---------------------------------------------------------------------------
# Message blocks: the messages of one template edge of a plate, for all replicas at once
# (L-ADR-0010).
#
# A plate is unrolled, so every replica's edge is an ordinary edge. What a block adds is the
# storage: the edges of one template position ("a block row") can hold one `BeliefBlock` per
# direction instead of one `Message` each, such as the information vectors of all replicas as a
# d × n matrix with one shared precision. Plate sweeps read and write whole blocks; every other
# reader indexes an edge as before and receives a view of its column (`EdgeMessages`). Writing a
# single edge of a row held as a block first turns the row back into per-edge messages.
#
# See `blocks.md`.
# ---------------------------------------------------------------------------

"""
    BeliefBlock

The messages of `n` replicas on one template edge, as one value. Column `i` is replica `i`'s
belief, read with [`replica`](@ref). Implemented:

| block | holds | column `i` |
|---|---|---|
| `TrivialBlock(n)` | nothing | `TrivialBelief()` |
| `PointBlock(X)` | points as the columns of a `d × n` matrix | `DiracBelief(X[:, i])` |
| `GaussianBlock(η, Λ, improper)` | information vectors `η` (`d × n`), precisions `Λ` | `GaussianBelief(η[:, i], Λᵢ, improper[i])` |
| `CategoricalBlock(logp, labels)` | normalised log-probabilities as the columns of a `K × n` matrix | `CategoricalBelief(logp[:, i])` |
| `MixtureBlock(η, Λ, logw, improper)` | `K` Gaussian components per replica, `η` of size `d × K × n`, one precision `Λ` for all, log-weights `K × n` | `MixtureBelief` of `GaussianBelief(η[:, k, i], Λ, improper)` |
| `ComponentMixtureBlock(η, Λs, logw, improper)` | as a `MixtureBlock`, but component `k` has its own precision `Λs[k]` and flag `improper[k]`, the same in every replica | `MixtureBelief` of `GaussianBelief(η[:, k, i], Λs[k], improper[k])` |
| `VectorBlock(beliefs)` | any beliefs, one per replica | `beliefs[i]` |

`Λ` of a `GaussianBlock` is one matrix shared by every replica, or a vector of `n` matrices; on a
device that vector is a `MatrixStack`, one `d × d × n` array, so that an operation on all of them is
one call and not `n` (I33).
Build a block from per-replica beliefs with [`belief_block`](@ref).
"""
abstract type BeliefBlock end

# A vector of n matrices of one size held as one d × m × n array. Entry i is a copy of slice i, so code written for
# a vector of matrices stays right; code that should be fast on a device uses `A`.
struct MatrixStack{M<:AbstractMatrix,A<:AbstractArray} <: AbstractVector{M}
    A::A
    MatrixStack(A::AbstractArray{T,3}) where {T} = new{typeof(similar(A, 0, 0)),typeof(A)}(A)
end
Base.size(s::MatrixStack) = (size(s.A, 3),)
Base.getindex(s::MatrixStack, i::Int) = s.A[:, :, i]
LenticulumCore._device_leaf(s::MatrixStack) = _device_leaf(s.A)

# Precisions, one per replica: a stack where they are equal-sized float matrices on a device, else the vector as it is.
function _stacked(Λs::AbstractVector)
    (Λs isa MatrixStack || isempty(Λs)) && return Λs
    Λ1 = first(Λs)
    Λ1 isa DenseMatrix && eltype(Λ1) <: AbstractFloat && _device_leaf(Λ1) !== nothing &&
        all(Λ -> typeof(Λ) === typeof(Λ1) && size(Λ) == size(Λ1), Λs) || return Λs
    return MatrixStack(_stack_gather(Λs))
end

struct TrivialBlock <: BeliefBlock
    n::Int
end
struct PointBlock{M<:AbstractMatrix} <: BeliefBlock
    X::M
end
struct GaussianBlock{E<:AbstractMatrix,L} <: BeliefBlock
    η::E
    Λ::L                      # an AbstractMatrix (shared) or an AbstractVector of them
    improper::Vector{Bool}
    function GaussianBlock(η::E, Λ::L, improper::AbstractVector{Bool}) where {E<:AbstractMatrix,L}
        length(improper) == size(η, 2) || throw(DimensionMismatch("$(size(η, 2)) replicas but $(length(improper)) flags"))
        Λ isa AbstractMatrix || length(Λ) == size(η, 2) ||
            throw(DimensionMismatch("$(size(η, 2)) replicas but $(length(Λ)) precisions"))
        # checked here, since a broadcast over a stack would stretch a 1×1 precision, and a batched factorisation read beyond it
        S = Λ isa MatrixStack ? Λ.A : Λ
        S isa AbstractVector || size(S, 1) == size(S, 2) == size(η, 1) ||
            throw(DimensionMismatch("a precision of size $(size(S, 1))×$(size(S, 2)) for information vectors of length $(size(η, 1))"))
        return new{E,L}(η, Λ, Vector{Bool}(improper))
    end
end
"""
    CategoricalBlock(logp, labels = nothing)

`n` categorical beliefs over one support of `K` states: the normalised log-probabilities as the
columns of the `K × n` matrix `logp`, the `labels` shared. Replica `i` is
`CategoricalBelief(logp[:, i])`. A plate of switching factors sends its outcome messages as one.
"""
struct CategoricalBlock{M<:AbstractMatrix,L} <: BeliefBlock
    logp::M                   # K × n, each column normalised
    labels::L                 # shared by every replica
end
CategoricalBlock(logp::AbstractMatrix) = CategoricalBlock(logp, nothing)
"""
    MixtureBlock(η, Λ, logw, improper)

`n` mixtures of `K` Gaussians whose components all share one precision `Λ` (and one `improper`
flag): component `k` of replica `i` is `GaussianBelief(η[:, k, i], Λ, improper)`, its normalised
log-weight `logw[k, i]`. What a plate of tied switching factors sends to a continuous channel
when their inputs share one precision.
"""
struct MixtureBlock{E<:AbstractArray,L<:AbstractMatrix,W<:AbstractMatrix} <: BeliefBlock
    η::E                      # d × K × n
    Λ::L
    logw::W                   # K × n, each column normalised
    improper::Bool
    function MixtureBlock(η::E, Λ::L, logw::W, improper::Bool) where {E<:AbstractArray,L<:AbstractMatrix,W<:AbstractMatrix}
        ndims(η) == 3 || throw(DimensionMismatch("η must be d × K × n"))
        size(logw) == (size(η, 2), size(η, 3)) || throw(DimensionMismatch("logw must be K × n"))
        size(Λ) == (size(η, 1), size(η, 1)) || throw(DimensionMismatch("Λ must be d × d"))
        return new{E,L,W}(η, Λ, logw, improper)
    end
end
"""
    ComponentMixtureBlock(η, Λs, logw, improper)

`n` mixtures of `K` Gaussians whose component `k` has the precision `Λs[k]` and the flag
`improper[k]` in every replica: component `k` of replica `i` is `GaussianBelief(η[:, k, i], Λs[k],
improper[k])`, its normalised log-weight `logw[k, i]`. What a plate of tied cluster nodes sends to
a continuous channel when the outcomes give it different precisions (`cluster_batch.jl`, I21).
`belief_block` does not build it; operations without a method of their own take it column by column.
"""
struct ComponentMixtureBlock{E<:AbstractArray,L<:AbstractMatrix,W<:AbstractMatrix} <: BeliefBlock
    η::E                      # d × K × n
    Λs::Vector{L}             # K
    logw::W                   # K × n, each column normalised
    improper::Vector{Bool}    # K
    function ComponentMixtureBlock(η::E, Λs::AbstractVector{L}, logw::W, improper::AbstractVector{Bool}) where {E<:AbstractArray,L<:AbstractMatrix,W<:AbstractMatrix}
        ndims(η) == 3 || throw(DimensionMismatch("η must be d × K × n"))
        d, K = size(η, 1), size(η, 2)
        size(logw) == (K, size(η, 3)) || throw(DimensionMismatch("logw must be K × n"))
        length(Λs) == length(improper) == K || throw(DimensionMismatch("need one precision and one flag per component"))
        all(Λ -> size(Λ) == (d, d), Λs) || throw(DimensionMismatch("each precision must be d × d"))
        return new{E,L,W}(η, collect(Λs), logw, Vector{Bool}(improper))
    end
end
struct VectorBlock <: BeliefBlock
    beliefs::Vector{Any}
end

"""
    nreplicas(block) -> Int

The number of replicas in a [`BeliefBlock`](@ref).
"""
nreplicas(b::TrivialBlock) = b.n
nreplicas(b::PointBlock) = size(b.X, 2)
nreplicas(b::GaussianBlock) = size(b.η, 2)
nreplicas(b::CategoricalBlock) = size(b.logp, 2)
nreplicas(b::MixtureBlock) = size(b.η, 3)
nreplicas(b::ComponentMixtureBlock) = size(b.η, 3)
nreplicas(b::VectorBlock) = length(b.beliefs)

"""
    replica(block, i) -> AbstractBelief
    replicas(block) -> Vector{Any}

Replica `i`'s belief in a [`BeliefBlock`](@ref) (a view built on demand: a new belief holding
column `i`), and all of them.
"""
function replica end
replica(::TrivialBlock, i::Int) = LenticulumCore.TrivialBelief()
replica(b::PointBlock, i::Int) = LenticulumCore.DiracBelief(b.X[:, i])
replica(b::GaussianBlock, i::Int) = GaussianBelief(b.η[:, i], _precision(b, i), b.improper[i])
replica(b::CategoricalBlock, i::Int) = LenticulumCore.CategoricalBelief(Val(:log), b.logp[:, i], b.labels)
replica(b::MixtureBlock, i::Int) = LenticulumCore.MixtureBelief(Val(:log),
    [GaussianBelief(b.η[:, k, i], b.Λ, b.improper) for k in axes(b.η, 2)], b.logw[:, i])
replica(b::ComponentMixtureBlock, i::Int) = LenticulumCore.MixtureBelief(Val(:log),
    [GaussianBelief(b.η[:, k, i], b.Λs[k], b.improper[k]) for k in axes(b.η, 2)], b.logw[:, i])
replica(b::VectorBlock, i::Int) = b.beliefs[i]

_shared(b::GaussianBlock) = b.Λ isa AbstractMatrix
_precision(b::GaussianBlock, i) = _shared(b) ? b.Λ : b.Λ[i]

# The precisions of a Gaussian block as one array, d × d × n or d × d × 1 when shared, if it holds a stack or a
# shared dense matrix (`nothing` otherwise); and whether two blocks can be treated as stacks.
_precisions(b::GaussianBlock) = b.Λ isa MatrixStack ? b.Λ.A :
    b.Λ isa DenseMatrix && _device_leaf(b.Λ) !== nothing ? reshape(b.Λ, size(b.Λ)..., 1) : nothing
_any_stack(a::GaussianBlock, b::GaussianBlock) = (a.Λ isa MatrixStack || b.Λ isa MatrixStack) &&
    _precisions(a) !== nothing && _precisions(b) !== nothing
# per replica, whether its precision is zero: one read
_zero_precisions(b::GaussianBlock) = vec(_host_values(all(iszero, _precisions(b); dims = (1, 2))))

replicas(b::BeliefBlock) = Any[replica(b, i) for i in 1:nreplicas(b)]

"""
    belief_block(beliefs::AbstractVector) -> BeliefBlock

The block of per-replica beliefs: a `TrivialBlock` when all are trivial, a `PointBlock` when all
are points that are real vectors of one length, a `GaussianBlock` when all are Gaussians of one
dimension (with a shared precision when every belief holds the same precision object), and a
`VectorBlock` otherwise. [`replica`](@ref) of the result returns beliefs equal to the inputs.
"""
function belief_block(bs::AbstractVector)
    n = length(bs)
    n == 0 && return VectorBlock(Any[])
    all(b -> b isa LenticulumCore.TrivialBelief, bs) && return TrivialBlock(n)
    b1 = first(bs)
    if b1 isa LenticulumCore.DiracBelief && b1.value isa AbstractVector{<:Real}
        point_dim = length(b1.value)
        all(b -> b isa LenticulumCore.DiracBelief && b.value isa AbstractVector{<:Real} && length(b.value) == point_dim, bs) &&
            return PointBlock(_gather_vectors([b.value for b in bs]))
    elseif b1 isa GaussianBelief
        gaussian_dim = dimension(b1)
        if all(b -> b isa GaussianBelief && dimension(b) == gaussian_dim, bs)
            η = _gather_vectors([b.η for b in bs])
            Λ = all(b -> b.Λ === b1.Λ, bs) ? b1.Λ : _stacked([b.Λ for b in bs])
            return GaussianBlock(η, Λ, [b.improper for b in bs])
        end
    elseif b1 isa LenticulumCore.MixtureBelief && !isempty(b1.components) && first(b1.components) isa GaussianBelief
        c1 = first(b1.components)
        components, mixture_dim = length(b1.components), dimension(c1)
        if all(b -> b isa LenticulumCore.MixtureBelief && length(b.components) == components &&
                    all(c -> c isa GaussianBelief && c.Λ === c1.Λ && c.improper == c1.improper && dimension(c) == mixture_dim, b.components), bs)
            η = reshape(reduce(hcat, [c.η for b in bs for c in b.components]), mixture_dim, components, n)
            return MixtureBlock(η, c1.Λ, reduce(hcat, [b.logw for b in bs]), c1.improper)
        end
    elseif b1 isa LenticulumCore.CategoricalBelief
        categories = length(b1.logp)
        all(b -> b isa LenticulumCore.CategoricalBelief && length(b.logp) == categories && isequal(b.labels, b1.labels), bs) &&
            return CategoricalBlock(reduce(hcat, [b.logp for b in bs]), b1.labels)
    end
    return VectorBlock(Vector{Any}(bs))
end

# --- Block operations, column for column as the per-belief rules ------------------

# `combine` of each column. Gaussians add canonical parameters, a shared precision staying shared
# when both are; a point dominates a Gaussian; the unit is the trivial block. Anything else is
# combined column by column, with the per-belief rule and its errors.
combine_blocks(::TrivialBlock, b::BeliefBlock) = b
combine_blocks(a::BeliefBlock, ::TrivialBlock) = a
combine_blocks(a::TrivialBlock, ::TrivialBlock) = a
function combine_blocks(a::PointBlock, b::GaussianBlock)
    _same_replicas(a, b)
    size(a.X, 1) == size(b.η, 1) || throw(DimensionMismatch("point and Gaussian dimensions differ"))
    return a
end
combine_blocks(a::GaussianBlock, b::PointBlock) = combine_blocks(b, a)
function combine_blocks(a::PointBlock, b::PointBlock)
    _same_replicas(a, b)
    size(a.X) == size(b.X) && _same_array(a.X, b.X, ==) && return a
    return _combine_columns(a, b)                      # per-replica rounding tolerance and errors
end
function combine_blocks(a::GaussianBlock, b::GaussianBlock)
    _same_replicas(a, b)
    size(a.η, 1) == size(b.η, 1) || throw(DimensionMismatch(
        "cannot combine beliefs of dimension $(size(a.η, 1)) and $(size(b.η, 1))"))
    n = nreplicas(a)
    if _shared(a) && _shared(b)
        Λ = a.Λ + b.Λ
        # a zero precision matters only beside an improper one (on a device each test is a read, Q26)
        zb, za = any(a.improper) && all(iszero, b.Λ), any(b.improper) && all(iszero, a.Λ)
        improper = [(a.improper[i] && zb) || (b.improper[i] && za) for i in 1:n]
    elseif _any_stack(a, b)
        Λ = MatrixStack(_precisions(a) .+ _precisions(b))
        improper = falses(n)
        any(a.improper) && (improper = improper .| (a.improper .& _zero_precisions(b)))
        any(b.improper) && (improper = improper .| (b.improper .& _zero_precisions(a)))
    else
        Λ = [_precision(a, i) + _precision(b, i) for i in 1:n]
        improper = [(a.improper[i] && all(iszero, _precision(b, i))) ||
                    (b.improper[i] && all(iszero, _precision(a, i))) for i in 1:n]
    end
    return GaussianBlock(a.η + b.η, Λ, improper)
end
# Categoricals multiply: log-probabilities add, and each column is normalised again.
function combine_blocks(a::CategoricalBlock, b::CategoricalBlock)
    size(a.logp) == size(b.logp) && isequal(a.labels, b.labels) || return _combine_columns(a, b)
    l = a.logp .+ b.logp
    m = maximum(l; dims = 1)
    any(_isimpossible, m) && return _combine_columns(a, b)   # throws: disjoint supports
    l = l .- m
    return CategoricalBlock(l .- log.(sum(exp.(l); dims = 1)), a.labels)
end
# A mixture block times a Gaussian block of one proper shared precision, in either order: the
# componentwise product of `_mixture_product` with its overlaps, batched. Every pair shares the
# precisions, so one factorisation serves all `K n` pairs. Covered: proper components (the
# convolution form of `_overlap`) and improper ones (the expansion about the Gaussian's mean);
# with `K = 1` a reference point may enter, so that and anything else goes column by column.
combine_blocks(a::MixtureBlock, b::GaussianBlock) = _mixture_gaussian(a, b, () -> _combine_columns(a, b))
combine_blocks(a::GaussianBlock, b::MixtureBlock) = _mixture_gaussian(b, a, () -> _combine_columns(a, b))

function _mixture_gaussian(m::MixtureBlock, gb::GaussianBlock, fallback)
    d, K, n = size(m.η)
    (_shared(gb) && size(gb.η) == (d, n) && K > 1 && !any(gb.improper) &&
     LenticulumCore._precision_isproper(gb.Λ)) || return fallback()
    Cg = LenticulumCore._precision_factor(gb.Λ)
    μg = LenticulumCore._precision_solve(Cg, gb.η)                       # d × n
    Λ = m.Λ + gb.Λ
    E = reshape(m.η, d, K * n)
    if !m.improper && LenticulumCore._precision_isproper(m.Λ)
        # log N(μc − μd; 0, Σc + Σd) with the congruence scaling of `_overlap`
        Cc = LenticulumCore._precision_factor(m.Λ)
        Σc, Σd = inv(Cc), inv(Cg)
        sc = sqrt.(max.(LinearAlgebra.diag(Σc), LinearAlgebra.diag(Σd)))
        C = LenticulumCore._precision_factor(_scaled_sum(Σc, Σd, sc))
        δh = ((LenticulumCore._precision_solve(Cc, E) .- repeat(μg; inner = (1, K))) ./ sc) ./ 2
        logZ = -2 .* vec(sum(δh .* LenticulumCore._precision_solve(C, δh); dims = 1)) .-
               (LenticulumCore._precision_logdet(C) + 2 * sum(log, sc) + d * LenticulumCore._log2π(eltype(δh))) / 2
    elseif m.improper || !LenticulumCore._precision_isproper(m.Λ)
        # ∫ N(x; μg, Σg) exp(ηᵀx − xᵀΛₘx/2) dx, expanded about μg (`_overlap` with an improper d)
        Λd = _sym(m.Λ)
        LenticulumCore._precision_isproper(Λ) || return fallback()
        Ccd = LenticulumCore._precision_factor(Λ)
        Mg = repeat(μg; inner = (1, K))
        R = E .- Λd * Mg
        logZ = vec(sum(E .* Mg; dims = 1)) .- vec(sum(Mg .* (Λd * Mg); dims = 1)) ./ 2 .+
               vec(sum(R .* LenticulumCore._precision_solve(Ccd, R); dims = 1)) ./ 2 .+
               (LenticulumCore._precision_logdet(Cg) - LenticulumCore._precision_logdet(Ccd)) / 2
    end
    l = m.logw .+ reshape(logZ, K, n)
    l = l .- maximum(l; dims = 1)
    l = l .- log.(sum(exp.(l); dims = 1))
    return MixtureBlock(m.η .+ reshape(gb.η, d, 1, n), Λ, l, false)
end
# A point times a mixture of Gaussians is the point (`combine(::DiracBelief, ::AbstractBelief)`);
# blocks of different sizes are refused (LP-036).
combine_blocks(a::PointBlock, m::Union{MixtureBlock,ComponentMixtureBlock}) = (_same_replicas(a, m); a)
combine_blocks(m::Union{MixtureBlock,ComponentMixtureBlock}, b::PointBlock) = (_same_replicas(m, b); b)
_same_replicas(a, b) = nreplicas(a) == nreplicas(b) ||
    throw(DimensionMismatch("cannot combine blocks of $(nreplicas(a)) and $(nreplicas(b)) replicas"))
combine_blocks(a::BeliefBlock, b::BeliefBlock) = _combine_columns(a, b)
_combine_columns(a, b) = belief_block([combine(replica(a, i), replica(b, i)) for i in 1:nreplicas(a)])

# The largest `belief_distance` over the columns; `Inf` against a missing block.
block_distance(::Nothing, ::BeliefBlock) = Inf
block_distance(::TrivialBlock, ::TrivialBlock) = 0.0
function block_distance(a::GaussianBlock, b::GaussianBlock)
    size(a.η) == size(b.η) || return Inf
    dη = _maxabsdiff(a.η, b.η)
    dΛ = _shared(a) && _shared(b) ? _maxabsdiff(a.Λ, b.Λ) :
         _any_stack(a, b) ? Float64(maximum(abs, _precisions(a) .- _precisions(b); init = zero(eltype(a.η)))) :
         maximum(i -> _maxabsdiff(_precision(a, i), _precision(b, i)), 1:nreplicas(a); init = 0.0)
    return max(dη, dΛ)
end
function block_distance(a::PointBlock, b::PointBlock)
    size(a.X) == size(b.X) || return Inf
    a.X === b.X && return 0.0
    _device_leaf(a.X) === nothing ||
        return maximum(sqrt.(sum(abs2, a.X .- b.X; dims = 1)); init = 0.0)
    d = 0.0
    for i in axes(a.X, 2)
        s = 0.0
        for k in axes(a.X, 1)
            s += abs2(a.X[k, i] - b.X[k, i])
        end
        d = max(d, sqrt(s))        # `belief_distance` of two points: 0 when equal, else the norm
    end
    return d
end
# As `belief_distance` of two mixtures: the larger of the weights' total variation and the
# components' Gaussian distance, per column.
function block_distance(a::MixtureBlock, b::MixtureBlock)
    size(a.η) == size(b.η) || return Inf
    dΛ = _maxabsdiff(a.Λ, b.Λ)
    _device_leaf(a.η) === nothing || return max(dΛ, _maxabsdiff(a.η, b.η), _block_weight_distance(a.logw, b.logw))
    d = 0.0
    for i in axes(a.η, 3)
        w = 0.0
        for k in axes(a.η, 2)
            w += abs(exp(a.logw[k, i]) - exp(b.logw[k, i]))
        end
        c = dΛ
        for k in axes(a.η, 2), j in axes(a.η, 1)
            c = max(c, abs(a.η[j, k, i] - b.η[j, k, i]))
        end
        d = max(d, w / 2, c)
    end
    return d
end

# The same with a precision per component.
function block_distance(a::ComponentMixtureBlock, b::ComponentMixtureBlock)
    size(a.η) == size(b.η) || return Inf
    dΛ = maximum(k -> _maxabsdiff(a.Λs[k], b.Λs[k]), eachindex(a.Λs); init = 0.0)
    _device_leaf(a.η) === nothing || return max(dΛ, _maxabsdiff(a.η, b.η), _block_weight_distance(a.logw, b.logw))
    d = 0.0
    for i in axes(a.η, 3)
        w = 0.0
        for k in axes(a.η, 2)
            w += abs(exp(a.logw[k, i]) - exp(b.logw[k, i]))
        end
        c = dΛ
        for k in axes(a.η, 2), j in axes(a.η, 1)
            c = max(c, abs(a.η[j, k, i] - b.η[j, k, i]))
        end
        d = max(d, w / 2, c)
    end
    return d
end

# Total variation per column, as `belief_distance` of two categoricals.
function block_distance(a::CategoricalBlock, b::CategoricalBlock)
    size(a.logp) == size(b.logp) && isequal(a.labels, b.labels) || return Inf
    _device_leaf(a.logp) === nothing || return _block_weight_distance(a.logp, b.logp)
    d = 0.0
    for i in axes(a.logp, 2)
        s = 0.0
        for k in axes(a.logp, 1)
            s += abs(exp(a.logp[k, i]) - exp(b.logp[k, i]))
        end
        d = max(d, s / 2)
    end
    return d
end
_block_weight_distance(a, b) =
    maximum(sum(abs.(exp.(a) .- exp.(b)); dims = 1); init = 0.0) / 2

function _maxabsdiff(x::AbstractArray, y::AbstractArray)
    x === y && return 0.0
    size(x) == size(y) || return Inf
    _device_leaf(x) === nothing || return maximum(abs, x .- y; init = 0.0)
    d = 0.0
    for (u, v) in zip(x, y)
        d = max(d, abs(u - v))
    end
    return d
end
function block_distance(a::BeliefBlock, b::BeliefBlock)
    nreplicas(a) == nreplicas(b) || return Inf
    return maximum(i -> belief_distance(replica(a, i), replica(b, i)), 1:nreplicas(a); init = 0.0)
end

# Under a relative tolerance (P9): the largest `relative_residual` over the columns. Gaussian and
# point blocks per column with reductions (no scalar indexing of a device array); categoricals at
# scale 1 as their beliefs are; any other pair replica by replica.
block_relative_residual(::Nothing, ::BeliefBlock, atol, rtol) = Inf
block_relative_residual(::TrivialBlock, ::TrivialBlock, atol, rtol) = 0.0
block_relative_residual(a::CategoricalBlock, b::CategoricalBlock, atol, rtol) = _ratio(block_distance(a, b), 1, atol, rtol)
function block_relative_residual(a::GaussianBlock, b::GaussianBlock, atol, rtol)
    size(a.η) == size(b.η) || return Inf
    dη = Array(vec(maximum(abs, a.η .- b.η; dims = 1)))
    sη = Array(vec(max.(maximum(abs, a.η; dims = 1), maximum(abs, b.η; dims = 1))))
    r = maximum(i -> _ratio(dη[i], sη[i], atol, rtol), eachindex(dη); init = 0.0)
    rΛ = _shared(a) && _shared(b) ? _group_ratio(a.Λ, b.Λ, atol, rtol) :
         _any_stack(a, b) ? _stack_group_ratio(_precisions(a), _precisions(b), atol, rtol) :
         maximum(i -> _group_ratio(_precision(a, i), _precision(b, i), atol, rtol), 1:nreplicas(a); init = 0.0)
    return max(r, rΛ)
end
function _stack_group_ratio(x, y, atol, rtol)
    d = vec(_host_values(maximum(abs, x .- y; dims = (1, 2))))
    s = vec(_host_values(max.(maximum(abs, x; dims = (1, 2)), maximum(abs, y; dims = (1, 2)))))
    return maximum(i -> _ratio(d[i], s[i], atol, rtol), eachindex(d); init = 0.0)
end
function block_relative_residual(a::PointBlock, b::PointBlock, atol, rtol)
    size(a.X) == size(b.X) || return Inf
    a.X === b.X && return 0.0
    d = Array(vec(sqrt.(sum(abs2, a.X .- b.X; dims = 1))))
    s = Array(vec(max.(sqrt.(sum(abs2, a.X; dims = 1)), sqrt.(sum(abs2, b.X; dims = 1)))))
    return maximum(i -> _ratio(d[i], s[i], atol, rtol), eachindex(d); init = 0.0)
end
function block_relative_residual(a::BeliefBlock, b::BeliefBlock, atol, rtol)
    nreplicas(a) == nreplicas(b) || return Inf
    return maximum(i -> relative_residual(replica(a, i), replica(b, i), atol, rtol), 1:nreplicas(a); init = 0.0)
end

# The residuals of one sweep that are still on a device (Q26): entry `i ≤ used` of `buffer` is the largest
# |difference| of one array. They are read together at the end of the sweep instead of one by one.
mutable struct _DeviceResiduals
    buffer::Any
    used::Int
    const capacity::Int
end
_DeviceResiduals(groups::Int) = _DeviceResiduals(nothing, 0, 2groups)
_gather(d::_DeviceResiduals) = d.used == 0 ? 0.0 : Float64(maximum(Array(view(d.buffer, 1:d.used))))

# Defer max |x − y|, or max x without `y`; the value now if it cannot be deferred.
function _defer!(d::_DeviceResiduals, x, y = nothing)
    T = eltype(x)
    if d.buffer === nothing && T <: AbstractFloat
        d.buffer = fill!(similar(_device_leaf(x), T, d.capacity), zero(T))
    end
    if d.used == d.capacity || eltype(d.buffer) !== T || !(y === nothing || eltype(y) === T)
        return y === nothing ? maximum(x; init = 0.0) : _maxabsdiff(x, y)
    end
    d.used += 1
    slot = reshape(view(d.buffer, d.used:d.used), ntuple(_ -> 1, ndims(x)))
    y === nothing ? maximum!(slot, x; init = false) : maximum!(abs, slot, x .- y; init = false)
    return 0.0
end
_deferred_distance!(d, a, b) = _block_residual(a, b)
function _deferred_distance!(d, a::GaussianBlock, b::GaussianBlock)
    _RELATIVE_TOL[] === nothing && size(a.η) == size(b.η) && _shared(a) && _shared(b) && a.Λ isa AbstractMatrix && size(a.Λ) == size(b.Λ) &&
        _device_leaf(a.η) !== nothing && _device_leaf(a.Λ) !== nothing || return _block_residual(a, b)
    return max(_defer!(d, a.η, b.η), a.Λ === b.Λ ? 0.0 : _defer!(d, a.Λ, b.Λ))
end
function _deferred_distance!(d, a::GaussianBlock{<:AbstractMatrix,<:MatrixStack}, b::GaussianBlock{<:AbstractMatrix,<:MatrixStack})
    _RELATIVE_TOL[] === nothing && size(a.η) == size(b.η) && _device_leaf(a.η) !== nothing && _device_leaf(a.Λ) !== nothing || return _block_residual(a, b)
    return max(_defer!(d, a.η, b.η), a.Λ === b.Λ ? 0.0 : _defer!(d, a.Λ.A, b.Λ.A))
end
function _deferred_distance!(d, a::PointBlock, b::PointBlock)
    a.X === b.X && return 0.0
    _RELATIVE_TOL[] === nothing && size(a.X) == size(b.X) && _device_leaf(a.X) !== nothing || return _block_residual(a, b)
    return _defer!(d, sqrt.(sum(abs2, a.X .- b.X; dims = 1)))
end

# The residual a plate sweep reports for one block (`_residual` in messages.jl).
function _block_residual(a, b)
    t = _RELATIVE_TOL[]
    return t === nothing ? block_distance(a, b) : block_relative_residual(a, b, t[1], t[2])
end

# Whether every column is uninformative (`true`), none is (`false`), or some are (`missing`).
_uninformative(::TrivialBlock) = true
_uninformative(::PointBlock) = false
_uninformative(::CategoricalBlock) = false
_uninformative(::MixtureBlock) = false
_uninformative(::ComponentMixtureBlock) = false
function _uninformative(b::GaussianBlock)       # isuninformative: Λᵢ = 0 and ηᵢ = 0
    _shared(b) && !all(iszero, b.Λ) && return false
    if b.Λ isa MatrixStack
        zeros = _zero_precisions(b)
        any(zeros) || return false
        zeros = zeros .& vec(_host_values(all(iszero, b.η; dims = 1)))
        return all(zeros) ? true : any(zeros) ? missing : false
    end
    flags = [all(iszero, _precision(b, i)) && all(iszero, view(b.η, :, i)) for i in 1:nreplicas(b)]
    return all(flags) ? true : any(flags) ? missing : false
end
function _uninformative(b::BeliefBlock)
    flags = [LenticulumCore.isuninformative(replica(b, i)) for i in 1:nreplicas(b)]
    return all(flags) ? true : any(flags) ? missing : false
end

# --- Edge storage with block rows ---------------------------------------------------

"""
    EdgeMessages

The messages of one direction, one per edge: what `store.to_variable` and `store.to_factor` are.
Indexing returns the edge's `Message` or `nothing`, as a `Vector{Any}` would; assigning takes a
`Message` or `nothing`. The edges of a plate's template position form a *block row*; a row can
hold one `Message` whose belief is a [`BeliefBlock`](@ref), and an edge of that row then reads as
a view, its column. Assigning to one edge of a row held as a block first writes every column back
as a per-edge message.

Each edge's belief is kept as it is, beside its iteration, not inside a `Message` (Q22): a belief
read from a `Message` that came out of an untyped vector is boxed again (80 B a read). The sweeps
read and write through `_belief`, `_iteration` and `_put!`, which touch no `Message`; indexing
builds one.

Not safe to use from several tasks at once; give each task its own.
"""
mutable struct EdgeMessages <: AbstractVector{Any}
    beliefs::Vector{Any}              # per edge: the belief, or `nothing` (no message)
    iterations::Vector{Int}           # per edge: the sweep that wrote it (0 where none)
    row::Vector{Int}                  # the block row of each edge (0: none)
    col::Vector{Int}                  # the replica of each edge in its row
    rows::Vector{Vector{Int}}         # the edges of each row, in replica order
    blocks::Vector{Any}               # per row: `nothing`, or a Message holding a BeliefBlock
end
function EdgeMessages(msgs::AbstractVector)
    n = length(msgs)
    m = EdgeMessages(Vector{Any}(nothing, n), zeros(Int, n), zeros(Int, n), zeros(Int, n), Vector{Int}[], Any[])
    for (e, x) in enumerate(msgs)
        m[e] = x
    end
    return m
end
function EdgeMessages(n::Int, rows::Vector{Vector{Int}})
    row, col = zeros(Int, n), zeros(Int, n)
    for (r, es) in enumerate(rows), (i, e) in enumerate(es)
        row[e] == 0 || throw(ArgumentError("edge $e is in two block rows"))
        row[e], col[e] = r, i
    end
    return EdgeMessages(Vector{Any}(nothing, n), zeros(Int, n), row, col, rows, Any[nothing for _ in rows])
end

Base.size(m::EdgeMessages) = size(m.beliefs)
Base.IndexStyle(::Type{EdgeMessages}) = IndexLinear()
function Base.getindex(m::EdgeMessages, e::Int)
    r = m.row[e]
    if r != 0
        b = m.blocks[r]
        b === nothing || return Message(replica(b.belief, m.col[e]), b.iteration)
    end
    b = m.beliefs[e]
    return b === nothing ? nothing : Message(b, m.iterations[e])
end
# (`Message` is defined in messages.jl, after this file: the methods test for it at run time.)
function Base.setindex!(m::EdgeMessages, v, e::Int)
    v === nothing && return _put!(m, e, nothing, 0)
    v isa Message || throw(ArgumentError("an edge holds a `Message` or `nothing`; got a $(typeof(v))"))
    return _put!(m, e, v.belief, v.iteration)
end
function Base.fill!(m::EdgeMessages, v)
    v === nothing || v isa Message || throw(ArgumentError("an edge holds a `Message` or `nothing`; got a $(typeof(v))"))
    fill!(m.beliefs, v === nothing ? nothing : v.belief)
    fill!(m.iterations, v === nothing ? 0 : v.iteration)
    fill!(m.blocks, nothing)
    return m
end

# The belief on edge `e` (or `nothing`), and the sweep that wrote it (-1 where none), without
# building a `Message`. Other stores (`_EdgeSlice`, plain vectors) hold `Message`s.
function _belief(m::EdgeMessages, e::Int)
    r = m.row[e]
    if r != 0
        b = m.blocks[r]
        b === nothing || return replica(b.belief, m.col[e])
    end
    return m.beliefs[e]
end
_belief(v, e::Int) = _message_belief(v[e])
_message_belief(::Nothing) = nothing
_message_belief(x) = x.belief
function _iteration(m::EdgeMessages, e::Int)
    r = m.row[e]
    if r != 0
        b = m.blocks[r]
        b === nothing || return b.iteration
    end
    return m.beliefs[e] === nothing ? -1 : m.iterations[e]
end
_iteration(v, e::Int) = (x = v[e]; x === nothing ? -1 : x.iteration)

# Write `belief`, produced by sweep `iteration`, to edge `e`.
function _put!(m::EdgeMessages, e::Int, belief, iteration::Int)
    _unblock_edge!(m, e)
    m.beliefs[e] = belief
    m.iterations[e] = iteration
    return m
end
_put!(v, e::Int, belief, iteration::Int) = (v[e] = Message(belief, iteration); v)

_unblock_edge!(m::EdgeMessages, e::Int) = (r = m.row[e]; r != 0 && m.blocks[r] !== nothing && _unblock!(m, r); m)

_isset(v::AbstractVector, e::Int) = v[e] !== nothing
function _isset(m::EdgeMessages, e::Int)
    r = m.row[e]
    return (r != 0 && m.blocks[r] !== nothing) || m.beliefs[e] !== nothing
end

function _unblock!(m::EdgeMessages, r::Int)
    b = m.blocks[r]
    m.blocks[r] = nothing
    for (i, e) in enumerate(m.rows[r])
        m.beliefs[e] = replica(b.belief, i)
        m.iterations[e] = b.iteration
    end
    return m
end

# Row `r` as a block: the stored block, or one built from the per-edge messages. `nothing` when
# no edge of the row has a message, `missing` when some have and some do not.
function _row_block(m::EdgeMessages, r::Int)
    b = m.blocks[r]
    b === nothing || return b.belief
    es = m.rows[r]
    k = count(e -> m.beliefs[e] !== nothing, es)
    k == 0 && return nothing
    k < length(es) && return missing
    return belief_block([m.beliefs[e] for e in es])
end

function _set_block!(m::EdgeMessages, r::Int, b::BeliefBlock, iteration::Int)
    if m.blocks[r] === nothing
        for e in m.rows[r]
            m.beliefs[e] = nothing
        end
    end
    m.blocks[r] = Message(b, iteration)
    return m
end

# The block rows of a graph: one per template edge of each plate, the edges in replica order.
_block_rows(g) = Vector{Int}[collect(pl.edges[k, :]) for pl in g.plates for k in axes(pl.edges, 1)]

Adapt.@adapt_structure PointBlock
Adapt.@adapt_structure MixtureBlock
Adapt.adapt_structure(to, b::CategoricalBlock) = CategoricalBlock(Adapt.adapt(to, b.logp), b.labels)
Adapt.adapt_structure(to, b::VectorBlock) = VectorBlock(map(x -> Adapt.adapt(to, x), b.beliefs))
Adapt.adapt_structure(to, m::EdgeMessages) = EdgeMessages(
    map(x -> Adapt.adapt(to, x), m.beliefs), copy(m.iterations), m.row, m.col, m.rows, map(x -> Adapt.adapt(to, x), m.blocks))

Adapt.adapt_structure(to, b::GaussianBlock) = GaussianBlock(Adapt.adapt(to, b.η),
    b.Λ isa AbstractMatrix ? Adapt.adapt(to, b.Λ) :
    b.Λ isa MatrixStack ? _unstacked(MatrixStack(Adapt.adapt(to, b.Λ.A))) : _stacked([Adapt.adapt(to, x) for x in b.Λ]), b.improper)
# on the host a vector of matrices, which the host's loops expect
_unstacked(s::MatrixStack) = _device_leaf(s.A) === nothing ? [s[i] for i in eachindex(s)] : s
Adapt.adapt_structure(to, b::ComponentMixtureBlock) = ComponentMixtureBlock(
    Adapt.adapt(to, b.η), map(x -> Adapt.adapt(to, x), b.Λs), Adapt.adapt(to, b.logw), b.improper)
