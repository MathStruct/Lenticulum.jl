abstract type AbstractRootSolver end

"""
    Picard(; damping=1)

Fixed-point iteration `u ← u - damping * F(u)`. A contractive iteration converges
from initial guesses in its contraction region.
"""
struct Picard{T<:Real} <: AbstractRootSolver
    damping::T
end
Picard(; damping=1) = Picard(damping)

"""
    Broyden(; init_scale=1)

Good inverse Broyden with initial inverse `init_scale * I`. Stores a dense
approximate inverse Jacobian and updates it from successive secant pairs.
"""
struct Broyden{T<:Real} <: AbstractRootSolver
    init_scale::T
end
Broyden(; init_scale=1) = Broyden(init_scale)

"""
    LimitedBroyden(; memory=20, init_scale=1)

Good inverse Broyden with at most `memory` rank-one corrections to `init_scale * I`.
Drops the oldest correction when the history fills.
"""
struct LimitedBroyden{T<:Real} <: AbstractRootSolver
    memory::Int
    init_scale::T

    function LimitedBroyden(; memory::Int=20, init_scale::Real=1)
        memory > 0 || throw(ArgumentError("memory must be positive"))
        return new{typeof(init_scale)}(memory, init_scale)
    end
end

"""
    RootEquation(F, u0)

The root equation `F(u) = 0` started from `u0`. `F` is an out-of-place residual
`u -> F(u)` returning a vector of the same length, or an [`InPlace`](@ref) residual
`F!(r, u)` that writes it into `r`.
"""
struct RootEquation{F,U<:AbstractVector}
    F::F
    u0::U
end

struct BroydenState{M,S,XR,X}
    H::M
    scale::S
    dr::XR
    Hdr::X
    direction::X
    tmp::X
    left::X
    right::X
end

# The retained secant pairs are a ring of preallocated vectors, read oldest first.
"""
    LimitedBroydenState

Preallocated secant pairs and scratch buffers for a limited-memory Broyden solve.

Not safe to use from several tasks at once; give each task its own.
"""
mutable struct LimitedBroydenState{S,XR,X}
    a::Vector{X}
    b::Vector{X}
    scale::S
    start::Int
    len::Int
    dr::XR
    Hdr::X
    direction::X
    tmp::X
    left::X
    right::X
end

# The start and a step-zero result stay in `float(eltype(u0))`, or in the requested element
# type when `eltype` is supplied, and the residuals in the type `F` returns, as in the
# out-of-place code before the cache: the first step adds to the start in its own type, and
# the stopping bound is taken in the residual's precision.
"""
    RootCache

Reusable root solve data and scratch buffers.

Not safe to use from several tasks at once; give each task its own.
"""
mutable struct RootCache{F,G,X0,X,XR,S,O}
    F::F
    alg::G
    start::X0
    out0::X0
    start_type::Type
    u::X
    unew::X
    r::XR
    rnew::XR
    step::X
    scratch::X
    state::S
    tol::O
    maxiters::Int
    pending::Bool
end

"""
    init(problem::RootEquation, alg; tol=Tolerance(), maxiters=100, eltype)

Prepare a root-solver cache for one task. The iterates' element type defaults to that
of `float.(u0)` promoted with the residual's, and the residuals keep the type `F`
returns: an out-of-place `F` is evaluated once at `float.(u0)` to find it, and that
evaluation is the first `solve!`'s initial one. With an [`InPlace`](@ref) residual both
default to `float(eltype(u0))`; `eltype` sets both. An out-of-place `F` is passed a copy
of the iterate, so it may keep its argument, and its result is copied into the cache;
a later result of a wider type throws an `ArgumentError` naming `eltype`. An `InPlace`
residual must not keep its arguments, which are the cache's buffers. With an explicit
`eltype` the start and every buffer are allocated in that type, so an `InPlace` residual
sees its output buffer and its iterates in it. The solver's
coefficients (`damping`, `init_scale`) are checked here, even if no step is taken.
"""
function init(problem::RootEquation, alg::AbstractRootSolver;
              tol::Tolerance=Tolerance(), maxiters::Int=100, eltype::Union{Nothing,Type}=nothing)
    maxiters >= 0 || throw(ArgumentError("maxiters must be nonnegative"))
    F, u0 = problem.F, problem.u0
    n = length(u0)
    r0 = nothing
    if eltype !== nothing
        T = TR = eltype
    elseif F isa InPlace
        T = TR = float(Base.eltype(u0))
    else
        uf = float.(u0)
        r0 = _vector_value(F(uf), n)
        TR = Base.eltype(r0)
        T = promote_type(Base.eltype(uf), TR)
    end
    # The start keeps `float(eltype(u0))` unless an element type was requested: an InPlace
    # residual's first callback then sees its buffers in that type (IS-M4).
    start = copyto!(similar(u0, eltype === nothing ? float(Base.eltype(u0)) : T, n), u0)
    u = similar(u0, T, n)
    r = similar(u0, TR, n)
    r0 === nothing || _copy_product!(r, r0)
    state = _root_cache_state(alg, start, r, u, maxiters)
    return RootCache(F, alg, start, similar(start), Base.eltype(u0), u, similar(u), r, similar(r),
                     similar(u), similar(u), state, tol, maxiters, r0 !== nothing)
end

# The coefficient takes the precision of the start and the residual, as before the cache.
_root_cache_state(alg::Picard, start, r, u, maxiters) = _root_coefficient(start, r, alg.damping)

function _root_cache_state(alg::Broyden, start, r, u, maxiters)
    scale = _root_coefficient(start, r, alg.init_scale)
    n = length(u)
    return BroydenState(similar(u, n, n), scale, similar(r), ntuple(_ -> similar(u), Val(5))...)
end

function _root_cache_state(alg::LimitedBroyden, start, r, u, maxiters)
    scale = _root_coefficient(start, r, alg.init_scale)
    # At most one pair per step is kept, so a budget below `memory` never drops one.
    capacity = min(alg.memory, maxiters)
    a = [similar(u) for _ in 1:capacity]
    b = [similar(u) for _ in 1:capacity]
    return LimitedBroydenState(a, b, scale, 1, 0, similar(r), ntuple(_ -> similar(u), Val(5))...)
end

"""
    reinit!(cache::RootCache; F, u0)

Replace the residual or the start and reuse the cache. A new `F` must have the
cache's residual type (a new closure of the same method does); a new `u0` must have
the length and element type of the original.
"""
function reinit!(cache::RootCache; F=nothing, u0=nothing)
    if F !== nothing
        typeof(F) === typeof(cache.F) || throw(ArgumentError("expected residual type $(typeof(cache.F))"))
    end
    u0 === nothing || _check_replacement(u0, length(cache.u), cache.start_type)
    F === nothing || (cache.F = F)
    u0 === nothing || copyto!(cache.start, u0)
    (F === nothing && u0 === nothing) || (cache.pending = false)
    return cache
end

_root_residual!(y, F::InPlace, u) = (F.f!(y, u); y)
# An out-of-place residual gets its own copy of the iterate, which it may keep.
_root_residual!(y, F, u) = _copy_product!(y, F(copy(u)))

"""
    solve!(cache::RootCache)

Return `(u, report)`. `u` is one of the cache's buffers, and the next `solve!`
overwrites it: copy it to keep this solution. Each solve starts from the cache's
`u0`. The report counts the initial evaluation and one per completed step. A solve
that takes no step returns `u` in the start's type: `float(eltype(u0))`, or the
element type requested at `init` when one was supplied.
"""
function solve!(cache::RootCache)
    start, maxiters = cache.start, cache.maxiters
    r, rnew = cache.r, cache.rnew
    cache.pending || _root_residual!(r, cache.F, start)
    cache.pending = false
    _clear_history!(cache.state)
    n = _primal_norm(r)
    status = _status(n, _primal_norm(start), cache.tol)
    if status !== :continue || iszero(maxiters)
        reason = status === :continue ? :maxiters : status
        return copyto!(cache.out0, start), _report(reason, 0, n, 1)
    end

    _reset_inverse!(cache.state)
    u, unew = cache.u, cache.unew
    status, n = _root_try!(cache, start, r, unew, rnew)
    k = 1
    while true
        status === :continue || return unew, _report(status, k, n, k + 1)
        k == maxiters && return unew, _report(:maxiters, maxiters, n, maxiters + 1)
        u, unew = unew, u
        r, rnew = rnew, r
        k += 1
        status, n = _root_try!(cache, u, r, unew, rnew)
    end
end

# One step from `u` with residual `r` into `unew` and `rnew`. The first step starts from the
# cache's start, in its own type; a function barrier keeps both calls type-stable.
function _root_try!(cache, u, r, unew, rnew)
    state, step = cache.state, cache.step
    _root_step!(step, state, r)
    unew .= u .+ step
    _root_residual!(rnew, cache.F, unew)
    n = _primal_norm(rnew)
    status = _status(n, _primal_norm(unew), cache.tol)
    status === :nonfinite && return status, n
    status === :continue && _unchanged!(cache.scratch, unew, u) && return :stalled, n
    _update_inverse!(state, cache.alg, rnew, r, step)
    return status, n
end

"""
    broyden_history(cache::RootCache)

Return `(; a, b, scale)` for a [`LimitedBroyden`](@ref) cache after `solve!`: the final
inverse approximation `scale * I + sum(ai * bi')`, with copies of the retained pairs,
oldest first.
"""
function broyden_history(cache::RootCache{<:Any,<:LimitedBroyden})
    h = cache.state
    X = typeof(cache.u)
    a, b = X[], X[]
    for i in 1:h.len
        k = mod1(h.start + i - 1, length(h.a))
        push!(a, copy(h.a[k]))
        push!(b, copy(h.b[k]))
    end
    return (; a, b, scale=h.scale)
end

"""
    solve_root(F, u0::AbstractVector, alg; tol=Tolerance(), maxiters=100, history=nothing)

Return `(u, report)` for the root equation `F(u) = 0` using a fresh cache; see
[`RootEquation`](@ref). Supply an out-of-place residual with the same length as `u0`,
or an [`InPlace`](@ref) one. The report counts the initial evaluation and one
evaluation per completed step. With [`LimitedBroyden`](@ref), pass a `Ref{Any}()` as
`history` to receive `(; a, b, scale)` describing the final inverse approximation
`scale * I + sum(ai * bi')`.
"""
function solve_root(F, u0::AbstractVector, alg::AbstractRootSolver;
                    tol::Tolerance=Tolerance(), maxiters::Int=100, history=nothing)
    maxiters >= 0 || throw(ArgumentError("maxiters must be nonnegative"))
    history === nothing || alg isa LimitedBroyden ||
        throw(ArgumentError("history is available with LimitedBroyden"))
    cache = init(RootEquation(F, u0), alg; tol, maxiters)
    result = solve!(cache)
    history === nothing || (history[] = broyden_history(cache))
    return result
end

function _vector_value(v, n)
    v isa AbstractVector && length(v) == n ||
        throw(DimensionMismatch("expected an output vector of length $n"))
    return v
end

function _root_coefficient(u, r, x)
    T = promote_type(_primal_type(eltype(u)), _primal_type(eltype(r)))
    scale = T(primal(x))
    isfinite(scale) ||
        throw(ArgumentError("root solver coefficients must be finite in the working precision"))
    return scale
end

_clear_history!(state) = nothing
function _clear_history!(h::LimitedBroydenState)
    h.start, h.len = 1, 0
    return nothing
end

_reset_inverse!(state) = nothing
function _reset_inverse!(h::BroydenState)
    indices = 1:size(h.H, 1)
    h.H .= h.scale .* (indices .== indices')
    return nothing
end

# H = scale * I + Σ aᵢ bᵢ'. Swapping the histories applies H'. Used on retained histories.
function _broyden_product(a, b, scale, v)
    out = scale .* v
    for (ai, bi) in zip(a, b)
        out .+= ai .* dot(bi, v)
    end
    return out
end

# The same sum over the ring, in place and oldest first. `transpose` swaps the roles of a and b.
function _ring_product!(out, h::LimitedBroydenState, v, transpose::Bool)
    out .= h.scale .* v
    for i in 1:h.len
        k = mod1(h.start + i - 1, length(h.a))
        ai, bi = transpose ? (h.b[k], h.a[k]) : (h.a[k], h.b[k])
        out .+= ai .* dot(bi, v)
    end
    return out
end

function _root_step!(step, scale, r)
    step .= (-scale) .* r
    return step
end
function _root_step!(step, h::BroydenState, r)
    mul!(step, h.H, r)
    step .= .-step
    return step
end
function _root_step!(step, h::LimitedBroydenState, r)
    _ring_product!(step, h, r, false)
    step .= .-step
    return step
end

# Normalizing the secant vectors makes the denominator guard relative to ‖step‖‖HΔr‖.
# Keeping the norms as primal scaling factors also avoids forming their product.
# Reads `h.Hdr`; writes `h.direction` and `h.left`, and returns whether to update.
function _broyden_update!(h, step)
    nstep, nHdr = _primal_norm(step), _primal_norm(h.Hdr)
    (isfinite(nstep) && isfinite(nHdr) && nstep > 0 && nHdr > 0) || return false
    h.direction .= step ./ nstep
    h.tmp .= h.Hdr ./ nHdr
    denom = dot(h.direction, h.tmp)
    value = abs(primal(denom))
    value > sqrt(eps(typeof(value))) || return false
    h.left .= (step .- h.Hdr) ./ nHdr ./ denom
    return true
end

_update_inverse!(scale, ::Picard, rnew, r, step) = nothing

function _update_inverse!(h::BroydenState, ::Broyden, rnew, r, step)
    h.dr .= rnew .- r
    mul!(h.Hdr, h.H, h.dr)
    _broyden_update!(h, step) || return nothing
    mul!(h.right, h.H', h.direction)
    h.H .+= h.left .* h.right'
    return nothing
end

function _update_inverse!(h::LimitedBroydenState, ::LimitedBroyden, rnew, r, step)
    h.dr .= rnew .- r
    _ring_product!(h.Hdr, h, h.dr, false)
    _broyden_update!(h, step) || return nothing
    _ring_product!(h.right, h, h.direction, true)
    m = length(h.a)
    if h.len == m
        k = h.start
        h.start = mod1(h.start + 1, m)
    else
        h.len += 1
        k = mod1(h.start + h.len - 1, m)
    end
    copyto!(h.a[k], h.left)
    copyto!(h.b[k], h.right)
    return nothing
end
