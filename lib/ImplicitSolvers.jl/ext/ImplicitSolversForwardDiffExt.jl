module ImplicitSolversForwardDiffExt

using ImplicitSolvers: ImplicitSolvers
using CommonSolve: CommonSolve   # init, solve! (C1)
using LinearAlgebra: UniformScaling
using ForwardDiff: Dual, partials, tagtype, value

ImplicitSolvers.primal(x::Dual) = ImplicitSolvers.primal(value(x))

const DualScalar = Union{Dual,Complex{<:Dual}}

# Form one norm without differentiating either complex magnitude at zero.
function ImplicitSolvers._gmres_hypot(a::Complex{D}, b::Complex{D}) where {D<:Dual}
    scale = max(abs(ImplicitSolvers.primal(real(a))), abs(ImplicitSolvers.primal(imag(a))),
                abs(ImplicitSolvers.primal(real(b))), abs(ImplicitSolvers.primal(imag(b))))
    iszero(scale) && return zero(real(a))
    return scale * sqrt(abs2(a / scale) + abs2(b / scale))
end

_dual_type(::Type{D}) where {D<:Dual} = D
_dual_type(::Type{Complex{D}}) where {D<:Dual} = D

# Match the tag being corrected. An operator that only captures an inner dual
# must retain it even when it is called on an input without the outer tag.
struct _Value{Tag} end
(strip::_Value)(x) = x
(strip::_Value{Tag})(x::Dual{Tag}) where {Tag} = value(x)
(strip::_Value)(x::Complex) = complex(strip(real(x)), strip(imag(x)))

struct _Partial{Tag}
    i::Int
end
(part::_Partial)(x) = zero(x)
(part::_Partial{Tag})(x::Dual{Tag}) where {Tag} = partials(x, part.i)
(part::_Partial)(x::Complex) = complex(part(real(x)), part(imag(x)))

struct _ReplaceValue end
(replace::_ReplaceValue)(x::Dual{Tag}, v) where {Tag} = Dual{Tag}(v, partials(x))
(replace::_ReplaceValue)(x::Complex, v) = complex(replace(real(x), real(v)), replace(imag(x), imag(v)))

struct _AddPartial
    i::Int
end
function (add::_AddPartial)(x::Dual{Tag,V,N}, dx) where {Tag,V,N}
    p = ntuple(j -> j == add.i ? partials(x, j) + dx : partials(x, j), Val(N))
    return Dual{Tag}(value(x), p)
end
(add::_AddPartial)(x::Complex, dx) = complex(add(real(x), real(dx)), add(imag(x), imag(dx)))

_strip_operator(f, strip, T) = v -> strip.(_correction_action(f, v, T))
_strip_operator(::Nothing, strip, T) = nothing

_correction_action(A, v, T) = ImplicitSolvers._action(A, v)
function _correction_action(A::Union{ImplicitSolvers.InPlace,ImplicitSolvers.Ldiv}, v, T)
    input = T.(v)
    return ImplicitSolvers._apply!(similar(input), A, input)
end
_correction_action(A::ImplicitSolvers.FixedPointOperator, v, T) =
    v .- _correction_action(A.vjp, v, T)

_stripper(::Type{D}) where {D<:DualScalar} = _Value{tagtype(_dual_type(D))}()
ImplicitSolvers._strip_values(v, ::Type{D}) where {D<:DualScalar} = _stripper(D).(v)
ImplicitSolvers._stripped_type(::Type{D}) where {D<:DualScalar} = typeof(_stripper(D)(zero(D)))

function ImplicitSolvers._strip_dual_operator(A::AbstractMatrix, ::Type{D}) where {D<:DualScalar}
    return eltype(A) <: DualScalar ? _stripper(D).(A) : A
end

function ImplicitSolvers._strip_dual_operator(A, ::Type{D}) where {D<:DualScalar}
    return _strip_operator(A, _stripper(D), D)
end

function ImplicitSolvers._strip_dual_level(A, b, left, right, ::Type{D}) where {D<:DualScalar}
    strip = _stripper(D)
    op = ImplicitSolvers._strip_dual_operator(A, D)
    return op, strip.(b), _strip_operator(left, strip, D), _strip_operator(right, strip, D)
end

# The tangent system A ẋ = ḃ - Ȧx has residual ṙ = ḃ - partials(Ax), and its scale is that of its
# right-hand side, ‖A ẋ‖ at the solution. partials(Ax) = Ȧx + Aẋ alone is not a scale: with a plain b it
# equals -ṙ (LP-084, Mistral's F1). `gain` = ‖Ax‖/‖x‖ of the primal solve estimates ‖A ẋ‖ by gain·‖ẋ‖ without
# another product.
function _meets_tolerance(r, b, ax, x, gain, tol)
    P = ImplicitSolvers._primal_norm
    scale = max(P(b), P(ax), gain * P(x))
    return ImplicitSolvers._status(P(r), scale, tol) === :converged
end
function _meets_tolerance(r::AbstractVector{D}, b, ax, x, gain, tol) where {D<:DualScalar}
    return _nested_meets_tolerance(r, b, ax, x, gain, tol, _dual_type(D))
end
function _nested_meets_tolerance(r, b, ax, x, gain, tol, ::Type{Dual{Tag,V,N}}) where {Tag,V,N}
    strip = _Value{Tag}()
    _meets_tolerance(strip.(r), strip.(b), strip.(ax), strip.(x), gain, tol) || return false
    for i in 1:N
        part = _Partial{Tag}(i)
        _meets_tolerance(part.(r), part.(b), part.(ax), part.(x), gain, tol) || return false
    end
    return true
end

function _gain(x, ax)
    nx = ImplicitSolvers._primal_norm(x)
    return iszero(nx) ? zero(nx) : ImplicitSolvers._primal_norm(ax) / nx
end

# A one-shot solve historically discovered a captured dual from the first product.
# Keep the product if inference couldn't determine its type, so a stateful action
# still sees the same calls. Explicit caches always use the type chosen at init.
mutable struct FirstProduct{A,V}
    A::A
    first::Union{Nothing,V}
end
function (op::FirstProduct)(v)
    first = op.first
    first === nothing && return ImplicitSolvers._action(op.A, v)
    op.first = nothing
    return first
end

function _discovery_input(b, alg, T, u0)
    proto = u0 === nothing ? b : ImplicitSolvers._vector_value(u0, length(b))
    v = similar(proto, T)
    if alg isa ImplicitSolvers.DenseSolve
        v .= (1:length(v)) .== 1
    elseif u0 === nothing
        fill!(v, zero(T))
    else
        ImplicitSolvers._copy_product!(v, u0)
    end
    return v
end

function _discovered_type(::Type{S}, T) where {S}
    return S <: AbstractVector{<:DualScalar} && isconcretetype(S) ? promote_type(T, eltype(S)) : T
end

function _discover(A, b, alg, T, u0)
    S = Base.promote_op(ImplicitSolvers._action, typeof(A), typeof(b))
    isconcretetype(S) && return A, _discovered_type(S, T)
    first = ImplicitSolvers._action(A, _discovery_input(b, alg, T, u0))
    return FirstProduct{typeof(A),typeof(first)}(A, first), _discovered_type(typeof(first), T)
end

function ImplicitSolvers._legacy_setup(A, b::AbstractVector, alg, left, right, u0)
    T = ImplicitSolvers._working_type(A, b, left, right)
    isempty(b) && return A, T
    if !(A isa Union{AbstractMatrix,ImplicitSolvers.InPlace}) &&
            !(alg isa ImplicitSolvers.MINRES && u0 === nothing && iszero(ImplicitSolvers._primal_norm(b))) &&
            !(alg isa ImplicitSolvers.KrylovJL && !isfinite(ImplicitSolvers._primal_norm(b)))
        ImplicitSolvers._check_operator(A, length(b))
        ImplicitSolvers._check_preconditioners(alg, left, right)
        A, T = _discover(A, b, alg, T, u0)
    end
    if alg isa ImplicitSolvers.GMRES
        for P in (left, right)
            P isa Union{Nothing,AbstractMatrix,UniformScaling,ImplicitSolvers.InPlace,ImplicitSolvers.Ldiv} && continue
            T = _discovered_type(Base.promote_op(ImplicitSolvers._action, typeof(P), typeof(b)), T)
        end
    end
    return A, T
end

struct CorrectionCache{C}
    solve::C
end

function ImplicitSolvers._correction_cache(A, b, x, opts, ::Type{D}) where {D<:DualScalar}
    opts.alg isa ImplicitSolvers.DenseSolve && return nothing
    strip = _stripper(D)
    op = _strip_operator(A, strip, D)
    left, right = _strip_operator(opts.left, strip, D), _strip_operator(opts.right, strip, D)
    S = ImplicitSolvers._stripped_type(D)
    rhs = fill!(similar(x, S), zero(S))
    problem = ImplicitSolvers.LinearSystem(op, rhs)
    return CorrectionCache(CommonSolve.init(problem, opts.alg; opts.tol, opts.maxiters, left, right))
end

function ImplicitSolvers._replace_correction!(cache::CorrectionCache, A, x)
    T = eltype(x)
    ImplicitSolvers.reinit!(cache.solve; A=_strip_operator(A, _stripper(T), T))
    return nothing
end

function ImplicitSolvers._tangent_refine!(cache::ImplicitSolvers.LinearCache{Op,B,X,W,O,C},
        ax, r, report) where {Op,B,X,W,O,C<:CorrectionCache}
    (; A, b, x, opts, correction) = cache
    return _refine(A, b, x, ax, r, report, opts.tol, correction, _dual_type(eltype(x)))
end

function _refine(apply, b, x, ax, r, report, tol, cache,
        ::Type{Dual{Tag,V,N}}) where {Tag,V,N}
    reason, steps, nfe = report.reason, report.iterations, report.nfe
    if r === nothing
        # MINRES returns immediately for a zero primal right-hand side.
        ax = ImplicitSolvers._apply!(similar(x), apply, x)
        r = b .- ax
        nfe += 1
        report = ImplicitSolvers._report(reason, steps, report.residual, nfe)
    end

    strip = _Value{Tag}()
    if V <: Dual
        op = cache.solve.A
        # First repair the inner solution. Changing it can change the mixed residual.
        v = strip.(x)
        _, inner = _refine(op, strip.(b), v, strip.(ax), strip.(r), report,
                           tol, cache.solve.correction, V)
        # Adopt the inner repair when it did work, and also when it failed without work:
        # an inner nonfinite tangent (a failed correction solve adds no `nfe`) must not
        # leave the outer report converged (IS-M3).
        if inner.nfe != nfe || inner.reason !== :converged
            x .= _ReplaceValue().(x, v)
            ax = ImplicitSolvers._apply!(similar(x), apply, x)
            r = b .- ax
            reason, steps, nfe = inner.reason, inner.iterations, inner.nfe + 1
        end
    end

    gain = _gain(x, ax)
    for i in 1:N
        part = _Partial{Tag}(i)
        dr = part.(r)
        _meets_tolerance(dr, part.(b), part.(ax), part.(x), gain, tol) && continue
        ImplicitSolvers.reinit!(cache.solve; b=dr)
        dx, correction = CommonSolve.solve!(cache.solve)
        x .= _AddPartial(i).(x, dx)
        steps += correction.iterations
        nfe += correction.nfe
        reason === :converged && (reason = correction.reason)
    end
    return x, ImplicitSolvers._report(reason, steps, report.residual, nfe)
end

end
