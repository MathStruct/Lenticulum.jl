module ImplicitSolversKrylovExt

using LinearAlgebra: LinearAlgebra, I, UniformScaling, mul!
using CommonSolve: init, solve!   # the verbs are CommonSolve's (C1)
using ImplicitSolvers: ImplicitSolvers, KrylovJL, Ldiv, _apply!, _bound, _krylov_result!,
    _primal_norm, _primal_type, _report, _residual!, _status, _strip_dual_level, _unchanged!,
    primal, reinit!, LinearSystem
import Krylov

struct MulAction{T,F}
    n::Int
    product!::F
end
MulAction(::Type{T}, n, f::F) where {T,F} = MulAction{T,F}(n, f)
Base.size(A::MulAction) = (A.n, A.n)
Base.size(A::MulAction, d::Integer) = d <= 2 ? A.n : 1
Base.eltype(::MulAction{T}) where {T} = T
LinearAlgebra.mul!(y::AbstractVector, A::MulAction, x::AbstractVector) = A.product!(y, x)
LinearAlgebra.ldiv!(y::AbstractVector, A::MulAction, x::AbstractVector) = A.product!(y, x)

mutable struct CountedProduct{A}
    A::A
    count::Int
end
function (p::CountedProduct)(y, x)
    p.count += 1
    return _apply!(y, p.A, x)
end

_primal_values(P::AbstractMatrix) = _primal_type(eltype(P)) === eltype(P) ? P : ImplicitSolvers.primal.(P)
_primal_values(P::UniformScaling) = UniformScaling(ImplicitSolvers.primal(P.λ))

function _check_ldiv(ldiv, ::Type{T}) where {T}
    if ldiv && T <: Number && _primal_type(T) !== float(T)
        throw(ArgumentError("KrylovJL with ldiv=true does not support dual numbers"))
    end
end

_preconditioner(::Nothing, alg, b) = I
_preconditioner(P::ImplicitSolvers.InPlace, alg, b) = _inverse_action(P, b)
function _preconditioner(P::Ldiv, alg, b)
    _check_ldiv(true, eltype(P.P))
    return P.P
end
function _preconditioner(P, alg, b)
    if alg.ldiv
        _check_ldiv(true, eltype(P))
        return P
    end
    return _inverse_action(P, b)
end
_inverse_action(P::Union{AbstractMatrix,UniformScaling}, b) = _primal_values(P)
_inverse_action(P::ImplicitSolvers.InPlace, b) =
    MulAction(eltype(b), length(b), (y, x) -> _apply!(y, P, x))
# A dual carried by a preconditioner alone does not affect the solution (LP-087).
_inverse_action(P, b) = MulAction(eltype(b), length(b), (y, x) -> _primal_product!(y, P(x)))

function _primal_product!(y, product)
    v = ImplicitSolvers._vector_value(product, length(y))
    T = eltype(v)
    return ImplicitSolvers._copy_product!(y, _primal_type(T) === T ? v : ImplicitSolvers.primal.(v))
end

# Krylov uses a single ldiv flag for both sides. Adapt the other side when it
# represents an inverse action and only one side is an Ldiv wrapper.
function _krylov_preconditioner(P, alg, b, ldiv)
    action = _preconditioner(P, alg, b)
    if ldiv && !alg.ldiv && !(P isa Union{Nothing,Ldiv})
        return MulAction(eltype(b), length(b), (y, x) -> mul!(y, action, x))
    end
    return action
end

struct KrylovWorkspace{W,X,O,M,N}
    workspace::W
    r::X
    ax::X
    rhs::X
    op::O
    left::M
    right::N
    ldiv::Bool
end

function _krylov_workspace(alg, op, b)
    alg.method === :gmres && return Krylov.GmresWorkspace(op, b; memory=alg.memory)
    alg.method === :minres && return Krylov.MinresWorkspace(op, b)
    return Krylov.CgWorkspace(op, b)
end

function _reserve!(ws::Krylov.GmresWorkspace, left, right, x)
    ws.Δx = similar(x)
    left === I || (ws.q = similar(x))
    right === I || (ws.p = similar(x))
    return nothing
end
function _reserve!(ws::Krylov.MinresWorkspace, left, right, x)
    left === I || (ws.v = similar(x))
    return nothing
end
function _reserve!(ws::Krylov.CgWorkspace, left, right, x)
    left === I || (ws.z = similar(x))
    return nothing
end

function ImplicitSolvers._workspace(alg::KrylovJL, A, b, x::AbstractVector{T}, opts) where {T}
    ldiv = alg.ldiv || opts.left isa Ldiv || opts.right isa Ldiv
    _check_ldiv(ldiv, T)
    if _primal_type(T) !== T
        return _dual_workspace(A, b, x, opts)
    end
    rhs = similar(x)
    op = MulAction(T, length(x), CountedProduct(A, 0))
    M = _krylov_preconditioner(opts.left, alg, rhs, ldiv)
    N = _krylov_preconditioner(opts.right, alg, rhs, ldiv)
    ws = _krylov_workspace(alg, op, rhs)
    _reserve!(ws, M, N, x)
    sizehint!(ws.stats.residuals, opts.maxiters + 1)
    if ws isa Krylov.MinresWorkspace
        sizehint!(ws.stats.Aresiduals, opts.maxiters + 1)
        sizehint!(ws.stats.Acond, opts.maxiters + 1)
    end
    return KrylovWorkspace(ws, similar(x), similar(x), rhs, op, M, N, ldiv)
end

function ImplicitSolvers._replace_operator!(work::KrylovWorkspace, A, x, opts)
    work.op.product!.A = A
    return nothing
end

function _attempt!(ws::Krylov.GmresWorkspace, work, atol, itmax)
    Krylov.gmres!(ws, work.op, work.rhs; M=work.left, N=work.right, work.ldiv,
                  atol, rtol=zero(atol), itmax, history=true, restart=true)
    return true
end
function _attempt!(ws::Krylov.MinresWorkspace, work, atol, itmax)
    # Disable the optional forward-error and condition-number exits.
    rt = zero(atol)
    Krylov.minres!(ws, work.op, work.rhs; M=work.left, work.ldiv,
                   atol, rtol=rt, etol=rt, conlim=rt, itmax, history=true)
    return true
end
function _attempt!(ws::Krylov.CgWorkspace, work, atol, itmax)
    try
        Krylov.cg!(ws, work.op, work.rhs; M=work.left, work.ldiv,
                   atol, rtol=zero(atol), itmax, history=true)
    catch err
        err isa ErrorException && occursin("not symmetric positive definite", err.msg) || rethrow()
        finite = all(isfinite, ws.r) && all(isfinite, ws.z)
        finite && throw(ArgumentError(
            "KrylovJL(:cg): the preconditioner is not positive definite (Krylov.jl: $(err.msg))"))
        return false
    end
    return true
end

function ImplicitSolvers._solve!(work::KrylovWorkspace, cache)
    (; workspace, op, rhs, r, ax) = work
    (; A, b, x, opts) = cache
    (; tol, maxiters) = opts
    scale = _primal_norm(b)
    isfinite(scale) || return x, _report(:nonfinite, 0, scale, 0)

    residual = _residual!(r, ax, A, x, b)
    status = _status(residual, scale, tol)
    status === :continue || return x, _report(status, 0, residual, 1)
    iszero(maxiters) && return x, _report(:maxiters, 0, residual, 1)

    rhs .= b
    op.product!.count = 0
    workspace.warm_start = false
    cache.has_start && Krylov.warm_start!(workspace, x)
    bound = _bound(tol, scale, typeof(residual))
    target = bound
    iterations, checks = 0, 1
    while true
        successful = _attempt!(workspace, work, target, maxiters - iterations)
        stats = workspace.stats
        iterations += stats.niter
        successful || return x, _report(:nonfinite, iterations, residual, op.product!.count + checks)

        candidate = workspace.x
        next_residual = _residual!(r, ax, A, candidate, b)
        checks += 1
        nfe = op.product!.count + checks
        status = _status(next_residual, scale, tol)
        if status !== :continue || iterations == maxiters
            copyto!(x, candidate)
            return x, _report(status === :continue ? :maxiters : status, iterations, next_residual, nfe)
        end
        if next_residual >= residual || _unchanged!(r, candidate, x)
            return x, _report(:stalled, iterations, residual, nfe)
        end

        # A nonfinite backend residual history entry is not a usable retry target; fall back
        # to the recomputed true residual (IS-L4 residual guard).
        history = last(stats.residuals)
        target = min(target, (bound / next_residual) *
                            (isfinite(primal(history)) ? history : next_residual))
        copyto!(x, candidate)
        residual = next_residual
        Krylov.warm_start!(workspace, x)
    end
end

struct DualWorkspace{C,X}
    primal::C
    r::X
    ax::X
end

function _dual_workspace(A, b, x, opts)
    op, rhs, left, right = _strip_dual_level(A, b, opts.left, opts.right, eltype(x))
    S = ImplicitSolvers._stripped_type(eltype(x))
    cache = init(LinearSystem(op, rhs), opts.alg; opts.tol, opts.maxiters, left, right, eltype=S)
    return DualWorkspace(cache, similar(x), similar(x))
end

function ImplicitSolvers._replace_operator!(work::DualWorkspace, A, x, opts)
    op = ImplicitSolvers._strip_dual_operator(A, eltype(x))
    reinit!(work.primal; A=op)
    return nothing
end

function ImplicitSolvers._solve!(work::DualWorkspace, cache)
    (; A, b, x, opts) = cache
    # A nonfinite right-hand side returns before any product, as the plain path does and as the
    # solver did before the caches (Mistral's review of Q11a, F1).
    scale = _primal_norm(b)
    isfinite(scale) || return x, _report(:nonfinite, 0, scale, 0)
    # This probe was part of wrapper type discovery for a callable capturing a dual
    # when the caller supplied a plain right-hand side.
    probes = if cache.has_start
        residual = _residual!(work.r, work.ax, A, x, b)
        status = _status(residual, _primal_norm(b), opts.tol)
        if status !== :continue
            return _krylov_result!(cache, work.ax, work.r, _report(status, 0, residual, 1))
        end
        1
    elseif A isa Union{AbstractMatrix,ImplicitSolvers.InPlace}
        0
    else
        input = fill!(similar(x, float(eltype(b))), zero(float(eltype(b))))
        ImplicitSolvers._vector_value(ImplicitSolvers._action(A, input), length(x))
        1
    end
    rhs = ImplicitSolvers._strip_values(b, eltype(x))
    u0 = cache.has_start ? ImplicitSolvers._strip_values(x, eltype(x)) : nothing
    reinit!(work.primal; b=rhs, u0)
    xvalue, report = solve!(work.primal)
    x .= xvalue
    nfe = report.nfe + probes
    report.converged || return x, _report(report.reason, report.iterations, report.residual, nfe)
    _residual!(work.r, work.ax, A, x, b)
    return _krylov_result!(cache, work.ax, work.r,
                           _report(report.reason, report.iterations, report.residual, nfe + 1))
end

end
