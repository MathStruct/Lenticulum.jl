# Frozen from e3603fc06 before changing the linear solver paths.
module ReferenceSolvers

using LinearAlgebra

"""
    primal(x)

Return the value used for solver decisions and diagnostics. This is the identity by
default. With ForwardDiff loaded, it recursively unwraps dual numbers, also inside a
complex number.
"""
primal(x) = x
# A complex number of duals (complex GMRES under ForwardDiff): unwrap each part (LP-082).
primal(z::Complex) = complex(primal(real(z)), primal(imag(z)))

"""
    Tolerance(; atol=nothing, rtol=nothing)

Require the residual norm to be at most `atol + rtol * scale`. Each `nothing` uses
`max(1e-9, 30eps(T))` in the primal residual's precision `T`. Root solves use the
iterate norm as their scale and linear solves use the right-hand-side norm.
"""
struct Tolerance{A<:Union{Nothing,Real},R<:Union{Nothing,Real}}
    atol::A
    rtol::R

    function Tolerance(atol::A, rtol::R) where {A<:Union{Nothing,Real},R<:Union{Nothing,Real}}
        _check_tolerance(:atol, atol); _check_tolerance(:rtol, rtol)
        return new{A,R}(atol, rtol)
    end
end
Tolerance(; atol=nothing, rtol=nothing) = Tolerance(atol, rtol)

# A negative or NaN bound can never be met by a zero residual, so a solver would run on past an
# exact solution (GLM's review of W1, F1): refused.
_check_tolerance(name, ::Nothing) = nothing
function _check_tolerance(name, x::Real)
    v = primal(x)
    (isnan(v) || v < 0) && throw(ArgumentError("$name must be non-negative and not NaN; got $x"))
    return nothing
end

_primal_type(::Type{T}) where {T} = typeof(primal(float(zero(T))))
_primal_norm(x) = _primal_type(eltype(x)) === eltype(x) ? norm(x) : norm(primal.(x))

function _bound(tol, scale, ::Type{T}) where {T}
    default = max(T(1e-9), T(30) * eps(T))
    atol = tol.atol === nothing ? default : T(primal(tol.atol))
    rtol = tol.rtol === nothing ? default : T(primal(tol.rtol))
    return iszero(rtol) ? atol : atol + rtol * T(scale)
end

function _status(residual, scale, tol)
    isfinite(residual) && isfinite(scale) || return :nonfinite
    return residual <= _bound(tol, scale, typeof(residual)) ? :converged : :continue
end

_unchanged(x, y) = all(iszero, primal.(x .- y))

"""
    SolverReport(converged, iterations, residual, nfe, reason)

Record the status of a solve. `residual` is the primal Euclidean norm at the returned
iterate. `nfe` counts calls to the residual or linear operator. `reason` is one of
`:converged`, `:maxiters`, `:nonfinite`, and `:stalled`.
"""
struct SolverReport{R<:Real}
    converged::Bool
    iterations::Int
    residual::R
    nfe::Int
    reason::Symbol

    function SolverReport(converged::Bool, iterations::Int, residual::Real, nfe::Int, reason::Symbol)
        value = primal(residual)
        return new{typeof(value)}(converged, iterations, value, nfe, reason)
    end
end

_report(reason, iterations, residual, nfe) =
    SolverReport(reason === :converged, iterations, residual, nfe, reason)

Base.show(io::IO, r::SolverReport) = print(io,
    "SolverReport(", r.reason, ", iters=", r.iterations,
    ", residual=", round(r.residual; sigdigits=3), ", nfe=", r.nfe, ")")

abstract type AbstractLinearSolver end

"""
    DenseSolve(; spd=false)

Solve by LU, or by Cholesky when `spd=true` asserts a symmetric positive definite
matrix. Factorization uses host arrays. A callable operator is materialized by
applying it to the coordinate basis.

The report's `iterations` is `1` after a successful factorization and `0` when the
matrix has nonfinite entries or the factorization fails (the zero vector is then
returned). Callers tell a singular system from an unmet tolerance by it
(MyceliumLearning's graph adjoint does).
"""
struct DenseSolve <: AbstractLinearSolver
    spd::Bool
end
DenseSolve(; spd=false) = DenseSolve(spd)

"""
    GMRES(; restart=40, maxiters=200)

Restarted GMRES with double Gram–Schmidt and Givens rotations. `maxiters` bounds
the number of Arnoldi steps. The residual is checked with extra operator applications,
which are included in the report's `nfe`.
"""
struct GMRES <: AbstractLinearSolver
    restart::Int
    maxiters::Int

    function GMRES(; restart::Int=40, maxiters::Int=200)
        restart > 0 || throw(ArgumentError("restart must be positive"))
        maxiters >= 0 || throw(ArgumentError("maxiters must be nonnegative"))
        return new(restart, maxiters)
    end
end

"""
    MINRES(; maxiters=200)

Paige–Saunders minimum residual iteration for a Hermitian operator (real symmetric
or complex Hermitian), including indefinite systems. `maxiters` bounds the number
of Lanczos steps. The solver assumes Hermitian symmetry without checking it.
For a non-Hermitian operator the recurrence can yield a wrong iterate. If its true
residual misses the tolerance, the solve reports `:stalled` or `:maxiters` for
finite arithmetic. Preconditioning is unsupported.
"""
struct MINRES <: AbstractLinearSolver
    maxiters::Int

    function MINRES(; maxiters::Int=200)
        maxiters >= 0 || throw(ArgumentError("maxiters must be nonnegative"))
        return new(maxiters)
    end
end

"""
    KrylovJL(method::Symbol = :gmres; memory=40, maxiters=200, ldiv=false)

Use the Krylov.jl backend, which requires `using Krylov`. Choose `:gmres`,
`:minres` (Hermitian), or `:cg` (Hermitian positive definite). `memory` is the
restart length for GMRES. `maxiters` is the total primal iteration budget.

Pass approximate inverse actions or matrices as `left` and `right` to
[`linsolve`](@ref). With `ldiv=true`, pass objects supporting `ldiv!` instead.
MINRES and CG accept only a Hermitian positive definite left preconditioner.
ForwardDiff inputs use primal Krylov.jl solves and implicit tangent corrections.
Dual numbers require `ldiv=false`.
"""
struct KrylovJL <: AbstractLinearSolver
    method::Symbol
    memory::Int
    maxiters::Int
    ldiv::Bool

    function KrylovJL(method::Symbol=:gmres; memory::Int=40, maxiters::Int=200, ldiv::Bool=false)
        method in (:gmres, :minres, :cg) || throw(ArgumentError("unknown KrylovJL method: $method"))
        memory > 0 || throw(ArgumentError("memory must be positive"))
        maxiters >= 0 || throw(ArgumentError("maxiters must be nonnegative"))
        return new(method, memory, maxiters, ldiv)
    end
end

"""
    linsolve(A, b::AbstractVector, alg; tol=Tolerance(), left=nothing, right=nothing)

Return `(x, report)` for the square system `A*x = b`. Supply a square matrix
or a callable `v -> A*v` mapping vectors of length `length(b)` to vectors of the
same length. With GMRES, `left` and `right` can apply approximate inverses.
[`KrylovJL`](@ref) also accepts matrix or `ldiv!` preconditioners.
The report's residual and the initial convergence check use the true primal
residual norm and the primal norm of `b`.
DenseSolve and MINRES require both preconditioners to be `nothing`.

With ForwardDiff, Krylov solvers check the tangent residual after primal
convergence. Correction solves contribute to the report's `iterations` and
`nfe`. If any correction fails to converge, the report gives the first failure
status while `residual` still describes the primal solve.
"""
function linsolve(A, b::AbstractVector, alg::AbstractLinearSolver; tol::Tolerance=Tolerance(),
        left=nothing, right=nothing)
    if left !== nothing || right !== nothing
        alg isa DenseSolve && throw(ArgumentError("DenseSolve does not support preconditioning"))
        alg isa MINRES && throw(ArgumentError(
            "preconditioned MINRES needs a symmetric positive definite preconditioner and is not implemented"))
        alg isa KrylovJL && alg.method !== :gmres && right !== nothing &&
            throw(ArgumentError("KrylovJL(:$(alg.method)) supports only a left preconditioner"))
    end
    n = length(b)
    apply = _linear_operator(A, n)
    if n == 0
        x = float.(b)
        return x, _report(:converged, 0, _primal_norm(x), 0)
    end
    return _linsolve(A, apply, b, alg, tol, left, right)
end

_linsolve(A, apply, b, alg::KrylovJL, tol, left, right) =
    _krylovjl_solve(A, apply, b, alg, tol, left, right)

_krylovjl_solve(A, apply, b, alg::KrylovJL, tol, left, right) =
    error("KrylovJL needs Krylov.jl: run `using Krylov`")

# Implemented by the AD extension for its dual working types.
function _strip_dual_level end

function _linear_operator(A::AbstractMatrix, n)
    size(A) == (n, n) || throw(DimensionMismatch("expected a matrix of size ($n, $n)"))
    return v -> A * v
end
_linear_operator(A, n) = v -> _vector_value(A(v), n)

_host_array(a::Array) = a
_host_array(a) = Array(a)

function _dense_matrix(A::AbstractMatrix, apply, b)
    return _host_array(A), 0
end

function _dense_matrix(A, apply, b)
    n = length(b)
    T = float(eltype(b))
    indices = 1:n
    M = stack(1:n) do j
        basis = similar(b, T)
        basis .= indices .== j
        return Array(apply(basis))
    end
    return M, n
end

function _linsolve(A, apply, b, alg::DenseSolve, tol, ::Nothing, ::Nothing)
    x0 = zero.(float.(b))
    scale = _primal_norm(b)
    isfinite(scale) || return x0, _report(:nonfinite, 0, scale, 0)
    M, nfe = _dense_matrix(A, apply, b)
    if !all(isfinite ∘ primal, M)
        r = _primal_norm(b .- apply(x0))
        return x0, _report(:nonfinite, 0, r, nfe + 1)
    end
    factor = alg.spd ? cholesky(Symmetric(M); check=false) : lu(M; check=false)
    if !issuccess(factor)
        r = _primal_norm(b .- apply(x0))
        status = _status(r, scale, tol)
        return x0, _report(status === :continue ? :stalled : status, 0, r, nfe + 1)
    end
    host_x = factor \ _host_array(b)
    x = copyto!(similar(b, eltype(host_x)), host_x)
    r = _primal_norm(b .- apply(x))
    status = _status(r, scale, tol)
    return x, _report(status === :continue ? :stalled : status, 1, r, nfe + 1)
end

_precondition(::Nothing, v) = v
_precondition(precond, v) = precond(v)

_tangent_refine(apply, b, x, ax, r, report, alg, tol, left, right) = (x, report)

function _krylov_result(apply, b, x, ax, r, report, alg, tol, left, right)
    report.converged || return x, report
    return _tangent_refine(apply, b, x, ax, r, report, alg, tol, left, right)
end

function _linsolve(A, apply, b, alg::GMRES, tol, left, right)
    x0 = zero.(float.(b))
    x = x0
    ax = apply(x)
    r = b .- ax
    operator = left === nothing && right === nothing ? apply :
        v -> _precondition(left, apply(_precondition(right, v)))
    scale = _primal_norm(b)
    total, nfe = 0, 1
    while true
        residual = _primal_norm(r)
        status = _status(residual, scale, tol)
        if status !== :continue
            return _krylov_result(apply, b, x, ax, r, _report(status, total, residual, nfe),
                                  alg, tol, left, right)
        end
        total == alg.maxiters && return x, _report(:maxiters, total, residual, nfe)
        k = min(alg.restart, length(b), alg.maxiters - total)
        # With right preconditioning the cycle works in correction coordinates.
        # Map that correction back once, then keep all iterates in the original system.
        base = right === nothing ? x : x0
        target_norm = left === nothing ? nothing : residual
        candidate, steps, exit =
            _gmres_cycle(operator, base, _precondition(left, r), k, tol, scale, target_norm)
        total += steps
        nfe += steps
        exit === :nonfinite && return x, _report(exit, total, residual, nfe)

        xnew = right === nothing ? candidate : x .+ right(candidate)
        ax = apply(xnew)
        r = b .- ax
        nfe += 1
        if exit === :stalled || _unchanged(xnew, x)
            residual = _primal_norm(r)
            status = _status(residual, scale, tol)
            report = _report(status === :continue ? :stalled : status, total, residual, nfe)
            return _krylov_result(apply, b, xnew, ax, r, report, alg, tol, left, right)
        end
        x = xnew
    end
end

# Only the small least-squares problem is on the host. The basis vectors, products
# and correction to x follow the array backend of the residual.
function _gmres_cycle(apply, x, r, k, tol, scale, true_norm)
    beta = norm(r)
    iszero(primal(beta)) && return x, 0, :stalled   # nothing to do; the caller reports the residual
    target = _bound(tol, scale, typeof(primal(beta)))
    if true_norm !== nothing
        isfinite(primal(beta)) || return x, 0, :nonfinite
        # Transfer the requested relative decrease to the preconditioned residual.
        # The result is only a cycle stopping estimate.
        target = (target / true_norm) * primal(beta)
    end
    q = r ./ beta
    V = [q]
    T = eltype(q)
    H = zeros(T, k + 1, k)
    c, s = zeros(T, k), zeros(T, k)
    g = zeros(T, k + 1)
    g[1] = beta

    for j in 1:k
        w = copy(apply(V[j]))
        before = _primal_norm(w)
        isfinite(before) || return x, j, :nonfinite
        for _ in 1:2, i in 1:j
            h = dot(V[i], w)
            H[i, j] += h
            w .-= h .* V[i]
        end
        after = _primal_norm(w)
        isfinite(after) || return x, j, :nonfinite
        breakdown = after <= eps(typeof(after)) * before
        next_norm = breakdown ? zero(T) : norm(w)
        H[j + 1, j] = next_norm

        for i in 1:(j - 1)
            a, b = H[i, j], H[i + 1, j]
            H[i, j], H[i + 1, j] = c[i] * a + s[i] * b, -conj(s[i]) * a + conj(c[i]) * b
        end
        a, b = H[j, j], H[j + 1, j]
        d = _gmres_hypot(a, b)
        isfinite(primal(d)) || return x, j, :nonfinite
        iszero(primal(d)) && return _gmres_update(x, V, H, g, j - 1), j, :stalled
        c[j], s[j] = conj(a) / d, conj(b) / d
        H[j, j], H[j + 1, j] = d, zero(T)
        g[j + 1] = -conj(s[j]) * g[j]
        g[j] = c[j] * g[j]

        if j == k || breakdown || abs(primal(g[j + 1])) <= target
            return _gmres_update(x, V, H, g, j), j, :continue
        end
        push!(V, w ./ next_norm)
    end
end

_gmres_hypot(a, b) = hypot(a, b)
_gmres_hypot(a::Complex, b::Complex) = hypot(abs(a), abs(b))

function _gmres_update(x, V, H, g, j)
    j == 0 && return x
    y = UpperTriangular(view(H, 1:j, 1:j)) \ view(g, 1:j)
    xnew = similar(x, promote_type(eltype(x), eltype(y)))
    xnew .= x
    for i in 1:j
        xnew .+= y[i] .* V[i]
    end
    return xnew
end

function _linsolve(A, apply, b, alg::MINRES, tol, ::Nothing, ::Nothing)
    x = zero.(float.(b))
    scale = _primal_norm(b)
    if iszero(scale)
        return _tangent_refine(apply, b, x, nothing, nothing, _report(:converged, 0, scale, 0),
                               alg, tol, nothing, nothing)
    end
    ax = apply(x)
    r = b .- ax
    residual = _primal_norm(r)
    total, nfe = 0, 1
    while true
        status = _status(residual, scale, tol)
        if status !== :continue
            return _krylov_result(apply, b, x, ax, r, _report(status, total, residual, nfe),
                                  alg, tol, nothing, nothing)
        end
        total == alg.maxiters && return x, _report(:maxiters, total, residual, nfe)

        xnew, steps, exit = _minres_cycle(apply, x, r, alg.maxiters - total, tol, scale)
        total += steps
        nfe += steps
        exit === :nonfinite && return x, _report(exit, total, residual, nfe)

        ax = apply(xnew)
        r = b .- ax
        nfe += 1
        residual = _primal_norm(r)
        if _unchanged(xnew, x)
            status = _status(residual, scale, tol)
            report = _report(status === :continue ? :stalled : status, total, residual, nfe)
            return _krylov_result(apply, b, xnew, ax, r, report, alg, tol, nothing, nothing)
        end
        x = xnew
    end
end

function _minres_cycle(apply, x, r, steps, tol, scale)
    ϕ = norm(r)
    target = _bound(tol, scale, typeof(primal(ϕ)))
    q = r ./ ϕ
    qprev = zero.(q)
    pprev = pprev2 = qprev
    β = zero(ϕ)
    c = cprev = one(ϕ)
    s = sprev = zero(ϕ)

    for j in 1:steps
        Aq = apply(q)
        isfinite(_primal_norm(Aq)) || return x, j, :nonfinite
        α = real(dot(q, Aq))
        w = Aq .- α .* q .- β .* qprev
        βnext = norm(w)
        if !isfinite(primal(βnext))
            # A scaled norm on duals can divide by a zero primal at breakdown.
            if _primal_type(eltype(w)) === eltype(w) || !iszero(_primal_norm(w))
                return x, j, :nonfinite
            end
            βnext = zero(βnext)
        end
        breakdown = iszero(primal(βnext))
        breakdown && (βnext = zero(βnext))

        # Apply the two previous rotations to the new Lanczos column.
        # ε and δ are the two superdiagonals of the triangular factor.
        ε = sprev * β
        δ = c * cprev * β + s * α
        γbar = c * α - s * cprev * β
        γ = hypot(γbar, βnext)
        isfinite(primal(γ)) || return x, j, :nonfinite
        iszero(primal(γ)) && return x, j, :continue
        cprev, sprev = c, s
        c, s = γbar / γ, βnext / γ

        p = (q .- δ .* pprev .- ε .* pprev2) ./ γ
        x = x .+ (c * ϕ) .* p
        ϕ = -s * ϕ
        if j == steps || breakdown || abs(primal(ϕ)) <= target
            return x, j, :continue
        end
        qprev, q = q, w ./ βnext
        pprev2, pprev = pprev, p
        β = βnext
    end
end

function _vector_value(v, n)
    v isa AbstractVector && length(v) == n ||
        throw(DimensionMismatch("expected an output vector of length $n"))
    return v
end

module ImplicitSolversForwardDiffExt

import ..ReferenceSolvers
using ForwardDiff: Dual, partials, tagtype, value

ReferenceSolvers.primal(x::Dual) = ReferenceSolvers.primal(value(x))

const DualScalar = Union{Dual,Complex{<:Dual}}

# At Arnoldi breakdown the second entry is an exact zero, including its
# partials. Differentiating abs(0 + 0im) would contaminate the rotation with NaNs.
function ReferenceSolvers._gmres_hypot(a::Complex{D}, b::Complex{D}) where {D<:Dual}
    iszero(b) && return iszero(a) ? zero(real(a)) : abs(a)
    return hypot(abs(a), abs(b))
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

_strip_operator(f, strip) = v -> strip.(f(v))
_strip_operator(::Nothing, strip) = nothing

function ReferenceSolvers._strip_dual_level(A, b, left, right, ::Type{D}) where {D<:DualScalar}
    strip = _Value{tagtype(_dual_type(D))}()
    op = if A isa AbstractMatrix
        eltype(A) <: DualScalar ? strip.(A) : A
    else
        _strip_operator(A, strip)
    end
    return op, strip.(b), _strip_operator(left, strip), _strip_operator(right, strip)
end

# The tangent system A ẋ = ḃ - Ȧx has residual ṙ = ḃ - partials(Ax), and its scale is that of its
# right-hand side, ‖A ẋ‖ at the solution. partials(Ax) = Ȧx + Aẋ alone is not a scale: with a plain b it
# equals -ṙ (LP-084, Mistral's F1). `gain` = ‖Ax‖/‖x‖ of the primal solve estimates ‖A ẋ‖ by gain·‖ẋ‖ without
# another product.
function _meets_tolerance(r, b, ax, x, gain, tol)
    P = ReferenceSolvers._primal_norm
    scale = max(P(b), P(ax), gain * P(x))
    return ReferenceSolvers._status(P(r), scale, tol) === :converged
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
    nx = ReferenceSolvers._primal_norm(x)
    return iszero(nx) ? zero(nx) : ReferenceSolvers._primal_norm(ax) / nx
end

function ReferenceSolvers._tangent_refine(apply, b, x::AbstractVector{D}, ax, r,
        report, alg, tol, left, right) where {D<:DualScalar}
    return _refine(apply, b, x, ax, r, report, alg, tol, left, right, _dual_type(D))
end

function _refine(apply, b, x, ax, r, report, alg, tol, left, right,
        ::Type{Dual{Tag,V,N}}) where {Tag,V,N}
    reason, steps, nfe = report.reason, report.iterations, report.nfe
    if r === nothing
        # MINRES returns immediately for a zero primal right-hand side.
        ax = apply(x)
        r = b .- ax
        nfe += 1
        report = ReferenceSolvers._report(reason, steps, report.residual, nfe)
    end

    strip = _Value{Tag}()
    op = _strip_operator(apply, strip)
    l = _strip_operator(left, strip)
    rr = _strip_operator(right, strip)
    if V <: Dual
        # First repair the inner solution. Changing it can change the mixed
        # residual through the outer derivative of the operator.
        v, inner = ReferenceSolvers._tangent_refine(op, strip.(b), strip.(x),
            strip.(ax), strip.(r), report, alg, tol, l, rr)
        if inner.nfe != nfe
            x = _ReplaceValue().(x, v)
            ax = apply(x)
            r = b .- ax
            reason, steps, nfe = inner.reason, inner.iterations, inner.nfe + 1
        end
    end

    gain = _gain(x, ax)
    for i in 1:N
        part = _Partial{Tag}(i)
        dr = part.(r)
        _meets_tolerance(dr, part.(b), part.(ax), part.(x), gain, tol) && continue
        dx, correction = ReferenceSolvers.linsolve(op, dr, alg; tol, left=l, right=rr)
        x = _AddPartial(i).(x, dx)
        steps += correction.iterations
        nfe += correction.nfe
        reason === :converged && (reason = correction.reason)
    end
    return x, ReferenceSolvers._report(reason, steps, report.residual, nfe)
end

end

# Root solvers, frozen from 42ce1c278 before Q11b (`vault/Design/Solver Caches.md`).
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
    solve_root(F, u0::AbstractVector, alg; tol=Tolerance(), maxiters=100, history=nothing)

Return `(u, report)` for the root equation `F(u) = 0`. Supply an out-of-place residual
with the same length as `u0`. The report counts the initial evaluation and one
evaluation per completed step. With [`LimitedBroyden`](@ref), pass a `Ref{Any}()` as
`history` to receive `(; a, b, scale)` describing the final inverse approximation
`scale * I + sum(ai * bi')`.
"""
function solve_root(F, u0::AbstractVector, alg::AbstractRootSolver;
                    tol::Tolerance=Tolerance(), maxiters::Int=100, history=nothing)
    maxiters >= 0 || throw(ArgumentError("maxiters must be nonnegative"))
    history === nothing || alg isa LimitedBroyden ||
        throw(ArgumentError("history is available with LimitedBroyden"))
    u = float.(u0)
    r = _vector_value(F(u), length(u))
    n = _primal_norm(r)
    status = _status(n, _primal_norm(u), tol)
    if status !== :continue || iszero(maxiters)
        history === nothing || (history[] = _root_state(alg, u, r))
        reason = status === :continue ? :maxiters : status
        return u, _report(reason, 0, n, 1)
    end

    state = _root_state(alg, u, r)
    history === nothing || (history[] = state)
    for k in 1:maxiters
        step = _root_step(state, alg, r)
        unew = u .+ step
        rnew = _vector_value(F(unew), length(u))
        n = _primal_norm(rnew)
        status = _status(n, _primal_norm(unew), tol)
        status === :nonfinite && return unew, _report(status, k, n, k + 1)
        if status === :continue && _unchanged(unew, u)
            return unew, _report(:stalled, k, n, k + 1)
        end
        _update_inverse!(state, alg, rnew, r, step)
        status === :converged && return unew, _report(status, k, n, k + 1)
        u, r = unew, rnew
    end
    return u, _report(:maxiters, maxiters, n, maxiters + 1)
end


function _root_coefficient(u, r, x)
    T = promote_type(_primal_type(eltype(u)), _primal_type(eltype(r)))
    scale = T(primal(x))
    isfinite(scale) ||
        throw(ArgumentError("root solver coefficients must be finite in the working precision"))
    return scale
end

_root_state(alg::Picard, u, r) = _root_coefficient(u, r, alg.damping)

function _root_state(alg::Broyden, u, r)
    scale = _root_coefficient(u, r, alg.init_scale)
    T = promote_type(typeof(scale), eltype(u), eltype(r))
    H = similar(u, T, length(u), length(u))
    indices = 1:length(u)
    H .= scale .* (indices .== indices')
    return H
end

function _root_state(alg::LimitedBroyden, u, r)
    scale = _root_coefficient(u, r, alg.init_scale)
    T = promote_type(typeof(scale), eltype(u), eltype(r))
    V = typeof(similar(u, T))
    return (; a=V[], b=V[], scale)
end

# H = scale * I + Σ aᵢ bᵢ'. Swapping the histories applies H'.
function _broyden_product(a, b, scale, v)
    out = scale .* v
    for (ai, bi) in zip(a, b)
        out .+= ai .* dot(bi, v)
    end
    return out
end

_root_step(scale, ::Picard, r) = (-scale) .* r
_root_step(H, ::Broyden, r) = -(H * r)
_root_step(h, ::LimitedBroyden, r) = -_broyden_product(h.a, h.b, h.scale, r)

# Normalizing the secant vectors makes the denominator guard relative to ‖step‖‖HΔr‖.
# Keeping the norms as primal scaling factors also avoids forming their product.
function _broyden_update(step, Hdr)
    nstep, nHdr = _primal_norm(step), _primal_norm(Hdr)
    (isfinite(nstep) && isfinite(nHdr) && nstep > 0 && nHdr > 0) || return nothing
    direction = step ./ nstep
    denom = dot(direction, Hdr ./ nHdr)
    value = abs(primal(denom))
    value > sqrt(eps(typeof(value))) || return nothing
    return ((step .- Hdr) ./ nHdr ./ denom, direction)
end

_update_inverse!(scale, ::Picard, rnew, r, step) = nothing

function _update_inverse!(H, ::Broyden, rnew, r, step)
    update = _broyden_update(step, H * (rnew .- r))
    update === nothing && return
    left, direction = update
    right = H' * direction
    H .+= left .* right'
    return nothing
end

function _update_inverse!(h, alg::LimitedBroyden, rnew, r, step)
    update = _broyden_update(step, _broyden_product(h.a, h.b, h.scale, rnew .- r))
    update === nothing && return
    left, direction = update
    right = _broyden_product(h.b, h.a, h.scale, direction)
    if length(h.a) == alg.memory
        popfirst!(h.a)
        popfirst!(h.b)
    end
    push!(h.a, left)
    push!(h.b, right)
    return nothing
end

end
