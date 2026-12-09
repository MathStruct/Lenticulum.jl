abstract type AbstractLinearSolver end

"""
    DenseSolve(; spd=false)

Solve by LU, or by Cholesky when `spd=true` asserts a positive definite matrix
that is symmetric for real inputs or Hermitian for complex inputs. Factorization
uses host arrays. A callable operator is materialized by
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
    LinearSystem(A, b)

The square system `A*x = b`. A matrix, an out-of-place action `v -> A*v`,
or an [`InPlace`](@ref) action can represent `A`.
"""
struct LinearSystem{A,B<:AbstractVector}
    A::A
    b::B
end

"""
    InPlace(f!)

Mark an action `f!(y, v)` that writes its result into `y` and returns `y`.
The input and output are distinct buffers.
"""
struct InPlace{F}
    f!::F
end

"""
    Ldiv(P)

Apply the preconditioner by solving `P*y = v` with `ldiv!(y, P, v)`.
"""
struct Ldiv{P}
    P::P
end

"""
    FixedPointOperator(vjp)

Represent `I - J'` from an action of `J'` (a matrix, callable or [`InPlace`](@ref)).
"""
struct FixedPointOperator{F}
    vjp::F
end

function _check_operator(A::AbstractMatrix, n)
    size(A) == (n, n) || throw(DimensionMismatch("expected a matrix of size ($n, $n)"))
    return nothing
end
_check_operator(A::FixedPointOperator, n) = _check_operator(A.vjp, n)
_check_operator(A, n) = nothing

function _copy_product!(y, v::AbstractVector)
    _vector_value(v, length(y))
    T, S = eltype(y), eltype(v)
    promote_type(T, S) === T ||
        throw(ArgumentError("action returned $S for a $T workspace, set the eltype keyword at init"))
    y .= v
    return y
end
_copy_product!(y, v) = _vector_value(v, length(y))

_apply!(y, A::Union{AbstractMatrix,UniformScaling}, v) = mul!(y, A, v)
_apply!(y, A::InPlace, v) = A.f!(y, v)
_apply!(y, A::Ldiv, v) = ldiv!(y, A.P, v)
_apply!(y, A, v) = _copy_product!(y, A(v))
function _apply!(y, A::FixedPointOperator, v)
    _apply!(y, A.vjp, v)
    y .= v .- y
    return y
end

# Existing out-of-place actions can dispatch on the backend's owning vector type.
_accepts_basis_view(::Union{AbstractMatrix,UniformScaling,InPlace,Ldiv}) = true
_accepts_basis_view(A::FixedPointOperator) = _accepts_basis_view(A.vjp)
_accepts_basis_view(A) = false

# Out-of-place actions for tag stripping and type discovery. Correction operators intentionally
# stay out of place, with the same matrix products as the original tangent code.
_action(A, v) = A(v)
_action(A::AbstractMatrix, v) = A * v
_action(A::UniformScaling, v) = A * v
_action(A::Union{InPlace,Ldiv}, v) = _apply!(similar(v), A, v)
_action(A::FixedPointOperator, v) = v .- _action(A.vjp, v)

_host_array(a::Array) = a
_host_array(a) = Array(a)

_working_type(A, b) = float(eltype(b))
_working_type(A::AbstractMatrix, b) = promote_type(eltype(A), float(eltype(b)))
_working_type(A::FixedPointOperator, b) = _working_type(A.vjp, b)

# The element types of explicit preconditioners widen the working type: a dual carried by a
# preconditioner alone still flows through the products (IS-M1). Callable and in-place
# preconditioners have no declared element type and are discovered by the AD extension.
_preconditioner_eltype(::Nothing) = nothing
_preconditioner_eltype(P::AbstractMatrix) = eltype(P)
_preconditioner_eltype(P::UniformScaling) = typeof(P.λ)
_preconditioner_eltype(P::Ldiv) = _preconditioner_eltype(P.P)
_preconditioner_eltype(P::LinearAlgebra.Factorization) = eltype(P)
_preconditioner_eltype(P) = nothing
# Without a loop over `(left, right)`: their eltypes differ in type, and a loop dispatches at
# run time (VariationalDiffusion's JET budget for `implicit_infer` caught it).
_widen(T, ::Nothing) = T
_widen(T, S::Type) = promote_type(T, S)
_working_type(A, b, left, right) =
    _widen(_widen(_working_type(A, b), _preconditioner_eltype(left)), _preconditioner_eltype(right))

struct LinearOptions{G,L,R,T}
    alg::G
    left::L
    right::R
    tol::T
    maxiters::Int
end

"""
    LinearCache

Reusable linear solve data, solution and scratch buffers.

Not safe to use from several tasks at once; give each task its own.
"""
mutable struct LinearCache{A,B,X,W,O,C}
    A::A
    b::B
    x::X
    u0::X
    has_start::Bool
    start_type::Type
    work::W
    opts::O
    correction::C
end

function _check_preconditioners(alg, left, right)
    if left !== nothing || right !== nothing
        alg isa DenseSolve && throw(ArgumentError("DenseSolve does not support preconditioning"))
        alg isa MINRES && throw(ArgumentError(
            "preconditioned MINRES needs a symmetric positive definite preconditioner and is not implemented"))
        alg isa KrylovJL && alg.method !== :gmres && right !== nothing &&
            throw(ArgumentError("KrylovJL(:$(alg.method)) supports only a left preconditioner"))
    end
    return nothing
end

_maxiters(alg::DenseSolve) = 1
_maxiters(alg::AbstractLinearSolver) = alg.maxiters

"""
    init(problem::LinearSystem, alg; tol=Tolerance(), maxiters, left=nothing,
         right=nothing, u0=nothing, eltype)

Prepare a cache for one task. `u0` supplies the starting iterate for every solve,
and defaults to zero. `maxiters` defaults to the algorithm's budget. Choose
`eltype` when an out-of-place action, whose own allocations remain, returns
a wider type than the default working type.
"""
function init(problem::LinearSystem, alg::AbstractLinearSolver;
        tol::Tolerance=Tolerance(), maxiters::Int=_maxiters(alg),
        left=nothing, right=nothing, u0=nothing, eltype::Type=_working_type(problem.A, problem.b, left, right))
    A, b = problem.A, problem.b
    _check_preconditioners(alg, left, right)
    maxiters >= 0 || throw(ArgumentError("maxiters must be nonnegative"))
    _check_operator(A, length(b))
    _check_operator(left, length(b))
    _check_operator(right, length(b))
    opts = LinearOptions(alg, left, right, tol, maxiters)
    return _init_linear(A, b, opts, u0, eltype)
end

function _init_linear(A, b, opts, u0, ::Type{T}) where {T}
    n = length(b)
    proto = u0 === nothing ? b : _vector_value(u0, n)
    x = similar(proto, T, n)
    start = similar(x)
    u0 === nothing || _copy_product!(start, u0)
    rhs = copyto!(similar(proto, eltype(b), n), b)
    work = isempty(x) ? nothing : _workspace(opts.alg, A, rhs, x, opts)
    correction = isempty(x) ? nothing : _correction_cache(A, rhs, x, opts, T)
    return LinearCache(A, rhs, x, start, u0 !== nothing, u0 === nothing ? T : eltype(u0), work, opts, correction)
end

_correction_cache(A, b, x, opts, ::Type) = nothing

function _check_replacement(v, n, T)
    _vector_value(v, n)
    eltype(v) === T || throw(ArgumentError("expected element type $T, got $(eltype(v))"))
end

struct KeepStart end

"""
    reinit!(cache; A, b, u0)

Replace supplied data and reuse the cache. Right-hand sides and warm starts
must match the cache's dimensions and input element types. Replacing `A` requires
the same concrete operator type and rebuilds any operator-dependent factorization.
Pass `u0=nothing` to restore a zero start.
"""
function reinit!(cache::LinearCache; A=nothing, b=nothing, u0=KeepStart())
    n = length(cache.x)
    if A !== nothing
        _check_operator(A, n)
        typeof(A) === typeof(cache.A) || throw(ArgumentError("expected operator type $(typeof(cache.A))"))
    end
    b === nothing || _check_replacement(b, n, eltype(cache.b))
    if u0 !== nothing && !(u0 isa KeepStart)
        _check_replacement(u0, n, cache.start_type)
    end
    if A !== nothing
        _replace_operator!(cache.work, A, cache.x, cache.opts)
        _replace_correction!(cache.correction, A, cache.x)
        cache.A = A
    end
    b === nothing || copyto!(cache.b, b)
    if !(u0 isa KeepStart)
        cache.has_start = u0 !== nothing
        cache.has_start && copyto!(cache.u0, u0)
    end
    return cache
end

_replace_operator!(work, A, x, opts) = nothing
_replace_correction!(::Nothing, A, x) = nothing

"""
    solve!(cache)

Return `(x, report)`. The next `solve!` overwrites `x`, so copy it to keep this
solution. The report is a value. Each solve starts from the configured `u0`
or zero.
"""
function solve!(cache::LinearCache)
    x = cache.x
    cache.has_start ? copyto!(x, cache.u0) : fill!(x, zero(eltype(x)))
    isempty(x) && return x, _report(:converged, 0, _primal_norm(x), 0)
    return _solve!(cache.work, cache)
end

"""
    linsolve(A, b::AbstractVector, alg; tol=Tolerance(), left=nothing, right=nothing)

Return `(x, report)` for the square system `A*x = b` using a fresh cache.
See [`LinearSystem`](@ref) and [`init`](@ref) for operators and options.
DenseSolve and MINRES require both preconditioners to be `nothing`.

The report uses the true primal residual. ForwardDiff correction solves add
their iterations and operator calls to the report.
"""
function linsolve(A, b::AbstractVector, alg::AbstractLinearSolver;
        left=nothing, right=nothing, u0=nothing, eltype=nothing, kw...)
    A, T = eltype === nothing ? _legacy_setup(A, b, alg, left, right, u0) : (A, eltype)
    return solve(LinearSystem(A, b), alg; left, right, u0, eltype=T, kw...)
end

_legacy_setup(A, b, alg, left, right, u0) = A, _working_type(A, b, left, right)

# Implemented by the AD extension for its dual working types.
function _strip_dual_level end
function _strip_dual_operator end
function _strip_values end
function _stripped_type end

function _workspace(alg::KrylovJL, A, b, x, opts)
    error("KrylovJL needs Krylov.jl: run `using Krylov`")
end

function _residual!(r, ax, A, x, b)
    _apply!(ax, A, x)
    r .= b .- ax
    return _primal_norm(r)
end

function _unchanged!(scratch, x, y)
    scratch .= x .- y
    return all(iszero ∘ primal, scratch)
end

_tangent_refine!(cache, ax, r, report) = (cache.x, report)
_krylov_result!(cache, ax, r, report) =
    report.converged ? _tangent_refine!(cache, ax, r, report) : (cache.x, report)

"""
    DenseWorkspace

Dense factorization and scratch buffers used by a linear cache.

Not safe to use from several tasks at once; give each task its own.
"""
mutable struct DenseWorkspace{S,B,T,V}
    matrix::Matrix{S}
    factor_matrix::Matrix{S}
    factor::Union{Nothing,LU{S,Matrix{S},Vector{LinearAlgebra.BlasInt}},Cholesky{S,Matrix{S}}}
    host_b::Vector{B}
    host_x::Vector{T}
    r::V
    ax::V
    finite::Bool
    pending_nfe::Int
end

_dense_type(A, x) = eltype(x)
_dense_type(A::AbstractMatrix, x) = float(eltype(A))

function _workspace(alg::DenseSolve, A, b, x::AbstractVector{T}, opts) where {T}
    n = length(x)
    S = _dense_type(A, x)
    matrix = Matrix{S}(undef, n, n)
    work = DenseWorkspace{S,eltype(b),T,typeof(x)}(matrix, similar(matrix), nothing,
        Vector{eltype(b)}(undef, n), Vector{T}(undef, n), similar(x), similar(x), false, 0)
    return _prepare_dense!(work, A, alg)
end

function _materialize!(work, A::AbstractMatrix, x)
    copyto!(work.matrix, _host_array(A))
    return 0
end

function _materialize!(work, A, basis)
    # The range is suitable for broadcast on both host and device.
    n = length(basis)
    for j in 1:n
        basis .= (1:n) .== j
        _apply!(work.ax, A, basis)
        copyto!(work.matrix, (j - 1) * n + 1, work.ax, 1, n)
    end
    return n
end

function _prepare_dense!(work, A, alg)
    nfe = _materialize!(work, A, work.r)
    M = work.matrix
    work.finite = all(isfinite ∘ primal, M)
    if work.finite
        if alg.spd
            work.factor = _refactor_cholesky!(work.factor_matrix, M)
        else
            work.factor = _refactor_lu!(work.factor, work.factor_matrix, M)
        end
    end
    work.pending_nfe = nfe
    return work
end

function _refactor_cholesky!(storage, A)
    copyto!(storage, A)
    eltype(storage) <: Real && return cholesky!(Symmetric(storage); check=false)
    # A complex symmetric matrix need not be Hermitian (LP-113 IS-H3): refuse it with a failed
    # factor, as before, instead of solving the Hermitian matrix read from one triangle.
    LinearAlgebra.ishermitian(storage) || return Cholesky(storage, 'U', LinearAlgebra.BlasInt(-1))
    return cholesky!(LinearAlgebra.Hermitian(storage); check=false)
end

function _refactor_lu!(factor, storage, A)
    # Julia 1.13 can reuse the pivots. Older versions reuse the factor matrix.
    if factor isa LU && applicable(lu!, factor, A)
        return lu!(factor, A; check=false)
    end
    return lu!(copyto!(storage, A); check=false)
end

function _replace_operator!(work::DenseWorkspace, A, x, opts)
    _prepare_dense!(work, A, opts.alg)
    return nothing
end

function _dense_solution!(x, work::DenseWorkspace{T,T,T}, factor) where {T}
    copyto!(work.host_x, work.host_b)
    ldiv!(factor, work.host_x)
    copyto!(x, work.host_x)
    return nothing
end

function _dense_solution!(x, work, factor)
    # Retain LinearAlgebra's mixed-type solve, including its real-factor/complex-RHS path.
    copyto!(work.host_x, factor \ work.host_b)
    copyto!(x, work.host_x)
    return nothing
end

function _solve!(work::DenseWorkspace, cache)
    x, b, A = cache.x, cache.b, cache.A
    tol = cache.opts.tol
    scale = _primal_norm(b)
    isfinite(scale) || return x, _report(:nonfinite, 0, scale, 0)
    nfe = work.pending_nfe
    work.pending_nfe = 0
    work.finite || fill!(x, zero(eltype(x)))   # a nonfinite matrix has no solution (IS-L1)
    if cache.has_start || iszero(cache.opts.maxiters)
        residual = _residual!(work.r, work.ax, A, x, b)
        nfe += 1
        status = _status(residual, scale, tol)
        status === :continue || return x, _report(status, 0, residual, nfe)
        iszero(cache.opts.maxiters) && return x, _report(:maxiters, 0, residual, nfe)
    end
    factor = work.factor
    successful = work.finite && issuccess(factor)
    if successful
        copyto!(work.host_b, b)
        _dense_solution!(x, work, factor)
    else
        fill!(x, zero(eltype(x)))   # the documented failure vector (IS-L1)
    end
    residual = _residual!(work.r, work.ax, A, x, b)
    status = !work.finite ? :nonfinite : _status(residual, scale, tol)
    return x, _report(status === :continue ? :stalled : status, Int(successful), residual, nfe + 1)
end

struct GMRESWorkspace{X,V,T}
    r::X
    ax::X
    w::X
    preconditioned::X
    right_buffer::X
    V::V
    H::Matrix{T}
    c::Vector{T}
    s::Vector{T}
    g::Vector{T}
    y::Vector{T}
end

function _workspace(alg::GMRES, A, b, x::AbstractVector{T}, opts) where {T}
    n = length(x)
    k = min(alg.restart, n, opts.maxiters)
    return GMRESWorkspace(similar(x), similar(x), similar(x), similar(x), similar(x),
        similar(x, T, n, k + 1), zeros(T, k + 1, k), zeros(T, k), zeros(T, k),
        zeros(T, k + 1), zeros(T, k))
end

function _solve!(work::GMRESWorkspace, cache)
    (; r, ax, w, preconditioned, right_buffer) = work
    candidate = preconditioned  # The residual is already in the basis when we build the update.
    (; x, b, A, opts) = cache
    (; alg, tol, left, right, maxiters) = opts
    residual = _residual!(r, ax, A, x, b)
    scale = _primal_norm(b)
    total, nfe = 0, 1
    while true
        status = _status(residual, scale, tol)
        if status !== :continue
            return _krylov_result!(cache, ax, r, _report(status, total, residual, nfe))
        end
        total == maxiters && return x, _report(:maxiters, total, residual, nfe)
        k = min(alg.restart, length(b), maxiters - total)
        rr = left === nothing ? r : _apply!(preconditioned, left, r)
        target_norm = left === nothing ? nothing : residual
        j, steps, exit = _gmres_cycle!(work, A, left, right, rr, k, tol, scale, target_norm)
        total += steps
        nfe += steps
        exit === :nonfinite && return x, _report(exit, total, residual, nfe)
        right === nothing ? copyto!(candidate, x) : fill!(candidate, zero(eltype(candidate)))
        _gmres_update!(candidate, work, j)
        if right !== nothing
            _apply!(right_buffer, right, candidate)
            candidate .= x .+ right_buffer
        end
        residual = _residual!(r, ax, A, candidate, b)
        nfe += 1
        stalled = exit === :stalled || _unchanged!(w, candidate, x)
        copyto!(x, candidate)
        if stalled
            status = _status(residual, scale, tol)
            report = _report(status === :continue ? :stalled : status, total, residual, nfe)
            return _krylov_result!(cache, ax, r, report)
        end
    end
end

function _gmres_cycle!(work, A, left, right, r, k, tol, scale, true_norm)
    (; V, H, c, s, g, w, ax, right_buffer, preconditioned) = work
    view_input = _accepts_basis_view(right === nothing ? A : right)
    T = eltype(H)
    beta = norm(r)
    iszero(primal(beta)) && return 0, 0, :stalled
    target = _bound(tol, scale, typeof(primal(beta)))
    if true_norm !== nothing
        isfinite(primal(beta)) || return 0, 0, :nonfinite
        target = (target / true_norm) * primal(beta)
    end
    view(V, :, 1) .= r ./ beta
    fill!(H, zero(T))
    g[1] = beta

    for j in 1:k
        v = view(V, :, j)
        arg = view_input ? v : (preconditioned .= v)
        input = right === nothing ? arg : _apply!(right_buffer, right, arg)
        if left === nothing
            _apply!(w, A, input)
        else
            _apply!(ax, A, input)
            _apply!(w, left, ax)
        end
        before = _primal_norm(w)
        isfinite(before) || return 0, j, :nonfinite
        for _ in 1:2, i in 1:j
            q = view(V, :, i)
            h = dot(q, w)
            H[i, j] += h
            w .-= h .* q
        end
        after = _primal_norm(w)
        isfinite(after) || return 0, j, :nonfinite
        breakdown = after <= eps(typeof(after)) * before
        next_norm = breakdown ? zero(T) : norm(w)
        H[j + 1, j] = next_norm

        for i in 1:(j - 1)
            a, b = H[i, j], H[i + 1, j]
            H[i, j], H[i + 1, j] = c[i] * a + s[i] * b, -conj(s[i]) * a + conj(c[i]) * b
        end
        a, b = H[j, j], H[j + 1, j]
        d = _gmres_hypot(a, b)
        isfinite(primal(d)) || return 0, j, :nonfinite
        iszero(primal(d)) && return j - 1, j, :stalled
        c[j], s[j] = conj(a) / d, conj(b) / d
        H[j, j], H[j + 1, j] = d, zero(T)
        g[j + 1] = -conj(s[j]) * g[j]
        g[j] = c[j] * g[j]

        if j == k || breakdown || abs(primal(g[j + 1])) <= target
            return j, j, :continue
        end
        view(V, :, j + 1) .= w ./ next_norm
    end
    return 0, 0, :stalled
end

_gmres_hypot(a, b) = hypot(a, b)
_gmres_hypot(a::Complex, b::Complex) = hypot(abs(a), abs(b))

function _gmres_update!(candidate, work, j)
    iszero(j) && return nothing
    (; V, H, g, y) = work
    yn = view(y, 1:j)
    copyto!(yn, view(g, 1:j))
    ldiv!(UpperTriangular(view(H, 1:j, 1:j)), yn)
    for i in 1:j
        candidate .+= yn[i] .* view(V, :, i)
    end
    return nothing
end

struct MINRESWorkspace{X}
    r::X
    ax::X
    q::X
    qprev::X
    w::X
    p::X
    pprev::X
    pprev2::X
end

_workspace(::MINRES, A, b, x, opts) = MINRESWorkspace(ntuple(_ -> similar(x), Val(8))...)

function _solve!(work::MINRESWorkspace, cache)
    (; r, ax, w, p) = work
    (; x, b, A, opts) = cache
    (; tol, maxiters) = opts
    scale = _primal_norm(b)
    if iszero(scale) && !cache.has_start
        return _tangent_refine!(cache, nothing, nothing, _report(:converged, 0, scale, 0))
    end
    residual = _residual!(r, ax, A, x, b)
    total, nfe = 0, 1
    while true
        status = _status(residual, scale, tol)
        if status !== :continue
            return _krylov_result!(cache, ax, r, _report(status, total, residual, nfe))
        end
        total == maxiters && return x, _report(:maxiters, total, residual, nfe)
        steps, exit = _minres_cycle!(work, A, x, maxiters - total, tol, scale)
        total += steps
        nfe += steps
        if exit === :nonfinite
            copyto!(x, r)
            return x, _report(exit, total, residual, nfe)
        end

        residual = _residual!(w, ax, A, x, b)
        nfe += 1
        if _unchanged!(p, x, r)
            status = _status(residual, scale, tol)
            report = _report(status === :continue ? :stalled : status, total, residual, nfe)
            return _krylov_result!(cache, ax, w, report)
        end
        copyto!(r, w)
    end
end

function _minres_cycle!(work, A, x, steps, tol, scale)
    (; r, ax, q, qprev, w, p, pprev, pprev2) = work
    ϕ = norm(r)
    target = _bound(tol, scale, typeof(primal(ϕ)))
    q .= r ./ ϕ
    copyto!(r, x)  # Keep the last accepted iterate until this cycle finishes.
    fill!(qprev, zero(eltype(qprev)))
    fill!(pprev, zero(eltype(pprev)))
    fill!(pprev2, zero(eltype(pprev2)))
    β = zero(ϕ)
    c = cprev = one(ϕ)
    s = sprev = zero(ϕ)

    for j in 1:steps
        _apply!(ax, A, q)
        isfinite(_primal_norm(ax)) || return j, :nonfinite
        α = real(dot(q, ax))
        w .= ax .- α .* q .- β .* qprev
        βnext = norm(w)
        if !isfinite(primal(βnext))
            # A scaled norm on duals can divide by a zero primal at breakdown.
            if _primal_type(eltype(w)) === eltype(w) || !iszero(_primal_norm(w))
                return j, :nonfinite
            end
            βnext = zero(βnext)
        end
        breakdown = iszero(primal(βnext))
        breakdown && (βnext = zero(βnext))

        ε = sprev * β
        δ = c * cprev * β + s * α
        γbar = c * α - s * cprev * β
        γ = hypot(γbar, βnext)
        isfinite(primal(γ)) || return j, :nonfinite
        iszero(primal(γ)) && return j, :continue
        cprev, sprev = c, s
        c, s = γbar / γ, βnext / γ

        p .= (q .- δ .* pprev .- ε .* pprev2) ./ γ
        x .= x .+ (c * ϕ) .* p
        ϕ = -s * ϕ
        if j == steps || breakdown || abs(primal(ϕ)) <= target
            return j, :continue
        end
        qprev, q = q, qprev
        q .= w ./ βnext
        pprev2, pprev, p = pprev, p, pprev2
        β = βnext
    end
    return 0, :continue
end
