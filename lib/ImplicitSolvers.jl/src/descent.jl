"""
    NewtonDescent(; step=0.05, armijo=1e-4, min_damping=1e-8)

Use a Newton step with Armijo backtracking on the residual norm in stable regions.
Else subtract `step * residual`. If backtracking exhausts the damping budget,
take the first step at or below `min_damping`.
"""
struct NewtonDescent{S<:Real,A<:Real,D<:Real}
    step::S
    armijo::A
    min_damping::D
end

function NewtonDescent(; step=0.05, armijo=1e-4, min_damping=1e-8)
    0 < min_damping < 1 || throw(ArgumentError("min_damping must be between zero and one"))
    return NewtonDescent(step, armijo, min_damping)
end

"""
    TrustRegion(; radius=nothing, cg_maxiters=200, cg_rtol=1e-8, precision=nothing)

Minimize a supplied merit using quadratic models in a ball. Use an eigendecomposition
with a matrix Hessian and Steihaug CG with a Hessian action. The default initial radius
is `0.1 * sqrt(max(size(U0, 1), 1))`. The default arithmetic precision is the machine
epsilon of the primal iterate type. Pass `precision` when the merit is evaluated in
different arithmetic.
"""
struct TrustRegion{R<:Union{Nothing,Real},T<:Real,P<:Union{Nothing,Real}}
    radius::R
    cg_maxiters::Int
    cg_rtol::T
    precision::P
end

function TrustRegion(; radius=nothing, cg_maxiters=200, cg_rtol=1e-8, precision=nothing)
    precision === nothing || (isfinite(precision) && precision > 0) ||
        throw(ArgumentError("precision must be finite and positive"))
    radius === nothing || (isfinite(primal(radius)) && primal(radius) > 0) ||
        throw(ArgumentError("radius must be finite and positive"))
    cg_maxiters >= 0 || throw(ArgumentError("cg_maxiters must be nonnegative"))
    return TrustRegion(radius, Int(cg_maxiters), cg_rtol, precision)
end

"""
    solve_columns(problem, U0::AbstractMatrix, alg; tol::Tolerance, maxiters)
        -> (U, reports::Vector{SolverReport}, stable::Vector{Bool})

Solve independent root equations using [`NewtonDescent`](@ref) or [`TrustRegion`](@ref).
Supply `problem` as a named tuple of callbacks. The matrix `U` passed to a callback
contains just the columns to evaluate, in the order of their original indices in
`cols`. Callbacks should treat matrices passed to them as read-only.

- `residual(U, cols)` returns a residual matrix shaped like `U`.
- `scale(U, cols)` returns a vector of tolerance scales, one per column.
- For Newton descent, `system(U, cols)` returns `(flags, solves)`, a Boolean vector
  and a collection of functions `r -> J⁻¹*r`, both in column order.
- For the trust region, `merit(U, R, cols)` returns a vector of merit values.
  `model(U, R, cols)` returns a collection of `(g, H)` pairs, with gradient vector
  `g` and a symmetric matrix or a callable `v -> H*v`. `stable(U, cols)` returns
  a vector of flags for the reported points.

Optional `residual_norms(R)` supplies the column Euclidean norms when the caller
needs a particular reduction order. Optional `stopping_norms(U, R, cols)` supplies one
norm per column that replaces the residual norm in decisions: the convergence test, the
line search and the trust region's comparison near the merit's rounding floor. A caller
that knows the rounding error of each coordinate can leave it out there. The report still
holds the residual norm, which can then exceed the bound of a converged column, and a
column whose residual norm is not finite is never accepted. Newton descent also accepts `trial_residual`
with the same contract as `residual` for line searches that discard model state.
By default the driver uses primal column norms and the same residual callback at
all points. Set `round_steps = true` to store directions in the residual element
type and predicted decreases in the iterate element type before testing trials.
By default each direction and prediction retains its computed precision.
State, residuals and steps use the input array backend. Callback
collections of functions or models are host collections, as are the reports.
A trust-region radius below the arithmetic floor reports `:stalled` when the
root tolerance is unmet, including at a non-root Gauss–Newton minimum. A trial
point whose residual is not finite counts as ratio 0 and rejects the step (LP-085).
A step, predicted decrease or trial merit that is not finite at a finite trial
residual also rejects the trial, shrinking the radius so the next trial differs;
a column that cannot leave such trials reports `:nonfinite` when its radius
reaches the floor or its iterations run out.
`nfe` counts all residual evaluations, including trials, for each column.
"""
function solve_columns(problem, U0::AbstractMatrix, alg::Union{NewtonDescent,TrustRegion};
                       tol::Tolerance, maxiters::Integer)
    return solve!(init(ColumnRoots(problem, U0), alg; tol, maxiters))
end

"""
    ColumnRoots(problem, U0)

Independent column root equations for [`solve_columns`](@ref): `problem` is its named
tuple of callbacks and `U0` the starting matrix.

`init(ColumnRoots(problem, U0), alg; tol, maxiters)` checks the options and keeps the
problem; `solve!(cache)` returns `(U, reports, stable)` as `solve_columns` does, with fresh
arrays on each call. The driver's own buffers are not cached: in VariationalDiffusion's
queries it allocates under 0.2 % of a query's bytes, the callbacks the rest
(`vault/Design/Solver Caches.md`, C7).
"""
struct ColumnRoots{P,U<:AbstractMatrix}
    problem::P
    U0::U
end

"""
    ColumnCache

Problem, initial iterate and options for a column solve.

Not safe to use from several tasks at once; give each task its own.
"""
mutable struct ColumnCache{P,U,G,O}
    problem::P
    U0::U
    alg::G
    tol::O
    maxiters::Int
end

function init(problem::ColumnRoots, alg::Union{NewtonDescent,TrustRegion};
              tol::Tolerance, maxiters::Integer)
    maxiters >= 0 || throw(ArgumentError("maxiters must be nonnegative"))
    return ColumnCache(problem.problem, problem.U0, alg, tol, Int(maxiters))
end

"""
    reinit!(cache::ColumnCache; problem, U0)

Replace the callbacks (same type) or the starting matrix (same size and element type).
"""
function reinit!(cache::ColumnCache; problem=nothing, U0=nothing)
    problem === nothing || typeof(problem) === typeof(cache.problem) ||
        throw(ArgumentError("expected problem type $(typeof(cache.problem))"))
    if U0 !== nothing
        size(U0) == size(cache.U0) || throw(DimensionMismatch("expected a matrix of size $(size(cache.U0))"))
        eltype(U0) === eltype(cache.U0) || throw(ArgumentError("expected element type $(eltype(cache.U0))"))
        cache.U0 = U0
    end
    problem === nothing || (cache.problem = problem)
    return cache
end

function solve!(cache::ColumnCache)
    U = float.(cache.U0)
    B = size(U, 2)
    reports = Vector{SolverReport}(undef, B)
    stable = fill(false, B)
    B > 0 && _solve_columns!(U, reports, stable, cache.problem, cache.alg, cache.tol, cache.maxiters)
    return U, reports, stable
end

# Keep scalar metadata on the host, including reductions returned as device vectors.
_column_norms(R) = [_primal_norm(R[:, b]) for b in axes(R, 2)]
_column_norms(problem, R) = primal.(_host_array(get(problem, :residual_norms, _column_norms)(R)))

# The norms that decide: the residual norms `nr`, or the caller's `stopping_norms` (Q58) where the residual is finite.
function _stopping_norms(problem, U, R, cols, nr)
    stopping = get(problem, :stopping_norms, nothing)
    stopping === nothing && return nr
    ns = primal.(_host_array(stopping(U, R, cols)))
    length(ns) == length(nr) || throw(DimensionMismatch("expected $(length(nr)) stopping norms, got $(length(ns))"))
    return [isfinite(n) ? oftype(n, s) : n for (n, s) in zip(nr, ns)]
end

function _column_residual(eval, U, cols, nfe)
    R = eval(U, cols)
    R isa AbstractMatrix && size(R) == size(U) ||
        throw(DimensionMismatch("expected a residual matrix of size $(size(U))"))
    nfe[cols] .+= 1
    return R
end

function _column_status(nr, scale, tol, last, stalled=false, nonfinite=false)
    reason = _status(nr, scale, tol)
    reason !== :continue && return reason
    (last || stalled) && return nonfinite ? :nonfinite : (last ? :maxiters : :stalled)
    return :continue
end

function _record_columns!(reports, flags, cols, reasons, stable, nr, it, nfe)
    for (b, q) in enumerate(cols)
        reasons[b] === :continue && continue
        reports[q] = _report(reasons[b], it, nr[b], nfe[q])
        flags[q] = stable[b]
    end
end

function _solve_columns!(U, reports, flags, problem, alg::NewtonDescent, tol, maxiters)
    active = collect(axes(U, 2))
    nfe = zeros(Int, length(active))
    for it in 0:maxiters
        Ua = U[:, active]
        R = _column_residual(problem.residual, Ua, active, nfe)
        nr = _column_norms(problem, R)
        ns = _stopping_norms(problem, Ua, R, active, nr)
        scale = primal.(_host_array(problem.scale(Ua, active)))
        reasons = [_column_status(ns[b], scale[b], tol, it == maxiters) for b in eachindex(active)]
        valid = findall(!=(:nonfinite), reasons)
        stable = fill(false, length(active))
        solves = if isempty(valid)
            ()
        else
            ss, actions = problem.system(Ua[:, valid], active[valid])
            stable[valid] .= _host_array(ss)
            actions
        end
        _record_columns!(reports, flags, active, reasons, stable, nr, it, nfe)
        keep = findall(==(:continue), reasons)
        isempty(keep) && break
        # `system` was evaluated on all finite columns, including those finishing now.
        actions = [solves[searchsortedfirst(valid, b)] for b in keep]
        active = active[keep]
        _newton_columns!(U, R[:, keep], ns[keep], active, stable[keep], actions, nfe, problem, alg)
    end
end

function _newton_columns!(U, R, nr, active, stable, solves, nfe, problem, alg)
    round_steps = get(problem, :round_steps, false)
    D = map(eachindex(active)) do b
        r = R[:, b]
        d = stable[b] ? -solves[b](r) : -convert(real(eltype(U)), alg.step) .* r   # in the iterate's type (Q24)
        return round_steps ? (r .= d) : d
    end
    damping = ones(real(eltype(U)), length(active))
    pending = findall(stable)
    trial_residual = get(problem, :trial_residual, problem.residual)
    while !isempty(pending)
        cols = active[pending]
        Ut = U[:, cols]
        for (b, a) in enumerate(pending)
            Ut[:, b] .+= damping[a] .* D[a]
        end
        Rt = _column_residual(trial_residual, Ut, cols, nfe)
        nt = _stopping_norms(problem, Ut, Rt, cols, _column_norms(problem, Rt))
        next = Int[]
        for (b, a) in enumerate(pending)
            nt[b] < (1 - alg.armijo * damping[a]) * nr[a] && continue
            damping[a] /= 2
            damping[a] > alg.min_damping && push!(next, a)
        end
        pending = next
    end
    for (b, q) in enumerate(active)
        U[:, q] .+= damping[b] .* D[b]
    end
end

function _solve_columns!(U, reports, flags, problem, alg::TrustRegion, tol, maxiters)
    active = collect(axes(U, 2))
    nfe = zeros(Int, length(active))
    T = _primal_type(eltype(U))
    radius = T(alg.radius === nothing ? 0.1 * sqrt(max(size(U, 1), 1)) : primal(alg.radius))
    Δ = fill(radius, length(active))
    nf = fill(false, length(active))
    εa = alg.precision === nothing ? eps(T) : primal(alg.precision)
    R = copy(_column_residual(problem.residual, U, active, nfe))
    # Preserve the merit's type and its initial batch of finite columns.
    valid = findall(isfinite, _column_norms(problem, R))
    values = isempty(valid) ? T[] : _host_array(problem.merit(U[:, valid], R[:, valid], active[valid]))
    f = similar(values, length(active))
    f[valid] .= values
    for it in 0:maxiters
        Ua, Ra = U[:, active], R[:, active]
        nr = _column_norms(problem, Ra)
        ns = _stopping_norms(problem, Ua, Ra, active, nr)
        scale = primal.(_host_array(problem.scale(Ua, active)))
        reasons = [_column_status(ns[b], scale[b], tol, it == maxiters,
                        Δ[q] < 10εa * (1 + scale[b]), nf[q]) for (b, q) in enumerate(active)]
        ending = findall(r -> r !== :continue && r !== :nonfinite, reasons)
        stable = fill(false, length(active))
        if !isempty(ending)
            stable[ending] .= _host_array(problem.stable(Ua[:, ending], active[ending]))
        end
        _record_columns!(reports, flags, active, reasons, stable, nr, it, nfe)
        keep = findall(==(:continue), reasons)
        isempty(keep) && break
        active = active[keep]
        _trust_columns!(U, R, f, Δ, nf, ns[keep], active, nfe, problem, alg, εa, T)
    end
end

function _trust_columns!(U, R, f, Δ, nf, nr, active, nfe, problem, alg, εa, T)
    Ua, Ra = U[:, active], R[:, active]
    models = problem.model(Ua, Ra, active)
    round_steps = get(problem, :round_steps, false)
    steps = map(eachindex(active)) do b
        g, H = models[b]
        p = _tr_step(alg, g, H, Δ[active[b]])
        pred = -(dot(g, p) + dot(p, _apply_H(H, p)) / 2)
        if round_steps
            pred = convert(eltype(U), pred)
            if eltype(p) !== eltype(R)
                rounded = similar(p, eltype(R))
                rounded .= p
                p = rounded
            end
        end
        return (; p, pred)
    end
    Ut = copy(Ua)
    for (b, s) in enumerate(steps)
        Ut[:, b] .+= s.p
    end
    Rt = _column_residual(problem.residual, Ut, active, nfe)
    ft = _host_array(problem.merit(Ut, Rt, active))
    nt = _stopping_norms(problem, Ut, Rt, active, _column_norms(problem, Rt))
    for (b, q) in enumerate(active)
        p, pred = steps[b]
        # A function barrier: `p` and `pred` are inferred abstractly when the model is (a Krylov
        # model in VariationalDiffusion), and one dynamic call here replaces one per operation.
        _judge_trial!(U, R, f, Δ, nf, Ut, Rt, ft, nt, nr, b, q, p, pred, εa, T)
    end
end

# Accept or reject column `q`'s trial and update its radius.
function _judge_trial!(U, R, f, Δ, nf, Ut, Rt, ft, nt, nr, b, q, p, pred, εa, ::Type{T}) where {T}
    np = _primal_norm(p)
    if !isfinite(nt[b])
        # A trial point whose residual is not finite counts as ratio 0 (LP-085): a rejected
        # step with the radius at a quarter of the step norm — of the previous radius when
        # the step is itself not finite, so no nonfinite radius is ever stored (IS-M2).
        Δ[q] = isfinite(np) ? np / 4 : Δ[q] / 4
        nf[q] = !isfinite(np)   # a nonfinite step, not an undefined region (review of Q40)
        return nothing
    end
    # A nonfinite step, predicted decrease or trial merit at a finite trial residual is a
    # rejected step: shrink the previous radius so the next trial differs, and mark the
    # column so a stall on such trials reports :nonfinite instead of :stalled (IS-M2).
    if !(isfinite(np) && isfinite(primal(pred)) && isfinite(primal(ft[b])))
        Δ[q] = Δ[q] / 4
        nf[q] = true
        return nothing
    end
    nf[q] = false
    noisy = primal(pred) <= 100 * εa * max(abs(primal(f[q])), one(T))
    ratio = noisy ? (nt[b] < nr[b] ? one(T) : zero(T)) : primal((f[q] - ft[b]) / pred)
    if ratio < 0.25
        Δ[q] = np / 4
    elseif ratio > 0.75 && np >= 0.99Δ[q]
        Δ[q] = 2Δ[q]
    end
    if ratio > 1e-4
        U[:, q] .= Ut[:, b]
        R[:, q] .= Rt[:, b]
        f[q] = ft[b]
    end
    return nothing
end

_apply_H(H::AbstractMatrix, p) = H * p
_apply_H(H, p) = H(p)

# Use host factorization for the dense path, with bulk transfers for device vectors.
function _tr_step(::TrustRegion, g, H::AbstractMatrix, Δ)
    p = _exact_tr_step(_host_array(g), _host_hessian(H), Δ)
    g isa Array && return p
    return copyto!(similar(g, eltype(p)), p)
end

_host_hessian(H::Symmetric) = Symmetric(_host_array(parent(H)), Symbol(H.uplo))
_host_hessian(H::AbstractMatrix) = Symmetric(_host_array(H))

# A function of its own under a broadcast: a `map` over a closure here nests in the caller's `map`, and inference gives up on the step.
_shifted_coefficient(c, gap, s) = iszero(c) ? zero(c / one(gap)) : -c / (gap + s)

# `norm` loses digits where the squares are subnormal: a relative error of 0.1 at 3e-23 in Float32.
_scaled_norm(x) = (m = maximum(abs, x; init = zero(real(eltype(x)))); iszero(m) || !isfinite(m) ? m : m * norm(x ./ m))

# Moré–Sorensen in an eigenbasis: p = -(H + λI)⁻¹g with the smallest λ ≥ 0 for which H + λI ⪰ 0 and ‖p‖ ≤ Δ. The unknown is the shift s = λ + λmin
# above the smallest eigenvalue, so the denominators λᵢ + λ = (λᵢ - λmin) + s are sums of nonnegative terms: with λ itself they cancel near the pole
# -λmin, which in Float32 gave steps that go uphill (LP-125, R1). In the hard case (no part of g along the lowest eigenvectors) s = 0 and the step is
# completed along one of them; where s is not zero but negligible, along the part of g there (LP-125, review L-007).
function _exact_tr_step(g, H, Δ)
    isempty(g) && return zero(g)
    E = eigen(H)
    λs, V = E.values, E.vectors
    gt = V' * g
    λmin = first(λs)
    λmin >= 0 && all(iszero, g) && return zero(g)
    gaps = λs .- λmin
    coefficients(s) = _shifted_coefficient.(gt, gaps, s)
    outside(s) = _scaled_norm(coefficients(s)) > Δ
    lo = max(λmin, zero(λmin))
    λmin > 0 && !outside(lo) && return V * coefficients(lo)
    hi = _scaled_norm(g) / Δ                                    # ‖p(s)‖ ≤ ‖g‖/s
    if isinf(hi) && all(isfinite, g) && !all(iszero, g)
        # The gradient term of the shift overflows. Normalise before applying the radius.
        direction = g ./ maximum(abs, g)
        return (-Δ / _scaled_norm(direction)) .* direction
    end
    if iszero(lo)                                               # λmin ≤ 0
        lowest = iszero.(gaps)
        s = eps(eltype(gaps)) * minimum(ifelse.(lowest, typemax(eltype(gaps)), gaps))
        if !outside(s)
            # The shift is below rounding beside every other gap, or zero: take the other coefficients at zero, and complete the step to the
            # boundary against the part of g along the lowest eigenvectors. The shift itself may be smaller than the smallest number.
            low = ifelse.(lowest, gt, zero(eltype(gt)))
            c = _shifted_coefficient.(gt .- low, gaps, zero(s))
            r = _scaled_norm(c) / Δ
            rest = Δ * sqrt(max((1 - r) * (1 + r), zero(r)))
            if !iszero(low)
                c .-= rest .* (low ./ _scaled_norm(low))
            elseif λmin < 0
                c[1] = rest                                     # the hard case; at λmin = 0 the step inside is a minimiser
            end
            return V * c
        end
        lo = max(s, _scaled_norm(gt[lowest]) / Δ)               # and ‖p(s)‖ ≥ this over s
    end
    hi = max(hi, lo)
    while outside(hi)
        hi *= 2
    end
    # Bisection to neighbouring numbers, by the geometric mean where it can be taken: the shift may be many orders of magnitude below hi.
    for _ in 1:200
        mid = iszero(lo) ? hi / 2 : sqrt(lo) * sqrt(hi)
        lo < mid < hi || break
        outside(mid) ? (lo = mid) : (hi = mid)
    end
    return V * coefficients(hi)
end

# Steihaug's truncated CG stops on negative curvature, the boundary, or
# a sufficiently small linear residual.
function _tr_step(alg::TrustRegion, g, H, Δ)
    p = zero(g)
    r = copy(g)
    d = -r
    gn = _primal_norm(g)
    gn == 0 && return p
    for _ in 1:alg.cg_maxiters
        Hd = _apply_H(H, d)
        κ = dot(d, Hd)
        # A nonfinite curvature is a model failure, not a direction: stop. A truncated step
        # from earlier iterations is a finite Steihaug step the driver can judge; with none,
        # return a NaN step so the driver rejects it and reports :nonfinite (review of Q40).
        isfinite(primal(κ)) || return iszero(p) ? p .* κ : p
        primal(κ) ≤ 0 && return p .+ _to_boundary(p, d, Δ) .* d
        α = dot(r, r) / κ
        pn = p .+ α .* d
        _primal_norm(pn) ≥ Δ && return p .+ _to_boundary(p, d, Δ) .* d
        rn = r .+ α .* Hd
        _primal_norm(rn) ≤ alg.cg_rtol * gn && return pn
        d = -rn .+ (dot(rn, rn) / dot(r, r)) .* d
        p, r = pn, rn
    end
    return p
end

# τ ≥ 0 with ‖p + τd‖ = Δ: the positive root of aτ² + bτ + c = 0, a = ‖d‖², b = 2pᵀd,
# c = ‖p‖² − Δ². Computed without cancellation (IS-L3): with q = −(b + sign(b)·√disc)/2 the
# positive root is c/q for b ≥ 0 (q < 0) and q/a for b < 0 (q > 0). A zero d has no direction
# to extend, so τ = 0 (the step is p itself).
function _to_boundary(p, d, Δ)
    a, b, c = dot(d, d), 2dot(p, d), dot(p, p) - Δ^2
    iszero(a) && return zero(a)
    s = sqrt(max(b^2 - 4a * c, zero(a)))
    primal(b) < 0 && return (s - b) / (2a)
    iszero(b + s) && return zero(a)   # b = 0, disc = 0: p on the boundary, d tangent to it
    return -2c / (b + s)
end
