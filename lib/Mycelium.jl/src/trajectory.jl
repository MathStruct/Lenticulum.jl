# I49: the most probable trajectory of a nonlinear state-space model, by Gauss–Newton steps that are Kalman smoothers; see `trajectory.md`.

"""
    TrajectoryReport(converged, iterations, objective, step, reason)

How [`smooth_trajectory`](@ref) ended: the objective at the start, after every iteration, and after the last full step that the result takes if it converged; the last entry is the result's. `step` is the largest change of the last step in posterior standard deviations.
"""
struct TrajectoryReport{T}
    converged::Bool
    iterations::Int
    objective::Vector{T}
    step::T
    reason::String
end

"""
    column_jacobian(f, X) -> Array

The Jacobians of a function that acts on every column of `X` (d, n) by itself, as (size of an output column, d, n). Needs ForwardDiff to be loaded.
"""
function column_jacobian end

"""
    smooth_trajectory(f, h; Q, R, y, m0, P0, start = nothing, method = :auto, jacobian = column_jacobian, maxiter = 100, tol = 1e-6)
        -> (; mean, cov, cross, logZ, report)

The most probable trajectory of ``x_{k+1} = f(x_k) + \\mathcal N(0, Q)``, ``y_k = h(x_k) + \\mathcal N(0, R)``, ``x_1 \\sim \\mathcal N(m_0, P_0)``, and a Gaussian around it.

`f` maps the states (d, N−1) to the next ones and `h` maps the states (d, N) to observations (p, N), each column by itself, for instance `X -> X .+ dt .* sin.(X)`. With time-dependent
coefficients they take a second argument, the steps `ks` of the columns: `(X, ks) -> A * X .+ u[:, ks]`. `y` is (p, N); `Q` and `R` are positive definite, constant or with a last axis as in [`kalman_smoother`](@ref), which takes the steps with
`method`. `start` (d, N) is the first trajectory; the result depends on it if there are several optima. By default it is the means of an extended Kalman filter, which runs one step after the other
on the host and calls the functions with single columns; for device arrays `start` must be given.

Every step is a Gauss–Newton step for the negative log posterior, halved until that falls enough and corrected by a parabola along it. It ends when a full step changes no state by more than `tol` posterior standard deviations
(in `Float32` at least 1e-3), or the objective by no more than its rounding error: `report.step` says how far the last step was.
For `Float32` inputs the scan takes its last solves in `Float64`, which the device must support; the result is `Float32`. `cov` and `cross` are the covariances of the model linearised at the result and `logZ` its ``\\log p(y)``: approximations, exact for linear `f` and `h`.
`jacobian(f, X)` gives the Jacobians, by default through ForwardDiff, which must be loaded then.
"""
function smooth_trajectory(f, h; Q, R, y::AbstractMatrix, m0::AbstractVector, P0::AbstractMatrix, start::Union{Nothing,AbstractMatrix} = nothing, method::Symbol = :auto,
                           jacobian = column_jacobian, maxiter::Integer = 100, tol::Real = 1e-6)
    d = length(m0); p, N = size(y)
    N >= 2 && (start === nothing || size(start) == (d, N)) && size(P0) == (d, d) || throw(DimensionMismatch(
        "smooth_trajectory: start has size $(start === nothing ? "(d, N)" : size(start)), y $(size(y)), m0 $(size(m0)) and P0 $(size(P0)); needs (d, N), (p, N), (d,), (d, d) with N ≥ 2"))
    maxiter >= 1 && tol > 0 || throw(ArgumentError("smooth_trajectory: maxiter and tol must be positive"))
    T = float(promote_type(map(eltype, (Q, R, y, m0, P0, start === nothing ? m0 : start))...)); tol = max(T(tol), eps(T) > 1e-10 ? T(1e-3) : zero(T))
    f, h = _by_steps(f), _by_steps(h)
    if start === nothing
        any(x -> _device_leaf(x) !== nothing, (Q, R, y, m0, P0)) && throw(ArgumentError("smooth_trajectory: give a start for device arrays; the filter that finds one runs on the host"))
        start = _extended_filter(T <: Union{Float16,Float32} ? Float64 : T, f, h, jacobian, Q, R, y, m0, P0)
    end
    mat(M) = T.(ndims(M) == 3 ? permutedims(M, (3, 1, 2)) : reshape(M, 1, size(M)...)); col(v) = reshape(permutedims(v), size(v, 2), size(v, 1), 1)
    weight(M) = _bsolve(M, _beye(M, T, size(M, 2)))[1]
    W0, WQ, WR = weight(mat(P0)), weight(mat(Q)), weight(mat(R))
    dot3(W, a, b) = sum(col(a) .* _bmul(W, col(b)))
    # what the model leaves unexplained at X: the start, the steps, the observations
    function residuals(X)
        F, H = f(X[:, 1:N-1], 1:N-1), h(X, 1:N)
        size(F) == (d, N - 1) && size(H) == (p, N) || throw(DimensionMismatch("smooth_trajectory: f gave size $(size(F)) and h $(size(H)); needs ($d, $(N - 1)) and ($p, $N)"))
        return (reshape(m0, :, 1) .- X[:, 1:1], F .- X[:, 2:N], y .- H)
    end
    energy(r) = (dot3(W0, r[1], r[1]) + dot3(WQ, r[2], r[2]) + dot3(WR, r[3], r[3])) / 2
    X = T.(start); r = residuals(X); E = energy(r); isfinite(E) || throw(ArgumentError("smooth_trajectory: the objective is not finite at the start"))
    trace = [T(E)]; step = T(Inf); reason = ""; converged = false; iterations = 0
    # The scan loses covariances in Float32 where the noise is far below P0 (`kalman.md`). It takes the steps in Float32 until nothing more is to be gained, then goes on in Float64.
    narrow = eps(T) > 1e-10 && (method === :scan || _device_leaf(X) !== nothing); wide = narrow ? Float64 : T
    function linear_solve(X, r)
        A = jacobian(X -> f(X, 1:N-1), X[:, 1:N-1]); H = jacobian(X -> h(X, 1:N), X)
        smoother(W) = map(v -> T.(v), kalman_smoother(; A = W.(A), Q = W.(Q), H = W.(H), R = W.(R), b = W.(r[2]), y = W.(r[3]), m0 = W.(vec(r[1])), P0 = W.(P0), method, refine = 0))
        narrow || return A, H, smoother(wide)
        try
            return A, H, smoother(T)
        catch e
            e isa ArgumentError || rethrow()                 # a covariance that rounding made indefinite
            narrow = false; return A, H, smoother(wide)
        end
    end
    A, H, s = linear_solve(X, r); weight_ = max(maximum(abs, WQ), maximum(abs, WR))
    while true
        D = s.mean; stop = nothing; accepted = false
        sd = sqrt.(max.(_columns_diag(s.cov), floatmin(T))); step = maximum(abs.(D) ./ sd)
        # the slope of the objective along D: −slope is the square of the step in the metric of the posterior precision, twice what the step can gain
        slope = -(dot3(W0, r[1], D[:, 1:1]) + dot3(WQ, r[2], D[:, 2:N] .- _kalman_apply(A, D[:, 1:N-1])) + dot3(WR, r[3], _kalman_apply(H, D)))
        # the rounding error of the objective: of its sum, and of residuals that are small differences of states
        noise = eps(T) * max(16abs(E), max(maximum(abs, X), maximum(abs, y)) * sqrt(2abs(E) * weight_))
        if !isfinite(step) || !isfinite(slope)
            stop = (false, "the step is not finite")
        elseif step <= tol
            stop = (true, "a full step is below tol")
        elseif slope > noise
            stop = (false, "the Gauss–Newton direction leads uphill, by rounding")
        elseif -slope <= noise
            stop = (true, "a full step changes the objective by less than rounding")
        elseif iterations == maxiter
            stop = (false, "maxiter reached")
        end
        if stop !== nothing && stop[1]
            # The result takes the full step, so it must not raise the objective: where the linearisation does not reach as far as the step, the slope can
            # vanish at a point that is no minimum (LP-124, 14). Then some shorter step has to lower it for the search to go on.
            X2 = X .+ D; r2 = residuals(X2); E2 = energy(r2)
            if E2 <= E + noise
                X, r, E = X2, r2, E2
                narrow || push!(trace, E)                      # the result's objective (LP-124, 65)
            else
                X, r, E, accepted = _trajectory_step(residuals, energy, X, r, E, D, slope, noise, -noise)
                accepted || (stop = (true, "no step along the Gauss–Newton direction changes the objective by more than rounding"))
                accepted && iterations == maxiter && (accepted = false; stop = (false, "maxiter reached"))
            end
        elseif stop === nothing
            X, r, E, accepted = _trajectory_step(residuals, energy, X, r, E, D, slope, noise, noise / 2)
            accepted || (stop = (false, "no step along the Gauss–Newton direction lowers the objective"))
        end
        if accepted
            iterations += 1; push!(trace, E)
        elseif narrow
            narrow = false
        else
            converged, reason = stop
            A, H, s = linear_solve(X, r)                       # the Gaussian belongs to the trajectory returned
            break
        end
        A, H, s = linear_solve(X, r)
    end
    return (mean = X, cov = s.cov, cross = s.cross, logZ = s.logZ, report = TrajectoryReport{T}(converged, iterations, trace, step, reason))
end

# the line search along D; a step may end `slack` above what the slope asks for
function _trajectory_step(residuals, energy, X, r, E::T, D, slope, noise, slack) where {T}
    t = one(T)
    for _ in 1:30
        X2 = X .+ t .* D; r2 = residuals(X2); E2 = energy(r2)
        if E2 <= E + T(1e-4) * t * slope + slack                           # noise / 2 as a rule: at the optimum the change is below rounding
            # the minimum of the parabola through both values and the slope: without it a full step that overshoots is taken again and again
            bend = E2 - E - t * slope; u = -slope * t^2 / (2bend)
            if bend > 60noise && abs(u - t) > t / 10
                X3 = X .+ u .* D; r3 = residuals(X3); E3 = energy(r3)
                E3 < E2 && return X3, r3, E3, true
            end
            return X2, r2, E2, true
        end
        t /= 2
    end
    return X, r, E, false
end

# f(X, ks) for a function of the states, or of the states and the steps of their columns
_by_steps(f) = (X, ks) -> applicable(f, X, ks) ? f(X, ks) : f(X)

# the filtered means of an extended Kalman filter: every function linearised at the best state known when it is reached
function _extended_filter(::Type{W}, f, h, jacobian, Q, R, y, m0, P0) where {W}
    d = length(m0); N = size(y, 2); out = zeros(W, d, N); at(M, k) = W.(ndims(M) == 3 ? M[:, :, k] : M)
    x, P = reshape(W.(m0), d, 1), W.(Matrix(P0))
    for k in 1:N
        H, Rk = jacobian(X -> h(X, k:k), x)[:, :, 1], at(R, k); PH = P * H'; S = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(H * PH + Rk); check = false)
        LinearAlgebra.issuccess(S) || throw(ArgumentError("smooth_trajectory: the extended Kalman filter for the start failed at step $k; give a start"))
        K = (S \ PH')'; IKH = LinearAlgebra.I - K * H
        x = x + K * (y[:, k:k] - h(x, k:k)); P = IKH * P * IKH' + K * Rk * K'; out[:, k] = x
        k == N && break
        A = jacobian(X -> f(X, k:k), x)[:, :, 1]; x = f(x, k:k); P = A * P * A' + at(Q, k); P = (P + P') / 2
    end
    return out
end
