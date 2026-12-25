# I49: the most probable trajectory of a nonlinear state-space model, by Gauss–Newton steps that are Kalman smoothers; see `trajectory.md`.

"""
    TrajectoryReport(converged, iterations, objective, step, reason)

How [`smooth_trajectory`](@ref) ended: the objective after every iteration (the first entry is the start's) and the largest change of the last step in posterior standard deviations.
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
    smooth_trajectory(f, h; Q, R, y, m0, P0, start, method = :auto, jacobian = column_jacobian, maxiter = 100, tol = 1e-6)
        -> (; mean, cov, cross, logZ, report)

The most probable trajectory of ``x_{k+1} = f(x_k) + \\mathcal N(0, Q)``, ``y_k = h(x_k) + \\mathcal N(0, R)``, ``x_1 \\sim \\mathcal N(m_0, P_0)``, and a Gaussian around it.

`f` maps the states (d, N−1) to the next ones and `h` maps the states (d, N) to observations (p, N), each column by itself, for instance `X -> X .+ dt .* sin.(X)`. With time-dependent
coefficients they close over arrays with a column per step. `y` is (p, N); `Q` and `R` are positive definite, constant or with a last axis as in [`kalman_smoother`](@ref), which takes the steps with
`method`. `start` (d, N) is the first trajectory; the result depends on it if there are several optima.

Every step is a Gauss–Newton step for the negative log posterior, halved until that falls enough and corrected by a parabola along it. It ends when a full step changes no state by more than `tol` posterior standard deviations
(in `Float32` at least 1e-3), or the objective by no more than its rounding error: `report.step` says how far the last step was. `cov` and `cross` are the covariances of the model linearised at the result and `logZ` its ``\\log p(y)``: approximations, exact for linear `f` and `h`.
`jacobian(f, X)` gives the Jacobians, by default through ForwardDiff, which must be loaded then.
"""
function smooth_trajectory(f, h; Q, R, y::AbstractMatrix, m0::AbstractVector, P0::AbstractMatrix, start::AbstractMatrix, method::Symbol = :auto,
                           jacobian = column_jacobian, maxiter::Integer = 100, tol::Real = 1e-6)
    d, N = size(start); p = size(y, 1)
    N >= 2 && size(y, 2) == N && length(m0) == d && size(P0) == (d, d) || throw(DimensionMismatch(
        "smooth_trajectory: start has size $(size(start)), y $(size(y)), m0 $(size(m0)) and P0 $(size(P0)); needs (d, N), (p, N), (d,), (d, d) with N ≥ 2"))
    maxiter >= 1 && tol > 0 || throw(ArgumentError("smooth_trajectory: maxiter and tol must be positive"))
    T = float(promote_type(map(eltype, (Q, R, y, m0, P0, start))...)); tol = max(T(tol), eps(T) > 1e-10 ? T(1e-3) : zero(T))
    mat(M) = T.(ndims(M) == 3 ? permutedims(M, (3, 1, 2)) : reshape(M, 1, size(M)...)); col(v) = reshape(permutedims(v), size(v, 2), size(v, 1), 1)
    weight(M) = _bsolve(M, _beye(M, T, size(M, 2)))[1]
    W0, WQ, WR = weight(mat(P0)), weight(mat(Q)), weight(mat(R))
    dot3(W, a, b) = sum(col(a) .* _bmul(W, col(b)))
    # what the model leaves unexplained at X: the start, the steps, the observations
    function residuals(X)
        F, H = f(X[:, 1:N-1]), h(X)
        size(F) == (d, N - 1) && size(H) == (p, N) || throw(DimensionMismatch("smooth_trajectory: f gave size $(size(F)) and h $(size(H)); needs ($d, $(N - 1)) and ($p, $N)"))
        return (reshape(m0, :, 1) .- X[:, 1:1], F .- X[:, 2:N], y .- H)
    end
    energy(r) = (dot3(W0, r[1], r[1]) + dot3(WQ, r[2], r[2]) + dot3(WR, r[3], r[3])) / 2
    X = T.(start); r = residuals(X); E = energy(r); isfinite(E) || throw(ArgumentError("smooth_trajectory: the objective is not finite at the start"))
    trace = [T(E)]; step = T(Inf); reason = "maxiter reached"; converged = false; iterations = 0
    solve_(X, r) = (A = jacobian(f, X[:, 1:N-1]); H = jacobian(h, X); (A, H, kalman_smoother(; A, Q, H, R, b = r[2], y = r[3], m0 = vec(r[1]), P0, method, refine = 0)))
    A, H, s = solve_(X, r)
    for outer iterations in 1:maxiter
        D = s.mean
        sd = sqrt.(max.(_columns_diag(s.cov), floatmin(T))); step = maximum(abs.(D) ./ sd)
        if !(step > tol)
            converged = isfinite(step); reason = converged ? "a full step is below tol" : "the step is not finite"
            iterations -= 1; break
        end
        # the slope of the objective along D
        slope = -(dot3(W0, r[1], D[:, 1:1]) + dot3(WQ, r[2], D[:, 2:N] .- _kalman_apply(A, D[:, 1:N-1])) + dot3(WR, r[3], _kalman_apply(H, D)))
        # −slope is the square of the step in the metric of the posterior precision, twice what the step can gain
        if -slope <= 16eps(T) * abs(E)
            converged = true; reason = "a full step changes the objective by less than rounding"; iterations -= 1; break
        end
        t = one(T); accepted = false
        for _ in 1:30
            X2 = X .+ t .* D; r2 = residuals(X2); E2 = energy(r2)
            if E2 <= E + T(1e-4) * t * slope + 8eps(T) * abs(E)            # the last term: at the optimum the change is below rounding
                # the minimum of the parabola through both values and the slope: without it a full step that overshoots is taken again and again
                bend = E2 - E - t * slope; u = -slope * t^2 / (2bend)
                if bend > 1000eps(T) * abs(E) && abs(u - t) > t / 10
                    X3 = X .+ u .* D; r3 = residuals(X3); E3 = energy(r3)
                    E3 < E2 && ((X2, r2, E2) = (X3, r3, E3))
                end
                X, r, E, accepted = X2, r2, E2, true
                break
            end
            t /= 2
        end
        accepted || (reason = "no step along the Gauss–Newton direction lowers the objective"; iterations -= 1; break)
        push!(trace, E); A, H, s = solve_(X, r)
    end
    # the Gaussian of the linearised model at X; at convergence its mean is X up to `tol`
    converged && (X = X .+ s.mean)
    return (mean = X, cov = s.cov, cross = s.cross, logZ = s.logZ, report = TrajectoryReport{T}(converged, iterations, trace, step, reason))
end
