# References of the compositional benchmark (`PROTOCOL.md`), none of which calls the library. All in 256-bit arithmetic.

"""
Kalman filter and Rauch–Tung–Striebel smoother of `m` (`ssm_data`), where step t has a sensor only if `seen[t]`. `clamps` are
pairs (t, value): the position at step t is known exactly. Returns means and standard deviations (2 × T+1) and
log p(evidence), or `nothing` if the clamps contradict each other. A clamp repeated with the same value adds nothing.
"""
function smoother_reference(m; seen = trues(m.T), clamps = ())
    setprecision(BigFloat, 256) do
        A, H, Q, R = big.(m.A), big.(m.H), big.(m.Q), big(m.R[1])
        μ, P, logz = big.(m.μ0), big.(m.P0), big(0.0)
        predicted, filtered = Any[], Any[(μ, P)]
        for t in 1:m.T
            μ, P = A * μ, A * P * A' + Q
            push!(predicted, (μ, P))
            sensors = Tuple{BigFloat,BigFloat}[]
            seen[t] && push!(sensors, (big(m.ys[t][1]), R))
            append!(sensors, ((big(v), big(0.0)) for (s, v) in clamps if s == t))
            for (y, r) in sensors
                S = (H * P * H')[1] + r; e = y - (H * μ)[1]
                if S < big(1e-60)                       # a repeated clamp
                    abs(e) < 1e-60 ? continue : return nothing
                end
                logz -= (e^2 / S + log(2 * big(π) * S)) / 2
                K = P * H' / S
                μ, P = μ + K[:, 1] * e, P - K * H * P
            end
            push!(filtered, (μ, P))
        end
        smoothed = Any[last(filtered)]
        for t in m.T:-1:1
            (μf, Pf), (μp, Pp), (μs, Ps) = filtered[t], predicted[t], last(smoothed)
            G = Pf * A' * inv(Pp)
            push!(smoothed, (μf + G * (μs - μp), Pf + G * (Ps - Pp) * G'))
        end
        reverse!(smoothed)
        mean = Float64[s[1][i] for i in 1:2, s in smoothed]
        sd = Float64[sqrt(max(s[2][i, i], big(0.0))) for i in 1:2, s in smoothed]
        return (; mean, sd, logz = Float64(logz))
    end
end

"""
The equations of a graph of scalar variables, read off its factors: pairs of (coefficients by variable, right-hand side, variance).
"""
function equations(g, ps)
    map(g.factors) do f
        F = f.factor
        at = Dict(g.edges[e].channel => g.edges[e].variable for e in g.edges_of_factor[f.id])
        F isa GaussianPrior && return ([only(values(at)) => 1.0], F.μ[1], F.Σ[1, 1])
        p = ps[f.name]
        return ([at[c] => p.A[c][1, 1] for c in keys(p.A)], p.c[1], F.Q[1, 1])
    end
end

"Mean, standard deviation and log evidence of the joint Gaussian of scalar equations, in the arithmetic of `T`."
function joint_solve(n, rows, ::Type{T} = BigFloat) where {T}
    J, h, c = zeros(T, n, n), zeros(T, n), zero(T)
    for (a, b, v) in rows
        for (i, x) in a
            h[i] += T(x) * T(b) / T(v)
            for (j, y) in a
                J[i, j] += T(x) * T(y) / T(v)
            end
        end
        c += (T(b)^2 / T(v) + log(2 * T(π) * T(v))) / 2
    end
    C = cholesky(Symmetric(J)); μ = C \ h
    logz = dot(h, μ) / 2 - logdet(C) / 2 + n * log(2 * T(π)) / 2 - c
    return (; mean = Float64.(μ), sd = Float64.(sqrt.(diag(inv(C)))), logz = Float64(logz))
end
