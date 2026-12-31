# RxInfer on the state-space model with sensors at some steps only. The model contains only the sensors that exist: a `missing`
# observation would leave RxInfer without a free energy.
module External
import RxInfer
using RxInfer: @model, MvNormalMeanCovariance, infer, GraphPPL
@model function masked_ssm(y, steps, T, A, H, Q, R, μ0, P0)
    x0 ~ MvNormalMeanCovariance(μ0, P0)
    x_prev = x0
    i = 0
    for t in 1:T
        x[t] ~ MvNormalMeanCovariance(A * x_prev, Q)
        if i < length(steps) && steps[i + 1] == t
            i += 1
            y[i] ~ MvNormalMeanCovariance(H * x[t], R)
        end
        x_prev = x[t]
    end
end
"""
Means and standard deviations of x0 … x_T and log p(y). RxInfer refuses a last state without a sensor, and has no rule for the
transition when that state gets its `Uninformative` factor. So its model ends at the last sensor, and the steps after it are predicted here.
"""
function smooth(m, seen)
    steps = findall(seen); L = last(steps)
    r = infer(model = masked_ssm(; steps, T = L, m.A, m.H, m.Q, m.R, m.μ0, m.P0), data = (y = m.ys[steps],), free_energy = true,
              options = (limit_stack_depth = 100,))
    q = [r.posteriors[:x0]; r.posteriors[:x]]
    means, covs = Vector{Float64}[RxInfer.mean.(q)...], Matrix{Float64}[RxInfer.cov.(q)...]
    for _ in L+1:m.T
        push!(means, m.A * last(means)); push!(covs, m.A * last(covs) * m.A' + m.Q)
    end
    return (; mean = reduce(hcat, means), sd = reduce(hcat, [sqrt.([V[1, 1], V[2, 2]]) for V in covs]), logz = -last(r.free_energy))
end
end
