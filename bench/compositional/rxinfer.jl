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
"Means and standard deviations of x0 … x_T and log p(y)."
function smooth(m, seen)
    steps = findall(seen)
    r = infer(model = masked_ssm(; steps, m.T, m.A, m.H, m.Q, m.R, m.μ0, m.P0), data = (y = m.ys[steps],), free_energy = true,
              options = (limit_stack_depth = 100,))
    q = [r.posteriors[:x0]; r.posteriors[:x]]
    return (; mean = reduce(hcat, RxInfer.mean.(q)), sd = reduce(hcat, [sqrt.([V[1, 1], V[2, 2]]) for V in RxInfer.cov.(q)]), logz = -last(r.free_energy))
end
end
