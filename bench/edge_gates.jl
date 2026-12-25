# Gates against one shared shrinkage and against BIC (S4): y = X θ + ε, a few large weights among absent ones.
# Every method sets its own hyperparameters by the evidence, on a grid; the noise variance 1 is known.
#   julia --project=bench bench/edge_gates.jl
using MyceliumLearning, LinearAlgebra, Random

const DRAWS = get(ENV, "LENTICULUM_SMOKE", "false") == "true" ? 3 : 200
const P = 8

posterior(X, y, v) = (S = inv(Symmetric(I / v + X'X)); (S * X'y, S))
# −log p(y) with every weight N(0, v)
function free_energy(X, y, v)
    C = cholesky(Symmetric(I + v .* X * X'))
    return (sum(abs2, C.L \ y) + logdet(C) + length(y) * log(2π)) / 2
end
const VARS = 4.0 .^ (-3:3)
function ridge(X, y)
    v = argmin(v -> free_energy(X, y, v), VARS)
    return first(posterior(X, y, v))
end
function gates(X, y)
    best = (Inf, nothing)
    for v in VARS, π in (0.1, 0.3, 0.5, 0.7, 0.9)
        m, S = posterior(X, y, v)
        e = edge_gates(m, S, zeros(P), v * Matrix(1.0I, P, P); blocks = [[i] for i in 1:P], probability = π)
        F = free_energy(X, y, v) + e.shift
        F < best[1] && (best = (F, e))
    end
    return best[2]
end
function bic(X, y)
    n = length(y); best = (Inf, zeros(P), falses(P))
    for k in 0:(2^P - 1)
        on = BitVector((k >> (i - 1)) & 1 == 1 for i in 1:P); w = zeros(P); w[on] = X[:, on] \ y
        s = sum(abs2, y - X * w) / 2 + count(on) * log(n) / 2
        s < best[1] && (best = (s, w, on))
    end
    return best[2], best[3]
end

BLAS.set_num_threads(1)
println("rows: n, correlation of the inputs, share of weights present; root mean square error of θ, then wrong edge decisions per data set")
for n in (20, 100), ρ in (0.0, 0.8), share in (0.125, 0.5, 1.0)
    rng = Xoshiro(1); err = zeros(4); wrong = zeros(2)
    for _ in 1:DRAWS
        X = sqrt(ρ) .* randn(rng, n) .+ sqrt(1 - ρ) .* randn(rng, n, P)
        there = shuffle(rng, 1:P) .<= round(Int, share * P); θ = there .* 1.5 .* randn(rng, P)
        y = X * θ + randn(rng, n)
        e = gates(X, y); b, on = bic(X, y)
        for (i, w) in enumerate((X \ y, ridge(X, y), e.mean, b))
            err[i] += sum(abs2, w - θ)
        end
        wrong .+= (count((e.probability .> 0.5) .!= there), count(on .!= there))
    end
    r(x) = round(x; digits = 3)
    println((n, ρ, share), "  least squares, ridge, gates, BIC: ", r.(sqrt.(err ./ (DRAWS * P))), "  wrong, gates and BIC: ", r.(wrong ./ DRAWS)); flush(stdout)
end
