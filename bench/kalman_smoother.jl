# Accuracy in Float32 and time of `kalman_smoother` (I50, `lib/Mycelium.jl/src/kalman.md`) beside the precision form `smooth_chain`.
#
#     julia --project=bench bench/kalman_smoother.jl
#
# Errors: the largest of means, covariances (also filtered) in units of the posterior standard deviations, and of log p(y), against Float64 on the inputs as
# rounded to Float32. Observations are simulated from the model. Times: one thread, minimum of 3. Smoke (LENTICULUM_SMOKE=true): short chains.
using Mycelium, LinearAlgebra, Random, Printf, Logging

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
function model(rng, d, N; q = 1.0, r = 1.0, p = 1)
    pd(n, s) = (B = randn(rng, n, n); Matrix(Symmetric(s * B * B' / n)) + 0.2s * I)
    m = (A = 0.95 * Matrix(qr(randn(rng, d, d)).Q), Q = pd(d, q), b = randn(rng, d), H = randn(rng, p, d), R = pd(p, r), m0 = randn(rng, d), P0 = pd(d, 1.0))
    x = m.m0 + cholesky(m.P0).L * randn(rng, d); y = zeros(p, N)
    for k in 1:N; y[:, k] = m.H * x + cholesky(m.R).L * randn(rng, p); x = m.A * x + m.b + cholesky(m.Q).L * randn(rng, d); end
    return merge(m, (; y))
end
function err(o, x)
    sd(C) = stack([sqrt.(diag(C[:, :, k])) for k in axes(C, 3)]); s, f = sd(o.cov), sd(o.filtered_cov)
    c(a, b, s) = maximum(k -> maximum(abs, (a[:, :, k] - b[:, :, k]) ./ (s[:, k] * s[:, k]')), axes(a, 3))
    e = max(maximum(abs, (x.mean - o.mean) ./ s), c(x.cov, o.cov, s), abs(x.logZ - o.logZ) / abs(o.logZ))
    return haskey(x, :filtered_mean) ? max(e, maximum(abs, (x.filtered_mean - o.filtered_mean) ./ f), c(x.filtered_cov, o.filtered_cov, f)) : e
end
println("| d | p | q | r | scan | sequential | scan without refinement | precision form |\n|---|---|---|---|---|---|---|---|")
for (d, p, q, r) in ((2, 1, 1e-1, 1.0), (2, 1, 1e-5, 1.0), (2, 1, 1e-1, 1e-4), (2, 1, 1e-5, 1e-4), (8, 1, 1e-1, 1.0), (8, 1, 1e-5, 1.0), (8, 1, 1e-1, 1e-4), (8, 1, 1e-5, 1e-4),
                     (8, 4, 1e-1, 1e-4), (8, 4, 1e-4, 1e-4), (8, 4, 1e-6, 1e-4), (8, 4, 1e-6, 1e-5), (8, 4, 1e-6, 1e-6))
    s = map(v -> Float32.(v), model(Xoshiro(2000), d, SMOKE ? 20 : 2000; q, r, p)); m = map(v -> Float64.(v), s); o = kalman_smoother(; m..., method = :sequential)
    c = chain_potentials(m.A, m.b, m.Q; m.H, m.R, m.y, m.m0, m.P0)
    x = with_logger(() -> smooth_chain(Float32.(c.J), Float32.(c.h), Float32.(c.Λ), Float32.(c.η)), NullLogger())
    @printf("| %d | %d | %.0e | %.0e | %.0e | %.0e | %.0e | %.0e |\n", d, p, q, r, err(o, kalman_smoother(; s..., method = :scan)), err(o, kalman_smoother(; s..., method = :sequential)),
        err(o, kalman_smoother(; s..., method = :scan, refine = 0)), err(o, merge(x, (; logZ = x.logZ + c.logc))))
end
println("\n| N | d | scan (ms) | sequential (ms) |\n|---|---|---|---|")
for (d, N) in (SMOKE ? ((2, 20),) : ((2, 1000), (8, 1000), (2, 20_000)))
    m = model(Xoshiro(1), d, N); t(method) = (f() = kalman_smoother(; m..., method); f(); 1e3 * minimum(@elapsed(f()) for _ in 1:3))
    @printf("| %d | %d | %.1f | %.1f |\n", N, d, t(:scan), t(:sequential))
end
