# F23: does the path of the two block clocks matter when a correlated Gaussian pair is denoised?
#
# x = (x_1, x_2) has unit variances and correlation ρ. Each coordinate has its own VP clock. All paths go from
# the integrated times (U, U) down to (umin, umin), with the same number n of denoiser calls:
#   synchronous   both clocks take n steps together
#   staggered     x_2 follows n/4 steps behind x_1, both take 3n/4 steps
#   alternating   one clock moves at a time, in turns, n/2 steps each
#   held          x_1 goes all the way while x_2 stays at U, then x_2 goes
# Steps are uniform in log(a / s), as in the library's sampler.
#
# 1. Exact reverse kernels: every path gives the same law of the end given the start.
# 2. DDPM's ancestral step with the exact denoiser, each coordinate sampled independently. Its law is computed
#    exactly. The conditional mean is right on every path, the covariance is too small by an amount that
#    depends on the path.
# 3. The same steps with a trained `NoisePredictor` with `NoiseBlocks`, trained at equal or at independent
#    clocks, from samples. Also the query x_1 given a clean x_2.
#
# Errors. mean: rms error of E[end | start] over starts, divided by the exact posterior's rms standard
# deviation. cov: ‖V - V*‖ / ‖V*‖ for the covariance V of the end given the start (its mean over starts).
# For the trained predictors both come from several runs per start, with random numbers not used in training.
#   julia -t 4 --project=bench bench/block_clock_paths.jl     (LENTICULUM_SMOKE=true: smaller)
using LinearAlgebra: BLAS, Diagonal, I, Symmetric, cholesky, eigvals, norm, tr
using Printf: @printf, @sprintf
using Random: Xoshiro, randn!
using Statistics: mean, median
using Lux: Chain, Dense, gelu, setup
using Optimisers: Adam, adjust!, setup as optimiser, update!
using VariationalDiffusion: NoisePredictor, VPSDE, alpha, denoise, denoising_loss, integrated_beta, sigma
using Zygote: gradient

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const VP = VPSDE()
const UMIN = integrated_beta(VP, 1e-3)
const STARTS = (0.3, 1.0)                                      # the time t at which the reverse run starts
const PATHS = (:synchronous, :staggered, :alternating, :held)

scales(u) = (exp(-u / 2), -expm1(-u))                          # a and s²
time_of(u) = (sqrt(0.01 + 39.8u) - 0.1) / 19.9                 # inverse of B(t) = 0.1t + 9.95t²

"n steps from U down to UMIN, uniform in log(a / s)."
function grid(U, n)
    l(u) = -log(expm1(u)) / 2
    us = [log1p(exp(-2x)) for x in range(l(U), l(UMIN); length = n + 1)]
    us[1], us[end] = U, UMIN
    return us
end

"The clocks (u_1, u_2) before and after each of n steps."
function path(kind, U, n)
    if kind == :synchronous
        g = grid(U, n)
        return [(g[k], g[k]) for k in 1:n+1]
    elseif kind == :staggered
        lag = n ÷ 4
        g = grid(U, n - lag)
        return [(g[min(k, n - lag + 1)], g[max(k - lag, 1)]) for k in 1:n+1]
    end
    g = grid(U, n ÷ 2)
    kind == :held && return [[(u, U) for u in g]; [(UMIN, u) for u in g[2:end]]]
    return [(g[(k + 1) ÷ 2 + 1], g[k ÷ 2 + 1]) for k in 0:n]
end

correlation(ρ) = [1.0 ρ; ρ 1.0]
gains(u) = Diagonal([scales(u[1])[1], scales(u[2])[1]])
noises(u) = Diagonal([scales(u[1])[2], scales(u[2])[2]])
marginal(Σ, u) = Symmetric(gains(u) * Σ * gains(u) + noises(u))

"E[x(w) | x(u)] = M x(u) and the covariance V, for clocks w <= u."
function reverse_kernel(Σ, u, w)
    A = Diagonal(gains(u).diag ./ gains(w).diag)                # forward x(u) = A x(w) + independent noise
    W = marginal(Σ, w)
    M = W * A / marginal(Σ, u)
    return M, Matrix(W) - M * A * W
end

"DDPM's step u → w per coordinate: x(w) = p x(u) + q x̂ + noise of variance v, x̂ the denoised state."
function ancestral(u, w)
    a, s² = scales(u)
    b, r² = scales(w)
    d² = -expm1(-(u - w))
    return a / b * r² / s², b * d² / s², d² * r² / s²
end

mean_error(M, M★, V★, S) = sqrt(max(tr((M - M★) * S * (M - M★)'), 0) / tr(V★))
cov_error(V, V★) = norm(V - V★) / norm(V★)

# ── 1. exact reverse kernels ─────────────────────────────────────────────────────────────────────
function exact_kernels()
    worst = 0.0
    for ρ in (0.0, 0.5, 0.9, 0.99), t in STARTS, kind in PATHS, n in (8, 32)
        Σ, U = correlation(ρ), integrated_beta(VP, t)
        p = path(kind, U, n)
        @assert length(p) == n + 1 && p[1] == (U, U) && p[end] == (UMIN, UMIN)
        @assert all(p[k+1] != p[k] && all(p[k+1] .<= p[k]) for k in 1:n)
        M, V = Matrix(1.0I, 2, 2), zeros(2, 2)
        for k in 1:n
            m, v = reverse_kernel(Σ, p[k], p[k+1])
            M, V = m * M, m * V * m' + v
        end
        M★, V★ = reverse_kernel(Σ, p[1], p[end])
        worst = max(worst, norm(M - M★), cov_error(V, V★))
    end
    @assert worst < 1e-9
    @printf("1. exact reverse kernels: all paths agree with the one-step kernel, largest difference %.1e\n", worst)
end

# ── 2. ancestral steps, exact denoiser ───────────────────────────────────────────────────────────
"The law of the end given the start, for the ancestral steps with the exact denoiser."
function ancestral_law(Σ, p)
    M, V = Matrix(1.0I, 2, 2), zeros(2, 2)
    for k in 1:length(p)-1
        c = [ancestral(p[k][i], p[k+1][i]) for i in 1:2]
        D = Σ * gains(p[k]) / marginal(Σ, p[k])                 # E[x_0 | x(u)]
        m = Diagonal(getindex.(c, 1)) + Diagonal(getindex.(c, 2)) * D
        @assert isapprox(m, reverse_kernel(Σ, p[k], p[k+1])[1]; atol = 1e-9)    # the step's mean is exact
        M, V = m * M, m * V * m' + Diagonal(getindex.(c, 3))
    end
    return M, V
end

function exact_denoiser()
    println("2. ancestral steps with the exact denoiser: covariance error (the mean error is below 1e-9 everywhere)")
    calls = SMOKE ? (8, 32) : (8, 16, 32, 64, 128, 256)
    @printf("   ρ     start t  path         %s   correlation of the end at n = 32 (exact)\n", join((@sprintf("n = %-4d", n) for n in calls), "  "))
    for ρ in (0.0, 0.5, 0.9, 0.99), t in STARTS
        Σ, U = correlation(ρ), integrated_beta(VP, t)
        for kind in PATHS
            errors = map(calls) do n
                p = path(kind, U, n)
                M, V = ancestral_law(Σ, p)
                M★, V★ = reverse_kernel(Σ, p[1], p[end])
                @assert mean_error(M, M★, V★, marginal(Σ, p[1])) < 1e-9
                @assert eigvals(Symmetric(V★ - V))[1] > -1e-12  # never too wide in any direction
                cov_error(V, V★)
            end
            @assert issorted(errors; rev = true)
            M, V = ancestral_law(Σ, path(kind, U, 32))
            E = M * marginal(Σ, (U, U)) * M' + V
            @printf("   %.2f  %.1f      %-11s  %s   %.4f (%.4f)\n", ρ, t, kind, join((@sprintf("%.6f", e) for e in errors), "  "),
                E[1, 2] / sqrt(E[1, 1] * E[2, 2]), marginal(Σ, (UMIN, UMIN))[1, 2])
        end
    end
end

# ── 3. a trained predictor ───────────────────────────────────────────────────────────────────────
half_logsnr(t) = log(alpha(VP, t) / sigma(VP, t))
features(x, t) = vcat(x, Float32.(half_logsnr.(t)) ./ 3, Float32.(sigma.(Ref(VP), t)))

"Times with log(a / s) uniform between t = 1 and t = 1e-3; one per column, or one per block and column."
function draw_times(rng, clocks, B)
    lo, hi = half_logsnr(1.0), half_logsnr(1e-3)
    l = lo .+ (hi - lo) .* rand(rng, clocks == :equal ? 1 : 2, B)
    t = time_of.(log1p.(exp.(-2 .* l)))
    return clocks == :equal ? repeat(t, 2) : t
end

function train(ρ, clocks, seed)
    rng = Xoshiro(seed)
    width, steps, B = SMOKE ? (16, 20, 64) : (64, 2500, 512)
    p = NoisePredictor(Chain(Dense(6 => width, gelu), Dense(width => width, gelu), Dense(width => 2)), VP;
        input = features, blocks = [1:1, 2:2])
    ps, st = setup(rng, p)
    opt = optimiser(Adam(3.0f-3), ps)
    L = Float32.(cholesky(correlation(ρ)).L)
    for k in 1:steps
        x, t, ε = L * randn(rng, Float32, 2, B), draw_times(rng, clocks, B), randn(rng, Float32, 2, B)
        g = gradient(q -> denoising_loss(p, x, t, ε, q, st)[1] / B, ps)[1]
        adjust!(opt, 3.0f-3 * (1 + cos(Float32(π) * k / steps)) / 2)
        opt, ps = update!(opt, ps, g)
    end
    return (X, u) -> denoise(p, X, repeat(time_of.([u...]), 1, size(X, 2)), ps, st)[1]
end
exact_model(Σ) = (X, u) -> Float32.(Σ * gains(u) / marginal(Σ, u)) * X

"Runs the ancestral steps along the path p from the columns X."
function run_path(rng, model, p, X)
    ξ = similar(X)
    for k in 1:length(p)-1
        c = [ancestral(p[k][i], p[k+1][i]) for i in 1:2]
        take(j) = Float32.(getindex.(c, j))
        X = take(1) .* X .+ take(2) .* model(X, p[k]) .+ sqrt.(take(3)) .* randn!(rng, ξ)
    end
    return X
end

"""
N starts with K runs each, from a random stream of its own: the rms error of the conditional mean (in units of the
exact standard deviation), the mean conditional covariance, and the ends. The exact denoiser, whose conditional
mean is exact, runs on the same noise, so the error of the mean is estimated from the difference of the two.
"""
function conditional(model, Σ, p, seed; N = SMOKE ? 100 : 5000, K = SMOKE ? 5 : 16)
    X = repeat(Float32.(cholesky(marginal(Σ, p[1])).L) * randn(Xoshiro(10_000 + seed), Float32, 2, N), 1, K)
    ends(m) = Float64.(run_path(Xoshiro(20_000 + seed), m, p, X))
    Y = ends(model)
    d = reshape(Y .- ends(exact_model(Σ)), 2, N, K)
    bias, y = mean(d; dims = 3), reshape(Y, 2, N, K)
    noise = sum(abs2, d .- bias) / (N * K * (K - 1))        # what sampling adds to the squared bias
    R = reshape(y .- mean(y; dims = 3), 2, :)
    V★ = reverse_kernel(Σ, p[1], p[end])[2]
    return sqrt(max(sum(abs2, bias) / N - noise, 0) / tr(V★)), R * R' / (N * (K - 1)), Y
end

spread(v) = @sprintf("%.3f (%.3f-%.3f)", median(v), minimum(v), maximum(v))

"One row of the table: one start and one path, the exact denoiser and all trained models."
function path_row(models, ρ, t, kind, n)
    Σ = correlation(ρ)
    p = path(kind, integrated_beta(VP, t), n)
    V★ = reverse_kernel(Σ, p[1], p[end])[2]
    law = ancestral_law(Σ, p)[2]
    @assert cov_error(conditional(exact_model(Σ), Σ, p, 0)[2], law) < (SMOKE ? 0.4 : 0.03)    # the sampler has the computed law
    errors(model, seed) = ((m, V, _) = conditional(model, Σ, p, seed); (m, cov_error(V, V★)))
    fitted = [[errors(model, s) for (s, model) in enumerate(ms)] for ms in models]
    return @sprintf("   %.1f      %-11s  %.3f             %s", t, kind, cov_error(law, V★), join((spread(getindex.(v, j)) for v in fitted for j in 1:2), "  "))
end

"x_1 given a clean x_2, whose clock stays at t = 1e-3 while x_1 comes from t = 1: slope, error of the mean, variance."
function query(model, Σ, p, seed)
    err, V, Y = conditional(model, Σ, p, seed)
    @assert V[2, 2] < 1e-8                                    # held means held
    return sum(Y[1, :] .* Y[2, :]) / sum(abs2, Y[2, :]), err, V[1, 1]
end

function trained()
    ρ, n, seeds = 0.9, 32, SMOKE ? 1 : 3
    clocks = (:equal, :independent)
    tasks = [[Threads.@spawn(train(ρ, c, s)) for s in 1:seeds] for c in clocks]
    models = [map(fetch, ts) for ts in tasks]
    println("3. ρ = ", ρ, ", ", n, " calls; median over ", seeds, " trainings (smallest to largest)")
    println("   start t  path         exact denoiser    trained at equal clocks                        trained at independent clocks")
    println("                         cov               mean                    cov                    mean                    cov")
    foreach(println, map(fetch, [Threads.@spawn(path_row(models, ρ, t, kind, n)) for t in STARTS for kind in PATHS]))
    Σ = correlation(ρ)
    p = [(u, UMIN) for u in grid(integrated_beta(VP, 1.0), n)]
    M★, V★ = reverse_kernel(Σ, p[1], p[end])
    M, V = ancestral_law(Σ, p)
    @printf("   query: x_1 given a clean x_2; exact slope %.3f and variance %.3f; exact denoiser: slope %.3f, variance %.3f\n",
        M★[1, 2], V★[1, 1], M[1, 2], V[1, 1])
    for (c, ms) in zip(clocks, models)
        q = [query(model, Σ, p, s) for (s, model) in enumerate(ms)]
        println("   trained at ", c, " clocks: slope ", spread(getindex.(q, 1)), ", error of the mean ", spread(getindex.(q, 2)), ", variance ", spread(getindex.(q, 3)))
    end
end

function main()
    BLAS.set_num_threads(1)                                    # the trainings run in parallel, `julia -t 4`
    @assert all(isapprox(time_of(integrated_beta(VP, t)), t; rtol = 1e-9) for t in (1e-3, 0.1, 0.5, 1.0))
    exact_kernels()
    exact_denoiser()
    trained()
    return nothing
end

main()
