# Posterior samplers under soft evidence on coordinates (F4): DPS, MCG, ΠGDM, DiffPIR, DDRM and DAPS beside the twisted sampler of the library, each at the best of
# its settings, on mixtures of 4 Gaussians whose posterior is known. Recorded in `posterior_samplers.md`.
#
# The other samplers are written out here and are not part of the library.
#
# Run: julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/posterior_samplers.jl      (9 minutes on 3 threads)
# Smoke: LENTICULUM_SMOKE=true.
using VariationalDiffusion, LuxCore, Random, LinearAlgebra, Printf
using Statistics: mean
const VD = VariationalDiffusion
const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const sch, width = VPSDE(), 0.1
const N, TRIALS = SMOKE ? (50, 2) : (1000, 8)

# Evidence of width 1/ρ on the first half of the coordinates, drawn from the model. There the components lie close together, so that several stay possible.
function problem(d, ρ, trial)
    rng = Xoshiro(1000d + trial)
    K, h = 4, d ÷ 2
    μ = randn(rng, d, K)
    μ[1:h, :] .*= 0.2
    w = 0.3 .+ rand(rng, K)
    w ./= sum(w)
    k = min(searchsortedfirst(cumsum(w), rand(rng)), K)
    y = [μ[1:h, k] .+ sqrt(width^2 + 1 / ρ^2) .* randn(rng, h); zeros(d - h)]
    D = [fill(float(ρ)^2, h); zeros(d - h)]
    l = [log(w[k]) - sum(abs2, y[1:h] .- μ[1:h, k]) / (2 * (width^2 + 1 / ρ^2)) for k in 1:K]
    p = exp.(l .- maximum(l))
    p ./= sum(p)
    V = 1 ./ (1 / width^2 .+ D)
    mix = GaussianMixtureEps(sch, μ; s = width, weights = w)
    m = ImplicitDiffusion(NoisePredictor(mix, sch), FieldNodes([0.01], zeros(d, 1), [1.0]))
    ps, st = LuxCore.setup(Xoshiro(0), mix)
    return (; m, ps, st, y, D, p, V, c = V .* (μ ./ width^2 .+ D .* y))
end
# The error of the shares (total variation, from the mean responsibilities, so exact draws have no bias) and the width within the components over the exact one
function errors(q, Z)
    L = [log(q.p[k]) - sum((Z[i, j] - q.c[i, k])^2 / q.V[i] for i in axes(Z, 1)) / 2 for k in eachindex(q.p), j in axes(Z, 2)]
    R = exp.(L .- maximum(L; dims = 1))
    R ./= sum(R; dims = 1)
    all(isfinite, R) || return (1.0, Inf)
    S = [sum((Z[i, j] - q.c[i, k])^2 / q.V[i] for i in axes(Z, 1)) for k in eachindex(q.p), j in axes(Z, 2)]
    return (sum(abs, vec(mean(R; dims = 2)) .- q.p) / 2, sqrt(sum(R .* S) / length(Z)))
end
exact(q, rng) = (c = cumsum(q.p); reduce(hcat, [q.c[:, min(searchsortedfirst(c, rand(rng)), length(c))] .+ sqrt.(q.V) .* randn(rng, length(q.V)) for _ in 1:N]))
twisted(q, steps, rng) = first(implicit_sample(q.m, q.y, sqrt.(q.D), q.ps, q.st; n = N, steps, twisted = true, rng))

grid(steps) = VD._logsnr_grid(sch, 1.0, sch.tmin, steps)
eps_(q, X, t) = first(VD._eps_columns(q.m, X, t, q.ps, q.st))
tweedie(X, E, t) = (X .- sigma(sch, t) .* E) ./ alpha(sch, t)
denoised(q, X, t) = tweedie(X, eps_(q, X, t), t)

# Chung et al. 2023 (arXiv:2209.14687): the ancestral step, then a step of length ζ down ‖y - x̂₀(x)‖. `project` (MCG, Chung et al. 2022,
# arXiv:2206.00941) also replaces the measured coordinates by the noised measurement.
function dps(q, steps, rng; ζ, project = false)
    ts, X = grid(steps), randn(rng, length(q.y), N)
    seen = Float64.(q.D .> 0)
    for (t, u) in zip(ts, ts[2:end])
        L, G, E, _ = VD._twist(q.m, X, t, q.y, seen, 0.0, q.ps, q.st)          # L = -‖y - x̂₀‖²/2
        M, sd = VD._ancestral_mean(sch, X, E, t, u)
        X = M .+ sd .* randn(rng, size(X)) .+ 2ζ .* G ./ max.(sqrt.(-2 .* L), 1e-12)'
        project && (X = ifelse.(seen .> 0, alpha(sch, u) .* q.y .+ sigma(sch, u) .* randn(rng, size(X)), X))
    end
    return denoised(q, X, last(ts))
end
# Song et al. 2023: the score of N(y; x̂₀, 1/ρ² + r²), r² = σ²/(σ² + α²) for data of variance 1; `scale` multiplies it
function pigdm(q, steps, rng; scale, unit)
    ts, X = grid(steps), randn(rng, length(q.y), N)
    for (t, u) in zip(ts, ts[2:end])
        r² = unit ? sigma(sch, t)^2 : (sigma(sch, t) / alpha(sch, t))^2
        _, G, E, _ = VD._twist(q.m, X, t, q.y, q.D, r², q.ps, q.st)
        M, sd = VD._ancestral_mean(sch, X, E, t, u)
        X = M .+ sd^2 * scale .* G .+ sd .* randn(rng, size(X))
    end
    return denoised(q, X, last(ts))
end
# Zhu et al. 2023 (arXiv:2305.08995): the denoised estimate, its proximal step to the measurement, then noise again, a part ζ of it new
function diffpir(q, steps, rng; λ, ζ)
    ts, X = grid(steps), randn(rng, length(q.y), N)
    for (t, u) in zip(ts, ts[2:end])
        P = λ * (alpha(sch, t) / sigma(sch, t))^2
        X0 = (q.D .* q.y .+ P .* denoised(q, X, t)) ./ (q.D .+ P)
        E = (X .- alpha(sch, t) .* X0) ./ sigma(sch, t)
        X = alpha(sch, u) .* X0 .+ sigma(sch, u) .* (sqrt(1 - ζ) .* E .+ sqrt(ζ) .* randn(rng, size(X)))
    end
    return denoised(q, X, last(ts))
end
# Kawar et al. 2022 (arXiv:2201.11793) for a measurement of single coordinates, in units where x = x₀ + σ ε
function ddrm(q, steps, rng; η, ηb)
    ts, X = grid(steps), randn(rng, length(q.y), N)
    sy = 1 ./ sqrt.(q.D)
    for (t, u) in zip(ts, ts[2:end])
        E, σ = eps_(q, X, t), sigma(sch, u) / alpha(sch, u)
        X0, Q = tweedie(X, E, t), randn(rng, size(X))
        free = X0 .+ sqrt(1 - η^2) * σ .* E .+ η * σ .* Q
        noisy = X0 .+ sqrt(1 - η^2) * σ .* (q.y .- X0) ./ sy .+ η * σ .* Q
        known = (1 - ηb) .* X0 .+ ηb .* q.y .+ sqrt.(max.(σ^2 .- (ηb .* sy) .^ 2, 0)) .* Q
        X = alpha(sch, u) .* ifelse.(q.D .== 0, free, ifelse.(σ .< sy, noisy, known))
    end
    return denoised(q, X, last(ts))
end
# Zhang et al. 2024 (arXiv:2407.01521): the end x̂₀ of the deterministic flow, then a draw of x₀ from N(x̂₀, r²) times the likelihood, r = c σ/α, then new noise.
# The paper draws by Langevin steps; here the draw is Gaussian and exact.
function daps(q, steps, rng; c, inner = 5)
    ts, X = grid(steps), randn(rng, length(q.y), N)
    X0 = X
    for k in 1:steps
        t = ts[k]
        flow = VD._logsnr_grid(sch, t, sch.tmin, inner)
        for (a, b) in zip(flow, flow[2:end])
            E = eps_(q, X, a)
            X = alpha(sch, b) .* tweedie(X, E, a) .+ sigma(sch, b) .* E
        end
        P = (alpha(sch, t) / (c * sigma(sch, t)))^2
        X0 = (q.D .* q.y .+ P .* denoised(q, X, last(flow))) ./ (q.D .+ P) .+ randn(rng, size(X)) ./ sqrt.(q.D .+ P)
        X = alpha(sch, ts[k + 1]) .* X0 .+ sigma(sch, ts[k + 1]) .* randn(rng, size(X))
    end
    return X0
end

const METHODS = (
    ("exact draws", [(;)], (q, steps, rng; kw...) -> exact(q, rng)),
    ("twisted", [(;)], (q, steps, rng; kw...) -> twisted(q, steps, rng)),
    ("DPS", [(; ζ) for ζ in (0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)], dps),
    ("MCG", [(; ζ, project = true) for ζ in (0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)], dps),
    ("PiGDM", [(; scale, unit) for scale in 2.0 .^ (0:8) for unit in (true, false)], pigdm),
    ("DiffPIR", [(; λ, ζ) for λ in (0.03, 0.1, 0.3, 1.0, 3.0) for ζ in (0.3, 1.0)], diffpir),
    ("DDRM", [(; η, ηb) for η in (0.5, 0.85, 1.0) for ηb in (0.5, 1.0)], ddrm),
    ("DAPS", [(; c) for c in (0.3, 0.5, 0.7, 1.0, 2.0)], daps))

function compare(ds, ρs, steps)
    println("steps = $steps, $N chains, mean of $TRIALS problems: error of the shares (TV) / width over exact, at the setting with the least TV + |log width|")
    for d in ds, ρ in ρs
        problems = [problem(d, ρ, k) for k in 1:TRIALS]
        for (name, settings, f) in METHODS
            results = map(settings) do kw
                e = fetch.([Threads.@spawn errors(q, f(q, steps, Xoshiro(k); kw...)) for (k, q) in enumerate(problems)])
                (mean(first, e), exp(mean(x -> log(last(x)), e)))
            end
            k = argmin([a + abs(log(b)) for (a, b) in results])
            @printf("d %d rho %3.0f %-12s %.3f / %.2f  %s\n", d, ρ, name, results[k]..., isempty(settings[k]) ? "" : string(settings[k]))
        end
        flush(stdout)
    end
end
if SMOKE
    compare((2,), (3.0,), 5)
else
    compare((2, 8), (1.0, 3.0, 10.0, 100.0), 100)
    compare((2,), (10.0,), 1000)
end
