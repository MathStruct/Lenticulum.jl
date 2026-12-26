# How far the twisted diffusion sampler (F4f) can be trusted: random mixtures of 4 Gaussians of width 0.1 in 2, 8 and 32 dimensions, with evidence of width 1/ρ
# on every coordinate, drawn from the model. The posterior is known. Recorded in `src/sampler.md` §6.
#
# Run: julia --project=bench lib/VariationalDiffusion.jl/examples/twisted_sampler.jl      (about 5 minutes on one thread)
# Smoke: LENTICULUM_SMOKE=true.
using VariationalDiffusion, LuxCore, Random, LinearAlgebra, Printf
using Statistics: mean
const s, sch = 0.1, VPSDE()
const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
function case(d, ρ, n, steps, trial)
    rng = Xoshiro(100d + trial)
    K = 4; μ = randn(rng, d, K); w = 0.3 .+ rand(rng, K); w ./= sum(w)
    mix = GaussianMixtureEps(sch, μ; s, weights = w)
    m = ImplicitDiffusion(NoisePredictor(mix, sch), FieldNodes([0.01], zeros(d, 1), [1.0]))
    ps, st = LuxCore.setup(Xoshiro(0), mix)
    # evidence drawn from the model
    y = μ[:, searchsortedfirst(cumsum(w), rand(rng) * 0.999)] .+ sqrt(s^2 + 1/ρ^2) .* randn(rng, d)
    l = [log(w[k]) - sum(abs2, y .- μ[:, k]) / (2 * (s^2 + 1/ρ^2)) for k in 1:K]; p = exp.(l .- maximum(l)); p ./= sum(p)
    V = 1 / (1/s^2 + ρ^2); c = V .* (μ ./ s^2 .+ ρ^2 .* y)
    t = @elapsed Z, _ = implicit_sample(m, y, fill(ρ, d), ps, st; n, steps, twisted = true, rng = Xoshiro(trial))
    near(Z) = [argmin(vec(sum(abs2, c .- z; dims = 1))) for z in eachcol(Z)]
    cp = cumsum(p); X = reduce(hcat, [c[:, min(searchsortedfirst(cp, rand(rng)), K)] .+ sqrt(V) .* randn(rng, d) for _ in 1:20_000])
    share(Z) = (g = near(Z); [mean(==(k), g) for k in 1:K])
    μp = c * p; Vp = [V + sum(p .* (c[i, :] .- μp[i]).^2) for i in 1:d]
    zμ = sqrt(mean((vec(mean(Z; dims = 2)) .- μp).^2 ./ Vp))
    sd = sqrt(mean(vec(mean(abs2, Z .- μp; dims = 2)) ./ Vp))
    return (sum(abs, share(Z) .- share(X)) / 2, zμ, sd, length(unique(eachcol(Z))) / n, t)
end
println("d rho n steps | mean TV of nearest component (against exact draws), error of the mean in posterior std, spread / exact, distinct draws, seconds")
case(2, 1.0, 50, 10, 1)
for d in (SMOKE ? (2,) : (2, 8, 32)), ρ in (SMOKE ? (3.0,) : (1.0, 3.0, 10.0, 100.0)), (n, steps) in (SMOKE ? ((20, 5),) : ((200, 100), (2000, 100), (2000, 400)))
    r = [case(d, ρ, n, steps, k) for k in 1:(SMOKE ? 2 : 10)]
    @printf("%2d %5.0f %5d %4d | %.3f %.2f %.2f %.2f %.2f\n", d, ρ, n, steps, (mean(getindex.(r, i)) for i in 1:5)...)
end

# A hard clamp outside the data: two components of weights 0.3 and 0.7 at x = ±δ s, clamped at x = 0, so the shares stay 0.3 and 0.7. The other
# coordinates tell the components apart.
function far_clamp(δ, n, runs)
    d = 4
    μ = [-δ*s δ*s; -ones(d - 1) ones(d - 1)]
    mix = GaussianMixtureEps(sch, μ; s, weights = [0.3, 0.7])
    m = ImplicitDiffusion(NoisePredictor(mix, sch), FieldNodes([0.01], zeros(d, 1), [1.0]))
    ps, st = LuxCore.setup(Xoshiro(0), mix)
    q = [mean(<(0), first(implicit_sample(m, zeros(d), [Inf; zeros(d - 1)], ps, st; n, steps = SMOKE ? 5 : 200, twisted = true, rng = Xoshiro(r)))[2, :]) for r in 1:runs]
    return mean(q), sqrt(mean(abs2, q .- 0.3))
end
println("a hard clamp δ standard deviations from both components: share of the first (exact 0.3), its error (root mean square over runs)")
for δ in (SMOKE ? (1,) : (0, 1, 2, 3, 4, 6)), n in (SMOKE ? (20,) : (1000, 8000))
    @printf("%d %5d | %.3f %.3f\n", δ, n, far_clamp(δ, n, SMOKE ? 2 : 10)...)
end
