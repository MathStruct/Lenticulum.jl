# What a poor guess costs the twisted sampler when the likelihood is given as a function (F60). The likelihood is a Gaussian of width 1/ρ on every coordinate, so the
# posterior is known, and the best guess is the Gaussian widened by v. Recorded in `src/sampler.md` §6.
#
# Run: julia --project=bench lib/VariationalDiffusion.jl/examples/twisted_likelihood.jl      (1 minute on four threads)
# Smoke: LENTICULUM_SMOKE=true.
using VariationalDiffusion, LuxCore, Random, LinearAlgebra, Printf
using Statistics: mean
const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const s, sch = 0.1, VPSDE()
log_gaussian(Z, y, w) = (-w / 2 .* vec(sum(abs2, Z .- y; dims = 1)), w .* (y .- Z))
const GUESSES = (
    "widened by v" => (y, ρ) -> (Z, v) -> log_gaussian(Z, y, 1 / (1 / ρ^2 + v)),
    "v ignored" => (y, ρ) -> (Z, v) -> log_gaussian(Z, y, ρ^2),
    "widened, no gradient" => (y, ρ) -> (Z, v) -> first(log_gaussian(Z, y, 1 / (1 / ρ^2 + v))),
    "flat before v = 0" => (y, ρ) -> (Z, v) -> v > 0 ? zeros(size(Z, 2)) : first(log_gaussian(Z, y, ρ^2)),
)
function case(guess, d, ρ, trial; n = SMOKE ? 50 : 2000, steps = SMOKE ? 5 : 100)
    rng = Xoshiro(100d + trial)
    K = 4; μ = randn(rng, d, K); w = normalize(0.3 .+ rand(rng, K), 1)
    mix = GaussianMixtureEps(sch, μ; s, weights = w)
    m = ImplicitDiffusion(NoisePredictor(mix, sch), FieldNodes([0.01], zeros(d, 1), [1.0]))
    ps, st = LuxCore.setup(Xoshiro(0), mix)
    y = μ[:, searchsortedfirst(cumsum(w), rand(rng) * 0.999)] .+ sqrt(s^2 + 1 / ρ^2) .* randn(rng, d)         # drawn from the model
    l = [log(w[k]) - sum(abs2, y .- μ[:, k]) / (2 * (s^2 + 1 / ρ^2)) for k in 1:K]
    p = normalize(exp.(l .- maximum(l)), 1)
    V = 1 / (1 / s^2 + ρ^2)
    c = V .* (μ ./ s^2 .+ ρ^2 .* y)
    a = c * p
    sd = sqrt.(V .+ [sum(p .* (c[i, :] .- a[i]) .^ 2) for i in 1:d])
    Z, = implicit_sample(m, y, zeros(d), ps, st; n, steps, twisted = true, likelihood = guess(y, ρ), rng = Xoshiro(trial))
    return (sqrt(mean(abs2, (vec(mean(Z; dims = 2)) .- a) ./ sd)), sqrt(mean(vec(mean(abs2, Z .- a; dims = 2)) ./ sd .^ 2)), length(unique(Z[1, :])) / n)
end
println("d rho guess | error of the mean in posterior standard deviations, spread / exact, distinct draws")
for d in (SMOKE ? (2,) : (2, 8)), ρ in (SMOKE ? (1.0,) : (1.0, 10.0, 100.0)), (name, guess) in GUESSES
    runs = SMOKE ? 1 : 10
    r = Vector{NTuple{3,Float64}}(undef, runs)
    Threads.@threads for k in 1:runs
        r[k] = case(guess, d, ρ, k)
    end
    @printf("%d %4.0f %-21s | %.2f %.2f %.2f\n", d, ρ, name, (mean(getindex.(r, i)) for i in 1:3)...)
end
