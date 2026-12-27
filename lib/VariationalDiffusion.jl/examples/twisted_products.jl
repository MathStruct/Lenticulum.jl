# The twisted sampler on products of two Gaussian mixtures in 2, 8 and 32 dimensions, with evidence on half of the coordinates (F56). The product is known.
# Recorded in `src/product.md` §5.
#
# Run: julia --project=bench lib/VariationalDiffusion.jl/examples/twisted_products.jl      (2 minutes on one thread)
# Smoke: LENTICULUM_SMOKE=true.
using VariationalDiffusion, LuxCore, Random, LinearAlgebra, Printf
using Statistics: mean
const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const s = VPSDE()

# factors: (μ, s, w, coords, β). Returns the shares, means and covariances (diagonal) of the product times the evidence.
function mixture_product(factors, d, y, ρ)
    choices = vec(collect(Iterators.product((axes(f.μ, 2) for f in factors)...)))
    out = map(choices) do ks
        Λ, h, l = Float64.(ρ .^ 2), ρ .^ 2 .* y, -sum(ρ .^ 2 .* y .^ 2) / 2
        for (f, k) in zip(factors, ks)
            Λ[f.coords] .+= f.β / f.s^2
            h[f.coords] .+= f.β .* f.μ[:, k] ./ f.s^2
            l += f.β * (log(f.w[k]) - sum(abs2, f.μ[:, k]) / (2f.s^2))
        end
        (l + sum(h .^ 2 ./ Λ .- log.(Λ)) / 2, h ./ Λ, 1 ./ Λ)
    end
    p = exp.(first.(out) .- maximum(first, out))
    return (p ./ sum(p), reduce(hcat, getindex.(out, 2)), reduce(hcat, last.(out)))
end

function relation(μ, width, w)
    mix = GaussianMixtureEps(s, μ; s = width, weights = w)
    return (ImplicitDiffusion(NoisePredictor(mix, s), FieldNodes([0.01], zeros(size(μ, 1), 1), [1.0])), LuxCore.setup(Xoshiro(0), mix)...)
end
function case(d, seed; n = SMOKE ? 50 : 2000, steps = SMOKE ? 60 : 200)
    rng = Xoshiro(700 + seed)
    # the components lie close enough that several keep a share in every dimension
    a, b, w = randn(rng, d, 3) ./ sqrt(d), randn(rng, d, 2) ./ sqrt(d), normalize(0.3 .+ rand(rng, 3), 1)
    y, ρ = 0.3 .* randn(rng, d), [i <= d ÷ 2 ? 1.0 : 0.0 for i in 1:d]
    p, c, V = mixture_product([(; μ = a, s = 0.4, w, coords = 1:d, β = 1), (; μ = b, s = 0.5, w = [0.5, 0.5], coords = 1:d, β = 1)], d, y, ρ)
    A, B = relation(a, 0.4, w), relation(b, 0.5, [0.5, 0.5])
    Z, = implicit_sample(ProductRelation(A[1], B[1]), y, ρ, (A[2], B[2]), (A[3], B[3]); n, steps, twisted = true, rng = Xoshiro(seed))
    L = [log(p[k]) - sum((Z[i, j] - c[i, k])^2 / V[i, k] + log(V[i, k]) for i in 1:d) / 2 for k in eachindex(p), j in 1:n]
    R = exp.(L .- maximum(L; dims = 1))
    R ./= sum(R; dims = 1)
    μ = c * p
    v = [V[i, 1] + sum(p .* (c[i, :] .- μ[i]) .^ 2) for i in 1:d]
    return (sum(abs, vec(mean(R; dims = 2)) .- p) / 2, sqrt(mean(abs2, (vec(mean(Z; dims = 2)) .- μ) ./ sqrt.(v))), mean(vec(mean(abs2, Z .- μ; dims = 2)) ./ v), length(unique(Z[1, :])) / n)
end
println("d | error of the shares (TV), error of the mean in standard deviations, variance / exact, distinct draws")
for d in (SMOKE ? (2,) : (2, 8, 32))
    r = [case(d, seed) for seed in 1:(SMOKE ? 1 : 6)]
    @printf("%2d | %.3f %.3f %.3f %.2f\n", d, (mean(getindex.(r, i)) for i in 1:4)...)
end
