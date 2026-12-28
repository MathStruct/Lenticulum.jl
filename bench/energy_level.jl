# L14: which estimator gives the constant of an energy, and when its standard error can be trusted.
#   1. one contrast against the reference, the average over the reference's points alone, and a telescope of eight contrasts,
#      by dimension, with the same number of points;
#   2. the coverage of the standard error by the number of confusable points: where `energy_level` should refuse;
#   3. an energy that is not the one of the points: the bias, and what the check sees;
#   4. an energy learned by energy discrepancy (L13);
#   5. a reference fitted to the points that it is then compared with.
# Run: julia -t auto --project=bench bench/energy_level.jl   (needs only MyceliumLearning; results in lib/MyceliumLearning.jl/src/energy_level.md)
using MyceliumLearning, LinearAlgebra, Printf, Random
const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
contrast(a_x, a_y) = MyceliumLearning._contrast(a_x, a_y)     # a = −E − log q; without the refusal

mean(v) = sum(v) / length(v)
rms(v) = sqrt(mean(abs2.(v)))
logmeanexp(v) = (m = maximum(v); m + log(mean(exp.(v .- m))))
# repetitions in parallel, each with its own seed
repeated(f, n, seed) = (out = Vector{Any}(undef, n); Threads.@threads(for i in 1:n; out[i] = f(Xoshiro(hash((seed, i)))); end); identity.(out))

println("1. log Z of N(0, I) against N(0, 1.5² I), 2000 points from each; all numbers are root mean square errors")
gaussian(λ, V) = vec(sum(abs2, V; dims = 1)) .* λ ./ 2 .- size(V, 1) / 2 * log(λ)   # −log density, up to a shared constant
for d in (1, 4, 16, 32, 64, 128)
    N, K, λ₀ = SMOKE ? 200 : 2000, 8, 1 / 1.5^2
    λ = exp.(range(log(λ₀), 0; length = K + 1))
    out = repeated(SMOKE ? 4 : 100, d) do rng
        a(V, from, to) = gaussian(from, V) .- gaussian(to, V)
        X, Y = randn(rng, d, N), 1.5 .* randn(rng, d, N)
        one = contrast(a(X, λ₀, 1.0), a(Y, λ₀, 1.0))
        steps = [contrast(a(randn(rng, d, N ÷ K) ./ sqrt(λ[k+1]), λ[k], λ[k+1]), a(randn(rng, d, N ÷ K) ./ sqrt(λ[k]), λ[k], λ[k+1])) for k in 1:K]
        (; one, reference = logmeanexp(a(Y, λ₀, 1.0)), chain = sum(s.logZ for s in steps), error = sqrt(sum(s.stderror^2 for s in steps)))
    end
    @printf("   d = %3d: one contrast %.3f (reported %.3f, confusable %6.1f)   reference alone %.3f   telescope %.3f (reported %.3f)\n", d,
            rms([o.one.logZ for o in out]), rms([o.one.stderror for o in out]), mean([o.one.confused for o in out]),
            rms([o.reference for o in out]), rms([o.chain for o in out]), rms([o.error for o in out]))
end

println("2. coverage by the number k of confusable points: N(0, 1) against N(δ, s²), δ from 0.5 to 8, s in 0.4, 1, 2.5")
settings = [(; N₁, N₀, δ, s) for (N₁, N₀) in ((200, 200), (1000, 1000), (300, 3000), (3000, 300)) for δ in 0.5:0.5:8 for s in (0.4, 1.0, 2.5)]
runs = reduce(vcat, [repeated(SMOKE ? 2 : 200, j) do rng
    a(v) = (v - c.δ)^2 / 2c.s^2 + log(c.s) - v^2 / 2
    contrast(a.(randn(rng, c.N₁)), a.(c.δ .+ c.s .* randn(rng, c.N₀)))
end for (j, c) in enumerate(settings)])
for (lo, hi) in ((0, 0.1), (0.1, 1), (1, 3), (3, 6), (6, 10), (10, 20), (20, 50), (50, Inf))
    r = filter(r -> lo <= r.confused < hi, runs)
    isempty(r) && continue
    z = [abs(r.logZ / r.stderror) for r in r]
    @printf("   k %4.1f to %4.1f: %5d runs, within 1, 2, 3 standard errors %.3f %.3f %.3f, worst %5.1f; check beyond 5: %.4f\n",
            lo, hi, length(r), mean(z .< 1), mean(z .< 2), mean(z .< 3), maximum(z), mean([abs(r.mismatch) > 5 for r in r]))
end

for n in (150, 300)   # false alarms: the energy is right, N(3.2, 1) against N(0, 1)
    out = repeated(SMOKE ? 20 : 20_000, n) do rng
        a(v) = (v - 3.2)^2 / 2 - v^2 / 2
        contrast(a.(randn(rng, n)), a.(3.2 .+ randn(rng, n)))
    end
    r = filter(o -> o.confused >= 10, out)
    @printf("   n = %4d: mean k %.0f of the %d runs not refused; check beyond 5: %.5f\n", n, mean([o.confused for o in r]), length(r), mean([abs(o.mismatch) > 5 for o in r]))
end

println("3. points from N(0, 1), the energy ½λ(x − m)², reference N(0, 2²), 2000 points from each")
for (λ, m) in ((1.0, 0.0), (1.1, 0.0), (1.3, 0.0), (0.7, 0.0), (1.0, 0.1), (1.0, 0.3))
    out = repeated(SMOKE ? 4 : 400, (λ, m)) do rng
        a(v) = v^2 / 8 + log(2) - λ * (v - m)^2 / 2 + log(λ) / 2
        contrast(a.(randn(rng, 2000)), a.(2 .* randn(rng, 2000)))
    end
    @printf("   λ = %.1f, m = %.1f: bias %+.4f, reported error %.4f, mean check %+.1f\n", λ, m,
            mean([o.logZ for o in out]), mean([o.stderror for o in out]), mean([o.mismatch for o in out]))
end

println("4. ½λ(x − m)² learned by energy discrepancy from N data points of N(0, 1); then the level from N other data, and from draws of the model")
for N in (300, 3000)
    out = repeated(SMOKE ? 4 : 200, N) do rng
        x = randn(rng, N)
        P = [p.x for p in perturbed_points(rng, [(x = v,) for v in x], (x = GaussianPerturbation(1.0),); M = 8)]
        # Newton on θ = (λ, λm), in which the energy is linear and the loss convex: the softmax's mean and covariance
        φ(v) = [v^2 / 2, -v]
        θ = [0.5, 0.0]
        for _ in 1:15
            g, H = zeros(2), zeros(2, 2)
            for i in 1:N
                D = [φ(x[i]) - φ(P[j, i]) for j in axes(P, 1)]
                q = exp.([dot(θ, v) for v in D]); q ./= 1 + sum(q)
                μ = sum(q .* D)
                g += μ; H += sum(q[j] * D[j] * D[j]' for j in eachindex(D)) - μ * μ'
            end
            θ -= H \ g
        end
        λ, h = θ
        λ > 0 || return nothing
        truth = h^2 / 2λ + log(2π / λ) / 2
        a(v) = v^2 / 8 + log(8π) / 2 - (λ * v^2 / 2 - h * v)
        y = 2 .* randn(rng, N)
        data, model = contrast(a.(randn(rng, N)), a.(y)), contrast(a.(h / λ .+ randn(rng, N) ./ sqrt(λ)), a.(y))
        ((data.logZ - truth), data.stderror, (model.logZ - truth), model.stderror)
    end
    out = filter(!isnothing, out)
    @printf("   N = %4d: from data, error %.4f against %.4f reported; from the model, %.4f against %.4f\n", N,
            rms([o[1] for o in out]), rms([o[2] for o in out]), rms([o[3] for o in out]), rms([o[4] for o in out]))
end

println("5. a Gaussian in 3 dimensions; the reference is a Gaussian with 1.5 times the covariance of n points")
for n in (30, 100, 1000), same in (true, false)
    scales = [1.0, 2.0, 0.5]
    out = repeated(SMOKE ? 4 : 2000, (n, same)) do rng
        X = randn(rng, 3, n) .* scales
        F = same ? X : randn(rng, 3, n) .* scales
        μ = vec(sum(F; dims = 2)) ./ n
        L = cholesky(Symmetric(1.5 .* (F .- μ) * (F .- μ)' ./ (n - 1))).L
        a(V) = vec(sum(abs2, L \ (V .- μ); dims = 1)) ./ 2 .+ logdet(L) .- vec(sum(abs2, V ./ scales; dims = 1)) ./ 2
        contrast(a(X), a(μ .+ L * randn(rng, 3, n)))
    end
    z = [o.logZ / o.stderror for o in out]
    @printf("   n = %4d, fitted to %s points: bias %+.2f standard errors, within 2: %.3f\n", n, same ? "the same" : "other", mean(z), mean(abs.(z) .< 2))
end
