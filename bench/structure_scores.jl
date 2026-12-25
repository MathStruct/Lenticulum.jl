# Which structure do BIC, Laplace's evidence and held-out predictions choose, against the exact
# evidence (S6)? Three observed variables, x = w z + ε, z ~ N(0, 1), one noise variance; a structure
# says which of the three loadings are free and which are zero (5 structures: one loading alone cannot be told from
# noise of its own, so it is left out, and none). w ~ N(0, 1), log σ² ~ N(0, 1).
#
# The exact evidence is the integral of the closed-form likelihood by importance sampling from a mixture of heavy-tailed
# distributions round the modes ±w; its standard error is reported. The fits are maximum likelihood for
# BIC and for the predictions, and the mode under the prior for Laplace. The held-out score is 5-fold cross-validation of the closed-form
# log density, which is `predictive_free_energy` of the graph for this normalised model (tested in `test/structure_scores.jl`).
#
# Run: julia --project=bench bench/structure_scores.jl
using MyceliumLearning: laplace_evidence
using ADTypes, DifferentiationInterface, ForwardDiff, LinearAlgebra, Printf, Random, Statistics

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const STRUCTURES = [Int[], [1, 2], [1, 3], [2, 3], [1, 2, 3]]

function negloglik(θ, free, S, N)                     # S: second moments, θ = (free loadings; log σ²)
    q = exp(-θ[end])                                  # precision of the noise
    a = isempty(free) ? zero(eltype(θ)) : sum(i -> θ[i]^2, 1:length(free))
    wSw = isempty(free) ? zero(eltype(θ)) : sum(θ[i] * θ[j] * S[free[i], free[j]] for i in eachindex(free), j in eachindex(free))
    # Woodbury: (σ²I + wwᵀ)⁻¹ = q(I − q wwᵀ/(1 + q a)), det = σ⁶(1 + q a)
    return N * (3log(2π) + 3θ[end] + log1p(q * a) + q * (tr(S) - q * wSw / (1 + q * a))) / 2
end
logprior(θ) = -(length(θ) * log(2π) + sum(abs2, θ)) / 2

function minimise(J, θ)
    f = J(θ)
    for _ in 1:200
        g = ForwardDiff.gradient(J, θ)
        λ, V = eigen(Symmetric(ForwardDiff.hessian(J, θ)))
        d = V * ((V' * g) ./ max.(abs.(λ), 1e-6 * maximum(abs, λ)))
        t = 1.0
        while !(J(θ - t * d) <= f) && t > 1e-12; t /= 2; end
        new = θ - t * d
        fn = J(new)
        done = f - fn < 1e-12 * (1 + abs(f))
        θ, f = new, fn
        done && break
    end
    return θ, f
end
# from several starts: the likelihood has more than one mode when a loading's sign is unclear
function fit(J, free, S)
    p = length(free)
    p == 0 && return minimise(J, [log(tr(S) / 3)])
    E = eigen(Symmetric(S[free, free]))
    v = E.vectors[:, end] * sqrt(max(E.values[end], 1e-3) / 2)
    signs = ([1, 1, 1], [1, -1, 1], [1, 1, -1], [-1, 1, 1])
    return argmin(last, [minimise(J, [s[1:p] .* v; log(tr(S) / 6)]) for s in signs])
end
# Importance sampling: a t-distribution (5 degrees of freedom) round both modes, and the prior.
function exact(J, θ, H, free, rng, M)
    n = length(θ); ν = 5
    L = cholesky(Symmetric(inv(Symmetric(H)))).L * 1.2
    mirror = [fill(-1.0, n - 1); 1.0]
    logc = loggamma_half(ν + n) - loggamma_half(ν) - n / 2 * log(ν * π) - logdet(L)
    t(x, m) = logc - (ν + n) / 2 * log1p(sum(abs2, L \ (x - m)) / ν)
    logw = map(1:M) do k
        u = rand(rng)
        x = if u < 0.1
            randn(rng, n)
        else
            y = θ + L * randn(rng, n) / sqrt(sum(abs2, randn(rng, ν)) / ν)
            u < 0.55 ? y : mirror .* y
        end
        q = log(0.1 * exp(logprior(x)) + 0.45 * exp(t(x, θ)) + 0.45 * exp(t(mirror .* x, θ)))
        -J(x) - q
    end
    m = maximum(logw); w = exp.(logw .- m)
    return -(m + log(mean(w))), std(w) / mean(w) / sqrt(M)
end
# log Γ(k/2) for an integer k
loggamma_half(k) = k == 1 ? log(π) / 2 : k == 2 ? 0.0 : log((k - 2) / 2) + loggamma_half(k - 2)

function scores(X, rng; M, folds = 5)
    N = size(X, 2); S = X * X' / N
    part = [mod1(i, folds) for i in 1:N]
    map(STRUCTURES) do free
        F(θ) = negloglik(θ, free, S, N)
        J(θ) = F(θ) - logprior(θ)
        θml, Fml = fit(F, free, S)
        θ, _ = fit(J, free, S)
        e = laplace_evidence(F, θ; logprior, ad = AutoForwardDiff())
        ex, se = exact(J, θ, e.hessian, free, rng, M)
        heldout = sum(1:folds) do k
            tr_, te = X[:, part .!= k], X[:, part .== k]
            St, n = tr_ * tr_' / size(tr_, 2), size(tr_, 2)
            θk, _ = fit(v -> negloglik(v, free, St, n), free, St)
            negloglik(θk, free, te * te' / size(te, 2), size(te, 2))
        end
        # both modes ±w are counted once by Laplace: log 2 when the structure has loadings
        lap = isempty(free) ? e.value : e.value - log(2)
        (; bic = Fml + length(θ) * log(N) / 2, laplace = lap, laplace_one_mode = e.value, heldout, exact = ex, se)
    end
end

function run()
    sizes = SMOKE ? (20,) : (10, 30, 100, 300, 1000)
    reps, M = SMOKE ? (2, 200) : (200, 4000)
    println("chosen structures against the exact evidence's choice, $reps data sets per row. Error: mean |difference of score to the")
    println("structure without loadings, minus the exact one|, nats, over structures whose loadings are all present in the truth, and over")
    println("those with a loading that is absent from it. Regret: mean exact evidence lost by the choice, nats")
    names = (:bic, :laplace, :laplace_one_mode, :heldout)
    @printf("%6s %-17s %8s %8s %8s %8s %8s   %s\n", "N", "score", "agrees", "present", "absent", "regret", "truth", "largest standard error of the exact values")
    for N in sizes
        rng = Xoshiro(N)
        rows = map(1:reps) do _
            k = rand(rng, eachindex(STRUCTURES))                      # truth from the prior
            w = zeros(3); w[STRUCTURES[k]] .= randn(rng, length(STRUCTURES[k]))
            X = w * randn(rng, 1, N) + exp(randn(rng) / 2) * randn(rng, 3, N)
            (k, scores(X, rng; M))
        end
        se = maximum(s.se for (_, r) in rows for s in r)
        for nm in (:exact, names...)
            get_(r, n) = [getfield(s, n) for s in r]
            pick = [argmin(get_(r, nm)) for (_, r) in rows]
            best = [argmin(get_(r, :exact)) for (_, r) in rows]
            miss = [(abs(get_(r, nm)[j] - get_(r, nm)[1] - get_(r, :exact)[j] + get_(r, :exact)[1]), STRUCTURES[j] ⊆ STRUCTURES[k])
                    for (k, r) in rows for j in 2:length(STRUCTURES)]
            present, absent = ([m for (m, inside) in miss if inside == b] for b in (true, false))
            regret = mean(r[p].exact - r[b].exact for ((_, r), p, b) in zip(rows, pick, best))
            @printf("%6d %-17s %7.1f%% %8.3f %8.3f %8.3f %7.1f%%   %s\n", N, nm, 100mean(pick .== best), mean(present), mean(absent), regret,
                    100mean(p == k for ((k, _), p) in zip(rows, pick)), nm === :exact ? @sprintf("%.3f", se) : "")
        end
    end
end
run()
