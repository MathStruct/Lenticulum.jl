# L32: can a model find its own forks by splitting quadratic branches, and does each new branch earn its inference cost?
#
# A walk of T steps from a known origin, seen with noise: x_t = x_{t-1} + b_t(k_t) + w_t, y_t = x_t + ε_t, one switch k_t with K_t
# branches per step, w ~ N(0, q), ε ~ N(0, r). Eliminating x couples the switches, so the exact likelihood is a mixture over all
# ∏ K_t assignments: that product is the peak table. In the increments u_t = y_t - y_{t-1} each assignment is the Gaussian
# N(b(k), qI + rDD'), with D the difference matrix. The E-step is
# exact, by enumeration; the M-step improves (q, r) by inner iterations and has a small ridge, so this is a generalised EM.
#
# split: start with one branch per step; propose for every branch the two centres of a clustering of its residuals, refit, take the
#        proposal with the best validation score; stop when there is no gain (rule "any") or it is below two standard errors ("2 se"),
#        or no proposal keeps the table within the budget.
# merge: start with two branches at every step; merge the two closest branches of a step as long as validation does not lose.
#   julia bench/branch_splitting.jl [fixtures] [budget]     (standard libraries only; LENTICULUM_SMOKE=true: small)
using LinearAlgebra: Diagonal, I, SymTridiagonal, Symmetric, cholesky, dot, eigen, logdet
using Printf: @printf
using Random: Xoshiro, rand, randexp, randn
using Statistics: mean, std

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const T = 6
const DD = Matrix(SymTridiagonal([1.0; fill(2.0, T - 1)], fill(-1.0, T - 1)))      # y₀ is known, so the first increment has one noise
const EIG = eigen(Symmetric(DD))

struct Model; b::Vector{Vector{Float64}}; π::Vector{Vector{Float64}}; q::Float64; r::Float64; end
table(m) = prod(length, m.b)
assignments(m) = vec(collect(Iterators.product(eachindex.(m.b)...)))
covariance(m) = Symmetric(m.q * I + m.r * DD)

"Log joint of every assignment (rows) and sample (columns)."
function log_joint(m, U, ks = assignments(m))
    F = cholesky(covariance(m)); W = F.L \ U; out = Matrix{Float64}(undef, length(ks), size(U, 2)); c = -(T * log(2pi) + logdet(F)) / 2
    for (a, k) in enumerate(ks)
        μ = F.L \ [m.b[t][k[t]] for t in 1:T]; w = c + sum(log(m.π[t][k[t]]) for t in 1:T)
        for n in axes(U, 2)
            s = 0.0; @inbounds for t in 1:T; s += (W[t, n] - μ[t])^2; end
            out[a, n] = w - s / 2
        end
    end
    return out
end
function normalise!(L)
    scores = vec(maximum(L; dims = 1)); L .= exp.(L .- scores'); z = vec(sum(L; dims = 1)); L ./= z'
    return scores .+ log.(z)
end
scores(m, U) = normalise!(log_joint(m, U))

"Generalised EM. Offsets (with a tiny ridge towards the old ones) and weights in closed form; (q, r) by 20 inner EM steps on the scatter in the eigenbasis of DD'."
function fit(m, U; most = 300, tol = 1e-6)
    ks = assignments(m); N = size(U, 2); at = cumsum([0; length.(m.b)]); last = -Inf
    for _ in 1:most
        R = log_joint(m, U, ks); ℓ = mean(normalise!(R)); ℓ < last - 1e-9 && error("EM went down by ", last - ℓ)
        ℓ - last < tol && break
        last = ℓ; P = inv(cholesky(covariance(m))); w = vec(sum(R; dims = 2)); RU = U * R'
        A = zeros(at[end], at[end]); h = zeros(at[end])
        for (a, k) in enumerate(ks), t in 1:T
            i = at[t] + k[t]; h[i] += dot(P[:, t], RU[:, a])
            for s in 1:T; A[i, at[s]+k[s]] += w[a] * P[t, s]; end
        end
        # shifting one step's empty branch leaves A singular: keep the old offset there
        for i in eachindex(h); A[i, i] += 1e-9N; end
        old = reduce(vcat, m.b); β = Symmetric(A) \ (h .+ 1e-9N .* old)
        b = [β[at[t]+1:at[t+1]] for t in 1:T]
        π = [[max(sum(w[a] for (a, k) in enumerate(ks) if k[t] == j) / N, 1e-6) for j in eachindex(m.b[t])] for t in 1:T]
        M = reduce(hcat, [[b[t][k[t]] for t in 1:T] for k in ks])
        C = (U * U' - RU * M' - M * RU' + M * Diagonal(w) * M') / N; s = [dot(v, C * v) for v in eachcol(EIG.vectors)]; q, r = m.q, m.r
        for _ in 1:20
            λ = q .+ r .* EIG.values; μ = EIG.values
            q, r = max(mean(@. q^2 * s / λ^2 + q - q^2 / λ), 1e-6), max(mean(@. r^2 * μ * s / λ^2 + r - r^2 * μ / λ), 1e-6)
        end
        m = Model(b, [p ./ sum(p) for p in π], q, r)
    end
    return m
end
single(U) = fit(Model([[mean(U[t, :])] for t in 1:T], [[1.0] for _ in 1:T], 0.2, 0.2), U)

"Two-means on the residuals of branch j of step t, weighted by its responsibility, from the quartiles."
function split_branch(m, U, t, j)
    ks = assignments(m); R = log_joint(m, U, ks); normalise!(R)
    ρ = vec(sum(R[[k[t] == j for k in ks], :]; dims = 1)); x = U[t, :]; p = sortperm(x); c = cumsum(ρ[p]); c[end] < 4 && return nothing
    lo, hi = x[p[findfirst(>=(c[end] / 4), c)]], x[p[findfirst(>=(3c[end] / 4), c)]]; share = 0.5
    for _ in 1:50
        left = x .< (lo + hi) / 2; a, b = sum(ρ[left]), sum(ρ[.!left]); min(a, b) < 1e-3 && return nothing
        lo, hi, share = dot(ρ[left], x[left]) / a, dot(ρ[.!left], x[.!left]) / b, a / (a + b)
    end
    b, π = deepcopy(m.b), deepcopy(m.π); push!(b[t], hi); push!(π[t], π[t][j] * (1 - share)); b[t][j] = lo; π[t][j] *= share
    return Model(b, π, m.q, m.r)
end
function merge_branches(m, t)
    length(m.b[t]) < 2 && return nothing
    p = sortperm(m.b[t]); b, π = m.b[t][p], m.π[t][p]; i = argmin(diff(b)); w = π[i] + π[i+1]
    b₂ = [b[1:i-1]; (π[i] * b[i] + π[i+1] * b[i+1]) / w; b[i+2:end]]; π₂ = [π[1:i-1]; w; π[i+2:end]]
    B, Π = deepcopy(m.b), deepcopy(m.π); B[t] = b₂; Π[t] = π₂; return Model(B, Π, m.q, m.r)
end

"For the rules \"any\" and \"2 se\": the model, the proposals that the budget refused in the round where the rule stopped, and the refits until then."
function grow(U, V, budget)
    m = single(U); careful = nothing; refits = 0
    while true
        proposals = [p for t in 1:T for j in eachindex(m.b[t]) for p in (split_branch(m, U, t, j),) if p !== nothing]
        inside = filter(p -> table(p) <= budget, proposals); refused = length(proposals) - length(inside)
        base = scores(m, V); fits = [fit(p, U) for p in inside]; refits += length(fits)
        gains = [scores(f, V) .- base for f in fits]
        k = isempty(fits) ? 0 : argmax(mean.(gains)); gain = k == 0 ? -Inf : mean(gains[k])
        careful === nothing && (k == 0 || gain < 2std(gains[k]) / sqrt(size(V, 2))) && (careful = (; m, refused, refits))
        gain > 0 || return (; m, refused, refits), careful
        m = fits[k]
    end
end
function shrink(U, V)
    m = double(U); best = mean(scores(m, V)); refits = 0
    while true
        fits = [fit(p, U) for t in 1:T for p in (merge_branches(m, t),) if p !== nothing]; refits += length(fits)
        isempty(fits) && return m, refits
        s, k = findmax(f -> mean(scores(f, V)), fits); s >= best || return m, refits
        m, best = fits[k], s
    end
end
"Two branches at every step, from the quartiles."
function double(U)
    q(x, p) = sort(x)[ceil(Int, p * length(x))]
    return fit(Model([[q(U[t, :], 0.25), q(U[t, :], 0.75)] for t in 1:T], [[0.5, 0.5] for _ in 1:T], 0.2, 0.2), U)
end

# Fixtures: the true branches per step, and how samples are drawn.
flat() = [[0.3] for _ in 1:T]
with(pairs...) = (b = flat(); for (t, v) in pairs; b[t] = v; end; b)
const FIXTURES = [
    ("one Gaussian", flat(), :independent), ("Laplace steps", flat(), :laplace), ("two forks", with(2 => [-1.0, 1.0], 5 => [-1.0, 1.0]), :independent),
    ("two close forks", with(2 => [-0.6, 0.6], 5 => [-0.6, 0.6]), :independent), ("three-way and fork", with(2 => [-1.8, 0.0, 1.8], 5 => [-1.0, 1.0]), :independent),
    ("one choice, two steps", with(2 => [-1.0, 1.0], 5 => [-1.0, 1.0]), :linked)]
const Q, NOISE = 0.1, 0.1
function sample(rng, b, how, N)
    U = zeros(T, N)
    for n in 1:N
        k = how == :linked ? fill(rand(rng, 1:2), T) : [rand(rng, eachindex(b[t])) for t in 1:T]; ε = [0.0; sqrt(NOISE) .* randn(rng, T)]
        w = how == :laplace ? sqrt(Q) .* 3 .* randexp(rng, T) ./ sqrt(2) .* rand(rng, (-1, 1), T) : sqrt(Q) .* randn(rng, T)
        for t in 1:T; U[t, n] = b[t][min(k[t], length(b[t]))] + w[t] + ε[t+1] - ε[t]; end
    end
    return U
end
truth(b) = Model(b, [fill(1 / length(v), length(v)) for v in b], Q, NOISE)
"Best score of the truth: for the linked choice only the assignments with equal choices count. Unknown for Laplace steps."
function true_scores(b, how, U)
    how == :laplace && return fill(NaN, size(U, 2))
    m = truth(b); how == :independent && return scores(m, U)
    ks = [k for k in assignments(m) if k[2] == k[5]]; return normalise!(log_joint(m, U, ks)) .+ log(2)
end
"Share of the branches at true forks with a fitted branch within half the distance to the nearest other one, at a step that was split."
function recall(m, b)
    forks = [t for t in 1:T if length(b[t]) > 1]; isempty(forks) && return NaN
    hits = [length(m.b[t]) > 1 && minimum(abs.(m.b[t] .- c)) < minimum(abs(c - d) for d in b[t] if d != c) / 2 for t in forks for c in b[t]]
    return mean(hits)
end
false_splits(m, b) = sum(max(0, length(m.b[t]) - length(b[t])) for t in 1:T)

function data(rng, b, how, N); return sample(rng, b, how, N), sample(rng, b, how, N), sample(rng, b, how, SMOKE ? 500 : 4000); end
const RULES = ("one branch", "two everywhere", "split, any", "split, 2 se", "merge", "true structure")
function fixtures(seeds; N = 300)
    println("1. ", T, " steps, ", N, " training and ", N, " validation samples, budget 64, means over ", seeds, " seeds; held-out score in nats per sample")
    println("   fixture                 rule            | below the truth   above one branch | recall   false splits | table: mean  max | refits")
    for (label, b, how) in FIXTURES
        rows = Dict(r => NTuple{6,Float64}[] for r in RULES); seconds = 0.0
        for seed in 1:seeds
            U, V, H = data(Xoshiro(1000seed), b, how, N); top = mean(true_scores(b, how, H))
            seconds += @elapsed begin; one = single(U); two = double(U); (any_, careful) = grow(U, V, 64); (merged, r₂) = shrink(U, V); known = fit(truth(b), U); end
            base = mean(scores(one, H))
            for (rule, m, refits) in zip(RULES, (one, two, any_.m, careful.m, merged, known), (0, 0, any_.refits, careful.refits, r₂, 0))
                s = mean(scores(m, H)); push!(rows[rule], (top - s, s - base, recall(m, b), false_splits(m, b), table(m), refits))
            end
        end
        for rule in RULES
            x = [mean(getindex.(rows[rule], i)) for i in 1:6]
            @printf("   %-23s %-15s | %13.3f %17.3f  | %6.2f %12.1f   | %9.1f %5d | %5.0f\n", label, rule, x[1], x[2], x[3], x[4], x[5], maximum(getindex.(rows[rule], 5)), x[6])
        end
        @printf("   %-23s %.1f s per seed\n", "", seconds / seeds)
    end
end
function budgets(seeds; N = 300)
    b = with(2 => [-1.0, 1.0], 3 => [-1.0, 1.0], 5 => [-1.0, 1.0]); println("\n2. three forks (true table 8) under a budget, rule \"2 se\", ", seeds, " seeds")
    println("   budget | below the truth   recall   table | seeds in which the budget refused proposals when the rule stopped")
    for budget in (1, 2, 4, 8, 16, 64)
        rows = map(1:seeds) do seed
            U, V, H = data(Xoshiro(1000seed), b, :independent, N); (; m, refused) = last(grow(U, V, budget))
            (mean(true_scores(b, :independent, H)) - mean(scores(m, H)), recall(m, b), table(m), refused > 0)
        end
        @printf("   %6d | %13.3f %10.2f %7.1f | %d\n", budget, (mean(getindex.(rows, i)) for i in 1:3)..., count(last, rows))
    end
end

parts = isempty(ARGS) ? ["fixtures", "budget"] : ARGS
"fixtures" in parts && fixtures(SMOKE ? 1 : 10; N = SMOKE ? 100 : 300)
"budget" in parts && budgets(SMOKE ? 1 : 10; N = SMOKE ? 100 : 300)
