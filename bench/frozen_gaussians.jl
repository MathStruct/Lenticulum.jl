# F45: two models with continuous private states, trained apart and then frozen, exchange beliefs through a relation over
# their states. When is a joint Gaussian enough?
#
# An entity has states s, t ∈ ℝ². View x ∈ ℝ⁶ is linear in s plus noise, view y ∈ ℝ⁶ linear in t plus noise. With equal
# probability t = c Q s + √(1-c²) e or t = c Q Rot(θ) s + √(1-c²) e. So s and t are standard normal for every angle θ: each
# view alone is Gaussian, and a Gaussian model of it is right. Only the relation has two branches. Their mean correlation is
# c cos(θ/2) in every direction: at θ = 0 there is one branch, at θ = 180° the states are uncorrelated.
#
# Model A is a probabilistic PCA of views x alone, model B of views y alone, on other entities; those of A spread wider. Their
# states are found up to a rotation. Then only a mixture of K Gaussians over both states is fitted, by EM on pairs.
#
# 1. Gain in log loss (y from x) against θ: K = 1, 2, 4, the best possible, and the best with K = 1, which has a closed form.
# 2. Against the number of pairs, with shuffled pairs, without the correction for the training prior, and with posterior
#    means taken for states.
# 3. Checks: messages against the joint density of the views, a rotated private space, the closed form.
#   julia -t 4 bench/frozen_gaussians.jl     (standard library only; LENTICULUM_SMOKE=true: smaller)
using LinearAlgebra: BLAS, Diagonal, I, Symmetric, cholesky, diag, eigen, logdet, norm, qr, svdvals, tr
using Printf: @printf
using Random: Xoshiro
using Statistics: mean, median

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const VIEW, STATE, C, NOISE = 6, 2, 0.95, 1.5
rotation(θ) = [cosd(θ) -sind(θ); sind(θ) cosd(θ)]
orthogonal(rng, n) = Matrix(qr(randn(rng, n, n)).Q)

# ── Gaussians and mixtures ───────────────────────────────────────────────────────────────────────
"log N(x; μ, S) for the columns of X."
function lognormal(X, μ, S)
    F = cholesky(Symmetric(S))
    return -vec(sum(abs2, F.L \ (X .- μ); dims = 1)) ./ 2 .- (logdet(F) + length(μ) * log(2π)) / 2
end
logsumexp(M) = (m = maximum(M; dims = 2); vec(m .+ log.(sum(exp.(M .- m); dims = 2))))

"A mixture of K Gaussians over the two states (u, v)."
struct Link
    w::Vector{Float64}
    μ::Vector{Vector{Float64}}
    S::Vector{Matrix{Float64}}
end

# ── the world ────────────────────────────────────────────────────────────────────────────────────
struct World
    A::Matrix{Float64}
    B::Matrix{Float64}
    link::Link                                                 # the law of (s, t)
end
function world(seed, θ)
    rng = Xoshiro(seed)
    Q = orthogonal(rng, STATE)
    M = (C .* Q, C .* Q * rotation(θ))
    return World(randn(rng, VIEW, STATE), randn(rng, VIEW, STATE), Link([0.5, 0.5], [zeros(4), zeros(4)], [[I(2) m'; m I(2)] for m in M]))
end
view_of(rng, A, s) = A * s .+ NOISE .* randn(rng, VIEW, size(s, 2))
function pairs_of(w, rng, N)
    z = reduce(hcat, [cholesky(Symmetric(w.link.S[rand(rng, 1:2)])).L * randn(rng, 4) for _ in 1:N])
    return (view_of(rng, w.A, z[1:2, :]), view_of(rng, w.B, z[3:4, :]))
end

# ── a frozen model ───────────────────────────────────────────────────────────────────────────────
struct Frozen
    μ::Vector{Float64}
    W::Matrix{Float64}
    noise::Float64                                             # variance
end
"Probabilistic PCA in closed form, with a random rotation of the states, which the data do not determine."
function train(rng, X)
    μ = vec(mean(X; dims = 2))
    e = eigen(Symmetric((X .- μ) * (X .- μ)' ./ size(X, 2)))
    top = VIEW-STATE+1:VIEW
    noise = mean(e.values[1:VIEW-STATE])
    return Frozen(μ, e.vectors[:, top] * Diagonal(sqrt.(e.values[top] .- noise)) * orthogonal(rng, STATE), noise)
end
"What a model shows: mean (one column for each view) and precision of the posterior under its training prior N(0, I)."
function posterior(m::Frozen, X)
    P = I + m.W'm.W ./ m.noise
    return (P \ (m.W' * (X .- m.μ)) ./ m.noise, P)
end
"The likelihood of the state: the posterior divided by the training prior. As mean and covariance."
function evidence(m::Frozen, X)
    mean, P = posterior(m, X)
    V = inv(Symmetric(P - I))
    return (V * P * mean, Matrix(V))
end
"The wrong evidence: the posterior itself."
uncorrected(m::Frozen, X) = ((mean, P) = posterior(m, X); (mean, inv(P)))
"Wrong in another way: the posterior mean is taken for the state."
as_state(m::Frozen, X) = (first(posterior(m, X)), Matrix(1e-6I(STATE)))

# ── the relation ─────────────────────────────────────────────────────────────────────────────────
"""
EM for a mixture of Gaussians over states that are seen with Gaussian errors: column n of Z is the state of pair n plus an
error of covariance V. Every component gets five pseudo pairs with covariance I. Of several
short starts the best by training likelihood goes on.
"""
function fit_link(rng, (a, Va), (b, Vb), K; steps = SMOKE ? 60 : 300, starts = K == 1 ? 1 : 6)
    Z, V = vcat(a, b), [Va zeros(2, 2); zeros(2, 2) Vb]
    d, N = size(Z)
    all_S = Matrix(Symmetric(Z * Z' ./ N))
    runs = map(1:starts) do _
        L = cholesky(Symmetric(all_S)).L
        # random covariances around that of the data, such that components with one mean can part
        S = [K == 1 ? all_S : (O = orthogonal(rng, d); Matrix(Symmetric(L * O * Diagonal(0.2 .+ 1.6 .* rand(rng, d)) * O' * L'))) for _ in 1:K]
        climb(Link(fill(1 / K, K), [zeros(d) for _ in 1:K], S), Z, V, 40)
    end
    return last(climb(last(argmax(first, runs)), Z, V, steps))
end
"EM steps from a given relation: the relation and its likelihood."
function climb(link, Z, V, steps)
    (d, N), K, value = size(Z), length(link.w), -Inf
    for step in 0:steps
        R = reduce(hcat, [log(link.w[k]) .+ lognormal(Z, link.μ[k], link.S[k] + V) for k in 1:K])
        total = logsumexp(R)
        value = mean(total)
        step == steps && break                                 # the likelihood of the relation that is returned
        R = exp.(R .- total)
        n = vec(sum(R; dims = 1))
        μ, S = similar(link.μ), similar(link.S)
        for k in 1:K
            G = link.S[k] / Symmetric(link.S[k] + V)       # posterior of the state of each pair
            E = link.μ[k] .+ G * (Z .- link.μ[k])
            μ[k] = E * R[:, k] ./ (n[k] + 5)
            D = E .- μ[k]
            S[k] = Symmetric((D .* R[:, k]') * D' .+ n[k] .* (link.S[k] - G * link.S[k]) .+ 5 .* (I(d) .+ μ[k] * μ[k]')) ./ (n[k] + 5)
        end
        link = Link((n .+ 1) ./ (N + K), μ, S)
    end
    return (value, link)
end

"""
The message from A to B and the prediction of the view y. For each component: how well it explains the evidence on u, and
the Gaussian of v given that evidence. The message is their mixture. log p(y | x) for each pair of columns.
"""
function predict(link::Link, (a, Va), B::Frozen, Y)
    u, v = 1:2, 3:4
    K = length(link.w)
    logw, logy = zeros(size(Y, 2), K), zeros(size(Y, 2), K)
    for k in 1:K
        μ, S = link.μ[k], link.S[k]
        T = S[u, u] + Va
        logw[:, k] = log(link.w[k]) .+ lognormal(a, μ[u], T)
        G = S[v, u] / Symmetric(T)
        means = μ[v] .+ G * (a .- μ[u])
        cov = B.W * (S[v, v] - G * S[u, v]) * B.W' + B.noise * I
        logy[:, k] = lognormal(Y .- B.μ .- B.W * means, zeros(VIEW), cov)
    end
    return logsumexp(logw .+ logy) .- logsumexp(logw)
end
"The true conditional and the true marginal of y, from the joint density of the two views."
function truth(w::World, X, Y)
    D = [w.A zeros(VIEW, 2); zeros(VIEW, 2) w.B]
    joint = logsumexp(reduce(hcat, [log(p) .+ lognormal(vcat(X, Y), zeros(2VIEW), D * S * D' + NOISE^2 * I) for (p, S) in zip(w.link.w, w.link.S)]))
    return (joint .- lognormal(X, zeros(VIEW), w.A * w.A' + NOISE^2 * I), lognormal(Y, zeros(VIEW), w.B * w.B' + NOISE^2 * I))
end
"The gain of the best Gaussian relation: -½ log det(I - R'R) with R the correlation of the whitened views."
function gaussian_limit(w::World)
    S = mean(w.link.S)
    white(M) = inv(cholesky(Symmetric(M * M' + NOISE^2 * I)).L)
    ρ = svdvals(white(w.A) * w.A * S[1:2, 3:4] * w.B' * white(w.B)')
    return -sum(log2, 1 .- ρ .^ 2) / 2
end

# ── experiments ──────────────────────────────────────────────────────────────────────────────────
struct Setting
    w::World
    A::Frozen
    B::Frozen
    X::Matrix{Float64}                                         # fresh pairs
    Y::Matrix{Float64}
    marginal::Vector{Float64}
    best::Float64
end
function setting(seed, θ)
    w, rng = world(seed, θ), Xoshiro(10_000 + seed)
    N = SMOKE ? 2000 : 20_000
    A = train(rng, view_of(rng, w.A, 0.5 .+ 1.5 .* randn(rng, STATE, N)))   # other entities, spread wider and off centre
    B = train(rng, view_of(rng, w.B, randn(rng, STATE, N)))
    X, Y = pairs_of(w, Xoshiro(20_000 + seed), SMOKE ? 2000 : 20_000)
    conditional, marginal = truth(w, X, Y)
    return Setting(w, A, B, X, Y, marginal, mean(conditional .- marginal) / log(2))
end
gain(s::Setting, link, from = evidence) = mean(predict(link, from(s.A, s.X), s.B, s.Y) .- s.marginal) / log(2)

function angles(seed, θ)
    s = setting(seed, θ)
    rng = Xoshiro(30_000 + seed)
    x, y = pairs_of(s.w, rng, SMOKE ? 1000 : 10_000)
    a, b = evidence(s.A, x), evidence(s.B, y)
    return [s.best, gaussian_limit(s.w), (gain(s, fit_link(rng, a, b, K)) for K in (1, 2, 4))...]
end
const WAYS = ("one Gaussian", "two Gaussians", "two, shuffled pairs", "two, without the correction", "two, means as states")
function budget(seed, θ, N)
    s = setting(seed, θ)
    rng = Xoshiro(40_000 + 100seed + N)
    x, y = pairs_of(s.w, rng, N)
    a, b = evidence(s.A, x), evidence(s.B, y)
    shuffled = (b[1][:, sortperm(rand(rng, N))], b[2])
    # `uncorrected`: the relation is fitted with the right evidence, and one that takes the posterior for it is used
    two = fit_link(rng, a, b, 2)
    states = fit_link(rng, as_state(s.A, x), as_state(s.B, y), 2)
    return [gain(s, fit_link(rng, a, b, 1)), gain(s, two), gain(s, fit_link(rng, a, shuffled, 2)), gain(s, two, uncorrected),
            gain(s, states, as_state), s.best]
end

function checks(seed)
    s = setting(seed, 90)
    rng = Xoshiro(50_000 + seed)
    x, y = pairs_of(s.w, rng, 1000)
    a, b = evidence(s.A, x), evidence(s.B, y)
    link = fit_link(rng, a, b, 2)
    # the messages against log p(x, y) - log p(x) of the views under the frozen decoders
    D, m = [s.A.W zeros(VIEW, 2); zeros(VIEW, 2) s.B.W], vcat(s.A.μ, s.B.μ)
    noise = Diagonal(vcat(fill(s.A.noise, VIEW), fill(s.B.noise, VIEW)))
    J = reduce(hcat, [log(link.w[k]) .+ lognormal(vcat(s.X, s.Y), m .+ D * link.μ[k], D * link.S[k] * D' + noise) for k in 1:2])
    M = reduce(hcat, [log(link.w[k]) .+ lognormal(s.X, s.A.μ .+ s.A.W * link.μ[k][1:2], s.A.W * link.S[k][1:2, 1:2] * s.A.W' + s.A.noise * I) for k in 1:2])
    messages = maximum(abs, predict(link, evidence(s.A, s.X), s.B, s.Y) .- (logsumexp(J) .- logsumexp(M)))
    # another rotation of the private space of B, and a new fit
    B2 = Frozen(s.B.μ, s.B.W * rotation(70), s.B.noise)
    one(B) = predict(fit_link(rng, a, evidence(B, y), 1), evidence(s.A, s.X), B, s.Y)
    rotated = maximum(abs, one(B2) .- one(s.B))
    @assert messages < 1e-8 && rotated < 1e-8
    # the closed form, by the true parameters: the Gaussian with the moments of the relation
    link1 = Link([1.0], [zeros(4)], [mean(s.w.link.S)])
    A0, B0 = Frozen(zeros(VIEW), s.w.A, NOISE^2), Frozen(zeros(VIEW), s.w.B, NOISE^2)
    d = predict(link1, evidence(A0, s.X), B0, s.Y) .- s.marginal
    off = (mean(d) / log(2) - gaussian_limit(s.w)) / (sqrt(mean(abs2, d .- mean(d)) / length(d)) / log(2))
    return (messages, rotated, off)
end

spread(v) = (sort(v)[max(1, round(Int, length(v) / 4))], sort(v)[min(end, 1 + round(Int, 3length(v) / 4))])
function main()
    BLAS.set_num_threads(1)
    seeds = 1:(SMOKE ? 2 : 12)
    θs = SMOKE ? (0, 180) : (0, 45, 90, 135, 180)
    println("1. gain in bits (y from x) with $(SMOKE ? 1000 : 10_000) pairs, medians over $(length(seeds)) worlds; for each fit the part of the best gain")
    println("     θ   best    one Gaussian at most   K = 1          K = 2          K = 4")
    jobs = [(s, θ) for θ in θs for s in seeds]
    found = fetch.([Threads.@spawn angles(s, θ) for (s, θ) in jobs])
    for θ in θs
        r = reduce(hcat, [f for (f, j) in zip(found, jobs) if j[2] == θ])
        part(k) = median(r[k, :] ./ r[1, :])
        @printf("   %3d°  %.3f   %.3f (%.2f)          %.3f (%.2f)   %.3f (%.2f)   %.3f (%.2f)\n", θ, median(r[1, :]), median(r[2, :]), part(2),
                median(r[3, :]), part(3), median(r[4, :]), part(4), median(r[5, :]), part(5))
    end
    println("2. gain by the number of pairs, median (quartiles)")
    Ns = SMOKE ? (100, 1000) : (30, 100, 300, 1000, 10_000)
    for θ in (0, 180)
        jobs = [(s, N) for N in Ns for s in seeds]
        found = fetch.([Threads.@spawn budget(s, θ, N) for (s, N) in jobs])
        @printf("   θ = %d°, best %.3f\n", θ, median(f[end] for f in found))
        for (k, name) in enumerate(WAYS)
            @printf("     %-28s", name)
            for N in Ns
                v = [f[k] for (f, j) in zip(found, jobs) if j[2] == N]
                @printf("  %6.3f (%6.3f to %6.3f)", median(v), spread(v)...)
            end
            println()
        end
    end
    c = fetch.([Threads.@spawn checks(s) for s in seeds])
    @printf("3. messages against the joint density of the views: log density off by at most %.1e\n", maximum(first, c))
    @printf("   B with a rotated private space, fitted again: at most %.1e\n", maximum(x -> x[2], c))
    @printf("   the closed form for one Gaussian against fresh pairs: %.1f to %.1f standard errors off\n", extrema(x -> x[3], c)...)
end
main()
