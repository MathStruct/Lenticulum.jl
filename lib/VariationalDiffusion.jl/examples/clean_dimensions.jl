# A clean energy in 2 to 32 dimensions, trained by NCE against a fitted mixture and sampled by importance weights on it.
# Recorded in `examples/clean_energy.md`, "More dimensions"; F53.
#
# Run: julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/clean_dimensions.jl
# Smoke: LENTICULUM_SMOKE=true.
#
# The law: u in the plane on the 90/10 circles with noise 0.05, m free coordinates h ~ N(0, I), and d - 2 - m coordinates
# vᵢ = sin(aᵢᵀ(u, h) + bᵢ) + noise 0.05. So the data lie near surfaces of dimension 1 + m in R^d. The density is known, and given evidence
# on u, or for m = 0 on any coordinates, the law of u is an integral over the plane.
# Queries: clamp u₁; soft evidence on u₁; for m = 0 clamp two of the v (which u?). The groups are the circle and the sign of u₂.
# Energy: the mixture's own energy plus a network, so that the network starts from the noise and learns the log ratio.
const SAMPLING_SETUP_ONLY = true
include(joinpath(@__DIR__, "clean_sampling.jl"))

const S₁ = 0.05
const COMPONENTS = SMOKE ? (4,) : (8, 32)
const DIMS = SMOKE ? ((3, 0), (5, 1)) : ((2, 0), (4, 0), (8, 0), (16, 0), (32, 0), (8, 2), (16, 4), (32, 8))      # (d, m)
struct Lifted
    A::Matrix{Float64}
    b::Vector{Float64}
end
Lifted(d, m) = (rng = Xoshiro(100m + d); Lifted(1.5 .* randn(rng, d - 2 - m, 2 + m), 2π .* rand(rng, d - 2 - m)))
lift(f::Lifted, U) = sin.(f.A * U .+ f.b)
function sample_lifted(rng, f, n)
    r = ifelse.(rand(rng, n) .< 0.9, 1.0, 2.0)
    θ = 2π .* rand(rng, n)
    U = vcat((r .* cos.(θ))', (r .* sin.(θ))') .+ S₁ .* randn(rng, 2, n)
    W = vcat(U, randn(rng, size(f.A, 2) - 2, n))
    return vcat(W, lift(f, W) .+ S₁ .* randn(rng, length(f.b), n))
end
const RING = reduce(hcat, [[r * cos(t), r * sin(t)] for r in (1, 2) for t in range(0, 2π; length = 401)[1:400]])
const RINGW = reduce(vcat, [fill(log(w / 400), 400) for w in (0.9, 0.1)])
ring_logp(U) = [(e = [RINGW[j] - ((u[1] - RING[1, j])^2 + (u[2] - RING[2, j])^2) / (2S₁^2) for j in 1:800]; m = maximum(e); m + log(sum(exp, e .- m)) - log(2π * S₁^2)) for u in eachcol(U)]
normal_logp(D, s) = -vec(sum(abs2, D; dims = 1)) ./ (2s^2) .- size(D, 1) * log(2π * s^2) / 2
function law_logp(f, X)
    c = size(f.A, 2)
    return ring_logp(X[1:2, :]) .+ normal_logp(X[3:c, :], 1.0) .+ normal_logp(X[(c + 1):end, :] .- lift(f, X[1:c, :]), S₁)
end
groups_of(U) = [(u[2] > 0 ? 1 : 2) + (hypot(u...) < 1.5 ? 0 : 2) for u in eachcol(U)]

# --- mixtures in d dimensions ---------------------------------------------------------------------------
function fit_mixture_d(rng, X, K; steps = SMOKE ? 2 : 200)
    d, n = size(X)
    # centres far apart, as k-means++ takes them
    centres = [rand(rng, 1:n)]
    D = vec(sum(abs2, X .- X[:, centres[1]]; dims = 1))
    while length(centres) < K
        push!(centres, pick(rng, D, 1)[1])
        D = min.(D, vec(sum(abs2, X .- X[:, last(centres)]; dims = 1)))
    end
    m = Mixture(fill(1 / K, K), X[:, centres], [0.1 * Matrix(1.0I, d, d) for _ in 1:K])
    for _ in 1:steps
        L = component_table(m, X)
        W = exp.(L .- logsum(L)')
        c = vec(sum(W; dims = 2)) .+ 1e-8
        μ = (X * W') ./ c'
        m = Mixture(c ./ sum(c), μ, [(Y = (X .- μ[:, k]) .* sqrt.(W[k, :])'; Matrix(Symmetric(Y * Y' ./ c[k] + 1e-4I))) for k in 1:K])
    end
    return m
end
function component_table(m::Mixture, X)
    L = zeros(length(m.w), size(X, 2))
    for k in eachindex(m.w)
        C = cholesky(Symmetric(m.Σ[k]))
        L[k, :] .= log(m.w[k]) - logdet(C) / 2 - size(X, 1) * log(2π) / 2 .- vec(sum(abs2, C.L \ (X .- m.μ[:, k]); dims = 1)) ./ 2
    end
    return L
end
mixture_logp(m, X) = logsum(component_table(m, X))
"Draws from the mixture, faster than one at a time."
function draw_many(rng, m::Mixture, n)
    k = pick(rng, m.w, n)[randperm(rng, n)]
    Z = randn(rng, size(m.μ, 1), n)
    for j in unique(k)
        s = findall(==(j), k)
        Z[:, s] .= m.μ[:, j] .+ cholesky(Symmetric(m.Σ[j])).L * Z[:, s]
    end
    return Z
end
"The mixture given N(c, diag(v)) on the coordinates s, with v = 0 for a clamp: a mixture of the other coordinates (clamp), or of all."
function condition(m::Mixture, s, c, v)
    d = size(m.μ, 1)
    o = iszero(v) ? setdiff(1:d, s) : collect(1:d)
    parts = map(eachindex(m.w)) do k
        C = cholesky(Symmetric(m.Σ[k][s, s] + v * I))
        G = m.Σ[k][o, s] / C
        r = c .- m.μ[s, k]
        (log(m.w[k]) - logdet(C) / 2 - dot(r, C \ r) / 2, m.μ[o, k] .+ G * r, Matrix(Symmetric(m.Σ[k][o, o] - G * m.Σ[k][s, o])))
    end
    l = first.(parts)
    w = exp.(l .- maximum(l))
    return Mixture(w ./ sum(w), reduce(hcat, getindex.(parts, 2)), getindex.(parts, 3)), o
end

# A second sampler, for the cases where few draws are effective: chains go from the mixture given the evidence to the energy (`tempering`).
"The log density of a mixture as a function that Zygote can differentiate."
function smooth_logp(m::Mixture)
    A = [inv(cholesky(Symmetric(C)).L) for C in m.Σ]
    a = [log(m.w[k]) + logdet(LowerTriangular(A[k])) - size(m.μ, 1) * log(2π) / 2 for k in eachindex(A)]
    return X -> logsum(reduce(vcat, [a[k] .- sum(abs2, A[k] * (X .- m.μ[:, k]); dims = 1) ./ 2 for k in eachindex(A)]))
end
function bridge(rng, cond::Mixture, ratio, n)
    logr = smooth_logp(cond)
    return tempering(rng, X -> logr(X) .+ ratio(X), size(cond.μ, 1), n; X = draw_many(rng, cond, n), logr)
end
"The bridge between two mixtures: the shares, the spread and the normalisation are known."
function check_bridge()
    a = Mixture([0.8, 0.2], [-1.0 1.0; 0.0 0.0; 0.0 0.0], [Matrix(0.09I, 3, 3) for _ in 1:2])
    b = Mixture([0.3, 0.7], [-1.1 1.1; 0.2 -0.2; 0.1 0.0], [Matrix(0.0025I, 3, 3) for _ in 1:2])
    la, lb = smooth_logp(a), smooth_logp(b)
    Y = draw_many(Xoshiro(2), b, 50)
    @assert lb(Y) ≈ mixture_logp(b, Y)
    X, z, _ = bridge(Xoshiro(1), a, X -> lb(X) .- la(X), 4000)
    right = X[1, :] .> 0
    @assert abs(z) < 0.15 && abs(mean(right) - 0.7) < 0.05 && abs(std(X[2, right]) / 0.05 - 1) < 0.1
end

# --- the energy: log p(x) = log q(x) + net(x), trained to tell data from draws of q -----------------------------
function train_ratio(rng, f, q; steps = SMOKE ? 2 : 8000, B = SMOKE ? 4 : 256, ν = 4, width = 128)
    d = size(q.μ, 1)
    net = Chain(Dense(d => width, swish), Dense(width => width, swish), Dense(width => 1))
    ps, st = Lux.setup(rng, net)
    opt = Optimisers.setup(Optimisers.Adam(2.0f-3), ps)
    softplus(x) = max(x, 0) + log1p(exp(-abs(x)))
    for k in 1:steps
        k == 1 + steps * 2 ÷ 3 && Optimisers.adjust!(opt, 2.0f-4)
        Z = Float32.(hcat(sample_lifted(rng, f, B), draw_many(rng, q, ν * B)))
        g = Zygote.gradient(ps) do p
            l = vec(first(net(Z, p, st))) .- log(Float32(ν))
            (sum(softplus.(.-l[1:B])) + sum(softplus.(l[(B + 1):end]))) / B
        end[1]
        opt, ps = Optimisers.update!(opt, ps, g)
    end
    p64 = f64(ps)
    return X -> vec(first(net(X, p64, st)))
end

"Shares of the four groups for the law with m = 0 (or evidence on u alone) given evidence on the coordinates s, by a grid over u; the v are integrated in closed form."
function law_shares(f, s, c, v)
    g = range(-2.5, 2.5; length = SMOKE ? 60 : 401)
    U = reduce(hcat, [[x, y] for x in g for y in g])
    l = ring_logp(U)
    for (i, a) in zip(s, c)
        i <= 2 && iszero(v) && error("clamps of u go through the other grid")
        l = l .+ (i <= 2 ? .-(U[i, :] .- a) .^ 2 ./ (2v) : .-(lift(f, U)[i - 2, :] .- a) .^ 2 ./ (2 * (S₁^2 + v)))
    end
    return count_shares(groups_of(U), exp.(l .- maximum(l)), 4)
end
function law_shares_u1(a)
    U = reduce(hcat, [[a, y] for y in range(-2.5, 2.5; length = 4001)])
    l = ring_logp(U)
    return count_shares(groups_of(U), exp.(l .- maximum(l)), 4)
end

function dimension_rows((d, m), K, seed; chains = SMOKE ? 20 : 1000)
    rng, f = Xoshiro(1000seed + 10d + K + 100_000m), Lifted(d, m)
    n = SMOKE ? 200 : 20_000
    X, held = sample_lifted(rng, f, n), sample_lifted(Xoshiro(7), f, n ÷ 2)
    clock = @elapsed begin
        q = fit_mixture_d(rng, X, K)
        ratio = train_ratio(rng, f, q)
    end
    Q = draw_many(rng, q, n)
    lr = ratio(Q)
    logz = maximum(lr) + log(mean(exp, lr .- maximum(lr)))
    best, own, mix = mean(law_logp(f, held)), mean(mixture_logp(q, held) .+ ratio(held)), mean(mixture_logp(q, held))
    queries = Any[("u₁ = $a", [1], [a], 0.0, law_shares_u1(a)) for a in (0.0, 0.6, 1.5)]
    push!(queries, ("u₁ ~ N(0.5, 0.3²)", [1], [0.5], 0.09, law_shares(f, [1], [0.5], 0.09)))
    if d >= 4 && m == 0
        # two of the v at the values of a point of the outer circle, and of the inner one
        for u in ([1.2, 1.6], [0.8, -0.6])
            c = lift(f, u[:, :])[1:2]
            push!(queries, ("v₁, v₂ of the point $u", [3, 4], c, 0.0, law_shares(f, [3, 4], c, 0.0)))
        end
    end
    N = SMOKE ? 200 : 10_000
    rows = map(queries) do (name, s, c, v, p)
        cond, o = condition(q, s, c, v)
        Y = draw_many(rng, cond, N)
        Z = zeros(d, N)
        Z[s, :] .= c
        Z[o, :] .= Y
        l = ratio(Z)
        g = groups_of(Z[1:2, :])
        w = exp.(l .- maximum(l))
        # the energy's own shares, without the noise of few effective draws: three runs of the bridge
        runs = Vector{Float64}[]
        if m > 0 && K == maximum(COMPONENTS)
            E, c0 = Matrix(1.0I, d, d)[:, o], zeros(d)
            iszero(v) && (c0[s] .= c)
            runs = [count_shares(groups_of((E * bridge(Xoshiro(100r + seed), cond, X -> ratio(E * X .+ c0), chains)[1] .+ c0)[1:2, :]), ones(chains), 4) for r in 1:3]
        end
        (; name, p, runs, shares = count_shares(g, w, 4), mixture = count_shares(g, ones(N), 4), ess = ess(l) / N)
    end
    return (; d, m, K, seed, clock, best, own, logz, mix, ess = ess(lr) / n, rows)
end

function dimension_report(; dims = DIMS, Ks = COMPONENTS, seeds = SEEDS)
    BLAS.set_num_threads(1)
    check_bridge()
    jobs = [(c, K, s) for c in dims for K in Ks for s in seeds]
    res = fetch.([Threads.@spawn dimension_rows(j...) for j in jobs])
    println("d, free directions m, components, seed: log-likelihood below the law's, of the mixture and of the energy | log Z | effective part of draws from the mixture | per query: TV of the energy (mixture alone), effective part")
    for r in res
        @printf("%2d, %d, %2d, %d: %.3f, %.3f | %.3f | %.3f | %s | %.0f s\n", r.d, r.m, r.K, r.seed, r.best - r.mix, r.best - (r.own - r.logz), r.logz, r.ess,
                join([@sprintf("%.3f (%.3f) %.3f", tv(q.shares, q.p), tv(q.mixture, q.p), q.ess) for q in r.rows], ", "), r.clock)
    end
    println("TV of the energy by the bridge, three runs per query, and between the mean of the runs and the law")
    for r in res
        isempty(first(r.rows).runs) || println("  d = $(r.d), m = $(r.m), seed $(r.seed): ", join([@sprintf("%.3f %.3f %.3f (%.3f)", (tv(x, q.p) for x in q.runs)..., tv(mean(q.runs), q.p)) for q in r.rows], ", "))
    end
    println("means over the queries (all but u₁ = 1.5, which has little data, and that one) and both seeds: energy, mixture alone, smallest effective part")
    for c in dims, K in Ks
        rs = [r for r in res if (r.d, r.m) == c && r.K == K]
        easy, hard = [q for r in rs for q in r.rows if q.name != "u₁ = 1.5"], [q for r in rs for q in r.rows if q.name == "u₁ = 1.5"]
        a(f, qs) = mean(q -> tv(f(q), q.p), qs)
        @printf("  d = %2d, m = %d, K = %2d: below the law %.3f (mixture %.3f); %.3f, %.3f, %.3f | u₁ = 1.5: %.3f, %.3f, %.3f\n", c..., K, mean(r -> r.best - r.own + r.logz, rs), mean(r -> r.best - r.mix, rs),
                a(q -> q.shares, easy), a(q -> q.mixture, easy), minimum(q -> q.ess, easy), a(q -> q.shares, hard), a(q -> q.mixture, hard), minimum(q -> q.ess, hard))
    end
    println("queries: ", join([q.name * " " * string(round.(q.p; digits = 3)) for q in res[argmax([length(r.rows) for r in res])].rows], "; "))
end
@isdefined(DIMENSIONS_SETUP_ONLY) || dimension_report()
