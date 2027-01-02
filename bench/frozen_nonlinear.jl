# F64: two nonlinear models, trained apart with encoders of their own and then frozen, exchange beliefs through a bridge that
# is fitted on few pairs. Does evidence pass from one to the other, in both directions, without training either again?
#
# THE WORLD. An entity has states s, t ∈ ℝ². s is standard normal and t = c R(ω|s|) s + √(1-c²) e: a swirl, which keeps t
# standard normal, so that neither view alone shows it. View x ∈ ℝ⁶ is a random smooth nonlinear function of s plus noise, view
# y one of t. Every conditional is an integral over ℝ⁴ that a grid gives to many digits.
#
# THE MODELS. Model A sees views x of other entities only, model B views y of others again. Each has a private code in ℝ² with
# prior N(0, I), a decoder network (fitted by maximum likelihood, the code summed over a grid of nodes) and an encoder network that gives a
# Gaussian factor for the code from the whole view or from half of it. An encoder shows its posterior; divided by the prior of its
# model it is the evidence. The entities of A may come from another population than the pairs (the shift of the prior).
#
# THE BRIDGE. A mixture of K Gaussians over both codes, fitted by EM on N pairs, K chosen on a quarter of them.
#
# THE QUESTIONS, in both directions, in log loss on fresh pairs, which up to the sampling error is the Kullback-Leibler
# divergence from the exact answer: y from x; the second half of y from x and the first half (held-out evidence).
# THE CRITERIA were written before the runs: "Exchanging Beliefs Between Frozen Models" §8.
#
#   julia -t 4 --project=bench bench/frozen_nonlinear.jl
# The gains of the single worlds go to `$OUT/runs.csv` if OUT is set; those of the note are in `bench/data/frozen_nonlinear/`.
# LENTICULUM_SMOKE=true: smaller. SEEDS=101:102: other worlds; the sizes below were chosen on worlds 1, 101 and 102.
using LinearAlgebra: BLAS, I, Symmetric, inv, logdet
using LenticulumCore: CategoricalBelief
using Mycelium
using Printf: @printf, @sprintf
using Random: Xoshiro
using Statistics: mean, median

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const SEEDS = haskey(ENV, "SEEDS") ? (:)(parse.(Int, split(ENV["SEEDS"], ":"))...) : (SMOKE ? (1:1) : (11:18))
const VIEW = 6
const HALVES = (1:3, 4:6)
const ALL = 1:VIEW
const CORR, SWIRL, NOISE = 0.95, 60.0, 0.6                     # c, ω in degrees per unit of |s|, noise of the views
const TEST = SMOKE ? 500 : 4000
const KS = SMOKE ? (1, 4) : (1, 2, 4, 8)
# mean and spread of s for the entities of A; the pairs have (0, 1)
const SHIFTS = (none = (0.0, 1.0), wide = (1.0, 1.5), narrow = (0.0, 0.6))

logsumexp(M) = (m = maximum(M; dims = 2); vec(m .+ log.(sum(exp.(M .- m); dims = 2))))
normal(p) = p ./ sum(p)
"Posteriors from unnormalised logarithms, views × nodes, and the logarithm of what was divided by."
function softmax(L)
    m = maximum(L; dims = 2)
    E = exp.(L .- m)
    z = sum(E; dims = 2)
    E ./= z
    return (E, vec(m .+ log.(z)))
end
rotation(θ) = [cosd(θ) -sind(θ); sind(θ) cosd(θ)]
"Nodes of a square grid, 2 × n², and the standard normal on them, normalised."
function nodes(n, reach)
    g = range(-reach, reach, n)
    Z = reduce(hcat, [[a, b] for b in g for a in g])
    return (Z, normal(exp.(-vec(sum(abs2, Z; dims = 1)) ./ 2)))
end
const Z, PRIOR = nodes(SMOKE ? 13 : 15, 3.2)                   # the codes of both models
const LOGPRIOR = log.(PRIOR)

# ── networks with one hidden layer, by hand ──────────────────────────────────────────────────────
struct Net
    p::Vector{Matrix{Float64}}                                 # weights, bias, weights, bias
end
Net(rng, n, h, m; scale = 0.1) = Net([randn(rng, h, n) ./ sqrt(n), randn(rng, h, 1), scale .* randn(rng, m, h), zeros(m, 1)])
hidden(f::Net, X) = tanh.(f.p[1] * X .+ f.p[2])
(f::Net)(X) = f.p[3] * hidden(f, X) .+ f.p[4]
"The gradient for the parameters, from that for the outputs."
function pullback(f::Net, X, H, D)
    E = (f.p[3]' * D) .* (1 .- H .^ 2)
    return [E * X', sum(E; dims = 2), D * H', sum(D; dims = 2)]
end
mutable struct Adam
    m::Vector{Matrix{Float64}}
    v::Vector{Matrix{Float64}}
    t::Int
end
Adam(f::Net) = Adam(zero.(f.p), zero.(f.p), 0)
function step!(f::Net, o::Adam, g, rate)
    o.t += 1
    for k in eachindex(f.p)
        @. o.m[k] = 0.9 * o.m[k] + 0.1 * g[k]
        @. o.v[k] = 0.999 * o.v[k] + 0.001 * g[k]^2
        @. f.p[k] -= rate * (o.m[k] / (1 - 0.9^o.t)) / (sqrt(o.v[k] / (1 - 0.999^o.t)) + 1e-8)
    end
    return f
end

# ── the world and its exact answers ──────────────────────────────────────────────────────────────
struct World
    a::Net                                                     # mean of x given s
    b::Net
end
function world(seed)
    rng = Xoshiro(seed)
    # eight tanh units with slopes near one: bent, and seldom folded
    view() = Net([1.0 .* randn(rng, 8, 2), randn(rng, 8, 1), 0.7 .* randn(rng, VIEW, 8), zeros(VIEW, 1)])
    return World(view(), view())
end
function swirl(S)
    r = vec(sqrt.(sum(abs2, S; dims = 1)))
    c, s = cosd.(SWIRL .* r), sind.(SWIRL .* r)
    return CORR .* vcat((c .* S[1, :] .- s .* S[2, :])', (s .* S[1, :] .+ c .* S[2, :])')
end
noisy(rng, M) = M .+ NOISE .* randn(rng, size(M)...)
view_x(w, rng, N, (centre, spread)) = noisy(rng, w.a(centre / sqrt(2) .+ spread .* randn(rng, 2, N)))
view_y(w, rng, N) = noisy(rng, w.b(randn(rng, 2, N)))           # t is standard normal
function pairs_of(w, rng, N)
    S = randn(rng, 2, N)
    return (noisy(rng, w.a(S)), noisy(rng, w.b(swirl(S) .+ sqrt(1 - CORR^2) .* randn(rng, 2, N))))
end
"log N(x; column k of M, v I) over the coordinates `dims`: views × columns of M."
function gaussians(X, M, v, dims)
    x, m = X[dims, :], M[dims, :]
    D = vec(sum(abs2, x; dims = 1)) .+ sum(abs2, m; dims = 1) .- 2 .* (x' * m)
    return -D ./ 2v .- length(dims) * log(2π * v) / 2
end
"Exact log densities for pairs of views, by a grid over (s, t): the four conditionals, and the marginals they are compared with."
function truth(w, X, Y; n = SMOKE ? 41 : 61, reach = SMOKE ? 4.2 : 5.0)
    G, p = nodes(n, reach)
    J = exp.(gaussians(swirl(G), G, 1 - CORR^2, 1:2))          # s × t
    J .= p .* J ./ sum(J; dims = 2)
    lx, lx1 = exp.(gaussians(X, w.a(G), NOISE^2, ALL)), exp.(gaussians(X, w.a(G), NOISE^2, HALVES[1]))
    ly, ly1 = exp.(gaussians(Y, w.b(G), NOISE^2, ALL)), exp.(gaussians(Y, w.b(G), NOISE^2, HALVES[1]))
    q = vec(sum(J; dims = 1))
    along(M, N) = log.(vec(sum(M .* N; dims = 2)))
    mx, mx1 = lx * J, lx1 * J
    xy, xy1, x1y = along(mx, ly), along(mx, ly1), along(mx1, ly)
    x, x1, y, y1 = log.(lx * p), log.(lx1 * p), log.(ly * q), log.(ly1 * q)
    return (exact = (xy .- x, xy .- y, xy .- xy1, xy .- x1y), alone = (y, x, y .- y1, x .- x1))
end
const QUERIES = ("y from x", "x from y", "y₂ from x, y₁", "x₂ from y, x₁")

# ── a model ──────────────────────────────────────────────────────────────────────────────────────
struct Model
    decoder::Net
    noise::Float64                                             # variance
    encoder::Net
    turn::Matrix{Float64}                                      # the code shown is turn * (the code it was trained with)
end
means(m::Model) = m.decoder(m.turn' * Z)
"log p(view | code) over the coordinates `dims`: views × nodes."
decode(m::Model, X, dims = ALL) = gaussians(X, means(m), m.noise, dims)
"Gradient of the mean log loss of the views for the means at the nodes, and the residual variance, from the posteriors R."
function residuals(R, X, M, v)
    n = vec(sum(R; dims = 1))
    D = (M .* n' .- X * R) ./ (v * size(X, 2))
    var = (sum(abs2, X) - 2 * sum((X * R) .* M) + sum(n' .* M .^ 2)) / length(X)
    return (D, var)
end
"Maximum likelihood for the decoder, with the code summed over the nodes. Of three short starts the best goes on."
function train_decoder(rng, X; steps = SMOKE ? 300 : 2000, batch = 500)
    N = size(X, 2)
    function climb(f, o, v, todo, decay)
        for k in 1:todo
            x = N <= batch ? X : X[:, rand(rng, 1:N, batch)]
            H = hidden(f, Z)
            M = f.p[3] * H .+ f.p[4]
            L = gaussians(x, M, v, ALL) .+ LOGPRIOR'
            D, var = residuals(first(softmax(L)), x, M, v)
            step!(f, o, pullback(f, Z, H, D), 0.01 * (decay ? 0.02^(k / todo) : 1))
            v = 0.95v + 0.05 * max(var, 1e-3)
        end
        return (f, o, v)
    end
    runs = map(1:3) do _
        f = Net(rng, 2, 32, VIEW)
        r = climb(f, Adam(f), 1.0, steps ÷ 6, false)
        (mean(logsumexp(gaussians(X[:, 1:min(N, 2000)], r[1](Z), r[3], ALL) .+ LOGPRIOR')), r)
    end
    f, _, v = climb(last(argmax(first, runs))..., steps, true)
    return (f, v)
end

# The encoder gives (η, lower triangle of a Cholesky factor of Λ); its evidence is exp(η'u - u'Λu/2), which is linear in:
const FEATURES = vcat(Z, -Z[1:1, :] .^ 2 ./ 2, -Z[1:1, :] .* Z[2:2, :], -Z[2:2, :] .^ 2 ./ 2)
shown(X, seen) = vcat((seen[1] .* X[HALVES[1], :]), (seen[2] .* X[HALVES[2], :]), fill(Float64(seen[1]), 1, size(X, 2)), fill(Float64(seen[2]), 1, size(X, 2)))
natural(P) = (@views vcat(P[1:2, :], P[3:3, :] .^ 2, P[3:3, :] .* P[4:4, :], P[4:4, :] .^ 2 .+ P[5:5, :] .^ 2))
function natural_pullback(P, D)
    a, b, c = P[3:3, :], P[4:4, :], P[5:5, :]
    return vcat(D[1:2, :], 2 .* a .* D[3:3, :] .+ b .* D[4:4, :], a .* D[4:4, :] .+ 2 .* b .* D[5:5, :], 2 .* c .* D[5:5, :])
end
"Loss and gradient of the encoder on views x drawn from nodes k: the cross-entropy of its posterior."
function encoder_loss(f, x, k)
    H = hidden(f, x)
    P = f.p[3] * H .+ f.p[4]
    L = natural(P)' * FEATURES .+ LOGPRIOR'
    R, z = softmax(L)
    D = (FEATURES * R' .- FEATURES[:, k]) ./ length(k)
    return (mean(z .- [L[n, k[n]] for n in eachindex(k)]), pullback(f, x, H, natural_pullback(P, D)))
end
"The encoder learns from views that its own decoder makes up, with both halves shown or one. It sees no data and no pairs."
function train_encoder(rng, decoder, v; steps = SMOKE ? 500 : 6000, batch = 256)
    f = Net(rng, VIEW + 2, 64, 5)
    o, M, c = Adam(f), decoder(Z), cumsum(PRIOR)
    for s in 1:steps
        k = [min(searchsortedfirst(c, rand(rng)), length(c)) for _ in 1:batch]
        x = shown(M[:, k] .+ sqrt(v) .* randn(rng, VIEW, batch), ((true, true), (true, false), (false, true))[mod1(s, 3)])
        step!(f, o, last(encoder_loss(f, x, k)), 0.01 * 0.02^(s / steps))
    end
    return f
end
function train(rng, X)
    decoder, v = train_decoder(rng, X)
    return Model(decoder, v, train_encoder(rng, decoder, v), [1.0 0; 0 1])
end
turned(m::Model, θ) = Model(m.decoder, m.noise, m.encoder, rotation(θ) * m.turn)

"What the encoder shows: its posterior under the prior of its model, in logarithms, views × nodes."
function posterior(m::Model, X, seen = (true, true))
    P = natural(m.encoder(shown(X, seen)))
    T = m.turn
    # the same Gaussian factor in the turned code
    Q = similar(P)
    Q[1:2, :] = T * P[1:2, :]
    for n in axes(P, 2)
        Λ = T * [P[3, n] P[4, n]; P[4, n] P[5, n]] * T'
        Q[3, n], Q[4, n], Q[5, n] = Λ[1, 1], Λ[1, 2], Λ[2, 2]
    end
    L = Q' * FEATURES .+ LOGPRIOR'
    return L .- logsumexp(L)
end
"The three ways to use a posterior: divided by the prior of the model; as it is; divided by the prior that the bridge has."
divided(L, bridge) = L .- LOGPRIOR'
undivided(L, bridge) = L
by_bridge(L, bridge) = L .- log.(bridge)'
"Without the encoder: the exact posterior under the decoder and the prior of the model."
function exact_posterior(m, X, seen = (true, true))
    L = decode(m, X, reduce(vcat, [collect(h) for (h, s) in zip(HALVES, seen) if s])) .+ LOGPRIOR'
    return L .- logsumexp(L)
end

# ── the bridge ───────────────────────────────────────────────────────────────────────────────────
struct Bridge
    w::Vector{Float64}
    μ::Vector{Vector{Float64}}
    S::Vector{Matrix{Float64}}
end
"The components on the pairs of nodes, and their sum, normalised: p(u, v)."
function components(b::Bridge)
    parts = map(b.w, b.μ, b.S) do w, μ, S
        P = inv(Symmetric(S))
        u, v = Z .- μ[1:2], Z .- μ[3:4]
        qu = vec(sum(u .* (P[1:2, 1:2] * u); dims = 1)); qv = vec(sum(v .* (P[3:4, 3:4] * v); dims = 1))
        E = u' * P[1:2, 3:4] * v
        c = log(w) - logdet(Symmetric(S)) / 2
        E .= exp.(c .- (qu .+ qv') ./ 2 .- E)
    end
    total = copy(parts[1])
    foreach(E -> total .+= E, parts[2:end])
    return (parts, total)
end
table(b::Bridge) = normal(last(components(b)))
peak(L) = exp.(L .- maximum(L; dims = 2))                      # the scale of an evidence does not matter
"Expected counts of the pairs of nodes, and the mean log likelihood up to a constant."
function expected(T, a, b)
    aT = a * T
    z = vec(sum(aT .* b; dims = 2))
    return (T .* (a' * (b ./ z)), mean(log, z), aT, z)
end
const PSEUDO = 3.0                                             # pairs of pseudo counts for each component, with covariance I
function update(b::Bridge, a, bb)
    parts, total = components(b)
    C = first(expected(normal(total), a, bb))
    N, K = sum(C), length(b.w)
    share = C ./ max.(total, 1e-300)
    R = similar(C)
    w, μ, S = zeros(K), similar(b.μ), similar(b.S)
    for k in 1:K
        R .= share .* parts[k]
        r, c = vec(sum(R; dims = 2)), vec(sum(R; dims = 1))
        n = sum(r)
        m = vcat(Z * r, Z * c)
        cross = (Z * R) * Z'
        M2 = [(Z .* r')*Z' cross; cross' (Z .* c')*Z']
        w[k] = (n + 1) / (N + K)
        μ[k] = m ./ (n + PSEUDO)
        S[k] = Matrix(Symmetric((M2 + PSEUDO * I) ./ (n + PSEUDO) .- μ[k] * μ[k]'))
    end
    return Bridge(w, μ, S)
end
function climb(b::Bridge, a, bb, steps)
    for _ in 1:steps
        b = update(b, a, bb)
    end
    return (expected(table(b), a, bb)[2], b)
end
"EM for K components, from the logarithms of the evidence on both sides. Of three short starts the best goes on."
function fit_bridge(rng, la, lb, K; steps = SMOKE ? 20 : 80)
    a, b = peak(la), peak(lb)
    N = size(a, 1)
    centre(w) = Z * normal(w .* PRIOR)
    E = reduce(hcat, [vcat(centre(a[n, :]), centre(b[n, :])) for n in rand(rng, 1:N, min(N, 500))])
    S0 = Matrix(Symmetric(E * E' ./ size(E, 2) + 0.1I))
    runs = map(1:(K == 1 ? 1 : 3)) do _
        climb(Bridge(fill(1 / K, K), [K == 1 ? zeros(4) : E[:, rand(rng, axes(E, 2))] for _ in 1:K], fill(K == 1 ? S0 : S0 ./ 2, K)), a, b, steps ÷ 4)
    end
    return last(climb(last(argmax(first, runs)), a, b, steps))
end
"K is chosen on a quarter of the pairs, then all pairs are used."
function fit_checked(rng, la, lb)
    q = max(1, size(la, 1) ÷ 4)
    inner, outer = q+1:size(la, 1), 1:q
    value(K) = expected(table(fit_bridge(rng, la[inner, :], lb[inner, :], K)), peak(la[outer, :]), peak(lb[outer, :]))[2]
    K = KS[argmax([value(K) for K in KS])]
    return fit_bridge(rng, la, lb, K)
end

# ── the answers of a composition ─────────────────────────────────────────────────────────────────
"What the sender shows from its view and the recipient from the first half of its own, and the decoder of the recipient."
struct Side
    full::Matrix{Float64}                                      # logarithm of what it shows from the whole view
    half::Matrix{Float64}                                      # … from the first half
    view::Matrix{Float64}                                      # p(view | code), up to a factor for each view …
    rest::Matrix{Float64}                                      # p(second half | code), likewise
    scale::NTuple{2,Vector{Float64}}                           # … and the logarithms of these factors
end
function side(m::Model, X; inference = posterior)
    v, r = decode(m, X), decode(m, X, HALVES[2])
    return Side(inference(m, X), inference(m, X, (true, false)), peak(v), peak(r), (vec(maximum(v; dims = 2)), vec(maximum(r; dims = 2))))
end
expect(belief, lik, scale) = log.(vec(sum(belief .* lik; dims = 2)) ./ vec(sum(belief; dims = 2))) .+ scale
"""
Log densities of the four answers. `use` turns what a model shows into what the bridge is multiplied with. The belief of the
recipient is the message of the sender, which brings the prior of the bridge, times the evidence of the first half.
"""
function answers(a::Side, b::Side, T, use)
    π, ρ = vec(sum(T; dims = 2)), vec(sum(T; dims = 1))
    tov, tou = peak(use(a.full, π)) * T, peak(use(b.full, ρ)) * T'
    return (expect(tov, b.view, b.scale[1]), expect(tou, a.view, a.scale[1]),
            expect(tov .* peak(use(b.half, ρ)), b.rest, b.scale[2]), expect(tou .* peak(use(a.half, π)), a.rest, a.scale[2]))
end
"The other answers to the third and fourth question: the recipient alone under its own prior, and the sender's message alone."
function single(a::Side, b::Side, T)
    tov, tou = peak(divided(a.full, 0)) * T, peak(divided(b.full, 0)) * T'
    return ((expect(peak(b.half), b.rest, b.scale[2]), expect(peak(a.half), a.rest, a.scale[2])), (expect(tov, b.rest, b.scale[2]), expect(tou, a.rest, a.scale[2])))
end

# ── training everything together ─────────────────────────────────────────────────────────────────
copy_net(f::Net) = Net(copy.(f.p))
"""
Joint retraining: from the two models and the bridge, maximum likelihood of the pairs for both decoders and the bridge together,
with the codes summed over the nodes. The number of steps is chosen on a quarter of the pairs, in a run that starts from a bridge
fitted without that quarter: otherwise it has been seen, and no step looks better than it.
"""
function retrain(A::Model, B::Model, bridge::Bridge, X, Y; steps = SMOKE ? 20 : 300, rate = 0.003)
    function run(bridge, x, y, todo, watch)
        nets, v, o, b = (copy_net(A.decoder), copy_net(B.decoder)), [A.noise, B.noise], (Adam(A.decoder), Adam(B.decoder)), bridge
        N = size(x, 2)
        losses = Float64[]
        loss(x, y) = (la = gaussians(x, nets[1](Z), v[1], ALL); lb = gaussians(y, nets[2](Z), v[2], ALL);
                      -expected(table(b), peak(la), peak(lb))[2] - mean(maximum(la; dims = 2)) - mean(maximum(lb; dims = 2)))
        watch === nothing || push!(losses, loss(watch...))
        for k in 1:todo
            T = table(b)
            H = map(n -> hidden(n, Z), nets)
            M = map((n, h) -> n.p[3] * h .+ n.p[4], nets, H)
            la, lb = peak(gaussians(x, M[1], v[1], ALL)), peak(gaussians(y, M[2], v[2], ALL))
            aT = la * T
            z = vec(sum(aT .* lb; dims = 2))
            R = (la .* (lb * T') ./ z, aT .* lb ./ z)
            k % 5 == 0 && (b = update(b, la, lb))
            for (s, data) in enumerate((x, y))
                D, var = residuals(R[s], data, M[s], v[s])
                step!(nets[s], o[s], pullback(nets[s], Z, H[s], D), rate)
                v[s] = 0.9v[s] + 0.1 * max(var, 1e-3)
            end
            watch !== nothing && k % 10 == 0 && push!(losses, loss(watch...))
        end
        return (Model(nets[1], v[1], A.encoder, A.turn), Model(nets[2], v[2], B.encoder, B.turn), b, losses)
    end
    q = max(1, size(X, 2) ÷ 4)
    x, y = X[:, q+1:end], Y[:, q+1:end]
    unseen = fit_bridge(Xoshiro(size(X, 2)), divided(exact_posterior(A, x), 0), divided(exact_posterior(B, y), 0), length(bridge.w))
    losses = run(unseen, x, y, steps, (X[:, 1:q], Y[:, 1:q]))[4]
    chosen = 10 * (argmin(losses) - 1)
    return (run(bridge, X, Y, chosen, nothing)[1:3]..., chosen)
end

# ── the experiments ──────────────────────────────────────────────────────────────────────────────
struct Setting
    w::World
    A::Model
    B::Model
    X::Matrix{Float64}                                         # fresh pairs
    Y::Matrix{Float64}
    alone::NTuple{4,Vector{Float64}}                           # the exact answers that ignore the other view
    best::Vector{Float64}
end
"How far an encoder is from the exact posterior of its own model on views of the pairs: mean divergence in bits, whole view and half."
encoder_error(m, X) = [(E = exact_posterior(m, X, seen); mean(sum(exp.(E) .* (E .- posterior(m, X, seen)); dims = 2)) / log(2)) for seen in ((true, true), (true, false))]
const LAB = SMOKE ? 2000 : 10_000                              # unpaired views for each model
"The world, fresh pairs and the exact answers: the same for every population of A."
function test_set(seed)
    w = world(seed)
    X, Y = pairs_of(w, Xoshiro(50_000 + seed), TEST)
    return (w, X, Y, truth(w, X, Y))
end
function setting((w, X, Y, t), seed, shift)
    A = train(Xoshiro(10_000 + seed), view_x(w, Xoshiro(20_000 + seed), LAB, SHIFTS[shift]))
    B = train(Xoshiro(30_000 + seed), view_y(w, Xoshiro(40_000 + seed), LAB))
    return Setting(w, A, B, X, Y, t.alone, [mean(e .- a) / log(2) for (e, a) in zip(t.exact, t.alone)])
end
"Gain in bits over the exact answer that ignores the other view; `of` are the questions that were answered."
gains(s::Setting, answer, of = 1:4) = [mean(l .- s.alone[q]) / log(2) for (q, l) in zip(of, answer)]
pairs_for(s::Setting, seed, N) = pairs_of(s.w, Xoshiro(60_000 + 7919seed + N), N)

"Fits the bridge on N pairs and answers in all the ways. A dictionary from a name to the four gains."
function compose(s::Setting, seed, N; extra = true, joint = true)
    rng = Xoshiro(70_000 + 7919seed + N)
    x, y = pairs_for(s, seed, N)
    pa, pb = posterior(s.A, x), posterior(s.B, y)
    a, b = side(s.A, s.X), side(s.B, s.Y)
    bridge = fit_checked(rng, divided(pa, 0), divided(pb, 0))
    T = table(bridge)
    r = Dict{String,Vector{Float64}}("best possible" => s.best, "frozen, bridge" => gains(s, answers(a, b, T, divided)))
    r["components"] = fill(length(bridge.w), 4)
    shuffled = divided(pb, 0)[sortperm(rand(rng, N)), :]
    r["shuffled pairs"] = gains(s, answers(a, b, table(fit_checked(rng, divided(pa, 0), shuffled)), divided))
    alone, sender = single(a, b, T)
    r["recipient alone"] = [NaN; NaN; gains(s, alone, 3:4)]
    r["sender alone"] = [NaN; NaN; gains(s, sender, 3:4)]
    r["naive product"] = gains(s, answers(a, b, T, undivided))
    r["divided by the bridge's prior"] = gains(s, answers(a, b, T, by_bridge))
    if extra
        r["one Gaussian"] = gains(s, answers(a, b, table(fit_bridge(rng, divided(pa, 0), divided(pb, 0), 1)), divided))
        # the mistake made from the start: the bridge is fitted with the posteriors as well
        r["naive product, bridge fitted so"] = gains(s, answers(a, b, table(fit_checked(rng, pa, pb)), undivided))
    end
    # the same without the encoders, which shows the mistakes with a prior apart from the errors of the encoders
    exactly(m, v) = side(m, v; inference = exact_posterior)
    ga, gb = exactly(s.A, s.X), exactly(s.B, s.Y)
    exact = fit_checked(rng, divided(exact_posterior(s.A, x), 0), divided(exact_posterior(s.B, y), 0))
    for (name, use) in (("frozen, no encoder", divided), ("… naive product", undivided), ("… divided by the bridge's prior", by_bridge))
        r[name] = gains(s, answers(ga, gb, table(exact), use))
    end
    if joint
        A2, B2, b2, chosen = retrain(s.A, s.B, exact, x, y)
        r["retrained jointly"] = gains(s, answers(exactly(A2, s.X), exactly(B2, s.Y), table(b2), divided))
        r["steps of retraining"] = fill(chosen, 4)
        # the pairs alone: both models, the bridge and the joint training from them
        A3, v3 = train_decoder(rng, x; steps = SMOKE ? 100 : 1000)
        B3, u3 = train_decoder(rng, y; steps = SMOKE ? 100 : 1000)
        A3, B3 = Model(A3, v3, s.A.encoder, s.A.turn), Model(B3, u3, s.B.encoder, s.B.turn)
        b3 = fit_checked(rng, divided(exact_posterior(A3, x), 0), divided(exact_posterior(B3, y), 0))
        A3, B3, b3, _ = retrain(A3, B3, b3, x, y)
        r["joint model, pairs alone"] = gains(s, answers(exactly(A3, s.X), exactly(B3, s.Y), table(b3), divided))
    end
    return (r, bridge)
end

"Both private codes turned: the old bridge, and one fitted again."
function rotated(s::Setting, seed, bridge, N)
    A, B = turned(s.A, 70), turned(s.B, -35)
    x, y = pairs_for(s, seed, N)
    a, b = side(A, s.X), side(B, s.Y)
    again = fit_checked(Xoshiro(80_000 + seed), divided(posterior(A, x), 0), divided(posterior(B, y), 0))
    # fitted again without turning: what another start of EM changes by itself
    plain = fit_checked(Xoshiro(80_000 + seed), divided(posterior(s.A, x), 0), divided(posterior(s.B, y), 0))
    return Dict("turned, old bridge" => gains(s, answers(a, b, table(bridge), divided)), "turned, fitted again" => gains(s, answers(a, b, table(again), divided)),
                "not turned, fitted again" => gains(s, answers(side(s.A, s.X), side(s.B, s.Y), table(plain), divided)))
end

"""
The same compositions as graphs: u and v, what A shows from x, the bridge, and what B shows from the first half of y. `check_composition` reads the
declarations; `infer!` gives the belief of v, which must be the one of `answers`.
"""
function declared(s::Setting, bridge)
    T = table(bridge)
    π, ρ = vec(sum(T; dims = 2)), vec(sum(T; dims = 1))
    a, π_, ρ_ = CategoricalBelief(PRIOR), CategoricalBelief(π), CategoricalBelief(ρ)
    pa, pb = posterior(s.A, s.X[:, 1:1]), posterior(s.B, s.Y[:, 1:1], (true, false))
    say(meaning, code, prior, evidence) = Provenance(meaning; coordinates = code, reference = :counting, prior, evidence)
    targets = (u = say(:posterior, :A, π_, nothing), v = say(:posterior, :B, ρ_, nothing))
    joint = (u = say(:posterior, :A, π_, ()), v = say(:posterior, :B, ρ_, ()))
    shows(m, code, e) = (code = say(m, code, a, (e,)),)
    hides(code, e) = (code = Provenance(:posterior; coordinates = code, reference = :counting, evidence = (e,)),)
    off = 0.0
    function report(use, A, link, B; targets = targets, coupling = log.(T))
        g = GraphBuilder()
        variable!(g, :u); variable!(g, :v)
        for (name, var, L) in ((:A, :u, use(pa, π)), (:B, :v, use(pb, ρ)))
            factor!(g, name, PriorFactor(:code, CategoricalBelief(vec(peak(L))), _ -> 0.0))
            connect!(g, name, :code, var; direction = Emitting())
        end
        factor!(g, :bridge, TableFactor((u = length(π), v = length(ρ)), coupling))
        connect!(g, :bridge, :u, :u); connect!(g, :bridge, :v, :v)
        found = check_composition(g; declarations = (A = A, bridge = link, B = B), targets)
        built = build(g)
        _, _, _, store = infer!(built, tree_schedule(built), (;), (;))
        mine = vec(peak(use(pa, π)) * T) .* vec(peak(use(pb, ρ)))
        belief = marginal(store, built, built.variable_index[:v]).logp
        off = max(off, sum(abs, normal(exp.(belief .- maximum(belief))) .- normal(mine)) / 2)
        return found
    end
    right = (shows(:likelihood, :A, :x), joint, shows(:likelihood, :B, :y1))
    naive = (shows(:posterior, :A, :x), joint, shows(:posterior, :B, :y1))
    # the posteriors as they are, and a bridge that was divided by its own two priors: the product of `by_bridge`
    conditional = (u = say(:likelihood, :A, π_, ()), v = say(:likelihood, :B, ρ_, ()))
    false_name = (code = say(:likelihood, :A, π_, (:x,)),), joint, (code = say(:likelihood, :B, ρ_, (:y1,)),)
    other_code = ((code = say(:likelihood, :A_turned, a, (:x,)),), joint, right[3])
    reports = ["divided by the own prior" => report(divided, right...),
               "naive product" => report(undivided, naive...),
               "naive product, no target" => report(undivided, naive...; targets = (;)),
               "naive product, prior not declared" => report(undivided, hides(:A, :x), joint, hides(:B, :y1)),
               "divided by the bridge's prior" => report(by_bridge, naive[1], conditional, naive[3]),
               "the same, declared as a likelihood" => report(by_bridge, false_name...),
               "code of A turned, old bridge" => report(divided, other_code...)]
    return (reports, off)
end
const PROPERTIES = (:message_meaning, :coordinates, :reference_measure, :priors_agree, :prior_counted_once, :prior_support, :stable_conditionals, :evidence_distinct,
                    :conditional_independence, :acyclic_interfaces)

"What `check_composition` has to find in `declared`, in the same order: the properties that are violated, and the status of one more."
const FOUND = [((), :stable_conditionals => :unknown), ((:prior_counted_once,), :priors_agree => :inapplicable), ((:priors_agree,), :prior_counted_once => :unknown),
               ((), :prior_counted_once => :unknown), ((:prior_counted_once,), :priors_agree => :inapplicable), ((), :stable_conditionals => :inapplicable),
               ((:coordinates,), :prior_counted_once => :unknown)]
function check_found(reports)
    @assert length(reports) == length(FOUND)
    for ((name, q), (violated, (property, status))) in zip(reports, FOUND)
        @assert Tuple(p for p in PROPERTIES if property_status(q, p) === :violated) == violated name
        @assert property_status(q, property) === status name
        @assert property_status(q, :conditional_independence) === :unknown name
    end
end
"How much the best possible gains of a world change on a finer grid, on some of its fresh pairs."
function grid_error((w, X, Y, _))
    x, y = X[:, 1:min(end, 1000)], Y[:, 1:min(end, 1000)]
    gain(t) = [mean(e .- a) / log(2) for (e, a) in zip(t.exact, t.alone)]
    return maximum(abs, gain(truth(w, x, y)) .- gain(truth(w, x, y; n = SMOKE ? 61 : 81, reach = 5.0)))
end
"The gains of the single worlds in bits, one line for each answer; a question that it does not answer is left empty."
function write_rows(io, found, jobs, Ns)
    println(io, "population,world,pairs,answer,y_from_x,x_from_y,y2_from_x_y1,x2_from_y_x1")
    for (f, (seed, shift)) in zip(found, jobs), N in Ns
        haskey(f, N) || continue
        for name in sort!(collect(keys(f[N])))
            v = name in ("components", "steps of retraining") ? [string(Int(f[N][name][1])), "", "", ""] : [isnan(g) ? "" : @sprintf("%.5f", g) for g in f[N][name]]
            println(io, join([shift; seed; N; "\"$name\""; v], ","))
        end
    end
end

"Gradients against differences, and the grid of the truth against a finer one."
function checks()
    rng = Xoshiro(1)
    f = Net(rng, VIEW + 2, 5, 5; scale = 1.0)
    x, k = randn(rng, VIEW + 2, 7), rand(rng, 1:length(PRIOR), 7)
    g = Net(rng, 2, 5, VIEW; scale = 1.0)
    X = randn(rng, VIEW, 9)
    loss(g) = -mean(logsumexp(gaussians(X, g(Z), 0.7, ALL) .+ LOGPRIOR'))
    H = hidden(g, Z)
    L = gaussians(X, g(Z), 0.7, ALL) .+ LOGPRIOR'
    G = pullback(g, Z, H, first(residuals(exp.(L .- logsumexp(L)), X, g(Z), 0.7)))
    worst = 0.0
    for (net, grad, value) in ((f, last(encoder_loss(f, x, k)), h -> first(encoder_loss(h, x, k))), (g, G, loss)), l in 1:4, i in eachindex(net.p[l])
        up, down = copy_net(net), copy_net(net)
        up.p[l][i] += 1e-5; down.p[l][i] -= 1e-5
        worst = max(worst, abs((value(up) - value(down)) / 2e-5 - grad[l][i]))
    end
    w = world(1)
    X, Y = pairs_of(w, rng, 200)
    t, fine = truth(w, X, Y), truth(w, X, Y; n = SMOKE ? 61 : 81, reach = 5.0)
    grid = maximum(mean(abs, p .- q) for (p, q) in zip((t.exact..., t.alone...), (fine.exact..., fine.alone...)))
    @assert worst < 1e-6
    return (worst, grid)
end

# ── output ───────────────────────────────────────────────────────────────────────────────────────
function show_rows(runs, names)
    for name in names
        @printf("   %-34s", name)
        for q in 1:4
            v = [r[name][q] for r in runs]
            any(isnan, v) ? @printf("  %-24s", "–") : @printf("  %6.3f (%6.3f to %6.3f)", median(v), extrema(v)...)
        end
        println()
    end
end
"In how many worlds the first is better than the second, for the four questions."
wins(runs, a, b) = join([any(r -> isnan(r[b][q]), runs) ? "–" : string(count(r -> r[a][q] > r[b][q], runs)) for q in 1:4], ", ")

function job(test, seed, shift, Ns)
    s = setting(test, seed, shift)
    before = hash((s.A.decoder.p, s.A.encoder.p, s.A.noise, s.B.decoder.p, s.B.encoder.p, s.B.noise))
    main = shift === :wide
    out = Dict{Any,Any}(:encoders => [encoder_error(s.A, s.X); encoder_error(s.B, s.Y)])
    for N in (main ? Ns : (1000,))
        r, bridge = compose(s, seed, N; joint = main, extra = N == 1000)
        N == 1000 && merge!(r, rotated(s, seed, bridge, N))
        out[N] = r
        N == 1000 && (out[:declared] = declared(s, bridge))
    end
    @assert before == hash((s.A.decoder.p, s.A.encoder.p, s.A.noise, s.B.decoder.p, s.B.encoder.p, s.B.noise))
    return out
end

function main()
    BLAS.set_num_threads(1)
    gradient, grid = checks()
    @printf("0. gradients against differences: %.1e; log densities of the truth against a finer grid, mean: %.1e\n", gradient, grid)
    Ns = SMOKE ? (100, 1000) : (30, 100, 300, 1000, 2000)
    jobs = [(s, k) for k in (:wide, :none, :narrow) for s in SEEDS]
    tests = Dict(zip(SEEDS, fetch.([Threads.@spawn test_set(s) for s in SEEDS])))
    change = maximum(fetch.([Threads.@spawn grid_error(t) for t in values(tests)]))
    @printf("   a best possible gain changes by at most %.1e bits on a finer grid, over the worlds below\n", change)
    @assert change < (SMOKE ? 1e-2 : 1e-3)
    found = Vector{Any}(undef, length(jobs))
    queue = Channel{Int}(length(jobs)); foreach(j -> put!(queue, j), eachindex(jobs)); close(queue)
    @sync for _ in 1:Threads.nthreads(), j in (queue,)
        Threads.@spawn for k in j
            t = @elapsed found[k] = job(tests[jobs[k][1]], jobs[k]..., Ns)
            (@printf(stderr, "world %d, %s: %.0f s\n", jobs[k]..., t))
        end
    end
    of(shift, N) = [f[N] for (f, j) in zip(found, jobs) if j[2] == shift]
    println("Gain in bits over the exact answer that ignores the other view: median (smallest and largest) over $(length(SEEDS)) worlds")
    println("   ", rpad("", 34), join(rpad.("  " .* QUERIES, 26)))
    println("1. the entities of A spread wider and off centre, by the number of pairs")
    everywhere = ("frozen, bridge", "frozen, no encoder", "… naive product", "… divided by the bridge's prior", "retrained jointly", "joint model, pairs alone", "shuffled pairs", "recipient alone", "sender alone", "naive product",
                  "divided by the bridge's prior")
    for N in Ns
        r = of(:wide, N)
        println("  $N pairs; components chosen: ", join([Int(q["components"][1]) for q in r], ", "))
        show_rows(r, ("best possible", everywhere..., (N == 1000 ? ("one Gaussian", "naive product, bridge fitted so") : ())...))
        println("     worlds in which the frozen composition beats joint retraining: ", wins(r, "frozen, bridge", "retrained jointly"), "; the pairs alone: ",
                wins(r, "frozen, bridge", "joint model, pairs alone"), "; the naive product: ", wins(r, "frozen, bridge", "naive product"))
        println("     … the recipient alone: ", wins(r, "frozen, bridge", "recipient alone"), "; the sender alone: ", wins(r, "frozen, bridge", "sender alone"))
    end
    println("   single worlds, frozen, bridge, 1000 pairs: ", join([join([@sprintf("%.2f", g) for g in q["frozen, bridge"]], " ") for q in of(:wide, 1000)], " | "))
    println("   worlds in which joint retraining is worse / better than the same models and bridge before it:")
    for N in Ns
        r = of(:wide, N)
        println("     $N pairs: ", wins(r, "frozen, no encoder", "retrained jointly"), " / ", wins(r, "retrained jointly", "frozen, no encoder"))
    end
    println("   steps of retraining that were chosen, by the number of pairs: ", join(["$N: " * join([Int(q["steps of retraining"][1]) for q in of(:wide, N)], " ") for N in Ns], "; "))
    println("2. by the population that A was trained on, 1000 pairs")
    for shift in keys(SHIFTS)
        r = of(shift, 1000)
        println("  $shift: centre and spread ", SHIFTS[shift])
        e = [f[:encoders] for (f, j) in zip(found, jobs) if j[2] == shift]
        for (k, name) in enumerate(("A, whole view", "A, half", "B, whole view", "B, half"))
            println("     encoder of ", rpad(name, 14), "bits from the posterior of its model, single worlds: ", join([@sprintf("%.2f", q[k]) for q in e], " "))
        end
        show_rows(r, ("best possible", "frozen, bridge", "divided by the bridge's prior", "naive product", "naive product, bridge fitted so", "one Gaussian", "shuffled pairs",
                      "frozen, no encoder", "… naive product", "… divided by the bridge's prior"))
        println("     worlds in which the own prior beats that of the bridge: ", wins(r, "frozen, bridge", "divided by the bridge's prior"), "; the naive product: ", wins(r, "frozen, bridge", "naive product"),
                "; the naive product with a bridge fitted so: ", wins(r, "frozen, bridge", "naive product, bridge fitted so"))
        println("     … without the encoders, the own prior beats that of the bridge: ", wins(r, "frozen, no encoder", "… divided by the bridge's prior"), "; the naive product: ", wins(r, "frozen, no encoder", "… naive product"))
    end
    println("3. private codes turned by 70° and -35°, 1000 pairs, all populations")
    r = reduce(vcat, [of(k, 1000) for k in keys(SHIFTS)])
    names = ("turned, old bridge", "turned, fitted again", "not turned, fitted again")
    show_rows(r, ("frozen, bridge", names...))
    for name in names[2:3]
        d = [maximum(abs, q[name] .- q["frozen, bridge"]) for q in r]
        @printf("     %s: a gain changes by %.4f (median of the largest of the four), at most %.4f\n", name, median(d), maximum(d))
    end
    println("4. check_composition on the ", length(found), " compositions with 1000 pairs; a number: only in that many of them; all other properties are verified or inapplicable")
    for k in eachindex(found[1][:declared][1])
        name = found[1][:declared][1][k][1]
        reports = [f[:declared][1][k][2] for f in found]
        println("   ", name)
        for status in (:violated, :unknown)
            n = [p => count(q -> property_status(q, p) === status, reports) for p in PROPERTIES]
            println("     ", rpad(status, 9), join([c == length(reports) ? "$p" : "$p ($c)" for (p, c) in n if c > 0], ", "))
        end
    end
    foreach(f -> check_found(f[:declared][1]), found)
    if haskey(ENV, "OUT")
        mkpath(ENV["OUT"])
        open(io -> write_rows(io, found, jobs, Ns), joinpath(ENV["OUT"], "runs.csv"), "w")
    end
    off = maximum(f[:declared][2] for f in found)
    @assert off < 1e-10
    @printf("   beliefs of infer! on these graphs against the ones used above: total variation at most %.1e\n", off)
end
main()
