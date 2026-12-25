# F18: two models, trained apart and then frozen, exchange beliefs through a table over their private states.
#
# An entity has a hidden pair of classes (i, j) ~ C. View x (four symbols) depends on i, view y (four symbols) on j. Model A
# is a latent class model fitted to views x alone, model B to views y alone, on other entities and with labels of their own.
# Then only a table T over their states is fitted, by EM on paired views (Exchanging Beliefs Between Frozen Models, §3).
# A model answers with a posterior; dividing by its training prior gives the likelihood the table needs.
# All views can be listed (4⁴ and 5⁴), so the errors of the conditionals are exact.
#
# 1. Error and gain in log loss, both directions, by the number of pairs: independent, hard matching, full table, rank 2.
# 2. The number of states of the sender.
# 3. Both views at once, with the prior counted once or twice, and with or without the correction for the training prior.
# 4. Relabelling, shuffled pairs, removal, repeated queries, and the parameters before and after.
#   julia -t 4 bench/frozen_models.jl     (standard library only; LENTICULUM_SMOKE=true: smaller)
using LinearAlgebra: BLAS, Diagonal
using Printf: @printf
using Random: Xoshiro
using Statistics: mean, median

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const FEATURES = 4

# ── latent class models ──────────────────────────────────────────────────────────────────────────
struct Classes
    prior::Vector{Float64}
    emit::Vector{Matrix{Float64}}                              # per feature: symbols × states
end
"p(view | state) for all V⁴ views: views × states. View number 1 + Σ (symbol - 1) V^(f - 1)."
function likelihood(m::Classes)
    V, K = size(m.emit[1])
    L = ones(1, K)
    for f in 1:FEATURES
        L = reshape(reshape(L, :, 1, K) .* reshape(m.emit[f], 1, V, K), :, K)
    end
    return L
end
symbols(V) = [mod(div(x, V^(f - 1)), V) + 1 for x in 0:V^FEATURES-1, f in 1:FEATURES]
random_classes(rng, prior, V) = Classes(prior, [(e = exp.(1.3 .* randn(rng, V, length(prior))); e ./ sum(e; dims = 1)) for _ in 1:FEATURES])
function draw(rng, p, N)
    c = cumsum(vec(p))
    return [min(searchsortedfirst(c, rand(rng) * c[end]), length(c)) for _ in 1:N]
end
"EM on counts of views; the best of several starts by training likelihood."
function train(rng, counts, V, K; steps = 300, starts = 5)
    sym, seen = symbols(V), findall(>(0), counts)
    n = counts[seen]
    fits = map(1:starts) do _
        m, value = random_classes(rng, fill(1 / K, K), V), -Inf
        for _ in 1:steps
            W = likelihood(m)[seen, :] .* m.prior'
            z = sum(W; dims = 2)
            value = sum(n .* log.(vec(z)))
            R = n .* W ./ z
            prior = vec(sum(R; dims = 1)) .+ 0.1
            emit = map(1:FEATURES) do f
                e = fill(0.1, V, K)
                foreach(r -> (@views e[sym[seen[r], f], :] .+= R[r, :]), eachindex(seen))
                e ./ sum(e; dims = 1)
            end
            m = Classes(prior ./ sum(prior), emit)
        end
        (value, m)
    end
    return argmax(first, fits)[2]
end
tally(xs, n) = (c = zeros(n); foreach(x -> c[x] += 1, xs); c)

# ── what a frozen model shows ────────────────────────────────────────────────────────────────────
struct Frozen
    prior::Vector{Float64}
    posterior::Matrix{Float64}                                 # views × states
    decoder::Matrix{Float64}                                   # p(view | state): used for predicting the view only
end
function freeze(m::Classes)
    L = likelihood(m)
    W = L .* m.prior'
    return Frozen(m.prior, W ./ sum(W; dims = 2), L)
end
evidence(m::Frozen) = m.posterior ./ m.prior'                  # the likelihood up to a factor for each view

# ── the table ────────────────────────────────────────────────────────────────────────────────────
"EM from paired views. `pull` adds that many pairs of pseudo counts, spread as the product of the two priors."
function fit_table(A, B, x, y; pull = 0.0, steps = 300, rank = 0, rng = nothing)
    a, b = evidence(A)[x, :], evidence(B)[y, :]
    base = A.prior * B.prior'
    N = length(x)
    if rank == 0
        T = copy(base)
        for _ in 1:steps
            z = sum((a * T) .* b; dims = 2)
            T = (T .* (a' * (b ./ z)) .+ pull .* base) ./ (N + pull)
        end
        return T
    end
    U, W = rand(rng, length(A.prior), rank), rand(rng, length(B.prior), rank)   # T = U W'
    W ./= sum(W; dims = 1)
    U ./= sum(U)
    for _ in 1:steps
        z = sum((a * U) .* (b * W); dims = 2)
        q = pull .* base ./ max.(U * W', 1e-300)               # the pseudo counts are pairs of states
        U2 = U .* (a' * ((b * W) ./ z) .+ q * W) ./ (N + pull) # joint weights of state and component
        W2 = W .* (b' * ((a * U) ./ z) .+ q' * U) ./ (N + pull)
        U, W = U2, W2 ./ sum(W2; dims = 1)
    end
    return U * W'
end
pair_loss(A, B, T, x, y) = -mean(log.(vec(sum((evidence(A)[x, :] * T) .* evidence(B)[y, :]; dims = 2))))
finite(l) = isnan(l) ? Inf : l
"The best of three starts by training loss with rank > 0; the full table has one optimum and needs one start."
function fit_starts(A, B, x, y; pull, rank, rng)
    return argmin(T -> finite(pair_loss(A, B, T, x, y)), [fit_table(A, B, x, y; pull, rank, rng) for _ in 1:(rank == 0 ? 1 : 3)])
end
"The strength of the pull is chosen on a quarter of the pairs, then all pairs are used. The same for every rank."
function fit_checked(A, B, x, y; rank = 0, rng = nothing)
    k = max(1, length(x) ÷ 4)
    pulls = (0.0, 1.0, 10.0, 100.0)
    losses = [pair_loss(A, B, fit_starts(A, B, x[k+1:end], y[k+1:end]; pull, rank, rng), x[1:k], y[1:k]) for pull in pulls]
    return fit_starts(A, B, x, y; pull = pulls[argmin(finite.(losses))], rank, rng)
end
"Each state of the sender goes to the state it meets most often, both read off as the most probable ones."
function hard_table(A, B, x, y)
    n = zeros(length(A.prior), length(B.prior))
    top(m, v) = argmax(view(m.posterior, v, :))
    foreach((s, t) -> n[top(A, s), top(B, t)] += 1, x, y)
    T = zero(n)
    for i in axes(n, 1)
        weight = sum(n[i, :]) + 0.5
        T[i, sum(n[i, :]) == 0 ? argmax(B.prior) : argmax(n[i, :])] = weight
    end
    return T ./ sum(T)
end
"p(view y | view x): views x × views y."
function predict(A, B, T)
    W = evidence(A) * T
    return (W ./ sum(W; dims = 2)) * B.decoder'
end

# ── the world ────────────────────────────────────────────────────────────────────────────────────
struct World
    joint::Matrix{Float64}                                     # exact p(x, y)
    A::Classes
    B::Classes
end
const VX, VY = 4, 5
function world(seed)
    rng = Xoshiro(seed)
    C = [0.25 0.03 0.02 0.03; 0.02 0.25 0.05 0.01; 0.02 0.02 0.10 0.20]
    A, B = random_classes(rng, vec(sum(C; dims = 2)), VX), random_classes(rng, vec(sum(C; dims = 1)), VY)
    return World(likelihood(A) * C * likelihood(B)', A, B)
end
"Two models on disjoint entities. The entities of A come with another mixture of classes than the pairs."
function train_apart(w, seed, KA, KB; N = SMOKE ? 2000 : 20_000, tilt = [0.6, 0.2, 0.2])
    rng = Xoshiro(10_000 + seed)
    px = likelihood(w.A) * (tilt === nothing ? w.A.prior : tilt)
    py = vec(sum(w.joint; dims = 1))
    a = train(rng, tally(draw(rng, px, N), length(px)), VX, KA)
    b = train(rng, tally(draw(rng, py, N), length(py)), VY, KB)
    return (freeze(a), freeze(b))
end
function pairs_of(w, rng, N)
    d = draw(rng, w.joint, N)
    n = size(w.joint, 1)
    return (mod1.(d, n), cld.(d, n))
end
"Exact: mean and worst total variation of p(y | x), and the gain in bits over the best answer that ignores x."
function score(joint, Q)
    px, py = vec(sum(joint; dims = 2)), vec(sum(joint; dims = 1))
    tv = vec(sum(abs, joint ./ px .- Q; dims = 2)) ./ 2
    return (sum(px .* tv), maximum(tv), sum(joint .* (log2.(Q) .- log2.(py'))))
end
"Calibration error of the most probable first symbol of the other view (V symbols), exact over all pairs of views, ten bins of equal width."
function calibration(joint, Q, V)
    first_symbol = [mod(y - 1, V) + 1 for y in axes(Q, 2)]
    P = reduce(hcat, [sum(Q[:, first_symbol .== s]; dims = 2) for s in 1:V])
    J = reduce(hcat, [sum(joint[:, first_symbol .== s]; dims = 2) for s in 1:V])
    mass, conf, right = zeros(10), zeros(10), zeros(10)
    for x in axes(P, 1)
        c, s = findmax(P[x, :])
        k, m = min(10, 1 + floor(Int, 10c)), sum(J[x, :])
        mass[k] += m; conf[k] += m * c; right[k] += J[x, s]
    end
    return sum(abs, conf .- right)
end

# ── experiments ──────────────────────────────────────────────────────────────────────────────────
function budget(seed, Ns)
    w = world(seed)
    A, B = train_apart(w, seed, 3, 4)
    J, Jt = w.joint, Matrix(w.joint')
    evaluate(T) = (score(J, predict(A, B, T))..., score(Jt, predict(B, A, Matrix(T')))..., calibration(J, predict(A, B, T), VY), calibration(Jt, predict(B, A, Matrix(T')), VX))
    oracle = begin
        L, M = freeze(w.A), freeze(w.B)
        px = sum(J; dims = 2)
        score(J, J ./ px)[3], score(Jt, Jt ./ sum(Jt; dims = 2))[3]
    end
    rows = Dict{Any,Any}(:oracle => oracle)
    for N in Ns
        rng = Xoshiro(100_000 + 1000seed + N)
        x, y = pairs_of(w, rng, N)
        full = fit_checked(A, B, x, y)
        low = fit_checked(A, B, x, y; rank = 2, rng)
        rows[(N, "independent")] = evaluate(sum(full; dims = 2) * sum(full; dims = 1))
        rows[(N, "hard matching")] = evaluate(hard_table(A, B, x, y))
        rows[(N, "full table")] = evaluate(full)
        rows[(N, "rank 2")] = evaluate(low)
        rows[(N, "shuffled pairs")] = evaluate(fit_checked(A, B, x, y[sortperm(rand(rng, N))]))
    end
    return rows
end
function states(seed, KA)
    w = world(seed)
    A, B = train_apart(w, seed, KA, 4)
    x, y = pairs_of(w, Xoshiro(200_000 + seed), 10_000)
    T = fit_checked(A, B, x, y)
    return (score(w.joint, predict(A, B, T))[3], score(Matrix(w.joint'), predict(B, A, Matrix(T')))[3])
end

"""
Log loss in bits of the first symbol of y, given x and the other three symbols of y, exact over all pairs. The recipient
computes its own posterior from the three symbols; the message of the sender is fused with it in different ways.
"""
function fusion(seed)
    w = world(seed)
    A, B = train_apart(w, seed, 3, 4)
    x, y = pairs_of(w, Xoshiro(300_000 + seed), 10_000)
    T = fit_checked(A, B, x, y)
    ρ = vec(sum(T; dims = 1)); π = vec(sum(T; dims = 2))
    group(M) = dropdims(sum(reshape(M, VY, :, size(M, 2)); dims = 1); dims = 1)    # sums out the first symbol
    D = B.decoder
    rest = group(D)                                            # p(symbols 2-4 | state)
    first_given = reshape(D, VY, :, size(D, 2)) ./ reshape(rest, 1, size(rest)...)
    emit = first_given[:, 1, :]                                # symbols are independent given the state
    norm2(M) = M ./ sum(M; dims = 2)
    recipient = norm2(rest .* B.prior')                        # posterior of B under its own prior
    r = norm2(evidence(A) * T)                                 # message, corrected for the training prior of A
    r_raw = norm2((A.posterior ./ π') * T)                     # as if A had been trained on the entities of the pairs
    J = reshape(w.joint, size(w.joint, 1), VY, :)
    function lossof(belief)                                    # belief(x) : matrix of rest × states, unnormalised
        total = 0.0
        for v in axes(J, 1)
            P = norm2(belief(v)) * emit'                       # rest × first symbol
            total -= sum(J[v, s, q] * log2(P[q, s]) for s in 1:VY, q in axes(J, 3))
        end
        return total
    end
    exact = begin
        z = sum(J; dims = 2)
        -sum(J .* log2.(J ./ z))
    end
    return (exact, lossof(v -> recipient), lossof(v -> repeat(r[v, :]', size(rest, 1))),
            lossof(v -> recipient ./ B.prior' .* r[v, :]'), lossof(v -> recipient ./ B.prior' .* r_raw[v, :]'),
            lossof(v -> recipient .* r[v, :]'), lossof(v -> recipient ./ B.prior' .* (r[v, :] .^ 2 ./ ρ)'))
end

"""
Two nodes and the table between them. The messages are stored, as in a graph, and a belief is the model's own posterior
times the message at hand. A message is a ratio to the training prior of the recipient. The sender
has no other neighbour, so without what came from the recipient it holds its own evidence alone.
"""
mutable struct Pair
    own::NTuple{2,Vector{Float64}}                             # the posteriors of the models alone
    prior::NTuple{2,Vector{Float64}}
    message::Vector{Vector{Float64}}                           # stored message to A, to B
end
Pair(A, B, vx, vy) = Pair((A.posterior[vx, :], B.posterior[vy, :]), (A.prior, B.prior), [ones(length(A.prior)), ones(length(B.prior))])
normal(p) = p ./ sum(p)
belief(g, n) = normal(g.own[n] .* g.message[n])
function exchange!(g, T, rounds)
    for _ in 1:rounds, n in (2, 1)
        from = 3 - n
        cavity = g.own[from] ./ g.prior[from]
        g.message[n] = normal((n == 2 ? T' : T) * cavity) ./ g.prior[n]
    end
    return g
end
delete!(g) = (foreach(m -> m .= 1, g.message); g)
apart(p, q) = sum(abs, p .- q) / 2

function invariants(seed)
    w = world(seed)
    A, B = train_apart(w, seed, 3, 4)
    before = hash((A.prior, A.posterior, A.decoder, B.prior, B.posterior, B.decoder))
    x, y = pairs_of(w, Xoshiro(400_000 + seed), 1000)
    T = fit_table(A, B, x, y; pull = 1.0)
    Q = predict(A, B, T)
    perm = sortperm(rand(Xoshiro(seed), 4))
    Bp = Frozen(B.prior[perm], B.posterior[:, perm], B.decoder[:, perm])
    relabelled = maximum(abs, predict(A, Bp, fit_table(A, Bp, x, y; pull = 1.0)) .- Q)
    entropy(p) = -sum(q -> q > 0 ? q * log2(q) : 0.0, p)
    # a table with zeros: some messages have zeros, and the beliefs stay finite
    H = hard_table(A, B, [1], [1])
    g = exchange!(Pair(A, B, 3, 7), H, 5)
    W = [H[i, j] * A.decoder[3, i] * B.decoder[7, j] for i in axes(H, 1), j in axes(H, 2)]
    @assert any(iszero, sum(H; dims = 1)) && apart(belief(g, 1), normal(vec(sum(W; dims = 2)))) < 1e-12 && apart(belief(g, 2), normal(vec(sum(W; dims = 1)))) < 1e-12
    error, removed, stale, echo = 0.0, 0.0, Inf, zeros(3)
    for (vx, vy) in ((3, 7), (100, 250), (200, 600))
        # against the joint of the two states, from the likelihoods of the models
        W = [T[i, j] * A.decoder[vx, i] * B.decoder[vy, j] for i in axes(T, 1), j in axes(T, 2)]
        exact = (normal(vec(sum(W; dims = 2))), normal(vec(sum(W; dims = 1))))
        alone = (normal(A.decoder[vx, :] .* A.prior), normal(B.decoder[vy, :] .* B.prior))
        g = Pair(A, B, vx, vy)
        for rounds in (1, 50), n in 1:2                        # repeated queries
            exchange!(g, T, rounds)
            error = max(error, apart(belief(g, n), exact[n]))
        end
        stale = min(stale, maximum(n -> apart(belief(g, n), alone[n]), 1:2))   # the table gone, the messages left
        delete!(g)
        removed = max(removed, maximum(n -> apart(belief(g, n), alone[n]), 1:2))
        # the wrong protocol: whole beliefs are sent back and forth and multiplied in
        i, j = g.own
        for k in 1:20
            j = normal(j .* (T' * (i ./ vec(sum(T; dims = 2)))))
            i = normal(i .* (T * (j ./ vec(sum(T; dims = 1)))))
            k == 1 && (echo[2] += entropy(j) / 3)
        end
        echo[1] += entropy(exact[2]) / 3
        echo[3] += entropy(j) / 3
    end
    after = hash((A.prior, A.posterior, A.decoder, B.prior, B.posterior, B.decoder))
    @assert before == after && relabelled < 1e-10 && error < 1e-12 && removed < 1e-12 && stale > 1e-4
    return (relabelled, removed, echo..., error, stale)
end

med(f, xs) = median([f(x) for x in xs])

function main()
    BLAS.set_num_threads(1)
    seeds = 1:(SMOKE ? 2 : 12)
    Ns = SMOKE ? (30, 300) : (10, 30, 100, 300, 1000, 10_000)
    runs = fetch.([Threads.@spawn budget(s, Ns) for s in seeds])
    println("1. medians over $(length(seeds)) worlds, exact over all views. A → B: mean and worst total variation, gain in bits | B → A: the same | calibration error both ways")
    @printf("   the best possible gain: %.3f and %.3f bits\n", med(r -> r[:oracle][1], runs), med(r -> r[:oracle][2], runs))
    for N in Ns, name in ("independent", "hard matching", "rank 2", "full table", "shuffled pairs")
        v = [median(r[(N, name)][k] for r in runs) for k in 1:8]
        @printf("   %5d pairs  %-15s %.3f %.3f %7.3f | %.3f %.3f %7.3f | %.3f %.3f\n", N, name, v...)
    end
    println("2. gain with 10000 pairs when model A has 1, 2, 3 or 6 states (the world has 3)")
    for K in (SMOKE ? (2, 3) : (1, 2, 3, 6))
        s = fetch.([Threads.@spawn states(q, K) for q in seeds])
        @printf("   %d states: %.3f and %.3f bits\n", K, med(first, s), med(last, s))
    end
    f = fetch.([Threads.@spawn fusion(s) for s in seeds])
    println("3. first symbol of y from x and the other symbols of y: mean log loss in bits above the exact conditional")
    labels = ("recipient alone", "sender alone", "fused", "fused, without the correction for the training prior", "fused, prior counted twice", "fused, message counted twice")
    for (k, l) in enumerate(labels)
        d = [r[k+1] - r[1] for r in f]
        @printf("   %-54s %.4f (%.4f to %.4f)\n", l, median(d), extrema(d)...)
    end
    v = [invariants(s) for s in seeds]
    @printf("4. relabelled states change an answer by at most %.1e; parameters unchanged\n", maximum(first, v))
    @printf("   both beliefs after 1 and after 51 exchanges against the joint of the states: total variation at most %.1e\n", maximum(x -> x[6], v))
    @printf("   table deleted: both beliefs return to the models alone, to %.1e; if the messages were left, at least %.4f off\n", maximum(x -> x[2], v), minimum(x -> x[7], v))
    @printf("   entropy of the belief of B, median: exact %.3f bits; multiplying beliefs back and forth %.3f after 1 round, %.3f after 20\n",
            med(x -> x[3], v), med(x -> x[4], v), med(x -> x[5], v))
end
main()
