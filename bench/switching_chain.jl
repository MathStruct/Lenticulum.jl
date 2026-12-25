# F31: a small switching Gaussian chain as a language model, with every conditional exact.
#
# Each position t of a string has a switch k_t in 1:K, a latent h_t in ℝⁿ, and a token x_t drawn from the row k_t of an
# emission table. The energy of switches and latents is
#     -Σ_t u_t(k_t) + ½ Σ_t |h_t - b_t(k_t)|² + ½ Σ_t |R_t h_{t+1} - F_t h_t|².
# The coefficients of h do not depend on the switches. So integrating h out leaves
#     log p(k) = Σ_t [u_t(k_t) - ½ |b_t(k_t)|²] + ½ β(k)' J⁻¹ β(k) + const,    β(k) = (b_1(k_1), …, b_L(k_L)),
# only single and pairwise terms, but between all pairs of positions. All K^L assignments are enumerated,
# for the baselines too; the tables printed are those that an elimination along the string would need.
#
# Against it: a categorical chain (free tables between neighbouring switches, the same emissions and training), a
# bigram model, and the same chain without the coupling (F = R = 0, so independent switches).
#
# 1. Checks: the integral over h, the gradient, the conditionals against enumeration of the strings, and a
#    categorical chain written as a switching chain.
# 2. Copy (last bit = first bit) and even parity, fitted to the exact law: excess log loss over the entropy.
# 3. Windows of 5 characters from bench/data/prose.txt (sentences of the vault's notes): train, validation and test are separate parts of the text.
#   julia -t 4 bench/switching_chain.jl     (standard library only; LENTICULUM_SMOKE=true: smaller)
using LinearAlgebra: BLAS, I, Symmetric, cholesky, dot, logdet, norm
using Printf: @printf
using Random: Xoshiro, randperm
using Statistics: mean

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

# The spread of the first emissions (1.5) and the step (0.1) were chosen on the validation text for K = 4: with 0.5 and
# 0.03 three of four switching chains stayed at the unigram loss, and three of six in another run.

# ── models ───────────────────────────────────────────────────────────────────────────────────────
# Arrays with a last dimension of L (one table per position) or 1 (shared by all positions).
at(a, t) = selectdim(a, ndims(a), size(a, ndims(a)) == 1 ? 1 : t)

struct Spec
    kind::Symbol                                               # :switching, :independent or :categorical
    K::Int
    n::Int
    L::Int
    V::Int
    shared::Bool
end
"Unary terms always differ between positions; the other tables are shared or not."
function init(s::Spec, rng)
    P, Q = s.shared ? (1, 1) : (s.L, s.L - 1)
    θ = Dict{Symbol,Array{Float64}}(:u => 0.1randn(rng, s.K, s.L), :e => 1.5randn(rng, s.V, s.K, P))
    if s.kind == :categorical
        θ[:w] = 0.5randn(rng, s.K, s.K, Q)
    else
        θ[:b] = randn(rng, s.n, s.K, P)
        if s.kind == :switching
            θ[:F] = stack(_ -> I + 0.3randn(rng, s.n, s.n), 1:Q)
            θ[:R] = stack(_ -> I + 0.3randn(rng, s.n, s.n), 1:Q)
        end
    end
    return θ
end
"Free parameters: the scale of a softmax column and of a table does not count."
function count_parameters(s::Spec, θ)
    n = sum(length, values(θ)) - size(θ[:e], 2) * size(θ[:e], 3) - s.L
    s.kind == :independent && (n -= length(θ[:b]))             # without a coupling the offsets cancel
    return s.kind == :categorical ? n - size(θ[:w], 3) : n
end

"The rows R_t h_{t+1} - F_t h_t."
function coupling(s, θ)
    D = zeros((s.L - 1) * s.n, s.L * s.n)
    s.kind == :switching || return D
    for t in 1:s.L-1
        r = (t-1)*s.n+1:t*s.n
        D[r, r] .= .-at(θ[:F], t)
        D[r, r .+ s.n] .= at(θ[:R], t)
    end
    return D
end
offsets(s, θ) = [collect(at(θ[:b], t)) for t in 1:s.L]         # n × K each

"log p(k) up to a constant, for all assignments: unary tables and pair tables."
function tables(s, θ)
    unary = [θ[:u][:, t] for t in 1:s.L]
    pair = Dict{Tuple{Int,Int},Matrix{Float64}}()
    if s.kind == :categorical
        for t in 1:s.L-1
            pair[(t, t + 1)] = collect(at(θ[:w], t))
        end
        return (unary, pair, nothing)
    end
    b, D = offsets(s, θ), coupling(s, θ)
    C = inv(Symmetric(I + D' * D))
    block(t) = (t-1)*s.n+1:t*s.n
    for t in 1:s.L
        G = b[t]' * C[block(t), block(t)] * b[t]
        unary[t] .+= ([G[k, k] for k in 1:s.K] .- vec(sum(abs2, b[t]; dims = 1))) ./ 2
        for q in t+1:s.L
            pair[(t, q)] = b[t]' * C[block(t), block(q)] * b[q]
        end
    end
    return (unary, pair, Matrix(C))
end
shape(v, L, dims...) = reshape(v, ntuple(d -> d in dims ? size(v, findfirst(==(d), dims)) : 1, L))
function assignment_law(s, unary, pair)
    T = zeros(ntuple(_ -> s.K, s.L))
    foreach(t -> T .+= shape(unary[t], s.L, t), 1:s.L)
    foreach(((k, w),) -> T .+= shape(w, s.L, k...), pairs(pair))
    T .= exp.(T .- maximum(T))
    return T ./= sum(T)
end
softmax(a) = (m = exp.(a .- maximum(a; dims = 1)); m ./ sum(m; dims = 1))
emissions(s, θ) = [softmax(at(θ[:e], t)) for t in 1:s.L]       # V × K each

"""
Σ_k p(k) Π_t weight_t(k_t) for each string (a column of X), where a token 0 is missing and has weight 1: the emission
rows sum to one. The assignments are split in two halves, so that this is a matrix product.
"""
function halves(s, E, X)
    a = s.L ÷ 2
    weight(t) = [x == 0 ? 1.0 : E[t][x, k] for k in 1:s.K, x in X[t, :]]
    function product(ts)
        U = weight(first(ts))
        for t in ts[2:end]
            W = weight(t)
            U = reshape(reshape(U, size(U, 1), 1, :) .* reshape(W, 1, s.K, :), :, size(X, 2))
        end
        return U
    end
    return (product(1:a), product(a+1:s.L), a)
end
function probabilities(s, P, E, X)
    U, V, a = halves(s, E, X)
    return vec(sum(U .* (reshape(P, s.K^a, :) * V); dims = 1))
end

function emission_gradient!(ge, E, q, x)
    total = zeros(size(q, 1))
    for i in eachindex(x), k in axes(q, 1)
        x[i] == 0 && continue
        ge[x[i], k] -= q[k, i]
        total[k] += q[k, i]
    end
    ge .+= E .* total'
end

"Negative log likelihood per string with weights w, and its gradient."
function loss(s, θ, X, w)
    unary, pair, C = tables(s, θ)
    P, E = assignment_law(s, unary, pair), emissions(s, θ)
    U, V, a = halves(s, E, X)
    M = reshape(P, s.K^a, :)
    PV = M * V
    p = vec(sum(U .* PV; dims = 1))
    value = -dot(w, log.(p))
    r = w ./ p
    # posterior minus prior over the assignments: minus the gradient with respect to log p(k)
    G = reshape(M .* ((U .* r') * V'), size(P)) .- P
    seen = Dict{Tuple,Array{Float64}}()                        # each marginal of G is needed more than once
    over(ds...) = get!(seen, ds) do
        rest = Tuple(setdiff(1:s.L, ds))
        dropdims(sum(G; dims = rest); dims = rest)
    end
    g = Dict(k => zero(v) for (k, v) in θ)
    foreach(t -> g[:u][:, t] .-= over(t), 1:s.L)
    # emissions: the posterior of the switch at each position
    left, right = U .* PV .* r', V .* (M' * U) .* r'
    for t in 1:s.L
        A, m, j = t <= a ? (left, a, t) : (right, s.L - a, t - a)
        q = dropdims(sum(reshape(A, s.K^(j - 1), s.K, s.K^(m - j), :); dims = (1, 3)); dims = (1, 3))
        emission_gradient!(at(g[:e], t), E[t], q, view(X, t, :))
    end
    if s.kind == :categorical
        foreach(t -> at(g[:w], t) .-= over(t, t + 1), 1:s.L-1)
        return (value, g)
    end
    # ½ β' C β: its derivative needs Σ_k G(k) β β' and Σ_k G(k) [k_t = j] β
    b, n = offsets(s, θ), s.n
    S = zeros(s.L * n, s.L * n)
    block(t) = (t-1)*n+1:t*n
    for t in 1:s.L
        mt = over(t)
        S[block(t), block(t)] .= b[t] * (mt .* b[t]')
        Cb = C[block(t), block(t)] * b[t] .- b[t]
        gb = Cb .* mt'
        for q in 1:s.L
            q == t && continue
            m = t < q ? over(t, q) : permutedims(over(q, t))
            S[block(t), block(q)] .= b[t] * m * b[q]'
            gb .+= C[block(t), block(q)] * b[q] * m'
        end
        at(g[:b], t) .-= gb
    end
    if s.kind == :switching
        D = coupling(s, θ)
        gD = D * (C * S * C)                                   # -½ C S C is ∂/∂J, and J = I + D'D
        for t in 1:s.L-1
            at(g[:F], t) .-= gD[block(t), block(t)]
            at(g[:R], t) .+= gD[block(t), block(t + 1)]
        end
    end
    return (value, g)
end

"Adam with a falling step. With `batch`, on random strings; keeps the best parameters on the validation strings."
function fit(s, X, w, rng; steps, rate = 0.1, batch = nothing, validation = nothing)
    θ = init(s, rng)
    m, v = Dict(k => zero(a) for (k, a) in θ), Dict(k => zero(a) for (k, a) in θ)
    best, kept = Inf, deepcopy(θ)
    for i in 1:steps
        idx = batch === nothing ? axes(X, 2) : rand(rng, axes(X, 2), batch)
        ww = batch === nothing ? w : fill(1 / batch, batch)
        _, g = loss(s, θ, X[:, idx], ww)
        lr = rate * 0.03^(i / steps)
        for k in keys(θ)
            m[k] .= 0.9 .* m[k] .+ 0.1 .* g[k]
            v[k] .= 0.99 .* v[k] .+ 0.01 .* g[k] .^ 2
            θ[k] .-= lr .* (m[k] ./ (1 - 0.9^i)) ./ (sqrt.(v[k] ./ (1 - 0.99^i)) .+ 1e-10)
        end
        if i % 50 == 0 || i == steps
            e = validation === nothing ? first(loss(s, θ, X, w)) : nll(s, θ, validation)
            e < best && ((best, kept) = (e, deepcopy(θ)))
        end
    end
    return (best, kept)
end
law(s, θ) = (assignment_law(s, tables(s, θ)[1:2]...), emissions(s, θ))
nll(s, θ, X) = -mean(log.(probabilities(s, law(s, θ)..., X)))

# ── queries ──────────────────────────────────────────────────────────────────────────────────────
"p(x_t = v | given tokens) for every string: V × strings."
function conditional(prob, X, V, t, given)
    Y = [i in given ? X[i, j] : 0 for i in axes(X, 1), j in axes(X, 2)]
    q = reduce(hcat, [(Z = copy(Y); Z[t, :] .= v; prob(Z)) for v in 1:V])'
    return q ./ sum(q; dims = 1)
end
"The last token from those before it, the first from those after it, the middle one from all others."
queries(L) = ((L, 1:L-1), (1, 2:L), ((L + 1) ÷ 2, setdiff(1:L, (L + 1) ÷ 2)))
function query_losses(prob, X, w, V)
    return map(queries(size(X, 1))) do (t, given)
        q = conditional(prob, X, V, t, given)
        -sum(w[j] * log(q[X[t, j], j]) for j in axes(X, 2))
    end
end
"""
Expected calibration error of the most probable token over the three queries. Ten bins of about equal count; equal
confidences stay in one bin, so the value does not depend on the order of the strings.
"""
function calibration(prob, X, V)
    confidence, right = Float64[], Bool[]
    for (t, given) in queries(size(X, 1))
        q = conditional(prob, X, V, t, given)
        for j in axes(X, 2)
            c, v = findmax(view(q, :, j))
            push!(confidence, c); push!(right, v == X[t, j])
        end
    end
    order, error, from = sortperm(confidence), 0.0, 1
    N = length(order)
    while from <= N
        to = min(N, from + cld(N, 10) - 1)
        while to < N && confidence[order[to+1]] - confidence[order[to]] < 1e-9
            to += 1
        end
        p = order[from:to]
        error += length(p) / N * abs(mean(confidence[p]) - mean(right[p]))
        from = to + 1
    end
    return error
end

"First-order Markov model with add-α counts. Missing tokens are summed out along the chain."
function bigram(X, w, V, shared, α)
    L = size(X, 1)
    start = fill(α, V)
    T = [fill(α, V, V) for _ in 1:(shared ? 1 : L - 1)]
    for j in axes(X, 2)
        start[X[1, j]] += w[j]
        foreach(t -> T[shared ? 1 : t][X[t, j], X[t+1, j]] += w[j], 1:L-1)
    end
    start ./= sum(start)
    foreach(M -> M ./= sum(M; dims = 2), T)
    return function (Y)
        map(eachcol(Y)) do y
            f = [y[1] in (0, v) ? start[v] : 0.0 for v in 1:V]
            for t in 2:L
                f = (T[shared ? 1 : t-1]' * f) .* (y[t] == 0 ? ones(V) : (1:V .== y[t]))
            end
            sum(f)
        end
    end
end

strings(V, L) = reduce(hcat, [collect(x) for x in vec(collect(Iterators.product(ntuple(_ -> 1:V, L)...)))])

# ── 1. checks ────────────────────────────────────────────────────────────────────────────────────
function checks(rng)
    worst = zeros(4)
    for kind in (:switching, :independent, :categorical), shared in (true, false)
        s = Spec(kind, 3, 2, 4, 2, shared)
        θ = init(s, rng)
        P, E = law(s, θ)
        if kind != :categorical                                # against the integral over h, assignment by assignment
            b, D = offsets(s, θ), coupling(s, θ)
            J = I + D' * D
            logp = map(CartesianIndices(P)) do k
                β = reduce(vcat, [b[t][:, k[t]] for t in 1:s.L])
                h = cholesky(Symmetric(J)) \ β
                sum(θ[:u][k[t], t] for t in 1:s.L) - (sum(abs2, h - β) + sum(abs2, D * h)) / 2
            end
            q = exp.(logp .- maximum(logp))
            worst[1] = max(worst[1], maximum(abs, q ./ sum(q) .- P))
        end
        if kind == :categorical                                # as a switching chain with n = 2K, see the note
            c = Spec(:switching, 3, 6, 4, 2, shared)
            pairs3 = size(θ[:w], 3)
            Q = shared ? 1 : 4
            b = zeros(6, 3, Q)
            for t in 1:Q                                       # in-features: rows of w before t; out-features: the switch
                b[1:3, :, t] .= t == 1 && !shared ? 0.0 : θ[:w][:, :, shared ? 1 : t-1]
                b[4:6, :, t] .= [i == k for i in 1:3, k in 1:3]
            end
            F, R = zeros(6, 6, pairs3), zeros(6, 6, pairs3)
            foreach(i -> (F[i, 3+i, :] .= 1; R[i, i, :] .= 1), 1:3)
            # J⁻¹ couples the two features with 1/3 and leaves 2/3 on each: rescale, and take the self terms out of u
            b[1:3, :, :] .*= 3
            u = copy(θ[:u])
            for t in 1:4, k in 1:3
                v = b[:, k, shared ? 1 : t]
                u[k, t] += ((t > 1 ? 1 / 3 : 0) * sum(abs2, v[1:3]) + (t < 4 ? 1 / 3 : 0) * sum(abs2, v[4:6])) / 2
            end
            other, _ = law(c, Dict{Symbol,Array{Float64}}(:u => u, :e => θ[:e], :b => b, :F => F, :R => R))
            worst[4] = max(worst[4], maximum(abs, other .- P))
        end
        X = strings(2, 4)
        w = rand(rng, 16); w ./= sum(w)
        _, g = loss(s, θ, X, w)
        for (k, a) in θ, i in eachindex(a)
            old = a[i]
            a[i] = old + 1e-5; up = first(loss(s, θ, X, w))
            a[i] = old - 1e-5; down = first(loss(s, θ, X, w))
            a[i] = old
            worst[2] = max(worst[2], abs((up - down) / 2e-5 - g[k][i]))
        end
        prob(Y) = probabilities(s, P, E, Y)
        full = prob(X)
        for t in 1:4, m in 0:15                                # every set of given tokens, by summing over whole strings
            given = [i for i in 1:4 if i != t && isodd(m >> (i - 1))]
            q = conditional(prob, X, 2, t, given)
            for j in axes(X, 2)
                same = [all(X[i, l] == X[i, j] for i in given) for l in 1:16]
                worst[3] = max(worst[3], abs(sum(full[same .& (X[t, :] .== 1)]) / sum(full[same]) - q[1, j]))
            end
        end
    end
    @assert worst[1] < 1e-12 && worst[2] < 1e-7 && worst[3] < 1e-12 && worst[4] < 1e-12
    @printf("1. largest deviations: integral over h %.1e, gradient %.1e, conditionals %.1e, categorical chain as a switching chain %.1e\n", worst...)
end

# ── 2. copy and parity ───────────────────────────────────────────────────────────────────────────
"""
Even parity written down by hand, with K = 4 switches k = (π, x): the parity π so far and the bit x. A step is allowed
if π_t = π_{t+1} ⊕ x_{t+1}, a product of one sign of each switch. The latent of the switching chain carries both signs.
"""
function by_hand(kind, L)
    parity, bit = [0, 1, 0, 1], [0, 0, 1, 1]
    σ, before = 1 .- 2 .* parity, 1 .- 2 .* xor.(parity, bit)
    u = zeros(4, L)
    u[:, 1] .+= 40 .* before
    u[:, L] .+= 40 .* σ
    θ = Dict{Symbol,Array{Float64}}(:u => u, :e => repeat([20.0 .* (bit .== 0)'; 20.0 .* (bit .== 1)'], 1, 1, L))
    if kind == :categorical
        θ[:w] = repeat(18.0 .* σ .* before', 1, 1, L - 1)
    else
        θ[:b] = repeat(6.0 .* [before'; σ'], 1, 1, L)
        θ[:F] = repeat([0.0 10; 0 0], 1, 1, L - 1)
        θ[:R] = repeat([10.0 0; 0 0], 1, 1, L - 1)
    end
    return θ
end

function binary()
    println("2. strings of 6 bits, the exact law as training data: excess log loss in nats")
    println("   whole string | last from the others, first from the others, middle from the others | parameters | largest table that elimination needs")
    L = 6
    X = strings(2, L)
    seeds = 1:(SMOKE ? 2 : 6)
    for (name, keep) in (("copy", x -> x[1] == x[L]), ("parity", x -> iseven(sum(x))))
        w = [keep(x) ? 1.0 : 0.0 for x in eachcol(X)]
        w ./= sum(w)
        entropy = -sum(p -> p > 0 ? p * log(p) : 0.0, w)
        # entropies of the three queries under the law itself
        lookup(Y) = [sum(w[l] for l in axes(X, 2) if all(y[i] in (0, X[i, l]) for i in 1:L); init = 0.0) for y in eachcol(Y)]
        Z, wz = X[:, w .> 0], w[w .> 0]
        floor3 = query_losses(lookup, Z, wz, 2)
        row(label, total, prob, n, table) = @printf("   %-7s %-22s %.4f | %.4f %.4f %.4f | %3d | %d\n", name, label, total - entropy,
                                                     (query_losses(prob, Z, wz, 2) .- floor3)..., n, table)
        two = bigram(X, w, 2, false, 0.0)
        row("bigram", -dot(wz, log.(two(Z))), two, 1 + 2 * (L - 1), 4)
        for (label, kind, K, n) in (("independent K=4", :independent, 4, 2), ("switching K=2 n=1", :switching, 2, 1),
                                    ("switching K=2 n=2", :switching, 2, 2), ("switching K=4 n=1", :switching, 4, 1),
                                    ("switching K=4 n=2", :switching, 4, 2), ("categorical K=2", :categorical, 2, 0),
                                    ("categorical K=4", :categorical, 4, 0))
            s = Spec(kind, K, n, L, 2, false)
            runs = fetch.([Threads.@spawn fit(s, Z, wz, Xoshiro(q); steps = SMOKE ? 50 : 800) for q in seeds])
            e, θ = argmin(first, runs)
            P, E = law(s, θ)
            row(label, e, Y -> probabilities(s, P, E, Y), count_parameters(s, θ), kind == :switching ? K^L : kind == :categorical ? K^2 : K)
            if name == "parity" && K == 4 && n in (0, 2) && kind != :independent
                Q, D = law(s, by_hand(kind, L))
                hand = Y -> probabilities(s, Q, D, Y)
                @assert -dot(wz, log.(hand(Z))) - entropy < 1e-6
                row("  the same, by hand", -dot(wz, log.(hand(Z))), hand, count_parameters(s, θ), kind == :switching ? K^L : K^2)
            end
            println("           excess of all starts: ", join([string(round(first(r) - entropy; digits = 3)) for r in sort(runs; by = first)], " "))
        end
    end
end

# ── 3. characters ────────────────────────────────────────────────────────────────────────────────
function characters()
    text = lowercase(read(joinpath(@__DIR__, "data", "prose.txt"), String))
    text = replace(text, r"[^a-z]+" => " ")
    tokens = [c == ' ' ? 27 : c - 'a' + 1 for c in text]
    L, V = 5, 27
    windows(r) = reduce(hcat, [tokens[i:i+L-1] for i in first(r):last(r)-L+1])
    N = length(tokens)
    cuts = round.(Int, N .* (0.7, 0.85))
    train, valid, test = windows(1:cuts[1]), windows(cuts[1]+1:cuts[2]), windows(cuts[2]+1:N)
    @printf("3. prose as %d characters of 27, windows of %d: %d for training, %d for validation, %d for the test\n",
            N, L, size(train, 2), size(valid, 2), size(test, 2))
    println("   test log loss in nats per character: whole window | last, first, middle | calibration error | training loss | parameters | largest table that elimination needs")
    wt = fill(1 / size(test, 2), size(test, 2))
    full(prob, Y) = -mean(log.(prob(Y))) / L
    function row(label, prob, n, table)
        @printf("   %-24s %.3f | %.3f %.3f %.3f | %.3f | %.3f | %4d | %d\n", label, full(prob, test), query_losses(prob, test, wt, V)...,
                calibration(prob, test, V), full(prob, train), n, table)
    end
    one = ones(size(train, 2))
    for (label, make) in (("unigram", α -> (c = [α + count(==(v), tokens[1:cuts[1]]) for v in 1:V]; c ./= sum(c);
                                            Y -> [prod(y == 0 ? 1.0 : c[y] for y in col) for col in eachcol(Y)])),
                          ("bigram", α -> bigram(train, one, V, true, α)))
        prob = argmin(p -> full(p, valid), [make(α) for α in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)])
        row(label, prob, label == "unigram" ? V - 1 : (V - 1) * (V + 1), label == "unigram" ? V : V^2)
    end
    specs = SMOKE ? [(:switching, 3, 1), (:categorical, 3, 0)] :
            [(:independent, 6, 2), (:switching, 4, 2), (:categorical, 4, 0), (:switching, 6, 1), (:switching, 6, 3), (:categorical, 6, 0)]
    seeds = 1:(SMOKE ? 1 : 6)
    jobs = [(c, q) for c in specs for q in seeds]
    runs = fetch.([Threads.@spawn (s = Spec(kind, K, n, L, V, true);
                                   (s, fit(s, train, nothing, Xoshiro(q); steps = SMOKE ? 50 : 1000, batch = 256, validation = valid)...))
                   for ((kind, K, n), q) in jobs])
    for c in specs
        mine = [r for (r, (d, _)) in zip(runs, jobs) if d == c]
        s, _, θ = argmin(r -> r[2], mine)                      # the start with the best validation loss
        P, E = law(s, θ)
        row("$(s.kind) K=$(s.K)" * (s.kind == :switching ? " n=$(s.n)" : ""), Y -> probabilities(s, P, E, Y), count_parameters(s, θ),
            s.kind == :switching ? s.K^L : s.kind == :categorical ? s.K^2 : s.K)
        println("           test loss of all starts: ", join([string(round(nll(s, r[3], test) / L; digits = 3)) for r in mine], " "))
    end
end

function main()
    BLAS.set_num_threads(1)
    checks(Xoshiro(1))
    binary()
    characters()
end
main()
