# F16: exact samples from a Gaussian overlay with several switches.
#
# Constraints i = 1…m on variables z ∈ ℝⁿ, each with its own switch k_i, prior w_i and unit noise:
#     p(k, z) ∝ Π_i w_i(k_i) exp(-½ |A_i z - b_i(k_i)|²).
# Clamp z_C = c and write B for the columns of the free variables, d(k) for the offsets that remain. If B has full column
# rank, then with P = I - B B⁺ (RQ-008, last section)
#     p(k | c) ∝ Π_i w_i(k_i) exp(-½ |P d(k)|²),    z_F | k, c ~ N(B⁺ d(k), (B'B)⁻¹).
# The first is a pairwise model of the switches: it is solved and sampled by elimination. The second is sampled by a least
# squares solve with noise on the right-hand side.
#
# 1. Every clamp of small random graphs, against a reference that integrates z for each assignment by itself. Next to it
#    two wrong ways to choose the switches: from their priors, and the most probable assignment.
# 2. Three cases with known answers: two signs, a cycle that cannot close, and a graph without an anchor.
# 3. Samples of z against the exact moments.
# 4. Tables and times on a chain, with no variable clamped and with every third one clamped.
#   julia -t 4 bench/overlay_sampling.jl     (standard library only; LENTICULUM_SMOKE=true: smaller)
using LinearAlgebra: BLAS, I, Symmetric, cholesky, dot, logdet, norm, qr, svdvals
using Printf: @printf
using Random: Xoshiro
using Statistics: cov, mean, median

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

struct Overlay
    A::Vector{Matrix{Float64}}                                 # rows of constraint i, over all variables
    b::Vector{Matrix{Float64}}                                 # its offsets, one column per outcome
    logw::Vector{Vector{Float64}}
end
outcomes(M) = Tuple(length.(M.logw))
"The free columns and, for each constraint, its offsets after the clamp."
function clamped(M, free, zc)
    fixed = setdiff(axes(M.A[1], 2), free)
    return (reduce(vcat, M.A)[:, free], [b .- A[:, fixed] * zc for (A, b) in zip(M.A, M.b)])
end
struct Deficient <: Exception end

# ── the reference: one Gaussian integral per assignment, from the energy as it is written ────────
function reference(M, free, zc)
    B, d = clamped(M, free, zc)
    n = length(free)
    logZ = zeros(outcomes(M))
    means = zeros(n, length(logZ))
    J = Symmetric(B' * B)
    n > 0 && minimum(svdvals(B)) < 1e-9 && throw(Deficient())
    F = n > 0 ? cholesky(J) : nothing
    for (a, k) in enumerate(CartesianIndices(logZ))
        r = reduce(vcat, [d[i][:, k[i]] for i in eachindex(d)])
        h = B' * r
        logZ[k] = sum(M.logw[i][k[i]] for i in eachindex(d)) - dot(r, r) / 2
        if n > 0
            means[:, a] = F \ h
            logZ[k] += dot(h, means[:, a]) / 2 - logdet(F) / 2 + n * log(2π) / 2
        end
    end
    p = exp.(logZ .- maximum(logZ))
    return (p ./ sum(p), means, n > 0 ? inv(F) : zeros(0, 0))
end
"Mean and covariance of the mixture with weights p."
function moments(p, means, C)
    μ = means * vec(p)
    return (μ, C + (means .- μ) * (vec(p) .* (means .- μ)'))
end

# ── projection and elimination ───────────────────────────────────────────────────────────────────
struct Table
    vars::Vector{Int}                                          # sorted
    values::Array{Float64}
end
struct Routed
    solve::Matrix{Float64}                                     # B⁺, by QR
    d::Vector{Matrix{Float64}}
    order::Vector{Int}
    buckets::Vector{Table}                                     # the joint table when a switch is eliminated
    edges::Int
    largest::Int
end
function multiply(tables, sizes)
    vars = sort(unique(reduce(vcat, [t.vars for t in tables])))
    out = zeros(Tuple(sizes[vars]))
    for t in tables
        out .+= reshape(t.values, Tuple(v in t.vars ? sizes[v] : 1 for v in vars))
    end
    return Table(vars, out)
end
function route(M, free, zc)
    B, d = clamped(M, free, zc)
    rows = cumsum([0; size.(d, 1)])
    block(i) = rows[i]+1:rows[i+1]
    n, N = length(free), rows[end]
    N < n && throw(Deficient())
    if n > 0
        F = qr(B)
        minimum(svdvals(F.R)) < 1e-9 && throw(Deficient())
        Q = Matrix(F.Q)
        solve = F.R \ Q'
    else
        Q, solve = zeros(N, 0), zeros(0, N)
    end
    # centred offsets: outcome 1 is the reference, its offset is common to all assignments
    base = reduce(vcat, [b[:, 1] for b in d])
    base -= Q * (Q' * base)
    e = [b .- b[:, 1] for b in d]
    m, sizes = length(d), collect(outcomes(M))
    P = I - Q * Q'
    project(i, j) = P[block(i), block(j)]
    tables = Table[]
    for i in 1:m
        self = project(i, i)
        push!(tables, Table([i], [M.logw[i][k] - dot(e[i][:, k], base[block(i)]) - dot(e[i][:, k], self * e[i][:, k]) / 2
                                  for k in 1:sizes[i]]))
    end
    edges = 0
    for i in 1:m, j in i+1:m
        cross = e[i]' * project(i, j) * e[j]
        # dropped only if it is rounding next to the offsets and changes no log weight by more than 1e-12
        maximum(abs, cross) <= min(1e-12, 1e-13 * norm(e[i]) * norm(e[j])) && continue
        edges += 1
        push!(tables, Table([i, j], -cross))
    end
    order, buckets, left = Int[], Table[], collect(1:m)
    while !isempty(left)                                       # next the switch with the smallest joint table
        near(v) = unique(reduce(vcat, [t.vars for t in tables if v in t.vars]))
        v = argmin(v -> prod(sizes[near(v)]), left)
        joint = multiply([t for t in tables if v in t.vars], sizes)
        tables = [t for t in tables if !(v in t.vars)]
        push!(order, v); push!(buckets, joint)
        setdiff!(left, v)
        axis = findfirst(==(v), joint.vars)
        top = maximum(joint.values; dims = axis)
        out = dropdims(top .+ log.(sum(exp.(joint.values .- top); dims = axis)); dims = axis)
        length(joint.vars) > 1 && push!(tables, Table(setdiff(joint.vars, v), out))
    end
    return Routed(solve, d, order, buckets, edges, maximum(t -> length(t.values), buckets))
end
"Conditional law of the switch eliminated at `step`, given the switches eliminated after it."
function conditional(R, step, k)
    t, v = R.buckets[step], R.order[step]
    q = t.values[(u == v ? Colon() : k[u] for u in t.vars)...]
    q = exp.(q .- maximum(q))
    return q ./ sum(q)
end
function law(R, sizes)
    p = ones(sizes)
    for k in CartesianIndices(p), step in eachindex(R.order)
        p[k] *= conditional(R, step, k)[k[R.order[step]]]
    end
    return p
end
function draw(R, rng)
    k = ones(Int, length(R.order))
    for step in reverse(eachindex(R.order))
        q = conditional(R, step, k)
        k[R.order[step]] = min(searchsortedfirst(cumsum(q), rand(rng)), length(q))
    end
    d = reduce(vcat, [R.d[i][:, k[i]] for i in eachindex(k)])
    return (k, R.solve * (d .+ randn(rng, length(d))))         # noise on the right-hand side, then least squares
end

# ── graphs ───────────────────────────────────────────────────────────────────────────────────────
"m constraints between two variables each, with 2 or 3 outcomes, and one fixed row on every variable."
function random_graph(rng, n, m)
    A, b, logw = Matrix{Float64}[], Matrix{Float64}[], Vector{Float64}[]
    for i in 1:m
        rows, K = rand(rng, 1:2), rand(rng, 2:3)
        a = zeros(rows, n)
        u = i < n ? i : rand(rng, 1:n)                         # the first ones form a chain, so the graph is connected
        v = i < n ? i + 1 : rand(rng, setdiff(1:n, u))
        a[:, [u, v]] .= randn(rng, rows, 2)
        push!(A, a); push!(b, 1.5 .* randn(rng, rows, K)); push!(logw, log.(0.2 .+ rand(rng, K)))
    end
    push!(A, Matrix(0.5I, n, n)); push!(b, zeros(n, 1)); push!(logw, [0.0])
    return Overlay(A, b, logw)
end
prior(M) = (p = [exp(sum(M.logw[i][k[i]] for i in eachindex(M.logw))) for k in CartesianIndices(outcomes(M))]; p ./ sum(p))
hard(p) = (q = zero(p); q[argmax(p)] = 1; q)
tv(p, q) = sum(abs, p .- q) / 2

# ── 1. all clamps ────────────────────────────────────────────────────────────────────────────────
function all_clamps(seed)
    rng = Xoshiro(seed)
    n, m = rand(rng, 3:4), rand(rng, 4:5)
    M = random_graph(rng, n, m)
    out = NamedTuple[]
    for mask in 0:2^n-1
        free = [v for v in 1:n if !isodd(mask >> (v - 1))]
        zc = randn(rng, n - length(free))
        p, means, C = reference(M, free, zc)
        R = route(M, free, zc)
        q = law(R, size(p))
        solved = reduce(hcat, [R.solve * reduce(vcat, [R.d[i][:, k[i]] for i in eachindex(R.d)]) for k in vec(collect(CartesianIndices(p)))])
        exact = max(maximum(abs, solved .- means; init = 0.0), maximum(abs, R.solve * R.solve' .- C; init = 0.0))
        μ, Σ = moments(p, means, C)
        wrong = map((prior(M), hard(p))) do w
            a, V = moments(w, means, C)
            (tv = tv(p, w), mean = maximum(abs.(a .- μ) ./ sqrt.([Σ[i, i] for i in eachindex(μ)]); init = 0.0),
             variance = isempty(μ) ? 1.0 : median([V[i, i] / Σ[i, i] for i in eachindex(μ)]))
        end
        push!(out, (; free = length(free), tv = tv(p, q), exact, wrong, R.edges, R.largest, all = length(p)))
    end
    return out
end

# ── 2. known answers ─────────────────────────────────────────────────────────────────────────────
function known()
    sign = [-1.0 1.0]
    half = log.([0.5, 0.5])
    two = Overlay([[1.0;;], [1.0;;]], [sign, sign], [half, half])
    agree(p) = p[1, 1] + p[2, 2]
    p, q = law(route(two, [1], Float64[]), (2, 2)), law(route(two, Int[], [0.0]), (2, 2))
    @assert agree(p) ≈ 1 / (1 + exp(-1)) && all(≈(0.25), q)
    @printf("2. two signs: agreement %.4f with z free (1/(1+e⁻¹)), %.4f with z = 0; from the priors 0.5000 in both\n", agree(p), agree(q))
    # small offsets still interact
    small = Overlay([[1.0;;], [1.0;;]], [[0.0 1e-5], [0.0 1e-5]], [half, half])
    R = route(small, [1], Float64[])
    @assert R.edges == 1 && tv(law(R, (2, 2)), reference(small, [1], Float64[])[1]) < 1e-15
    large = Overlay([[1.0;;], [1e-14;;]], [[0.0 1e7], [0.0 1e7]], [[0.0, 0.0], [0.0, 5e13]])
    @assert route(large, [1], Float64[]).edges == 1               # small next to the offsets, but not for the weights
    # z₁ - z₂ = ±1, z₂ - z₃ = ±1, z₃ - z₁ = ±1: the sum of three signs is never 0
    A = [[1.0 -1 0], [0.0 1 -1], [-1.0 0 1]]
    anchor = Overlay([A; [[1.0 0 0]]], [sign, sign, sign, [0.0;;]], [half, half, half, [0.0]])
    p = law(route(anchor, 1:3, Float64[]), (2, 2, 2, 1))
    same = p[1, 1, 1, 1] + p[2, 2, 2, 1]
    @assert same ≈ 1 / (1 + 3exp(9 / 6 - 1 / 6))
    @printf("   cycle that cannot close: all signs equal with probability %.4f, from the priors 0.2500\n", same)
    loose = Overlay(A, [sign, sign, sign], [half, half, half])
    refused(f) = try f(); false catch e; e isa Deficient || rethrow(); true end
    @assert refused(() -> route(loose, 1:3, Float64[])) && refused(() -> reference(loose, 1:3, Float64[]))
    p, q = reference(loose, 2:3, [0.3])[1], law(route(loose, 2:3, [0.3]), (2, 2, 2))
    @assert tv(p, q) < 1e-12
    println("   the same cycle without an anchor: refused with every variable free, solved with one clamped")
end

# ── 3. samples ───────────────────────────────────────────────────────────────────────────────────
function sampled(seed, N)
    rng = Xoshiro(seed)
    M = random_graph(rng, 4, 5)
    zc = randn(rng, 1)
    p, means, C = reference(M, 2:4, zc)
    R = route(M, 2:4, zc)
    μ, Σ = moments(p, means, C)
    counts, Z = zeros(size(p)), zeros(3, N)
    draws = Xoshiro(1000 + seed)
    for s in 1:N
        k, z = draw(R, draws)
        counts[k...] += 1
        Z[:, s] = z
    end
    # deviations in standard errors; for the covariances the error is estimated from the samples
    X = Z .- μ
    e = [abs(mean(X[i, :])) / sqrt(Σ[i, i] / N) for i in 1:3]
    c = [(y = X[i, :] .* X[j, :]; abs(mean(y) - Σ[i, j]) / sqrt(cov(y) / N)) for i in 1:3 for j in i:3]
    noise = sum(sqrt.(2 .* p .* (1 .- p) ./ (π * N))) / 2      # expected total variation of N exact draws, normal approximation
    return (tv(p, counts ./ N), noise, maximum(e), maximum(c))
end

# ── 4. cost on a chain ───────────────────────────────────────────────────────────────────────────
function chain(m)
    row(t) = [v == t + 1 ? 1.0 : v == t ? -1.0 : 0.0 for _ in 1:1, v in 1:m+1]
    return Overlay([[row(t) for t in 1:m]; [Matrix(0.5I, m + 1, m + 1)]], [[[-1.0 1.0] for _ in 1:m]; [zeros(m + 1, 1)]],
                   [[log.([0.5, 0.5]) for _ in 1:m]; [[0.0]]])
end
best(f) = (f(); minimum(@elapsed(f()) for _ in 1:3))
function costs()
    println("4. chain z_{t+1} - z_t = ±1 with a weak row on every z: edges, largest table, ms of routing (QR and elimination),")
    println("   ms of the QR alone, ms of the enumeration of all assignments")
    for m in (SMOKE ? (3, 6) : (3, 6, 9, 12, 15)), every in (0, 3)
        M = chain(m)
        free = every == 0 ? collect(1:m+1) : [v for v in 1:m+1 if v % 3 != 1]
        zc = zeros(m + 1 - length(free))
        B = clamped(M, free, zc)[1]
        R = route(M, free, zc)
        full = m <= 12 ? string(round(1000best(() -> reference(M, free, zc)); sigdigits = 3)) : "not run"
        m <= 9 && @assert tv(reference(M, free, zc)[1], law(R, outcomes(M))) < 1e-10
        @printf("   m=%2d %-24s edges %3d of %3d | table %5d of %5d | %8.3f | %.3f | %s\n", m, every == 0 ? "all free" : "every third one clamped",
                R.edges, m * (m - 1) ÷ 2, R.largest, 2^m, 1000best(() -> route(M, free, zc)), 1000best(() -> qr(B)), full)
    end
end

function main()
    BLAS.set_num_threads(1)
    graphs = SMOKE ? 4 : 200
    rows = reduce(vcat, fetch.([Threads.@spawn all_clamps(s) for s in 1:graphs]))
    @assert maximum(r -> r.tv, rows) < 1e-11 && maximum(r -> r.exact, rows) < 1e-9
    @printf("1. %d random graphs, all %d clamps: largest total variation of the assignments %.1e, largest error of means and covariance %.1e\n",
            graphs, length(rows), maximum(r -> r.tv, rows), maximum(r -> r.exact, rows))
    println("   by the number of free variables: mean number of pairs of switches that interact | table / assignments, median |")
    println("   total variation, error of the mean in standard deviations, ratio of variances (medians): priors; most probable assignment")
    for f in 0:4
        s = [r for r in rows if r.free == f]
        isempty(s) && continue
        med(g) = median(g.(s))
        @printf("   %d free (%4d clamps): edges %.1f | %.2f | priors %.3f %.2f %s | most probable %.3f %.2f %s\n", f, length(s), mean(r -> r.edges, s),
                med(r -> r.largest / r.all), med(r -> r.wrong[1].tv), med(r -> r.wrong[1].mean), f == 0 ? "–" : string(round(med(r -> r.wrong[1].variance); digits = 2)),
                med(r -> r.wrong[2].tv), med(r -> r.wrong[2].mean), f == 0 ? "–" : string(round(med(r -> r.wrong[2].variance); digits = 2)))
    end
    @printf("   largest error of a mean over all clamps: priors %.2f, most probable %.2f standard deviations\n", maximum(r -> r.wrong[1].mean, rows), maximum(r -> r.wrong[2].mean, rows))
    known()
    N = SMOKE ? 2000 : 100_000
    s = fetch.([Threads.@spawn sampled(q, N) for q in 1:(SMOKE ? 2 : 12)])
    @printf("3. %d draws on each of %d graphs: total variation %.4f (about %.4f expected from exact draws); largest deviation of a mean %.1f and of a covariance %.1f standard errors, of %d and %d\n",
            N, length(s), mean(first, s), mean(x -> x[2], s), maximum(x -> x[3], s), maximum(x -> x[4], s), 3length(s), 6length(s))
    @assert SMOKE || maximum(x -> max(x[3], x[4]), s) < 4.5
    costs()
end
main()
