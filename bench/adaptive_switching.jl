# F63: a budget for the components that appear when switching quadratics are composed again and again.
#
# A link is x' = a_s x + b_s + noise of variance q_s with its own switch s of weight p_s, so its energy is a soft switch of two quadratics
# with curvatures of their own. Composing T links gives 2^T quadratics. All states are scalars. The message after each link (and its evidence) is
# reduced, the last one is not. The reference is the message with all components.
#
# QUESTION. At an equal number of components kept over the run, does a rule guided by the bound of V128 ("Errors of Approximate Elimination", §3) lose
# fewer minority answers than merging by moments as the library does it (Runnalls' cost), and does what it reports show the losses?
#
# An ANSWER is a mode of the exact law of the last state with its basin; two modes count as one if the density between them stays above half the lower one.
# Answers below a mass of 0.001 are not counted; at most 0.2 makes a MINORITY answer. An answer is LOST if the reduced run gives its basin less than half of its mass, and UNSEEN if in addition the
# report of the run is smaller than the mass that went missing.
#
# CRITERION (written before the full run). A rule HOLDS if in every family at the largest depth and for every budget of 2, 4 and 8 per message
#   (i)   it loses at most as many answers as `merge`, and fewer in at least half of the cells in which `merge` loses any;
#   (ii)  its median error (total variation of the last state) is at most 1.1 times that of `merge`;
#   (iii) no loss is unseen by the report that it can compute itself.
# The cases are drawn until the exact law has a minority answer, since most laws after many links have a single mode; no rule is run for that.
# Run time is reported beside it, against the enumeration. Only for a rule that holds is a change of the library considered.
#
# RULES. Fixed: K components after each reduction.
#   prune     drop the lightest                          merge     merge the pair with the smallest Runnalls cost (`reduce_mixture`)
#   change    the smallest change δ on events, over all merges and the dropping of the lightest component
#   nearest   merge the pair with the smallest δ / (weight of the lighter one): a light component counts as much as a heavy one
# Adaptive (+): the same actions, but a reduction goes on while the cost of the next action is below one threshold for the whole run. The threshold is the smallest
# one (bisection, whole runs) that keeps no more components in total than the fixed rules. So a message where merging is expensive is split further and others less.
#   merge+    Runnalls' cost / mass of the message       nearest+  as above
#   bound+    B δ, the term of the bound of V128, with the cheap B below
#   ahead+    the change weighted with the likelihood of the later evidence, by enumeration on a grid (not valid outside it): no usable method, it shows what knowing the evidence would give
#
# CURVATURE is the second derivative of the energy -log p at the modes that are not lost, divided by the exact one. EVIDENCE KEPT is Ẑ / Z: below 1 if mass was dropped.
#
# REPORTS. `local`: the sum of δ / mass of the message, known at once. `bound`: Σ B_t δ_t / Ẑ. Here B_t is the product over the later observations of
# Σ_s p_s (2π(q_s + r))^(-1/2): given the switches and the earlier data an observation is Gaussian with a variance of at least q_s + r. No enumeration is needed.
#
#   julia -t auto bench/adaptive_switching.jl [seed]     (about 3 min with 4 threads; standard libraries only; LENTICULUM_SMOKE=true: a few small cases)
using Printf: @printf
using Random: Xoshiro
using Statistics: median, quantile

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const SEED = isempty(ARGS) ? 63_000 : parse(Int, ARGS[1])
const TOL = 1e-3                        # allowance for the quadrature of the error and of δ

struct Comp
    w::Float64; m::Float64; v::Float64
end
struct Link
    p::NTuple{2,Float64}; a::NTuple{2,Float64}; b::NTuple{2,Float64}; q::NTuple{2,Float64}
end
"`data[t] = (y, r)`: an observation of the state after link `t`; r = Inf: none."
struct Chain
    links::Vector{Link}; data::Vector{Tuple{Float64,Float64}}; v0::Float64
end
"A complete binary tree; `links[n]` leads from node n to its parent n ÷ 2, the leaves have N(0, v0), and the last state is at node 1."
struct Tree
    links::Vector{Link}; leaves::Int; v0::Float64
end

gauss(x, m, v) = exp(-(x - m)^2 / 2v) / sqrt(2π * v)
mass(M) = sum(k -> k.w, M)
through(M, l::Link) = [Comp(k.w * l.p[s], l.a[s] * k.m + l.b[s], l.a[s]^2 * k.v + l.q[s]) for k in M for s in 1:2]
function observe(k::Comp, y, r)
    isinf(r) && return k
    S = k.v + r
    return Comp(k.w * gauss(y, k.m, S), k.m + k.v / S * (y - k.m), k.v * r / S)
end
product(M, N) = [(S = j.v + k.v; Comp(j.w * k.w * gauss(j.m, k.m, S), (j.m * k.v + k.m * j.v) / S, j.v * k.v / S)) for j in M for k in N]
function pair(j, k)
    w = j.w + k.w; w == 0 && return Comp(0.0, j.m, j.v)
    m = (j.w * j.m + k.w * k.m) / w
    return Comp(w, m, (j.w * (j.v + (j.m - m)^2) + k.w * (k.v + (k.m - m)^2)) / w)
end
runnalls(j, k) = (n = pair(j, k); max(0.0, (n.w * log(n.v) - j.w * log(j.v) - k.w * log(k.v)) / 2))

"""
The larger of the positive and the negative part of what merging `j` and `k` changes, weighted with `f`: for f = 1 the largest change on an event.
`fine` intervals per smallest standard deviation.
"""
function change(j, k, f = Returns(1.0); fine = 4)
    (j.w == 0 || k.w == 0) && return 0.0
    n = pair(j, k); σ = sqrt(min(j.v, k.v)); h = σ / fine
    lo = min(j.m - 6sqrt(j.v), k.m - 6sqrt(k.v), n.m - 6sqrt(n.v)); hi = max(j.m + 6sqrt(j.v), k.m + 6sqrt(k.v), n.m + 6sqrt(n.v))
    N = ceil(Int, (hi - lo) / h); up = down = 0.0
    for i in 0:N
        x = lo + i * h; d = (j.w * gauss(x, j.m, j.v) + k.w * gauss(x, k.m, k.v) - n.w * gauss(x, n.m, n.v)) * f(x)
        d > 0 ? (up += d) : (down -= d)
    end
    return h * max(up, down)
end
weighted(k, f) = (σ = sqrt(k.v); σ / 4 * sum(i -> k.w * gauss(k.m + i * σ / 4, k.m, k.v) * f(k.m + i * σ / 4), -24:24))

# --- the reductions ---------------------------------------------------------------------------------------

"""
Reduce `M` by `rule`: to `K` components, or, if `τ` is given, while the next action costs at most `τ` and more than one component is left. `f` is the weight of a change.
Returns the message and, with `report`, δ: the sum of the changes on events (unweighted) by the actions taken.
"""
function reduction(M, rule, K; τ = nothing, f = Returns(1.0), report = true)
    M = copy(M); δ = 0.0; Z = mass(M); n = length(M)
    go(c) = τ === nothing ? length(M) > K : length(M) > 1 && c <= τ
    (τ === nothing && n <= K) && return M, 0.0
    if rule === :prune
        sort!(M; by = k -> -k.w)
        while go(M[end].w)
            δ += pop!(M).w
        end
        return M, δ
    end
    action(j, k) = rule === :merge ? runnalls(j, k) / Z : rule === :nearest ? (j.w == 0 || k.w == 0 ? 0.0 : change(j, k) / min(j.w, k.w)) : change(j, k, f)
    C = fill(Inf, n, n)                                    # costs of the merges, C[i, j] with i < j
    for j in 2:n, i in 1:j-1
        C[i, j] = action(M[i], M[j])
    end
    drops = rule === :change ? [weighted(k, f) for k in M] : Float64[]
    while true
        n = length(M); n > 1 || break
        best = Inf; bi = bj = 0
        for j in 2:n, i in 1:j-1
            C[i, j] < best && ((best, bi, bj) = (C[i, j], i, j))
        end
        drop = 0
        if rule === :change
            d = argmin(drops); drops[d] <= best && ((best, drop) = (drops[d], d))
        end
        go(best) || break
        gone = drop > 0 ? drop : bj
        if drop > 0
            δ += M[drop].w
        else
            report && (δ += change(M[bi], M[bj]; fine = 10))
            M[bi] = pair(M[bi], M[bj])
        end
        keep = [1:gone-1; gone+1:n]; M = M[keep]; C = C[keep, keep]; rule === :change && (drops = drops[keep])
        if drop == 0                                       # bi < bj, so it keeps its place
            for i in eachindex(M)
                i == bi || (C[min(i, bi), max(i, bi)] = action(M[i], M[bi]))
            end
            rule === :change && (drops[bi] = weighted(M[bi], f))
        end
    end
    return M, δ
end

# --- the two graphs as one list of reductions ------------------------------------------------------------------

peak(l::Link, r = 0.0) = sum(l.p[s] / sqrt(2π * (l.q[s] + r)) for s in 1:2)
sites(c::Chain) = length(c.links) - 1
sites(c::Tree) = c.leaves - 2                              # the nodes 2 … leaves-1
"The cheap B of every reduction."
factors(c::Chain) = [prod((isinf(c.data[i][2]) ? 1.0 : peak(c.links[i], c.data[i][2]) for i in t+1:length(c.links)); init = 1.0) for t in 1:sites(c)]
function factors(c::Tree)
    total = ones(2c.leaves - 1)                            # an upper bound of the mass at each node
    for n in c.leaves-1:-1:1
        total[n] = total[2n] * total[2n+1] * min(peak(c.links[2n]), peak(c.links[2n+1]))
    end
    B = ones(2c.leaves - 1)
    for n in 2:c.leaves-1
        B[n] = B[n÷2] * total[n⊻1] * peak(c.links[n⊻1])      # the message of the sibling has at most this density
    end
    return B[2:c.leaves-1]
end
"""
Run a graph; `act(M, i)` reduces the message at site `i` and returns it with its δ. Returns the last message, `local`, the δ at each site, the components kept, or `nothing` if more than `limit` are.
"""
function run(c::Chain, act; limit = typemax(Int))
    M = [Comp(1.0, 0.0, c.v0)]; loc = 0.0; δs = zeros(sites(c)); kept = Int[]
    for t in eachindex(c.links)
        M = through(M, c.links[t]); M = [observe(k, c.data[t]...) for k in M]
        t == length(c.links) && break
        Z = mass(M); M, δs[t] = act(M, t); loc += δs[t] / Z; push!(kept, length(M))
        sum(kept) + sites(c) - t > limit && return nothing
    end
    return (; M, loc, δs, kept)
end
function run(c::Tree, act; limit = typemax(Int))
    loc = 0.0; δs = zeros(sites(c)); kept = Int[]; at = Vector{Vector{Comp}}(undef, 2c.leaves - 1)
    for n in 2c.leaves-1:-1:1
        n >= c.leaves && (at[n] = [Comp(1.0, 0.0, c.v0)]; continue)
        M = product(through(at[2n], c.links[2n]), through(at[2n+1], c.links[2n+1]))
        n == 1 && return (; M, loc, δs, kept)
        Z = mass(M); at[n], δs[n-1] = act(M, n - 1); loc += δs[n-1] / Z; push!(kept, length(at[n]))
        sum(kept) + n - 2 > limit && return nothing
    end
end
exact(c) = run(c, (M, _) -> (M, 0.0)).M

interpolated(β, R, scale) = x -> (u = clamp((x + R) * scale, 0.0, length(β) - 1.001); i = unsafe_trunc(Int, u); @inbounds β[i+1] + (u - i) * (β[i+2] - β[i+1]))
"The exact likelihood of the data after each site as a function of the state there, on a grid, by enumeration of the later switches."
function lookahead(c::Chain)
    T = length(c.links); R = 5 + foldl((R, l) -> maximum(abs, l.a) * R + maximum(abs, l.b), c.links; init = 1.0); xs = range(-R, R; length = 4001)
    last_ = findlast(d -> isfinite(d[2]), c.data)
    return map(1:T-1) do t
        (last_ === nothing || last_ <= t) && return Returns(1.0)
        β = zeros(length(xs)); d = last_ - t
        for code in 0:2^d-1
            G, H, V = 1.0, 0.0, 0.0; A = B = C = 0.0; p = 1.0
            for i in 1:d
                l = c.links[t+i]; s = ((code >> (i - 1)) & 1) + 1; p *= l.p[s]
                G, H, V = l.a[s] * G, l.a[s] * H + l.b[s], l.a[s]^2 * V + l.q[s]; (y, r) = c.data[t+i]; isinf(r) && continue
                S = V + r; h = y - H; A += G^2 / S; B += G * h / S; C += h^2 / S; p /= sqrt(2π * S)
                G, H, V = G - V / S * G, H + V / S * h, V * r / S
            end
            @inbounds @simd for i in eachindex(β)
                x = xs[i]; β[i] += p * exp(-(A * x^2 - 2B * x + C) / 2)
            end
        end
        return interpolated(β, R, 1 / step(xs))
    end
end

const RULES = ["prune", "merge", "change", "nearest", "merge+", "nearest+", "bound+", "ahead+"]
"One run of a rule with the budget `K` per message. `B`: the cheap factors, `β`: the exact likelihoods, for `ahead+`."
function budgeted(c, name, K, B, β = nothing; report = true)
    rule = Dict("prune" => :prune, "merge" => :merge, "change" => :change, "nearest" => :nearest, "merge+" => :merge, "nearest+" => :nearest, "bound+" => :change, "ahead+" => :change)[name]
    endswith(name, "+") || return run(c, (M, i) -> reduction(M, rule, K; report))
    weight(i) = name == "ahead+" ? β[i] : name == "bound+" ? Returns(B[i]) : Returns(1.0)
    limit = sum(run(c, (M, i) -> reduction(M, :prune, K)).kept)      # what every fixed rule keeps: less than K per site where a message has fewer
    attempt(τ; report = false) = run(c, (M, i) -> reduction(M, rule, K; τ, f = weight(i), report); limit)
    # the threshold: between one that is surely small and one where the run fits; costs may have any scale
    hi = 1e3; while attempt(hi) === nothing; hi *= 1e3; end
    lo = hi * 1e-3; while lo > 1e-60 && attempt(lo) !== nothing; hi = lo; lo *= 1e-3; end
    for _ in 1:10
        mid = sqrt(lo * hi); attempt(mid) === nothing ? (lo = mid) : (hi = mid)
    end
    return attempt(hi; report)
end

# --- answers and errors ------------------------------------------------------------------------------------

density(M, xs) = (p = zeros(length(xs)); Z = mass(M); for k in M
    k.w < 1e-14Z && continue
    i = max(1, searchsortedfirst(xs, k.m - 9sqrt(k.v))):min(length(xs), searchsortedlast(xs, k.m + 9sqrt(k.v)))
    c, u = k.w / (Z * sqrt(2π * k.v)), 1 / 2k.v
    @inbounds @simd for j in i
        p[j] += c * exp(-(xs[j] - k.m)^2 * u)
    end
end; p)
"The second derivative of -log of the density at `x`."
function curvature(M, x)
    p = d = dd = 0.0
    top = maximum(k -> log(k.w) - (x - k.m)^2 / 2k.v, M)          # factored out: far from every component all densities underflow
    for k in M
        g = exp(log(k.w) - (x - k.m)^2 / 2k.v - top) / sqrt(k.v); u = (k.m - x) / k.v; p += g; d += g * u; dd += g * (u^2 - 1 / k.v)
    end
    return (d / p)^2 - dd / p
end
"Modes with their basins as ranges of the grid. Of two neighbours that are not separated by a valley below half the lower peak the higher one stays, lowest wiggles first."
function basins(p)
    peaks = [i for i in 2:length(p)-1 if p[i] > p[i-1] && p[i] >= p[i+1] && p[i] > 1e-9]
    valley(i, j) = (k = argmin(@view p[i:j]); i + k - 1)
    while length(peaks) > 1
        r = [p[valley(peaks[i], peaks[i+1])] / min(p[peaks[i]], p[peaks[i+1]]) for i in 1:length(peaks)-1]
        i = argmax(r); r[i] > 0.5 || break
        deleteat!(peaks, p[peaks[i]] >= p[peaks[i+1]] ? i + 1 : i)
    end
    cuts = [1; [valley(peaks[i], peaks[i+1]) for i in 1:length(peaks)-1]; length(p) + 1]
    return [(peaks[i], cuts[i]:cuts[i+1]-1) for i in eachindex(peaks)]
end
function reference(c)
    M = exact(c); Z = mass(M); used = filter(k -> k.w > 1e-14Z, M); σ = sqrt(minimum(k -> k.v, used))
    xs = range(minimum(k -> k.m - 8sqrt(k.v), used), maximum(k -> k.m + 8sqrt(k.v), used); step = σ / 6)
    p = density(M, xs); h = step(xs); abs(h * sum(p) - 1) < 1e-6 || error("the grid is too coarse: $(h * sum(p))")
    answers = [(; mode = xs[i], r, mass = h * sum(@view p[r]), curvature = curvature(M, xs[i])) for (i, r) in basins(p)]
    return (; M, Z, xs, p, answers)
end
minority(a) = 1e-3 <= a.mass <= 0.2
function judge(ref, out, B)
    p = density(out.M, ref.xs); h = step(ref.xs); Z = mass(out.M)
    0 < Z < Inf && all(isfinite, p) && all(isfinite, out.δs) || error("a reduced run without a finite law")
    # what the reduced law has outside the grid counts as error too
    tv = h * sum(abs, p - ref.p) / 2 + max(0.0, 1 - h * sum(p)) / 2; bound = sum(B .* out.δs) / Z
    small = filter(a -> a.mass >= 1e-3, ref.answers); missing_(a) = a.mass - h * sum(@view p[a.r])
    lost = filter(a -> missing_(a) > a.mass / 2, small)
    # blurred: not lost, but the reduced density has no mode of its own in the basin
    blurred = count(a -> missing_(a) <= a.mass / 2 && !any(i -> p[i] > p[i-1] && p[i] >= p[i+1], max(2, first(a.r)):min(length(p) - 1, last(a.r))), small)
    ratio = [curvature(out.M, a.mode) / a.curvature for a in small if missing_(a) <= a.mass / 2]
    return (; tv, bound, loc = out.loc, answers = length(small), minority = count(minority, small), lost = length(lost), lostminor = count(minority, lost), lostmass = sum(missing_, lost; init = 0.0), blurred, ratio,
        unseenlocal = count(a -> out.loc < missing_(a), lost), unseenbound = count(a -> bound < missing_(a), lost), evidence = Z / ref.Z, total = sum(out.kept), most = maximum(out.kept))
end

# --- the cases ---------------------------------------------------------------------------------------------

between(rng, a, b) = a + (b - a) * rand(rng)
randomlink(rng, rare) = Link((1 - rare, rare), (between(rng, 0.7, 1), between(rng, 0.7, 1)), (3randn(rng), 3randn(rng)), (between(rng, 0.01, 0.1), between(rng, 0.01, 0.1)))
"""
`free`: one link composed with itself T times. `observed`: the same with an observation after every third link, of a state drawn from the model. `late`: the second branch is rare (1–5 %) and the only
observation, after the last link, comes from a run that took it once. `tree`: 2^T leaves, a link of its own on every edge, and one branch of each fits a common state.
"""
function case(rng, family, T)
    if family == "tree"
        L = 2^T; x = [n < L ? 2randn(rng) : sqrt(0.05) * randn(rng) for n in 1:2L-1]
        links = map(1:2L-1) do n
            l = randomlink(rng, between(rng, 0.1, 0.5)); n == 1 && return l
            s = rand(rng, 1:2); fit = x[n÷2] - l.a[s] * x[n] + sqrt(l.q[s]) * randn(rng)
            Link(l.p, l.a, ntuple(i -> i == s ? fit : fit + 3randn(rng), 2), l.q)
        end
        return Tree(links, L, 0.05)
    end
    l = randomlink(rng, family == "late" ? between(rng, 0.01, 0.05) : between(rng, 0.2, 0.5)); special = rand(rng, 1:T)
    x = sqrt(0.05) * randn(rng); data = fill((0.0, Inf), T)
    for t in 1:T
        s = family == "late" ? (t == special ? 2 : 1) : rand(rng) < l.p[1] ? 1 : 2
        x = l.a[s] * x + l.b[s] + sqrt(l.q[s]) * randn(rng)
        if family == "observed" ? t % 3 == 0 : family == "late" && t == T
            r = between(rng, 0.2, 1); data[t] = (x + sqrt(r) * randn(rng), r)
        end
    end
    return Chain(fill(l, T), data, 0.05)
end

"The first case with a minority answer, its reference and the number of draws."
function drawn(rng, family, T)
    for draws in 1:10^4
        c = case(rng, family, T); ref = reference(c); any(minority, ref.answers) && return c, ref, draws
    end
    error("no case with a minority answer")
end

function selftest()
    rng = Xoshiro(1)
    for family in ("free", "observed", "late", "tree"), _ in 1:3
        c = case(rng, family, family == "tree" ? 2 : 5); B = factors(c); M = exact(c); β = c isa Chain ? lookahead(c) : nothing
        for name in RULES
            name == "ahead+" && β === nothing && continue
            out = budgeted(c, name, 100, B, β)             # a budget that is never reached changes nothing
            # (`ahead+` may still join what the later evidence rules out, so the last law is compared, not the messages)
            out.kept == run(c, (M, _) -> (M, 0.0)).kept || endswith(name, "+") || error("$name does not keep all components")
            lo, hi = extrema(k -> k.m, M); xs = range(lo - 2, hi + 2; length = 4000)
            step(xs) * sum(abs, density(out.M, xs) - density(M, xs)) < (name == "ahead+" ? 1e-6 : 1e-9) && abs(mass(out.M) / mass(M) - 1) < 1e-6 || error("$name is not exact without a budget")
        end
        if β !== nothing                                     # the likelihoods give the evidence at every site, and the cheap B lies above them
            run(c, (N, i) -> (abs(sum(k -> weighted(k, β[i]), N) / mass(M) - 1) < 1e-3 || error("wrong likelihood"); maximum(β[i], -30:0.01:30) <= B[i] * (1 + 1e-9) || error("B is too small"); (N, 0.0)))
        end
    end
    j, k = Comp(0.6, 0.0, 1.0), Comp(0.3, 2.0, 0.3)
    d = change(j, k; fine = 400)                           # coarse to choose an action, fine for the reports
    abs(change(j, k) / d - 1) < 0.02 && abs(change(j, k; fine = 10) / d - 1) < 0.005 || error("δ is not accurate")
end

fmt(x) = x == 0 ? "0" : string(round(x; sigdigits = 2))
function table(family, T, budgets, instances; seed)
    results = Dict((r, K) => Any[] for r in RULES, K in budgets); guard = ReentrantLock(); tried = Threads.Atomic{Int}(0)
    Threads.@threads :dynamic for i in 1:instances
        c, ref, draws = drawn(Xoshiro(seed + i), family, T); Threads.atomic_add!(tried, draws); B = factors(c); β = c isa Chain ? lookahead(c) : nothing
        for name in RULES, K in budgets
            name == "ahead+" && β === nothing && continue
            o = judge(ref, budgeted(c, name, K, B, β), B)
            o.tv <= o.bound + TOL || error("$family, $i, $name, $K: the error $(o.tv) exceeds the bound $(o.bound)")
            lock(() -> push!(results[name, K], (; i, o...)), guard)
        end
    end
    sample = results["merge", budgets[1]]
    for K in budgets, name in RULES, o in results[name, K]     # equal totals: the fixed rules keep the same number, the adaptive ones at most that
        m = only(x.total for x in results["merge", K] if x.i == o.i)
        (endswith(name, "+") ? o.total <= m : o.total == m) || error("$name keeps $(o.total) components, merge $m")
    end
    println("\n", family, family == "tree" ? ", $(2^T) leaves" : ", $T links", ", ", instances, " cases of ", tried[], " drawn, ", sum(o -> o.answers, sample), " answers, ", sum(o -> o.minority, sample), " of them minority")
    println("K  rule      lost  minority  cases  blurred | error: median  90%     largest | unseen: local  bound | median local  bound   | curvature 10%, median | evidence kept 10%, median | largest message")
    for K in budgets, name in RULES
        rs = sort(results[name, K]; by = o -> o.i); isempty(rs) && continue
        tv = [o.tv for o in rs]; q = reduce(vcat, [o.ratio for o in rs]; init = Float64[])
        @printf("%-2d %-9s %4d  %4d      %4d   %4d    | %-8s %-8s %-8s       | %4d  %4d            | %-8s %-8s       | %-6s %-6s          | %-6s %-6s             | %d\n", K, name, sum(o -> o.lost, rs), sum(o -> o.lostminor, rs), count(o -> o.lost > 0, rs), sum(o -> o.blurred, rs),
            fmt(median(tv)), fmt(quantile(tv, 0.9)), fmt(maximum(tv)), sum(o -> o.unseenlocal, rs), sum(o -> o.unseenbound, rs), fmt(median(o.loc for o in rs)), fmt(median(o.bound for o in rs)),
            isempty(q) ? "-" : fmt(quantile(q, 0.1)), isempty(q) ? "-" : fmt(median(q)), fmt(quantile([o.evidence for o in rs], 0.1)), fmt(median(o.evidence for o in rs)), maximum(o -> o.most, rs))
    end
    return results
end

"The criterion of the header for each rule, over the tables of the largest depth."
function verdict(tables, budgets)
    println("\nCriterion. Cells: a family and a budget.")
    for name in RULES
        name == "merge" && continue
        i = ii = iii = fewer = some = cells = 0
        for rs in values(tables), K in budgets
            isempty(rs[name, K]) && continue
            lost(n) = sum(o -> o.lost, rs[n, K]); err(n) = median(o.tv for o in rs[n, K]); cells += 1
            i += lost(name) <= lost("merge"); fewer += lost(name) < lost("merge"); some += lost("merge") > 0
            ii += err(name) <= 1.1err("merge"); iii += all(o -> o.unseenlocal == 0, rs[name, K])
        end
        holds = i == ii == iii == cells && 2fewer >= some
        @printf("%-9s no more lost: %2d of %2d, fewer: %2d of %2d; median error at most 1.1 times: %2d; no loss unseen by `local`: %2d  => %s%s\n", name, i, cells, fewer, some, ii, iii, holds ? "HOLDS" : "does not hold", name == "ahead+" ? " (not a usable method)" : "")
    end
end

function timings()
    println("\nRun time in milliseconds, one thread, the smallest of ", SMOKE ? 2 : 5, " runs, reports of merges not computed, and B of bound+ not timed. `free`, one case.")
    budgets = (4, 8); depths = SMOKE ? (4, 8) : (8, 12, 16, 20)
    @printf("%-6s %12s", "links", "enumeration"); foreach(K -> foreach(r -> r == "ahead+" || @printf(" %10s", "$r $K"), RULES), budgets); println()
    best(f) = minimum(@elapsed(f()) for _ in 1:(SMOKE ? 2 : 5)) * 1e3
    for T in depths
        c = case(Xoshiro(5), "free", T); B = factors(c)
        @printf("%-6d %12s", T, fmt(best(() -> exact(c))))
        for K in budgets, r in RULES
            r == "ahead+" || @printf(" %10s", fmt(best(() -> budgeted(c, r, K, B; report = false))))
        end
        println()
    end
end

function main()
    selftest()
    n = SMOKE ? 4 : 200; budgets = (2, 4, 8); deep = SMOKE ? 6 : 12; leaves = SMOKE ? 2 : 3; tables = Dict{String,Any}()
    for family in ("free", "observed", "late", "tree")
        t = @elapsed(tables[family] = table(family, family == "tree" ? leaves : deep, budgets, n; seed = SEED)); @printf("(%.0f s)\n", t)
    end
    verdict(tables, budgets)
    println("\nThe same with fewer compositions.")
    for T in (SMOKE ? (4,) : (4, 8)), family in ("free", "observed", "late")
        table(family, T, (4,), n; seed = SEED)
    end
    timings()
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
