# F62: is it better to learn where a relation is and how much mass it has there with two functions than with one energy?
# Plan, criteria and results: vault/Relation Learners/Separate Support and Density.md.
#
# Laws, clamps, metric and the energy of the first arm are those of the calibration suite (F2, F11, F12):
# `calibration_setup.jl`, `branch_shares.jl`, `energy_shares.jl`, `clean_energy.jl` in lib/VariationalDiffusion.jl/examples.
# Arms, with (about) the same number of parameters and the same number of multiply-adds in training, counted:
#   one      E = |x|²/2R² + net(x), noise contrastive estimation (NCE) against a fitted mixture, the best energy of F12; here a tenth
#            of the noise is broad, for all arms
#   split    first a residual ρ and one precision λ², by a loss that does not see the mass of a branch; then, with ρ and λ
#            frozen, U by the same NCE in E = λ²ρ²/2 - log(λ|∇ρ|) + U      (the volume correction of V130)
#   split-0  the same residual, but E = λ²ρ²/2 + U
#   joint    the energy of `split`, with ρ, λ and U trained together by NCE
# Two readings, kept apart:
#   geometry   the branches found on a slice: zeros of ρ, or local minima of the energy, all or below a threshold
#   mass       the shares of the branches in exp(-E) on the slice, by quadrature; for ρ also the weight at each zero
#   julia -t 4 --project=bench bench/support_density.jl     (LENTICULUM_SMOKE=true: smaller; OUT=dir: writes the tables)
#   PILOT=true: seeds from 1001, for choosing settings
const CLEAN_SETUP_ONLY = true
include(joinpath(@__DIR__, "..", "lib", "VariationalDiffusion.jl", "examples", "clean_energy.jl"))

const PILOT = get(ENV, "PILOT", "false") == "true"
const RUNS = (PILOT ? 1000 : 0) .+ (1:(SMOKE || PILOT ? 2 : 8))
const T_QUANTILE = length(RUNS) == 2 ? 12.706 : 2.365          # 97.5 % of Student's t with 1 and 7 degrees of freedom
const BUDGET = SMOKE ? 2.0e8 : parse(Float64, get(ENV, "BUDGET", "2.5e11"))   # multiply-adds in the matrix products of training, per arm
# step sizes of Adam, chosen per arm on the pilot seeds from 2e-3 (that of F12) and 6e-3
const RATE = haskey(ENV, "RATE") ? (r = parse(Float64, ENV["RATE"]); (one = r, two = r)) : (one = 6.0e-3, two = 2.0e-3)
const BATCH = SMOKE ? 16 : 256
const NOISE = 4                                                # noise points per sample
const HIDDEN = (one = 128, two = 88)                           # width of the two hidden layers: one network, or each of two
const h_MIN, h_MAX = 0.02f0, 1.0f0                             # perturbations of the geometry loss, log-uniform; those of ED in F12
const ANCHOR = 1.0f0                                           # weight of ρ(data)² / h_MIN² there
const CHUNK = 256                                              # points in one pass through a network
const LINE = -2.6:(SMOKE ? 0.02 : 0.004):2.6                   # the free coordinate on a slice

# ── a network with its derivative in x, and the reverse pass by hand ─────────────────────────────
# Two hidden layers. The batch carries K = 0 or 2 tangents: the columns of a layer are [values, ∂₁, ∂₂].
struct Net{T}
    A::Matrix{T}
    a::Vector{T}
    B::Matrix{T}
    b::Vector{T}
    C::Matrix{T}
    c::Vector{T}
end
Net(rng, W) = Net(randn(rng, Float32, W, 2) .* 1.0f0, randn(rng, Float32, W), randn(rng, Float32, W, W) .* Float32(sqrt(1 / W)),
                  zeros(Float32, W), randn(rng, Float32, 1, W) .* Float32(sqrt(1 / W)), zeros(Float32, 1))
fields(n::Net) = (n.A, n.a, n.B, n.b, n.C, n.c)
Base.zero(n::Net) = Net(map(zero, fields(n))...)
parameters(n::Net) = sum(length, fields(n))

mutable struct Counter
    n::Float64
end
"The matrix product, counted."
function times(k::Counter, X, Y)
    k.n += size(X, 1) * size(X, 2) * size(Y, 2)
    return X * Y
end
"exp in Float32, which the compiler can vectorise; relative error below 3e-7 on [-20, 20]."
@inline function quick_exp(x::Float32)
    x = clamp(x, -80.0f0, 80.0f0)
    k = unsafe_trunc(Int32, x * 1.442695f0 + ifelse(x < 0, -0.5f0, 0.5f0))
    r = muladd(Float32(k), -1.4286068f-6, muladd(Float32(k), -0.69314575f0, x))
    p = evalpoly(r, (1.0f0, 1.0f0, 0.5f0, 0.16666667f0, 0.041666668f0, 0.008333334f0, 0.0013888889f0))
    return p * reinterpret(Float32, (k + Int32(127)) << 23)
end
quick_exp(x::Float64) = exp(x)
# swish and its first two derivatives
@inline function act(x::T) where {T}
    s = one(T) / (one(T) + quick_exp(-x))
    d = s * (one(T) - s)
    return x * s, s + x * d, d * (2 + x * (1 - 2s))
end
function activate!(S, D, H, V)
    @inbounds @simd ivdep for i in eachindex(S, D, H, V)
        S[i], D[i], H[i] = act(V[i])
    end
end
"Values (1 × B) and, for K = 2, the gradient in x (2 × B); with what the reverse pass needs."
function jet(n::Net{T}, k::Counter, X::Matrix{T}, K::Int) where {T}
    W, N = size(n.A, 1), size(X, 2)
    V = times(k, n.A, X) .+ n.a
    S, D, H = similar(V, W, N * (K + 1)), similar(V), similar(V)
    activate!(view(S, :, 1:N), D, H, V)
    for t in 1:K
        view(S, :, (t * N + 1):((t + 1) * N)) .= D .* view(n.A, :, t)
    end
    G = times(k, n.B, S)
    view(G, :, 1:N) .+= n.b
    S2, D2, H2 = similar(G), similar(V), similar(V)
    activate!(view(S2, :, 1:N), D2, H2, view(G, :, 1:N))
    for t in 1:K
        r = (t * N + 1):((t + 1) * N)
        view(S2, :, r) .= D2 .* view(G, :, r)
    end
    Y = times(k, n.C, S2)
    view(Y, :, 1:N) .+= n.c
    values = Y[1, 1:N]
    slopes = K == 0 ? zeros(T, 0, N) : [Y[1, N + i] for i in 1:N]' |> r -> vcat(r, Y[1, (2N + 1):3N]')
    return values, slopes, (; X, K, N, S, D, H, G, S2, D2, H2)
end
"Adds to `g` the gradient of Σ v̄ value + Σ s̄ · slope."
function pullback!(g::Net, n::Net, k::Counter, m, v̄, s̄)
    (; X, K, N) = m
    Ȳ = K == 0 ? reshape(v̄, 1, :) : hcat(reshape(v̄, 1, :), reshape(s̄[1, :], 1, :), reshape(s̄[2, :], 1, :))
    g.C .+= times(k, Ȳ, m.S2')
    g.c .+= sum(v̄)
    S̄ = times(k, n.C', Ȳ)
    Ḡ = similar(S̄)
    view(Ḡ, :, 1:N) .= view(S̄, :, 1:N) .* m.D2
    for t in 1:K
        r = (t * N + 1):((t + 1) * N)
        view(Ḡ, :, r) .= view(S̄, :, r) .* m.D2
        view(Ḡ, :, 1:N) .+= view(S̄, :, r) .* view(m.G, :, r) .* m.H2
    end
    g.B .+= times(k, Ḡ, m.S')
    g.b .+= vec(sum(view(Ḡ, :, 1:N); dims = 2))
    T̄ = times(k, n.B', Ḡ)
    V̄ = view(T̄, :, 1:N) .* m.D
    for t in 1:K
        P = view(T̄, :, (t * N + 1):((t + 1) * N))
        V̄ .+= P .* view(n.A, :, t) .* m.H
        view(g.A, :, t) .+= vec(sum(P .* m.D; dims = 2))
    end
    g.A .+= times(k, V̄, X')
    g.a .+= vec(sum(V̄; dims = 2))
    return g
end

mutable struct Adam
    m::Any
    v::Any
    t::Int
end
Adam(ps) = Adam(map(zero, ps), map(zero, ps), 0)
function step!(o::Adam, ps, gs, η)
    o.t += 1
    c1, c2 = 1 - 0.9f0^o.t, 1 - 0.999f0^o.t
    for (p, g, m, v) in zip(ps, gs, o.m, o.v)
        @. m = 0.9f0 * m + 0.1f0 * g
        @. v = 0.999f0 * v + 0.001f0 * g^2
        @. p -= Float32(η) * (m / c1) / (sqrt(v / c2) + 1.0f-8)
    end
end
"Repeats `gradient!(gs)` until `budget` is used; a tenth of the step size in the last third, as in F12."
function train!(ps, k::Counter, budget, rate, gradient!)
    o, gs, start, steps = Adam(ps), map(zero, ps), k.n, 0
    while k.n - start < budget
        foreach(g -> fill!(g, 0), gs)
        gradient!(gs)
        step!(o, ps, gs, k.n - start < 2budget / 3 ? rate : rate / 10)
        steps += 1
    end
    return steps
end

# ── the arms ─────────────────────────────────────────────────────────────────────────────────────
quadratic(X) = vec(sum(abs2, X; dims = 1)) ./ eltype(X)(2R^2)
sigmoid(x) = 1 / (1 + exp(-x))
"∂(NCE loss)/∂E at points that are all data or all noise, for the energies `e` and the noise's log density `lq`."
function nce(e, lq, data)
    d = .-e .- lq .- log(Float32(NOISE))
    return data ? sigmoid.(.-d) ./ BATCH : .-sigmoid.(d) ./ BATCH
end
"Calls `f(x, lq, data)` on the batch in pieces; the first `BATCH` points are data."
function chunks(f, X, lq)
    for part in (1:BATCH, (BATCH + 1):size(X, 2)), r in Iterators.partition(part, CHUNK)
        f(X[:, r], lq[r], last(part) == BATCH)
    end
end
const FLOOR = 1.0f-6                                           # under |∇ρ|², which vanishes at a crossing
"The energy of `split` and `joint`: λ²ρ²/2 - log(λ|∇ρ|) + U; without the logarithm for `split-0`."
combine(ρ, ∇, a, u, X, volume) = exp(2a) .* ρ .^ 2 ./ 2 .+ u .+ quadratic(X) .- (volume ? a .+ log.(vec(sum(abs2, ∇; dims = 1)) .+ FLOOR) ./ 2 : 0)

function train_one(rng, batch, k)
    n = Net(rng, HIDDEN.one)
    steps = train!(fields(n), k, BUDGET, RATE.one, gs -> begin
        X, lq = batch()
        chunks(X, lq) do x, l, data
            e, _, m = jet(n, k, x, 0)
            pullback!(Net(gs...), n, k, m, nce(e .+ quadratic(x), l, data), nothing)
        end
    end)
    return n, steps
end
"""
The geometry loss: E |ρ∇ρ(y) - (y - x)|² / h² + ρ(x)² / h_MIN² with y = x + hε. The first term is denoising for the energy ρ²/2,
whose gradient should be the way back to the relation. It leaves a constant of ρ² free on each piece; the second sets it to 0.
With all pieces far apart no term trades one against another, so the minimum does not depend on their weights.
"""
function geometry_loss!(g, n, k, X, Y, h)
    B = size(X, 2)
    ρ, ∇, m = jet(n, k, Y, 2)
    w = 1 ./ (B .* vec(h) .^ 2)
    δ = ρ' .* ∇ .- (Y .- X)
    pullback!(g, n, k, m, 2 .* w .* vec(sum(δ .* ∇; dims = 1)), 2 .* w' .* δ .* ρ')
    c = ANCHOR / (B * h_MIN^2)
    v, _, m = jet(n, k, X, 0)
    pullback!(g, n, k, m, 2c .* v, nothing)
    return sum(w' .* δ .^ 2) + c * sum(abs2, v)
end
function train_residual(rng, sample, k)
    n = Net(rng, HIDDEN.two)
    steps = train!(fields(n), k, BUDGET / 2, RATE.two, gs -> begin
        X = sample(BATCH)
        h = h_MIN .* (h_MAX / h_MIN) .^ rand(rng, Float32, 1, BATCH)
        geometry_loss!(Net(gs...), n, k, X, X .+ h .* randn(rng, Float32, 2, BATCH), h)
    end)
    X = sample(SMOKE ? 100 : 4096)                             # the precision: one over the mean squared distance ρ/|∇ρ| of data
    ρ, ∇, _ = jet(n, k, X, 2)
    J² = vec(sum(abs2, ∇; dims = 1)) .+ FLOOR
    distance² = quantile(ρ .^ 2 ./ J², 0.5) / 0.4549           # by the median (of χ² with one degree), as ρ/|∇ρ| fails at a crossing
    return n, Float32(max(0, -log(distance² * median(J²)) / 2)), steps
end
function train_mass(rng, n, a, volume, batch, k)
    u = Net(rng, HIDDEN.two)
    steps = train!(fields(u), k, BUDGET / 2, RATE.two, gs -> begin
        X, lq = batch()
        chunks(X, lq) do x, l, data
            ρ, ∇, _ = jet(n, k, x, volume ? 2 : 0)
            v, _, m = jet(u, k, x, 0)
            pullback!(Net(gs...), u, k, m, nce(combine(ρ, ∇, a, v, x, volume), l, data), nothing)
        end
    end)
    return u, steps
end
function train_joint(rng, batch, k)
    n, u, a = Net(rng, HIDDEN.two), Net(rng, HIDDEN.two), fill(Float32(log(1 / 0.1)), 1)
    steps = train!((fields(n)..., fields(u)..., a), k, BUDGET, RATE.two, gs -> begin
        a[1] = max(a[1], 0)                                    # V130 asks for a precision bounded below; here λ ≥ 1
        X, lq = batch()
        chunks(X, lq) do x, l, data
            ρ, ∇, m = jet(n, k, x, 2)
            v, _, mu = jet(u, k, x, 0)
            ē = nce(combine(ρ, ∇, a[1], v, x, true), l, data)
            λ² = exp(2a[1])
            pullback!(Net(gs[1:6]...), n, k, m, ē .* λ² .* ρ, .-ē' .* ∇ ./ (sum(abs2, ∇; dims = 1) .+ FLOOR))
            pullback!(Net(gs[7:12]...), u, k, mu, ē, nothing)
            gs[13][1] += sum(ē .* (λ² .* ρ .^ 2 .- 1))
        end
    end)
    return n, u, a[1], steps
end
double(n::Net) = Net(map(x -> Float64.(x), fields(n))...)
"The value and slopes of a network in Float64, not counted: evaluation."
function evaluate(n::Net{Float64}, X, K = 2)
    parts = [jet(n, Counter(0), X[:, r], K)[1:2] for r in Iterators.partition(axes(X, 2), CHUNK)]
    return reduce(vcat, first.(parts)), reduce(hcat, last.(parts))
end

"A trained model: -E, and for the arms with a residual its value and gradient, and the density along the relation."
struct Model
    name::String
    logp::Any
    residual::Any            # X -> (ρ, ∇ρ), or nothing
    along::Any               # X -> log of the mass per length of the relation, e^{-U} (with |∇ρ| for `split-0`)
end
function relation_model(name, n, a, u, volume)
    n, u = double(n), double(u)
    logp(X) = ((ρ, ∇) = evaluate(n, X); .-combine(ρ, ∇, Float64(a), first(evaluate(u, X, 0)), X, volume))
    along(X) = ((_, ∇) = evaluate(n, X); .-first(evaluate(u, X, 0)) .- quadratic(X) .- (volume ? 0.0 : a .+ log.(vec(sum(abs2, ∇; dims = 1)) .+ FLOOR) ./ 2))
    return Model(name, logp, X -> evaluate(n, X), along)
end

# ── laws and queries ─────────────────────────────────────────────────────────────────────────────
pieces(name) = only(L.pieces for L in LAWS if L.name == name)
function gerono_points(N)
    t = 2π .* ((1:N) .- 0.5) ./ N
    return ([cos.(t)'; (sin.(t) .* cos.(t))'], fill(1 / N, N))
end
rare(w) = [(ring(1.0), 0.0, 2π, 1 - w), (ring(2.0), 0.0, 2π, w / 2)]
grid(m) = SMOKE ? [-m, 0.3, m] : collect(range(-m, m; step = 0.1))
"All branches of a query; empty outside the relation, which the clamps of the suite never are."
function truth_branches(name, c, v)
    name == "lemniscate" && return sort(gerono_branches(v))
    e = 1e-9                                                   # the ends of the grid are not exact
    inside = name == "circles" ? abs(v) <= 2 + e : name == "D-curve" && c == 2 ? -2 - e <= v <= 1 + e : abs(v) <= 1 + e
    inside || return Float64[]
    name == "circles" && return sort(reduce(vcat, [abs(v) <= r + e ? distinct([1, -1] .* sqrt(max(r^2 - v^2, 0))) : Float64[] for r in (1.0, 2.0)]))
    return sort(distinct(branches(name, c, c == 2 && name == "D-curve" ? v : clamp(v, -1.0, 1.0))))
end
# name, name of the branches, points and weights, clamps for the mass (those of the suite), axes and range for the geometry
const PROBLEMS = (
    (name = "D-curve", kind = "D-curve", points = N -> law(pieces("D-curve"), N), clamps = only(L.clamps for L in LAWS if L.name == "D-curve"),
     scan = [(1, grid(1.4)), (2, grid(2.4))]),
    (name = "circles 90/10", kind = "circles", points = N -> law(pieces("two circles"), N), clamps = only(L.clamps for L in LAWS if L.name == "two circles"),
     scan = [(1, grid(2.4))]),
    (name = "circles 99/1", kind = "circles", points = N -> law(rare(0.01), N), clamps = only(L.clamps for L in LAWS if L.name == "two circles"),
     scan = [(1, grid(2.4))]),
    (name = "lemniscate", kind = "lemniscate", points = gerono_points, clamps = ((1, (0.2, 0.4, 0.6, 0.8)),), scan = [(1, grid(1.4))]),
    # y = 0 is left out: there every x in [-1, 1] is an answer
    (name = "pitchfork", kind = "pitchfork", points = N -> law(pieces("pitchfork"), N), clamps = ((1, (0.25, 0.5, 0.8)),),
     scan = [(1, grid(1.4)), (2, filter(v -> abs(v) > 0.05, grid(1.4)))]),
)

# ── geometry ─────────────────────────────────────────────────────────────────────────────────────
"Zeros of ρ on a slice, by sign changes and linear interpolation."
function zeros_on(M::Model, c, v)
    r = first(M.residual(slice(c, v, LINE)))
    return [LINE[i] - r[i] * step(LINE) / (r[i + 1] - r[i]) for i in 1:(length(r) - 1) if (r[i] > 0) != (r[i + 1] > 0)]
end
"Local minima of the energy on a slice, with their energies."
function minima_on(logp, c, v)
    e = .-logp(slice(c, v, LINE))
    return [(LINE[i], e[i]) for i in 2:(length(e) - 1) if e[i] < e[i - 1] && e[i] <= e[i + 1]]
end
"Counts over the grid of queries, for the answers `ys(c, v)`; as in `calibrate` of the suite, with the crossing and the rare circle apart."
function score(P, answers)
    n = Dict{Symbol,Int}(s => 0 for s in (:found, :total, :roots, :spurious, :empty, :answered, :rare_found, :rare, :near_found, :near))
    for ((c, v), ys) in answers
        b = truth_branches(P.kind, c, v)
        hit = [any(y -> abs(y - x) <= τ, ys) for x in b]
        n[:found] += count(hit); n[:total] += length(b); n[:roots] += length(ys)
        n[:spurious] += count(y -> all(x -> abs(y - x) > τ, b), ys)
        isempty(b) && (n[:empty] += 1; n[:answered] += !isempty(ys))
        if P.kind == "circles"
            outer = [hypot(v, x) > 1.5 for x in b]
            n[:rare] += count(outer); n[:rare_found] += count(outer .& hit)
        elseif c == 1 && P.kind in ("lemniscate", "pitchfork") && 0.05 < abs(v) < 0.35 && length(b) > 1    # near the crossing at 0
            n[:near] += length(b); n[:near_found] += count(hit)
        end
    end
    part(a, b) = n[b] == 0 ? NaN : n[a] / n[b]
    recall = part(:found, :total)
    precision = n[:roots] == 0 ? 0.0 : 1 - n[:spurious] / n[:roots]
    return (; recall, precision, f1 = recall + precision == 0 ? 0.0 : 2recall * precision / (recall + precision), answered = part(:answered, :empty),
            rare = part(:rare_found, :rare), crossing = part(:near_found, :near))
end
queries(P) = [(c, v) for (c, vs) in P.scan for v in vs]
function geometry(P, M::Model, held)
    out = Pair{String,Any}[]
    M.residual === nothing || push!(out, "zeros" => score(P, [q => zeros_on(M, q...) for q in queries(P)]))
    found = [q => minima_on(M.logp, q...) for q in queries(P)]
    below(t) = score(P, [q => [y for (y, e) in m if e <= t] for (q, m) in found])
    push!(out, "minima" => below(Inf))
    e = .-M.logp(held)
    push!(out, "minima, 95 %" => below(quantile(e, 0.95)))     # the rule of F3
    # the best of all thresholds, chosen on the answers: not a method, but a bound for all of them
    candidates = sort(unique(e for (_, m) in found for (_, e) in m))
    push!(out, "minima, best" => argmax(s -> s.f1, below.(isempty(candidates) ? [Inf] : candidates)))
    return out
end

# ── mass ─────────────────────────────────────────────────────────────────────────────────────────
"Shares by quadrature; each point counts for the nearest branch (`density_shares` of the suite)."
quadrature(M, c, v, b) = first(density_shares(M.logp, c, v, b))
"Shares from the zeros alone, e^{-U}|∇ρ|/|∂ρ/∂x_F| (V130, §6); each zero counts for the nearest branch."
function at_zeros(M, c, v, b)
    ys = zeros_on(M, c, v)
    s = zeros(length(b))
    isempty(ys) && return fill(NaN, length(b))
    X = slice(c, v, ys)
    _, ∇ = M.residual(X)
    l = M.along(X) .+ log.(vec(sqrt.(sum(abs2, ∇; dims = 1)))) .- log.(abs.(∇[3 - c, :]))
    foreach((y, w) -> s[nearest(b, y)] += w, ys, exp.(l .- maximum(l)))
    return s ./ sum(s)
end
function mass(M::Model, shared)
    (; held, best) = shared
    rows = map(shared.exact) do (; c, v, b, p)
        (; c, v, p, quad = quadrature(M, c, v, b), at = M.residual === nothing ? fill(NaN, length(b)) : at_zeros(M, c, v, b))
    end
    g = -3.6:(SMOKE ? 0.1 : 0.015):3.6
    l = M.logp(reduce(hcat, [[x, y] for x in g for y in g]))
    z = maximum(l) + log(sum(exp, l .- maximum(l))) + 2log(step(g))
    return (; tv = mean(tv(r.quad, r.p) for r in rows), tv_zeros = mean(tv(r.at, r.p) for r in rows), below = best - (mean(M.logp(held)) - z), z, rows)
end

# ── one law, one seed ────────────────────────────────────────────────────────────────────────────
"What all seeds of a law share: points, held-out data, the law's own log-likelihood there, and the exact shares."
function prepare(P)
    fine, wf = P.points(20_000)
    cw = cumsum(wf)
    held = draw(Xoshiro(99), fine, cw, SMOKE ? 200 : 4000)
    exact = [(; c, v, b = truth_branches(P.kind, c, v), p = exact_shares(fine, wf, c, v, truth_branches(P.kind, c, v))) for (c, vs) in P.clamps for v in (SMOKE ? vs[1:1] : vs)]
    return (; fine, cw, held, best = mean(truth(P.points(SMOKE ? 60 : 1000)...)(held)), exact)
end
function run_problem(P, seed, shared)
    (; fine, cw, held) = shared
    fit = fit_mixture(Xoshiro(seed), draw(Xoshiro(seed), fine, cw, SMOKE ? 200 : 10_000), 8)
    # a tenth of the noise is broad: without it nothing holds an energy up where neither data nor mixture reach
    q = Mixture([0.9 .* fit.w; 0.1], hcat(fit.μ, zeros(2)), [fit.Σ; [Matrix(R^2 * I, 2, 2)]])
    stream(s) = (rng = Xoshiro(10seed + s); B -> Float32.(draw(rng, fine, cw, B)))
    function batches(s)
        rng, data = Xoshiro(10seed + s + 5), stream(s)
        return () -> (X = hcat(data(BATCH), Float32.(draw(rng, q, NOISE * BATCH))); (X, Float32.(q(X))))
    end
    models, cost = Model[], Dict{String,Any}()
    k = Counter(0)
    clock = @elapsed ((n1, s) = train_one(Xoshiro(seed), batches(1), k))
    n1 = double(n1)
    push!(models, Model("one", X -> .-first(evaluate(n1, X, 0)) .- quadratic(X), nothing, nothing))
    cost["one"] = (; madds = k.n, steps = string(s), parameters = parameters(n1), clock)
    k = Counter(0)
    first_clock = @elapsed ((n, a, s1) = train_residual(Xoshiro(seed + 1), stream(1), k))
    for (name, volume) in (("split", true), ("split-0", false))
        k2 = Counter(k.n)
        clock = @elapsed ((u, s2) = train_mass(Xoshiro(seed + 2), n, a, volume, batches(2), k2))
        push!(models, relation_model(name, n, a, u, volume))
        cost[name] = (; madds = k2.n, steps = "$s1 + $s2", parameters = parameters(n) + parameters(u) + 1, clock = first_clock + clock)
    end
    k = Counter(0)
    clock = @elapsed ((nj, uj, aj, s) = train_joint(Xoshiro(seed + 1), batches(1), k))
    push!(models, relation_model("joint", nj, aj, uj, true))
    cost["joint"] = (; madds = k.n, steps = string(s), parameters = parameters(nj) + parameters(uj) + 1, clock)
    push!(models, Model("mixture", fit, nothing, nothing))       # the noise alone: what no training gives
    cost["mixture"] = (; madds = 0.0, steps = "0", parameters = 8 * 6, clock = 0.0)
    return [(; law = P.name, seed, arm = M.name, cost = cost[M.name], geometry = geometry(P, M, held), mass = mass(M, shared)) for M in models]
end

# ── checks ───────────────────────────────────────────────────────────────────────────────────────
"The hand-written reverse pass against central differences, and the volume correction on laws with a known residual."
function checks()
    rng, k = Xoshiro(5), Counter(0)
    n = Net(rng, 7)
    X, Y = randn(rng, Float32, 2, 9), randn(rng, Float32, 2, 9)
    h = fill(0.5f0, 1, 9)
    g = zero(n)
    geometry_loss!(g, n, k, X, Y, h)
    loss(m) = (((ρ, ∇) = evaluate(double(m), Float64.(Y))); sum((ρ' .* ∇ .- (Y .- X)) .^ 2 ./ (9 .* h .^ 2)) + ANCHOR / (9h_MIN^2) * sum(abs2, first(evaluate(double(m), Float64.(X)))))
    for (p, d) in zip(fields(n), fields(g)), i in (1, length(p))
        x, e = p[i], 1.0f-2
        p[i] = x + e; up = loss(n); hi = p[i]
        p[i] = x - e; down = loss(n); lo = p[i]
        p[i] = x
        slope = (up - down) / (Float64(hi) - lo)
        @assert isapprox(slope, d[i]; rtol = 0.02, atol = 0.02 * maximum(abs, d)) "reverse pass: $slope, $(d[i])"
    end
    # V130, §6, on the D-curve, uniform in arc length, with its plain residual and with a factor on it: with the volume
    # correction U = 0 is the law, without it the shares are off
    fine, wf = PROBLEMS[1].points(20_000)
    dcurve(φ) = X -> begin
        x, y = X[1, :], X[2, :]
        c = [t < 0 ? 4.0 : 1.0 for t in y]
        r, f = x .^ 2 .+ y .^ 2 ./ c .- 1, φ ? exp.(tanh.(y)) : ones(length(y))
        # φ' = φ (1 - tanh²)
        (f .* r, [(2f .* x)'; (2f .* y ./ c .+ (φ ? f .* (1 .- tanh.(y) .^ 2) .* r : 0 .* r))'])
    end
    out = map((false, true)) do φ
        res = dcurve(φ)
        # the width 0.02 of the data across the relation, as a precision of the plain residual
        logp(volume) = X -> ((r, ∇) = res(X); J² = vec(sum(abs2, ∇; dims = 1)); .-r .^ 2 ./ (2 * 0.02^2) .+ (volume ? log.(J²) ./ 2 : 0.0))
        M = Model("exact", logp(true), res, X -> zeros(size(X, 2)))
        qs = [(c, v) for (c, vs) in PROBLEMS[1].clamps for v in vs]
        error(f) = maximum(((c, v),) -> (b = truth_branches("D-curve", c, v); tv(f(c, v, b), exact_shares(fine, wf, c, v, b))), qs)
        with, zeros_ = error((c, v, b) -> quadrature(M, c, v, b)), error((c, v, b) -> at_zeros(M, c, v, b))
        without = error((c, v, b) -> first(density_shares(logp(false), c, v, b)))
        @assert SMOKE || (with < 0.01 && zeros_ < 0.01 && without > 0.05)
        (; with, zeros_, without)
    end
    println("check, exact residuals of the D-curve, largest TV of the shares: with |∇r|, at the zeros, without |∇r|")
    for (name, o) in zip(("plain", "times exp(tanh y)"), out)
        @printf("  %-18s %.4f %.4f %.4f\n", name, o...)
    end
end

# ── report ───────────────────────────────────────────────────────────────────────────────────────
interval(x) = (m = mean(x); (m, T_QUANTILE * std(x) / sqrt(length(x))))
show_interval(x) = any(isnan, x) ? rpad("–", 15) : @sprintf("%.3f ± %.3f  ", interval(x)...)
signed(x) = any(isnan, x) ? rpad("–", 16) : @sprintf("%+.3f ± %.3f  ", interval(x)...)
function main_report()
    BLAS.set_num_threads(1)
    checks()
    shared = fetch.([Threads.@spawn prepare(P) for P in PROBLEMS])
    jobs = [(P, s, d) for s in RUNS for (P, d) in zip(PROBLEMS, shared)]
    out = Vector{Any}(undef, length(jobs))
    clock = @elapsed Threads.@threads :greedy for i in eachindex(jobs)
        out[i] = run_problem(jobs[i]...)
    end
    rows = reduce(vcat, out)
    pick(P, arm) = [only(r for r in rows if r.law == P.name && r.arm == arm && r.seed == s) for s in RUNS]
    reading(r, name) = last(only(g for g in r.geometry if first(g) == name))
    arms = ["one", "split", "split-0", "joint", "mixture"]
    println("\n$(length(RUNS)) seeds, mean ± half the 95 % interval over seeds; $(round(clock)) s on $(Threads.nthreads()) threads")
    println("\ncost of training: multiply-adds / 1e9, steps, parameters, seconds")
    for arm in arms[1:4]
        rs = [r.cost for r in rows if r.arm == arm]
        @printf("  %-9s %8.2f to %.2f, %s, %d, %.0f\n", arm, extrema(c.madds / 1e9 for c in rs)..., rs[1].steps, rs[1].parameters, mean(c.clock for c in rs))
    end
    println("\nGEOMETRY: F1 | recall | precision | part of the empty fibres answered | recall of the outer circle | recall next to the crossing")
    readings = [("one", "minima"), ("one", "minima, 95 %"), ("one", "minima, best"), ("split", "zeros"), ("joint", "zeros"),
                ("split", "minima, 95 %"), ("split", "minima, best"), ("mixture", "minima, best")]
    for P in PROBLEMS
        println(P.name)
        for (arm, name) in readings
            gs = [reading(r, name) for r in pick(P, arm)]
            println("  ", rpad("$arm, $name", 24), join([show_interval([getfield(g, f) for g in gs]) for f in (:f1, :recall, :precision, :answered, :rare, :crossing)], "| "))
        end
    end
    println("\nMASS: TV of the shares, quadrature | TV, from the zeros | nats below the law | log Z")
    for P in PROBLEMS
        println(P.name)
        for arm in arms
            ms = [r.mass for r in pick(P, arm)]
            println("  ", rpad(arm, 10), join([show_interval([getfield(m, f) for m in ms]) for f in (:tv, :tv_zeros, :below, :z)], "| "))
        end
    end
    println("\nDIFFERENCES, paired by seed")
    println("F1: split - one at 95 % | split - one at the best threshold | split - joint || TV: split - one | split - split-0 | split - joint")
    for P in PROBLEMS
        f1(arm, name) = [reading(r, name).f1 for r in pick(P, arm)]
        t(arm) = [r.mass.tv for r in pick(P, arm)]
        println("  ", rpad(P.name, 14), signed(f1("split", "zeros") .- f1("one", "minima, 95 %")), "| ", signed(f1("split", "zeros") .- f1("one", "minima, best")), "| ",
                signed(f1("split", "zeros") .- f1("joint", "zeros")), "|| ", signed(t("split") .- t("one")), "| ", signed(t("split") .- t("split-0")), "| ", signed(t("split") .- t("joint")))
    end
    haskey(ENV, "OUT") && write_tables(ENV["OUT"], rows)
end
function write_tables(dir, rows)
    mkpath(dir)
    f(x) = x isa AbstractFloat ? string(round(x; sigdigits = 5)) : string(x)
    line(io, xs...) = println(io, join(f.(xs), "\t"))
    open(joinpath(dir, "geometry.tsv"), "w") do io
        line(io, "law", "seed", "arm", "reading", "f1", "recall", "precision", "answered_empty", "recall_outer", "recall_crossing")
        foreach(r -> foreach(((name, g),) -> line(io, r.law, r.seed, r.arm, name, g.f1, g.recall, g.precision, g.answered, g.rare, g.crossing), r.geometry), rows)
    end
    open(joinpath(dir, "shares.tsv"), "w") do io
        line(io, "law", "seed", "arm", "axis", "clamp", "exact", "quadrature", "at_zeros")
        s(v) = join(f.(v), " ")
        foreach(r -> foreach(q -> line(io, r.law, r.seed, r.arm, q.c == 1 ? "x" : "y", q.v, s(q.p), s(q.quad), s(q.at)), r.mass.rows), rows)
    end
    open(joinpath(dir, "models.tsv"), "w") do io
        line(io, "law", "seed", "arm", "madds", "steps", "parameters", "seconds", "tv", "tv_zeros", "nats_below_law", "log_z")
        foreach(r -> line(io, r.law, r.seed, r.arm, r.cost.madds, r.cost.steps, r.cost.parameters, r.cost.clock, r.mass.tv, r.mass.tv_zeros, r.mass.below, r.mass.z), rows)
    end
end
main_report()
