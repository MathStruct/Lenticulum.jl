# I42: exact elimination in a small switching chain, by two orders and by a plan with a memory budget.
#
# Switches s_1 … s_T in {1, 2} form a Markov chain; x_1 ~ N(m, v), x_{t+1} = a_s x_t + b_s + noise of variance q_s
# with s = s_t; y_t = x_t + noise. Some x_t are clamped, which cuts the coupling of the switches. A potential is a
# table over switch assignments of quadratics -x'Λx/2 + h'x + g. Eliminating x_t integrates it out, with the
# determinant, or maximises over it. A switch can be eliminated only once no x in reach depends on it.
#
# 1. Three orders (states left to right, every second state first, forward in time with the switches): evidence, switch and state marginals, joint mode, against the
#    enumeration of all switch sequences with moments of the joint Gaussian. Peak table and the sum of all tables.
# 2. The determinant left out: which answers change.
# 3. Joint mode against the switch sequence of largest mass, over random instances.
# 4. A budget: a forward pass that merges components with equal current switch beyond B per switch.
#   julia bench/switching_elimination.jl   (standard libraries only; LENTICULUM_SMOKE=true: a short chain)
using LinearAlgebra: Symmetric, cholesky, diag, dot, logdet
using Printf: @printf
using Random: Xoshiro, randn

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const LOG2π = log(2π)
lse(v) = (m = maximum(v); m == -Inf ? m : m + log(sum(x -> exp(x - m), v)))

struct Chain
    first::Vector{Float64}        # p(s_1)
    P::Matrix{Float64}            # p(s_{t+1} | s_t)
    m::Float64; v::Float64
    a::Vector{Float64}; b::Vector{Float64}; q::Vector{Float64}
    y::Vector{Float64}; r::Float64
    clamp::Dict{Int,Float64}
end
T(c::Chain) = length(c.y)          # x_1 … x_T, switches s_1 … s_{T-1}

# --- reference: every sequence, moments of (x, y) jointly ---------------------------------------------

function enumerated(c)
    n = T(c)
    observed = sort!(collect(keys(c.clamp))); free = setdiff(1:n, observed)
    H = vcat([Float64(i == j) for i in 1:n, j in 1:n], [Float64(i == j) for i in observed, j in 1:n])
    data = vcat(c.y, [c.clamp[t] for t in observed])
    R = [i == j && i <= n ? c.r : 0.0 for i in eachindex(data), j in eachindex(data)]
    keep = vcat([t for t in 1:n], n .+ eachindex(observed))
    sequences = vec(collect(Iterators.product(ntuple(_ -> 1:2, n - 1)...)))
    out = map(sequences) do s
        μ, Σ = zeros(n), zeros(n, n)
        μ[1], Σ[1, 1] = c.m, c.v
        for t in 1:n-1
            k = s[t]
            μ[t+1] = c.a[k] * μ[t] + c.b[k]
            Σ[1:t, t+1] = c.a[k] * Σ[1:t, t]; Σ[t+1, 1:t] = Σ[1:t, t+1]
            Σ[t+1, t+1] = c.a[k]^2 * Σ[t, t] + c.q[k]
        end
        F = cholesky(Symmetric(H * Σ * H' + R)); e = data - H * μ
        prior = log(c.first[s[1]]) + sum((log(c.P[s[t], s[t+1]]) for t in 1:n-2); init = 0.0)
        mass = prior - (dot(e, F \ e) + logdet(F) + length(data) * LOG2π) / 2
        G = Σ * H'; mean = μ + G * (F \ e); post = Σ - G * (F \ G')
        # the density at its peak over the free x
        peak = mass - (isempty(free) ? 0.0 : (logdet(cholesky(Symmetric(post[free, free]))) + length(free) * LOG2π) / 2)
        (; s, mass, peak, mean, var = diag(post))
    end
    logZ = lse([o.mass for o in out]); p = [exp(o.mass - logZ) for o in out]
    return (; logZ, switches = [sum(p[k] for k in eachindex(out) if out[k].s[t] == 1) for t in 1:n-1],
        means = sum(p .* [o.mean for o in out]), vars = sum(p .* [o.var .+ abs2.(o.mean) for o in out]) .- abs2.(sum(p .* [o.mean for o in out])), mode = maximum(o.peak for o in out),
        mode_s = out[argmax([o.peak for o in out])].s, mass_s = out[argmax([o.mass for o in out])].s)
end

# --- elimination ----------------------------------------------------------------------------------------

struct Quad
    Λ::Matrix{Float64}; h::Vector{Float64}; g::Float64
end
struct Potential
    ss::Vector{Int}               # switches, sorted
    xs::Vector{Int}               # states, sorted
    table::Array{Quad}            # one axis of length 2 per switch
end
constant(ss, table) = Potential(ss, Int[], map(g -> Quad(zeros(0, 0), Float64[], g), table))

"-(c'x - d)²/2v with the normaliser of a density in the residual."
square(c, d, v) = Quad(c * c' / v, c * d / v, -(d^2 / v + log(v) + LOG2π) / 2)
function clamped(p::Potential, t, value)
    k = findfirst(==(t), p.xs)
    k === nothing && return p
    rest = setdiff(eachindex(p.xs), k)
    return Potential(p.ss, p.xs[rest], map(q -> Quad(q.Λ[rest, rest], q.h[rest] - q.Λ[rest, k] * value,
        q.g + q.h[k] * value - q.Λ[k, k] * value^2 / 2), p.table))
end
function potentials(c)
    n = T(c)
    out = [constant([1], log.(c.first)); [constant([t, t + 1], log.(c.P)) for t in 1:n-2]
        Potential(Int[], [1], fill(square([1.0], c.m, c.v))); [Potential(Int[], [t], fill(square([1.0], c.y[t], c.r))) for t in 1:n]
        [Potential([t], [t, t + 1], [square([-c.a[k], 1.0], c.b[k], c.q[k]) for k in 1:2]) for t in 1:n-1]]
    for (t, value) in c.clamp
        out = [clamped(p, t, value) for p in out]
    end
    return out
end

function multiply(ps)
    ss = sort!(unique(reduce(vcat, [p.ss for p in ps]))); xs = sort!(unique(reduce(vcat, [p.xs for p in ps])))
    table = map(CartesianIndices(ntuple(_ -> 2, length(ss)))) do I_
        Λ, h, g = zeros(length(xs), length(xs)), zeros(length(xs)), 0.0
        for p in ps
            q = p.table[(I_[findfirst(==(s), ss)] for s in p.ss)...]; at = [findfirst(==(x), xs) for x in p.xs]
            Λ[at, at] += q.Λ; h[at] += q.h; g += q.g
        end
        Quad(Λ, h, g)
    end
    return Potential(ss, xs, table)
end

"""
Eliminate the variables of `order`, `(:x, t)` or `(:s, t)`, and multiply what is left. `:sum` integrates and adds,
`:max` maximises both, `:nodet` integrates without the determinant. Returns the potential, the largest table and the sum of the tables formed.
"""
function eliminate(ps, order; mode = :sum)
    ps = copy(ps); peak = maximum(length(p.table) for p in ps); total = 0
    for (kind, t) in order
        inside(p) = t in (kind === :x ? p.xs : p.ss)
        any(inside, ps) || continue
        p = multiply(filter(inside, ps)); filter!(!inside, ps)
        peak = max(peak, length(p.table)); total += length(p.table)
        if kind === :x
            k = findfirst(==(t), p.xs); rest = setdiff(eachindex(p.xs), k)
            push!(ps, Potential(p.ss, p.xs[rest], map(p.table) do q
                λ = q.Λ[k, k]
                Quad(q.Λ[rest, rest] - q.Λ[rest, k] * q.Λ[k, rest]' / λ, q.h[rest] - q.Λ[rest, k] * q.h[k] / λ,
                    q.g + q.h[k]^2 / 2λ + (mode === :sum ? (LOG2π - log(λ)) / 2 : 0.0))
            end))
        else
            isempty(p.xs) || error("switch $t still selects a Gaussian: the result would be a mixture")
            k = findfirst(==(t), p.ss)
            g = dropdims(mapslices(mode === :max ? maximum : lse, map(q -> q.g, p.table); dims = k); dims = k)
            push!(ps, constant(setdiff(p.ss, t), g isa AbstractArray ? g : fill(g)))
        end
    end
    p = multiply(ps)
    return p, max(peak, length(p.table)), total
end

states_first(n) = [[(:x, t) for t in 1:n]; [(:s, t) for t in 1:n-1]]
alternate(n) = [[(:x, t) for k in 0:n for t in 2^k:2^(k+1):n]; [(:s, t) for t in 1:n-1]]
"Forward in time: each x, and after a clamped x the switches before it."
function forward(c)
    order = Tuple{Symbol,Int}[]; pending = Int[]
    for t in 1:T(c)
        if haskey(c.clamp, t)
            append!(order, (:s, s) for s in pending); empty!(pending)
        else
            push!(order, (:x, t))
        end
        t < T(c) && push!(pending, t)
    end
    return [order; [(:s, s) for s in pending]]
end

function answers(c, order; mode = :sum)
    ps = potentials(c); n = T(c)
    p, peak, work = eliminate(ps, order; mode)
    total = only(p.table).g
    switches = map(1:n-1) do t
        g = map(q -> q.g, eliminate(ps, filter(!=((:s, t)), order); mode)[1].table)
        mode === :max ? Float64(argmax(g)) : exp(g[1] - lse(g))
    end
    mode === :max && return (; total, switches, peak, work)
    means = map(1:n) do t
        haskey(c.clamp, t) && return c.clamp[t]
        # x_t stays, with the switches it is coupled to; the order's other steps come first
        lo = maximum((k for k in keys(c.clamp) if k < t); init = 0); hi = minimum((k for k in keys(c.clamp) if k > t); init = n)
        near = max(lo, 1):hi-1
        q, = eliminate(ps, filter(o -> o != (:x, t) && !(o[1] === :s && o[2] in near), order); mode)
        w = [e.g + e.h[1]^2 / 2e.Λ[1] + (mode === :sum ? (LOG2π - log(e.Λ[1])) / 2 : 0.0) for e in q.table]
        z = lse(w); sum(exp.(w .- z) .* [e.h[1] / e.Λ[1] for e in q.table])
    end
    return (; total, switches, means, peak, work)
end

"""
Forward pass over components (switch, weight, mean, variance), at most `B` per current switch: beyond that the two
lightest are merged with their mean and variance. Returns the log evidence, p(s_{T-1} = 1) and the mean of x_T.
"""
function budgeted(c, B)
    observe(w, m, v, z, r) = (S = v + r; K = v / S; (w - ((z - m)^2 / S + log(S) + LOG2π) / 2, m + K * (z - m), (1 - K) * v))
    function update(t, (w, m, v))
        w, m, v = observe(w, m, v, c.y[t], c.r)
        return haskey(c.clamp, t) ? observe(w, m, v, c.clamp[t], 0.0) : (w, m, v)
    end
    parts = [(s, (o = update(1, (0.0, c.m, c.v)); (o[1] + log(c.first[s]), o[2], o[3]))) for s in 1:2]
    peak = 2; last_ = parts
    for t in 1:T(c)-1
        moved = [(s, update(t + 1, (w, c.a[s] * m + c.b[s], c.a[s]^2 * v + c.q[s]))) for (s, (w, m, v)) in parts]
        last_ = moved
        t == T(c) - 1 && break
        parts = empty(parts)
        for s′ in 1:2
            group = [(w + log(c.P[s, s′]), m, v) for (s, (w, m, v)) in moved]
            while length(group) > B
                sort!(group; by = first, rev = true)
                (w2, m2, v2), (w1, m1, v1) = pop!(group), pop!(group)
                w = lse([w1, w2]); p, q = exp(w1 - w), exp(w2 - w); m = p * m1 + q * m2
                push!(group, (w, m, p * (v1 + (m1 - m)^2) + q * (v2 + (m2 - m)^2)))
            end
            append!(parts, (s′, g) for g in group)
        end
        peak = max(peak, length(parts))
    end
    ws = [o[1] for (_, o) in last_]; z = lse(ws)
    return (; logZ = z, last = sum(exp(o[1] - z) for (s, o) in last_ if s == 1), mean = sum(exp(o[1] - z) * o[2] for (_, o) in last_), peak)
end

function instance(rng, n; every = 0)
    a, b, q = [0.95, 0.6], [0.2, -0.5], [0.05, 1.0]
    P = [0.85 0.15; 0.25 0.75]; r = 0.5
    s = 1; x = randn(rng); xs = [x]
    for _ in 1:n-1
        x = a[s] * x + b[s] + sqrt(q[s]) * randn(rng); push!(xs, x)
        s = rand(rng) < P[s, 1] ? 1 : 2
    end
    y = xs .+ sqrt(r) .* randn(rng, n)
    return Chain([0.5, 0.5], P, 0.0, 1.0, a, b, q, y, r, every == 0 ? Dict{Int,Float64}() : Dict(t => xs[t] for t in 1+every:every:n-1))
end

function main()
    n = SMOKE ? 6 : 11
    base = instance(Xoshiro(42), n)
    println("chain of ", n, " states and ", n - 1, " switches: peak table, and largest error against the enumeration")
    @printf("  %-12s %-22s %6s %7s %10s %10s %10s %10s\n", "x clamped", "order", "peak", "sum", "evidence", "switches", "means", "mode")
    for every in (0, 5, 3, 2)
        c = instance(Xoshiro(42), n; every); ref = enumerated(c)
        for (what, order) in (("states left to right", states_first(n)), ("every second state", alternate(n)), ("forward in time", forward(c)))
            r, m = answers(c, order), answers(c, order; mode = :max)
            errors = (abs(r.total - ref.logZ), maximum(abs, r.switches - ref.switches), maximum(abs, r.means - ref.means), abs(m.total - ref.mode))
            @assert all(<(1e-8), errors) && Tuple(Int.(m.switches)) == ref.mode_s
            @printf("  %-12s %-22s %6d %7d %10.1e %10.1e %10.1e %10.1e\n", every == 0 ? "none" : "every $every", what, r.peak, r.work, errors...)
        end
    end
    try
        eliminate(potentials(base), [(:s, t) for t in 1:n-1])
        error("not refused")
    catch e
        println("  switches first: ", e.msg)
        @assert occursin("mixture", e.msg)
    end

    ref, bad = enumerated(base), answers(base, states_first(n); mode = :nodet)
    @printf("\ndeterminant left out: log evidence off by %.2f, switch marginals by up to %.3f, means by up to %.3f\n",
        bad.total - ref.logZ, maximum(abs, bad.switches - ref.switches), maximum(abs, bad.means - ref.means))
    @assert maximum(abs, bad.switches - ref.switches) > 1e-3

    trials = SMOKE ? 20 : 200; m = SMOKE ? 5 : 7
    differ = 0; ones_mode = 0; ones_mass = 0
    for seed in 1:trials
        o = enumerated(instance(Xoshiro(seed), m))
        differ += o.mode_s != o.mass_s
        ones_mode += count(==(1), o.mode_s); ones_mass += count(==(1), o.mass_s)
    end
    println("joint mode and heaviest switch sequence differ in ", differ, " of ", trials, " chains of ", m,
        "; share of the switch with the small noise ", round(ones_mode / trials / (m - 1); digits = 2), " and ", round(ones_mass / trials / (m - 1); digits = 2))

    println("\nbudget: components per current switch, forward pass over 20 chains of ", n, ", errors: median and largest")
    @printf("  %6s %6s %21s %21s %21s\n", "B", "peak", "log evidence", "p(last switch)", "mean of the last x")
    chains = [instance(Xoshiro(100 + k), n) for k in 1:(SMOKE ? 5 : 20)]; refs = enumerated.(chains)
    middle(v) = (s = sort(v); (s[cld(length(v), 2)] + s[length(v)÷2+1]) / 2)
    for B in (1, 2, 4, 8, 16, 2^(n - 2))
        rs = budgeted.(chains, B)
        e = (abs.([r.logZ - o.logZ for (r, o) in zip(rs, refs)]), abs.([r.last - o.switches[end] for (r, o) in zip(rs, refs)]),
            abs.([r.mean - o.means[end] for (r, o) in zip(rs, refs)]))
        @printf("  %6d %6d %10.1e %10.1e %10.1e %10.1e %10.1e %10.1e\n", B, maximum(r.peak for r in rs), middle(e[1]), maximum(e[1]), middle(e[2]), maximum(e[2]), middle(e[3]), maximum(e[3]))
        B == 2^(n - 2) && @assert maximum(maximum.(e)) < 1e-8
    end
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()          # not when `compositional.jl` includes it
