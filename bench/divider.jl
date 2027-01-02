# The resistive divider of `test/runtests.jl` (`divider_graph`), with its resistors as arguments,
# the message store written as one vector (scalar variables), and a schedule's fixed point. Shared by
# the `bp_*.jl` benchmarks.
# Smoke: LENTICULUM_SMOKE=true (bench/smoke.jl) runs it with at most 40 fixed-point reference sweeps.

@isdefined(SMOKE) || const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
using Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Printf, Random
using MyceliumLearning
using LenticulumCore: GaussianBelief

const Vs = 10.0
const CircQ = fill(1e-3, 1, 1)
const Ones1 = ones(1, 1)

function divider_graph(R₁, R₂, pv)
    wp = fill(pv, 1, 1); b = GraphBuilder()
    for v in (:v, :i1, :i2); variable!(b, v, 1); end
    factor!(b, :ohm1, LinearConstraintFactor((v = 1, i1 = 1), 1; noise = CircQ))
    factor!(b, :ohm2, LinearConstraintFactor((v = 1, i2 = 1), 1; noise = CircQ))
    factor!(b, :kcl,  LinearConstraintFactor((i1 = 1, i2 = 1), 1; noise = CircQ))
    for (f, a, c) in ((:ohm1, :v, :i1), (:ohm2, :v, :i2), (:kcl, :i1, :i2))
        connect!(b, f, a, a; direction = Bidirectional()); connect!(b, f, c, c; direction = Bidirectional())
    end
    for v in (:v, :i1, :i2)
        factor!(b, Symbol(:reg, v), GaussianPrior(v, [0.0], wp))
        connect!(b, Symbol(:reg, v), v, v; direction = Bidirectional())
    end
    g = validate(build(b))
    ps = merge((ohm1 = (A = (v = Ones1, i1 = fill(R₁, 1, 1)), c = [Vs]),
                ohm2 = (A = (v = Ones1, i2 = fill(-R₂, 1, 1)), c = [0.0]),
                kcl  = (A = (i1 = Ones1, i2 = -Ones1), c = [0.0])),
               NamedTuple(Symbol(:reg, v) => NamedTuple() for v in (:v, :i1, :i2)))
    st = merge((ohm1 = NamedTuple(), ohm2 = NamedTuple(), kcl = NamedTuple()),
               NamedTuple(Symbol(:reg, v) => NamedTuple() for v in (:v, :i1, :i2)))
    return g, ps, st
end

# the store as one vector: (η, Λ) of every message; a message not yet Gaussian reads as NaN
_slots(s) = [(k, e) for k in (:to_factor, :to_variable) for e in eachindex(s.to_factor)]
_msgs(s, k) = k === :to_factor ? s.to_factor : s.to_variable
function getstate(s)
    x = Float64[]
    for (k, e) in _slots(s)
        m = _msgs(s, k)[e]
        b = m === nothing ? nothing : m.belief
        b isa GaussianBelief ? append!(x, (b.η[1], b.Λ[1])) : append!(x, (NaN, NaN))
    end
    return x
end
function setstate!(s, x)
    for (i, (k, e)) in enumerate(_slots(s))
        m = _msgs(s, k)[e]
        _msgs(s, k)[e] = Mycelium.Message(GaussianBelief([x[2i-1]], fill(x[2i], 1, 1), m.belief.improper), m.iteration)
    end
    return s
end

# a schedule's fixed point: its sweeps run until the residual has not improved for 200 sweeps
# (its rounding floor), returned as a store and as a vector
function fixed_store(g, ps, st, sched; cap = (SMOKE ? 40 : 400_000))
    s = MessageStore(g); best, kbest = Inf, 0
    for k in 1:cap
        r, _ = sweep!(s, g, sched, ps, st)
        r < best && ((best, kbest) = (r, k))
        (r == 0 || k - kbest > 200) && break
    end
    return s
end
fixed_point(g, ps, st, sched; kw...) = getstate(fixed_store(g, ps, st, sched; kw...))

# An n × n grid of scalar variables with priors N(m_k, pv) and a link x_a − x_b ~ N(0, q) on every grid edge
# (`bp_grid.jl`, `compositional.jl`); the exact means solve J μ = h with J = I/pv + L/q.
function grid_graph(n, pv; q = 1.0, seed = 1)
    rng = Xoshiro(seed)
    m = randn(rng, n * n)
    name(i, j) = Symbol(:x, i, :_, j)
    idx(i, j) = (j - 1) * n + i
    b = GraphBuilder(); psd = Dict{Symbol,Any}(); L = zeros(n * n, n * n)
    for j in 1:n, i in 1:n
        variable!(b, name(i, j), 1)
        u = Symbol(:u, i, :_, j)
        factor!(b, u, GaussianPrior(:x, [m[idx(i, j)]], fill(pv, 1, 1)))
        connect!(b, u, :x, name(i, j); direction = Bidirectional())
        psd[u] = NamedTuple()
    end
    for j in 1:n, i in 1:n, (di, dj) in ((1, 0), (0, 1))
        (i + di <= n && j + dj <= n) || continue
        f = Symbol(:s, i, :_, j, :_, di)
        factor!(b, f, LinearConstraintFactor((a = 1, b = 1), 1; noise = fill(q, 1, 1)))
        connect!(b, f, :a, name(i, j); direction = Bidirectional())
        connect!(b, f, :b, name(i + di, j + dj); direction = Bidirectional())
        psd[f] = (A = (a = Ones1, b = -Ones1), c = [0.0])
        a, c = idx(i, j), idx(i + di, j + dj)
        L[a, a] += 1; L[c, c] += 1; L[a, c] -= 1; L[c, a] -= 1
    end
    g = validate(build(b))
    ps = NamedTuple(psd); st = NamedTuple(k => NamedTuple() for k in keys(ps))
    J = I / pv + L / q
    μ = J \ (m ./ pv)
    exact = Dict(name(i, j) => μ[idx(i, j)] for j in 1:n, i in 1:n)
    D = Diagonal(1 ./ sqrt.(diag(J)))
    ρR = maximum(abs, eigvals(Symmetric(Matrix(I - D * J * D))))   # of the normalised couplings
    return g, ps, st, exact, ρR
end
