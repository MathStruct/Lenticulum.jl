# Smoothing a Kalman chain (I34, `lib/Mycelium.jl/src/chain.md`): the tree schedule, `chain_schedule`, and `smooth_chain` on arrays.
#
#     julia --project=bench bench/chain_smoother.jl
#
# Times are the minimum of several runs on one thread. Smoke (LENTICULUM_SMOKE=true): one short chain, one run.
using Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random, Printf

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const SIZES = SMOKE ? [(20, 2)] : [(100, 2), (1000, 2), (4000, 2), (1000, 8), (100_000, 2), (10_000, 8)]   # the last two on arrays only
const GRAPH_MAX = 4000                         # building larger graphs takes longer than the comparison is worth

function model(d)
    θ = 0.3; A = Matrix(0.95I, d, d); for i in 1:2:d-1; A[i:i+1, i:i+1] = 0.95 .* [cos(θ) -sin(θ); sin(θ) cos(θ)]; end
    return (; A, b = zeros(d), Q = Matrix(0.1I, d, d), H = Matrix(1.0I, 1, d), R = fill(0.5, 1, 1), m0 = zeros(d), P0 = Matrix(1.0I, d, d))
end
function chain_graph(m, y)
    b = GraphBuilder(); d = length(m.b); N = size(y, 2); two = (; direction = Bidirectional()); v(s, k) = Symbol(s, k); ps = Dict{Symbol,Any}(:f => (; m.A, m.b), :h => (A = m.H, b = [0.0]), :o => (;), :prior => (;))
    step, see = GaussianFactor(d => d; noise = m.Q), GaussianFactor(d => 1; noise = m.R)
    for k in 1:N; variable!(b, v(:x, k), d); variable!(b, v(:y, k), 1); end
    factor!(b, :prior, GaussianPrior(:x, m.m0, m.P0)); connect!(b, :prior, :x, :x1; two...)
    for k in 1:N
        k < N && (factor!(b, v(:f, k), step; params = :f); connect!(b, v(:f, k), :x, v(:x, k); two...); connect!(b, v(:f, k), :y, v(:x, k + 1); two...))
        factor!(b, v(:h, k), see; params = :h); connect!(b, v(:h, k), :x, v(:x, k); two...); connect!(b, v(:h, k), :y, v(:y, k); two...)
        factor!(b, v(:o, k), DataFactor(:y, y[:, k]); params = :o); connect!(b, v(:o, k), :y, v(:y, k); direction = Emitting())
    end
    return build(b), ps
end
best(f, n) = minimum(_ -> (GC.gc(false); @elapsed f()), 1:n)
# the textbook sequential filter and smoother on plain matrices, for scale
function rts(m, y)
    d, N = length(m.b), size(y, 2); ms, Ps, mp, Pp = [zeros(d) for _ in 1:N], [zeros(d, d) for _ in 1:N], [zeros(d) for _ in 1:N], [zeros(d, d) for _ in 1:N]
    a, P = m.m0, m.P0
    for k in 1:N
        mp[k], Pp[k] = a, P; S = cholesky(Symmetric(m.H * P * m.H' + m.R)); K = (P * m.H') / S
        ms[k] = a + K * (y[:, k] - m.H * a); Ps[k] = P - K * m.H * P; a, P = m.A * ms[k] + m.b, m.A * Ps[k] * m.A' + m.Q
    end
    for k in N-1:-1:1
        G = (Ps[k] * m.A') / cholesky(Symmetric(Pp[k+1])); ms[k] += G * (ms[k+1] - mp[k+1]); Ps[k] += G * (Ps[k+1] - Pp[k+1]) * G'
    end
    return ms, Ps
end

BLAS.set_num_threads(1)
println("| N | d | tree schedule (ms) | chain schedule (ms) | arrays, smooth_chain (ms) | sequential smoother (ms) | largest difference of the means |")
println("|---|---|---|---|---|---|---|")
for (N, d) in SIZES
    m = model(d); y = randn(Xoshiro(1), 1, N); n = SMOKE ? 1 : 5
    p = chain_potentials(m.A, m.b, m.Q; m.H, m.R, y, m.m0, m.P0)
    out = smooth_chain(p.J, p.h, p.Λ, p.η); tarr = best(() -> smooth_chain(p.J, p.h, p.Λ, p.η), n)
    ms, _ = rts(m, y); tseq = best(() -> rts(m, y), n)
    gap = maximum(abs, out.mean - reduce(hcat, ms)); ttree = tchain = NaN
    if N <= GRAPH_MAX
        g, dict = chain_graph(m, y); ks = parameter_keys(g)
        ps = NamedTuple{ks}(Tuple(dict[k] for k in ks)); st = (;)
        times = map((tree_schedule(g; root = :x1), chain_schedule(g; ends = (:x1, Symbol(:x, N))))) do sched
            run() = (s = MessageStore(g); propagate!(s, g, sched, ps, st); s)
            s = run(); t = best(run, min(n, 3))
            (t, reduce(hcat, [belief_mean(marginal(s, g, g.variable_index[Symbol(:x, k)])) for k in 1:N]))
        end
        ttree, tchain = first.(times); gap = max(gap, maximum(abs, times[1][2] - out.mean), maximum(abs, times[2][2] - out.mean))
    end
    @printf("| %d | %d | %s | %s | %.2f | %.2f | %.0e |\n", N, d, isnan(ttree) ? "–" : @sprintf("%.1f", 1e3ttree), isnan(tchain) ? "–" : @sprintf("%.1f", 1e3tchain), 1e3tarr, 1e3tseq, gap)
end
