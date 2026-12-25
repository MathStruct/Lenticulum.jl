# Many small models solved one by one and as one graph (`graph_batch`, I36): Kalman smoothing of `n` separate sequences of `T` steps and `d`
# dimensions with shared dynamics, by one tree schedule each. Checks that the marginals agree, and times `infer!` and one sweep.
#
# Recorded in `lib/Mycelium.jl/src/graph_batch.md`.
# Run:  julia -t 1 --project=bench bench/graph_batch.jl
# Smoke: LENTICULUM_SMOKE=true (bench/smoke.jl) runs one small size.

@isdefined(provenance) || include(joinpath(@__DIR__, "provenance.jl"))
abspath(PROGRAM_FILE) == (@__FILE__) && provenance()
const SMOKE_GB = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
using Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random, Printf

function sequence(y)
    d, T = size(y); b = GraphBuilder()
    foreach(t -> (variable!(b, Symbol(:x, t), d); variable!(b, Symbol(:y, t), d)), 1:T)
    factor!(b, :prior, GaussianPrior(:x, zeros(d), Matrix(1.0I, d, d))); connect!(b, :prior, :x, :x1)
    for t in 1:T
        if t > 1
            k = Symbol(:dyn, t); factor!(b, k, LinearConstraintFactor((x = d, z = d), d; noise = 0.1); params = :dyn)
            connect!(b, k, :x, Symbol(:x, t - 1)); connect!(b, k, :z, Symbol(:x, t))
        end
        k = Symbol(:lik, t); factor!(b, k, LinearConstraintFactor((x = d, y = d), d; noise = 0.5); params = :lik)
        connect!(b, k, :x, Symbol(:x, t)); connect!(b, k, :y, Symbol(:y, t))
        k = Symbol(:data, t); factor!(b, k, DataFactor(:y, y[:, t])); connect!(b, k, :y, Symbol(:y, t); direction = Emitting())
    end
    return build(b)
end
best(f; k = SMOKE_GB ? 1 : 5) = (f(); minimum(@elapsed(f()) for _ in 1:k))

function run_size(T, d, n)
    rng = Xoshiro(1); E = Matrix(1.0I, d, d); A = 0.9 * Matrix(qr(randn(rng, d, d)).Q)
    gs = [sequence(randn(rng, d, T)) for _ in 1:n]
    ps = NamedTuple{parameter_keys(gs[1])}(map(k -> k === :dyn ? (A = (x = A, z = -E), c = zeros(d)) :
                                                    k === :lik ? (A = (x = E, y = -E), c = zeros(d)) : NamedTuple(), parameter_keys(gs[1])))
    graph_batch(gs); build_s = @elapsed gb = graph_batch(gs)
    one = tree_schedule(gs[1]); lift_s = @elapsed all_ = plate_schedule(gb, one)
    alone() = [infer!(g, one, ps, NamedTuple()) for g in gs]
    batch() = infer!(gb, all_, ps, NamedTuple())
    ra, rb = alone(), batch()
    err = maximum(norm(rb[1][replica_name(Symbol(:x, t), i)].η - ra[i][1][Symbol(:x, t)].η, Inf) for t in 1:T, i in 1:n)
    err < 1e-9 || error("the batch differs from the single runs by $err")
    ta, tb = best(alone), best(batch)
    sa = best(() -> foreach(i -> sweep!(ra[i][4], gs[i], one, ps, NamedTuple()), 1:n)); sb = best(() -> sweep!(rb[4], gb, all_, ps, NamedTuple()))
    @printf("| %d | %d | %d | %.1f | %.1f | %.1f | %.1f | %.2f | %.1f | %.0f | %.0f | %.0e |\n", T, d, n, 1e3ta, 1e3tb, ta / tb, 1e3sa, 1e3sb, sa / sb, 1e3build_s, 1e3lift_s, err)
end
println("| T | d | n | infer! alone, ms | batch, ms | ratio | sweep alone, ms | batch, ms | ratio | build, ms | schedule, ms | largest difference |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
foreach(s -> run_size(s...), SMOKE_GB ? [(3, 2, 3)] : [(5, 2, 10), (5, 2, 100), (20, 2, 100), (20, 8, 100), (5, 2, 1000), (20, 2, 1000)])
