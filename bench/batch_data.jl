# What a new batch costs (U6): a graph built with the batch's `DataFactor`s against one graph with
# `InputFactor`s that is given the batch in the state (`with_data`). Factor analysis on a plate of n points
# (d = 3, k = 2), as `bench/plates.jl`. One step is a grouped sweep from empty messages and the scalar free
# energy; both ways must give the same free energy, bit for bit.
#
# Run: julia --project=bench bench/batch_data.jl
using Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, LuxCore, Printf, Random

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const D, K, σ2 = 3, 2, 0.7

function fa_graph(obs, n)
    b = GraphBuilder()
    plate!(b, :obs, n) do p, i
        variable!(p, :z, K); variable!(p, :x, D)
        factor!(p, :prior, GaussianPrior(:z, zeros(K), Matrix(1.0I, K, K)))
        factor!(p, :lik, LinearConstraintFactor((x = D, z = K), D; noise = σ2)); factor!(p, :data, obs(i))
        connect!(p, :prior, :z, :z); connect!(p, :lik, :z, :z)
        connect!(p, :lik, :x, :x; direction = Absorbing()); connect!(p, :data, :x, :x; direction = Emitting())
    end
    return build(b)
end
function step(g, sched, s, ps, st)
    _, st = sweep!(s, g, sched, ps, st)
    return first(scalar_free_energy(s, g, ps, st))
end
median_ms(f, k) = (f(); ts = [(@elapsed f()) for _ in 1:k]; 1e3 * sort(ts)[cld(k, 2)])

function run()
    println("median time per batch in ms; `build` is the graph and its schedule, `step` a sweep and the free energy")
    @printf("  %6s | %10s %10s %10s | %10s %10s | %s\n", "n", "build", "step", "together", "with_data", "step", "same free energy")
    reps = SMOKE ? 1 : 15
    for n in (SMOKE ? (5,) : (10, 100, 1000))
        rng = Xoshiro(n)
        X = randn(rng, D, n)
        g = fa_graph(i -> InputFactor(:x, i), n); sched = plate_schedule(g)
        ps = LuxCore.initialparameters(rng, g); st0 = LuxCore.initialstates(rng, g); s = MessageStore(g)
        fresh() = (h = fa_graph(i -> DataFactor(:x, X[:, i]), n); (h, plate_schedule(h)))
        h, hs = fresh()
        F1 = (reset!(s); step(g, sched, s, ps, with_data(g, st0; data = X)))
        F2 = step(h, hs, MessageStore(h), ps, st0)
        st = with_data(g, st0; data = X)
        tb = median_ms(fresh, reps)
        ts = median_ms(() -> step(h, hs, MessageStore(h), ps, st0), reps)
        tt = median_ms(() -> (q = fresh(); step(q..., MessageStore(q[1]), ps, st0)), reps)
        td = median_ms(() -> with_data(g, st0; data = X), reps)
        t1 = median_ms(() -> (reset!(s); step(g, sched, s, ps, st)), reps)
        @printf("  %6d | %10.3f %10.3f %10.3f | %10.3f %10.3f | %s\n", n, tb, ts, tt, td, t1, F1 === F2)
        F1 === F2 || error("the two ways give different free energies: $F1, $F2")
    end
end
run()
