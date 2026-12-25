# U7: what does `train!(…; remember = :id)` save? Factor analysis of 2 latent variables whose replicas each hold a loop, with minibatches. The model is
# trained with few sweeps per step, from nothing or from each point's own messages, and then judged at converged messages on all the data.
# Numbers in `lib/MyceliumLearning.jl/src/train.md`.
#   julia --project=bench bench/remembered_starts.jl
using Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LuxCore, Printf, Random
const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const N, B, EPOCHS = SMOKE ? (6, 3, 2) : (200, 20, 30)

# z and v are tied by two constraints, tightly for a small `noise`: a loop on which messages need many sweeps
function model(n, noise; weight = 1)
    b = GraphBuilder()
    plate!(b, :pts, n; weight) do p, i
        variable!(p, :x, 3); foreach(v -> variable!(p, v, 1), (:z, :v))
        factor!(p, :data, InputFactor(:y, i)); connect!(p, :data, :y, :x; direction = Emitting())
        factor!(p, :lik, LinearConstraintFactor((x = 3, z = 1, v = 1), 3; noise = 0.3); freeze = ((:A, :x),))
        connect!(p, :lik, :x, :x; direction = Absorbing()); connect!(p, :lik, :z, :z); connect!(p, :lik, :v, :v)
        for (k, v) in ((:pz, :z), (:pv, :v)); factor!(p, k, GaussianPrior(:x, 0.0, 1.0)); connect!(p, k, :x, v); end
        factor!(p, :c, LinearConstraintFactor((s = 1, t = 1), 1; noise); freeze = :all); connect!(p, :c, :s, :z); connect!(p, :c, :t, :v)
    end
    return build(b)
end
const PLATES = get(ENV, "BATCHED", "true") == "true"          # BATCHED=false: message by message, as for factors without a batched method
order(g) = !PLATES ? SequentialSchedule(all_tasks(g)) : (es = Set(only(plates(g)).edges[:, 1]); plate_schedule(g, [t for t in all_tasks(g) if t.edge in es]))
start(g) = (rng = Xoshiro(3); one_ = [1.0;;]; ps = LuxCore.initialparameters(rng, g);
    merge(ps, (lik = (A = (x = [1.0 0 0; 0 1 0; 0 0 1], z = -0.3 .* randn(rng, 3, 1), v = -0.3 .* randn(rng, 3, 1)), c = zeros(3)), c = (A = (s = one_, t = -one_), c = [0.0]))))

println(PLATES ? "sweeps batched over the plate" : "sweeps message by message")
for noise in (1.0, 0.1)
    rng = Xoshiro(1); z = randn(rng, 1, N); X = randn(rng, 3, 1) * z + randn(rng, 3, 1) * (z + sqrt(noise) .* randn(rng, 1, N)) + sqrt(0.3) .* randn(rng, 3, N)
    full = model(N, noise); g = model(B, noise; weight = N // B); ps0 = start(full); steps = EPOCHS * cld(N, B)
    judge(ps) = (s = MessageStore(full); st = with_data(full, LuxCore.initialstates(rng, full); data = X); o = order(full);
        foreach(_ -> sweep!(s, full, o, ps, st), 1:(SMOKE ? 20 : 300)); first(scalar_free_energy(s, full, ps, st)) / N)
    batches = [(perm = randperm(Xoshiro(100 + e), N); [perm[i:min(i + B - 1, N)] for i in 1:B:N]) for e in 1:EPOCHS] |> Iterators.flatten |> collect
    println("noise of the tie $noise; free energy per point at the start ", round(judge(ps0); digits = 4))
    for sweeps in (1, 2, 5, 20, 100), remember in (nothing, :id)
        SMOKE && sweeps > 2 && continue
        data = [remember === nothing ? (data = X[:, i],) : (data = X[:, i], id = i) for i in batches]
        run(steps) = train!(g, ps0, LuxCore.initialstates(rng, g); schedule = order(g), sweeps, steps, data, remember, rule = Momentum(2e-4, 0.9))
        run(2); t = @elapsed r = run(steps)
        @printf("  %3d sweeps, %-22s trained to %.4f   %.2f ms per step\n", sweeps, remember === nothing ? "from nothing" : "from the point's own", judge(r.ps), 1e3t / steps)
    end
end
