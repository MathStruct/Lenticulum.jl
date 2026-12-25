# Q55: a plate schedule used on another graph of the same structure. Its plans hold factors, so they must be those of
# the graph that is swept. Oracle: the schedule built from that graph, and the sequential schedule of the same tasks.
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, LuxCore, Random, Adapt, JLArrays
using LenticulumCore: scalar_free_energy

function so_graph(X; mean = 0.0, noise = 0.5, tie = true, d = size(X, 1))
    b = GraphBuilder()
    plate!(b, :pts, size(X, 2)) do p, i
        variable!(p, :z, d); variable!(p, :x, d)
        factor!(p, :prior, GaussianPrior(:z, fill(mean, d), Matrix(1.0I, d, d)))
        factor!(p, :lik, LinearConstraintFactor((x = d, z = d), d; noise)); factor!(p, :data, DataFactor(:x, X[:, i]); tie)
        connect!(p, :prior, :z, :z); connect!(p, :lik, :z, :z); connect!(p, :lik, :x, :x); connect!(p, :data, :x, :x; direction = Emitting())
    end
    return build(b)
end
so_ps(g, d) = (E = Matrix(1.0I, d, d); NamedTuple{parameter_keys(g)}(map(k -> k === :lik ? (A = (x = E, z = -0.7E), c = fill(0.2, d)) : NamedTuple(), parameter_keys(g))))
function so_run(g, sched, ps)
    m, _, st, s = infer!(g, sched, ps, NamedTuple())
    return [Array(getfield(m[replica_name(:z, i)], f)) for i in 1:only(plates(g)).n for f in (:η, :Λ)], first(scalar_free_energy(s, g, ps, st))
end

@testset "a plate schedule on another graph of the same structure (random)" begin
    for seed in 1:6
        rng = Xoshiro(seed); d, n = rand(rng, 1:2), rand(rng, 2:4); X = randn(rng, d, n)
        a = so_graph(X; tie = isodd(seed)); sched = plate_schedule(a); ps = so_ps(a, d); own = so_run(a, sched, ps)
        others = (so_graph(X .+ 3), so_graph(X; mean = 2.0), so_graph(X; noise = 3.0), so_graph(X; tie = iseven(seed)), so_graph(randn(rng, d, n)))
        for b in others, _ in 1:2                          # twice: with new plans, and with those kept
            new, old = so_run(b, plate_schedule(b), so_ps(b, d)), so_run(b, sched, so_ps(b, d))
            @test old == new
            seq = so_run(b, SequentialSchedule(tasks(sched)), so_ps(b, d))
            @test old[1] ≈ seq[1] rtol = 1e-12
            @test old[2] ≈ seq[2] rtol = 1e-12
        end
        @test so_run(a, sched, ps) == own                  # and back
        # the plans are used, not dropped: the messages are whole blocks
        b = others[1]; s = last(infer!(b, sched, so_ps(b, d), NamedTuple()))
        @test any(p -> p isa Mycelium._GroupPlan, Mycelium._plans_for(sched, b)) && Mycelium._plans_for(sched, b) === Mycelium._plans_for(sched, b)
        @test all(!isnothing, s.to_variable.blocks[[findfirst(r -> b.edges[r[1]].channel === :z && b.factors[b.edges[r[1]].factor].params === :lik, s.to_variable.rows)]])
    end
end

@testset "a host schedule on the device copy of its graph" begin
    X = randn(Xoshiro(1), 2, 3); g = so_graph(X); ps = so_ps(g, 2); sched = plate_schedule(g); dev = adapt(JLArray)
    ref = so_run(g, sched, ps); m, _, _, s = infer!(dev(g), sched, dev(ps), NamedTuple())
    @test m[replica_name(:z, 1)].η isa JLArray
    @test [Array(getfield(m[replica_name(:z, i)], f)) for i in 1:3 for f in (:η, :Λ)] ≈ ref[1] rtol = 1e-12
end

@testset "one schedule on several graphs at once" begin
    rng = Xoshiro(2); gs = [so_graph(randn(rng, 2, 3)) for _ in 1:8]; ps = so_ps(gs[1], 2); sched = plate_schedule(gs[1])
    refs = [so_run(g, plate_schedule(g), ps) for g in gs]
    for _ in 1:20
        out = fetch.([Threads.@spawn so_run(g, sched, ps) for g in gs])
        @test out == refs
    end
end
