using Test, MyceliumLearning, Mycelium, LenticulumCore

include(joinpath(@__DIR__, "..", "..", "LenticulumCore.jl", "test", "support", "thread_safety.jl"))

function q9_em_graph()
    b = GraphBuilder()
    plate!(b, :rep, 3) do p, i
        variable!(p, :x, 1)
        factor!(p, :prior, PriorFactor(:x, Gaussian(i, 2), _ -> 0.0))
        connect!(p, :prior, :x, :x)
    end
    return build(b)
end

@testset "Q9 EM on a shared graph" begin
    @info "Q9 MyceliumLearning" threads = Threads.nthreads()
    ps, st = (prior = (unused = [1.0],),), (;)
    alg = EM(ResidualSchedule(); mstep = (store, graph, p, t) -> p)
    run_em(g) = begin
        cache = Mycelium.init(EMProblem(g, ps, st), alg; iters = 1)
        p, energy, store = Mycelium.solve!(cache)
        messages = [m === nothing ? nothing : (m.belief.η, m.belief.Λ, m.iteration)
                    for m in store.to_variable]
        return (p, energy, messages)
    end
    expected = run_em(q9_em_graph())
    for _ in 1:3
        g = q9_em_graph()
        @test all(isequal(expected), q9_concurrent(_ -> run_em(g)))
        @test lock(() -> g.energy_rows[] !== nothing, g.polarity_lock)
    end
end
