# Regression tests from Codex's review of Q11c (`vault/Design/Solver Caches.md`, C3 and C8):
# finding 6, `reinit!(cache; reset = true)` must equal a fresh cache, Anderson's memory included;
# finding 7, `init` checks the keywords as `propagate!` does, before any sweep.

using Test, Mycelium, LenticulumCore
using Mycelium: init, solve!

# A schedule whose sweep maps the stored precision p to 2p + 1, seeded from `ps.seed`: Anderson
# mixing extrapolates it and rejects the result, which counts one restart (Codex's probe).
struct _AffineSweep <: Mycelium.AbstractSchedule end
function Mycelium.sweep!(s::MessageStore, g::FactorGraph, ::_AffineSweep, ps, st; damping::Real = 0.0)
    s.iteration += 1
    prev = s.to_variable[1]
    p = prev === nothing ? ps.seed : (only(prev.belief.Λ) - 1) / 2
    s.to_variable[1] = Mycelium.Message(LenticulumCore.GaussianBelief([0.0], fill(p, 1, 1)), s.iteration)
    return 1.0, st
end

@testset "Q11c inference cache review" begin
@testset "inference cache: init checks its keywords (Q11c review, finding 7)" begin
    b = GraphBuilder()
    variable!(b, :x, 1)
    factor!(b, :p, PriorFactor(:x, Gaussian([1.0], fill(2.0, 1, 1)), _ -> 0))
    connect!(b, :p, :x, :x)
    g = build(b)
    prob = InferenceProblem(g, NamedTuple(), NamedTuple())
    sched = flooding_schedule(g)
    @test_throws ArgumentError init(prob, sched; damping = 1.0)
    @test_throws ArgumentError init(prob, sched; criterion = :nothing)
    @test_throws ArgumentError init(prob, sched; rtol = -1.0)
    @test_throws ArgumentError init(prob, sched; rtol = 1e-3, tol = -1.0)
    @test init(prob, sched; damping = 0.5) isa InferenceCache
end

@testset "inference cache: reset = true forgets Anderson's memory (Q11c review, finding 6)" begin
    b = GraphBuilder()
    variable!(b, :x, 1)
    factor!(b, :p, PriorFactor(:x, Gaussian([1.0], fill(2.0, 1, 1)), _ -> 0))
    connect!(b, :p, :x, :x)
    g = build(b)
    as = AndersonSchedule(_AffineSweep())
    cache = init(InferenceProblem(g, (; seed = 15.0), NamedTuple()), as; maxsweeps = 3, criterion = :messages)
    solve!(cache)
    @test anderson_restarts(as, cache.store) >= 1
    reinit!(cache; ps = (; seed = 63.0))
    solve!(cache)
    fresh = init(InferenceProblem(g, (; seed = 63.0), NamedTuple()), as; maxsweeps = 3, criterion = :messages)
    solve!(fresh)
    @test anderson_restarts(as, cache.store) == anderson_restarts(as, fresh.store)
end
end
