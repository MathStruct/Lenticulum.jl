# Regression tests from Codex's review of Q11c (`vault/Design/Solver Caches.md`, C3 and C9):
# finding 1, EM `reinit!` with `reset = true` throws; finding 3, `reinit!` with a new parameter tree
# keeps stale learnable keys; finding 5, `fit_em` refuses a store that is not a `MessageStore`;
# finding 8, the cache compared with the frozen `fit_em` loop of before Q11c, warm stores and
# `reinit!` included.

using Test, MyceliumLearning, Mycelium, LenticulumCore
using Mycelium: init, solve!
include(joinpath(@__DIR__, "support", "fit_em_reference.jl"))
using .FitEMReference: fit_em_reference

# One learnable prior; the M-step keeps the parameters (Codex's probe). Enough for the loop's
# bookkeeping, the SQUAREM branch and the stores; the numerical EM fixtures are in Lenticulum's
# `test/solver_caches.jl`.
const _em_prior = PriorFactor(:x, Gaussian([1.0], fill(2.0, 1, 1)), _ -> 0)
LenticulumCore.islearnable(::typeof(_em_prior)) = true
function _em_graph()
    b = GraphBuilder()
    variable!(b, :x, 1)
    factor!(b, :p, _em_prior)
    connect!(b, :p, :x, :x)
    return build(b)
end
_keep(s, g, p, t) = p

# A store that is not a `MessageStore`: it counts sweeps and has a fixed free energy.
mutable struct _CountingStore <: Mycelium.AbstractMessageStore
    sweeps::Int
end
Mycelium.sweep!(s::_CountingStore, g::FactorGraph, sched, ps, st; damping::Real = 0.0) = (s.sweeps += 1; (0.0, st))
LenticulumCore.scalar_free_energy(s::_CountingStore, g::FactorGraph, ps, st) = (1.5, st)

@testset "Q11c EM cache review" begin
@testset "EM cache: reinit! with reset = true (Q11c review, finding 1)" begin
    g = _em_graph()
    sched = SequentialSchedule(all_tasks(g))
    alg = EM(sched; mstep = _keep)
    cache = init(EMProblem(g, (; p = (; x = 1.0)), NamedTuple()), alg; iters = 3, tol = -Inf)
    p1, F1, _ = solve!(cache)
    reinit!(cache)                                    # reset = true, the default
    p2, F2, _ = solve!(cache)
    @test p2 === p1 && F2 == F1
end

@testset "EM cache: reinit! with a new parameter tree (Q11c review, finding 3)" begin
    g = _em_graph()
    sched = SequentialSchedule(all_tasks(g))
    alg = EM(sched; accelerate = true, mstep = _keep)
    cache = init(EMProblem(g, (; p = (; x = 1.0)), NamedTuple()), alg; iters = 1)
    reinit!(cache; ps = NamedTuple(), reset = false)
    pr, Fr, _ = solve!(cache)
    pf, Ff, _ = solve!(init(EMProblem(g, NamedTuple(), NamedTuple()), alg; iters = 1))
    @test pr === pf && Fr == Ff
end

@testset "EM cache: a store of another type (Q11c review, finding 5)" begin
    g = _em_graph()
    sched = SequentialSchedule(all_tasks(g))
    ps = (; p = (; x = 1.0))
    s = _CountingStore(0)
    pe, Fe, se = fit_em(g, ps, NamedTuple(); schedule = sched, store = s, iters = 0)
    @test se === s && s.sweeps == 2 && Fe == [1.5] && pe === ps
end

@testset "EM cache against the frozen fit_em loop (Q11c review, finding 8)" begin
    g = _em_graph()
    sched = SequentialSchedule(all_tasks(g))
    ps = (; p = (; x = 1.0))
    for accelerate in (false, true), iters in (0, 1, 3), tol in (-Inf, 1e-8), warm in (false, true)
        kw = (; schedule = sched, iters, tol, accelerate, mstep = _keep)
        sr = warm ? (s = MessageStore(g); sweep!(s, g, sched, ps, NamedTuple()); s) : nothing
        sc = warm ? deepcopy(sr) : nothing
        pr, Fr, _ = fit_em_reference(g, ps, NamedTuple(); kw..., store = sr)
        pc, Fc, _ = solve!(init(EMProblem(g, ps, NamedTuple()), EM(sched; accelerate, mstep = _keep);
                                iters, tol, store = sc))
        @test pc === pr
        @test typeof(Fc) === typeof(Fr) && isequal(Fc, Fr)
    end
end
end
