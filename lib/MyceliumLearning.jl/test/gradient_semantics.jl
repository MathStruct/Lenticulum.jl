# L5: `gradient_semantics` names the derivative that `free_energy_gradient` returns. Each kind is computed here independently, by central
# differences of the function it names, and only the named one may agree.
module GradientSemanticsTests
using Test, Mycelium, MyceliumLearning, LenticulumCore, LinearAlgebra, ADTypes, Random, ForwardDiff, Zygote, DifferentiationInterface
include("support/adjoint_gaussian.jl")
const flat = LenticulumCore._flatten
F(s, g, p, st) = first(scalar_free_energy(s, g, p, st))
near(a, b) = isapprox(flat(a), flat(b); atol = 2e-6, rtol = 2e-6)
run!(s, g, sched, p, st, n) = (foreach(_ -> sweep!(s, g, sched, p, st), 1:n); s)

@testset "the named derivative, and only that one" begin
    for coupling in (ExactCoupling(), PathwiseCoupling())
        g, p, st = adjoint_gaussian_graph(; loopy = true, coupling)
        sched = flooding_schedule(g)
        early = run!(MessageStore(g), g, sched, p, st, 4)                         # not converged
        at_store = MyceliumLearning._envelope_gradient(early, g, p, st)
        replayed = parameter_gradient(q -> F(run!(MessageStore(g), g, sched, q, st, 4), g, q, st), p)
        converged = parameter_gradient(q -> F(run!(MessageStore(g), g, sched, q, st, 400), g, q, st), p)
        @test !near(at_store, replayed) && !near(replayed, converged) && !near(at_store, converged)
        for (options, kind, beliefs, n, value) in (
                ((;), :envelope, :store, nothing, at_store),
                ((; schedule = sched, nsweeps = 4), :replay, :replayed, 4, replayed),
                ((; schedule = sched, adjoint = :implicit), :implicit, :converged, nothing, converged))
            x = gradient_semantics(early, g, p, st; ad = AutoForwardDiff(), options...)
            @test (x.kind, x.beliefs, x.nsweeps) == (kind, beliefs, n)
            @test !x.partial && !x.estimate && !x.surrogate && x.held == (beliefs === :store ? [:u, :v, :w, :a, :b, :c] : Symbol[])
            G = free_energy_gradient(early, g, p, st; ad = AutoForwardDiff(), options...)
            @test [near(G, v) for v in (at_store, replayed, converged)] == [v === value for v in (at_store, replayed, converged)]
        end
    end
end

@testset "a factor held at its messages is named: its envelope is another quantity even at a fixed point" begin
    g, p, st = adjoint_gaussian_graph(; loopy = true)
    sched = flooding_schedule(g)
    s = run!(MessageStore(g), g, sched, p, st, 400)
    converged = parameter_gradient(q -> F(run!(MessageStore(g), g, sched, q, st, 400), g, q, st), p)
    @test !near(free_energy_gradient(s, g, p, st; ad = AutoForwardDiff()), converged)
    @test gradient_semantics(s, g, p, st).held == [:u, :v, :w, :a, :b, :c]
    frozen, _, _ = adjoint_gaussian_graph(; loopy = true, freeze = :all)       # `u` has nothing to train
    @test gradient_semantics(s, frozen, p, st).held == [:v, :w, :a, :b, :c]
end

@testset "partial, estimated and surrogate replays, and what is refused" begin
    g, p, st = adjoint_gaussian_graph(; loopy = true, diagonal = true)
    s, sched = MessageStore(g), flooding_schedule(g)
    x = gradient_semantics(s, g, p, st; schedule = sched, nsweeps = 3)
    @test (x.kind, x.partial, x.nsweeps) == (:replay, true, 3) && occursin("not the free-energy gradient", sprint(show, x))
    x = gradient_semantics(s, g, p, st; schedule = sched, adjoint = :implicit)
    @test (x.kind, x.beliefs, x.partial) == (:envelope, :converged, false)         # LP-021, option 3
    diagonal, _, _ = adjoint_gaussian_graph(; loopy = true, coupling = DiagonalCoupling())
    x = gradient_semantics(s, diagonal, p, st; schedule = sched, nsweeps = 3)      # the schedule is not used
    @test (x.kind, x.beliefs, x.nsweeps) == (:envelope, :store, nothing)

    b = GraphBuilder(); variable!(b, :x)
    factor!(b, :source, AdjointUnary()); factor!(b, :loss, LossFactor((:x,), x -> only(x)^2))
    connect!(b, :source, :x, :x; coupling = ExactCoupling()); connect!(b, :loss, :x, :x; direction = Absorbing(), coupling = ScoreFunctionCoupling())
    score = build(b); ps = (source = p.u, loss = (;)); sts = (source = (;), loss = (;))
    x = gradient_semantics(MessageStore(score), score, ps, sts; schedule = SequentialSchedule(all_tasks(score)))
    @test x.kind === :replay && x.estimate && occursin("Monte Carlo", sprint(show, x))
    @test_throws ArgumentError gradient_semantics(MessageStore(score), score, ps, sts)
    @test_throws ArgumentError gradient_semantics(s, g, p, st; adjoint = :implicit)
    @test_throws ArgumentError gradient_semantics(s, g, p, st; adjoint = :other)

    b = GraphBuilder(); variable!(b, :x); variable!(b, :y)
    factor!(b, :source, AdjointUnary()); connect!(b, :source, :x, :x; coupling = ExactCoupling())
    factor!(b, :round, StraightThroughFactor(round, identity))
    connect!(b, :round, :in, :x; direction = Absorbing(), coupling = ExactCoupling()); connect!(b, :round, :out, :y; direction = Emitting(), coupling = ExactCoupling())
    through = build(b)
    x = gradient_semantics(MessageStore(through), through, (source = p.u, round = (;)), (source = (;), round = (;)); schedule = SequentialSchedule(all_tasks(through)))
    @test x.kind === :replay && x.surrogate && !x.estimate
end
end
