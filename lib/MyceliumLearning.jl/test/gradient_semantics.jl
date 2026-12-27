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

struct PointSource <: LenticulumCore.AbstractLenticulumFactor end                 # sends its parameter as a point
LenticulumCore.channels(::PointSource) = (LenticulumCore.Channel(:x, nothing),)
LenticulumCore.supported_polarities(::PointSource) = (Polarity(x = Unobserved()),)
LenticulumCore.supports_polarity(f::PointSource, p::Polarity) = p in supported_polarities(f)
LenticulumCore.islearnable(::PointSource) = true
Mycelium.factor_message(::PointSource, target::Symbol, pol, inputs, prior, ps, st) = (DiracBelief(ps.h), st)
Mycelium.local_free_energy(::PointSource, beliefs, ps, st) = (zero(eltype(ps.h)), st)

# LP-124, 54: a straight-through factor's Jacobian enters the adjoint solve as it enters a replay
@testset "the implicit adjoint through a straight-through factor is a surrogate" begin
    b = GraphBuilder(); variable!(b, :x); variable!(b, :y)
    factor!(b, :source, PointSource()); connect!(b, :source, :x, :x; direction = Emitting(), coupling = ExactCoupling())
    factor!(b, :round, StraightThroughFactor(x -> round.(x), identity))
    connect!(b, :round, :in, :x; direction = Absorbing(), coupling = ExactCoupling()); connect!(b, :round, :out, :y; direction = Emitting(), coupling = ExactCoupling())
    factor!(b, :loss, LossFactor((:y,), y -> only(y)^2)); connect!(b, :loss, :y, :y; direction = Absorbing(), coupling = ExactCoupling())
    g = build(b); ps, st = (source = (h = [1.2],), round = (;), loss = (;)), (source = (;), round = (;), loss = (;))
    s, sched = MessageStore(g), flooding_schedule(g); options = (; schedule = sched, adjoint = :implicit)
    G = free_energy_gradient(s, g, ps, st; ad = AutoForwardDiff(), options...)
    value = parameter_gradient(q -> F(run!(MessageStore(g), g, sched, q, st, 10), g, q, st), ps)
    @test only(value.source.h) == 0 && only(G.source.h) ≈ 2                    # d(round(h)²)/dh is 0, with the surrogate 2·round(h)
    x = gradient_semantics(s, g, ps, st; options...)
    @test x.kind === :implicit && x.surrogate && occursin("surrogate", sprint(show, x))
end

# LP-124, 74: `surrogate` says that the gradient depends on the surrogate, asked of the gradient itself for every way of cutting the factor's edges
@testset "a straight-through factor behind a cut" begin
    for in_ in (ExactCoupling(), DiagonalCoupling()), out in (ExactCoupling(), DiagonalCoupling()), adjoint in (:unrolled, :implicit)
        grads = map((identity, x -> 3 .* x)) do surrogate
            b = GraphBuilder(); variable!(b, :x); variable!(b, :y)
            factor!(b, :source, PointSource()); connect!(b, :source, :x, :x; direction = Emitting(), coupling = ExactCoupling())
            factor!(b, :round, StraightThroughFactor(x -> round.(x), surrogate))
            connect!(b, :round, :in, :x; direction = Absorbing(), coupling = in_); connect!(b, :round, :out, :y; direction = Emitting(), coupling = out)
            factor!(b, :loss, LossFactor((:y,), y -> only(y)^2)); connect!(b, :loss, :y, :y; direction = Absorbing(), coupling = ExactCoupling())
            g = build(b); ps, st = (source = (h = [1.2],), round = (;), loss = (;)), (source = (;), round = (;), loss = (;))
            options = adjoint === :implicit ? (; schedule = flooding_schedule(g), adjoint) : (; schedule = flooding_schedule(g), nsweeps = 4)
            x = gradient_semantics(MessageStore(g), g, ps, st; options...)
            (only(free_energy_gradient(MessageStore(g), g, ps, st; ad = AutoForwardDiff(), options...).source.h), x)
        end
        @test grads[1][2].surrogate == (grads[1][1] != grads[2][1])
        @test grads[1][2].surrogate == (in_ isa ExactCoupling && out isa ExactCoupling)
    end
end

# LP-124, 55: the coupled drivers hold factors at fixed messages too, those of the replay or of the converged fixed point
@testset "factors held by the coupled drivers" begin
    # `a` has diagonal edges only, the others exact ones; no factor has a `factor_belief`
    g0, p, st = adjoint_gaussian_graph(; loopy = true)
    b = GraphBuilder(); foreach(v -> variable!(b, v), (:x, :y, :z))
    for (f, v) in ((:u, :x), (:v, :y), (:w, :z)); factor!(b, f, AdjointUnary()); connect!(b, f, :x, v; coupling = ExactCoupling()); end
    for (f, v, w) in ((:a, :x, :y), (:b, :y, :z), (:c, :z, :x))
        coupling = f === :a ? DiagonalCoupling() : ExactCoupling()
        factor!(b, f, AdjointPair()); connect!(b, f, :x, v; coupling); connect!(b, f, :y, w; coupling)
    end
    g = build(b); sched = flooding_schedule(g); empty_store = MessageStore(g)
    fixed(s) = parameter_gradient(q -> first(local_free_energy(AdjointPair(), messages_into(s, g, 4), q, (;))), p.a).k       # `a`'s term at its messages
    replayed, converged = run!(MessageStore(g), g, sched, p, st, 4), run!(MessageStore(g), g, sched, p, st, 400)
    @test g.factors[4].name === :a

    options = (; schedule = sched, nsweeps = 4)
    @test free_energy_gradient(empty_store, g, p, st; ad = AutoForwardDiff(), options...).a.k ≈ fixed(replayed) atol = 1e-6
    x = gradient_semantics(empty_store, g, p, st; options...)
    @test (x.kind, x.beliefs, x.held) == (:replay, :replayed, [:a])

    options = (; schedule = sched, adjoint = :implicit)
    @test free_energy_gradient(empty_store, g, p, st; ad = AutoForwardDiff(), options...).a.k ≈ fixed(converged) atol = 1e-6
    x = gradient_semantics(empty_store, g, p, st; options...)
    @test (x.kind, x.beliefs, x.held) == (:envelope, :converged, [:u, :v, :w, :a, :b, :c])
    @test all(isnothing, empty_store.to_variable)                                                                      # the store is not touched
    @test_throws ArgumentError gradient_semantics(empty_store, g, p, st; options..., maxsweeps = 2)

    @test isempty(gradient_semantics(empty_store, g0, p, st; schedule = sched, nsweeps = 4).held)                    # nothing cut, nothing held
end

# LP-124, 56: `parameter_step` differentiates at the rule's look-ahead, so `train!` has to ask there
struct SwitchingUnary <: LenticulumCore.AbstractLenticulumFactor end               # `AdjointUnary` with a belief for h ≥ 0 only
const AU = AdjointUnary()
LenticulumCore.channels(::SwitchingUnary) = LenticulumCore.channels(AU)
LenticulumCore.supported_polarities(::SwitchingUnary) = supported_polarities(AU)
LenticulumCore.supports_polarity(::SwitchingUnary, p::Polarity) = supports_polarity(AU, p)
LenticulumCore.islearnable(::SwitchingUnary) = true
Mycelium.uses_cavity(::SwitchingUnary) = true
Mycelium.factor_message(::SwitchingUnary, target::Symbol, pol, inputs, prior, ps, st) = factor_message(AU, target, pol, inputs, prior, ps, st)
Mycelium.local_free_energy(::SwitchingUnary, beliefs, ps, st) = local_free_energy(AU, beliefs, ps, st)
function Mycelium.factor_belief(::SwitchingUnary, msgs, ps, st)
    ps.h < 0 && return nothing
    q, h = adjoint_qh(msgs.x); C = inv(ps.q + q); return (m = C * (ps.h + h), C = C)
end
Mycelium.belief_free_energy(::SwitchingUnary, b, ps, st) = (ps.q * (b.m^2 + b.C) / 2 - ps.h * b.m - log(2π * exp(1) * b.C) / 2, st)
@testset "train! names the derivative at the look-ahead" begin
    b = GraphBuilder(); variable!(b, :x)
    for f in (:s, :t); factor!(b, f, SwitchingUnary()); connect!(b, f, :x, :x); end
    g = build(b); ps, st = (s = (q = 1.0, h = 0.1), t = (q = 1.0, h = 1.0)), (s = (;), t = (;))
    rule = Mycelium.Nesterov(0.01, 0.9); state = (s = [0.0, -1.0], t = [0.0, 0.0])
    ahead = Mycelium.rule_get(rule, state.s, [1.0, 0.1])
    @test ahead[2] < 0
    go(optimiser_state) = train!(MessageStore(g), g, ps, st; schedule = tree_schedule(g), steps = 1, rule, optimiser_state).gradient
    @test go(state).held == [:s] && isempty(go(nothing).held)
end
end
