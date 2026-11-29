module MyceliumLearningJET

using Test, JET, MyceliumLearning, Mycelium, LenticulumCore
using MyceliumLearning: ImplicitSolvers, init, solve!, _add!, _replace_active, _replace_coordinates

const OWN = (MyceliumLearning, Mycelium, LenticulumCore, ImplicitSolvers)
include(joinpath(@__DIR__, "support", "normal_m_step.jl"))

# The unary normal and pin/relay fixture from the sample-gradient test.
struct NormalPrior{T} <: AbstractLenticulumFactor
    variance::T
end
LenticulumCore.channels(::NormalPrior) = (LenticulumCore.Channel(:x, 1),)
LenticulumCore.supported_polarities(::NormalPrior) = (Polarity(x=Unobserved()),)
LenticulumCore.supports_polarity(::NormalPrior, p::Polarity) = p[:x] isa Unobserved
LenticulumCore.islearnable(::NormalPrior) = true
Mycelium.factor_message(f::NormalPrior, ::Symbol, pol, msgs, prior, ps, st) =
    (Gaussian(only(ps.mu), f.variance), st)
Mycelium.belief_free_energy(f::NormalPrior, b::DiracBelief, ps, st) =
    ((only(b.value) - only(ps.mu))^2 / (2f.variance), st)
Mycelium.local_free_energy(f::NormalPrior, msgs, ps, st) = belief_free_energy(f, msgs.x, ps, st)
Mycelium.factor_belief(::NormalPrior, msgs, ps, st) = msgs.x
MyceliumLearning.m_step(::NormalPrior, stats::MomentStats, ps, ::Tuple{}) =
    (mu=vec(stats.m) ./ stats.n[1],)

function graph(f)
    b = GraphBuilder()
    variable!(b, :x, 1)
    variable!(b, :pin, 1)
    factor!(b, :p, f)
    connect!(b, :p, :x, :x)
    factor!(b, :relay, RelayFactor(:x, :pin))
    connect!(b, :relay, :x, :x)
    connect!(b, :relay, :pin, :pin)
    return build(b)
end

keep_parameters(store, g, p, st) = p

@testset "Q3 JET: MyceliumLearning" begin
    @testset "Moment accumulation and parameter update" begin
        for T in (Float64, Float32)
            f, p = NormalPrior(T(0.7)), (mu=T[0.3],)
            stats = MomentStats{T}([:x], [1], T[2], fill(T(1), 1, 1), fill(T(3), 1, 1, 1))
            θ, step, ii = T[0.3, 1], T[0.1], [1]
            @test_opt target_modules = OWN MomentStats{T}([:x], [1], 1)
            @test_opt target_modules = OWN _add!(stats, stats)
            @test_opt target_modules = OWN _replace_coordinates(θ, ii, step)
            if T === Float32
                # Float32 active-tree flattening dispatches on vcat of an abstract tuple of arrays, and
                # its erased output reaches _replace_coordinates and _unflatten (parameter_tree.jl:111,
                # gradient.jl:242).
                @test length(JET.get_reports((@report_opt target_modules = OWN _replace_active((block=p, extra=T[1]), ii, step)))) <= 3
            else
                @test_opt target_modules = OWN _replace_active((block=p, extra=T[1]), ii, step)
            end
            @test_opt target_modules = OWN m_step(f, stats, p, ())
            @test_opt target_modules = OWN m_step_signature(f)
            @test_opt target_modules = OWN m_step(P32Normal(), stats, (μ=T[0.3],), ())
            rule = Nesterov(T(0.1), T(0.9))
            @test_opt target_modules = OWN rule_put(rule, zero(θ), θ, θ)
            straight = StraightThroughFactor(round, identity)
            @test_opt target_modules = OWN factor_message(straight, :out, nothing, (in=DiracBelief(T(0.4)),), nothing, (;), (;))
        end
    end
    @testset "Graph learning drivers" begin
        g = graph(NormalPrior(0.7))
        ps, st = (p=(mu=[0.3],),), (;)
        sch = tree_schedule(g)
        s = MessageStore(g)
        pin!(s, g, :pin, [1.2])
        sweep!(s, g, sch, ps, st)
        sampler = GibbsSampler(g, (:pin,))
        buffer = SampleBuffer(WindowFilter(4))
        record!(buffer, sampler, (pin=[1.2],), ps, st)
        alg = EM(sch; mstep=keep_parameters)
        problem = EMProblem(g, ps, st)
        cache = init(problem, alg; iters=1, store=s)
        # JET loses position/state-buffer invariants (Mycelium/passing.jl:428,444,464), and assumes
        # a negative state version can index an empty tree (gradient_couplings.jl:239). It sees
        # Missing even though the erased freeze/trait and row/state checks return Bool
        # (gradient.jl:272,283,285, Mycelium/free_energy.jl:267,307,311).
        @test length(JET.get_reports((@report_call target_modules = OWN parameter_step(s, g, ps, st; schedule=sch)))) <= 11
        # JET loses position/state-buffer invariants (Mycelium/passing.jl:428,444,464) and sees
        # Missing in erased freeze, trait and row/state checks whose results are Bool for these
        # fixtures (gradient.jl:272,283,285, Mycelium/free_energy.jl:267,307,311).
        @test length(JET.get_reports((@report_call target_modules = OWN free_energy_gradient(s, g, ps, st)))) <= 10
        # JET sees Missing from the row check on erased factor types. Their islearnable traits
        # return Bool on this graph (Mycelium/free_energy.jl:267).
        @test length(JET.get_reports((@report_call target_modules = OWN em_step(s, g, ps, st)))) <= 1
        # JET sees Missing from the row check on erased factor types. Their islearnable traits
        # return Bool on this graph (Mycelium/free_energy.jl:267).
        @test length(JET.get_reports((@report_call target_modules = OWN moment_statistics(s, g, ps, st)))) <= 1
        # JET sees Missing in the erased freeze/trait and row/state checks, which return Bool on
        # the fixture (gradient.jl:272,283,285, Mycelium/free_energy.jl:267,307,311). It also
        # assumes negative state versions can index an empty state (gradient_couplings.jl:239).
        @test length(JET.get_reports((@report_call target_modules = OWN sample_gradient(buffer, sampler, ps, st)))) <= 8
        # JET sees Missing in erased islearnable and _empty_graph_state checks, whose fixture
        # methods return Bool (Mycelium/free_energy.jl:267,307,311).
        @test length(JET.get_reports((@report_call target_modules = OWN fit_em(g, ps, st; schedule=sch, store=s, iters=1, mstep=keep_parameters)))) <= 3
        @test_call target_modules = OWN init(problem, alg; iters=1, store=s)
        # JET sees Missing in erased islearnable and _empty_graph_state checks, whose fixture
        # methods return Bool (Mycelium/free_energy.jl:267,307,311).
        @test length(JET.get_reports((@report_call target_modules = OWN solve!(cache)))) <= 3
        @test_call target_modules = OWN reinit!(cache; reset=false)

        # Execute calls for which JET loses the graph/tree invariants.
        @test first(parameter_step(s, g, ps, st; schedule=sch)).p.mu != ps.p.mu
        @test all(isfinite, free_energy_gradient(s, g, ps, st).p.mu)
        @test em_step(s, g, ps, st) == ps
        @test isempty(moment_statistics(s, g, ps, st))
        @test all(isfinite, sample_gradient(buffer, sampler, ps, st).p.mu)
        @test first(fit_em(g, ps, st; schedule=sch, store=s, iters=1, mstep=keep_parameters)) == ps
        @test first(solve!(cache)) == ps
    end
    @testset "Clustered moment statistics" begin
        b = GraphBuilder()
        variable!(b, :x, 1)
        factor!(b, :normal, P32Normal())
        connect!(b, :normal, :x, :x)
        factor!(b, :prior, PriorFactor(:x, Gaussian(0.2, 2.0), _ -> false))
        connect!(b, :prior, :x, :x)
        g = cluster(build(b), :joint, [:normal])
        ps = (joint=(normal=(μ=[0.6],),),)
        _, _, st, store = infer!(g, tree_schedule(g), ps, (;))
        # JET sees Missing from the erased factor learning predicate in the plate-row path. This
        # cluster is unplated and its traits return Bool (Mycelium/free_energy.jl:267).
        @test length(JET.get_reports((@report_call target_modules = OWN moment_statistics(store, g, ps, st)))) <= 1
        # The same erased factor learning predicate as moment_statistics. The clustered normal's
        # runtime result agrees with the analytic posterior mean (Mycelium/free_energy.jl:267).
        @test length(JET.get_reports((@report_call target_modules = OWN em_step(store, g, ps, st)))) <= 1
        @test only(moment_statistics(store, g, ps, st)[(:joint, :normal)][2].m) ≈ 7 / 15
        @test only(em_step(store, g, ps, st).joint.normal.μ) ≈ 7 / 15
    end
end

end
