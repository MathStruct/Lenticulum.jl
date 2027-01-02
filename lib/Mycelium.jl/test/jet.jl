module MyceliumJET

using Test, JET, Mycelium, LenticulumCore
using Mycelium: block_distance, combine_blocks, init, solve!
using LinearAlgebra: I
using Random: AbstractRNG, Xoshiro
import LuxCore

const OWN = (Mycelium, LenticulumCore)
include(joinpath(@__DIR__, "support", "affine.jl"))

# The data/relay chain and observed end of the chain used by the scheduling tests.
function chain(x; directed=false)
    b = GraphBuilder()
    variable!(b, :x, length(x))
    variable!(b, :y, length(x))
    factor!(b, :data, DataFactor(:x, x))
    factor!(b, :relay, RelayFactor(:in, :out))
    connect!(b, :data, :x, :x; direction=Emitting())
    connect!(b, :relay, :in, :x; direction=directed ? Absorbing() : Bidirectional())
    connect!(b, :relay, :out, :y; direction=directed ? Emitting() : Bidirectional())
    return build(b)
end

function data_plate(x)
    b = GraphBuilder()
    plate!(b, :observations, 2) do p, i
        variable!(p, :x, length(x))
        factor!(p, :data, DataFactor(:x, i .* x))
        connect!(p, :data, :x, :x; direction=Emitting())
    end
    return build(b)
end

@testset "Q3 JET: Mycelium" begin
    nt = (;)
    @testset "Messages, beliefs and blocks" begin
        for T in (Float64, Float32)
            x, y = T[1, 2], T[2, 3]
            P = Matrix{T}(I, 2, 2)
            b, c = GaussianBelief(x, P), GaussianBelief(y, P)
            d = DiracBelief(x)
            cats = [CategoricalBelief(T[0.25, 0.75]), CategoricalBelief(T[0.5, 0.5])]
            p = PriorFactor(:x, b, x -> sum(abs2, x) / 2)
            data = DataFactor(:x, x)
            relay = RelayFactor(:in, :out)
            @test_opt target_modules = OWN factor_message(data, :x, nothing, nt, nothing, nt, nt)
            @test_opt target_modules = OWN factor_message(p, :x, nothing, nt, nothing, nt, nt)
            @test_opt target_modules = OWN factor_message(relay, :out, nothing, (in=b,), nothing, nt, nt)
            @test_opt target_modules = OWN factor_messages([data, data], :x, nothing, nt, [nothing, nothing], nt, nt)
            @test_opt target_modules = OWN local_free_energy(data, (x=d,), nt, nt)
            @test_opt target_modules = OWN local_free_energy(p, (x=b,), nt, nt)
            @test_opt target_modules = OWN local_free_energy(relay, (in=b, out=c), nt, nt)
            @test_opt target_modules = OWN combine(b, c)
            @test_opt target_modules = OWN combine_with_overlap(b, c)
            @test_opt target_modules = OWN belief_logdensity(b, x)
            @test_opt target_modules = OWN belief_distance(b, c)
            @test_opt target_modules = OWN relative_residual(b, c, T(1e-6), T(1e-6))
            @test_opt target_modules = OWN damp(b, c, T(0.2))
            @test_opt target_modules = OWN variable_entropy(b)
            @test_opt target_modules = OWN point(b)
            @test_opt target_modules = OWN ep_project(b)
            @test_opt target_modules = OWN ep_divide(b, c)
            @test_opt target_modules = OWN sample_belief(Xoshiro(36), b)

            gb = GaussianBlock(hcat(x, y), P, falses(2))
            cb = CategoricalBlock(hcat(cats[1].logp, cats[2].logp), nothing)
            pb = PointBlock(hcat(x, y))
            @test_opt target_modules = OWN belief_block([b, c])
            @test_opt target_modules = OWN belief_block(cats)
            @test_opt target_modules = OWN replica(gb, 1)
            @test_opt target_modules = OWN replica(cb, 1)
            @test_opt target_modules = OWN replicas(pb)
            @test_opt target_modules = OWN nreplicas(gb)
            # The per-column fallback reaches the block classifier (blocks.jl:218–221, 274–278, 155–181).
            @test length(JET.get_reports((@report_opt target_modules = OWN combine_blocks(cb, cb)))) <= 3
            # The per-column fallback reaches the block classifier (blocks.jl:197–199, 274–278, 155–181).
            @test length(JET.get_reports((@report_opt target_modules = OWN combine_blocks(pb, pb)))) <= 3
            @test_opt target_modules = OWN block_distance(cb, cb)
            @test_opt target_modules = OWN block_distance(pb, pb)

            opt = OptimiserFactor(:p, Momentum(T(0.1), T(0.9)))
            @test_opt target_modules = OWN factor_message(opt, :p, nothing, nt, nothing, nt, (p=x, state=y))
            @test_opt target_modules = OWN optimiser_step(opt, y, x, y)
            @test_opt target_modules = OWN rule_get(opt.rule, y, x)
            @test_opt target_modules = OWN rule_put(opt.rule, y, x, y)

            table = TableFactor((a=2, b=2), T[0.1 -0.5; 0.2 0.6])
            table_inputs = (a=cats[1], b=cats[2])
            # The table coefficient T is reassigned and captured, so its eltype, index ranges, sums
            # and normalization dispatch (cluster.jl:164–179).
            @test length(JET.get_reports((@report_opt target_modules = OWN factor_message(table, :b, nothing, (a=cats[1],), nothing, nt, nt)))) <= 18
            @test_opt target_modules = OWN cluster_form(table, nt)
            cluster = as_cluster(table)
            cparams = (factor=nt,)
            frozen = factor_belief(cluster, table_inputs, cparams, nt)
            # JET hits a recursion limit on the form-producing map, then sees abstract fitted terms
            # at the all check and the graded result (cluster.jl:1041,1066,1071).
            @test length(JET.get_reports((@report_opt target_modules = OWN belief_free_energy(cluster, frozen, cparams, nt)))) <= 3
        end
    end
    @testset "Q3 JET: mixture blocks" begin
        for T in (Float64, Float32)
            P = Matrix{T}(I, 2, 2)
            info = T[1 2; 2 3]
            η = reshape(hcat(info, info .+ one(T)), 2, 2, 2)
            logw = fill(log(T(0.5)), 2, 2)
            mb = MixtureBlock(η, P, logw, false)
            cm = ComponentMixtureBlock(η, [P, 2P], logw, falses(2))
            gb = GaussianBlock(info, P, falses(2))
            @test_opt target_modules = OWN replica(mb, 1)
            @test_opt target_modules = OWN replica(cm, 1)
            @test_opt target_modules = OWN block_distance(mb, mb)
            @test_opt target_modules = OWN block_distance(cm, cm)
            @test_opt target_modules = OWN block_distance(gb, gb)
            @test_opt target_modules = OWN combine_blocks(gb, gb)
            # The per-replica fallback sees an abstract component vector (messages.jl:292)
            # and dispatches in belief_block (blocks.jl:273). Float32 also dispatches in the
            # normalization of logZ, which can widen in the proper-component branch (blocks.jl:248–264).
            reports = @report_opt target_modules = OWN combine_blocks(mb, gb)
            @test length(JET.get_reports(reports)) <= (T === Float64 ? 2 : 10)
            # The block product above also reaches the precision check and _ep_sites with
            # abstract types (plates.jl:776–777). The fallback dispatches through per-replica
            # projection/division (passing.jl:105–107) and belief_block (blocks.jl:155–184).
            reports = @report_opt target_modules = OWN ep_block(mb, gb)
            @test length(JET.get_reports(reports)) <= (T === Float64 ? 22 : 30)
        end
    end

    @testset "Graph execution" begin
        g = chain([2.0])
        gd = chain([2.0]; directed=true)
        gp = data_plate([2.0])
        for (graph, schedule) in ((g, SequentialSchedule(all_tasks(g))), (g, flooding_schedule(g)),
                                  (g, tree_schedule(g)), (g, spanning_tree_schedule(g)),
                                  (gd, forward_backward_schedule(gd)), (g, ResidualSchedule(; maxtasks=20)),
                                  (g, AndersonSchedule(flooding_schedule(g); m=2)),
                                  (g, hybrid_schedule(g)), (gp, plate_schedule(gp)))
            store = MessageStore(graph)
            # The ordinary sweep budgets cover the empty position table and the
            # state-buffer guard (passing.jl:428,464). Residual reports only the first.
            budget = schedule isa ResidualSchedule ? 1 : 2
            if schedule isa PlateSchedule
                # The plate driver adds six false positives. Declared channels are
                # Symbols, block predicates return Bool, and both branches assign logZ
                # or return (polarity_resolution.jl:132, blocks.jl:162–181,241–261).
                budget = 8
                reports = @report_call target_modules = OWN infer!(graph, schedule, nt, nt)
                @test length(JET.get_reports(reports)) <= 6
            else
                @test_call target_modules = OWN infer!(graph, schedule, nt, nt)
            end
            reports = @report_call target_modules = OWN sweep!(store, graph, schedule, nt, nt)
            @test length(JET.get_reports(reports)) <= budget
            # Exercise the concrete fixtures behind the sweep and plate budgets.
            @test first(sweep!(store, graph, schedule, nt, nt)) isa Real
            @test first(infer!(graph, schedule, nt, nt)) isa NamedTuple
        end
        schedule = tree_schedule(g)
        _, _, _, store = infer!(g, schedule, nt, nt)
        cache = init(InferenceProblem(g, nt, nt), schedule)
        @test_call target_modules = OWN init(InferenceProblem(g, nt, nt), schedule)
        @test_call target_modules = OWN solve!(cache)
        @test_call target_modules = OWN reinit!(cache)
        @test_call target_modules = OWN marginals(cache)
        @test_call target_modules = OWN marginal(store, g, variable(g, :y).id)
        # JET loses the position-table and state-buffer invariants (passing.jl:428,444,464) and
        # sees Missing in the dynamic islearnable and state predicates (free_energy.jl:267,311).
        # Actual traits and state checks return Bool.
        @test length(JET.get_reports((@report_call target_modules = OWN bethe_free_energy(store, g, nt, nt)))) <= 5
        # JET loses the position-table and state-buffer invariants (passing.jl:428,444,464) and
        # sees Missing in the dynamic islearnable and state predicates
        # (free_energy.jl:267,307,311). Actual traits and state checks return Bool.
        @test length(JET.get_reports((@report_call target_modules = OWN scalar_free_energy(store, g, nt, nt)))) <= 6
        @test_call target_modules = OWN chain_free_energy([1.0, 2.0])
        @test first(bethe_free_energy(store, g, nt, nt)) isa GradedEnergy
        @test isfinite(first(scalar_free_energy(store, g, nt, nt)))
    end
    @testset "Budgeted inference (I55)" begin
        card, scopes = [2, 2, 2], [[1, 2], [2, 3], [3, 1]]
        logs = [randn(Xoshiro(f), 4) for f in 1:3]
        t = Mycelium._LogTables(card, scopes, logs)
        @test_opt target_modules = OWN Mycelium._elimination_order(card, scopes, 1)
        @test_opt target_modules = OWN Mycelium._eliminate(card, scopes, logs, 1)
        @test_opt target_modules = OWN Mycelium._cut(t, Mycelium._table_ranges(t))
        @test_opt target_modules = OWN InferenceBudget(cost = 1, error = 1f-3)
        b = GraphBuilder()
        foreach(v -> variable!(b, v, 2), (:x, :y))
        for f in (:f, :g)
            factor!(b, f, TableFactor((x = 2, y = 2), [0.0 1.0; 1.0 0.0])); connect!(b, f, :x, :x); connect!(b, f, :y, :y)
        end
        g = build(b)
        @test_call target_modules = OWN inference_methods(g, :x, nt, nt)
        # `getfield` of an empty parameter tree in `_subtree` (passing.jl), as for the free energies above
        @test length(JET.get_reports((@report_call target_modules = OWN budgeted_infer(g, :x, nt, nt)))) <= 1
    end
    @testset "Graph store, construction and edits" begin
        g = chain([2.0])
        gd = chain([2.0]; directed=true)
        b = GraphBuilder(g)
        s = MessageStore(g)
        sch = tree_schedule(g)
        sweep!(s, g, sch, nt, nt)
        relay = factornode(g, :relay)
        xv = variable(g, :x)
        ei = first(edges_of_factor(g, relay.id))
        pol = Polarity(in=Observed(), out=Unobserved())
        @test_opt target_modules = OWN nvariables(g)
        @test_opt target_modules = OWN nfactors(g)
        @test_opt target_modules = OWN nedges(g)
        @test_opt target_modules = OWN variable(g, :x)
        @test_opt target_modules = OWN factornode(g, :relay)
        @test_opt target_modules = OWN edges_of_variable(g, xv.id)
        @test_opt target_modules = OWN edges_of_factor(g, relay.id)
        @test_opt target_modules = OWN variable_degree(g, xv.id)
        @test_opt target_modules = OWN factor_degree(g, relay.id)
        @test_opt target_modules = OWN channels_of(g, relay.id)
        @test_opt target_modules = OWN isconnected(g)
        @test_opt target_modules = OWN istree(g)
        @test_opt target_modules = OWN euler_characteristic(g)
        # The recursive topological visit closure captures itself, so the visit of the next node
        # dispatches (graph.jl:592,617).
        @test length(JET.get_reports((@report_opt target_modules = OWN isdag(gd)))) <= 2
        # The recursive topological visit closure captures itself, so the visit of the next node
        # dispatches (graph.jl:592,617).
        @test length(JET.get_reports((@report_opt target_modules = OWN topological_order(gd)))) <= 2
        @test_opt target_modules = OWN leaves(g)
        @test_opt target_modules = OWN can_emit(g, ei)
        @test_opt target_modules = OWN can_absorb(g, ei)
        @test_opt target_modules = OWN emits(Bidirectional())
        @test_opt target_modules = OWN absorbs(Bidirectional())
        @test_opt target_modules = OWN parameter_key(relay)
        @test_opt target_modules = OWN parameter_keys(g)
        @test_opt target_modules = OWN tied_factors(g, :relay)
        @test_opt target_modules = OWN bp_degree(g, xv.id)
        @test_opt target_modules = OWN counting_number(g, xv.id)
        @test_opt target_modules = OWN counting_numbers(g)
        @test_opt target_modules = OWN total_counting_number(g)
        @test_opt target_modules = OWN has_to_variable(s, ei)
        @test_opt target_modules = OWN has_to_factor(s, ei)
        @test_opt target_modules = OWN legal_targets(g, relay.id)
        @test_opt target_modules = OWN legal_sources(g, relay.id)
        @test_opt target_modules = OWN tasks(sch)
        @test_opt target_modules = OWN all_tasks(g)
        @test_opt target_modules = OWN islegal(g, first(tasks(sch)))
        @test_opt target_modules = OWN replica_name(:x, 1)
        @test_call target_modules = OWN available_channels(s, g, relay.id)
        @test_call target_modules = OWN excluded_marginal(s, g, xv.id, ei)
        @test_call target_modules = OWN messages_into(s, g, relay.id)
        @test_call target_modules = OWN marginals_into(s, g, relay.id)
        # JET sees Missing in membership of a Symbol in a tuple from erased channel declarations.
        # The fixture declares only Symbols (polarity_resolution.jl:132).
        @test length(JET.get_reports((@report_call target_modules = OWN resolve_polarity(g, relay.id, :out, (:in,))))) <= 1
        @test_call target_modules = OWN check_legal(g, relay.id, pol)
        @test_call target_modules = OWN step!(s, g, first(tasks(sch)), nt, nt)
        # JET loses the relation between the empty parameter tree and its empty position table. The
        # zero-slot branch returns directly at runtime (passing.jl:428).
        @test length(JET.get_reports((@report_call target_modules = OWN propagate!(s, g, sch, nt, nt)))) <= 1
        # JET loses position/state-buffer invariants and sees Missing in the erased factor
        # learning/state predicates (passing.jl:428,444,464, free_energy.jl:267,311).
        @test length(JET.get_reports((@report_call target_modules = OWN factor_free_energies(s, g, nt, nt)))) <= 5
        @test_call target_modules = OWN variable_corrections(s, g)
        # The factor type is erased in validation, so JET sees Missing in a membership test even
        # though this graph declares Symbol channels (polarity_resolution.jl:51).
        @test length(JET.get_reports((@report_call target_modules = OWN validate(g)))) <= 1
        # JET sees Missing from _isempty_tree on an erased parameter subtree. Its methods return
        # Bool on the fixture (polarity_resolution.jl:224).
        @test length(JET.get_reports((@report_call target_modules = OWN validate_parameters(g, nt)))) <= 1
        @test_call target_modules = OWN learnable_factors(g)
        @test_call target_modules = OWN anderson_restarts(AndersonSchedule(flooding_schedule(g)), s)
        @test_call target_modules = OWN variable!(b, :new, 1)
        @test_call target_modules = OWN factor!(b, :new, DataFactor(:x, [1.0]))
        @test_call target_modules = OWN connect!(b, :relay, :out, :y)
        @test_call target_modules = OWN build(b)
        @test_call target_modules = OWN replace_factor!(b, :data, DataFactor(:x, [1.0]))
        @test_call target_modules = OWN remove_factor!(b, :data)
        @test_call target_modules = OWN remove_variable!(b, :x)
        @test_call target_modules = OWN disconnect!(b, :relay, :out)
        @test_call target_modules = OWN transfer(s, g, g)
        @test_call target_modules = OWN pin!(s, g, :x, [2.0])
        @test_call target_modules = OWN unpin!(s, g, :x)
        @test_call target_modules = OWN reset!(s)
        inc = IncrementalInference(g, nt, nt)
        @test_call target_modules = OWN IncrementalInference(g, nt, nt)
        @test_call target_modules = OWN edit!(inc; pins = (x = [3.0],))
        @test_call target_modules = OWN edit!(b -> replace_factor!(b, :data, DataFactor(:x, [1.0])), inc)
        @test_call target_modules = OWN propagate!(inc; targets = :y)
        @test_call target_modules = OWN marginal(inc, :y)
        @test_call target_modules = OWN marginals(inc)
        @test edit!(b -> replace_factor!(b, :data, DataFactor(:x, [1.0])), inc) isa IncrementalReport

        gp = data_plate([2.0])
        @test_opt target_modules = OWN plates(gp)
        # JET sees Missing in group checks on erased node types. The equality and islearnable
        # predicates return Bool for the data plate (plates.jl:344,349,351).
        @test length(JET.get_reports((@report_call target_modules = OWN plate_schedule(gp)))) <= 3
        flat_builder = GraphBuilder()
        for i in 1:2
            v, f = replica_name(:x, i), replica_name(:data, i)
            variable!(flat_builder, v, 1)
            factor!(flat_builder, f, DataFactor(:x, [2.0]); params=:data)
            connect!(flat_builder, f, :x, v; direction=Emitting())
        end
        flat = build(flat_builder)
        # The mandatory digit capture cannot be Nothing (plates.jl:169–170), and the indexing path
        # needs a successful split (plates.jl:190–194). The tied-key comparisons are on Symbols
        # (plates.jl:188).
        @test length(JET.get_reports((@report_call target_modules = OWN as_plate(flat, :observations, 2)))) <= 4

        @test resolve_polarity(g, relay.id, :out, (:in,))[:out] isa Unobserved
        rep_q63 = first(propagate!(s, g, sch, nt, nt))
        @test rep_q63 isa ConvergenceReport
        @test_opt target_modules = OWN property_checks(rep_q63)
        @test_opt target_modules = OWN property_check(rep_q63, :fixed_point)
        @test_opt target_modules = OWN property_status(rep_q63, :exact_marginals)
        @test_opt target_modules = OWN all_verified(rep_q63)
        @test_opt target_modules = OWN all_verified(rep_q63, (:fixed_point, :exact_marginals))
        @test_opt target_modules = OWN has_violations(rep_q63)
        @test_opt target_modules = OWN properties_with_status(rep_q63, :verified)
        @test first(factor_free_energies(s, g, nt, nt)) isa GradedEnergy
        @test validate(g) isa FactorGraph
        @test validate_parameters(g, nt) === nothing
        @test plate_schedule(gp) isa PlateSchedule
        @test length(plates(as_plate(flat, :observations, 2))) == 1
    end

    @testset "Sampling and message rules" begin
        b = GraphBuilder()
        variable!(b, :k, 2)
        c = CategoricalBelief([0.2, 0.8])
        prior = PriorFactor(:k, c, k -> -log([0.2, 0.8][k]))
        factor!(b, :p, prior)
        connect!(b, :p, :k, :k)
        g = build(b)
        rng = Xoshiro(36)
        sampler = GibbsSampler(g, (:k,))
        state, _ = gibbs_init(sampler, nt, nt; rng)
        buf = SampleBuffer(WindowFilter(4))
        record!(buf, sampler, (k=1,), nt, nt)
        # The conditional propagation passes an empty tree whose empty position table makes field
        # lookup unreachable (passing.jl:428).
        @test length(JET.get_reports((@report_call target_modules = OWN gibbs_init(sampler, nt, nt; rng)))) <= 1
        # The conditional propagation passes an empty tree whose empty position table makes field
        # lookup unreachable (passing.jl:428).
        @test length(JET.get_reports((@report_call target_modules = OWN gibbs_sweep!(state, sampler, nt, nt; rng)))) <= 1
        @test_call target_modules = OWN gibbs_points(state, sampler)
        # JET loses the empty tree/position-table invariant and sees Missing in row learning and
        # state predicates that return Bool (passing.jl:428, free_energy.jl:267,307,311).
        @test length(JET.get_reports((@report_call target_modules = OWN record!(buf, sampler, (k=1,), nt, nt)))) <= 4
        @test_call target_modules = OWN energy_moments(buf)
        @test_call target_modules = OWN free_energy_mean(buf)
        @test_call target_modules = OWN residual_moments(buf, :p)
        @test_call target_modules = OWN advance!(buf)
        @test_call target_modules = OWN sample_weights(buf)
        gibbs_sweep!(state, sampler, nt, nt; rng)
        @test gibbs_points(state, sampler).k in (1, 2)
        @test_opt target_modules = OWN factor_residual_moments(prior, (k=c,), nt)
        @test_opt target_modules = OWN cluster_switch(prior)
        @test_opt target_modules = OWN overlap_groups([1.0 0.5; 0.5 1.0], 2)

        ga = Gaussian(1.0, 2.0)
        mix = MixtureBelief([ga, Gaussian(2.0, 1.0)], [0.25, 0.75])
        data = DataFactor(:x, [2.0])
        gblock = GaussianBlock(reshape([1.0, 2.0], 1, 2), ones(1, 1), falses(2))
        # An abstract vector of kept mixture components propagates through construction to EP
        # projection and Gaussian division (messages.jl:292, passing.jl:105–107).
        @test length(JET.get_reports((@report_opt target_modules = OWN ep_message(mix, ga)))) <= 3
        @test_opt target_modules = OWN ep_block(gblock, gblock)
        @test_opt target_modules = OWN reduce_message(mix, 1)
        @test_opt target_modules = OWN reduce_mixture(mix; max_components=1)
        @test_opt target_modules = OWN mixture_message(data, :x, nothing, nt, nothing, nt, nt)
        @test_opt target_modules = OWN exact_messages(data)
        @test_opt target_modules = OWN repeatable_messages(data)
        @test_opt target_modules = OWN message_uses_cavity(data)
        @test_opt target_modules = OWN can_damp(ga, ga)
        @test_opt target_modules = OWN uses_cavity(data)
        @test_opt target_modules = OWN issink(LossFactor((:x, :y), +))
        @test_opt target_modules = OWN learns_unnormalised(prior, Set((:k,)))
        @test_opt target_modules = OWN variable_free_energy(ga)
        @test_opt target_modules = OWN local_free_energies([data, data], nt, nt, nt)
    end
    @testset "Clusters and exposed parameters" begin
        b = GraphBuilder()
        for channel in (:x, :y)
            variable!(b, channel, 2)
        end
        table = TableFactor((x=2, y=2), [0.1 -0.5; 0.2 0.6])
        factor!(b, :table, table)
        connect!(b, :table, :x, :x)
        connect!(b, :table, :y, :y)
        g = build(b)
        gc = cluster(g, :joint, [:table])
        ps = cluster_parameters(gc, nt)
        _, _, st, store = infer!(gc, tree_schedule(gc), ps, nt)
        # JET retains the :all Symbol in the branch that iterates freeze paths, despite the guard
        # excluding it (cluster.jl:394–400).
        @test length(JET.get_reports((@report_call target_modules = OWN cluster(g, :joint, [:table])))) <= 4
        @test cluster_marginal(store, gc, :joint, :x, ps, st) isa CategoricalBelief
        @test_call target_modules = OWN cluster_parameters(gc, nt)
        # JET sees a possible matrix from zeros with an erased cluster dimension. The discrete
        # dimension is an integer, so the marginal passes a vector to CategoricalBelief
        # (cluster.jl:1091–1096).
        @test length(JET.get_reports((@report_call target_modules = OWN cluster_marginal(store, gc, :joint, :x, ps, st)))) <= 1
        @test_call target_modules = OWN as_cluster(table)
        c = as_cluster(table)
        cat = CategoricalBelief([0.25, 0.75])
        msgs = (x=cat, y=cat)
        cp = (factor=nt,)
        frozen = factor_belief(c, msgs, cp, nt)
        # The joint assembler boxes the reassigned discrete size n and propagates erased channel
        # offsets, forms and device/value types into covariance assembly and the joint belief
        # (cluster.jl:605–686,963). The suite reports additional dimension and covariance dispatch
        # in the same assembler (cluster.jl:641,667–681). Julia 1.13.1: 100, Julia 1.12.7: 101,
        # 1.13.1 suite: 106.
        @test length(JET.get_reports((@report_opt target_modules = OWN factor_belief(c, msgs, cp, nt)))) <= 106
        # The block admissibility/type probe and joint assembler use erased inputs and a captured
        # discrete size n. JET sees abstract types at the batched assembly, fallback covariance and
        # belief outputs (cluster_batch.jl:62,71,115,312–313, cluster.jl:605–686,709,963). The
        # suite reports additional dimension and covariance dispatch in the same assembler
        # (cluster.jl:641,667–681). Julia 1.13.1: 109, Julia 1.12.7: 110, 1.13.1 suite: 115.
        @test length(JET.get_reports((@report_opt target_modules = OWN factor_beliefs([c, c], (x=belief_block([cat, cat]),), cp, nt)))) <= 115
        # The replica loop reaches the recursion limit and erased fit/complexity terms in
        # belief_free_energy (cluster.jl:1041,1066,1071).
        @test length(JET.get_reports((@report_opt target_modules = OWN belief_free_energies([c, c], [frozen, frozen], cp, nt)))) <= 3
        overlay = OverlayFactor(:table => table)
        # Runtime wiring in as_cluster and the captured/reassigned discrete size n erase the shapes
        # and types used to assemble the cluster joint (cluster.jl:244–248,605–686). The suite
        # reports additional dimension and covariance dispatch in the same assembler
        # (cluster.jl:641,667–681). Julia 1.13.1: 111, Julia 1.12.7: 112, 1.13.1 suite: 117.
        @test length(JET.get_reports((@report_opt target_modules = OWN factor_message(overlay, :y, nothing, (x=cat,), nothing, (table=nt,), nt)))) <= 117
        # The overlay reaches the same runtime wiring and boxed discrete size n and produces an
        # abstract joint belief whose scalar terms dispatch (cluster.jl:244–248,605–686,963,1015).
        # The suite reports additional dimension and covariance dispatch in the same assembler
        # (cluster.jl:641,667–681). Julia 1.13.1: 112, Julia 1.12.7: 113, 1.13.1 suite: 118.
        @test length(JET.get_reports((@report_opt target_modules = OWN local_free_energy(overlay, msgs, (table=nt,), nt)))) <= 118

        f = P36Affine{true}(0.5)
        exposed = expose(f, :a)
        pol = Polarity(x=Observed(), y=Observed(), a=Unobserved())
        params = (b=[0.3],)
        xy = (x=DiracBelief([1.0]), y=DiracBelief([2.0]))
        inputs = merge(xy, (a=Gaussian(1.0, 2.0),))
        @test_opt target_modules = OWN expose(f, :a)
        @test_opt target_modules = OWN supports_parameter_polarity(f, pol)
        @test_opt target_modules = OWN parameter_message(f, :a, pol, xy, params, nt)
        @test_opt target_modules = OWN parameter_free_energy(f, inputs, params, nt)
        # Runtime names erase the named tuple types at polarity restriction, the clamped message
        # branch and the parameter-rule boundary (exposure.jl:132,188–195).
        @test length(JET.get_reports((@report_opt target_modules = OWN factor_message(exposed, :a, pol, xy, nothing, params, nt)))) <= 7
    end
end

end
