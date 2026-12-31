# Q63: structured property checks on Mycelium's `ConvergenceReport` (`src/passing.jl`).
# Every report records `:fixed_point` and `:exact_marginals` with status, method, tolerance,
# evidence source, assumptions and reason. An inexact fixed point keeps `:exact_marginals`
# `:unknown`, and a nonfinite residual or zero sweeps keeps `:fixed_point` `:unknown`.
using Test, Mycelium, LenticulumCore, LinearAlgebra, LuxCore, Random
import ForwardDiff

struct _Q63UndeclaredFactor <: AbstractLenticulumFactor end
LenticulumCore.channels(::_Q63UndeclaredFactor) =
    (LenticulumCore.Channel(:a, 1), LenticulumCore.Channel(:b, 1))
LenticulumCore.supports_polarity(::_Q63UndeclaredFactor, ::Polarity) = true
Mycelium.factor_message(::_Q63UndeclaredFactor, target::Symbol, pol, inputs, prior, ps, st) =
    (haskey(inputs, target === :b ? :a : :b) ? getfield(inputs, target === :b ? :a : :b) : TrivialBelief(), st)

struct _Q63NoDistBelief <: AbstractBelief
    x::Float64
end
struct _Q63NoDistFactor <: AbstractLenticulumFactor end
LenticulumCore.channels(::_Q63NoDistFactor) =
    (LenticulumCore.Channel(:a, 1), LenticulumCore.Channel(:b, 1))
LenticulumCore.supports_polarity(::_Q63NoDistFactor, ::Polarity) = true
Mycelium.factor_message(::_Q63NoDistFactor, target::Symbol, pol, inputs, prior, ps, st) =
    (_Q63NoDistBelief(1.0), st)
Mycelium.combine(a::_Q63NoDistBelief, b::_Q63NoDistBelief) = _Q63NoDistBelief(a.x + b.x)
Mycelium.combine(a::_Q63NoDistBelief, ::TrivialBelief) = a
Mycelium.combine(::TrivialBelief, b::_Q63NoDistBelief) = b

function _q63_exact_tree()
    b = GraphBuilder()
    variable!(b, :x, 1); variable!(b, :y, 1)
    factor!(b, :d, DataFactor(:x, [2.0]))
    factor!(b, :r, RelayFactor(:in, :out))
    connect!(b, :d, :x, :x; direction = Emitting())
    connect!(b, :r, :in, :x)
    connect!(b, :r, :out, :y)
    return build(b)
end

function _q63_loopy_graph()
    b = GraphBuilder()
    variable!(b, :a, 2); variable!(b, :b, 2); variable!(b, :c, 2)
    T_ferro = [0.0 1.5; 1.5 0.0]
    T_anti  = [1.5 0.0; 0.0 1.5]
    factor!(b, :f1, TableFactor((u = 2, v = 2), T_ferro))
    factor!(b, :f2, TableFactor((u = 2, v = 2), T_ferro))
    factor!(b, :f3, TableFactor((u = 2, v = 2), T_anti))
    factor!(b, :p, PriorFactor(:a, CategoricalBelief([0.7, 0.3]), k -> -log([0.7, 0.3][k])))
    connect!(b, :p, :a, :a; direction = Emitting())
    connect!(b, :f1, :u, :a); connect!(b, :f1, :v, :b)
    connect!(b, :f2, :u, :b); connect!(b, :f2, :v, :c)
    connect!(b, :f3, :u, :c); connect!(b, :f3, :v, :a)
    return build(b)
end

# exp(-(u - v)²/(2s)) on mean field: to one variable, the average of its log over the other's marginal.
struct _Q63MeanFieldPair <: AbstractLenticulumFactor
    s::Float64
end
LenticulumCore.channels(::_Q63MeanFieldPair) = (LenticulumCore.Channel(:u, 1), LenticulumCore.Channel(:v, 1))
LenticulumCore.supports_polarity(::_Q63MeanFieldPair, ::Polarity) = true
Mycelium.mean_field_message(f::_Q63MeanFieldPair, target, polarity, beliefs, ps, st) =
    (GaussianBelief(belief_mean(getfield(beliefs, target === :u ? :v : :u)) ./ f.s, fill(1 / f.s, 1, 1)), st)

@testset "Q63: ConvergenceReport property checks" begin
    nt = NamedTuple()

    @testset "exact tree sweep verifies both fixed_point and exact_marginals" begin
        g = _q63_exact_tree()
        _, rep, _, _ = infer!(g, tree_schedule(g), nt, nt)
        @test rep.converged && rep.exact
        @test length(property_checks(rep)) == 2
        @test property_status(rep, :fixed_point) === :verified
        @test property_status(rep, :exact_marginals) === :verified
        @test property_status(rep, :unrecorded) === :unknown
        @test all_verified(rep)
        @test all_verified(rep, (:fixed_point, :exact_marginals))
        @test !all_verified(rep, (:fixed_point, :unrecorded))
        @test !has_violations(rep)
        @test properties_with_status(rep, :verified) == [:fixed_point, :exact_marginals]
        @test isempty(properties_with_status(rep, :unknown))

        fp = property_check(rep, :fixed_point)
        ex = property_check(rep, :exact_marginals)
        @test fp.method === :tree_sweep && fp.tolerance === 0.0 && fp.evidence === :graph_structure
        @test !isempty(fp.assumptions) && !isempty(fp.reason)
        @test ex.method === :exact_messages_audit && ex.tolerance === Mycelium._ROUNDING_TOL && ex.evidence === :graph_and_store   # LP-129
        @test !isempty(ex.assumptions) && ex.reason == "tree schedule: one sweep is exact"
    end

    @testset "inexact tree fixed point: undeclared factor or MixtureReduction" begin
        # Undeclared factor on a tree: one sweep is the fixed point, exact_marginals stays :unknown
        b = GraphBuilder()
        variable!(b, :x, 1); variable!(b, :y, 1)
        factor!(b, :d, DataFactor(:x, [1.5]))
        factor!(b, :u, _Q63UndeclaredFactor())
        connect!(b, :d, :x, :x; direction = Emitting())
        connect!(b, :u, :a, :x); connect!(b, :u, :b, :y)
        gu = build(b)
        _, rep, _, _ = infer!(gu, tree_schedule(gu), nt, nt)
        @test rep.converged && rep.sweeps == 1 && !rep.exact
        @test property_status(rep, :fixed_point) === :verified
        @test property_status(rep, :exact_marginals) === :unknown
        @test !all_verified(rep)
        @test all_verified(rep, (:fixed_point,))
        @test !all_verified(rep, (:fixed_point, :exact_marginals))
        @test !has_violations(rep)
        @test properties_with_status(rep, :unknown) == [:exact_marginals]
        ex = property_check(rep, :exact_marginals)
        @test ex.method === :exact_messages_audit && ex.evidence === :graph_and_store
        @test occursin("does not declare exact messages", ex.reason)

        # MixtureReduction node on a tree: fixed point verified, exact_marginals unknown
        bm = GraphBuilder()
        variable!(bm, :x, 1); variable!(bm, :y, 1)
        factor!(bm, :d, DataFactor(:x, [1.5]))
        factor!(bm, :r, RelayFactor(:in, :out); rule = MixtureReduction(4))
        connect!(bm, :d, :x, :x; direction = Emitting())
        connect!(bm, :r, :in, :x); connect!(bm, :r, :out, :y)
        gm = build(bm)
        _, repm, _, _ = infer!(gm, tree_schedule(gm), nt, nt)
        @test repm.converged && !repm.exact
        @test property_status(repm, :fixed_point) === :verified
        @test property_status(repm, :exact_marginals) === :unknown
        @test occursin("MixtureReduction", property_check(repm, :exact_marginals).reason)
    end

    @testset "iterated schedules: converged fixed point leaves exact_marginals unknown" begin
        g = _q63_exact_tree()
        # Sequential schedule, absolute tolerance
        _, reps, _, _ = infer!(g, SequentialSchedule(all_tasks(g)), nt, nt; tol = 1e-9)
        @test reps.converged && !reps.exact
        @test property_status(reps, :fixed_point) === :verified
        @test property_status(reps, :exact_marginals) === :unknown
        @test !all_verified(reps)
        @test all_verified(reps, :fixed_point)
        @test !has_violations(reps)
        fp = property_check(reps, :fixed_point)
        @test fp.method === :iterated_message_residual
        @test fp.tolerance === 1e-9
        @test fp.evidence === :message_residual
        @test occursin("SequentialSchedule", fp.assumptions)

        # Relative tolerance records (atol, rtol)
        _, repr, _, _ = infer!(g, flooding_schedule(g), nt, nt; tol = 1e-10, rtol = 1e-6)
        @test repr.converged
        fpr = property_check(repr, :fixed_point)
        @test fpr.status === :verified
        @test fpr.tolerance === (atol = 1e-10, rtol = 1e-6)
        @test property_status(repr, :exact_marginals) === :unknown

        # Marginals criterion and partial ResidualSchedule
        _, repm, _, _ = infer!(g, flooding_schedule(g), nt, nt; criterion = :marginals, tol = 1e-7)
        @test repm.converged
        @test property_check(repm, :fixed_point).method === :iterated_marginal_residual
        @test property_check(repm, :fixed_point).evidence === :marginal_diff

        _, repp, _, _ = infer!(g, ResidualSchedule(; maxtasks = 1), nt, nt; criterion = :marginals, tol = 1e-7)
        @test repp.converged
        @test property_check(repp, :fixed_point).method === :iterated_partial_residual
        @test property_check(repp, :fixed_point).evidence === :marginal_and_pending_residual

        # Damped tree schedule iterates and does not claim exactness
        _, repd, _, _ = infer!(g, tree_schedule(g), nt, nt; damping = 0.25, tol = 1e-8)
        @test repd.converged && !repd.exact
        @test property_status(repd, :fixed_point) === :verified
        @test property_status(repd, :exact_marginals) === :unknown
        @test occursin("damping = 0.25", property_check(repd, :fixed_point).assumptions)
    end

    @testset "non-converged runs: violated vs unknown (maxsweeps=0 or nonfinite residual)" begin
        # Loopy graph with maxsweeps = 5 hits maxsweeps with finite residual (once every edge has
        # left TrivialBelief, sweeps compare Gaussians with finite nonzero distance) -> :violated
        gl = _q63_loopy_graph()
        _, repv, _, _ = infer!(gl, flooding_schedule(gl), nt, nt; maxsweeps = 5, tol = 1e-12)
        @test !repv.converged && isfinite(repv.residual)
        @test property_status(repv, :fixed_point) === :violated
        @test property_status(repv, :exact_marginals) === :unknown
        @test has_violations(repv)
        @test properties_with_status(repv, :violated) == [:fixed_point]
        @test !all_verified(repv)

        # maxsweeps = 0: no sweeps ran -> :fixed_point is :unknown (not :violated)
        _, rep0, _, _ = infer!(gl, flooding_schedule(gl), nt, nt; maxsweeps = 0, tol = 1e-8)
        @test !rep0.converged && rep0.sweeps == 0
        @test property_status(rep0, :fixed_point) === :unknown
        @test property_status(rep0, :exact_marginals) === :unknown
        @test !has_violations(rep0)
        @test !all_verified(rep0)
        @test property_check(rep0, :fixed_point).method === :none

        # Belief without belief_distance -> Inf residual -> :fixed_point is :unknown (cannot verify)
        bn = GraphBuilder()
        variable!(bn, :x, 1); variable!(bn, :y, 1)
        factor!(bn, :f1, _Q63NoDistFactor()); factor!(bn, :f2, _Q63NoDistFactor())
        connect!(bn, :f1, :a, :x); connect!(bn, :f1, :b, :y)
        connect!(bn, :f2, :a, :x); connect!(bn, :f2, :b, :y)
        gn = build(bn)
        _, repi, _, _ = infer!(gn, flooding_schedule(gn), nt, nt; maxsweeps = 2)
        @test !repi.converged && !isfinite(repi.residual)
        @test property_status(repi, :fixed_point) === :unknown
        @test property_status(repi, :exact_marginals) === :unknown
        @test !has_violations(repi)
    end

    @testset "hand-built TreeSchedule on a loopy graph does not claim exactness" begin
        gl = _q63_loopy_graph()
        @test !istree(gl)
        fake_tree = TreeSchedule(all_tasks(gl), MessageTask[], 0)
        _, rep, _, _ = infer!(gl, fake_tree, nt, nt; maxsweeps = 5, tol = 1e-12)
        @test !rep.exact
        @test property_status(rep, :exact_marginals) === :unknown
    end

    @testset "ForwardDiff dual tolerance and legacy constructors and display" begin
        g = _q63_exact_tree()
        d_tol = ForwardDiff.Dual(1e-8, 1.0)
        d_rtol = ForwardDiff.Dual(1e-6, 0.5)
        _, rep, _, _ = infer!(g, flooding_schedule(g), nt, nt; tol = d_tol, rtol = d_rtol)
        @test rep.converged
        @test property_check(rep, :fixed_point).tolerance === (atol = 1e-8, rtol = 1e-6)

        # Backwards-compatible 4-arg and 5-arg constructors
        r4 = ConvergenceReport(false, 5, Inf, "")
        @test property_status(r4, :fixed_point) === :unknown
        @test property_status(r4, :exact_marginals) === :unknown
        r4v = ConvergenceReport(false, 5, 0.2, "hit maxsweeps")
        @test property_status(r4v, :fixed_point) === :violated
        r5 = ConvergenceReport(true, 1, 0.0, "exact", true)
        @test all_verified(r5)

        # text/plain display shows checks; compact show keeps one-line format
        compact = sprint(show, rep)
        @test startswith(compact, "ConvergenceReport(") && !occursin('\n', compact)
        plain = sprint(show, MIME"text/plain"(), rep)
        @test occursin("fixed_point: verified", plain) && occursin("exact_marginals: unknown", plain)
    end

    @testset "LP-128 review regressions: schedules, tolerances, NaN, damping, equality" begin
        g = _q63_exact_tree()
        gl = _q63_loopy_graph()

        # Empty and incomplete hand-built schedules never verify fixed_point or exact_marginals. A misordered tree schedule
        # loses the one-sweep guarantee and exactness, but iterating it can still verify the fixed point.
        # `converged` says only that the sweep itself has settled, which an empty one does at once (L-013).
        _, re_tree, _, _ = infer!(g, TreeSchedule(MessageTask[], MessageTask[], 0), nt, nt)
        @test re_tree.converged && !re_tree.exact
        @test property_status(re_tree, :fixed_point) === :unknown
        @test property_status(re_tree, :exact_marginals) === :unknown

        ts = tasks(tree_schedule(g))
        _, r_rev, _, _ = infer!(g, TreeSchedule(reverse(ts), MessageTask[], 0), nt, nt; maxsweeps = 1)
        @test !r_rev.exact && property_status(r_rev, :exact_marginals) === :unknown

        _, r_seq0, _, _ = infer!(g, SequentialSchedule(MessageTask[]), nt, nt)
        @test r_seq0.converged && property_status(r_seq0, :fixed_point) === :unknown

        _, r_part, _, _ = infer!(g, SequentialSchedule(all_tasks(g)[1:1]), nt, nt)
        @test r_part.converged && property_status(r_part, :fixed_point) === :unknown

        # a schedule of any type can be built by hand, wrapped or not (Codex, L-013)
        part = all_tasks(g)[1:1]
        for sched in (PlateSchedule([part]), PlateSchedule(Vector{MessageTask}[]), AndersonSchedule(PlateSchedule([part])),
                      FloodingSchedule(part), AndersonSchedule(SequentialSchedule(part)))
            r, _ = propagate!(MessageStore(g), g, sched, nt, nt)
            @test r.converged && !r.exact && property_status(r, :fixed_point) === :unknown
        end
        # a grouped schedule keeps a copy of the tasks: one that its inner schedule has outgrown is incomplete
        inner = SequentialSchedule(copy(part))
        grouped = grouped_schedule(g, inner; stacked = true)
        append!(inner.tasks, all_tasks(g)[2:end])
        r_grp, _ = propagate!(MessageStore(g), g, grouped, nt, nt)
        @test property_status(r_grp, :fixed_point) === :unknown
        append!(grouped.tasks, all_tasks(g)[2:end])      # its levels, which are what runs, still lack them
        r_grp, _ = propagate!(MessageStore(g), g, grouped, nt, nt)
        @test property_status(r_grp, :fixed_point) === :unknown
        r_grp, _ = propagate!(MessageStore(g), g, grouped_schedule(g, inner; stacked = true), nt, nt)
        @test r_grp.converged && property_status(r_grp, :fixed_point) === :verified
        # the tasks of many groups cost one copy, not one per group
        many = PlateSchedule([part for _ in 1:5000])
        tasks(many)
        @test (@allocated tasks(many)) < 10^6 && tasks(PlateSchedule(Vector{MessageTask}[])) == MessageTask[]
        r_full, _ = propagate!(MessageStore(g), g, PlateSchedule([[t] for t in all_tasks(g)]), nt, nt)
        @test r_full.converged && property_status(r_full, :fixed_point) === :verified

        _, r_hyb0, _, _ = infer!(g, HybridSchedule(MessageTask[]), nt, nt)
        @test r_hyb0.converged && property_status(r_hyb0, :fixed_point) === :unknown

        # Valid zero-probability categorical prior ([1.0, 0.0] -> logp has -Inf) still verifies exact tree
        b_cat = GraphBuilder()
        variable!(b_cat, :k, 2)
        factor!(b_cat, :p, PriorFactor(:k, CategoricalBelief([1.0, 0.0]), k -> k == 1 ? 0.0 : Inf))
        connect!(b_cat, :p, :k, :k; direction = Emitting())
        gcat = build(b_cat)
        _, r_cat, _, _ = infer!(gcat, tree_schedule(gcat), nt, nt)
        @test r_cat.converged && r_cat.exact && all_verified(r_cat)

        # Disconnected forest with a valid dependency-ordered TreeSchedule still verifies exactness
        bf = GraphBuilder()
        variable!(bf, :x1, 1); variable!(bf, :y1, 1); variable!(bf, :x2, 1); variable!(bf, :y2, 1)
        factor!(bf, :d1, DataFactor(:x1, [1.0])); factor!(bf, :r1, RelayFactor(:in, :out))
        factor!(bf, :d2, DataFactor(:x2, [2.0])); factor!(bf, :r2, RelayFactor(:in, :out))
        connect!(bf, :d1, :x1, :x1; direction = Emitting()); connect!(bf, :r1, :in, :x1); connect!(bf, :r1, :out, :y1)
        connect!(bf, :d2, :x2, :x2; direction = Emitting()); connect!(bf, :r2, :in, :x2); connect!(bf, :r2, :out, :y2)
        gf = build(bf)
        # Valid one-sweep order over both components
        g1_tasks = vcat(
            [Mycelium.to_variable_task(1), Mycelium.to_factor_task(2), Mycelium.to_variable_task(3),
             Mycelium.to_factor_task(3), Mycelium.to_variable_task(2)],
            [Mycelium.to_variable_task(4), Mycelium.to_factor_task(5), Mycelium.to_variable_task(6),
             Mycelium.to_factor_task(6), Mycelium.to_variable_task(5)],
        )
        _, r_for, _, _ = infer!(gf, TreeSchedule(g1_tasks, MessageTask[], 0), nt, nt)
        @test r_for.exact && all_verified(r_for)

        # Invalid tolerances rejected; negative absolute tol keeps :fixed_point => :unknown
        @test_throws ArgumentError infer!(g, flooding_schedule(g), nt, nt; tol = Inf)
        @test_throws ArgumentError infer!(g, flooding_schedule(g), nt, nt; tol = NaN)
        @test_throws ArgumentError infer!(g, flooding_schedule(g), nt, nt; rtol = Inf)
        @test_throws ArgumentError infer!(g, flooding_schedule(g), nt, nt; rtol = NaN)
        _, r_neg, _, _ = infer!(g, flooding_schedule(g), nt, nt; maxsweeps = 2, tol = -1.0)
        @test !r_neg.converged && property_status(r_neg, :fixed_point) === :unknown

        # maxsweeps < 0 clamps sweeps to 0
        _, r_mneg, _, _ = infer!(gl, flooding_schedule(gl), nt, nt; maxsweeps = -1)
        @test r_mneg.sweeps == 0 && property_status(r_mneg, :fixed_point) === :unknown

        # Marginal criterion stopping after 1 quiet sweep (res <= bound) -> :unknown with accurate reason
        _, r_q1, _, _ = infer!(g, flooding_schedule(g), nt, nt; criterion = :marginals, maxsweeps = 2)
        @test !r_q1.converged && r_q1.residual <= 1e-8
        @test property_status(r_q1, :fixed_point) === :unknown
        @test occursin("1 quiet marginal sweep", property_check(r_q1, :fixed_point).reason)

        # Heavy damping (1 - 1e-9): implied undamped step exceeds bound -> :fixed_point is :unknown
        _, r_hd, _, _ = infer!(gl, flooding_schedule(gl), nt, nt; damping = 1.0 - 1e-9, tol = 1e-8, maxsweeps = 10)
        @test property_status(r_hd, :fixed_point) === :unknown

        # NaN belief in ResidualSchedule and TreeSchedule is never verified
        b_nan = GraphBuilder()
        variable!(b_nan, :x, 1); variable!(b_nan, :y, 1)
        factor!(b_nan, :p, PriorFactor(:x, GaussianBelief([NaN], fill(1.0, 1, 1)), x -> 0.0))
        factor!(b_nan, :r, RelayFactor(:in, :out))
        connect!(b_nan, :p, :x, :x; direction = Emitting())
        connect!(b_nan, :r, :in, :x); connect!(b_nan, :r, :out, :y)
        gnan = build(b_nan)
        _, r_nan_res, _, _ = infer!(gnan, ResidualSchedule(), nt, nt; maxsweeps = 3)
        @test !r_nan_res.converged && property_status(r_nan_res, :fixed_point) === :unknown
        _, r_nan_tree, _, _ = infer!(gnan, tree_schedule(gnan), nt, nt)
        @test !r_nan_tree.converged && !r_nan_tree.exact
        @test property_status(r_nan_tree, :fixed_point) === :unknown
        @test property_status(r_nan_tree, :exact_marginals) === :unknown

        # Contradictory manual report, convertible Bool args, and value equality
        rc = ConvergenceReport(true, 0, NaN, "", true)
        @test property_status(rc, :fixed_point) === :unknown
        @test property_status(rc, :exact_marginals) === :unknown
        @test !all_verified(rc)
        r_int = ConvergenceReport(1, 1, 0.0, "ok", 1)
        @test r_int.converged && r_int.exact
        @test ConvergenceReport(true, 1, 0.0, "ok", true) == ConvergenceReport(true, 1, 0.0, "ok", true)
        @test hash(ConvergenceReport(true, 1, 0.0, "ok", true)) == hash(ConvergenceReport(true, 1, 0.0, "ok", true))
    end

    # A sweep may leave out the messages to a mean-field node, which reads marginals, and messages that an earlier sweep
    # has set. Neither keeps it from converging; #288 first reported "not converged" for both (L-013).
    @testset "a mean-field graph converges, criterion $criterion" for criterion in (:messages, :marginals)
        μ, V, s = [0.3, -0.4], [1.5, 0.8], 0.5
        b = GraphBuilder()
        variable!(b, :u, 1); variable!(b, :v, 1)
        for (i, x) in enumerate((:u, :v))
            factor!(b, Symbol(:p, x), PriorFactor(x, GaussianBelief([μ[i] / V[i]], fill(1 / V[i], 1, 1)), z -> only(z .- μ[i])^2 / 2V[i]))
            connect!(b, Symbol(:p, x), x, x; direction = Emitting())
        end
        factor!(b, :mf, _Q63MeanFieldPair(s); rule = MeanField())
        connect!(b, :mf, :u, :u); connect!(b, :mf, :v, :v)
        g = build(b)
        # naive mean field: the exact posterior means, and each precision without the coupling
        means = (Diagonal(1 ./ V) + [1 -1; -1 1] ./ s) \ (μ ./ V)
        function check(st, status)
            rep, _ = st
            store = last(st)
            @test rep.converged && !rep.exact && rep.sweeps < 200
            @test property_status(rep, :fixed_point) === status
            @test property_status(rep, :exact_marginals) === :unknown
            q = [marginal(store, g, g.variable_index[x]) for x in (:u, :v)]
            @test [only(belief_mean(x)) for x in q] ≈ means atol = 1e-9
            @test [only(x.Λ) for x in q] ≈ 1 ./ V .+ 1 / s
        end
        function run(sched, init = nothing)
            store = MessageStore(g)
            init === nothing || sweep!(store, g, init, nt, nt)
            rep, _ = propagate!(store, g, sched, nt, nt; maxsweeps = 200, tol = 1e-11, criterion)
            return rep, store
        end
        to_node = [t for t in all_tasks(g) if t.kind === :to_factor]
        @test length(to_node) == 2                       # both to the mean-field node, which reads marginals
        hybrid = hybrid_schedule(g)
        @test isempty(intersect(tasks(hybrid), to_node))
        check(run(hybrid), :verified)
        check(run(SequentialSchedule(all_tasks(g))), :verified)
        # the priors once, then only the mean-field messages: settled, but the priors' messages were not checked
        edge(f) = [t for t in all_tasks(g) if t.kind === :to_variable && g.edges[t.edge].factor == g.factor_index[f]]
        priors = SequentialSchedule(vcat(edge(:pu), edge(:pv)))
        rep, store = run(SequentialSchedule(edge(:mf)), priors)
        check((rep, store), :unknown)
        @test occursin("leaves out messages", property_check(rep, :fixed_point).reason)
        # a message to the mean-field node that an earlier sweep left behind is out of date, and no message reads
        # it. Anderson steps hold it in their state, where it takes part in the scaling: the answer is the same, but an
        # extreme one costs sweeps (`LP-128`, 28)
        store = MessageStore(g)
        propagate!(store, g, SequentialSchedule(all_tasks(g)), nt, nt; maxsweeps = 200, tol = 1e-11, criterion)
        stale = GaussianBelief([7.0], fill(3.0, 1, 1))
        store.to_factor[to_node[1].edge] = Mycelium.Message(stale, 1)
        for x in (:pu, :pv, :mf), t in edge(x)          # and start the others away from the answer
            store.to_variable[t.edge] = Mycelium.Message(GaussianBelief([0.1], fill(1.0, 1, 1)), 1)
        end
        rep, _ = propagate!(store, g, AndersonSchedule(hybrid), nt, nt; maxsweeps = 200, tol = 1e-11, criterion)
        check((rep, store), :verified)
        @test store.to_factor[to_node[1].edge].belief.η ≈ stale.η
        # a sweep that has not settled is not converged, whatever it covers
        store = MessageStore(g)
        sweep!(store, g, priors, nt, nt)
        rep2, _ = propagate!(store, g, SequentialSchedule(edge(:mf)), nt, nt; maxsweeps = 2, tol = 1e-11, criterion)
        @test !rep2.converged && property_status(rep2, :fixed_point) === :violated
        rep1, _ = propagate!(MessageStore(g), g, hybrid, nt, nt; maxsweeps = 2, tol = 1e-11, criterion)
        @test !rep1.converged && property_status(rep1, :fixed_point) === :violated
    end
end
