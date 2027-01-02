# LP-132: what a schedule reports when an expectation-propagation update is skipped. All schedules
# compute the same messages, so on a graph whose skipped updates do not depend on the order they
# must report the same: an edge without a message is not converged (residual `Inf`), a kept message
# is (the sweep changes nothing), but without a verified fixed point, and a kept message with a NaN is
# not (residual `NaN`).
# The expected report follows from how the graph is built, not from a schedule.
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random
using LenticulumCore: DiracBelief, GaussianBelief, MixtureBelief, SampleBelief, TrivialBelief

su_flat() = GaussianBelief([0.0], zeros(1, 1), true)
# A Gaussian bump and a flat component: the projection fails unless the cavity is informative.
su_mixture(y, w) = MixtureBelief([GaussianBelief([y], ones(1, 1)), su_flat()], [1 - w, w])
su_ep!(b, name, v, y, w) = (factor!(b, name, PriorFactor(:x, su_mixture(y, w), x -> 0.0); rule = ExpectationPropagationRule());
                            connect!(b, name, :x, v))

# `tree_schedule` wants a connected graph, so the forest's tree schedule is every message twice, in
# both orders; the nodes here make it iterate, like any tree schedule on a graph with such a node.
su_schedules(g) = (
    flooding = FloodingSchedule(all_tasks(g)), sequential = SequentialSchedule(all_tasks(g)), tree = TreeSchedule(reverse(all_tasks(g)), all_tasks(g)),
    anderson = AndersonSchedule(FloodingSchedule(all_tasks(g))), grouped = grouped_schedule(g, FloodingSchedule(all_tasks(g))),
    residual = ResidualSchedule(), fresh = ResidualSchedule(; reuse = false), partial = ResidualSchedule(3))

su_quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())       # the expected warnings of skipped updates
function su_store(g, old)
    s = MessageStore(g)
    for (e, b) in old; s.to_variable[e] = Mycelium.Message(b, 0); end
    return s
end

# A random forest. Every informed tree has priors and at most one expectation-propagation node, so
# its message is skipped only until the cavity arrives. A stuck tree has no prior at all: the cavity
# of its one such node stays flat whatever message the edge holds, and its update is skipped in every
# sweep. With `pair` a stuck tree has two, each waiting for the other: stuck while both are empty. All means are
# small: a bump far from its cavity leaves a site of negative precision, which a linear factor refuses.
function su_forest(rng; stuck, pair = false)
    b = GraphBuilder(); stuck_factors = Symbol[]; n = 0
    for (c, kind) in enumerate(shuffle(rng, [fill(:informed, rand(rng, 1:2)); fill(:stuck, stuck)]))
        vs = Symbol[]
        for _ in 1:rand(rng, 1:4)
            n += 1; v = Symbol(:x, n); variable!(b, v, 1)
            if !isempty(vs)
                l = Symbol(:l, n)
                factor!(b, l, LinearConstraintFactor((a = 1, c = 1), 1; noise = 0.3 + rand(rng)))
                connect!(b, l, :a, rand(rng, vs)); connect!(b, l, :c, v)
            end
            push!(vs, v)
            if kind === :informed
                p = Symbol(:p, n); factor!(b, p, GaussianPrior(v, 0.6rand(rng) - 0.3, 0.5 + rand(rng))); connect!(b, p, v, v)
            end
        end
        for j in 1:(kind === :stuck ? 1 + pair : rand(rng, 0:1))
            name = Symbol(:ep, c, :_, j); su_ep!(b, name, rand(rng, vs), 0.6rand(rng) - 0.3, 0.2)
            kind === :stuck && push!(stuck_factors, name)
        end
    end
    g = build(b)
    return g, Lenticulum.LuxCore.setup(rng, g)..., [only(g.edges_of_factor[g.factor_index[f]]) for f in stuck_factors]
end

@testset "LP-132: the reported example, all schedules" begin
    b = GraphBuilder(); variable!(b, :x, 1); su_ep!(b, :m, :x, 0.3, 0.5)
    g = build(b)
    for (name, sched) in pairs(su_schedules(g))
        r = su_quiet(() -> infer!(g, sched, (;), (;); tol = 1e-8, maxsweeps = 20)[2])
        @test !r.converged && r.residual == Inf && r.sweeps == 20
        @test property_status(r, :fixed_point) === :unknown
    end
end

@testset "LP-132: random graphs with skipped updates, all schedules" begin
    counts = Dict(:none => 0, :empty => 0, :kept => 0, :nan => 0)
    for seed in 1:16
        rng = Xoshiro(seed)
        g, ps, st, edges = su_forest(rng; stuck = seed % 4 == 0 ? 0 : rand(rng, 1:2), pair = seed % 4 == 1)
        kept = [e => GaussianBelief([randn(rng)], fill(0.5, 1, 1)) for e in edges]
        withnan = [i == 1 ? (e => GaussianBelief([NaN], fill(0.5, 1, 1))) : (e => b) for (i, (e, b)) in enumerate(kept)]
        modes = isempty(edges) ? (:none => kept,) : seed % 4 == 1 ? (:empty => eltype(kept)[],) : (:empty => eltype(kept)[], :kept => kept, :nan => withnan)
        for (mode, old) in modes, damping in (0.0, 0.2)
            counts[mode] += 1
            reference = nothing
            for (name, sched) in pairs(su_schedules(g))
                s = su_store(g, old)
                sweeps = mode in (:none, :kept) ? 1000 : 30
                r, _ = su_quiet(() -> propagate!(s, g, sched, ps, st; tol = 1e-9, maxsweeps = sweeps, damping))
                ok = if mode === :empty
                    !r.converged && r.residual == Inf && property_status(r, :fixed_point) === :unknown &&
                        all(e -> s.to_variable[e] === nothing, edges)
                elseif mode === :nan
                    !r.converged && isnan(r.residual) && property_status(r, :fixed_point) === :unknown
                else
                    m = [only(belief_mean(marginal(s, g, i))) for i in eachindex(g.variables)]
                    reference === nothing && (reference = m)
                    ok = r.converged && r.residual <= 1e-9 && length(m) == length(reference) && isapprox(m, reference; atol = 1e-6) &&
                        all(e -> has_to_variable(s, e), eachindex(g.edges)) && all(old) do (e, b)
                            s.to_variable[e].belief === b               # skipped, so never replaced
                        end
                    fp = property_check(r, :fixed_point)
                    if mode === :kept
                        ok &= fp.status === :unknown
                        # damped, another reason can come first
                        damping == 0 && (ok &= occursin("$(length(edges)) update", fp.reason) && occursin("factor :ep", fp.reason))
                    else
                        damping == 0 && (ok &= fp.status === :verified)
                        ok &= !occursin("skipped", fp.reason)
                    end
                    ok
                end
                @test ok
                ok || @info "unexpected report" seed mode damping name r.converged r.residual
            end
        end
    end
    @test all(>=(8), values(counts))
end

@testset "LP-132: queue and scan report the same residual" begin
    for seed in 1:16, maxtasks in (2, 1000), damping in (0.0, 0.2)
        rng = Xoshiro(100 + seed)
        g, ps, st, edges = su_forest(rng; stuck = 1, pair = seed % 4 == 0)
        old = [e => GaussianBelief([isodd(seed) ? NaN : 1.0], ones(1, 1)) for e in edges if length(edges) == 1 && rand(rng, Bool)]
        sched = ResidualSchedule(; maxtasks)
        s1, s2 = su_store(g, old), su_store(g, old)
        r1, r2 = MessageTask[], MessageTask[]
        st1, st2 = st, st
        ok = true
        su_quiet() do
            for sweep in 1:10
                if length(edges) == 2       # a pair stays empty
                elseif sweep == 6           # write to a stuck edge from outside, past the retained queue
                    for s in (s1, s2); s.to_variable[edges[1]] = Mycelium.Message(GaussianBelief([0.5], ones(1, 1)), s.iteration); end
                elseif sweep == 8           # and take the message away again
                    for s in (s1, s2); s.to_variable[edges[1]] = nothing; end
                end
                a, st1 = sweep!(s1, g, sched, ps, st1; damping, record = r1)
                b, st2 = Mycelium._residual_sweep_scan!(s2, g, sched, ps, st2; damping, record = r2)
                ok &= isequal(a, b) && r1 == r2
                ok &= isequal(Mycelium._max_pending(s1, g, ps, st1, damping, sched), Mycelium._max_pending(s2, g, ps, st2, damping))
                (sweep >= 8 || length(edges) == 2) && (ok &= !isfinite(a))
            end
        end
        @test ok
    end
end

@testset "LP-132: quiet marginals do not verify a fixed point with a skipped update" begin
    for seed in 1:6
        g, ps, st, edges = su_forest(Xoshiro(200 + seed); stuck = 1)
        for (name, sched) in pairs(su_schedules(g)), old in ((), [e => GaussianBelief([1.0], ones(1, 1)) for e in edges])
            r, _ = su_quiet(() -> propagate!(su_store(g, old), g, sched, ps, st; tol = 1e-9, maxsweeps = 1000, criterion = :marginals))
            # A partial residual sweep also asks for every pending message (LP-052).
            @test r.converged == !(isempty(old) && name === :partial)
            @test property_status(r, :fixed_point) === :unknown
        end
    end
end

# The findings of the review (L-025-320): ways to a verified fixed point without a complete, finite store.
@testset "LP-132 review: nothing is verified on a missing or nonfinite message" begin
    function unary(m)
        b = GraphBuilder(); variable!(b, :x, 1); factor!(b, :p, PriorFactor(:x, m, x -> 0.0)); connect!(b, :p, :x, :x)
        return build(b)
    end
    gauss(x) = GaussianBelief([x], ones(1, 1))
    weights = [0.5, 0.5]; spoiled = SampleBelief([[1.0], [2.0]], weights); weights[1] = NaN      # after the constructor's check
    for (m, residual) in ((DiracBelief((Inf,)), NaN), (DiracBelief((a = [1.0], b = (Inf,))), NaN), (SampleBelief([(Inf,)]), NaN), (spoiled, NaN),
                          (DiracBelief([Inf]), NaN), (SampleBelief([[NaN]]), NaN), (SampleBelief([[Inf]]), NaN),
                          (gauss(NaN), NaN), (gauss(Inf), NaN), (MixtureBelief([gauss(0.0), gauss(NaN)], [0.5, 0.5]), NaN), (nothing, Inf))
        g = unary(m)
        for sched in (su_schedules(g)..., tree_schedule(g)), rtol in (0.0, 0.01)
            r, _ = su_quiet(() -> propagate!(MessageStore(g), g, sched, (;), (;); rtol, maxsweeps = 5))
            @test !r.converged && isequal(r.residual, residual) && !r.exact
            @test property_status(r, :fixed_point) === :unknown && property_status(r, :exact_marginals) === :unknown
        end
    end
    # A skipped update over an infinite point.
    b = GraphBuilder(); variable!(b, :x, 1); su_ep!(b, :m, :x, 0.3, 0.5); g = build(b)
    for sched in su_schedules(g), rtol in (0.0, 0.01)
        r, _ = su_quiet(() -> propagate!(su_store(g, [1 => DiracBelief([Inf])]), g, sched, (;), (;); rtol, maxsweeps = 5))
        @test !r.converged && isnan(r.residual) && property_status(r, :fixed_point) === :unknown
    end
    # A factor of any rule that returns `nothing` over an old message is a skipped update too.
    g = unary(nothing)
    for sched in (su_schedules(g)..., tree_schedule(g))
        r, _ = su_quiet(() -> propagate!(su_store(g, [1 => gauss(1.0)]), g, sched, (;), (;); maxsweeps = 5))
        @test r.converged && !r.exact && property_status(r, :exact_marginals) === :unknown
        @test property_status(r, :fixed_point) === :unknown && occursin("1 update is skipped", property_check(r, :fixed_point).reason)
    end
    # Finite messages are verified as before, a label among them.
    for m in (DiracBelief([1.0]), DiracBelief((1.0, (a = :cat,))), DiracBelief(:cat), SampleBelief([[1.0], [2.0]]), gauss(1.0))
        g = unary(m)
        for sched in su_schedules(g)
            @test property_status(propagate!(MessageStore(g), g, sched, (;), (;); maxsweeps = 5)[1], :fixed_point) === :verified
        end
        @test property_status(propagate!(MessageStore(g), g, tree_schedule(g), (;), (;))[1], :fixed_point) === :verified
    end
end

# A belief of somebody's own, and a factor whose first message is missing while its state changes.
struct SUMine <: LenticulumCore.AbstractBelief; x::Float64; end
struct SUMineNear <: LenticulumCore.AbstractBelief; x::Float64; end
Mycelium.belief_distance(a::SUMineNear, b::SUMineNear) = abs(a.x - b.x)
struct SULate <: AbstractLenticulumFactor end
LenticulumCore.channels(::SULate) = (LenticulumCore.Channel(:x, 1),)
LenticulumCore.supported_polarities(::SULate) = (LenticulumCore.Polarity(x = LenticulumCore.Unobserved()),)
LenticulumCore.supports_polarity(::SULate, p::LenticulumCore.Polarity) = p[:x] isa LenticulumCore.Unobserved
Mycelium.factor_message(::SULate, ::Symbol, _, _, _, ps, st) =
    st.ready ? (GaussianBelief([7.0], ones(1, 1)), st) : (nothing, (ready = true,))

@testset "LP-132 second look: what is not known to be settled is unknown" begin
    function unary(f; kw...)
        b = GraphBuilder(); variable!(b, :x, 1); factor!(b, :p, f); connect!(b, :p, :x, :x; kw...)
        return build(b)
    end
    # The kept message is N(1, 1); the next update would give N(7, 1).
    g = unary(SULate(); direction = Emitting()); st = (p = (ready = false,),)
    old = [1 => GaussianBelief([1.0], ones(1, 1))]
    for sched in (su_schedules(g)..., tree_schedule(g))
        s = su_store(g, old)
        r, _ = su_quiet(() -> propagate!(s, g, sched, (;), st; maxsweeps = 1))
        fp = property_check(r, :fixed_point)
        if sched isa TreeSchedule && length(Mycelium.tasks(sched)) > 1     # updates the edge twice, so the sweep itself finds the message
            @test only(belief_mean(marginal(s, g, 1))) == 7
        else
            @test only(belief_mean(marginal(s, g, 1))) == 1
            @test fp.status === :unknown && !r.exact && property_status(r, :exact_marginals) === :unknown
        end
        # run on, the iterated schedules find it
        r, _ = su_quiet(() -> propagate!(s, g, FloodingSchedule(all_tasks(g)), (;), (p = (ready = true,),)))
        @test property_status(r, :fixed_point) === :verified && only(belief_mean(marginal(s, g, 1))) == 7
    end
    # A type without a method: nobody knows whether its numbers are finite.
    struct_label = Ref(1.0)
    for m in (SUMine(1.0), SUMine(NaN), SUMineNear(1.0), SUMineNear(NaN), LenticulumCore.LogPotentialBelief(x -> -x[1]^2), DiracBelief(struct_label),
              MixtureBelief([SUMineNear(1.0), SUMineNear(2.0)], [0.5, 0.5]))
        g = unary(PriorFactor(:x, m, x -> 0.0))
        for sched in (su_schedules(g)..., tree_schedule(g))
            r, _ = su_quiet(() -> propagate!(MessageStore(g), g, sched, (;), (;); maxsweeps = 5))
            @test property_status(r, :fixed_point) === :unknown && property_status(r, :exact_marginals) === :unknown && !r.exact
        end
        r, _ = propagate!(MessageStore(g), g, tree_schedule(g), (;), (;))
        @test r.converged && occursin("not known to be finite", property_check(r, :fixed_point).reason)
    end
    # Incremental inference asks the same.
    weights = [0.5, 0.5]; spoiled = SampleBelief([[1.0], [2.0]], weights); weights[1] = NaN
    for (m, exact) in ((DiracBelief([1.0]), true), (DiracBelief((Inf,)), false), (SUMine(NaN), false), (spoiled, false), (SampleBelief([[NaN]]), false))
        g = unary(PriorFactor(:x, m, x -> 0.0))
        @test su_quiet(() -> propagate!(IncrementalInference(g, (;), (;)))).exact == exact == propagate!(MessageStore(g), g, tree_schedule(g), (;), (;))[1].exact
    end
    # What the library's own types say.
    finite = Mycelium._belief_finite
    ng(m) = Lenticulum.NormalGammaBelief([m], [1.0], [2.0], [1.0])
    @test finite(ng(0.0)) === true && finite(ng(NaN)) === false
    @test finite(LenticulumCore.CategoricalBelief([1.0, 0.0])) === true && finite(TrivialBelief()) === true
    @test finite(DiracBelief((a = 1, b = ["u", 'v', :w]))) === true
    @test finite(DiracBelief((struct_label, NaN))) === false && ismissing(finite(DiracBelief((struct_label, 1.0))))
end

struct SUThrows <: AbstractLenticulumFactor; calls::Base.RefValue{Int}; end
LenticulumCore.channels(::SUThrows) = (LenticulumCore.Channel(:x, 1),)
LenticulumCore.supported_polarities(::SUThrows) = (LenticulumCore.Polarity(x = LenticulumCore.Unobserved()),)
LenticulumCore.supports_polarity(::SUThrows, p::LenticulumCore.Polarity) = p[:x] isa LenticulumCore.Unobserved
Mycelium.factor_message(f::SUThrows, ::Symbol, _, _, _, ps, st) =
    (f.calls[] += 1) > 2 ? error("third call") : (GaussianBelief([1.0], ones(1, 1)), st)

@testset "LP-132: a probe that throws leaves the report, with an unknown fixed point" begin
    b = GraphBuilder(); variable!(b, :x, 1)
    factor!(b, :t, SUThrows(Ref(0)); rule = ExpectationPropagationRule()); connect!(b, :t, :x, :x; direction = Emitting())
    g = build(b)
    r, _ = propagate!(MessageStore(g), g, SequentialSchedule(all_tasks(g)), (;), (;))
    @test r.converged && property_status(r, :fixed_point) === :unknown
    @test occursin("cannot be computed", property_check(r, :fixed_point).reason)
end
