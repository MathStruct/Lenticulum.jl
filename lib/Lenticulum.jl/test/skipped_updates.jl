# LP-132: what a schedule reports when an expectation-propagation update is skipped. All schedules
# compute the same messages, so on a graph whose skipped updates do not depend on the order they
# must report the same: an edge without a message is not converged (residual `Inf`), a kept message
# is (the sweep changes nothing), and a kept message with a NaN is not (residual `NaN`).
# The expected report follows from how the graph is built, not from a schedule.
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Logging, Random
using LenticulumCore: GaussianBelief, MixtureBelief

su_flat() = GaussianBelief([0.0], zeros(1, 1), true)
# A Gaussian bump and a flat component: the projection fails unless the cavity is informative.
su_mixture(y, w) = MixtureBelief([GaussianBelief([y], ones(1, 1)), su_flat()], [1 - w, w])
su_ep!(b, name, v, y, w) = (factor!(b, name, PriorFactor(:x, su_mixture(y, w), x -> 0.0); rule = ExpectationPropagationRule());
                            connect!(b, name, :x, v))

# `tree_schedule` wants a connected graph, so the forest's tree schedule is every message twice, in
# both orders; the nodes here make it iterate, like any tree schedule on a graph with such a node.
su_schedules(g) = (
    flooding = FloodingSchedule(all_tasks(g)), sequential = SequentialSchedule(all_tasks(g)), tree = TreeSchedule(reverse(all_tasks(g)), all_tasks(g)),
    anderson = AndersonSchedule(FloodingSchedule(all_tasks(g))),
    residual = ResidualSchedule(), fresh = ResidualSchedule(; reuse = false), partial = ResidualSchedule(3))

su_quiet(f) = with_logger(f, NullLogger())       # the expected warnings of skipped updates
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
                    r.converged && r.residual <= 1e-9 && length(m) == length(reference) && isapprox(m, reference; atol = 1e-6) &&
                        all(e -> has_to_variable(s, e), eachindex(g.edges)) && all(old) do (e, b)
                            s.to_variable[e].belief === b               # skipped, so never replaced
                        end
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

@testset "LP-132: quiet marginals do not verify a fixed point with a missing message" begin
    for seed in 1:6
        g, ps, st, edges = su_forest(Xoshiro(200 + seed); stuck = 1)
        for (name, sched) in pairs(su_schedules(g)), old in ((), [e => GaussianBelief([1.0], ones(1, 1)) for e in edges])
            r, _ = su_quiet(() -> propagate!(su_store(g, old), g, sched, ps, st; tol = 1e-9, maxsweeps = 1000, criterion = :marginals))
            # A partial residual sweep also asks for every pending message (LP-052).
            @test r.converged == !(isempty(old) && name === :partial)
            @test property_status(r, :fixed_point) === (isempty(old) ? :unknown : :verified)
        end
    end
end
