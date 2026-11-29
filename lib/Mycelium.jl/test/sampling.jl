# Gibbs sampling with pins, and the sample buffer (`sampling.md`).
using Random

const SAMPLE_PRIOR = [0.2, 0.5, 0.3]

function prior_graph()
    b = GraphBuilder()
    variable!(b, :k, 3)
    factor!(b, :pk, PriorFactor(:k, LenticulumCore.CategoricalBelief(SAMPLE_PRIOR), k -> -log(SAMPLE_PRIOR[k])))
    connect!(b, :pk, :k, :k)
    return build(b)
end

@testset "pins: a pinned variable is a point mass for every reader" begin
    g = prior_graph()
    s = MessageStore(g)
    pin!(s, g, :k, 2)
    propagate!(s, g, tree_schedule(g), NamedTuple(), NamedTuple())
    @test marginal(s, g, 1) == DiracBelief(2)
    total, _ = LenticulumCore.scalar_free_energy(s, g, NamedTuple(), NamedTuple())
    @test total ≈ -log(SAMPLE_PRIOR[2])
    reset!(s)
    @test haskey(s.pins, 1)                       # reset! clears messages, keeps pins
    unpin!(s, g, :k)
    propagate!(s, g, tree_schedule(g), NamedTuple(), NamedTuple())
    @test LenticulumCore.probabilities(marginal(s, g, 1)) ≈ SAMPLE_PRIOR
end

@testset "sample_belief draws from the belief" begin
    rng = Xoshiro(1)
    c = LenticulumCore.CategoricalBelief(SAMPLE_PRIOR)
    f = [count(==(k), [sample_belief(rng, c) for _ in 1:20_000]) / 20_000 for k in 1:3]
    @test maximum(abs.(f - SAMPLE_PRIOR)) < 0.015
    x = [sample_belief(rng, LenticulumCore.Gaussian([1.0, -2.0], [1.0 0.5; 0.5 2.0])) for _ in 1:20_000]
    m = sum(x) / length(x)
    @test maximum(abs.(m - [1.0, -2.0])) < 0.05
    @test sample_belief(rng, DiracBelief(4.0)) == 4.0
    @test_throws ArgumentError sample_belief(rng, TrivialBelief())
end

@testset "the Gibbs sampler and the sample buffer" begin
    g = prior_graph()
    sampler = GibbsSampler(g, (:k,))
    rng = Xoshiro(2)
    state, _ = gibbs_init(sampler, NamedTuple(), NamedTuple(); rng)
    draws = Int[]
    for _ in 1:6000
        gibbs_sweep!(state, sampler, NamedTuple(), NamedTuple(); rng)
        push!(draws, gibbs_points(state, sampler).k)
    end
    @test maximum(abs.([count(==(k), draws) / length(draws) for k in 1:3] - SAMPLE_PRIOR)) < 0.03
    @test state.sweeps == 6000

    # a window keeps the last n samples, with equal weights
    buf = SampleBuffer(WindowFilter(3))
    for k in (1, 2, 3, 1, 2)
        record!(buf, sampler, (k = k,), NamedTuple(), NamedTuple())
    end
    @test length(buf) == 3
    @test sample_weights(buf) ≈ fill(1 / 3, 3)
    @test free_energy_mean(buf) ≈ -(log(SAMPLE_PRIOR[3]) + log(SAMPLE_PRIOR[1]) + log(SAMPLE_PRIOR[2])) / 3

    # a decay filter weighs a sample a draws old by λ^a, times its own weight
    buf = SampleBuffer(DecayFilter(0.5))
    for (k, w) in ((1, 1.0), (2, 2.0), (3, 1.0))
        record!(buf, sampler, (k = k,), NamedTuple(), NamedTuple(); weight = w)
    end
    w = [0.25 * 1.0, 0.5 * 2.0, 1.0 * 1.0]
    @test sample_weights(buf) ≈ w ./ sum(w)
    # energy moments: per graded component, the weighted mean and variance across samples
    em = energy_moments(buf)
    e = [-log(SAMPLE_PRIOR[k]) for k in 1:3]
    @test em.factors.pk.mean ≈ sum(w .* e) / sum(w)
    @test em.factors.pk.var ≈ sum(w .* (e .- sum(w .* e) / sum(w)) .^ 2) / sum(w)

    # forgetting: samples drawn more than `horizon` parameter steps ago are dropped
    buf = SampleBuffer(WindowFilter(10); horizon = 1)
    record!(buf, sampler, (k = 1,), NamedTuple(), NamedTuple())
    advance!(buf)
    record!(buf, sampler, (k = 2,), NamedTuple(), NamedTuple())
    @test length(buf) == 2
    advance!(buf)
    @test length(buf) == 1 && only(buf.entries).pins[1] == 2
    advance!(buf)
    @test length(buf) == 0
    @test_throws ArgumentError sample_weights(buf)

    # a factor without residual moments says so
    record!(buf, sampler, (k = 1,), NamedTuple(), NamedTuple())
    @test_throws ArgumentError residual_moments(buf, :pk)
    @test_throws ArgumentError record!(buf, sampler, (j = 1,), NamedTuple(), NamedTuple())
end

# I38: incremental updates against the full rerun, on random discrete trees. A tree of `TableFactor`s
# (pairwise, or over three variables, two of them new) with categorical priors on some variables; a
# random subset is sampled, the rest integrated out.
function random_table_tree(rng, n)
    b = GraphBuilder()
    ns = [rand(rng, 2:3) for _ in 1:n]
    for i in 1:n
        variable!(b, Symbol(:v, i), ns[i])
    end
    nf = 0
    i = 2
    while i <= n
        j = rand(rng, 1:(i - 1))
        nf += 1
        f = Symbol(:t, nf)
        if i < n && rand(rng) < 0.3        # a factor over v_j, v_i and v_{i+1}
            factor!(b, f, TableFactor((a = ns[j], b = ns[i], c = ns[i + 1]), randn(rng, ns[j], ns[i], ns[i + 1])))
            connect!(b, f, :a, Symbol(:v, j)); connect!(b, f, :b, Symbol(:v, i)); connect!(b, f, :c, Symbol(:v, i + 1))
            i += 2
        else
            factor!(b, f, TableFactor((a = ns[j], b = ns[i]), randn(rng, ns[j], ns[i])))
            connect!(b, f, :a, Symbol(:v, j)); connect!(b, f, :b, Symbol(:v, i))
            i += 1
        end
    end
    for i in 1:n
        rand(rng) < 0.5 || continue
        p = exp.(randn(rng, ns[i])); p ./= sum(p)
        lp = log.(p)
        factor!(b, Symbol(:p, i), PriorFactor(Symbol(:v, i), LenticulumCore.CategoricalBelief(p), k -> -lp[k]))
        connect!(b, Symbol(:p, i), Symbol(:v, i), Symbol(:v, i))
    end
    g = build(b)
    sampled = [Symbol(:v, i) for i in randperm(rng, n)[1:rand(rng, 1:n)]]
    return g, sampled
end

# bit for bit (`CategoricalBelief` has no `==`)
same_message(a::LenticulumCore.CategoricalBelief, b) = b isa LenticulumCore.CategoricalBelief && a.logp == b.logp
same_message(a, b) = a == b

@testset "incremental Gibbs updates equal the full rerun (I38)" begin
    nt = NamedTuple()
    for trial in 1:40
        rng = Xoshiro(100 + trial)
        g, sampled = random_table_tree(rng, rand(rng, 2:12))
        inc = GibbsSampler(g, sampled)
        full = GibbsSampler(g, sampled; incremental = false)
        @test inc.incremental && !full.incremental
        # every update's conditional, the incremental store against a full rerun at the same pins
        s = MessageStore(g)
        for vid in inc.sampled
            s.pins[vid] = rand(rng, 1:g.variables[vid].space)
        end
        reset!(s); s.iteration = 1
        stack = Int[]
        for _ in 1:3, vid in inc.sampled
            old = pop!(s.pins, vid)
            Mycelium._demand!(s, g, vid, Mycelium._indexed(nt), Mycelium._statebuffer(nt), stack)
            c = marginal(s, g, vid)
            r = MessageStore(g); merge!(r.pins, s.pins)
            propagate!(r, g, full.schedule, nt, nt)
            @test LenticulumCore.probabilities(c) == LenticulumCore.probabilities(marginal(r, g, vid))
            # every message left in the store is the full rerun's at the pins before the update
            # (`vid` at its old point; the messages towards `vid` do not depend on it)
            ro = MessageStore(g); merge!(ro.pins, s.pins); ro.pins[vid] = old
            propagate!(ro, g, full.schedule, nt, nt)
            @test all(e -> !has_to_variable(s, e) || same_message(Mycelium._belief(s.to_variable, e), Mycelium._belief(ro.to_variable, e)), 1:nedges(g))
            @test all(e -> !has_to_factor(s, e) || same_message(Mycelium._belief(s.to_factor, e), Mycelium._belief(ro.to_factor, e)), 1:nedges(g))
            new = rand(rng, 1:g.variables[vid].space)
            s.pins[vid] = new
            isequal(old, new) || Mycelium._invalidate_from!(s, g, vid, stack)
        end
        # the same random stream gives the same chain
        r1, r2 = Xoshiro(trial), Xoshiro(trial)
        a, _ = gibbs_init(inc, nt, nt; rng = r1)
        b, _ = gibbs_init(full, nt, nt; rng = r2)
        @test gibbs_points(a, inc) == gibbs_points(b, full)
        for _ in 1:5
            gibbs_sweep!(a, inc, nt, nt; rng = r1)
            gibbs_sweep!(b, full, nt, nt; rng = r2)
            @test gibbs_points(a, inc) == gibbs_points(b, full)
        end
        @test a.sweeps == 5
    end
    # the frequencies on a chain of three binary variables, all sampled, against enumeration
    b = GraphBuilder()
    for i in 1:3; variable!(b, Symbol(:v, i), 2); end
    L12, L23 = [0.0 1.2; -0.4 0.3], [0.5 -1.0; 0.2 0.0]
    factor!(b, :t1, TableFactor((a = 2, b = 2), L12)); connect!(b, :t1, :a, :v1); connect!(b, :t1, :b, :v2)
    factor!(b, :t2, TableFactor((a = 2, b = 2), L23)); connect!(b, :t2, :a, :v2); connect!(b, :t2, :b, :v3)
    g = build(b)
    sampler = GibbsSampler(g, (:v1, :v2, :v3))
    @test sampler.incremental
    rng = Xoshiro(7)
    state, _ = gibbs_init(sampler, nt, nt; rng)
    counts = zeros(2, 2, 2)
    for _ in 1:20_000
        gibbs_sweep!(state, sampler, nt, nt; rng)
        p = gibbs_points(state, sampler)
        counts[p.v1, p.v2, p.v3] += 1
    end
    exact = [exp(L12[i, j] + L23[j, k]) for i in 1:2, j in 1:2, k in 1:2]
    @test maximum(abs.(counts ./ sum(counts) .- exact ./ sum(exact))) < 0.015
    # a schedule other than a tree's, or a graph that is not one, runs the full rerun; asking for
    # the incremental updates there is an error
    @test !GibbsSampler(g, (:v1,); schedule = flooding_schedule(g)).incremental
    @test_throws ArgumentError GibbsSampler(g, (:v1,); schedule = flooding_schedule(g), incremental = true)
    # a hand-made tree schedule must be one: every legal message once, after its inputs (LP-107)
    ts = tasks(tree_schedule(g))
    @test GibbsSampler(g, (:v1,); schedule = TreeSchedule(ts, MessageTask[])).incremental
    @test !GibbsSampler(g, (:v1,); schedule = TreeSchedule(reverse(ts), MessageTask[])).incremental
    @test_throws ArgumentError GibbsSampler(g, (:v1,); schedule = TreeSchedule(reverse(ts), MessageTask[]), incremental = true)
    # an illegal task in place of a legal one, same count: a data factor's edge emits only
    b = GraphBuilder()
    variable!(b, :u1, 2); variable!(b, :u2, 2)
    factor!(b, :t, TableFactor((a = 2, b = 2), [0.0 1.0; 0.5 0.0])); connect!(b, :t, :a, :u1); connect!(b, :t, :b, :u2)
    factor!(b, :dat, DataFactor(:u2, 1)); connect!(b, :dat, :u2, :u2; direction = Emitting())
    g2 = build(b)
    ts2 = tasks(tree_schedule(g2))
    bogus = [t == Mycelium.to_factor_task(1) ? Mycelium.to_factor_task(3) : t for t in ts2]
    @test Mycelium.to_factor_task(1) in ts2 && !(Mycelium.to_factor_task(3) in ts2)
    @test !GibbsSampler(g2, (:u1,); schedule = TreeSchedule(bogus, MessageTask[])).incremental
end
