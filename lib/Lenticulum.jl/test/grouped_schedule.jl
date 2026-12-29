# I35: `grouped_schedule` gives the messages of the schedule it groups. On the host bit for bit; with stacked kernels (on the
# host by `stacked = true`, on JLArrays by default) up to rounding, on random trees and random loopy graphs of untied factors.
module GroupedScheduleTests
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random, Adapt, JLArrays, LuxCore

spd(rng, T, n) = (M = randn(rng, T, n, n); Matrix(Symmetric(M * M' + T(0.5) * I)))

# `nv` variables, a tree and `extra` more links between random pairs, each factor with its own coefficients, dimensions from
# `dims`; both relation types; some variables
# observed through a relation, with `weak` by one equation only (flat messages).
function random_graph(rng, nv; T = Float64, dims = (2,), extra = 0, weak = false)
    b, ps = GraphBuilder(), Pair{Symbol,Any}[]
    d = rand(rng, dims, nv)
    for i in 1:nv
        variable!(b, Symbol(:x, i), d[i])
        factor!(b, Symbol(:prior, i), GaussianPrior(:x, randn(rng, T, d[i]), spd(rng, T, d[i]))); connect!(b, Symbol(:prior, i), :x, Symbol(:x, i))
        push!(ps, Symbol(:prior, i) => NamedTuple())
    end
    links = vcat([(rand(rng, 1:(i - 1)), i) for i in 2:nv], [Tuple(randperm(rng, nv)[1:2]) for _ in 1:extra])
    for (k, (i, j)) in enumerate(links)
        f = Symbol(:link, k)
        if isodd(k)
            factor!(b, f, GaussianFactor(d[i] => d[j]; noise = spd(rng, T, d[j]), channels = (:a, :b)))
            push!(ps, f => (A = T(0.4) .* randn(rng, T, d[j], d[i]), b = randn(rng, T, d[j])))
        else
            factor!(b, f, LinearConstraintFactor((a = d[i], b = d[j]), d[j]; noise = spd(rng, T, d[j])))
            push!(ps, f => (A = (a = T(0.4) .* randn(rng, T, d[j], d[i]), b = Matrix{T}(I, d[j], d[j]) .+ T(0.1) .* randn(rng, T, d[j], d[j])), c = randn(rng, T, d[j])))
        end
        connect!(b, f, :a, Symbol(:x, i)); connect!(b, f, :b, Symbol(:x, j))
    end
    for i in 1:nv
        rand(rng) < 0.6 || continue
        m = weak ? 1 : d[i]
        o, y, h = Symbol(:obs, i), Symbol(:y, i), Symbol(:data, i)
        variable!(b, y, m)
        factor!(b, o, GaussianFactor(d[i] => m; noise = spd(rng, T, m), channels = (:a, :b)))
        push!(ps, o => (A = randn(rng, T, m, d[i]), b = randn(rng, T, m)))
        connect!(b, o, :a, Symbol(:x, i)); connect!(b, o, :b, y)
        factor!(b, h, DataFactor(:v, randn(rng, T, m))); connect!(b, h, :v, y; direction = Emitting())
        push!(ps, h => NamedTuple())
    end
    g = build(b)
    nt = NamedTuple(ps)
    return g, NamedTuple{Mycelium.parameter_keys(g)}(nt), LuxCore.initialstates(rng, g)
end

host(x) = Array(x)
moments(::Union{Nothing,TrivialBelief}) = nothing
moments(b::DiracBelief) = (host(b.value),)
moments(b::GaussianBelief) = (host(b.η), host(b.Λ))
moments(b::ExtendedGaussian) = moments(GaussianBelief(b))
bits(b::ExtendedGaussian) = (b.μ, b.Σ, b.D)
bits(b::GaussianBelief) = (b.η, b.Λ, b.improper)
bits(b) = moments(b)
# whether a message is flat along some direction: η and Λ alone do not tell a rounded zero from a small precision
isflat(b::GaussianBelief) = b.improper
isflat(b::ExtendedGaussian) = size(b.D, 2) > 0
isflat(b) = false
near(::Nothing, ::Nothing, tol) = true
near(a::Tuple, b::Tuple, tol) = length(a) == length(b) && all(((x, y),) -> isapprox(x, y; atol = tol, rtol = tol), zip(a, b))
near(a, b, tol) = false
messages(s) = [m === nothing ? nothing : m.belief for dir in (s.to_variable, s.to_factor) for m in dir]
iterations(s) = [m === nothing ? nothing : m.iteration for dir in (s.to_variable, s.to_factor) for m in dir]
stacked(sch, s) = haskey(sch.memory, s) ? count(!isnothing, vcat(sch.memory[s].to_variable, sch.memory[s].to_factor)) : 0

# sweep by sweep against the plain schedule: residuals, messages, iteration numbers and state
function same_sweeps(g, ps, st, sched, sch, tol; n = 4, damping = 0.0, on = identity, step = sweep!, residuals = true)
    gc, pc = on(g), on(ps)
    a, c = MessageStore(g), MessageStore(gc)
    ok, sa, sc = true, st, st
    for _ in 1:n
        old = messages(c)
        ra, sa = sweep!(a, g, sched, ps, sa; damping)
        rc, sc = step(c, gc, sch, pc, sc; damping)
        # `residuals = false`: against the distances of these messages, since a flat summand leaves the two sweeps in different coordinates
        residuals || (ra = maximum(((x, y),) -> Mycelium.belief_distance(x, y), Iterators.filter(!isnothing ∘ last, zip(old, messages(c)))))
        ok &= (isinf(ra) ? isinf(rc) : tol == 0 ? ra === rc : isapprox(ra, rc; atol = 20tol, rtol = 20tol))
        ok &= map(isflat, messages(a)) == map(isflat, messages(c))
        ok &= sa === sc && iterations(a) == iterations(c)
        ok &= tol == 0 ? isequal(map(bits, messages(a)), map(bits, messages(c))) : all(((x, y),) -> near(moments(x), moments(y), tol), zip(messages(a), messages(c)))
    end
    return ok, c
end

@testset "levels keep what each message reads" begin
    for seed in 1:20
        rng = Xoshiro(seed)
        g, _, _ = random_graph(rng, rand(rng, 2:8); extra = seed % 3)
        ts = shuffle(rng, vcat(all_tasks(g), rand(rng, all_tasks(g), 5)))       # any order, some tasks twice
        level = Mycelium._task_levels(g, ts)
        reads(t, u) = t.kind === :to_factor ? u.kind === :to_variable && u.edge != t.edge && g.edges[u.edge].variable == g.edges[t.edge].variable :
                      u.kind === :to_factor && u.edge != t.edge && g.edges[u.edge].factor == g.edges[t.edge].factor
        @test all(level[i] < level[j] for j in eachindex(ts) for i in 1:(j - 1) if ts[i] == ts[j] || reads(ts[j], ts[i]))
        @test all(level[i] <= level[j] for j in eachindex(ts) for i in 1:(j - 1) if reads(ts[i], ts[j]))
    end
    g, _, _ = random_graph(Xoshiro(1), 6; extra = 2)
    @test length(grouped_schedule(g, flooding_schedule(g)).levels) == 1
    b = GraphBuilder(); variable!(b, :x, 1); foreach(i -> (factor!(b, Symbol(:p, i), GaussianPrior(:x, [0.0], [1.0;;])); connect!(b, Symbol(:p, i), :x, :x)), 1:5)
    @test length(grouped_schedule(build(b), tree_schedule(build(b))).levels) <= 3    # a star is shallow
end

@testset "on the host, bit for bit" begin
    for seed in 1:16
        rng = Xoshiro(seed)
        g, ps, st = random_graph(rng, rand(rng, 2:9); dims = (1, 2, 3), extra = iseven(seed) ? 2 : 0, weak = seed % 4 < 2)
        for sched in (flooding_schedule(g), SequentialSchedule(shuffle(rng, all_tasks(g))), (istree(g) ? (tree_schedule(g),) : ())...), damping in (0.0, 0.3)
            sch = grouped_schedule(g, sched; atleast = 1)
            @test first(same_sweeps(g, ps, st, sched, sch, 0; damping, step = Mycelium._grouped_sweep!))    # the grouped order
            @test first(same_sweeps(g, ps, st, sched, sch, 0; damping))
        end
    end
end

@testset "stacked kernels, $T, $(on === identity ? "host" : "JLArrays")" for (T, tol) in ((Float64, 1e-9), (Float32, 2f-2)), on in (identity, x -> adapt(JLArray, x))
    used = 0
    for seed in 1:(on === identity ? 24 : 6)
        rng = Xoshiro(100 + seed)
        weak = seed % 4 < 2        # flat messages: the two sweeps measure their residuals in different coordinates (`grouped.md`)
        g, ps, st = random_graph(rng, rand(rng, 4:9); T, dims = seed % 3 == 0 ? (1, 3) : (2,), extra = seed % 2 == 0 ? 2 : 0, weak)
        for sched in (flooding_schedule(g), (istree(g) ? (tree_schedule(g),) : ())...), damping in (0.0, 0.25)
            sch = grouped_schedule(g, sched; atleast = 2, stacked = on === identity ? true : nothing)
            ok, c = same_sweeps(g, ps, st, sched, sch, tol; damping, on, residuals = !weak)
            @test ok
            used += stacked(sch, c)
            @test all(b -> b === nothing || b isa TrivialBelief || eltype(first(bits(b))) === T, messages(c))
        end
    end
    @test used > 100
end

@testset "flat messages stay flat" begin
    # a variable of three dimensions seen by two scalar observations (their sum is flat), and a square relation of rank one
    rng = Xoshiro(7); b, ps = GraphBuilder(), Pair{Symbol,Any}[]
    for i in 1:4
        x, z = Symbol(:x, i), Symbol(:z, i)
        variable!(b, x, 3); variable!(b, z, 3)
        for v in (x, z)
            f = Symbol(:prior_, v); factor!(b, f, GaussianPrior(:x, randn(rng, 3), spd(rng, Float64, 3))); connect!(b, f, :x, v); push!(ps, f => NamedTuple())
        end
        for k in 1:2
            y, o, h = Symbol(:y, i, :_, k), Symbol(:o, i, :_, k), Symbol(:h, i, :_, k)
            variable!(b, y, 1); factor!(b, o, GaussianFactor(3 => 1; noise = 0.5, channels = (:a, :b))); connect!(b, o, :a, x); connect!(b, o, :b, y)
            factor!(b, h, DataFactor(:v, randn(rng, 1))); connect!(b, h, :v, y; direction = Emitting())
            push!(ps, o => (A = randn(rng, 1, 3), b = randn(rng, 1)), h => NamedTuple())
        end
        f = Symbol(:link, i); factor!(b, f, GaussianFactor(3 => 3; noise = spd(rng, Float64, 3), channels = (:a, :b)))
        connect!(b, f, :a, z); connect!(b, f, :b, x); push!(ps, f => (A = randn(rng, 3) * randn(rng, 3)', b = randn(rng, 3)))
    end
    g = build(b); ps = NamedTuple{Mycelium.parameter_keys(g)}(NamedTuple(ps)); st = LuxCore.initialstates(rng, g)
    for sched in (flooding_schedule(g), SequentialSchedule(all_tasks(g)))
        ok, c = same_sweeps(g, ps, st, sched, grouped_schedule(g, sched; atleast = 2, stacked = true), 1e-9; n = 8, residuals = false)
        @test ok && count(isflat, messages(c)) >= 12
    end
end

@testset "propagate!: the exact marginals" begin
    for seed in 1:6
        g, ps, st = random_graph(Xoshiro(200 + seed), 8; weak = isodd(seed))
        exact = infer!(g, tree_schedule(g), ps, st)
        for sched in (tree_schedule(g), flooding_schedule(g)), rtol in (0.0, 1e-9)
            m, rep, _, _ = infer!(g, grouped_schedule(g, sched; atleast = 2, stacked = true), ps, st; rtol)
            @test rep.converged && rep.exact == (sched isa TreeSchedule)
            @test all(i -> belief_mean(m[Symbol(:x, i)]) ≈ belief_mean(exact[1][Symbol(:x, i)]) && belief_cov(m[Symbol(:x, i)]) ≈ belief_cov(exact[1][Symbol(:x, i)]), 1:8)
        end
    end
end

@testset "what is kept between sweeps" begin
    g, ps, st = random_graph(Xoshiro(5), 9; extra = 2)
    sched = flooding_schedule(g)
    run(sch, s, g, ps; n = 1) = (foreach(_ -> sweep!(s, g, sch, ps, st), 1:n); map(moments, messages(s)))
    same(a, b) = all(((x, y),) -> near(x, y, 1e-9), zip(a, b))
    sch = grouped_schedule(g, sched; atleast = 2, stacked = true)
    a, c = MessageStore(g), MessageStore(g)
    @test same(run(sched, a, g, ps; n = 3), run(sch, c, g, ps; n = 3))
    # new parameters, another graph of the structure, messages written or pinned from outside
    ps2 = map(p -> haskey(p, :b) ? merge(p, (b = p.b .+ 1,)) : p, ps)
    @test same(run(sched, a, g, ps2), run(sch, c, g, ps2))
    g2, _, _ = random_graph(Xoshiro(5), 9; extra = 2)
    b = GraphBuilder(g2); replace_factor!(b, :prior1, GaussianPrior(:x, [5.0, 5.0], [0.1 0; 0 0.1])); g2 = build(b)
    @test same(run(sched, a, g2, ps2), run(sch, c, g2, ps2))
    for e in eachindex(g.edges)                    # each edge in turn: some are read in a stack, some alone
        g.edges[e].channel === :v && continue
        d = LenticulumCore.dimension(a.to_variable[e].belief)
        foreach(s -> (s.to_variable[e] = Message(GaussianBelief(fill(3.0, d), Matrix(2.0I, d, d)), 1)), (a, c))
        @test same(run(sched, a, g2, ps2), run(sch, c, g2, ps2))
    end
    foreach(s -> pin!(s, g2, :x3, [1.0, 2.0]), (a, c))
    @test same(run(sched, a, g2, ps2; n = 2), run(sch, c, g2, ps2; n = 2))
    # changed in place: seen with `reuse = false`
    sch0 = grouped_schedule(g, sched; atleast = 2, stacked = true, reuse = false)
    foreach(p -> haskey(p, :b) && (p.b .+= 1), values(ps2))
    @test same(run(sched, a, g2, ps2), run(sch0, c, g2, ps2)) && isempty(sch0.memory)
end

@testset "a damped Float32 message stays Float32" begin                # it became Float64 with the default Float64 damping
    a, b = GaussianBelief(Float32[1, 2], Float32[2 0; 0 3]), GaussianBelief(Float32[0, 1], Float32[1 0; 0 1])
    flat(x) = LenticulumCore.extended(GaussianBelief(Float32[x, 0], Float32[x 0; 0 0], true))
    for (x, y) in ((a, b), (flat(1), flat(2)), (a, flat(1)), (flat(1), a))
        d = Mycelium.damp(x, y, 0.7)
        @test all(v -> eltype(v) === Float32, Iterators.filter(v -> v isa AbstractArray, bits(d)))
    end
    c = Mycelium.damp(a, b, 0.7)
    @test c.η ≈ 0.7f0 .* a.η .+ 0.3f0 .* b.η && c.Λ ≈ 0.7f0 .* a.Λ .+ 0.3f0 .* b.Λ
    @test eltype(Mycelium.damp(a, GaussianBelief([0.0, 1], [1.0 0; 0 1]), 0.7).η) === Float64
end

@testset "what is refused, and what falls back" begin
    g, ps, st = random_graph(Xoshiro(1), 4)
    @test_throws ArgumentError grouped_schedule(g, ResidualSchedule())
    @test_throws ArgumentError grouped_schedule(g, tree_schedule(g); atleast = 0)
    @test_throws ArgumentError sweep!(MessageStore(g), g, grouped_schedule(g, tree_schedule(g)), ps, st; damping = 1.0)
    @test tasks(grouped_schedule(g, tree_schedule(g))) == tasks(tree_schedule(g))
    b = GraphBuilder(g); factor!(b, :more, GaussianPrior(:x, zeros(2), [1.0 0; 0 1])); connect!(b, :more, :x, :x1); more = build(b)
    kept = transfer(grouped_schedule(g, flooding_schedule(g); atleast = 3, stacked = true), g, more)
    @test kept isa GroupedSchedule && kept.atleast == 3 && kept.stacked && length(tasks(kept)) == length(all_tasks(g))
    bad = merge(ps, (link1 = merge(ps.link1, (A = [NaN NaN; NaN NaN],)),))
    @test_throws Exception infer!(g, grouped_schedule(g, tree_schedule(g); atleast = 1, stacked = true), bad, st)
end
end
