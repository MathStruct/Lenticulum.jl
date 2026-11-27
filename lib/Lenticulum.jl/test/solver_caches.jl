# Q11c (C8, C9 of `vault/Design/Solver Caches.md`): the problem/cache form of inference and EM.
#
# `solve!(init(InferenceProblem(g, ps, st), sched))` and `marginals(cache)` equal `infer!`
# bitwise; `reinit!` keeps or clears the store, pins survive both; `solve!` on an `EMProblem`
# equals `fit_em` bitwise (with and without `accelerate`); `step!` k times equals
# `fit_em(...; iters = k)`; a custom `mstep` is used; the edges (`iters = 0`, a graph with no
# learnable factor) behave. Fixtures: `gaussian_oracle.jl`'s random trees, a loopy grid, and
# `em.jl`'s EM fixtures (both files are included before this one in `runtests.jl`).

using Test, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, LuxCore, Random
# CommonSolve's verbs are not re-exported (C1); Mycelium imports them, so they are reachable from it.
using Mycelium: init, solve, solve!
# The `fit_em` loop of before Q11c, frozen (Codex's review of Q11c, finding 8).
isdefined(@__MODULE__, :FitEMReference) ||
    include(joinpath(@__DIR__, "..", "..", "MyceliumLearning.jl", "test", "support", "fit_em_reference.jl"))
using .FitEMReference: fit_em_reference

# Bitwise equality of belief parameters: `===` on immutable leaves, elementwise on arrays.
sc_bitwise(a, b) = a === b
function sc_bitwise(a::AbstractArray, b::AbstractArray)
    (typeof(a) === typeof(b) && size(a) == size(b)) || return false
    return all(sc_bitwise(x, y) for (x, y) in zip(a, b))
end
function sc_bitwise(a::T, b::T) where {T}
    a === b && return true
    isbitstype(T) && return false
    ismutable(a) && return false
    return all(n -> sc_bitwise(getfield(a, n), getfield(b, n)), fieldnames(T))
end

sc_marginals_equal(m1::NamedTuple, m2::NamedTuple) =
    keys(m1) == keys(m2) && all(k -> sc_bitwise(m1[k], m2[k]), keys(m1))

function sc_report_equal(r1::ConvergenceReport, r2::ConvergenceReport)
    return r1.converged == r2.converged && r1.sweeps == r2.sweeps && r1.residual === r2.residual &&
           r1.reason == r2.reason && r1.exact == r2.exact
end

sc_marginals_of(s, g) =
    NamedTuple{Tuple(v.name for v in g.variables)}(Tuple(marginal(s, g, v.id) for v in g.variables))

# A loopy grid of 1-d variables: a prior per node, Gaussian edges to the right and down neighbours,
# one clamped observation on the corner.
function sc_grid(nx::Int, ny::Int, seed::Int)
    rng = Xoshiro(seed)
    gb = GraphBuilder()
    nm(i, j) = Symbol(:x, i, :_, j)
    for j in 1:ny, i in 1:nx
        v = nm(i, j)
        variable!(gb, v, 1)
        p = Symbol(:p, i, :_, j)
        factor!(gb, p, GaussianPrior(:x, [0.1i + 0.05j], fill(0.5, 1, 1)))
        connect!(gb, p, :x, v)
    end
    for j in 1:ny, i in 1:nx
        v = nm(i, j)
        if i < nx
            f = Symbol(:h, i, :_, j)
            factor!(gb, f, GaussianFactor(1 => 1; noise = fill(0.2, 1, 1), channels = (:a, :b)))
            connect!(gb, f, :a, v); connect!(gb, f, :b, nm(i + 1, j))
        end
        if j < ny
            f = Symbol(:w, i, :_, j)
            factor!(gb, f, GaussianFactor(1 => 1; noise = fill(0.25, 1, 1), channels = (:a, :b)))
            connect!(gb, f, :a, v); connect!(gb, f, :b, nm(i, j + 1))
        end
    end
    variable!(gb, :y, 1)
    factor!(gb, :obs, GaussianFactor(1 => 1; noise = fill(0.4, 1, 1), channels = (:a, :b)))
    connect!(gb, :obs, :a, nm(1, 1)); connect!(gb, :obs, :b, :y)
    factor!(gb, :dat, DataFactor(:v, [1.3])); connect!(gb, :dat, :v, :y; direction = Emitting())
    g = validate(build(gb))
    ps0 = LuxCore.initialparameters(rng, g)
    kv = Dict{Symbol,Any}(pairs(ps0))
    for k in keys(ps0)
        s = String(k)
        if startswith(s, "h") || startswith(s, "w") || k == :obs
            kv[k] = (A = fill(0.7 + 0.2 * rand(rng), 1, 1), b = [0.3 * rand(rng) - 0.15])
        end
    end
    ps = NamedTuple{keys(ps0)}(Tuple(kv[k] for k in keys(ps0)))
    return g, ps, LuxCore.initialstates(rng, g)
end

@testset "solver caches (Q11c): solve!(init(InferenceProblem)) equals infer! bitwise" begin
    GO = GaussianOracle
    fixtures = Any[]
    for seed in 1:6
        rng = Xoshiro(seed)
        t = GO.random_tree(rng, rand(rng, 2:5); chain = isodd(seed))
        g, ps, st = GO.graph(t)
        push!(fixtures, (g, ps, st, (tree_schedule(g), flooding_schedule(g))))
    end
    g, ps, st = sc_grid(3, 3, 5)
    push!(fixtures, (g, ps, st, (flooding_schedule(g), spanning_tree_schedule(g))))
    for (g, ps, st, scheds) in fixtures
        for sched in scheds
            m, rep, st2, s = infer!(g, sched, ps, st)
            cache = init(InferenceProblem(g, ps, st), sched)
            rep2, st3 = solve!(cache)
            @test sc_report_equal(rep2, rep)
            @test sc_bitwise(st3, st2)
            @test sc_marginals_equal(marginals(cache), m)
            # the one-call form returns infer!'s 4-tuple, bitwise
            m3, rep3, st4, s3 = solve(InferenceProblem(g, ps, st), sched)
            @test sc_report_equal(rep3, rep)
            @test sc_bitwise(st4, st2)
            @test sc_marginals_equal(m3, m)
            @test s3 isa MessageStore
            @test sc_bitwise(first(LenticulumCore.scalar_free_energy(s3, g, ps, st)),
                             first(LenticulumCore.scalar_free_energy(s, g, ps, st)))
        end
    end
    # keywords pass through init to propagate! unchanged
    g, ps, st = sc_grid(3, 2, 9)
    sched = flooding_schedule(g)
    m, rep, st2, s = infer!(g, sched, ps, st; maxsweeps = 7, tol = 1e-9, damping = 0.2)
    cache = init(InferenceProblem(g, ps, st), sched; maxsweeps = 7, tol = 1e-9, damping = 0.2)
    rep2, st3 = solve!(cache)
    @test sc_report_equal(rep2, rep)
    @test sc_bitwise(st3, st2)
    @test sc_marginals_equal(marginals(cache), m)    # the returned states replace the cache's: the next solve! starts from them
    @test cache.st === st3
end

@testset "solver caches (Q11c): reinit! keeps or clears the store, pins survive" begin
    GO = GaussianOracle
    rng = Xoshiro(21)
    t = GO.random_tree(rng, 4; chain = true)
    g, ps, st = GO.graph(t)
    sched = flooding_schedule(g)
    cache = init(InferenceProblem(g, ps, st), sched)
    solve!(cache)
    pin!(cache.store, g, :x2, fill(0.25, t.dims[2]))
    # reset = false: the messages are kept, and solve! is propagate! on the kept store
    s_warm = deepcopy(cache.store)
    reinit!(cache; reset = false)
    @test haskey(cache.store.pins, g.variable_index[:x2])
    rep2, st2 = solve!(cache)
    rep3, st3 = propagate!(s_warm, g, sched, ps, st)
    @test sc_report_equal(rep2, rep3)
    @test sc_bitwise(st2, st3)
    @test sc_marginals_equal(marginals(cache), sc_marginals_of(s_warm, g))
    # reset = true: messages cleared (pin kept), the result equals a fresh cache with the same pin
    @test any(ei -> has_to_variable(cache.store, ei), 1:nedges(g))    # solved store has messages
    reinit!(cache; reset = true)
    @test haskey(cache.store.pins, g.variable_index[:x2])
    @test cache.store.iteration == 0 && !any(ei -> has_to_variable(cache.store, ei), 1:nedges(g))
    rep4, _ = solve!(cache)
    fresh = init(InferenceProblem(g, ps, st), sched)
    pin!(fresh.store, g, :x2, fill(0.25, t.dims[2]))
    rep5, _ = solve!(fresh)
    @test sc_report_equal(rep4, rep5)
    @test sc_marginals_equal(marginals(cache), marginals(fresh))
    @test marginals(cache)[:x2] isa DiracBelief
    @test sc_bitwise(marginals(cache)[:x2].value, fill(0.25, t.dims[2]))
    # reinit! with new parameters: solve! uses them, equals a fresh cache on them
    k = first(k for k in keys(ps) if startswith(String(k), "f"))
    ps2 = merge(ps, NamedTuple{(k,)}((merge(getfield(ps, k), (b = getfield(ps, k).b .+ 0.1,)),)))
    reinit!(cache; ps = ps2)
    rep6, _ = solve!(cache)
    fresh2 = init(InferenceProblem(g, ps2, st), sched)
    pin!(fresh2.store, g, :x2, fill(0.25, t.dims[2]))     # the reused cache kept its pin
    rep7, _ = solve!(fresh2)
    @test sc_report_equal(rep6, rep7)
    @test sc_marginals_equal(marginals(cache), marginals(fresh2))
end

@testset "solver caches (Q11c): solve! on an EMProblem equals fit_em bitwise" begin
    N = 60
    x, y = em_lines_data(N)
    g = em_lines_graph(x, y)
    ps0 = em_lines_ps(N, [0.5, -0.5], [0.0, 0.0], log.([0.5, 0.5]), log.([1.0, 1.0]))
    sched = em_sweep(g)
    st = NamedTuple()
    for accelerate in (false, true), tol in (1e-12, -Inf)
        iters = 6
        p1, F1, s1 = fit_em(g, ps0, st; schedule = sched, iters = iters, tol = tol, accelerate = accelerate)
        p2, F2, s2 = solve(EMProblem(g, ps0, st), EM(sched; accelerate = accelerate); iters = iters, tol = tol)
        @test sc_bitwise(p2, p1)
        @test typeof(F2) === typeof(F1) && length(F2) == length(F1) && all(sc_bitwise.(F2, F1))
        @test sc_bitwise(first(LenticulumCore.scalar_free_energy(s2, g, p2, st)),
                         first(LenticulumCore.scalar_free_energy(s1, g, p1, st)))
    end
    # against the frozen loop of before Q11c, with a cold and a warm store
    for accelerate in (false, true), warm in (false, true)
        sr = warm ? (s = MessageStore(g); sweep!(s, g, sched, ps0, st); s) : nothing
        sc = warm ? deepcopy(sr) : nothing
        pr, Fr, _ = fit_em_reference(g, ps0, st; schedule = sched, iters = 6, tol = 1e-12, accelerate, store = sr)
        pc, Fc, _ = solve(EMProblem(g, ps0, st), EM(sched; accelerate); iters = 6, tol = 1e-12, store = sc)
        @test sc_bitwise(pc, pr)
        @test typeof(Fc) === typeof(Fr) && length(Fc) == length(Fr) && all(sc_bitwise.(Fc, Fr))
    end
    # step! k times equals fit_em(...; iters = k)
    for k in (1, 2, 4), accelerate in (false, true)
        pk, Fk, _ = fit_em(g, ps0, st; schedule = sched, iters = k, tol = -Inf, accelerate = accelerate)
        cache = init(EMProblem(g, ps0, st), EM(sched; accelerate = accelerate); iters = k, tol = -Inf)
        for _ in 1:k
            step!(cache)
        end
        @test sc_bitwise(cache.ps, pk)
        @test typeof(cache.Fs) === typeof(Fk) && length(cache.Fs) == length(Fk) && all(sc_bitwise.(cache.Fs, Fk))
        ps3, Fs3, _ = solve!(cache)          # nothing left to do
        @test sc_bitwise(ps3, pk) && length(Fs3) == length(Fk) && all(sc_bitwise.(Fs3, Fk))
    end
    # a custom mstep is used
    calls = Ref(0)
    custom_mstep(s, g, ps, st) = (calls[] += 1; em_step(s, g, ps, st))
    p4, F4, _ = solve(EMProblem(g, ps0, st), EM(sched; mstep = custom_mstep); iters = 3, tol = -Inf)
    p5, F5, _ = fit_em(g, ps0, st; schedule = sched, iters = 3, tol = -Inf, mstep = custom_mstep)
    @test calls[] > 0
    @test sc_bitwise(p4, p5) && typeof(F4) === typeof(F5) && length(F4) == length(F5) && all(sc_bitwise.(F4, F5))
    # iters = 0: only the final E-step runs
    p0, F0, s0 = fit_em(g, ps0, st; schedule = sched, iters = 0)
    p0c, F0c, s0c = solve(EMProblem(g, ps0, st), EM(sched); iters = 0)
    @test sc_bitwise(p0c, p0)
    @test length(F0c) == length(F0) == 1 && sc_bitwise(F0c[1], F0[1])
    @test sc_bitwise(first(LenticulumCore.scalar_free_energy(s0c, g, p0c, st)),
                     first(LenticulumCore.scalar_free_energy(s0, g, p0, st)))
    # a graph with no learnable factor
    gf = em_lines_graph(x, y; freeze = :all)
    schedf = em_sweep(gf)
    pn, Fn, _ = fit_em(gf, ps0, st; schedule = schedf, iters = 5, tol = 1e-10)
    pnc, Fnc, _ = solve(EMProblem(gf, ps0, st), EM(schedf); iters = 5, tol = 1e-10)
    @test sc_bitwise(pnc, pn)
    @test length(Fnc) == length(Fn) && all(sc_bitwise.(Fnc, Fn))
end
