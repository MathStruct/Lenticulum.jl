# I38: the Gibbs sampler's incremental updates against the full rerun, on conditional-Gaussian trees.
# A random tree of states, x_t = x_{p(t)} + u_t + noise with u_t switched by a binary k_t
# (`SwitchingConstraintFactor`), some states observed through a `LinearConstraintFactor` on data (the
# data edges emit only, the observation edges absorb only). All switches are sampled, the states
# integrated out. Oracle: at every update the conditional equals the full rerun's at the same pins
# (to 1e-12; it is bit for bit here), and one random stream gives the same chain.
module I38Gibbs

using Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random, Test
import LuxCore

function switching_tree(rng, T; d = 2)
    Id = Matrix(1.0I, d, d)
    b = GraphBuilder()
    for t in 1:T
        variable!(b, Symbol(:x, t), d)
    end
    factor!(b, :prior, GaussianPrior(:x1, zeros(d), Id))
    connect!(b, :prior, :x1, :x1; direction = Bidirectional())
    upd = Dict{Symbol,Any}()
    for t in 2:T
        p = rand(rng, 1:(t - 1))
        u, k, dyn, sw = Symbol(:u, t), Symbol(:k, t), Symbol(:dyn, t), Symbol(:sw, t)
        variable!(b, u, d); variable!(b, k, 2)
        factor!(b, dyn, LinearConstraintFactor((y = d, x = d, u = d), d; noise = 0.01))
        connect!(b, dyn, :y, Symbol(:x, t)); connect!(b, dyn, :x, Symbol(:x, p)); connect!(b, dyn, :u, u)
        factor!(b, sw, SwitchingConstraintFactor((u = d,), 2, d; noise = 1e-3))
        connect!(b, sw, :u, u); connect!(b, sw, :k, k)
        upd[dyn] = (A = (y = Id, x = -Id, u = -Id), c = zeros(d))
        upd[sw] = (A = (u = Id,), b = [zeros(d) randn(rng, d)], logw = log.([0.7, 0.3]))
    end
    for t in 1:T
        rand(rng) < 0.6 || continue
        o, ob, dat = Symbol(:o, t), Symbol(:obs, t), Symbol(:data, t)
        variable!(b, o, d)
        factor!(b, dat, DataFactor(o, randn(rng, d)))
        factor!(b, ob, LinearConstraintFactor((o = d, x = d), d; noise = 0.04))
        connect!(b, dat, o, o; direction = Emitting())
        connect!(b, ob, :o, o; direction = Absorbing())
        connect!(b, ob, :x, Symbol(:x, t))
        upd[ob] = (A = (o = Id, x = -Id), c = zeros(d))
    end
    g = build(b)
    ps = merge(LuxCore.initialparameters(Xoshiro(0), g), NamedTuple(upd))
    return g, ps, Tuple(Symbol(:k, t) for t in 2:T)
end

@testset "incremental Gibbs updates on conditional-Gaussian trees (I38)" begin
    st = NamedTuple()
    worst = 0.0
    for trial in 1:12
        rng = Xoshiro(200 + trial)
        g, ps, ks = switching_tree(rng, rand(rng, 2:9))
        inc = GibbsSampler(g, ks)
        full = GibbsSampler(g, ks; incremental = false)
        @test inc.incremental
        # every update's conditional against the full rerun at the same pins
        s = MessageStore(g)
        for vid in inc.sampled
            s.pins[vid] = rand(rng, 1:2)
        end
        reset!(s); s.iteration = 1
        stack = Int[]
        psi = Mycelium._indexed(ps)
        for _ in 1:3, vid in inc.sampled
            old = pop!(s.pins, vid)
            Mycelium._demand!(s, g, vid, psi, Mycelium._statebuffer(st), stack)
            c = LenticulumCore.probabilities(marginal(s, g, vid))
            r = MessageStore(g); merge!(r.pins, s.pins)
            propagate!(r, g, full.schedule, ps, st)
            cf = LenticulumCore.probabilities(marginal(r, g, vid))
            worst = max(worst, maximum(abs.(c .- cf)))
            @test maximum(abs.(c .- cf)) <= 1e-12
            new = rand(rng, 1:2)
            s.pins[vid] = new
            isequal(old, new) || Mycelium._invalidate_from!(s, g, vid, stack)
        end
        # one random stream, one chain
        r1, r2 = Xoshiro(trial), Xoshiro(trial)
        a, _ = gibbs_init(inc, ps, st; rng = r1)
        b, _ = gibbs_init(full, ps, st; rng = r2)
        @test gibbs_points(a, inc) == gibbs_points(b, full)
        for _ in 1:4
            gibbs_sweep!(a, inc, ps, st; rng = r1)
            gibbs_sweep!(b, full, ps, st; rng = r2)
            @test gibbs_points(a, inc) == gibbs_points(b, full)
        end
        # record! reruns inference on the incremental store: the record equals one from a fresh store
        b1, b2 = SampleBuffer(WindowFilter(2)), SampleBuffer(WindowFilter(2))
        record!(b1, a, inc, ps, st)
        record!(b2, inc, gibbs_points(a, inc), ps, st)
        @test only(b1.entries).total == only(b2.entries).total
    end
    @info "I38: largest difference of a conditional from the full rerun's" worst
end

end # module
