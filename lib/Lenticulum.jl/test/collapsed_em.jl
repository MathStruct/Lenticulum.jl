# S3: `collapsed_em_step`, the M-step with the intermediates of a cluster integrated out. Oracle: the expected log-density
# of (x, a) with the intermediates integrated out densely, written out here without the library: its gradient vanishes at the step's result.
# Then: free energies do not increase, the fixed point is that of plain EM, and small switch noise does not slow it down.
using Test, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, Random, ForwardDiff, ADTypes, DifferentiationInterface, Adapt, JLArrays

const CE_D = 2
ce_psd(rng, s = 0.3) = (L = randn(rng, CE_D, CE_D); s^2 .* (L * L' + I))
# observed x = c − Σₗ Aₗ uₗ + ε, Bₗ uₗ = bₗₖ + εₗ, with two or three states; `latent`: x is not observed itself but with noise, outside the cluster
function ce_graph(X, m; latent = false, plate = true, params = :mix, extra = false, weight = 1.0)
    N = size(X, 2); b = GraphBuilder()
    for i in 1:N
        r(s) = replica_name(s, i)
        variable!(b, r(:x), CE_D)
        if latent
            variable!(b, r(:y), CE_D)
            factor!(b, r(:d), DataFactor(:y, X[:, i])); connect!(b, r(:d), :y, r(:y); direction = Emitting())
            factor!(b, r(:obs), GaussianFactor(CE_D => CE_D; noise = m.R); params = :obs, freeze = ((:A,), (:b,)))
            connect!(b, r(:obs), :x, r(:x)); connect!(b, r(:obs), :y, r(:y))
        else
            factor!(b, r(:d), DataFactor(:x, X[:, i])); connect!(b, r(:d), :x, r(:x); direction = Emitting())
        end
        factor!(b, r(:sum), LinearConstraintFactor((x = CE_D, u1 = CE_D, u2 = CE_D), CE_D; noise = m.Q0); params = :sum, freeze = m.freeze)
        connect!(b, r(:sum), :x, r(:x))
        for l in 1:2
            variable!(b, r(Symbol(:u, l)), CE_D); variable!(b, r(Symbol(:k, l)), m.K[l])
            factor!(b, r(Symbol(:sw, l)), SwitchingConstraintFactor((u = CE_D,), m.K[l], CE_D; noise = m.Q[l]); params = Symbol(:sw, l), freeze = (:A,))
            connect!(b, r(Symbol(:sw, l)), :u, r(Symbol(:u, l))); connect!(b, r(Symbol(:sw, l)), :k, r(Symbol(:k, l)))
            connect!(b, r(:sum), Symbol(:u, l), r(Symbol(:u, l)))
        end
        if extra                                            # a learned prior of x: an ordinary M-step beside the collapsed one
            factor!(b, r(:px), GaussianPrior(:x, zeros(CE_D), Matrix(4.0I, CE_D, CE_D); learn_noise = :diagonal); params = :px); connect!(b, r(:px), :x, r(:x))
        end
    end
    inside = extra ? [:sum, :sw1, :sw2, :px] : [:sum, :sw1, :sw2]
    plate || return cluster(build(b), [replica_name(:c, i) => [replica_name(f, i) for f in inside] for i in 1:N]; params)
    return cluster(as_plate(build(b), :pts, N; weight), :pts, :c, inside; params)
end
function ce_model(rng; s = 0.3, freeze = (:A,), K = (2, 3))
    A = (x = Matrix(1.0I, CE_D, CE_D), u1 = randn(rng, CE_D, CE_D), u2 = randn(rng, CE_D, CE_D))
    m = (; K, freeze, Q0 = ce_psd(rng), Q = (ce_psd(rng, s), ce_psd(rng, s)), R = ce_psd(rng, 0.2))
    sw(l) = (A = (u = randn(rng, CE_D, CE_D) + 2I,), b = randn(rng, CE_D, K[l]), logw = randn(rng, K[l]))
    return m, (sum = (A = A, c = randn(rng, CE_D)), sw1 = sw(1), sw2 = sw(2))
end
function ce_ps(gc, inner)
    out = merge(NamedTuple(k => NamedTuple() for k in Mycelium.parameter_keys(gc)), (mix = inner,))
    return haskey(out, :obs) ? merge(out, (obs = (A = Matrix(1.0I, CE_D, CE_D), b = zeros(CE_D)),)) : out
end
ce_sched(gc) = isempty(plates(gc)) ? SequentialSchedule(all_tasks(gc)) : plate_schedule(gc)
function ce_estep(gc, ps)
    s = MessageStore(gc); sch = ce_sched(gc)
    for _ in 1:3; sweep!(s, gc, sch, ps, NamedTuple()); end
    return s
end

# the dense model: p(y, k1, k2), with x = c − A1 u1 − A2 u2 + ε and y = x + noise if latent
lse(v) = (m = maximum(v); m + log(sum(exp.(v .- m))))
ce_logw(w) = w .- lse(w)
ce_mean(p, k) = p.sum.c .- sum(p.sum.A[Symbol(:u, l)] * (p[Symbol(:sw, l)].A.u \ p[Symbol(:sw, l)].b[:, k[l]]) for l in 1:2)
ce_cov(p, m) = m.Q0 + sum((V = p.sum.A[Symbol(:u, l)] / p[Symbol(:sw, l)].A.u; V * m.Q[l] * V') for l in 1:2)
ce_quad(r, C) = -dot(r, C \ r) / 2 - logdet(Symmetric(C)) / 2 - length(r) * log(2π) / 2
ce_states(m) = vec(collect(Iterators.product(1:m.K[1], 1:m.K[2])))
# posterior masses of the states, and the mean of x given each, at p
function ce_posterior(X, p, m, latent)
    ks = ce_states(m); S = ce_cov(p, m); C = latent ? S + m.R : S
    L = [ce_quad(X[:, i] .- ce_mean(p, k), C) + ce_logw(p.sw1.logw)[k[1]] + ce_logw(p.sw2.logw)[k[2]] for k in ks, i in axes(X, 2)]
    q = exp.(L .- [lse(L[:, i]) for _ in ks, i in axes(X, 2)])
    x̄ = [latent ? ce_mean(p, k) .+ S * (C \ (X[:, i] .- ce_mean(p, k))) : X[:, i] for k in ks, i in axes(X, 2)]
    # a switch states a density of Bₗ uₗ, whose integral over uₗ is 1 / |det Bₗ|
    J = sum(log(abs(det(p[sw].A.u))) for sw in (:sw1, :sw2))
    return ks, q, x̄, [lse(L[:, i]) - J for i in axes(X, 2)]
end
# E over the posterior at p0 of log p(x, k; p), u integrated out, up to a constant
function ce_Q(p, (ks, q, x̄), m)
    S = ce_cov(p, m); lw = (ce_logw(p.sw1.logw), ce_logw(p.sw2.logw))
    return sum(q[a, i] * (ce_quad(x̄[a, i] .- ce_mean(p, k), S) + lw[1][k[1]] + lw[2][k[2]]) for (a, k) in enumerate(ks), i in axes(x̄, 2))
end
ce_vec(p) = [p.sum.c; vec(p.sw1.b); vec(p.sw2.b); p.sw1.logw; p.sw2.logw]
function ce_unvec(v, p, m)
    o = 0; take(n) = (x = v[(o + 1):(o + n)]; o += n; x)
    c = take(CE_D); b1 = reshape(take(CE_D * m.K[1]), CE_D, :); b2 = reshape(take(CE_D * m.K[2]), CE_D, :)
    return (sum = merge(p.sum, (c = c,)), sw1 = merge(p.sw1, (b = b1, logw = take(m.K[1]))), sw2 = merge(p.sw2, (b = b2, logw = take(m.K[2]))))
end

@testset "the collapsed step maximises the dense collapsed objective (random)" begin
    for seed in 1:2, latent in (false, true), plate in (true, false)
        rng = Xoshiro(seed); m, p0 = ce_model(rng); X = 2 .* randn(rng, CE_D, 25)
        gc = ce_graph(X, m; latent, plate); ps = ce_ps(gc, p0); s = ce_estep(gc, ps)
        post = ce_posterior(X, p0, m, latent)
        # (with `latent` a factor outside reads the cluster's mixture message, for which it has no free energy)
        latent || @test first(scalar_free_energy(s, gc, ps, NamedTuple())) ≈ -sum(post[4]) rtol = 1e-9          # the model written out is the graph's
        new = collapsed_em_step(s, gc, ps, NamedTuple()).mix
        Q(v) = ce_Q(ce_unvec(v, p0, m), post, m)
        @test maximum(abs, ForwardDiff.gradient(Q, ce_vec(new))) < 1e-8
        @test maximum(abs, ForwardDiff.gradient(Q, ce_vec(p0))) > 1
        @test new.sum.A == p0.sum.A && new.sw1.A == p0.sw1.A && new.sw2.A == p0.sw2.A
        # a direction the data do not determine keeps its value: the step is orthogonal to the null space
        H = ForwardDiff.hessian(v -> Q([v; ce_vec(p0)[(length(v) + 1):end]]), ce_vec(p0)[1:(CE_D * (1 + sum(m.K)))])
        E = eigen(Symmetric(H)); null = E.vectors[:, abs.(E.values) .< 1e-9 * maximum(abs, E.values)]
            @test size(null, 2) == 2CE_D && norm(null' * (ce_vec(new) .- ce_vec(p0))[axes(H, 1)]) < 1e-9
        # the plain step solves another problem, and gains less
        @test Q(ce_vec(new)) > Q(ce_vec(em_step(s, gc, ps, NamedTuple()).mix))
    end
end

@testset "frozen paths, weights, other factors, element type, device" begin
    rng = Xoshiro(7); X = 2 .* randn(rng, CE_D, 20)
    m, p0 = ce_model(rng; freeze = ((:A,), (:c,))); gc = ce_graph(X, m); ps = ce_ps(gc, p0); s = ce_estep(gc, ps)
    new = collapsed_em_step(s, gc, ps, NamedTuple()).mix; post = ce_posterior(X, p0, m, false)
    G = ce_unvec(ForwardDiff.gradient(v -> ce_Q(ce_unvec(v, p0, m), post, m), ce_vec(new)), p0, m)
    @test new.sum.c == p0.sum.c && maximum(abs, G.sum.c) < 1e-8          # b can do c's work here
    @test maximum(abs, G.sw1.b) < 1e-8 && maximum(abs, G.sw2.b) < 1e-8 && maximum(abs, G.sw2.logw) < 1e-8
    # a weighted plate (each point counted three times) changes the masses, not the maximiser
    b3 = ce_graph(X, m; weight = 3.0)
    @test ce_vec(collapsed_em_step(ce_estep(b3, ps), b3, ps, NamedTuple()).mix) ≈ ce_vec(new) rtol = 1e-9
    # a factor beside them takes its ordinary M-step
    ge = ce_graph(X, m; extra = true); px = (px = (noise = (log_precision = [0.1, -0.2],),),)
    pe = ce_ps(ge, merge(p0, px)); se = ce_estep(ge, pe)
    ne, oe = collapsed_em_step(se, ge, pe, NamedTuple()).mix, em_step(se, ge, pe, NamedTuple()).mix
    @test ne.px == oe.px && ne.px != px.px && ne.sw1.b != oe.sw1.b
    # Float32, and arrays of a device (JLArrays, no scalar indexing)
    f32(x) = x isa AbstractArray ? Float32.(x) : x isa NamedTuple ? map(f32, x) : x
    m32 = merge(m, (Q0 = f32(m.Q0), Q = f32.(m.Q))); g32 = ce_graph(f32(X), m32); p32 = f32(ps)
    n32 = collapsed_em_step(ce_estep(g32, p32), g32, p32, NamedTuple()).mix
    @test eltype(n32.sw1.b) === Float32 === eltype(n32.sw1.logw)
    @test ce_vec(n32) ≈ ce_vec(new) rtol = 1e-3
    gd, pd = adapt(JLArray, gc), adapt(JLArray, ps)
    nd = collapsed_em_step(ce_estep(gd, pd), gd, pd, NamedTuple()).mix
    @test nd.sw1.b isa JLArray && nd.sw1.logw isa JLArray
    @test ce_vec(adapt(Array, nd)) ≈ ce_vec(new) rtol = 1e-9
end

@testset "which variables are integrated out" begin
    rng = Xoshiro(8); X = 2 .* randn(rng, CE_D, 15); m, p0 = ce_model(rng)
    gc = ce_graph(X, m); ps = ce_ps(gc, p0); s = ce_estep(gc, ps)
    a = collapsed_em_step(s, gc, ps, NamedTuple())
    @test ce_vec(collapsed_em_step(s, gc, ps, NamedTuple(); integrate = (:u1, :u2)).mix) == ce_vec(a.mix)
    @test_throws r"no learned cluster node has an internal continuous variable :x" collapsed_em_step(s, gc, ps, NamedTuple(); integrate = :x)
    # integrating u1 alone holds the belief of u2: less than both, more than none
    post = ce_posterior(X, p0, m, false); Q(p) = ce_Q(p, post, m)
    one = collapsed_em_step(s, gc, ps, NamedTuple(); integrate = :u1).mix
    @test Q(p0) < Q(one) < Q(a.mix)
    # a learned coefficient on the way: the default leaves nothing out and is `em_step`; by name the coefficient keeps its value
    ml, pl = merge(m, (freeze = ((:A, :x), (:A, :u1), (:c,)),)), p0
    gl = ce_graph(X, ml); sl = ce_estep(gl, ce_ps(gl, pl))
    d = collapsed_em_step(sl, gl, ce_ps(gl, pl), NamedTuple()).mix
    e = em_step(sl, gl, ce_ps(gl, pl), NamedTuple()).mix
    @test d == e && d.sum.A.u2 != pl.sum.A.u2
    n = collapsed_em_step(sl, gl, ce_ps(gl, pl), NamedTuple(); integrate = (:u1, :u2)).mix
    @test n.sum.A == pl.sum.A && n.sw1.b != e.sw1.b
end

@testset "a regime with its own noise per outcome, read by a Gaussian factor" begin
    rng = Xoshiro(12); N = 60; Q = cat([0.02;;], [0.3;;]; dims = 3)
    X = [(rand(rng) < 0.4 ? -1.0 : 1.5) + 0.4randn(rng) for _ in 1:N]
    b = GraphBuilder()
    for i in 1:N
        r(s) = replica_name(s, i)
        variable!(b, r(:x), 1); variable!(b, r(:u), 1); variable!(b, r(:k), 2)
        factor!(b, r(:d), DataFactor(:x, [X[i]])); connect!(b, r(:d), :x, r(:x); direction = Emitting())
        factor!(b, r(:reg), RegimeFactor((u = 1,), 2, 1; noise = Q, output = :u); params = :reg); connect!(b, r(:reg), :u, r(:u)); connect!(b, r(:reg), :k, r(:k))
        factor!(b, r(:gf), GaussianFactor(1 => 1; noise = 0.1); params = :gf, freeze = ((:A,),)); connect!(b, r(:gf), :x, r(:u)); connect!(b, r(:gf), :y, r(:x))
    end
    gc = cluster(as_plate(build(b), :pts, N), :pts, :c, [:reg, :gf]; params = :mix)
    ps = merge(NamedTuple(k => NamedTuple() for k in Mycelium.parameter_keys(gc)),
               (mix = (reg = (A = NamedTuple(), b = [-0.5 0.5], logw = zeros(2)), gf = (A = [1.3;;], b = [0.2])),))
    pc, Fc, s = fit_em(gc, ps, NamedTuple(); schedule = plate_schedule(gc), iters = 1000, tol = 1e-11, mstep = collapsed_em_step)
    _, Fp, _ = fit_em(gc, ps, NamedTuple(); schedule = plate_schedule(gc), iters = 3000, tol = 1e-11, accelerate = true)
    @test all(diff(Fc) .<= 1e-9)
    @test Fc[end] ≈ Fp[end] atol = 1e-5
    G = free_energy_gradient(s, gc, pc, NamedTuple(); ad = AutoForwardDiff()).mix
    @test maximum(abs, G.reg.b) < 1e-3 && maximum(abs, G.gf.b) < 1e-3 && maximum(abs, G.reg.logw) < 1e-3
    @test pc.mix.gf.A == [1.3;;] && pc.mix.gf.b != [0.2]
end

@testset "fit_em with small switch noise: monotone, stationary, and quick" begin
    rng = Xoshiro(3); m, p0 = ce_model(rng; s = 0.02, freeze = ((:A,), (:c,)), K = (2, 2))
    truth = merge(p0, (sw1 = merge(p0.sw1, (b = 4 .* p0.sw1.b, logw = zeros(2))), sw2 = merge(p0.sw2, (b = 4 .* p0.sw2.b, logw = zeros(2)))))
    X = reduce(hcat, [ce_mean(truth, (rand(rng, 1:2), rand(rng, 1:2))) .+ cholesky(Symmetric(ce_cov(truth, m))).L * randn(rng, CE_D) for _ in 1:80])
    start = merge(truth, (sw1 = merge(truth.sw1, (b = truth.sw1.b .+ 0.3 .* randn(rng, 2, 2),)), sw2 = merge(truth.sw2, (b = truth.sw2.b .+ 0.3 .* randn(rng, 2, 2),))))
    gc = ce_graph(X, m); ps = ce_ps(gc, start); run(; kw...) = fit_em(gc, ps, NamedTuple(); schedule = plate_schedule(gc), tol = 1e-9, kw...)
    pc, Fc, s = run(; iters = 500, mstep = collapsed_em_step)
    _, Fp, _ = run(; iters = 200)
    @info "collapsed EM" steps = length(Fc) F = Fc[end] plain = Fp[[1, end]]
    @test all(diff(Fc) .<= 1e-8) && length(Fc) < 60
    @test Fc[end] < Fp[end] - 0.1                             # plain EM is not there after 200 steps
    G = free_energy_gradient(s, gc, pc, NamedTuple(); ad = AutoForwardDiff()).mix
    @test maximum(abs, G.sw1.b) < 1e-2 && maximum(abs, G.sw2.b) < 1e-2
    _, Fa, _ = run(; iters = 200, mstep = collapsed_em_step, accelerate = true)
    @test Fa[end] ≈ Fc[end] atol = 1e-6
end
