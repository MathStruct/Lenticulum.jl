# Weighted plates and stochastic EM (L20): a batch of B points in a plate of weight N/B estimates the
# free energy, the parameter gradient and the EM statistics of all N points without bias.
# Oracles: the same model with all N points (unweighted), averaged over every batch of size B, on random
# linear-Gaussian models with a learned factor that is read inside and outside the plate; the closed
# form of −log p; full-data EM's fixed point.
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, LuxCore, Random
using MyceliumLearning
using ADTypes, DifferentiationInterface, ForwardDiff, Zygote

pw_batches(N, B) = B == 0 ? [Int[]] : [[b; n] for n in B:N for b in pw_batches(n - 1, B - 1)]
pw_flat(x) = LenticulumCore._flatten(x)
pw_nlp(x, μ, Σ) = (dot(x - μ, Σ \ (x - μ)) + logdet(2π * Σ)) / 2

# z ~ N(0, I), x = W z + c + ε, a plate of the points `X[:, idx]`; with `outside`, one more point outside
# the plate that reads the same parameters.
function pw_graph(X, idx, dz, coupling, tie; weight = 1, outside = nothing)
    dx = size(X, 1)
    lik() = LinearConstraintFactor((x = dx, z = dz), dx; noise = 0.7)
    b = GraphBuilder()
    plate!(b, :obs, length(idx); weight) do p, i
        variable!(p, :z, dz); variable!(p, :x, dx)
        factor!(p, :prior, GaussianPrior(:z, zeros(dz), Matrix(1.0I, dz, dz)))
        # an untied parameter-free factor still gives a block row; `tie = false` for the data takes the other branch
        factor!(p, :lik, lik()); factor!(p, :data, DataFactor(:x, X[:, idx[i]]); tie)
        connect!(p, :prior, :z, :z; coupling); connect!(p, :lik, :z, :z; coupling)
        connect!(p, :lik, :x, :x; direction = Absorbing(), coupling); connect!(p, :data, :x, :x; direction = Emitting(), coupling)
    end
    if outside !== nothing
        variable!(b, :z0, dz); variable!(b, :x0, dx)
        factor!(b, :prior0, GaussianPrior(:z, zeros(dz), Matrix(1.0I, dz, dz)); params = :prior)
        factor!(b, :lik0, lik(); params = :lik); factor!(b, :data0, DataFactor(:x, outside))
        connect!(b, :prior0, :z, :z0; coupling); connect!(b, :lik0, :z, :z0; coupling)
        connect!(b, :lik0, :x, :x0; direction = Absorbing(), coupling); connect!(b, :data0, :x, :x0; direction = Emitting(), coupling)
    end
    return build(b)
end
pw_params(g, lik) = (ps = LuxCore.initialparameters(Xoshiro(0), g); merge(ps, (lik = merge(ps.lik, lik),)))
function pw_infer(g, ps)
    _, _, st, s = infer!(g, SequentialSchedule(all_tasks(g)), ps, LuxCore.initialstates(Xoshiro(0), g); maxsweeps = 20, tol = 1e-12)
    return s, st
end
pw_mean(xs) = sum(xs) / length(xs)

@testset "weighted plates: a batch estimates the dataset without bias (random)" begin
    for seed in 1:4
        rng = Xoshiro(seed)
        dx, dz, N, B = rand(rng, 2:3), rand(rng, 1:2), 5, rand(rng, 2:3)     # dx ≥ dz: proper messages, for the implicit adjoint
        X, x0 = randn(rng, dx, N), randn(rng, dx)
        W, c = randn(rng, dx, dz), randn(rng, dx)
        lik = (A = (x = Matrix(1.0I, dx, dx), z = -W), c = c)
        Σ = W * W' + 0.7I
        coupling = isodd(seed) ? DiagonalCoupling() : LenticulumCore.ExactCoupling()
        tie = seed <= 2
        g = pw_graph(X, 1:N, dz, coupling, tie; outside = x0)
        ps = pw_params(g, lik); s, st = pw_infer(g, ps)
        F = first(scalar_free_energy(s, g, ps, st))
        point(i) = pw_nlp(X[:, i], c, Σ)
        @test F ≈ sum(point, 1:N) + pw_nlp(x0, c, Σ) rtol = 1e-10
        ads = (AutoForwardDiff(), AutoZygote())
        grads(s, g, ps, st) = [
            [pw_flat(free_energy_gradient(s, g, ps, st; ad).lik) for ad in ads];
            coupling isa DiagonalCoupling ? [] :
                [pw_flat(free_energy_gradient(s, g, ps, st; ad = AutoForwardDiff(), schedule = SequentialSchedule(all_tasks(g)), nsweeps = 4).lik),
                 pw_flat(free_energy_gradient(s, g, ps, st; ad = AutoForwardDiff(), schedule = SequentialSchedule(all_tasks(g)), adjoint = :implicit).lik)]]
        G = first(grads(s, g, ps, st))
        Fs, Gs = Float64[], Vector{Any}[]
        for idx in pw_batches(N, B)
            gb = pw_graph(X, idx, dz, coupling, tie; weight = N // B, outside = x0)
            pb = pw_params(gb, lik); sb, stb = pw_infer(gb, pb)
            Fb = first(scalar_free_energy(sb, gb, pb, stb))
            @test Fb ≈ N / B * sum(point, idx) + pw_nlp(x0, c, Σ) rtol = 1e-10
            # a store without block rows takes the node-by-node path
            sv = MessageStore(collect(Any, sb.to_variable), collect(Any, sb.to_factor), sb.iteration, sb.pins)
            @test first(scalar_free_energy(sv, gb, pb, stb)) ≈ Fb rtol = 1e-12
            push!(Fs, Fb); push!(Gs, grads(sb, gb, pb, stb))
        end
        @test pw_mean(Fs) ≈ F rtol = 1e-10
        for j in eachindex(first(Gs))
            @test pw_mean([Gb[j] for Gb in Gs]) ≈ G rtol = 1e-8
        end
    end
end

@testset "weighted plates: Zygote through the free energy, Float32, and what is kept or refused" begin
    rng = Xoshiro(9)
    X = randn(rng, 2, 4); lik = (A = (x = Matrix(1.0I, 2, 2), z = -randn(rng, 2, 1)), c = randn(rng, 2))
    g1 = pw_graph(X, 1:2, 1, DiagonalCoupling(), true; outside = X[:, 3])
    g2 = pw_graph(X, 1:2, 1, DiagonalCoupling(), true; outside = X[:, 3], weight = 2)
    ps = pw_params(g1, lik); s, st = pw_infer(g1, ps)
    F(g, s) = q -> first(scalar_free_energy(s, g, merge(ps, (lik = merge(ps.lik, (c = q,)),)), st))
    s2, _ = pw_infer(g2, ps)
    for q in (s2, MessageStore(collect(Any, s2.to_variable), collect(Any, s2.to_factor), s2.iteration, s2.pins))
        @test only(Zygote.gradient(F(g2, q), lik.c)) ≈ ForwardDiff.gradient(F(g2, q), lik.c) rtol = 1e-10
    end
    # weight 1 is no weight: bitwise the plain plate, by either type of one
    for w in (1, 1.0, 1//1)
        gw = pw_graph(X, 1:2, 1, DiagonalCoupling(), true; outside = X[:, 3], weight = w)
        @test F(gw, s)(lik.c) === F(g1, s)(lik.c)
        @test Mycelium._node_weights(gw) === nothing
    end
    # messages and the nodes' own terms are not scaled
    @test all(i -> belief_distance(marginal(s, g1, i), marginal(s2, g2, i)) == 0, 1:nvariables(g1))
    E1, E2 = first(factor_free_energies(s, g1, ps, st)), first(factor_free_energies(s2, g2, ps, st))
    @test pw_flat(E1.parts[Symbol("lik[1]")].parts) == pw_flat(E2.parts[Symbol("lik[1]")].parts)
    @test only(plates(g2)).weight === 2//1 && occursin("plate :obs weighted by 2//1", sprint(show, g2)) && !occursin("weighted", sprint(show, g1))
    @test_throws ArgumentError bethe_free_energy(s2, g2, ps, st)
    @test bethe_free_energy(s, g1, ps, st) isa Tuple
    # a Float32 term stays Float32
    @test Mycelium._weigh(5//3, 1.5f0) isa Float32 && Mycelium._weigh(5//3, false) === false
    # bad weights, and latent variables the replicas share
    for w in (0, -1, Inf, NaN, 1e-30)
        @test_throws ArgumentError pw_graph(X, 1:2, 1, DiagonalCoupling(), true; weight = w)
    end
    # the value checked is the one stored: neither 1//0, nor a weight that silently becomes 1 (none)
    value = Mycelium._plate_weight_value
    for w in (1e30, 1e-30, 1.0 + eps(), 1.0f0 - eps(1.0f0) / 2, big(2)^70, 1 // big(2)^70)
        @test_throws ArgumentError value(w)
    end
    for w in (7.5, 60000 / 128, 0.1, 2.0f0 / 3, 1 / 3, Float64(π), 1e15, 1.0, 1, big(7) // 2, 60000 // 128)
        @test value(w) isa Rational{Int} && isapprox(value(w), w; rtol = w isa AbstractFloat ? 4eps(typeof(w)) : 0)
    end
    @test value(7.5) === 15 // 2 && value(60000 / 128) === 1875 // 4 && value(0.1) === 1 // 10
    function shared(weight)
        b = GraphBuilder(); variable!(b, :mu, 1)
        factor!(b, :pm, GaussianPrior(:mu, 0.0, 1.0)); connect!(b, :pm, :mu, :mu)
        plate!(b, :obs, 2; weight) do p, i
            variable!(p, :x, 1); factor!(p, :lik, LinearConstraintFactor((x = 1, mu = 1), 1; noise = 1.0))
            connect!(p, :lik, :x, :x); connect!(p, :lik, :mu, :mu)
        end
        return build(b)
    end
    @test shared(1) isa FactorGraph
    @test_throws ArgumentError shared(2)
    # a factor outside the plate on a replica's variable
    b = GraphBuilder()
    plate!((p, i) -> (variable!(p, :x, 1); factor!(p, :pr, GaussianPrior(:x, 0.0, 1.0)); connect!(p, :pr, :x, :x)), b, :obs, 2; weight = 3)
    factor!(b, :extra, GaussianPrior(:x, 0.0, 1.0)); connect!(b, :extra, :x, Symbol("x[1]"))
    @test_throws ArgumentError build(b)
end

# Factor analysis with one latent and learned diagonal noise, clustered: what `em_step` is exact for.
const PW_FA = GaussianFactor(1 => 5; noise = ones(5), learn_noise = :diagonal)
function pw_fa_graph(Y, idx; weight = 1)
    b = GraphBuilder()
    plate!(b, :pts, length(idx); weight) do p, i
        variable!(p, :x, 1); variable!(p, :y, 5)
        factor!(p, :dy, DataFactor(:y, Y[:, idx[i]])); connect!(p, :dy, :y, :y; direction = Emitting())
        factor!(p, :pr, GaussianPrior(:x, 0.0, 1.0)); connect!(p, :pr, :x, :x)
        factor!(p, :gf, PW_FA); connect!(p, :gf, :x, :x); connect!(p, :gf, :y, :y)
    end
    return cluster(build(b), :pts, :c, [:pr, :gf]; params = :mix)
end
pw_stats(s, g, ps; kw...) = moment_statistics(s, g, ps, NamedTuple(); kw...)[(:mix, :gf)][2]
function pw_estep(g, ps)
    s = MessageStore(g); sch = plate_schedule(g)
    for _ in 1:2; sweep!(s, g, sch, ps, NamedTuple()); end
    return s
end

@testset "stochastic EM on batches" begin
    rng = Xoshiro(31); N, B = 60, 20
    Y = [0.8, -0.4, 1.5, 1.0, 0.7] * randn(rng, 1, N) .+ [0.2, 0.0, -0.5, 1.0, 0.0] .+ [0.6, 0.5, 0.7, 0.4, 0.8] .* randn(rng, 5, N)
    p0 = merge(LuxCore.initialparameters(Xoshiro(3), PW_FA), (A = reshape([0.5, -0.2, 0.5, 0.5, 0.5], 5, 1),))
    ps0 = (dy = NamedTuple(), mix = (pr = NamedTuple(), gf = p0))
    full = pw_fa_graph(Y, 1:N)
    # splits of the data into batches: over one split the batches average to the whole dataset
    splits = [collect(Iterators.partition(randperm(rng, N), B)) for _ in 1:8]
    batches = [pw_fa_graph(Y, idx; weight = N // B) for split in splits for idx in split]
    @test all(g -> only(plates(g)).weight == 3, batches)           # `cluster` keeps the weight
    Sf = pw_stats(pw_estep(full, ps0), full, ps0)
    for batched in (true, false)
        Sb = [pw_stats(pw_estep(g, ps0), g, ps0; batched) for g in batches[1:3]]
        for f in (:n, :m, :S)
            @test pw_mean([getfield(S, f) for S in Sb]) ≈ getfield(Sf, f) rtol = 1e-10
        end
    end
    @test Sf.n ≈ [N] rtol = 1e-12
    # the mixing rule, by hand
    r = RunningStatistics(decay = 0.6)
    Ss = MomentStats[]
    for (t, g) in enumerate(batches[1:4])
        s = pw_estep(g, ps0); push!(Ss, pw_stats(s, g, ps0))
        em_step!(r, s, g, ps0, NamedTuple())
        t == 1 && @test em_step!(RunningStatistics(), s, g, ps0, NamedTuple()) == em_step(s, g, ps0, NamedTuple())
    end
    hand = foldl((a, t) -> a + t^-0.6 * (Ss[t].S - a), 2:4; init = Ss[1].S)
    @test r.t == 4
    @test r.statistics[(:mix, :gf)][2].S ≈ hand rtol = 1e-12
    # it goes to full EM's fixed point, with the error falling about as the rate t^-0.7; EM steps on
    # single batches do not
    ref, _, _ = fit_em(full, ps0, NamedTuple(); schedule = plate_schedule(full), iters = 3000, tol = 1e-13, accelerate = true)
    dist(p) = norm(pw_flat(p.mix.gf) - pw_flat(ref.mix.gf)) / norm(pw_flat(ref.mix.gf))
    # full EM's fixed point is one of the averaged update: at it, the batches of a split average to
    # statistics whose maximiser it is
    Sr = [pw_stats(pw_estep(g, ref), g, ref) for g in batches[1:3]]
    Sm = MomentStats(Sr[1].channels, Sr[1].dims, (pw_mean([getfield(S, f) for S in Sr]) for f in (:n, :m, :S))...)
    @test pw_flat(m_step(PW_FA, Sm, ref.mix.gf, ())) ≈ pw_flat(ref.mix.gf) rtol = 1e-5
    function run(step, epochs)
        local θ, d = ps0, Float64[]
        for e in 1:epochs, g in batches
            θ = step(pw_estep(g, θ), g, θ); push!(d, dist(θ))
        end
        return d
    end
    r = RunningStatistics()
    ds = run((s, g, ps) -> em_step!(r, s, g, ps, NamedTuple()), 60)
    alone = run((s, g, ps) -> em_step(s, g, ps, NamedTuple()), 4)
    @info "stochastic EM: distance to the fixed point" at_start = dist(ps0) after_96 = ds[96] at_end = ds[end] single_batches = extrema(alone[49:end])
    @test ds[end] < 0.02 && ds[end] < ds[96] / 3
    @test minimum(alone[49:end]) > 5 * maximum(ds[(end - 23):end])
    # refusals, which leave the average as it was
    @test_throws ArgumentError RunningStatistics(decay = 0.5)
    @test_throws ArgumentError RunningStatistics(decay = big(1) // 2 + big(1) // big(2)^60)      # 1/2 as a Float64
    before = r.statistics
    frozen = GraphBuilder(); variable!(frozen, :x, 1); factor!(frozen, :pr, GaussianPrior(:x, 0.0, 1.0)); connect!(frozen, :pr, :x, :x)
    gn = build(frozen)
    @test_throws ArgumentError em_step!(r, MessageStore(gn), gn, (pr = NamedTuple(),), NamedTuple())
    @test r.statistics === before && r.t == 60 * length(batches)
    # the free energy of a weighted batch is the scaled one
    w1, w3 = pw_fa_graph(Y, 1:B), pw_fa_graph(Y, 1:B; weight = 3)
    F1, F3 = (first(scalar_free_energy(pw_estep(g, ps0), g, ps0, NamedTuple())) for g in (w1, w3))
    @test F3 ≈ 3F1 rtol = 1e-10
end
