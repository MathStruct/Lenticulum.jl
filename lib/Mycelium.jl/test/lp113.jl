using Test, Mycelium, LenticulumCore, LinearAlgebra, ForwardDiff, Zygote
using JLArrays: JLArrays, JLArray
using Mycelium: CategoricalBlock, GaussianBlock, MixtureBlock, PointBlock, combine_blocks, ep_block, replica

@testset "LP-113 ML-H1" begin
    function blocks(T, U, scale)
        info = T[1 2; 2 3]
        η = reshape(hcat(info, info .+ one(T)), 2, 2, 2) .* scale
        mixture = MixtureBlock(η, Matrix{T}(I, 2, 2), fill(log(T(0.5)), 2, 2), false)
        cavity = GaussianBlock(U[0.5 1; 1 1.5], Matrix{U}(I, 2, 2) .* U(0.5), falses(2))
        return mixture, cavity
    end
    columns(m, c) = [Mycelium.ep_message(replica(m, i), replica(c, i)) for i in 1:2]
    for (T, U) in ((Float32, Float32), (BigFloat, BigFloat), (Float32, BigFloat))
        m, c = blocks(T, U, one(T))
        site = ep_block(m, c)
        ref = columns(m, c)
        @test eltype(site.η) === promote_type(T, U)
        @test all(L -> eltype(L) === promote_type(T, U), site.Λ)
        for i in 1:2
            @test site.η[:, i] ≈ ref[i].η
            @test site.Λ[i] ≈ ref[i].Λ
        end
    end
    batched(x) = begin
        r = ep_block(blocks(Float64, Float64, x)...)
        vcat(vec(r.η), vec.(r.Λ)...)
    end
    unbatched(x) = begin
        r = columns(blocks(Float64, Float64, x)...)
        vcat((b.η for b in r)..., (vec(b.Λ) for b in r)...)
    end
    @test ForwardDiff.jacobian(x -> batched(only(x)), [1.0]) ≈
          ForwardDiff.jacobian(x -> unbatched(only(x)), [1.0])

    JLArrays.allowscalar(false)
    m, c = blocks(Float32, Float32, 1f0)
    site = ep_block(MixtureBlock(JLArray(m.η), JLArray(m.Λ), JLArray(m.logw), false),
                    GaussianBlock(JLArray(c.η), JLArray(c.Λ), c.improper))
    host = ep_block(m, c)
    @test site.η isa JLArray{Float32}
    @test Array(site.η) ≈ host.η
    @test all(L -> L isa JLArray{Float32}, site.Λ)
    @test all(Array(site.Λ[i]) ≈ host.Λ[i] for i in 1:2)
end

@testset "LP-113 ML-H2" begin
    b = GraphBuilder()
    plate!(b, :rep, 2) do p, i
        variable!(p, :x)
        variable!(p, :y)
        factor!(p, :px, PriorFactor(:x, LenticulumCore.Gaussian(i, 2), _ -> 0.0); tie = true)
        factor!(p, :py, PriorFactor(:y, LenticulumCore.Gaussian(3, 1), _ -> 0.0))
        factor!(p, :relay, RelayFactor(:x, :y))
        connect!(p, :px, :x, :x; direction = Emitting())
        connect!(p, :py, :y, :y; direction = Emitting())
        connect!(p, :relay, :x, :x)
        connect!(p, :relay, :y, :y; detach = true)
    end
    g = build(b)
    s = MessageStore(g)
    for _ in 1:3
        sweep!(s, g, SequentialSchedule(all_tasks(g)), (;), (;))
    end
    function variable_terms(ϵ)
        perturbed = MessageStore(g)
        for ei in eachindex(g.edges)
            m = s.to_variable[ei]
            m === nothing && continue
            belief = m.belief
            Λ = belief.Λ .+ ϵ * (1 + ei) / 7
            perturbed.to_variable[ei] = Mycelium.Message(GaussianBelief(belief.η .+ zero(ϵ), Λ), m.iteration)
        end
        block, done = Mycelium._variable_terms_rows(perturbed, g)
        terms = [Mycelium._variable_term(perturbed, g, v.id) for v in g.variables]
        return block + sum(terms[.!done]), sum(terms)
    end
    @test variable_terms(0.0)[1] ≈ variable_terms(0.0)[2]
    @test ForwardDiff.derivative(ϵ -> first(variable_terms(ϵ)), 0.0) ≈
          ForwardDiff.derivative(ϵ -> last(variable_terms(ϵ)), 0.0)
    @test ForwardDiff.derivative(ϵ -> last(variable_terms(ϵ)), 0.0) ≈ -10 / 7

    JLArrays.allowscalar(false)
    let
        logp = log.(Float32[0.2 1; 0.8 0])
        host = Mycelium._block_entropies(CategoricalBlock(logp))
        dev = Mycelium._block_entropies(CategoricalBlock(JLArray(logp)))
        @test dev isa JLArray{Float32}
        @test Array(dev) ≈ host
        @test iszero(host[2])
    end
end

@testset "LP-113 ML-H6" begin
    function graph(direction)
        b = GraphBuilder()
        variable!(b, :x, 1)
        factor!(b, :p, PriorFactor(:x, LenticulumCore.Gaussian(0.0, 1.0), _ -> 0.0))
        factor!(b, :q, PriorFactor(:x, LenticulumCore.Gaussian(2.0, 4.0), _ -> 0.0))
        connect!(b, :p, :x, :x; direction)
        connect!(b, :q, :x, :x)
        return build(b)
    end
    g = graph(Bidirectional())
    s = MessageStore(g)
    sweep!(s, g, SequentialSchedule(all_tasks(g)), (;), (;))
    @test s.to_variable[1] !== nothing && s.to_factor[1] !== nothing
    for direction in (Absorbing(), Emitting())
        edited = graph(direction)
        t = transfer(s, g, edited)
        fresh = MessageStore(edited)
        @test t.to_variable[1] === (direction isa Emitting ? s.to_variable[1] : fresh.to_variable[1])
        @test t.to_factor[1] === (direction isa Absorbing ? s.to_factor[1] : fresh.to_factor[1])
    end
end

@testset "LP-113 ML-H7" begin
    categorical = LenticulumCore.CategoricalBelief(Float32[0.25, 0.75])
    for y in (identity, x -> [x])
        clamp = LenticulumCore.DiracBelief(y(ForwardDiff.Dual(1f0, 0.5f0)))
        @test combine(clamp, categorical) === clamp
        @test combine(categorical, clamp) === clamp
    end
    first_block = PointBlock([0.1 + 0.2 NaN])
    @test_throws ArgumentError combine(replica(first_block, 2), replica(first_block, 2))
    @test_throws ArgumentError combine_blocks(first_block, first_block)
    rounded = PointBlock([0.3 1.0])
    @test combine_blocks(PointBlock([0.1 + 0.2 1.0]), rounded).X == [0.1 + 0.2 1.0]
    @test_throws ArgumentError combine_blocks(PointBlock([0.3 2.0]), rounded)
    JLArrays.allowscalar(false)
    let
        dev = PointBlock(JLArray(first_block.X))
        @test_throws ArgumentError combine_blocks(dev, dev)
        same = PointBlock(JLArray(rounded.X))
        @test combine_blocks(same, same) === same
    end
end

struct LP113Energy <: AbstractLenticulumFactor end
LenticulumCore.channels(::LP113Energy) = (LenticulumCore.Channel(:x, nothing),)
LenticulumCore.islearnable(::LP113Energy) = true
Mycelium.local_free_energy(::LP113Energy, msgs, ps, st) = (abs2(ps.weight), st)

@testset "LP-113 ML-H8" begin
    b = GraphBuilder()
    plate!(b, :obs, 2) do p, i
        variable!(p, :x)
        factor!(p, :data, DataFactor(:x, Float64(i)))
        connect!(p, :data, :x, :x; direction = Emitting())
    end
    variable!(b, :z)
    factor!(b, :outer, LP113Energy())
    connect!(b, :outer, :x, :z; direction = Absorbing())
    factor!(b, :zdata, DataFactor(:z, 1.0))
    connect!(b, :zdata, :z, :z; direction = Emitting())
    g = build(b)
    s = MessageStore(g)
    ps = (outer = (weight = 2.0,),)
    initial = (outer = (;), zdata = (;))
    _, full = propagate!(s, g, plate_schedule(g), ps, initial; maxsweeps = 3)
    @test !isempty(Mycelium._energy_rows(s, g))
    @test haskey(full, :outer)
    loss(p, st) = first(LenticulumCore.scalar_free_energy(s, g, p, st))
    f, state = LenticulumCore.scalar_free_energy(s, g, ps, (;))
    @test state.outer === (;)
    @test f ≈ loss(ps, full)
    expected = only(Zygote.gradient(p -> loss(p, full), ps))
    @test expected.outer.weight ≈ 4.0
    @test only(Zygote.gradient(p -> loss(p, (;)), ps)).outer.weight ≈ expected.outer.weight
end

struct LP113Cluster <: AbstractLenticulumFactor end
LenticulumCore.channels(::LP113Cluster) = (LenticulumCore.Channel(:z, 1), LenticulumCore.Channel(:x, 1),
                                           LenticulumCore.Channel(:k, 3))
Mycelium.cluster_switch(::LP113Cluster) = :k
Mycelium.cluster_form(::LP113Cluster, p) = Mycelium.ClusterForm(p.A, p.C, p.Q, p.logw, :k)

@testset "LP-113 ML-H9" begin
    c = Mycelium.as_cluster(LP113Cluster())
    cs = fill(c, 3)
    params(T) = (A = (z = fill(one(T), 1, 1), x = reshape(T[0.2, -0.5, 0.7], 1, 1, 3)),
                 C = T[0.3 -0.7 1.2], Q = reshape(T[0.8, 1.4, 2.1], 1, 1, 3),
                 logw = T[-0.4, -0.2, -1.1])
    inputs(T, outlier) = (z = PointBlock(T[outlier 0.3 -0.2]), x = PointBlock(T[0.1 0.4 0.2]))
    function messages(blocks, p)
        @test Mycelium._cluster_batchable(cs, blocks, :k, p)
        return first(factor_messages(cs, :k, nothing, blocks, fill(nothing, 3), p, (;)))
    end
    for (T, tol) in ((Float64, 1e-10), (Float32, 2f-5))
        p = (factor = params(T),)
        for outlier in (1, 1e4, 1e8)
            blocks = inputs(T, outlier)
            batch = messages(blocks, p)
            @test eltype(batch.logp) === T
            for i in eachindex(cs)
                m = (z = replica(blocks.z, i), x = replica(blocks.x, i))
                ref = first(factor_message(c, :k, nothing, m, nothing, p, (;)))
                @test all(isapprox.(replica(batch, i).logp, ref.logp; rtol = tol, atol = tol))
            end
        end
    end
    JLArrays.allowscalar(false)
    let
        p = (factor = params(Float32),)
        points = inputs(Float32, 1e4)
        blocks = map(b -> PointBlock(JLArray(b.X)), points)
        batch = messages(blocks, p)
        @test batch.logp isa JLArray{Float32}
        @test Array(batch.logp) ≈ messages(points, p).logp
        _, _, device_points, _ = Mycelium._batch_joint(cs, blocks, p, :k)
        @test all(P -> P isa JLArray{Float32}, values(device_points))
    end
end

# The review of Q30a (a fresh Sonnet context) checked what the testset above does not: Gaussian (not
# point) inputs, which enter only through `_batch_eta!`, and the batched free energy and its parameter
# gradient, which go through the stacked constants. Kept as their regression test.
struct LP113ReviewCluster <: AbstractLenticulumFactor end
LenticulumCore.channels(::LP113ReviewCluster) =
    (LenticulumCore.Channel(:x, 1), LenticulumCore.Channel(:y, 1), LenticulumCore.Channel(:k, 3))
Mycelium.cluster_switch(::LP113ReviewCluster) = :k
Mycelium.cluster_form(::LP113ReviewCluster, p) = Mycelium.ClusterForm(p.A, p.C, p.Q, p.logw, :k)

@testset "LP-113 ML-H9: batched free energy and gradient" begin
    c = Mycelium.as_cluster(LP113ReviewCluster()); cs = fill(c, 3)
    for xpoint in (true, false), vary in (true, false)
        X = [1e4 0.3 -0.2]                                   # replica 1 an outlier
        xb = xpoint ? Mycelium.PointBlock(X) : Mycelium.GaussianBlock(2 .* X, fill(1.5, 1, 1), falses(3))
        yb = Mycelium.GaussianBlock([0.5 -1 2.0], fill(2.0, 1, 1), falses(3))
        mk(θ) = (factor = (A = (x = reshape([0.2, -0.5, 0.7], 1, 1, 3),
                                y = vary ? reshape([1.0, 0.6, θ[1]], 1, 1, 3) : fill(θ[1], 1, 1)),
                           C = [0.3 -0.7 θ[2]], Q = vary ? reshape([0.8, 1.4, 2.1], 1, 1, 3) : fill(0.8, 1, 1),
                           logw = [-0.4, -0.2, -1.1]),)
        θ = [-0.8, 1.2]
        blocks = (x = xb, y = yb)
        @test Mycelium._cluster_batchable(cs, blocks, :k, mk(θ))
        for tgt in (:k, :y)
            bm = first(factor_messages(cs, tgt, nothing, blocks, fill(nothing, 3), mk(θ), (;)))
            for i in 1:3
                ref = first(factor_message(c, tgt, nothing,
                    (x = Mycelium.replica(xb, i), y = Mycelium.replica(yb, i)), nothing, mk(θ), (;)))
                r = Mycelium.replica(bm, i)
                tgt === :k ? (@test r.logp ≈ ref.logp rtol = 1e-9 atol = 1e-9) :
                    (@test all(z -> isapprox(belief_logdensity(r, [z]), belief_logdensity(ref, [z]); rtol = 1e-8),
                               (-1.0, 0.3, 2.0)))
            end
        end
        B = Mycelium.factor_beliefs(cs, blocks, mk(θ), (;))
        Bi = [Mycelium.factor_belief(c, (x = Mycelium.replica(xb, i), y = Mycelium.replica(yb, i)), mk(θ), (;)) for i in 1:3]
        fb(θ) = sum(e -> sum(values(e.parts)), first(Mycelium.belief_free_energies(cs, B, mk(θ), (;))))
        fr(θ) = sum(i -> sum(values(first(Mycelium.belief_free_energy(c, Bi[i], mk(θ), (;))).parts)), 1:3)
        @test fb(θ) ≈ fr(θ) rtol = 1e-10
        gr = ForwardDiff.gradient(fr, θ)
        @test ForwardDiff.gradient(fb, θ) ≈ gr
        @test Zygote.gradient(fb, θ)[1] ≈ gr
    end
end
