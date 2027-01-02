# Q60: branches of `blocks.jl` that no other test of this package reaches.
using Random

@testset "Trivial blocks measure as their columns (Q60)" begin
    for n in (1, 4)
        t = TrivialBlock(n)
        pairs = collect(zip(replicas(t), replicas(t)))
        @test Mycelium.block_distance(t, t) == maximum(p -> belief_distance(p...), pairs)
        @test Mycelium.block_relative_residual(t, t, 1e-3, 1e-2) ==
              maximum(p -> relative_residual(p..., 1e-3, 1e-2), pairs)
    end
    # Known limit: trivial blocks of different lengths are at distance 0, where other blocks give Inf.
    @test_broken Mycelium.block_distance(TrivialBlock(1), TrivialBlock(4)) == Inf
end

# The device paths, each against the host computation on the same numbers.
if get(ENV, "LENTICULUM_DEVICE_TESTS", "false") == "true"
    using JLArrays
    DeviceArray = isdefined(Main, :LENTICULUM_DEVICE_ARRAY) ? Main.LENTICULUM_DEVICE_ARRAY : JLArray  # CuArray under gpu/runtests.jl (Q8)

    function random_blocks(rng, T, d, K, n)
        spd() = (B = randn(rng, T, d, d); B * B' + T(0.5) * one(B))
        normalised(A) = A .- log.(sum(exp.(A); dims = 1))
        logw() = normalised(randn(rng, T, K, n))
        η3() = randn(rng, T, d, K, n)
        flags = rand(rng, Bool, n)
        return (point = PointBlock(randn(rng, T, d, n)),
                shared = GaussianBlock(randn(rng, T, d, n), spd(), flags),
                per = GaussianBlock(randn(rng, T, d, n), [spd() for _ in 1:n], flags),
                cat = CategoricalBlock(logw(), [Symbol(:s, k) for k in 1:K]),
                mix = MixtureBlock(η3(), spd(), logw(), false),
                cmix = ComponentMixtureBlock(η3(), [spd() for _ in 1:K], logw(), rand(rng, Bool, K)),
                vec = VectorBlock(Any[LenticulumCore.DiracBelief(randn(rng, T, d)) for _ in 1:n]))
    end
    host(x::AbstractArray) = eltype(x) <: AbstractArray ? map(host, x) : Array(x)
    payload(b::PointBlock) = (b.X,)
    payload(b::GaussianBlock) = (b.η, b.Λ)
    payload(b::CategoricalBlock) = (b.logp,)
    payload(b::MixtureBlock) = (b.η, b.Λ, b.logw)
    payload(b::ComponentMixtureBlock) = (b.η, b.Λs, b.logw)
    payload(b::VectorBlock) = ([x.value for x in b.beliefs],)
    scalar(x::AbstractArray) = eltype(x) <: AbstractArray ? scalar(first(x)) : eltype(x)
    ondevice(x) = x isa AbstractArray && eltype(x) <: AbstractArray ? all(ondevice, x) : x isa DeviceArray
    to_device(b) = Mycelium.Adapt.adapt(DeviceArray, b)

    @testset "Blocks adapted to a device keep their columns (Q60)" begin
        JLArrays.allowscalar(false)
        for seed in 1:3
            rng = MersenneTwister(6200 + seed)
            blocks = random_blocks(rng, Float32, 3, 2, 4)
            for b in values(blocks)
                db = to_device(b)
                @test typeof(db).name === typeof(b).name
                @test nreplicas(db) == nreplicas(b)
                @test all(ondevice, payload(db))
                @test map(scalar, payload(db)) == map(scalar, payload(b))
                @test map(host, payload(db)) == map(host, payload(b))
            end
            @test to_device(blocks.cat).labels == blocks.cat.labels
            @test to_device(blocks.shared).improper == blocks.shared.improper
            @test to_device(blocks.cmix).improper == blocks.cmix.improper

            # the storage of a store: one row as a block, one edge on its own
            msgs = Mycelium.EdgeMessages(5, [[1, 2, 3, 4]])
            Mycelium._set_block!(msgs, 1, blocks.shared, 7)
            msgs[5] = Message(LenticulumCore.DiracBelief(randn(rng, Float32, 3)), 2)
            dm = to_device(msgs)
            @test dm.blocks[1].belief.η isa DeviceArray
            @test dm.beliefs[5].value isa DeviceArray
            @test Array(dm.blocks[1].belief.η) == blocks.shared.η
            @test Array(dm.beliefs[5].value) == msgs[5].belief.value
            for e in 1:4       # the columns of the adapted store, read as messages
                @test Array(dm[e].belief.η) == msgs[e].belief.η
                @test Array(dm[e].belief.Λ) == msgs[e].belief.Λ
                @test dm[e].belief.improper == msgs[e].belief.improper
            end
            @test [Mycelium._iteration(dm, e) for e in 1:5] == [7, 7, 7, 7, 2]
        end
    end

    @testset "Residuals of device blocks equal the host's (Q60)" begin
        JLArrays.allowscalar(false)
        with = Base.ScopedValues.with
        for seed in 1:4
            rng = MersenneTwister(6300 + seed)
            a, b = random_blocks(rng, Float64, 3, 3, 5), random_blocks(rng, Float64, 3, 3, 5)
            for name in (:point, :shared, :per, :cat, :mix, :cmix)
                @test Mycelium.block_distance(to_device(a[name]), to_device(b[name])) ≈
                      Mycelium.block_distance(a[name], b[name])
            end
            for name in (:point, :shared)
                x, y = a[name], b[name]
                dx, dy = to_device(x), to_device(y)
                exact = Mycelium.block_distance(x, y)
                # deferred: nothing now, the value when gathered
                d = Mycelium._DeviceResiduals(2)
                @test Mycelium._deferred_distance!(d, dx, dy) == 0
                @test Mycelium._gather(d) ≈ exact
                # no room left in the buffer: the value now
                full = Mycelium._DeviceResiduals(0)
                @test Mycelium._deferred_distance!(full, dx, dy) ≈ exact
                @test Mycelium._gather(full) == 0
                # a relative tolerance is not deferred
                t = (1e-3, 1e-2)
                d = Mycelium._DeviceResiduals(2)
                @test with(() -> Mycelium._deferred_distance!(d, dx, dy), Mycelium._RELATIVE_TOL => t) ≈
                      Mycelium.block_relative_residual(x, y, t...)
                @test d.used == 0
            end
            # one buffer holds several blocks, and another element type does not go into it
            small = random_blocks(rng, Float32, 3, 3, 5), random_blocks(rng, Float32, 3, 3, 5)
            d = Mycelium._DeviceResiduals(3)
            for name in (:point, :shared)
                @test Mycelium._deferred_distance!(d, to_device(small[1][name]), to_device(small[2][name])) == 0
            end
            @test Mycelium._gather(d) ≈
                  maximum(name -> Mycelium.block_distance(small[1][name], small[2][name]), (:point, :shared)) rtol = 1e-6
            used = d.used
            @test Mycelium._deferred_distance!(d, to_device(a.shared), to_device(b.shared)) ≈
                  Mycelium.block_distance(a.shared, b.shared)
            @test d.used == used
            # an unchanged block is no residual
            dp = to_device(a.point)
            @test Mycelium._deferred_distance!(d, dp, dp) == 0 && d.used == used
        end
    end
end
