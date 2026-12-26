# Q26: how often a plate sweep reads from a device. Every read ends in the `copyto!` below (reductions to a number included).
# The number is fixed here: it must not grow with the replicas, and not above what it was when this was written.
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random, Adapt, JLArrays

const DT_READS = Ref(0)
function Base.copyto!(dest::Array{T}, i::Integer, src::JLArrays.DenseJLArray{T}, j::Integer, n::Integer) where {T<:Union{Float64,Bool}}
    n > 0 && (DT_READS[] += 1)
    return invoke(copyto!, Tuple{Array{T},Integer,JLArrays.DenseJLArray{T},Integer,Integer} where {T}, dest, i, src, j, n)
end

# `n` Kalman smoothing problems of `T` steps in `d` dimensions, as one batch
function dt_batch(Y)
    d, T, n = size(Y); E = Matrix(1.0I, d, d); A = [0.9 0.2 0; -0.1 0.8 0.1; 0 0.1 0.7][1:d, 1:d]
    gs = map(1:n) do i
        b = GraphBuilder()
        foreach(t -> (variable!(b, Symbol(:x, t), d); variable!(b, Symbol(:y, t), d)), 1:T)
        factor!(b, :prior, GaussianPrior(:x, zeros(d), E)); connect!(b, :prior, :x, :x1)
        for t in 1:T
            if t > 1
                k = Symbol(:dyn, t); factor!(b, k, LinearConstraintFactor((x = d, z = d), d; noise = 0.1); params = :dyn)
                connect!(b, k, :x, Symbol(:x, t - 1)); connect!(b, k, :z, Symbol(:x, t))
            end
            k = Symbol(:lik, t); factor!(b, k, LinearConstraintFactor((x = d, y = d), d; noise = 0.5); params = :lik)
            connect!(b, k, :x, Symbol(:x, t)); connect!(b, k, :y, Symbol(:y, t))
            k = Symbol(:data, t); factor!(b, k, DataFactor(:y, Y[:, t, i])); connect!(b, k, :y, Symbol(:y, t); direction = Emitting())
        end
        build(b)
    end
    ps = NamedTuple{Mycelium.parameter_keys(gs[1])}(map(k -> k === :dyn ? (A = (x = A, z = -E), c = zeros(d)) :
                                                   k === :lik ? (A = (x = E, y = -E), c = zeros(d)) : NamedTuple(), Mycelium.parameter_keys(gs[1])))
    g = graph_batch(gs)
    return g, ps, plate_schedule(g, tree_schedule(gs[1]))
end

@testset "reads per sweep" begin
    reads = map((3, 12)) do n
        g, ps, sch = dt_batch(randn(Xoshiro(1), 3, 4, n)); gd, pd = adapt(JLArray, g), adapt(JLArray, ps); sd = MessageStore(gd)
        foreach(_ -> sweep!(sd, gd, sch, pd, NamedTuple()), 1:2)
        DT_READS[] = 0; sweep!(sd, gd, sch, pd, NamedTuple()); DT_READS[]
    end
    @test reads[1] == reads[2]
    @test 0 < reads[1] <= 125                                 # 365 before Q26; 34 groups, three reads per 3 × 3 factorisation
end

@testset "the same messages and residuals as on the host" begin
    for seed in 1:3
        g, ps, sch = dt_batch(randn(Xoshiro(seed), 3, 3, 4)); gd, pd = adapt(JLArray, g), adapt(JLArray, ps)
        s, sd = MessageStore(g), MessageStore(gd)
        for k in 1:4
            r, _ = sweep!(s, g, sch, ps, NamedTuple()); rd, _ = sweep!(sd, gd, sch, pd, NamedTuple())
            @test rd isa Float64 && (isinf(r) ? isinf(rd) : isapprox(r, rd; atol = 1e-12))
            k == 1 && foreach(t -> foreach(x -> (x .*= 1.5), values(t.A)), (ps.dyn, pd.dyn))      # so the second sweep has something to report
        end
        for v in g.variables
            a, b = Mycelium.marginal(s, g, v.id), Mycelium.marginal(sd, gd, v.id)
            a isa GaussianBelief && @test (a.improper == b.improper && a.η ≈ Array(b.η) && a.Λ ≈ Array(b.Λ))
        end
    end
end

@testset "deferred residuals" begin
    D = Mycelium._DeviceResiduals; x, y = JLArray([1.0, -5, 2]), JLArray([1.0, -2, 3]); a = [1.0, -5, 2]
    d = D(2)
    @test Mycelium._gather(d) == 0.0
    @test Mycelium._defer!(d, x, y) == 0.0 && Mycelium._gather(d) == 3.0
    @test Mycelium._defer!(d, JLArray(reshape(collect(1.0:6), 2, 3))) == 0.0 && Mycelium._gather(d) == 6.0
    @test Mycelium._defer!(d, JLArray(Float32[1]), JLArray(Float32[3])) == 2      # another element type: read now
    foreach(_ -> Mycelium._defer!(d, x, y), 1:2)
    @test d.used == d.capacity == 4 && Mycelium._defer!(d, x, y) == 3.0             # full: read now
    @test isnan((e = D(1); Mycelium._defer!(e, JLArray([1.0, NaN]), JLArray([1.0, 1.0])); Mycelium._gather(e)))
    G(X, L = [2.0;;]) = Mycelium.GaussianBlock(JLArray(X), JLArray(L), fill(false, size(X, 2)))
    e = D(4)
    @test Mycelium._deferred_distance!(e, G([1.0 2]), G([1.0 2.5], [3.0;;])) == 0.0 && Mycelium._gather(e) == 1.0
    @test Mycelium._deferred_distance!(e, G([1.0 2]), G([1.0 2 3])) == Inf
    @test Mycelium._deferred_distance!(D(4), Mycelium.PointBlock(a[:, :]), Mycelium.PointBlock(a[:, :] .+ 1)) ≈ sqrt(3)      # host blocks are not deferred
    p = D(4); Mycelium._deferred_distance!(p, Mycelium.PointBlock(JLArray(a[:, :])), Mycelium.PointBlock(JLArray(a[:, :] .+ 1)))
    @test Mycelium._gather(p) ≈ sqrt(3)
end

# I35: a flooding sweep of a ring of untied relations, outside any plate
function dt_ring(n)
    rng, b, ps = Xoshiro(3), GraphBuilder(), Pair{Symbol,Any}[]
    spd() = (M = randn(rng, 2, 2); Matrix(Symmetric(M * M' + I)))
    for i in 1:n
        variable!(b, Symbol(:x, i), 2)
        factor!(b, Symbol(:p, i), GaussianPrior(:x, randn(rng, 2), spd())); connect!(b, Symbol(:p, i), :x, Symbol(:x, i)); push!(ps, Symbol(:p, i) => NamedTuple())
    end
    for i in 1:n
        f = Symbol(:f, i)
        factor!(b, f, GaussianFactor(2 => 2; noise = spd(), channels = (:a, :b))); push!(ps, f => (A = randn(rng, 2, 2) ./ 3, b = randn(rng, 2)))
        connect!(b, f, :a, Symbol(:x, i)); connect!(b, f, :b, Symbol(:x, mod1(i + 1, n)))
    end
    g = build(b)
    return adapt(JLArray, g), adapt(JLArray, NamedTuple{Mycelium.parameter_keys(g)}(NamedTuple(ps)))
end
@testset "a grouped sweep reads a fixed number of times" begin
    reads = map((10, 40)) do n
        g, ps = dt_ring(n); s = MessageStore(g); sch = grouped_schedule(g, flooding_schedule(g))
        foreach(_ -> sweep!(s, g, sch, ps, NamedTuple()), 1:3)
        DT_READS[] = 0; sweep!(s, g, sch, ps, NamedTuple()); grouped = DT_READS[]
        DT_READS[] = 0; sweep!(s, g, flooding_schedule(g), ps, NamedTuple())
        (grouped, DT_READS[])
    end
    @test reads[1][1] == reads[2][1] <= 8
    @test reads[2][2] > 40                                    # one message at a time: several reads each
end
