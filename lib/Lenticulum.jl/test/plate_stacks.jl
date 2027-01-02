# I33: plates on a device whose messages have a precision for each replica. The blocks hold them as one array, and the
# marginals agree with a dense joint solve of each replica, assembled here from the numbers of the model. On JLArrays;
# `gpu/runtests.jl` runs the same on CuArrays.
module PlateStackTests
using Test, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, Random, Adapt, JLArrays
using ADTypes: AutoForwardDiff, AutoZygote
import ForwardDiff, Zygote, DifferentiationInterface
using Mycelium: MatrixStack, GaussianBlock, replica_name
const LC = LenticulumCore
const DeviceArray = isdefined(Main, :LENTICULUM_DEVICE_ARRAY) ? Main.LENTICULUM_DEVICE_ARRAY : JLArray

spd(rng, T, n) = (M = randn(rng, T, n, n); Matrix(Symmetric(M * M' + T(0.5) * I)))

# n chains of three states of dimension d, seen through m equations each, with a prior of its own for each chain; the last state has a
# second prior, shared by all (`shared`), so that a message with one precision meets messages with n.
function instance(rng, T, d, m, n; data = :each, shared = false)
    x = (; μ = [randn(rng, T, d) for _ in 1:n], Σ = [spd(rng, T, d) for _ in 1:n], Ax = T(0.6) .* randn(rng, T, d, d), Az = Matrix{T}(-I, d, d) .+ T(0.1) .* randn(rng, T, d, d),
         c = randn(rng, T, d), Q = spd(rng, T, d), C = randn(rng, T, m, d), e = randn(rng, T, m), R = spd(rng, T, m), Y = randn(rng, T, m, 3, n),
         μ3 = randn(rng, T, d), Σ3 = spd(rng, T, d), shared)
    b = GraphBuilder()
    plate!(b, :chains, n) do p, i
        for t in 1:3
            variable!(p, Symbol(:x, t), d); variable!(p, Symbol(:y, t), m)
            factor!(p, Symbol(:obs, t), LinearConstraintFactor((x = d, y = m), m; noise = x.R); params = :obs)
            connect!(p, Symbol(:obs, t), :x, Symbol(:x, t)); connect!(p, Symbol(:obs, t), :y, Symbol(:y, t); direction = Absorbing())
            factor!(p, Symbol(:data, t), DataFactor(:y, x.Y[:, t, i])); connect!(p, Symbol(:data, t), :y, Symbol(:y, t); direction = Emitting())
        end
        factor!(p, :prior, GaussianPrior(:x, x.μ[i], x.Σ[i])); connect!(p, :prior, :x, :x1)
        for t in 1:2
            factor!(p, Symbol(:step, t), LinearConstraintFactor((x = d, z = d), d; noise = x.Q); params = :step)
            connect!(p, Symbol(:step, t), :x, Symbol(:x, t)); connect!(p, Symbol(:step, t), :z, Symbol(:x, t + 1))
        end
        shared && (factor!(p, :last, GaussianPrior(:x, x.μ3, x.Σ3)); connect!(p, :last, :x, :x3))
    end
    g = build(b)
    known = Dict(:obs => (A = (x = x.C, y = Matrix{T}(-I, m, m)), c = x.e), :step => (A = (x = x.Ax, z = x.Az), c = x.c))
    ks = Mycelium.parameter_keys(g)
    return x, g, NamedTuple{ks}(map(k -> get(known, k, (;)), ks))
end

# The posterior means and covariances of the three states of chain i, from the joint precision.
function dense(x, i)
    d, m = length(x.c), length(x.e)
    J, h = zeros(3d, 3d), zeros(3d)
    add!(H, r, Q) = (J .+= H' * (Q \ H); h .+= H' * (Q \ r))
    at(t) = Matrix{Float64}(I, 3d, 3d)[(t - 1) * d .+ (1:d), :]
    add!(at(1), Float64.(x.μ[i]), Float64.(x.Σ[i]))
    foreach(t -> add!(x.C * at(t), Float64.(x.e .+ x.Y[:, t, i]), Float64.(x.R)), 1:3)
    foreach(t -> add!(x.Ax * at(t) .+ x.Az * at(t + 1), Float64.(x.c), Float64.(x.Q)), 1:2)
    x.shared && add!(at(3), Float64.(x.μ3), Float64.(x.Σ3))
    S = inv(Symmetric(J)); μ = S * h
    return [(μ[(t - 1) * d .+ (1:d)], S[(t - 1) * d .+ (1:d), (t - 1) * d .+ (1:d)]) for t in 1:3]
end

blocks(s) = [Mycelium._row_block(getfield(s, dir), r) for dir in (:to_variable, :to_factor) for r in eachindex(getfield(s, dir).rows)]
numbers(b::GaussianBlock) = (Array(b.η), b.Λ isa AbstractMatrix ? Array(b.Λ) : stack(map(Array, collect(b.Λ))))
numbers(b::Mycelium.PointBlock) = (Array(b.X),)
numbers(b) = (string(nameof(typeof(b))),)                       # a block without numbers has to be one on both sides
same(x::String, y::String; kw...) = x == y
same(x, y; kw...) = false
same(x::AbstractArray, y::AbstractArray; kw...) = size(x) == size(y) && isapprox(x, y; kw...)
isstacked(b) = b isa GaussianBlock && b.Λ isa MatrixStack
function swept(g, ps; n = 2, kwargs...)
    s, sched, r = MessageStore(g), plate_schedule(g), Inf
    foreach(_ -> (r = first(sweep!(s, g, sched, ps, (;); kwargs...))), 1:n)
    return s, r
end

@testset "a precision for each replica, on a device ($T)" for T in (Float32, Float64)
    rng, tol = Xoshiro(331), T === Float32 ? 2e-2 : 1e-8
    to(y) = adapt(DeviceArray, y)
    for d in (1, 2, 5), m in (1, 3), n in (2, 9), shared in (false, true)
        x, g, ps = instance(rng, T, d, m, n; shared)
        s, _ = swept(to(g), to(ps)); h, _ = swept(g, ps)
        bs = blocks(s)
        # messages with a precision each: from the prior, along the steps in either direction, and out of a step
        @test count(isstacked, bs) >= (m >= d ? 5 : 1)
        @test !any(b -> b isa GaussianBlock && b.Λ isa Vector, bs)                   # none is left as n matrices
        @test all(((a, b),) -> all(((u, v),) -> same(u, v; rtol = tol, atol = tol), zip(numbers(a), numbers(b))), zip(bs, blocks(h)))
        for i in 1:n, (t, (μ, S)) in enumerate(dense(x, i))
            b = marginal(s, to(g), g.variable_index[replica_name(Symbol(:x, t), i)])
            @test isapprox(Array(belief_mean(b)), μ; rtol = tol, atol = tol) && isapprox(Array(belief_cov(b)), S; rtol = tol, atol = tol)
        end
    end
end

# The two batched messages called directly, so that a step back to the single replicas would be seen; against the message of each
# replica on the host. Three inputs at once: precisions of their own, one shared precision, points.
@testset "the batched messages themselves ($T)" for T in (Float32, Float64)
    to(y) = adapt(DeviceArray, y)
    rng, tol = Xoshiro(41), T === Float32 ? 1e-3 : 1e-9
    near(block, beliefs) = all(i -> isapprox(Array(block.η)[:, i], beliefs[i].η; rtol = tol, atol = tol) && isapprox(Array(block.Λ[i]), beliefs[i].Λ; rtol = tol, atol = tol), eachindex(beliefs))
    for d in (1, 2, 4), m in (1, 3, 5), n in (1, 2, 6)
        dims = (t = d, a = 3, b = 2, x = 2); names = keys(dims); others = (:a, :b, :x)
        A = map(k -> randn(rng, T, m, k), dims); c, Q = randn(rng, T, m), spd(rng, T, m)
        a = GaussianBlock(randn(rng, T, 3, n), [spd(rng, T, 3) for _ in 1:n], falses(n))
        b = GaussianBlock(randn(rng, T, 2, n), spd(rng, T, 2), falses(n)); X = Mycelium.PointBlock(randn(rng, T, 2, n))
        f = LinearConstraintFactor(dims, m; noise = Q)
        polarity = Polarity(t = Unobserved(), a = Observed(), b = Observed(), x = Observed())
        each(a) = [first(Mycelium.factor_message(f, :t, polarity, (a = Mycelium.replica(a, i), b = Mycelium.replica(b, i), x = Mycelium.replica(X, i)), nothing, (; A, c), (;))) for i in 1:n]
        function stacked(a)
            inputs = (a = a, b = to(b), x = to(X))
            parts = map(k -> (k, Lenticulum._block_parts(inputs[k], dims[k], n, T)), others)
            return Lenticulum._linear_block_stack(to(A), to(c), to(Q), :t, others, inputs, dims, n, parts)
        end
        d <= m || (@test stacked(to(a)) === nothing; continue)                   # a target that the equations do not determine
        @test near(stacked(to(a)), each(a))
        # a precision that is symmetric up to rounding counts by its symmetric part; further from it, indefinite, or not a number, it is left to the single replicas
        k = rand(rng, 1:n)
        spoilt(g!) = (Λ = deepcopy(a.Λ); g!(Λ[k]); GaussianBlock(a.η, Λ, a.improper))
        slight = spoilt(Λ -> Λ[1, 3] += T(2e-5) * maximum(abs, Λ))
        @test near(stacked(to(slight)), each(spoilt(Λ -> (e = T(1e-5) * maximum(abs, Λ); Λ[1, 3] += e; Λ[3, 1] += e))))
        for g! in (Λ -> Λ[1, 3] += 9maximum(abs, Λ), Λ -> Λ .-= 99maximum(abs, Λ) .* Matrix(I, 3, 3), Λ -> Λ[1, 3] = T(NaN), Λ -> Λ[1, 3] = T(Inf), Λ -> Λ[2, 2] = T(NaN))
            @test stacked(to(spoilt(g!))) === nothing
        end
        @test_throws DimensionMismatch GaussianBlock(to(a.η), MatrixStack(to(randn(rng, T, 3, 1, n))), falses(n))
        for wrong in (ones(T, 1, 1), ones(T, 3, 1), ones(T, 1, 3))                # a broadcast over a stack would stretch a shared one
            @test_throws DimensionMismatch GaussianBlock(to(a.η), to(wrong), falses(n))
        end
        # priors that differ
        fs = [GaussianPrior(:x, randn(rng, T, d), spd(rng, T, d)) for _ in 1:n]
        on(f, μ = f.μ, Σ = Lenticulum.noise_covariance(f, (;))) = GaussianPrior(:x, to(μ), to(Σ))
        @test near(Lenticulum._prior_block_stack(map(on, fs), (;)), [Gaussian(f.μ, Lenticulum.noise_covariance(f, (;))) for f in fs])
    end
end

flat(x::AbstractArray) = vec(Array(x))
flat(x) = reduce(vcat, map(flat, collect(values(x))); init = Float64[])
@testset "the gradient of the free energy, device against host" for shared in (false, true), ad in (AutoZygote(), AutoForwardDiff())
    _, g, ps = instance(Xoshiro(4), Float64, 2, 3, 4; shared)
    grad(to) = (h = to(g); q = to(ps); flat(free_energy_gradient(first(swept(h, q; n = 3)), h, q, (;); ad)))
    a, b = grad(identity), grad(y -> adapt(DeviceArray, y))
    @test norm(a) > 1 && isapprox(a, b; rtol = 1e-10)
end

# A block built inside a reverse-mode gradient (`blocks.md`), from its entries on the device.
@testset "blocks built and combined inside a gradient" begin
    rng = Xoshiro(7)
    η, Λ, μ, w, W = [randn(rng, 2) for _ in 1:3], [spd(rng, Float64, 2) for _ in 1:3], [randn(rng, 2) for _ in 1:3], randn(rng, 2, 3), randn(rng, 2, 2, 3)
    total(b, w, W) = sum(w .* b.η) + (b.Λ isa MatrixStack ? sum(W .* b.Λ.A) : sum(i -> sum(W[:, :, i] .* b.Λ[i]), 1:3))
    function loss(η, Λ, μ, w, W)
        b = Mycelium.belief_block([GaussianBelief(2 .* h, 3 .* P) for (h, P) in zip(η, Λ)])
        return total(Mycelium.combine_blocks(b, b), w, W) + sum(w .* Mycelium.belief_block([LC.DiracBelief(m) for m in μ]).X)
    end
    to(y) = adapt(DeviceArray, y)
    v, back = Zygote.pullback((η, Λ, μ) -> loss(η, Λ, μ, to(w), to(W)), map(to, η), map(to, Λ), map(to, μ))
    @test v ≈ loss(η, Λ, μ, w, W)
    dη, dΛ, dμ = back(1.0)
    @test all(i -> Array(dη[i]) ≈ 4w[:, i] && Array(dΛ[i]) ≈ 6W[:, :, i] && Array(dμ[i]) ≈ w[:, i], 1:3)
end

# What the stacks cannot take goes the way of the single replicas and ends as it does there.
@testset "stepping back to the single replicas" begin
    to(y) = adapt(DeviceArray, y)
    outcome(g, ps) = try
        s, _ = swept(g, ps; n = 2)
        map(numbers, blocks(s))
    catch e
        typeof(e)
    end
    # the prior of one replica has a covariance that is not positive definite, not symmetric, or not a number
    for spoil in (Σ -> Σ - 10I, Σ -> (S = copy(Σ); S[1, 2] += 1; S), Σ -> (S = copy(Σ); S[1, 1] = NaN; S))
        x, _, _ = instance(Xoshiro(5), Float64, 2, 2, 3)
        Σ = spoil(x.Σ[2])
        prior(S) = GaussianPrior(:x, zeros(2), S)
        message(S) = Mycelium.factor_messages([prior(to(x.Σ[1])), prior(to(S))], :x, Polarity(x = Unobserved()), (;), [nothing, nothing], (;), (;))
        host(S) = Mycelium.factor_message(prior(S), :x, Polarity(x = Unobserved()), nothing, nothing, (;), (;))
        want = try host(Σ); :none catch e; typeof(e) end
        got = try message(Σ); :none catch e; typeof(e) end
        @test got === want
    end
    # no observation reaches the chain from one side, so precisions of rank 1 and flat messages are on the way
    x, g, ps = instance(Xoshiro(6), Float64, 3, 1, 4)
    a, b = outcome(g, ps), outcome(to(g), to(ps))
    @test typeof(a) === typeof(b) || a isa Vector && b isa Vector
    a isa Vector && @test all(((u, v),) -> length(u) == length(v) && all(same.(u, v; rtol = 1e-8, atol = 1e-8)), zip(a, b))
end
end
