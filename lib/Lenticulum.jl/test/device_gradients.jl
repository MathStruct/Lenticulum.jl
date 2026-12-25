# The gradient of the free energy in the parameters on a device array, by Zygote and by ForwardDiff, against the
# host's, on random graphs of the Gaussian factors; and the reverse rules of the device Cholesky factorisation
# (LenticulumCore, `ext/LenticulumCoreGPUArraysCoreChainRulesExt.jl`) against ForwardDiff.
using Test, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, LuxCore, Random, Adapt, JLArrays
using ADTypes, DifferentiationInterface, ForwardDiff, Zygote
isdefined(@__MODULE__, :EltypeMatrix) || include("../../LenticulumCore.jl/test/support/eltype_matrix.jl")
isdefined(@__MODULE__, :DeviceMatrix) || include("../../LenticulumCore.jl/test/support/device_matrix.jl")

@testset "reverse rules of the device Cholesky" begin
    JLArrays.allowscalar(false)
    D = DeviceMatrix.device_array(); LC = LenticulumCore
    for T in (Float32, Float64), n in (1, 3)
        rng = Xoshiro(n); tol = T == Float32 ? 1e-3 : 1e-9
        M = randn(rng, T, n, n); A = M * M' + T(n) * I; b, B, W = randn(rng, T, n), randn(rng, T, n, 2), randn(rng, T, n, n)
        weigh(X, Y) = sum(X .* Y)
        dev(X) = D(X)
        dev(X::Array{<:ForwardDiff.Dual}) = X                      # the reference is computed on the host
        # `A` is read through its upper triangle, as on the host
        cases = (
            A -> weigh(LC._symmetric_inv(A), like(A, W)),
            A -> LC._symmetric_logdet(A),
            A -> weigh(LC._symmetric_cholesky(A) \ like(A, b), like(A, b)),
            A -> weigh(LC._symmetric_cholesky(A) \ like(A, B), like(A, B) .^ 2),
            A -> logdet(LC._symmetric_cholesky(A)),
            A -> weigh(LC._triangular_inverse(LC._symmetric_cholesky(A)), like(A, W)),
            A -> weigh(LC._spd_inv(A, "A"), like(A, W)),
            A -> abs2(LC._trace(A * like(A, W))),
        )
        global like(A, X) = LC._device_leaf(A) === nothing ? X : D(X)
        for f in cases
            got = only(Zygote.gradient(f, D(A)))
            @test got isa DeviceMatrix.device_array()
            @test eltype(got) == T
            # for the symmetric arguments compare along symmetric directions: a triangle's rule puts both entries on one
            sym(X) = X + X'
            @test sym(Array(got)) ≈ sym(ForwardDiff.gradient(f, A)) rtol = tol atol = tol
        end
        # a wrapped matrix: the cotangent lies on the triangle that is read
        for uplo in (:U, :L)
            S = Symmetric(D(W), uplo)
            got = only(Zygote.gradient(S -> weigh(LC._matrix(S), D(A * W)), S))
            @test Array(got.data) ≈ ForwardDiff.gradient(X -> weigh(Matrix(Symmetric(X, uplo)), A * W), W) rtol = tol
        end
        # the right-hand side
        r = randn(rng, T, n)
        got = only(Zygote.gradient(b -> weigh(LC._symmetric_cholesky(D(A)) \ b, D(r)), D(b)))
        @test Array(got) ≈ A \ r rtol = tol
        @test only(Zygote.gradient(b -> weigh(LC._symmetric_cholesky(D(A)) \ b, D(r)), b)) isa Vector{T}
    end
end

function dg_plate(T, n, lik; rng = Xoshiro(1), prior = GaussianPrior(:z, zeros(T, 2), Matrix{T}(I, 2, 2)))
    X = randn(rng, T, 3, n)
    b = GraphBuilder()
    plate!(b, :pts, n) do p, i
        variable!(p, :z, 2); variable!(p, :x, 3)
        factor!(p, :data, DataFactor(:y, X[:, i])); connect!(p, :data, :y, :x; direction = Emitting())
        factor!(p, :prior, prior); connect!(p, :prior, :z, :z)
        factor!(p, :lik, lik); chans = lik isa GaussianFactor ? (:x, :y) : (:z, :x)
        connect!(p, :lik, chans[1], :z); connect!(p, :lik, chans[2], :x)
    end
    return build(b)
end

@testset "free-energy gradients on a device (random, by plates and one by one)" begin
    JLArrays.allowscalar(false)
    D = DeviceMatrix.device_array()
    full(T) = T[1.0 0.2 0; 0.2 0.8 0.1; 0 0.1 0.6]
    factors(T) = (
        "GaussianFactor" => GaussianFactor(2 => 3; noise = ones(T, 3)),
        "full noise" => GaussianFactor(2 => 3; noise = full(T)),
        "learned diagonal noise" => GaussianFactor(2 => 3; noise = ones(T, 3), learn_noise = :diagonal),
        "learned full noise" => GaussianFactor(2 => 3; noise = full(T), learn_noise = true),
        "Wishart prior" => GaussianFactor(2 => 3; noise = full(T), learn_noise = true, noise_prior = WishartPrecisionPrior(T(5), full(T))),
        "LinearConstraintFactor" => LinearConstraintFactor((z = 2, x = 3), 3; noise = full(T)),
    )
    for T in (Float32, Float64), (name, lik) in factors(T), n in (1, 4)
        @testset "$name, $T, $n" begin
            g = dg_plate(T, n, lik); st = LuxCore.initialstates(Xoshiro(2), g)
            ps = Adapt.adapt(Array{T}, LuxCore.initialparameters(Xoshiro(2), g))
            dg, dp = adapt(D, (g, ps))
            tol = T == Float32 ? 1e-4 : 1e-9
            for schedule in (plate_schedule, g -> SequentialSchedule(all_tasks(g)))
                s = last(infer!(g, schedule(g), ps, st)); ds = last(infer!(dg, schedule(dg), dp, st))
                host = free_energy_gradient(s, g, ps, st; ad = AutoForwardDiff())
                for ad in (AutoZygote(), AutoForwardDiff())
                    got = free_energy_gradient(ds, dg, dp, st; ad)
                    @test DeviceMatrix.on_device(got.lik)
                    @test DeviceMatrix.device_agrees(got.lik, host.lik, tol)
                end
            end
        end
    end
end

function dg_switch(T; latent)
    b = GraphBuilder()
    plate!(b, :pts, 3) do p, i
        variable!(p, :x, 1); variable!(p, :y, 1); variable!(p, :k, 2)
        factor!(p, :dx, DataFactor(:x, T[0.4i])); connect!(p, :dx, :x, :x; direction = Emitting())
        latent || (factor!(p, :dy, DataFactor(:y, T[0.3i - 1])); connect!(p, :dy, :y, :y; direction = Emitting()))
        factor!(p, :lik, SwitchingConstraintFactor((x = 1, y = 1), 2, 1; noise = T(0.4), output = :y))
        connect!(p, :lik, :x, :x); connect!(p, :lik, :y, :y); connect!(p, :lik, :k, :k)
    end
    return build(b)
end

@testset "free-energy gradients on a device: clusters, switching factors, a learned prior" begin
    JLArrays.allowscalar(false)
    D = DeviceMatrix.device_array(); T = Float32
    clustered(lik) = cluster(dg_plate(T, 3, lik), :pts, :model, [:prior, :lik])
    graphs = (
        "cluster" => clustered(GaussianFactor(2 => 3; noise = ones(T, 3))),
        "cluster, learned noise" => clustered(GaussianFactor(2 => 3; noise = ones(T, 3), learn_noise = :diagonal)),
        "cluster of LinearConstraintFactor" => clustered(LinearConstraintFactor((z = 2, x = 3), 3; noise = ones(T, 3), output = :x)),
        "learned prior" => dg_plate(T, 3, GaussianFactor(2 => 3; noise = ones(T, 3)); prior = GaussianPrior(:z, zeros(T, 2), Matrix{T}(I, 2, 2); learn_noise = true)),
        "observed switching factor" => dg_switch(T; latent = false),
        "switching factor with a latent output" => dg_switch(T; latent = true),
    )
    for (name, g) in graphs
        @testset "$name" begin
            st = LuxCore.initialstates(Xoshiro(2), g); ps = Adapt.adapt(Array{T}, LuxCore.initialparameters(Xoshiro(2), g))
            dg, dp = adapt(D, (g, ps))
            s = last(infer!(g, plate_schedule(g), ps, st)); ds = last(infer!(dg, plate_schedule(dg), dp, st))
            host = free_energy_gradient(s, g, ps, st; ad = AutoForwardDiff())
            for ad in (AutoZygote(), AutoForwardDiff())
                got = free_energy_gradient(ds, dg, dp, st; ad)
                @test DeviceMatrix.on_device(got)
                @test DeviceMatrix.device_agrees(LenticulumCore._flatten(got), LenticulumCore._flatten(host), 1e-4)
            end
        end
    end
end

# End to end: a few steps of `train!` over batches given at call time, in Float32, against the host.
@testset "train! on a device" begin
    JLArrays.allowscalar(false)
    D = DeviceMatrix.device_array(); T = Float32; rng = Xoshiro(4)
    b = GraphBuilder()
    plate!(b, :pts, 4; weight = 2) do p, i
        variable!(p, :z, 2); variable!(p, :x, 3)
        factor!(p, :data, InputFactor(:y, i)); connect!(p, :data, :y, :x; direction = Emitting())
        factor!(p, :prior, GaussianPrior(:z, zeros(T, 2), Matrix{T}(I, 2, 2))); connect!(p, :prior, :z, :z)
        factor!(p, :lik, GaussianFactor(2 => 3; noise = ones(T, 3), learn_noise = :diagonal))
        connect!(p, :lik, :x, :z); connect!(p, :lik, :y, :x)
    end
    g = build(b); st = LuxCore.initialstates(rng, g); ps = Adapt.adapt(Array{T}, LuxCore.initialparameters(rng, g))
    dg, dp = adapt(D, (g, ps))
    batches = [(data = randn(rng, T, 3, 4),) for _ in 1:2]
    for rule in (GradientDescent(0.01f0), Momentum(0.005f0, 0.9f0)), ad in (AutoZygote(), AutoForwardDiff())
        host = train!(g, ps, st; schedule = plate_schedule(g), steps = 6, rule, data = batches, ad)
        dev = train!(dg, dp, st; schedule = plate_schedule(dg), steps = 6, rule, data = map(b -> map(D, b), batches), ad)
        @test DeviceMatrix.on_device(dev.ps.lik)
        @test all(x -> eltype(x) == T, (dev.ps.lik.A, dev.ps.lik.b, dev.ps.lik.noise.log_precision))
        @test DeviceMatrix.device_agrees(dev.ps.lik, host.ps.lik, 1e-4)
        @test dev.free_energies ≈ host.free_energies rtol = 1e-5
        @test host.free_energies[5] < host.free_energies[1]
    end
end
