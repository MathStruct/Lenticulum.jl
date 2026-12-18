if abspath(PROGRAM_FILE) == @__FILE__
    using CUDA: CUDA, CuArray
    using VariationalDiffusion, LinearAlgebra, Random, Test
    using Lux: Lux, Chain, Dense, swish
    using DifferentiationInterface: DifferentiationInterface
    using ADTypes: AutoZygote, AutoForwardDiff
    import Zygote, ForwardDiff

    CUDA.functional() || error("VariationalDiffusion device tests need a working CUDA device")
    CUDA.allowscalar(false)
    const LENTICULUM_DEVICE_ARRAY = CuArray
    include("predictor_fixtures.jl")
end

using JLArrays: JLArrays, JLArray

include(joinpath(@__DIR__, "..", "..", "LenticulumCore.jl", "test", "support", "strict_jlarrays.jl"))  # JLArrays refuses host arrays in kernels, as CUDA does (Q21)
JLArrays.allowscalar(false)
const DeviceArray = isdefined(Main, :LENTICULUM_DEVICE_ARRAY) ? Main.LENTICULUM_DEVICE_ARRAY : JLArray

function test_block_devices(net, blk_input, ad, ps, st, X, T2, EX, τ, W, en, wb, x₀, Tb, εb, wts, gr)
    # Block times move with x, and σ is spread on the device.
    to(a::AbstractArray) = DeviceArray(Float64.(a)); to(a) = a
    pd = Lux.fmap(a -> a isa AbstractArray ? DeviceArray(a) : a, ps)
    dv = NoisePredictor(EnergyNetwork(net), SCHED; input = blk_input, ad, blocks = [[1], [2]], device = (to = to, back = Array))
    @test first(epsilon(dv, X, T2, pd, st)) ≈ EX atol = 1e-12
    @test epsilon_vjp_input(dv, X, τ, pd, st, W) ≈ epsilon_vjp_input(en, X, τ, ps, st, W) atol = 1e-12
    @test epsilon_jvp_input(dv, X, τ, pd, st, W) ≈ epsilon_jvp_input(en, X, τ, ps, st, W) atol = 1e-12
    @test epsilon_jacobian_block(dv, X, τ, pd, st, [2], wb) ≈ epsilon_jacobian_block(en, X, τ, ps, st, [2], wb) atol = 1e-12
    _, gd, _ = denoising_gradient(dv, x₀, Tb, εb, pd, st; weights = wts)
    @test Array(gd.layer_1.weight) ≈ gr.layer_1.weight atol = 1e-12
    # in Float32 on the device (as gpu_device() converts): σ per coordinate must not widen to Float64
    to32(a::AbstractArray) = DeviceArray(Float32.(a)); to32(a) = a
    p32 = Lux.fmap(a -> a isa AbstractArray ? DeviceArray(Float32.(a)) : a, ps)
    d32 = NoisePredictor(EnergyNetwork(net), SCHED; input = blk_input, ad, blocks = [[1], [2]], device = (to = to32, back = Array))
    @test eltype(epsilon_vjp_input(d32, X, τ, p32, st, W)) == Float32
    @test epsilon_vjp_input(d32, X, τ, p32, st, W) ≈ epsilon_vjp_input(en, X, τ, ps, st, W) rtol = 1e-4
end

function test_reference_devices(ps, net, μ, v, input, ad, blocks, X, Tb, τ, W, cf, st, wb)
    # on a device, in Float64 and in Float32
    to(a::AbstractArray) = DeviceArray(Float64.(a)); to(a) = a
    to32(a::AbstractArray) = DeviceArray(Float32.(a)); to32(a) = a
    for (dev, P, tol) in ((to, Lux.fmap(a -> a isa AbstractArray ? DeviceArray(a) : a, ps), 1e-12),
                          (to32, Lux.fmap(a -> a isa AbstractArray ? DeviceArray(Float32.(a)) : a, ps), 1e-4))
        dc = NoisePredictor(EnergyNetwork(net; reference = (μ, v)), SCHED; input,
                            ad, blocks, device = (to = dev, back = Array))
        @test first(epsilon(dc, X, Tb, P, st)) ≈ first(epsilon(cf, X, Tb, ps, st)) rtol = tol
        @test epsilon_vjp_input(dc, X, τ, P, st, W) ≈ epsilon_vjp_input(cf, X, τ, ps, st, W) rtol = tol
        @test epsilon_jacobian_block(dc, X, τ, P, st, [1, 2], wb) ≈ epsilon_jacobian_block(cf, X, τ, ps, st, [1, 2], wb) rtol = tol
        @test first(VariationalDiffusion.energy(dc, X, τ, P, st)) ≈ first(VariationalDiffusion.energy(cf, X, τ, ps, st)) rtol = tol
        dev === to32 && @test eltype(epsilon_vjp_input(dc, X, τ, P, st, W)) == Float32
    end
end

function test_device_tolerance(cpu32, ps32, nod)
    dev32 = ImplicitDiffusion(NoisePredictor(EnergyNetwork(ENERGY_MLP), SCHED; input = _batch_input, ad = AutoZygote(),
                                             device = (to = a -> DeviceArray(Float32.(a)), back = Array)), nod)
    @test default_tolerance(dev32, [0.0, 0.0], ps32) ≈ 30 * eps(Float32)   # on the device the inputs become Float32
    @test default_tolerance(ProductRelation(dev32, cpu32), [0.0, 0.0], (ps32, ps32)) ≈ 30 * eps(Float32)
end

function test_device_predictor()
    @testset "a predictor on a device: every hook through device arrays" begin
        # Time features are computed on the CPU and then placed beside x.
        to(x::AbstractArray) = DeviceArray(Float64.(x)); to(x) = x
        tojl(ps) = Lux.fmap(a -> a isa AbstractArray ? DeviceArray(a) : a, ps)
        function dev_input(x, t)
            te = Zygote.@ignore begin
                tt = t isa Number ? fill(Float64(t), 1, size(x, 2)) : Array(t)
                f = vcat(sin.((2π .* tt) .* FREQ), cos.((2π .* tt) .* FREQ))
                x isa Array ? f : copyto!(similar(x, Float64, size(f)), f)
            end
            return vcat(x, te)
        end
        X, W = randn(Xoshiro(1), 2, 6), randn(Xoshiro(2), 2, 6)
        t, w = 0.05, fill(1 / 6, 6)
        rel(a, b) = norm(Array(a) .- b) / norm(b)
        ps0, st = Lux.setup(Xoshiro(0), ENERGY_MLP)
        ps = _f64(ps0)
        ad = DifferentiationInterface.SecondOrder(AutoForwardDiff(), AutoZygote())
        host = NoisePredictor(EnergyNetwork(ENERGY_MLP), SCHED; input = dev_input, ad)
        dev = NoisePredictor(EnergyNetwork(ENERGY_MLP), SCHED; input = dev_input, ad, device = (to = to, back = Array))
        pd = tojl(ps)
        @test first(epsilon(dev, X, t, pd, st)) isa Matrix
        @test rel(first(epsilon(dev, X, t, pd, st)), first(epsilon(host, X, t, ps, st))) < 1e-12
        @test rel(epsilon_vjp_input(dev, X, t, pd, st, W), epsilon_vjp_input(host, X, t, ps, st, W)) < 1e-12
        @test rel(epsilon_jacobian_block(dev, X, t, pd, st, [2], w), epsilon_jacobian_block(host, X, t, ps, st, [2], w)) < 1e-10
        @test first(VariationalDiffusion.energy(dev, X, t, pd, st)) ≈ first(VariationalDiffusion.energy(host, X, t, ps, st)) rtol = 1e-12
        # the training gradient: the cotangent stays with the parameters, on the device
        x₀, tb, εb = randn(Xoshiro(3), 2, 5), reshape([0.1, 0.2, 0.3, 0.4, 0.5], 1, 5), randn(Xoshiro(4), 2, 5)
        Lh, gh, _ = denoising_gradient(host, x₀, tb, εb, ps, st)
        Ld, gd, _ = denoising_gradient(dev, x₀, tb, εb, pd, st)
        @test Ld ≈ Lh rtol = 1e-12
        @test gd.layer_1.weight isa DeviceArray
        @test rel(gd.layer_1.weight, gh.layer_1.weight) < 1e-10
        # batched solves and classification-shaped queries give the host's answers
        nodes = field_nodes(Xoshiro(1), 2; samples = 2)
        mh, md = ImplicitDiffusion(host, nodes; batched = true), ImplicitDiffusion(dev, nodes; batched = true)
        Zq = [0.3 -0.2 0.6; 0.1 0.4 -0.3]
        sh, _ = implicit_infer_many(mh, Zq, HARDX, ps, st; tol = 1e-10, maxiters = 50)
        sd, _ = implicit_infer_many(md, Zq, HARDX, pd, st; tol = 1e-10, maxiters = 50)
        @test all(b -> sd[b].z ≈ sh[b].z, 1:3)
        @test first(implicit_energy(md, Zq[:, 1], pd, st)) ≈ first(implicit_energy(mh, Zq[:, 1], ps, st)) rtol = 1e-12
        # an ε-network, with a reverse and a forward backend (the Jacobian block by rows and by columns)
        psm = _f64(first(Lux.setup(Xoshiro(0), MLP))); stm = last(Lux.setup(Xoshiro(0), MLP))
        for ad in (AutoZygote(), AutoForwardDiff())
            h = NoisePredictor(MLP, SCHED; input = dev_input, ad)
            g = NoisePredictor(MLP, SCHED; input = dev_input, ad, device = (to = to, back = Array))
            @test rel(epsilon_jacobian_block(g, X, t, tojl(psm), stm, [1, 2], w), epsilon_jacobian_block(h, X, t, psm, stm, [1, 2], w)) < 1e-10
            @test rel(epsilon_vjp_params(g, X[:, 1], t, tojl(psm), stm, W[:, 1]).layer_2.weight,
                      epsilon_vjp_params(h, X[:, 1], t, psm, stm, W[:, 1]).layer_2.weight) < 1e-10
        end
    end
end

# Run the device checks with small host references when called from the CUDA harness.
function test_device_suite()
    test_device_predictor()
    @testset "block times and reference energy on device" begin
        function block_input(x, t)
            te = Zygote.@ignore begin
                angles = 2π .* kron(Array(t), FREQ)
                f = vcat(sin.(angles), cos.(angles))
                x isa Array ? f : copyto!(similar(x, eltype(x), size(f)), f)
            end
            return vcat(x, te)
        end
        X = [0.5 0.1 -0.9; -0.7 0.8 0.2]
        W = [0.3 -1.0 0.4; 0.6 0.2 -0.5]
        wb = [0.2, 0.5, 0.3]
        τ, Tb = [0.02, 0.6], [0.02 0.3 0.9; 0.7 0.05 0.001]
        ad = DifferentiationInterface.SecondOrder(AutoForwardDiff(), AutoZygote())
        blocks = [[1], [2]]
        net = Chain(Dense(18 => 32, swish), Dense(32 => 32, swish), Dense(32 => 1))
        ps, st = Lux.setup(Xoshiro(0), net)
        ps = _f64(ps)
        en = NoisePredictor(EnergyNetwork(net), SCHED; input = block_input, ad, blocks)
        EX = first(epsilon(en, X, Tb, ps, st))
        εb = randn(Xoshiro(4), 2, 3)
        wts = [1.0, 7.0]
        _, gr, _ = denoising_gradient(en, X, Tb, εb, ps, st; weights = wts)
        test_block_devices(net, block_input, ad, ps, st, X, Tb, EX, τ, W, en, wb, X, Tb, εb, wts, gr)
        μ, v = [0.3, -0.4], [0.5, 0.02]
        cf = NoisePredictor(EnergyNetwork(net; reference = (μ, v)), SCHED; input = block_input, ad, blocks)
        test_reference_devices(ps, net, μ, v, block_input, ad, blocks, X, Tb, τ, W, cf, st, wb)
    end
    @testset "device working precision" begin
        ps32, _ = Lux.setup(Xoshiro(0), ENERGY_MLP)
        nod = field_nodes(Xoshiro(1), 2; samples = 2)
        cpu32 = ImplicitDiffusion(NoisePredictor(EnergyNetwork(ENERGY_MLP), SCHED; input = _batch_input, ad = AutoZygote()), nod)
        test_device_tolerance(cpu32, ps32, nod)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    test_device_suite()
end
