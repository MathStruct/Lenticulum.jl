using ADTypes: AutoForwardDiff, AutoZygote
using DifferentiationInterface: DifferentiationInterface
using ForwardDiff: ForwardDiff
using JLArrays: JLArrays, JLArray
using Zygote: Zygote

struct LP113LinearCell <: LuxCore.AbstractLuxLayer end
(::LP113LinearCell)(inp, ps, st) = (ps.W * inp[1] .+ ps.U * inp[2] .+ ps.b, st)

lp113_cell_parameters() = (W = [0.3 0.2; -0.1 0.4], U = [1.0 0.5; 0.0 2.0], b = [0.5, -0.25])

struct LP113ParameterFree <: LuxCore.AbstractLuxLayer end
(::LP113ParameterFree)(inp, ps, st) = (0.5f0 .* inp[1] .+ 0.1f0 .* inp[2], st)

struct LP113CountingDynamics <: LuxCore.AbstractLuxLayer end
(::LP113CountingDynamics)(inp, ps, st) = (ps.A * inp[1] .+ st.k .* ps.c, (k = st.k + 1,))

@testset "LP-113 ImplicitLayers" begin
    @testset "LP-113 IL-H1" begin
        f = DEQFactor(LP113LinearCell(), (x = 2, z = 2); solver = BroydenSolver(tol = 1e-12))
        ps, st = lp113_cell_parameters(), (;)
        for x in ([0.7, -0.3, 5.0, 6.0], [0.7])
            expected = DimensionMismatch("DEQ expected input length 2, got $(length(x))")
            for ad in (AutoForwardDiff(), AutoZygote(), nothing)
                @test_throws expected solve_state(f, x, ps, st; ad)
                @test_throws expected solve_input(f, x, ps, st; ad)
            end
            @test_throws expected deq_hvp(sum, f, x, ps, st, ones(2); wrt = :x, ad = AutoForwardDiff())
            @test_throws expected solve_input_hvp(sum, f, x, ps, st, ones(2); wrt = :z, ad = AutoForwardDiff())
            @test_throws expected Zygote.pullback(p -> first(solve_state(f, x, p, st; ad = AutoForwardDiff())), ps)
            @test_throws expected ForwardDiff.derivative(a -> sum(first(solve_state(
                f, a .* x, ps, st; ad = AutoForwardDiff()))), 1.0)
        end
    end

    @testset "LP-113 IL-H2" begin
        if Threads.nthreads() == 1
            @info "LP-113 IL-H2 needs more than one Julia thread to exercise concurrent pullbacks"
            @test_skip Threads.nthreads() > 1
        else
            f = DEQFactor(LP113LinearCell(), (x = 2, z = 2);
                          solver = BroydenSolver(tol = 1e-12),
                          ift = KrylovIFT(rtol = 1e-12, atol = 1e-13, memory = 2, itmax = 40))
            ps, x = lp113_cell_parameters(), [0.7, -0.3]
            _, back = Zygote.pullback(p -> first(solve_state(f, x, p, (;); ad = AutoForwardDiff())), ps)
            cotangents = [randn(Xoshiro(i), 2) for i in 1:64]
            grad(c) = LenticulumCore._flatten(only(back(c)))
            serial = map(grad, cotangents)
            results = Vector{Union{Vector{Float64},Exception}}(undef, length(serial))
            for _ in 1:8
                Threads.@threads for i in eachindex(cotangents)
                    results[i] = try
                        grad(cotangents[i])
                    catch err
                        err
                    end
                end
                failures = filter(eachindex(results)) do i
                    results[i] isa Exception || !isapprox(results[i], serial[i]; rtol = 1e-10, atol = 1e-12)
                end
                @test isempty(results[failures])
            end
        end
    end

    @testset "LP-113 IL-H7" begin
        f = DEQFactor(LP113ParameterFree(), (x = 2, z = 2); solver = BroydenSolver(tol = 1f-5))
        x = Float32[0.3, 0.4]
        z, _, _ = solve_state(f, x, (;), (;); ad = AutoForwardDiff())
        @test z isa Vector{Float32}
        @test z ≈ 0.2f0 .* x
        @test first(solve_state(f, Tuple(x), (;), (;); ad = AutoForwardDiff())) ≈ 0.2f0 .* x
        scalar = DEQFactor(LP113ParameterFree(), (x = 1, z = 1))
        @test first(solve_state(scalar, 0.5, (;), (;); ad = AutoForwardDiff())) ≈ [0.1]
        # Review of Q33 (agy): tuples and scalars keep Float32, a matrix input still
        # gives a joint vector, and the outer ForwardDiff rule sees it.
        θ0 = LenticulumCore._flatten_active((;))
        @test ImplicitLayers._joint_vector(Tuple(x), θ0) isa Vector{Float32}
        @test ImplicitLayers._joint_vector(0.5f0, θ0) isa Vector{Float32}
        @test ImplicitLayers._joint_vector(reshape(x, 2, 1), θ0) isa Vector{Float32}
        zt = first(solve_state(f, Tuple(x), (;), (;); ad = AutoForwardDiff()))
        @test eltype(zt) == Float32
        @test eltype(first(solve_state(scalar, 0.5f0, (;), (;); ad = AutoForwardDiff()))) == Float32
        dm = ForwardDiff.derivative(
            s -> sum(first(solve_state(f, reshape(s .* x, 2, 1), (;), (;); ad = AutoForwardDiff()))), 1.0f0)
        @test dm ≈ sum(0.2f0 .* x)
        JLArrays.allowscalar(false)
        xd = JLArray(x)
        joint = ImplicitLayers._joint_vector(xd, LenticulumCore._flatten_active((;)))
        @test joint isa JLArray{Float32}
        zd, _, _ = solve_state(f, xd, (;), (;); ad = AutoForwardDiff())
        @test zd isa JLArray{Float32}
        @test Array(zd) ≈ 0.2f0 .* x
    end

    @testset "LP-113 IL-H8" begin
        f = NeuralODEFactor(LP113CountingDynamics(), 2)
        ps = (A = [-0.4 0.3; -0.2 -0.5], c = [1.0, 2.0])
        z0, st = [1.0, -2.0], (k = 0,)
        _, control, _ = flow_logdet(f, z0, merge(ps, (c = zeros(2),)), st)
        z, Δ, final = flow_logdet(f, z0, ps, st)
        expected = tr(ps.A) * (f.tspan[2] - f.tspan[1])
        @test control ≈ expected atol = 1e-8 rtol = 0
        @test Δ ≈ expected atol = 1e-8 rtol = 0
        # The RK steps also evaluate the dynamics. The divergence adds only its base calls.
        @test final.k == 5 * f.integrator.steps + 1
        @test all(isfinite, z)
    end
end
