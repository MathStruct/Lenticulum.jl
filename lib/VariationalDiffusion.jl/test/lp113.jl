@testset "LP-113 VD-H1" begin
    s = VPSDE(βmin = 0.1f0, βmax = 20f0)
    rng = Xoshiro(113)
    @testset "components = $J" for J in (4, 5)
        model = GaussianMixtureEps(s, randn(rng, Float32, 2, J); s = 0.3f0)
        nodes = field_nodes(rng, 2; levels = (0.2,), samples = 2)
        @test length(nodes.t) == 4
        for blocks in (nothing, [[1], [2]])
            p = NoisePredictor(model, s; blocks)
            ps, st = LuxCore.setup(rng, p)
            X = randn(rng, Float32, 2, 4)
            W = randn(rng, Float32, 2, 4)
            for t in (0.2f0, blocks === nothing ? reshape(Float32[0.1, 0.2, 0.3, 0.4], 1, :) :
                                                Float32[0.1 0.2 0.3 0.4; 0.4 0.3 0.2 0.1])
                time(b) = t isa Number ? t : t[:, b:b]
                cols = axes(X, 2)
                expected = hcat([first(epsilon(p, X[:, b], time(b), ps, st)) for b in cols]...)
                @test first(epsilon(p, X, t, ps, st)) ≈ expected
                G = sum(epsilon_vjp_params(p, X[:, b], time(b), ps, st, W[:, b]).μ for b in cols)
                @test epsilon_vjp_params(p, X, t, ps, st, W).μ ≈ G
                column_grads = [denoising_gradient(p, X[:, b], time(b), W[:, b], ps, st) for b in cols]
                @testset "denoising gradient" begin
                    loss, grad, _ = denoising_gradient(p, X, t, W, ps, st)
                    @test loss isa Float32
                    @test loss ≈ sum(first, column_grads) / length(cols)
                    @test grad.μ ≈ sum(g -> g[2].μ, column_grads) / length(cols)
                end
            end
            z = Float32[0.1, 0.2]
            @test first(prior_field(ImplicitDiffusion(p, nodes; batched = true), z, ps, st)) ≈
                  first(prior_field(ImplicitDiffusion(p, nodes), z, ps, st))
        end
    end
end

@testset "LP-113 VD-H2" begin
    s = VPSDE()
    p = NoisePredictor(GaussianMixtureEps(s, zeros(2, 1); s = 0.7), s)
    nodes = FieldNodes([0.2], zeros(2, 1), [1.0])
    f = DiffusionFactor((x = 1, y = 1), p; prox = ImplicitProx(nodes; tol = 1e-12))
    ps, st = LuxCore.setup(Xoshiro(113), f)
    a, b = DiracBelief([0.9]), DiracBelief([0.2])
    F(msgs) = first(Mycelium.local_free_energy(f, msgs, ps, st))
    for term in (:clamp, :score)
        @test F((x = a, y = b))[term] ≈ F((x = b, y = a))[term]
        @test F((x = a, y = TrivialBelief()))[term] ≈ F((x = a,))[term]
    end
    # Correlate the coordinates so anchoring the missing x changes the message to y.
    p = NoisePredictor(GaussianMixtureEps(s, [0.0 1.0; 0.0 1.0]; s = 0.7), s)
    f = DiffusionFactor((x = 1, y = 1), p; prox = ImplicitProx(nodes; tol = 1e-12))
    ps, st = LuxCore.setup(Xoshiro(113), f)
    message(inputs) = first(factor_message(f, :y, nothing, inputs, a, ps, st)).value
    @test message((x = TrivialBelief(),)) ≈ message((;))
    pol = Polarity((x = Latent(), y = Observed()), (x = 0.0, y = Inf))
    msgs, prior = (x = TrivialBelief(), y = a), TrivialBelief()
    sol = first(implicit_solution(f, pol, msgs, prior, ps, st))
    z₀ = assemble_state(f, msgs, prior, pol)
    @test first(Mycelium.local_free_energy(f, msgs, ps, st)) ==
          first(LenticulumCore.energy(f, sol.z, pol, z₀, ps, st))
end

@testset "LP-113 VD-H3" begin
    nodes = FieldNodes([0.2], zeros(2, 1), [1.0])
    for (tmin, T, steps, arg) in ((0.0, 1.0, 2, "tmin"), (0.1, 0.05, 2, "T"),
                                   (0.1, 0.1, 2, "T"), (0.01, 1.0, 0, "steps"),
                                   (0.01, 1.0, -1, "steps"))
        s = VPSDE(; tmin)
        p = NoisePredictor(GaussianMixtureEps(s, zeros(2, 1)), s)
        m = ImplicitDiffusion(p, nodes)
        ps, st = LuxCore.setup(Xoshiro(113), p)
        err = try
            implicit_sample(m, zeros(2), zeros(2), ps, st; T, steps)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin(arg, err.msg)
    end
    s = VPSDE(tmin = 0)
    @test alpha(s, 0) == 1
    @test sigma(s, 0) == 0
end

@testset "LP-113 VD-H4" begin
    prox = MixtureProx(GaussianMixtureEps(VPSDE(), zeros(Float32, 2, 1)))
    for kwargs in ((t = 0.005f0,), (λ = 0.01f0,), (tol = 1f-6,))
        p = ProxDM(prox; kwargs...)
        @test (p.t, p.λ) isa NTuple{2,Float32}
        @test p.tol === (haskey(kwargs, :tol) ? 1f-6 : nothing)      # left open, each solve chooses it (Q54)
    end
    p = ProxDM(prox; t = 0.005f0, λ = 0.01, tol = 1f-6)
    @test (p.t, p.λ, p.tol) isa NTuple{3,Float64}
    default = ProxDM(prox)
    @test (default.t, default.λ, default.tol) === (0.005, 0.01, nothing)
end

struct LP113Quadratic{Trainable} <: LuxCore.AbstractLuxLayer end
LuxCore.initialparameters(::AbstractRNG, ::LP113Quadratic{true}) = (a = Float32[2, 3],)
(::LP113Quadratic{true})(x, ps, st) = (sum(ps.a .* abs2.(x); dims = 1) ./ 2, st)
(::LP113Quadratic{false})(x, ps, st) = (sum(abs2, x; dims = 1) ./ 2, st)

@testset "LP-113 VD-H6" begin
    JLArrays.allowscalar(false)
    s = VPSDE(βmin = 0.1f0, βmax = 20f0)
    ad = DifferentiationInterface.SecondOrder(AutoForwardDiff(), AutoZygote())
    p = NoisePredictor(EnergyNetwork(LP113Quadratic{true}()), s; ad, input = (x, t) -> x,
                       device = (to = JLArray, back = Array))
    ps, st = LuxCore.setup(Xoshiro(113), p)
    J = epsilon_jacobian(p, Float32[0.3, -0.2], 0.1f0, (a = JLArray(ps.a),), st)
    @test eltype(J) === Float32
    @test J ≈ sigma(s, 0.1f0) .* Diagonal(ps.a)
end

@testset "LP-113 VD-H8" begin
    s = VPSDE(βmin = 0.1f0, βmax = 20f0)
    ad = DifferentiationInterface.SecondOrder(AutoForwardDiff(), AutoZygote())
    p = NoisePredictor(EnergyNetwork(LP113Quadratic{true}()), s; ad, input = (x, t) -> x)
    ps, st = LuxCore.setup(Xoshiro(113), p)
    X, W, t = Float32[0.1 0.2 0.3; 0.4 0.5 0.6], ones(Float32, 2, 3), 0.2f0
    loss, g, _ = denoising_gradient(p, X, t, W, ps, st)
    @test loss isa Float32
    @test eltype(g.a) === Float32
    xt = alpha(s, t) .* X .+ sigma(s, t) .* W
    dε = sigma(s, t) .* xt
    @test g.a ≈ vec(sum(2 .* (ps.a .* dε .- W) .* dε; dims = 2)) ./ size(X, 2)
end

@testset "LP-113 VD-H9" begin
    s = VPSDE(βmin = 0.1f0, βmax = 20f0)
    ad = DifferentiationInterface.SecondOrder(AutoForwardDiff(), AutoZygote())
    model = EnergyNetwork(LP113Quadratic{false}())
    p = NoisePredictor(model, s; ad, input = (x, t) -> x)
    ps, st = LuxCore.setup(Xoshiro(113), p)
    X, W, t = Float32[0.1 0.2; 0.4 0.5], ones(Float32, 2, 2), 0.2f0
    @test epsilon_vjp_params(p, X, t, ps, st, W) === ps
    @test epsilon_vjp_params(NoisePredictor(model, s), X, t, ps, st, W) === ps
    @test denoising_gradient(p, X, t, W, ps, st)[1:2] ===
          (first(denoising_loss(p, X, t, W, ps, st)) / size(X, 2), ps)
end

@testset "LP-113 VD-H10" begin
    s, t = VPSDE(), 0.2
    p = NoisePredictor(GaussianMixtureEps(s, zeros(2, 1); s = 1.0), s)
    nodes = FieldNodes([t], zeros(2, 1), [1.0])
    f = DiffusionFactor((x = 1, y = 1), p; prox = ImplicitProx(nodes; λ = 1.0, tol = 1e-12))
    ps, st = LuxCore.setup(Xoshiro(113), f)
    pol = Polarity((x = Observed(), y = Unobserved()))
    x, y = DiracBelief([0.6]), DiracBelief([0.5])
    bar = (y = [1.0],)
    incoming = implicit_factor_pullback(f, pol, (x = x, y = y), y, bar, ps, st)
    @test incoming.inputs.y ≈ [inv(1 + sigma(s, t)^2)]
    @test incoming.prior == [0.0]
    for inputs in ((x = x,), (x = x, y = TrivialBelief()))
        g = implicit_factor_pullback(f, pol, inputs, y, bar, ps, st)
        @test g.inputs.y === nothing
        @test g.prior ≈ incoming.inputs.y
        @test g.inputs.x ≈ incoming.inputs.x
    end
end

# Found by the review of Q32 (Gemini Hydrogen, 2026-12-07)
@testset "LP-113 Q32 review" begin
    s = VPSDE(βmin = 0.1f0, βmax = 20f0)
    @testset "a parameter tree with only empty leaves" begin
        ad = DifferentiationInterface.SecondOrder(AutoForwardDiff(), AutoZygote())
        p = NoisePredictor(EnergyNetwork(Lux.Chain(LP113Quadratic{false}())), s; ad, input = (x, t) -> x)
        ps, st = LuxCore.setup(Xoshiro(113), p)
        @test ps == (layer_1 = NamedTuple(),)
        X, W = Float32[0.1 0.2; 0.4 0.5], ones(Float32, 2, 2)
        @test epsilon_vjp_params(p, X, 0.2f0, ps, st, W) === ps
        @test denoising_gradient(p, X, 0.2f0, W, ps, st)[2] === ps
        m = ImplicitDiffusion(p, field_nodes(Xoshiro(3), 2; levels = (0.2f0,), samples = 2))
        z₀, ρ = Float32[0.1, 0.2], zeros(Float32, 2)
        sol, _ = implicit_infer(m, z₀, ρ, ps, st)
        @test implicit_pullback(m, sol, z₀, ρ, ones(Float32, 2), ps, st).ps === ps
    end
    pm = NoisePredictor(GaussianMixtureEps(s, randn(Xoshiro(1), Float32, 2, 4); s = 0.3f0), s)
    ps, st = LuxCore.setup(Xoshiro(113), pm)
    X3 = randn(Xoshiro(2), Float32, 2, 3)
    @testset "a time matrix of the wrong width" for t in (Float32[0.1 0.2 0.3 0.4], Float32[0.1 0.2])
        @test_throws DimensionMismatch epsilon(pm, X3, t, ps, st)
        @test_throws DimensionMismatch epsilon_vjp_params(pm, X3, t, ps, st, X3)
    end
    @testset "an empty batch has the element type of a full one" begin
        p64 = NoisePredictor(GaussianMixtureEps(VPSDE(), randn(Xoshiro(1), 2, 4); s = 0.3), VPSDE())
        ps64, st64 = LuxCore.setup(Xoshiro(113), p64)
        for (X, W) in ((zeros(Float32, 2, 0), zeros(Float32, 2, 0)), (zeros(Float32, 2, 1), zeros(Float32, 2, 1)))
            @test eltype(first(epsilon(p64, X, 0.2, ps64, st64))) === Float64
            @test eltype(epsilon_vjp_params(p64, X, 0.2, ps64, st64, W).μ) === Float64
        end
        @test size(first(epsilon(p64, zeros(2, 0), 0.2, ps64, st64))) == (2, 0)
    end
end
