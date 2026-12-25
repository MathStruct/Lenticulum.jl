# Q54: a `DiffusionFactor` in Float32 with the default tolerance, against the same factor in Float64.
@testset "Q54: Float32 messages with the default tolerance" begin
    O, U = Observed(), Unobserved()
    p = Polarity((x = O, y = U))
    # the numbers of a message, mixtures ordered by mean, then by weight
    numbers(b::DiracBelief) = [b.value]
    numbers(b::GaussianBelief) = [belief_mean(b), belief_cov(b)]
    function numbers(b::MixtureBelief)
        w = mixture_weights(b)
        order = sortperm([(round(belief_mean(c)[1]; digits = 2), v) for (c, v) in zip(b.components, w)])
        order = filter(k -> w[k] > 1e-3, order)
        return [w[order], [belief_mean(b.components[k])[1] for k in order], [belief_cov(b.components[k])[1] for k in order]]
    end
    schedule(T) = VPSDE(βmin = T(0.1), βmax = T(20))
    mixture(T, μ) = GaussianMixtureEps(schedule(T), T.(μ); s = T(0.2))
    gaussian(T, m, v) = Gaussian(T[m], T[v;;])
    # T the type of the model, E of the evidence
    function message(T, E, μ, x, target, evidence, kind)
        f = DiffusionFactor((x = 1, y = 1), NoisePredictor(mixture(T, μ), schedule(T));
                            prox = ImplicitProx(FieldNodes(T[0.1], zeros(T, 2, 1), T[1]); message = kind, evidence))
        b = x isa Tuple ? gaussian(E, x...) : MixtureBelief([gaussian(E, m, v) for (m, v) in x[1]], x[2])
        ps, st = LuxCore.setup(Xoshiro(0), f)
        return first(Mycelium.factor_message(f, :y, p, (x = b,), gaussian(E, target...), ps, st))
    end
    floats(b::DiracBelief) = (eltype(b.value),)
    floats(b::GaussianBelief) = (eltype(b.η), eltype(b.Λ))
    floats(b::MixtureBelief) = (eltype(b.logw), floats(first(b.components))...)

    rng = Xoshiro(54)
    for trial in 1:4
        # y has two branches, the start 0 lies nearer to the lower one
        μ = [0.3randn(rng) 0.3randn(rng); -0.8-0.2rand(rng) 1.6+0.2rand(rng)]
        single, target = (0.3randn(rng), 0.1 + 0.2rand(rng)), (-0.3, 4.0)
        several = [[(0.5randn(rng), 0.1 + 0.2rand(rng)) for _ in 1:2], [0.4, 0.6]]     # Float64 weights on purpose
        for (evidence, kind, x) in ((:polarity, :point, single), (:polarity, :gaussian, single), (:polarity, :mixture, single),
                                    (:belief, :point, single), (:belief, :gaussian, single), (:belief, :mixture, single),
                                    (:belief, :mixture, several))
            exact = message(Float64, Float64, μ, x, target, evidence, kind)
            for T in (Float32, Float64)                                # a Float64 model with Float32 evidence as well
                m = message(T, Float32, μ, x, target, evidence, kind)
                a, b = numbers(m), numbers(exact)
                @test length.(a) == length.(b)
                @test all(isapprox.(a, b; atol = 2e-4))
                T === Float32 && @test all(==(Float32), floats(m))
            end
        end
    end

    @testset "ProxDM" begin
        rng = Xoshiro(55)
        for trial in 1:10
            μ, x = randn(rng, 2, 3), randn(rng)
            function solve(T, E)
                f = DiffusionFactor((x = 1, y = 1), NoisePredictor(mixture(T, μ), schedule(T)); prox = ProxDM(MixtureProx(mixture(T, μ))))
                ps, st = LuxCore.setup(Xoshiro(0), f)
                return first(implicit_solution(f, p, (x = DiracBelief(E[x]),), DiracBelief(E.([0.3])), ps, st))
            end
            exact = solve(Float64, Float64)
            @test exact.converged
            for T in (Float32, Float64)
                s = solve(T, Float32)
                @test s.converged && eltype(s.z) == Float32
                @test s.z ≈ exact.z atol = 1e-3
            end
        end
    end

    @testset "the tolerance" begin
        nodes = FieldNodes(Float32[0.1], zeros(Float32, 2, 1), Float32[1])
        @test ImplicitProx(nodes).tol === nothing && ImplicitProx(nodes; tol = 1e-5).tol === 1.0f-5
        @test ProxDM(nothing).tol === nothing && ProxDM(nothing; tol = 1e-7).tol === 1e-7
        m = ImplicitDiffusion(NoisePredictor(mixture(Float64, zeros(2, 1)), schedule(Float64)), FieldNodes([0.1], zeros(2, 1), [1.0]))
        ps = (μ = zeros(2, 1),)
        @test default_tolerance(m, zeros(2), ps) == 1e-9
        @test default_tolerance(m, zeros(Float32, 2), ps) ≈ 30eps(Float32)
    end
end
