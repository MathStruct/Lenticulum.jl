# F50: evidence of every strength on a circle whose symmetry is known, against quadrature. Weak evidence leaves long
# arcs of answers, for which Laplace's approximation at their centre is wrong.
struct StiffCircle{T} <: LuxCore.AbstractLuxLayer
    α::T
    k::T
end
LuxCore.initialparameters(::AbstractRNG, ::StiffCircle) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::StiffCircle) = NamedTuple()
(l::StiffCircle)((x, _), ps, st) = (l.k * (sum(abs2, x) / l.α^2 - 1)^2, st)

@testset "F50: weak evidence on an orbit" begin
    O, U = Observed(), Unobserved()
    t = 0.05
    generator = [0.0 -1.0; 1.0 0.0]
    moments(b::MixtureBelief) = (w = mixture_weights(b); m = [belief_mean(c)[1] for c in b.components]; v = [belief_cov(c)[1] for c in b.components];
                                 μ = sum(w .* m); (μ, sum(w .* (v .+ (m .- μ) .^ 2))))
    # exp(-k(|z|² - 1)²): width 1/√(8k) across
    grid = -2.5:0.01:2.5
    circle(k) = [exp(-k * (x^2 + y^2 - 1)^2) for x in grid, y in grid]
    function moments(P::Matrix, dim)
        p = vec(sum(P; dims = 3 - dim)) ./ sum(P)
        μ = sum(p .* grid)
        return (μ, sum(p .* (grid .- μ) .^ 2))
    end
    normal(m, w) = exp.(-w .* (grid .- m) .^ 2 ./ 2)
    function factor(T, k; generators = [generator])
        s = VPSDE(βmin = T(0.1), βmax = T(20))
        a, b = alpha(s, T(t)), sigma(s, T(t))
        pred = NoisePredictor(EnergyNetwork(StiffCircle(a, T(k))), s; ad = AutoForwardDiff())
        return DiffusionFactor((x = 1, y = 1), pred; prox = ImplicitProx(FieldNodes(T[t], zeros(T, 2, 1), T[1]);
                               message = :mixture, evidence = :belief, λ = (a / b)^2, generators))
    end
    gaussian(T, m, w) = GaussianBelief(T[w * m], T[w;;])
    function run(T, k, x, y; kwargs...)
        f = factor(T, k; kwargs...)
        ps, st = LuxCore.setup(Xoshiro(0), f)
        p, inputs = Polarity((x = O, y = U)), (x = gaussian(T, x...),)
        msg, = Mycelium.factor_message(f, :y, p, inputs, gaussian(T, y...), ps, st)
        post, = LenticulumCore.invert(first(LenticulumCore.assemble(f, p, ps, st)), gaussian(T, y...), inputs, ps, st)
        return msg, post
    end

    rng = Xoshiro(50)
    @testset "x with precision $w" for w in (0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0)
        # m = 1 and 1.05 touch the circle, where even sharp evidence leaves an arc
        for m in (0.0, 1.0, 1.05, -1.2 + 2.4rand(rng), -1.2 + 2.4rand(rng))
            k, y = 5 + 15rand(rng), (0.5randn(rng), 0.5rand(rng))
            P = circle(k) .* normal(m, w)
            msg, post = run(Float64, k, (m, w), y)
            for (b, Q) in ((msg, P), (post, P .* normal(y...)'))
                (μ, v), (μe, ve) = moments(b), moments(Q, 2)
                @test μ ≈ μe atol = 0.05
                @test v ≈ ve rtol = 0.1
            end
            msg32, = run(Float32, k, (m, w), y)
            @test eltype(msg32.logw) == Float32
            @test moments(msg32)[2] ≈ moments(msg)[2] rtol = 1e-2
        end
    end
    @testset "without the generator the same query is wrong, without a warning" begin
        ve = moments(circle(5.0) .* normal(0.0, 0.1), 2)[2]
        @test moments(run(Float64, 5.0, (0.0, 0.1), (0.0, 0.0); generators = [])[1])[2] > 1.5ve
        @test moments(run(Float64, 5.0, (0.0, 0.1), (0.0, 0.0))[1])[2] ≈ ve rtol = 0.05
    end

    @testset "a Gaussian times evidence" begin
        A = randn(rng, 4, 4)
        Σ, μ, ρ, z = A * A' + I, randn(rng, 4), [0.7, 0.01], randn(rng, 2)
        b, logmass = VariationalDiffusion._times_evidence(Gaussian(μ, Σ), [2, 4], z, ρ, [4, 1])
        D = zeros(4); D[[2, 4]] .= ρ .^ 2
        c = zeros(4); c[[2, 4]] .= z
        C = inv(inv(Σ) + Diagonal(D))
        m = C * (Σ \ μ + D .* c)
        @test belief_mean(b) ≈ m[[4, 1]] && belief_cov(b) ≈ C[[4, 1], [4, 1]]
        @test logmass ≈ (logdet(C) - logdet(Σ) + dot(m, C \ m) - dot(μ, Σ \ μ) - sum(D .* c .^ 2)) / 2
    end
end
