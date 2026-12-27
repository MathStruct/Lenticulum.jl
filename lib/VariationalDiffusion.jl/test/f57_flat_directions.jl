# F57: answers that can move in a direction that no generator gives. The curvature there is zero up to rounding, of either sign.
#
# k(|x|² - 1)² + q(x₁² + x₂² - x₃² - x₄²)²/4: a sphere in four dimensions for q = 0, a torus for q > 0; and a single point at 0 of depth c.
struct BallEnergy{T} <: LuxCore.AbstractLuxLayer
    α::T
    k::T
    q::T
    c::T
end
LuxCore.initialparameters(::AbstractRNG, ::BallEnergy) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::BallEnergy) = NamedTuple()
function (l::BallEnergy)((x, _), ps, st)
    z = vec(x) ./ l.α
    s = sum(abs2, z)
    shell = -l.k * (s - 1)^2 - l.q * (z[1]^2 + z[2]^2 - z[3]^2 - z[4]^2)^2 / 4
    iszero(l.c) && return (-shell, st)
    point = log(l.c) - 50 * s
    top = max(shell, point)
    return (-top - log(exp(shell - top) + exp(point - top)), st)
end

# Two circles with the radii 1 and r and further coordinates fixed at h, rotated by Q. All directions across the circles have a similar curvature.
struct CirclesEnergy{T,M<:AbstractMatrix{T}} <: LuxCore.AbstractLuxLayer
    α::T
    r::T
    h::T
    Q::M
end
LuxCore.initialparameters(::AbstractRNG, ::CirclesEnergy) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::CirclesEnergy) = NamedTuple()
function (l::CirclesEnergy)((x, _), ps, st)
    y = l.Q' * (vec(x) ./ l.α)
    return (5 * ((y[1]^2 + y[2]^2 - 1)^2 + (y[3]^2 + y[4]^2 - l.r^2)^2 / l.r^2 + sum(v -> 4 * (v - l.h)^2, y[5:end])), st)
end

@testset "F57: a flat direction without a generator, $T" for T in (Float64, Float32)
    s = VPSDE(βmin = T(0.1), βmax = T(20))
    t = T(0.05)
    a, b = alpha(s, t), sigma(s, t)
    turn(i, j) = (A = zeros(T, 4, 4); A[i, j] = -1; A[j, i] = 1; A)
    torus = (turn(1, 2), turn(3, 4))
    relation(k, q, c = 0) = ImplicitDiffusion(NoisePredictor(EnergyNetwork(BallEnergy{T}(a, k, q, c)), s; ad = AutoForwardDiff()), FieldNodes(T[t], zeros(T, 4, 1), T[1]);
                                              λ = (a / b)^2)
    query(m; kwargs...) = implicit_mixture(m, zeros(T, 4), zeros(T, 4), NamedTuple(), LuxCore.initialstates(Xoshiro(0), m.predictor); spread = 0.7, kwargs...)

    # whatever the start, so whatever the sign of the rounding; with the library's tolerance and a loose one
    @testset "always refused, k = $k, seed $seed" for k in (5, 100), seed in 1:8
        for generators in (torus, torus[1:1]), settings in ((;), (; tol = T(1e-4)))
            # or no start converges, which depends on the rounding of the processor
            @test_throws r"no generator gives|no stable answer found" query(relation(k, 0); generators, nstarts = 1, rng = Xoshiro(seed), settings...)
        end
    end
    # the curvature of the forgotten circle is |Br|/|Bz| with |Bz| its own radius, not that of the whole answer
    @testset "a forgotten circle of radius $r beside coordinates at $h" for (r, h) in ((0.5, 1), (0.1, 1), (0.1, 5)), settings in ((;), (; tol = T(1e-4)))
        for seed in 1:20
            rng = Xoshiro(seed)
            d = rand(rng, 5:6)
            Q = Matrix(qr(randn(rng, T, d, d)).Q)
            m = ImplicitDiffusion(NoisePredictor(EnergyNetwork(CirclesEnergy{T,Matrix{T}}(a, r, h, Q)), s; ad = AutoForwardDiff()), FieldNodes(T[t], zeros(T, d, 1), T[1]);
                                  λ = (a / b)^2)
            circle(i, j) = (A = zeros(T, d, d); A[i, j] = -1; A[j, i] = 1; Q * A * Q')
            start = a .* (Q * T[1.1; 0; 1.1r; 0.1r; fill(h, d - 4)])
            ask(generators) = first(implicit_mixture(m, start, zeros(T, d), NamedTuple(), LuxCore.initialstates(Xoshiro(0), m.predictor); generators, nstarts = 0, settings...))
            @test_throws "no generator gives" ask((circle(1, 2),))
            seed <= 3 && @test ask((circle(1, 2), circle(3, 4))) isa LenticulumCore.MixtureBelief
        end
    end
    @testset "also beside another answer" begin
        # without the sphere's rotations its answers must not be dropped in silence
        @test_throws "no generator gives" query(relation(5, 0, 2); generators = torus, nstarts = 12)
    end
    @testset "matrix-free" begin
        m = relation(5, 0)
        @test_throws "no generator gives" implicit_roots(m, zeros(T, 4), zeros(T, 4), NamedTuple(), LuxCore.initialstates(Xoshiro(0), m.predictor);
                                                         generators = torus, nstarts = 2, spread = 0.7, linsolve = KrylovSolve())
    end
    @testset "a weak curvature is no flat direction, q = $q" for q in (T == Float64 ? (1e-6, 1e-3, 1) : (1e-2, 1))
        m = relation(5, q)
        roots, = implicit_roots(m, zeros(T, 4), zeros(T, 4), NamedTuple(), LuxCore.initialstates(Xoshiro(0), m.predictor); generators = torus, nstarts = 6, spread = 0.7)
        @test length(roots) >= 1
        @test all(r -> r.stable, roots)
    end
    @testset "evidence of precision $w that is too weak to be seen" for w in (1e-10, 1e-6, 1e-3)
        f = DiffusionFactor((x = 1, y = 3), relation(5, 5).predictor; prox = ImplicitProx(FieldNodes(T[t], zeros(T, 4, 1), T[1]); message = :mixture,
                            evidence = :belief, λ = (a / b)^2, generators = collect(torus)))
        ps, st = LuxCore.setup(Xoshiro(0), f)
        x = GaussianBelief(T[w * 0.6], T[w;;])
        out, = Mycelium.factor_message(f, :y, Polarity((x = Observed(), y = Unobserved())), (x = x,), TrivialBelief(), ps, st)
        free, = Mycelium.factor_message(f, :y, Polarity((x = Observed(), y = Unobserved())), (x = GaussianBelief(T[0], T[0;;]),), TrivialBelief(), ps, st)
        spread(b) = (v = mixture_weights(b); μ = sum(v .* belief_mean.(b.components)); sum(v .* [belief_cov(c) + (belief_mean(c) - μ) * (belief_mean(c) - μ)' for c in b.components]))
        @test spread(out) ≈ spread(free) rtol = 1e-2
    end
end
