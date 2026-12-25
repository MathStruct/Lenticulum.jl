# F48: an orbit of answers as one answer, sent as Gaussians along it with the weight of its length.
#
# On (x, y, w), with s = x² + y²: exp(-U) = Σⱼ aⱼ exp(-(s - Rⱼ²)²/(8Rⱼ²sⱼ²) - (w - kⱼ - q(s - Rⱼ²))²/(2v²)) + a₀ exp(-s/(2s₀²) - w²/(2v²)),
# rings of radius Rⱼ and width sⱼ, and a single point.
struct RingEnergy <: LuxCore.AbstractLuxLayer
    α::Float64
    a::Vector{Float64}
    R::Vector{Float64}
    s::Vector{Float64}
    k::Vector{Float64}
    q::Float64
    v::Float64
    point::NTuple{2,Float64}          # a₀, s₀
end
LuxCore.initialparameters(::AbstractRNG, ::RingEnergy) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::RingEnergy) = NamedTuple()
function ring_terms(l, s, w)
    rings = map((a, R, d, k) -> log(a) - (s - R^2)^2 / (8 * R^2 * d^2) - (w - k - l.q * (s - R^2))^2 / (2 * l.v^2), l.a, l.R, l.s, l.k)
    return [rings; log(l.point[1]) - s / (2 * l.point[2]^2) - w^2 / (2 * l.v^2)]
end
function ring_energy(l, s, w)
    e = ring_terms(l, s, w)
    top = maximum(e)
    return -top - log(sum(exp.(e .- top)))
end
(l::RingEnergy)((x, _), ps, st) = (z = vec(x) ./ l.α; (ring_energy(l, z[1]^2 + z[2]^2, z[3]), st))

# 5(|x|²/c² - 1)² in the type of c
struct ScaledCircle{T} <: LuxCore.AbstractLuxLayer
    c::T
end
LuxCore.initialparameters(::AbstractRNG, ::ScaledCircle) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::ScaledCircle) = NamedTuple()
(l::ScaledCircle)((x, _), ps, st) = (5 * (sum(abs2, x) / l.c^2 - 1)^2, st)

@testset "F48: an orbit as an answer" begin
    O, U = Observed(), Unobserved()
    t = 0.05
    α, σ = alpha(SCHED, t), sigma(SCHED, t)
    node(n) = FieldNodes([t], zeros(n, 1), [1.0])
    quarter(n, i, j, f = 1.0) = (A = zeros(n, n); A[i, j] = -f; A[j, i] = f; A)
    moments(b) = (w = mixture_weights(b); μ = sum(w .* belief_mean.(b.components));
                  (μ, sum(w .* [belief_cov(c) + (belief_mean(c) - μ) * (belief_mean(c) - μ)' for c in b.components])))

    @testset "rings of random radius and a point against quadrature" begin
        rng = Xoshiro(481)
        for trial in 1:6
            l = RingEnergy(α, 0.5 .+ rand(rng, 2), [1.0, 2.2] .+ 0.2 .* rand(rng, 2), 0.05 .+ 0.05 .* rand(rng, 2), randn(rng, 2), 0.1randn(rng),
                           0.1, (20 * (0.5 + rand(rng)), 0.15))
            m = ImplicitDiffusion(NoisePredictor(EnergyNetwork(l), SCHED; ad = AutoForwardDiff()), node(3); λ = (α / σ)^2)
            ps, st = LuxCore.setup(Xoshiro(0), m.predictor)
            A = quarter(3, 1, 2, 0.5 + rand(rng))
            query = (m, zeros(3), zeros(3), ps, st)
            settings = (nstarts = 40, spread = 1.5, tol = 1e-10)
            roots, = implicit_roots(query...; settings..., generators = (A,))
            @test length(roots) == 3
            mix, = implicit_mixture(query...; settings..., generators = (A,))
            # exact masses and moments: dx dy = π ds, w is integrated on a grid
            ds, dw = 0.002, 0.02
            S, W = (ds / 2):ds:8.0, -4.5:dw:4.5
            P = [exp(-ring_energy(l, s, w)) for s in S, w in W]
            Z = π * ds * dw * sum(P)
            group(s) = s < 0.3 ? 3 : (s < 2.7 ? 1 : 2)
            exact = [π * ds * dw * sum(exp(ring_terms(l, s, w)[j]) for s in S, w in W) / Z for j in 1:3]     # by term, since the tails overlap
            where_ = [group(sum(abs2, belief_mean(c)[1:2])) for c in mix.components]
            weights = [sum(mixture_weights(mix)[where_ .== j]) for j in 1:3]
            @test weights ≈ exact rtol = 1e-3
            μ, C = moments(mix)
            @test norm(μ[1:2]) < 1e-10
            @test μ[3] ≈ sum(P * W) / sum(P) rtol = 0.01 atol = 0.003
            @test C[1, 1] ≈ C[2, 2] rtol = 1e-10
            @test C[1, 1] ≈ sum(S' * P) / sum(P) / 2 rtol = 0.01
            @test abs(C[1, 2]) < 1e-10
            # the density itself, on both rings, at angles between and on the centres
            density(x) = sum(w * exp(-(logdet(belief_cov(c)) + dot(x - belief_mean(c), belief_cov(c) \ (x - belief_mean(c))) + 3log(2π)) / 2)
                             for (w, c) in zip(mixture_weights(mix), mix.components))
            for j in 1:2, r in l.R[j] .+ l.s[j] .* (-1, 0, 1)
                φ = 2π * rand(rng)
                w = l.k[j] + l.q * (r^2 - l.R[j]^2)
                @test density([r * cos(φ), r * sin(φ), w]) ≈ exp(-ring_energy(l, r^2, w)) / Z rtol = 0.2
            end
            # one coordinate of the orbit
            part, = implicit_mixture(query...; settings..., generators = (A,), coords = [1])
            @test moments(part)[2][1] ≈ C[1, 1] rtol = 1e-10
        end
    end

    @testset "several frequencies: the orbit's length, moments and distance" begin
        A = quarter(5, 1, 2, 2.0) + quarter(5, 3, 4, 3.0)
        z = [1.0, 0.2, -0.3, 0.6, 0.4]
        u = A * z / norm(A * z)
        rng = Xoshiro(482)
        # a curvature that is flat along the orbit at z
        B = randn(rng, 5, 5)
        J = (I - u * u') * (B * B' + 20I) * (I - u * u')
        comps, logmass = VariationalDiffusion._orbit_components(J, A, z, 1:5, 1e-7)
        n = 20_000
        orbit = [exp(A * s) * z for s in (0:n) .* (2π / n)]
        len = sum(norm.(diff(orbit)))
        Q = nullspace(u')
        @test logmass ≈ log(len) - log(2π) / 2 - logdet(Q' * J * Q) / 2 rtol = 1e-6
        Σ = Q * inv(Q' * J * Q) * Q'
        average(f) = sum(f(exp(A * s)) for s in (0:63) .* (2π / 64)) / 64
        μ, C = moments(MixtureBelief(comps))
        @test μ ≈ average(R -> R * z) atol = 1e-10
        @test C ≈ average(R -> R * (z * z' + Σ) * R') - μ * μ' atol = 1e-10
        circle = VariationalDiffusion._circle(A, z, 1e-7)
        @test VariationalDiffusion._orbit_distance(circle, z, exp(1.234A) * z) < 1e-6
        y = randn(rng, 5)
        @test VariationalDiffusion._orbit_distance(circle, z, y) ≈ minimum(x -> norm(x - y), orbit) rtol = 1e-5
        # only the frequencies that move z count
        @test VariationalDiffusion._circle(A, [0, 0, 1.0, 0, 0], 1e-7).period ≈ 2π / 3
        @test_throws "does not close" VariationalDiffusion._circle(quarter(4, 1, 2) + quarter(4, 3, 4, sqrt(2)), ones(4), 1e-7)
    end

    @testset "in a graph: a sensor inserted and deleted, and a neighbour that reads the circle" begin
        pred = NoisePredictor(EnergyNetwork(CircleEnergy(α, 0.0)), SCHED; ad = AutoForwardDiff())
        λ = (α / σ)^2
        circle = DiffusionFactor((x = 1, y = 1), pred; prox = ImplicitProx(node(2); message = :mixture, evidence = :belief, λ, generators = [quarter(2, 1, 2)]))
        function graph(ey, ex = nothing)
            b = GraphBuilder()
            foreach(v -> variable!(b, v, 1), (:x, :y))
            factor!(b, :circle, circle); foreach(v -> connect!(b, :circle, v, v), (:x, :y))
            ey === nothing || (factor!(b, :sensor, PriorFactor(:y, ey, _ -> 0)); connect!(b, :sensor, :y, :y))
            ex === nothing || (factor!(b, :weak, PriorFactor(:x, ex, _ -> 0)); connect!(b, :weak, :x, :x))
            return build(b)
        end
        solve(g) = first(infer!(g, tree_schedule(g), LuxCore.setup(Xoshiro(0), g)...))
        grid = -3:0.01:3
        px = [exp(-5 * (x^2 + y^2 - 1)^2) for x in grid, y in grid]
        variance = sum(px .* grid .^ 2) / sum(px)
        q = solve(graph(nothing))
        for v in (:x, :y)
            μ, C = moments(q[v])
            @test abs(μ[1]) < 1e-6
            @test C[1] ≈ variance rtol = 0.05
        end
        # a second relation z = x + noise of variance ¼ reads the circle's message (F47)
        J = [4.0001 -4.0; -4.0 4.0]
        second = DiffusionFactor((x = 1, z = 1), NoisePredictor(EnergyNetwork(GaussianEnergy(α^2 .* inv(J))), SCHED; ad = AutoForwardDiff());
                                 prox = ImplicitProx(node(2); message = :mixture, evidence = :belief, λ, nstarts = 0))
        next, = Mycelium.factor_message(second, :z, Polarity((x = O, z = U)), (x = q[:x],), TrivialBelief(), LuxCore.setup(Xoshiro(0), second)...)
        @test moments(next)[2][1] ≈ moments(q[:x])[2][1] + 1 / 4 rtol = 1e-3
        # with a sensor the symmetry is broken, and the generator is left out by itself: two points
        q = solve(graph(Gaussian([0.5], [0.01;;])))
        @test length(q[:x].components) == 2
        @test sort([belief_mean(c)[1] for c in q[:x].components]) ≈ [-sqrt(0.75), sqrt(0.75)] atol = 0.02
        # A known limit (F50): evidence too weak to select a point still breaks the symmetry. The answers are then long
        # arcs, for which Laplace's approximation is wrong.
        weak = Gaussian([0.0], [10.0;;])
        joint = px .* [exp(-0.05 * x^2) for x in grid]
        q = solve(graph(nothing, weak))
        @test_broken isapprox(moments(q[:y])[2][1], sum(joint .* (grid .^ 2)') / sum(joint); rtol = 0.1)
    end

    @testset "in Float32 against Float64" begin
        function orbit(T, R)
            s = VPSDE(βmin = T(0.1), βmax = T(20))
            a, b = alpha(s, T(t)), sigma(s, T(t))
            # the circle's energy in the type T, scaled to the radius R
            pred = NoisePredictor(EnergyNetwork(ScaledCircle(a * T(R))), s; ad = AutoForwardDiff())
            f = DiffusionFactor((x = 1, y = 1), pred; prox = ImplicitProx(FieldNodes(T[t], zeros(T, 2, 1), T[1]);
                                message = :mixture, evidence = :belief, λ = (a / b)^2, generators = [quarter(2, 1, 2)]))
            return first(Mycelium.factor_message(f, :y, Polarity((x = O, y = U)), (x = GaussianBelief(T[0], T[0;;]),), TrivialBelief(),
                                                 LuxCore.setup(Xoshiro(0), f)...))
        end
        for R in (0.7, 1.0, 1.9)
            m, exact = orbit(Float32, R), orbit(Float64, R)
            @test length(m.components) == length(exact.components)
            @test eltype(m.logw) == eltype(first(m.components).Λ) == Float32
            @test moments(m)[1] ≈ moments(exact)[1] atol = 1e-4
            @test moments(m)[2] ≈ moments(exact)[2] rtol = 1e-3
        end
    end

    @testset "what is refused" begin
        @test_throws "message = :mixture" ImplicitProx(node(2); generators = [quarter(2, 1, 2)])
        @test_throws "DenseSolve" ImplicitProx(node(2); message = :mixture, linsolve = KrylovSolve(), generators = [quarter(2, 1, 2)])
        ball = ImplicitDiffusion(NoisePredictor(EnergyNetwork(CircleEnergy(α, 0.0)), SCHED; ad = AutoForwardDiff()), node(3); λ = (α / σ)^2)
        ps, st = LuxCore.setup(Xoshiro(0), ball.predictor)
        so3 = (quarter(3, 1, 2), quarter(3, 1, 3), quarter(3, 2, 3))
        @test_throws "generators move this answer" implicit_mixture(ball, [1.0, 0.1, 0.2], zeros(3), ps, st; generators = so3, nstarts = 1)
    end
end
