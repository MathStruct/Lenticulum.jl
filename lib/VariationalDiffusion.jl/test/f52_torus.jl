# F52: a torus of answers, the orbit of rotations that commute, as one answer.
#
# On (x, y) in R² × R² with s = |x|², t = |y|²: tori of radii (Rⱼ, Qⱼ) with widths dⱼ and a coupling of the two radii, and a single point.
struct TorusEnergy <: LuxCore.AbstractLuxLayer
    α::Float64
    a::Vector{Float64}
    R::Vector{Float64}
    Q::Vector{Float64}
    d::Vector{Float64}
    c::Float64
    point::NTuple{2,Float64}
end
LuxCore.initialparameters(::AbstractRNG, ::TorusEnergy) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::TorusEnergy) = NamedTuple()
function torus_terms(l, s, t)
    tori = map(l.a, l.R, l.Q, l.d) do a, R, Q, d
        u, v = (s - R^2) / (2R * d), (t - Q^2) / (2Q * d)
        log(a) - (u^2 + v^2 + 2 * l.c * u * v) / 2
    end
    return [tori; log(l.point[1]) - (s + t) / (2 * l.point[2]^2)]
end
torus_energy(l, s, t) = (e = torus_terms(l, s, t); top = maximum(e); -top - log(sum(exp.(e .- top))))
(l::TorusEnergy)((x, _), ps, st) = (z = vec(x) ./ l.α; (torus_energy(l, z[1]^2 + z[2]^2, z[3]^2 + z[4]^2), st))

# k(|x|² - 1)² + k(|y|² - q²)², in the type of k
struct StiffTorus{T} <: LuxCore.AbstractLuxLayer
    α::T
    k::T
    q::T
end
LuxCore.initialparameters(::AbstractRNG, ::StiffTorus) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::StiffTorus) = NamedTuple()
(l::StiffTorus)((x, _), ps, st) = (z = vec(x) ./ l.α; (l.k * (z[1]^2 + z[2]^2 - 1)^2 + l.k * (z[3]^2 + z[4]^2 - l.q^2)^2, st))

@testset "F52: a torus as an answer" begin
    VD = VariationalDiffusion
    O, U = Observed(), Unobserved()
    t₀ = 0.05
    α, σ = alpha(SCHED, t₀), sigma(SCHED, t₀)
    turn(n, i, j, f = 1.0) = (A = zeros(n, n); A[i, j] = -f; A[j, i] = f; A)
    function mixed(rng, Ls)
        r = length(Ls)
        C = randn(rng, r, r) + 2I
        return ntuple(i -> sum(C[i, j] * Ls[j] for j in 1:r), r)
    end
    function moments(b)
        w = mixture_weights(b)
        μ = sum(w .* belief_mean.(b.components))
        return (μ, sum(w .* [belief_cov(c) + (belief_mean(c) - μ) * (belief_mean(c) - μ)' for c in b.components]))
    end

    @testset "two tori of random radii and a point against quadrature, trial $trial" for trial in 1:3
        rng = Xoshiro(520 + trial)
        l = TorusEnergy(α, 0.5 .+ rand(rng, 2), [1.0, 2.0] .+ 0.2 .* rand(rng, 2), [1.8, 0.9] .+ 0.2 .* rand(rng, 2), 0.06 .+ 0.05 .* rand(rng, 2), 0.6rand(rng) - 0.3,
                        (300 * (0.5 + rand(rng)), 0.15))
        m = ImplicitDiffusion(NoisePredictor(EnergyNetwork(l), SCHED; ad = AutoForwardDiff()), FieldNodes([t₀], zeros(4, 1), [1.0]); λ = (α / σ)^2)
        ps, st = LuxCore.setup(Xoshiro(0), m.predictor)
        query = (m, zeros(4), zeros(4), ps, st)
        settings = (nstarts = 40, spread = 1.5, tol = 1e-10, generators = mixed(rng, (turn(4, 1, 2), turn(4, 3, 4))))
        roots, = implicit_roots(query...; settings...)
        @test length(roots) == 3
        mix, = implicit_mixture(query...; settings...)
        # dx dy = π² ds dt
        h = 0.01
        G = (h / 2):h:8.0
        P = [exp(-torus_energy(l, s, t)) for s in G, t in G]
        exact = [sum(exp(torus_terms(l, s, t)[j]) for s in G, t in G) for j in 1:3] ./ sum(P)
        where_ = [(μ = belief_mean(c); s = sum(abs2, μ[1:2]); t = sum(abs2, μ[3:4]); s + t < 0.6 ? 3 : s < t ? 1 : 2) for c in mix.components]
        for j in 1:3
            @test sum(mixture_weights(mix)[where_ .== j]) ≈ exact[j] rtol = 0.01
        end
        μ, C = moments(mix)
        @test norm(μ) < 1e-8
        a, b = sum(G' * P) / sum(P) / 2, sum(P * G) / sum(P) / 2
        @test C ≈ Diagonal([a, a, b, b]) rtol = 0.01
        density(x) = sum(w * exp(-(logdet(belief_cov(c)) + dot(x - belief_mean(c), belief_cov(c) \ (x - belief_mean(c))) + 4log(2π)) / 2)
                         for (w, c) in zip(mixture_weights(mix), mix.components))
        for j in 1:2, k in 1:4
            r, q = l.R[j] + l.d[j] * randn(rng) / 2, l.Q[j] + l.d[j] * randn(rng) / 2
            x = [r .* sincos(2π * rand(rng))...; q .* sincos(2π * rand(rng))...]
            @test density(x) ≈ exp(-torus_energy(l, r^2, q^2)) / (π^2 * h^2 * sum(P)) rtol = 0.2
        end
        part, = implicit_mixture(query...; settings..., coords = [3])
        @test moments(part)[2][1] ≈ C[3, 3] rtol = 1e-8
    end

    @testset "area, moments and distance, $name" for (name, Ls, z, turns) in (
        ("two circles", (turn(5, 1, 2), turn(5, 3, 4)), [1.0, 0.2, -0.3, 0.6, 0.4], 1),
        # frequencies (1,1) and (1,-1): the angles (π, π) give z again, so [0, 2π)² covers the orbit twice
        ("a skew lattice", (turn(4, 1, 2) + turn(4, 3, 4), turn(4, 1, 2) - turn(4, 3, 4)), [1.0, 0.2, -0.3, 0.6], 2),
        ("a third pair with the sum", (turn(6, 1, 2) + turn(6, 5, 6), turn(6, 3, 4) + 2turn(6, 5, 6)), [1.0, 0.2, -0.3, 0.6, 0.5, 0.1], 1),
        ("frequencies 2 and 3 only", (turn(4, 1, 2, 2.0), turn(4, 3, 4, 3.0)), [1.0, 0.2, -0.3, 0.6], 6),
        ("three circles", (turn(6, 1, 2), turn(6, 3, 4), turn(6, 5, 6)), [1.0, 0.2, -0.3, 0.6, 0.5, 0.1], 1))
        n, r, rng = length(z), length(Ls), Xoshiro(529)
        orbit = VD._orbit_of(z, trues(n), Matrix{Float64}[mixed(rng, Ls)...], 1e-7)
        @test orbit isa VD._Torus
        @test length(orbit.A) == r
        D = reduce(hcat, [A * z for A in Ls])
        T = svd(D).U
        B = randn(rng, n, n)
        J = (I - T * T') * (B * B' + 20I) * (I - T * T')
        comps, logmass, logw = VD._orbit_components(J, orbit, z, 1:n)
        @test sum(exp.(logw)) ≈ 1
        # the surface has the same √det of its metric everywhere
        area = (2π)^r * sqrt(det(D' * D)) / turns
        Q = nullspace(T')
        @test logmass ≈ log(area) - r * log(2π) / 2 - logdet(Symmetric(Q' * J * Q)) / 2 rtol = 1e-8
        # averages over the group: all frequencies are at most 3, so 8 steps are exact for second moments
        steps = (0:7) .* (2π / 8)
        group = r == 2 ? [exp(a * Ls[1]) * exp(b * Ls[2]) for a in steps for b in steps] :
                [exp(a * Ls[1]) * exp(b * Ls[2]) * exp(c * Ls[3]) for a in steps for b in steps for c in steps]
        Σ = Q * inv(Symmetric(Q' * J * Q)) * Q'
        μ, C = moments(MixtureBelief(Val(:log), comps, logw))
        @test μ ≈ mean(G * z for G in group) atol = 1e-9
        @test C ≈ mean(G * (z * z' + Σ) * G' for G in group) - μ * μ' atol = 1e-9 * n
        for _ in 1:5
            G = exp(sum(3randn(rng) .* L for L in Ls))
            @test VD._orbit_distance(orbit, z, G * z) < 1e-6
            y = randn(rng, n)
            if name != "a third pair with the sum"
                # each pair of coordinates turns freely, so the distance is that of the radii
                pairs = [2k-1:2k for k in 1:r]
                near = sqrt(sum(p -> (norm(y[p]) - norm(z[p]))^2, pairs) + sum(abs2, (y .- z)[(2r + 1):end]))
                @test VD._orbit_distance(orbit, z, y) ≈ near rtol = 1e-6
            else
                fine = 240
                Es = [[exp(a * L) for a in (0:(fine - 1)) .* (2π / fine)] for L in Ls]
                near = minimum(norm(A * w - y) for w in [B * z for B in Es[2]], A in Es[1])
                @test near - 1e-2 < VD._orbit_distance(orbit, z, y) <= near + 1e-10
            end
        end
    end

    # Whole frequencies N in a random basis: [0, 2π)ʳ covers the orbit as often as the greatest common divisor of the r×r minors says. In Float32 the tolerance
    # of the orbits is 0.0035, and its root is too coarse for the lattice: it took 107 of 488 such tori for a wrong one without a warning.
    @testset "how often full turns cover the orbit, $T" for T in (Float64, Float32)
        for (N, cover) in (([3 1 3 2; -3 0 2 0], 1), ([-3 -2 -1; -2 3 3], 1), ([1 0 0 1; 0 1 0 1; 0 0 2 1], 1), ([1 1; 1 -1], 2), ([2 0 2; 0 3 3], 6))
            r, m = size(N)
            rng = Xoshiro(530)
            Ls = [sum(turn(2m, 2j - 1, 2j, Float64(N[i, j])) for j in 1:m) for i in 1:r]
            z = 0.3 .+ rand(rng, 2m)
            torus = VD._torus(Matrix{T}[T.(A) for A in mixed(rng, Ls)], T.(z), 10 * sqrt(eps(T)))
            volume(As, x) = (D = reduce(hcat, [A * x for A in As]); sqrt(det(Float64.(D' * D))))
            @test volume(torus.A, T.(z)) ≈ volume(Ls, z) / cover rtol = 1e-3
        end
    end

    @testset "a factor with evidence of precision $w on a torus" for w in (0.0, 0.1, 10.0)
        for T in (Float64, Float32)
            s = VPSDE(βmin = T(0.1), βmax = T(20))
            a, b, k, q = alpha(s, T(t₀)), sigma(s, T(t₀)), T(12), T(0.8)
            pred = NoisePredictor(EnergyNetwork(StiffTorus(a, k, q)), s; ad = AutoForwardDiff())
            f = DiffusionFactor((x = 1, y = 3), pred; prox = ImplicitProx(FieldNodes(T[t₀], zeros(T, 4, 1), T[1]); message = :mixture,
                                evidence = :belief, λ = (a / b)^2, generators = map(A -> T.(A), (turn(4, 1, 2), turn(4, 3, 4)))))
            ps, st = LuxCore.setup(Xoshiro(0), f)
            x = GaussianBelief(T[w * 0.6], T[w;;])
            out, = Mycelium.factor_message(f, :y, Polarity((x = O, y = U)), (x = x,), TrivialBelief(), ps, st)
            # x and y₁ share a circle, y₂ and y₃ the other one
            g = -1.8:0.02:1.8
            P = [exp(-k * (u^2 + v^2 - 1)^2 - w * (u - 0.6)^2 / 2) for u in g, v in g]
            R = [exp(-k * (u^2 + v^2 - q^2)^2) for u in g, v in g]
            μ, C = moments(out)
            @test eltype(μ) == T
            @test norm(μ) < 1e-3
            @test C[1, 1] ≈ sum(P * g .^ 2) / sum(P) rtol = 0.1
            @test C[2, 2] ≈ sum(R * g .^ 2) / sum(R) rtol = 0.1
            @test C[3, 3] ≈ C[2, 2] rtol = 1e-3
        end
    end

    @testset "what is refused" begin
        two(f) = Matrix{Float64}[turn(6, 1, 2) + turn(6, 5, 6, f), turn(6, 3, 4)]
        @test_throws "does not close" VD._orbit_of(ones(6), trues(6), two(sqrt(2)), 1e-7)
        @test VD._orbit_of(ones(6), trues(6), two(1.5), 1e-7) isa VD._Torus
        # A known limit: the answers are a sphere in four dimensions, and the torus through one of them leaves a flat direction. Whether that is
        # noticed is decided by rounding; it should always throw (`orbits.md` §6).
        ball = ImplicitDiffusion(NoisePredictor(EnergyNetwork(StiffSphere(α, 5.0)), SCHED; ad = AutoForwardDiff()), FieldNodes([t₀], zeros(4, 1), [1.0]); λ = (α / σ)^2)
        ps, st = LuxCore.setup(Xoshiro(0), ball.predictor)
        @test_broken try
            implicit_mixture(ball, [1.0, 0.1, 0.2, 0.5], zeros(4), ps, st; generators = (turn(4, 1, 2), turn(4, 3, 4)), nstarts = 1)
            false
        catch e
            e isa ArgumentError
        end
    end
end
