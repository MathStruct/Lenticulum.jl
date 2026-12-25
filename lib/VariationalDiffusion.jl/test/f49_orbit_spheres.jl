# F49: a sphere of answers, the orbit of the rotations of space, as one answer.
#
# On (x, w) with x in R³ and s = |x|²: shells of radius Rⱼ and width dⱼ with w near kⱼ + q(s - Rⱼ²), and a single point.
struct ShellEnergy <: LuxCore.AbstractLuxLayer
    α::Float64
    a::Vector{Float64}
    R::Vector{Float64}
    d::Vector{Float64}
    k::Vector{Float64}
    q::Float64
    v::Float64
    point::NTuple{2,Float64}
end
LuxCore.initialparameters(::AbstractRNG, ::ShellEnergy) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::ShellEnergy) = NamedTuple()
function shell_terms(l, s, w)
    shells = map((a, R, d, k) -> log(a) - (s - R^2)^2 / (8 * R^2 * d^2) - (w - k - l.q * (s - R^2))^2 / (2 * l.v^2), l.a, l.R, l.d, l.k)
    return [shells; log(l.point[1]) - s / (2 * l.point[2]^2) - w^2 / (2 * l.v^2)]
end
shell_energy(l, s, w) = (e = shell_terms(l, s, w); top = maximum(e); -top - log(sum(exp.(e .- top))))
(l::ShellEnergy)((x, _), ps, st) = (z = vec(x) ./ l.α; (shell_energy(l, z[1]^2 + z[2]^2 + z[3]^2, z[4]), st))

# k(|x|²/α² - 1)² in the type of k, for any dimension
struct StiffSphere{T} <: LuxCore.AbstractLuxLayer
    α::T
    k::T
end
LuxCore.initialparameters(::AbstractRNG, ::StiffSphere) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::StiffSphere) = NamedTuple()
(l::StiffSphere)((x, _), ps, st) = (l.k * (sum(abs2, x) / l.α^2 - 1)^2, st)

@testset "F49: a sphere as an answer" begin
    VD = VariationalDiffusion
    O, U = Observed(), Unobserved()
    t = 0.05
    α, σ = alpha(SCHED, t), sigma(SCHED, t)
    node(n) = FieldNodes([t], zeros(n, 1), [1.0])
    turn(n, i, j) = (A = zeros(n, n); A[i, j] = -1; A[j, i] = 1; A)
    space(n) = (turn(n, 2, 3), turn(n, 3, 1), turn(n, 1, 2))
    # the same rotations, given by mixed and scaled generators
    function mixed(rng, Ls)
        C = randn(rng, 3, 3) + 2I
        return ntuple(i -> sum(C[i, j] * Ls[j] for j in 1:3), 3)
    end
    function moments(b)
        w = mixture_weights(b)
        μ = sum(w .* belief_mean.(b.components))
        return (μ, sum(w .* [belief_cov(c) + (belief_mean(c) - μ) * (belief_mean(c) - μ)' for c in b.components]))
    end

    @testset "shells of random radius and a point against quadrature" begin
        rng = Xoshiro(491)
        for trial in 1:4
            l = ShellEnergy(α, 0.5 .+ rand(rng, 2), [1.0, 2.2] .+ 0.2 .* rand(rng, 2), 0.05 .+ 0.05 .* rand(rng, 2), randn(rng, 2), 0.1randn(rng), 0.1,
                            (100 * (0.5 + rand(rng)), 0.15))
            m = ImplicitDiffusion(NoisePredictor(EnergyNetwork(l), SCHED; ad = AutoForwardDiff()), node(4); λ = (α / σ)^2)
            ps, st = LuxCore.setup(Xoshiro(0), m.predictor)
            query = (m, zeros(4), zeros(4), ps, st)
            settings = (nstarts = 40, spread = 1.5, tol = 1e-10, generators = mixed(rng, space(4)))
            roots, = implicit_roots(query...; settings...)
            @test length(roots) == 3
            mix, = implicit_mixture(query...; settings...)
            # dx = 2π √s ds; w on a grid
            ds, dw = 0.002, 0.02
            S, W = (ds / 2):ds:8.5, -4.5:dw:4.5
            P = [sqrt(s) * exp(-shell_energy(l, s, w)) for s in S, w in W]
            Z = 2π * ds * dw * sum(P)
            exact = [2π * ds * dw * sum(sqrt(s) * exp(shell_terms(l, s, w)[j]) for s in S, w in W) / Z for j in 1:3]
            where_ = [(s = sum(abs2, belief_mean(c)[1:3]); s < 0.3 ? 3 : s < 2.7 ? 1 : 2) for c in mix.components]
            for j in 1:3
                # to second order the mass of a shell has the further factor 1 + (d/R)²/2 at most
                @test sum(mixture_weights(mix)[where_ .== j]) ≈ exact[j] rtol = 0.01
            end
            μ, C = moments(mix)
            @test norm(μ[1:3]) < 1e-8
            @test C[1:3, 1:3] ≈ C[1, 1] * I rtol = 1e-8
            @test C[1, 1] ≈ sum(S' * P) / sum(P) / 3 rtol = 0.01
            @test norm(C[1:3, 4]) < 1e-8
            @test μ[4] ≈ sum(P * W) / sum(P) rtol = 0.01 atol = 0.005
            # the density itself, in directions between and on the centres, and at the poles
            density(x) = sum(w * exp(-(logdet(belief_cov(c)) + dot(x - belief_mean(c), belief_cov(c) \ (x - belief_mean(c))) + 4log(2π)) / 2)
                             for (w, c) in zip(mixture_weights(mix), mix.components))
            for j in 1:2, r in l.R[j] .+ l.d[j] .* (-1, 0, 1), k in 1:4
                n = normalize(randn(rng, 3))
                w = l.k[j] + l.q * (r^2 - l.R[j]^2)
                @test density([r * n; w]) ≈ exp(-shell_energy(l, r^2, w)) / Z rtol = 0.25
            end
            part, = implicit_mixture(query...; settings..., coords = [1])
            @test moments(part)[2][1] ≈ C[1, 1] rtol = 1e-8
        end
    end

    # the rotations acting on symmetric traceless matrices, in an orthonormal basis: spin 2
    basis = [[0 1 0; 1 0 0; 0 0 0], [0 0 1; 0 0 0; 1 0 0], [0 0 0; 0 0 1; 0 1 0], [1 0 0; 0 -1 0; 0 0 0], [1 0 0; 0 1 0; 0 0 -2]]
    basis = [B / norm(B) for B in basis]
    spin2(L) = [dot(B, L * C - C * L) for B in basis, C in basis]
    @testset "area, moments and distance, $name" for (name, Ls, z, half) in (
        ("a vector", space(3), [0.3, -1.0, 0.5], false),
        ("two parallel vectors and a scalar", map((A) -> [A zeros(3, 4); zeros(3, 3) A zeros(3); zeros(1, 7)], space(3)), [0.3, -1, 0.5, 0.6, -2, 1, 0.7], false),
        ("a uniaxial matrix", map(spin2, space(3)), (n = normalize([1.0, 2, -1]); [dot(B, n * n') for B in basis]), true),
        ("a uniaxial matrix and its vector", map(A -> [spin2(A) zeros(5, 3); zeros(3, 5) A], space(3)),
         (n = normalize([1.0, 2, -1]); [[dot(B, n * n') for B in basis]; 0.5n]), false))
        n, rng = length(z), Xoshiro(492)
        orbit = VD._orbit_of(z, trues(n), Matrix{Float64}[mixed(rng, Ls)...], 1e-7)
        @test orbit isa VD._Sphere
        @test orbit.half == half
        # a curvature with the symmetry of z: the group average of a random one, made flat along the orbit
        keeps = nullspace(reduce(hcat, [A * z for A in Ls]))
        axis = sum(keeps[i, 1] * Ls[i] for i in 1:3)
        B = randn(rng, n, n)
        J₀ = sum(exp(s * axis) * (B * B' + 20I) * exp(s * axis)' for s in (0:15) .* (2π / 16)) ./ 16
        T = svd(reduce(hcat, [A * z for A in Ls])).U[:, 1:2]
        J = Symmetric((I - T * T') * J₀ * (I - T * T'))
        comps, logmass, logw = VD._orbit_components(Matrix(J), orbit, z, 1:n, 1e-7)
        @test sum(exp.(logw)) ≈ 1
        # the area from the surface over angles, with the third axis fixed
        g(θ, φ) = exp(φ * Ls[3]) * exp(θ * Ls[1])
        zₚ = exp(-0.0 * Ls[1]) * z
        at = (a = [Ls[1] * z Ls[2] * z Ls[3] * z]; nullspace(a)[:, 1])
        R = exp(acos(clamp(at[3] / norm(at), -1, 1)) * (at[2] * Ls[1] - at[1] * Ls[2]) / max(norm(at[1:2]), 1e-12))
        zₚ = R * z                                              # moved so that the third axis keeps it
        @test norm(Ls[3] * zₚ) < 1e-6
        h, N = 1e-4, 400
        area = sum(1:N) do i
            θ = (i - 0.5) * π / N
            a, b = (g(θ + h, 0) - g(θ - h, 0)) * zₚ / 2h, (g(θ, h) - g(θ, -h)) * zₚ / 2h
            2π * π / N * sqrt(max(dot(a, a) * dot(b, b) - dot(a, b)^2, 0))
        end / (half ? 2 : 1)
        Q = nullspace(T')
        @test logmass ≈ log(area) - log(2π) - logdet(Symmetric(Q' * J * Q)) / 2 rtol = 1e-4
        # averages over the group by a product rule in three angles
        c, wc = VD._gauss(Float64, zeros(8), [k / sqrt(4k^2 - 1) for k in 1:7])
        group = [(w / 100, exp(a * Ls[3]) * exp(acos(x) * Ls[1]) * exp(b * Ls[3])) for (x, w) in zip(c, wc) for a in (0:9) .* (2π / 10) for b in (0:9) .* (2π / 10)]
        Σ = Q * inv(Q' * J * Q) * Q'
        μ, C = moments(MixtureBelief(Val(:log), comps, logw))
        @test μ ≈ sum(w .* (G * z) for (w, G) in group) atol = 1e-8
        @test C ≈ sum(w .* (G * (z * z' + Σ) * G') for (w, G) in group) - μ * μ' atol = 1e-8 * n
        for _ in 1:5
            G = exp(randn(rng) * Ls[1]) * exp(randn(rng) * Ls[2]) * exp(3randn(rng) * Ls[3])
            @test VD._orbit_distance(orbit, z, G * z) < 1e-6
            y = randn(rng, n)
            near = minimum(norm(g(θ, φ) * zₚ - y) for θ in range(0, π; length = 121), φ in range(0, 2π; length = 241))
            @test near - 1e-3 < VD._orbit_distance(orbit, z, y) <= near + 1e-10
        end
    end

    @testset "what is not a sphere" begin
        e = Matrix{Float64}[space(3)...]
        @test VD._orbit_of([0.0, 0, 0], trues(3), e, 1e-7) === nothing
        # an answer that a rotation of its own moves too, and generators that agree on the orbit
        @test VD._orbit_of([1.0, 2, 0, 0], trues(4), [turn(4, 1, 2), turn(4, 3, 4)], 1e-7) isa Matrix
        @test VD._orbit_of([1.0, 2, 0, 0], trues(4), [turn(4, 1, 2), turn(4, 1, 2) + turn(4, 3, 4)], 1e-7) isa Matrix
        @test_throws "not a sphere" VD._orbit_of(ones(4), trues(4), [turn(4, 1, 2), turn(4, 3, 4)], 1e-7)
        both = [Matrix(cat(A, A; dims = (1, 2))) for A in e]
        @test_throws "three dimensions" VD._orbit_of([1.0, 0, 0, 0, 1, 0], trues(6), both, 1e-7)
        four = [turn(4, i, j) for i in 1:4 for j in (i + 1):4]
        @test_throws "not a sphere" VD._orbit_of([1.0, 0, 0, 0], trues(4), four, 1e-7)
    end

    @testset "a factor with evidence of precision $w on a sphere" for w in (0.0, 0.1, 1.0, 10.0, 100.0)
        rng = Xoshiro(493)
        grid = -1.8:0.05:1.8
        for T in (Float64, Float32), k in (T(6), T(12))
            s = VPSDE(βmin = T(0.1), βmax = T(20))
            a, b = alpha(s, T(t)), sigma(s, T(t))
            pred = NoisePredictor(EnergyNetwork(StiffSphere(a, k)), s; ad = AutoForwardDiff())
            f = DiffusionFactor((x = 1, y = 2), pred; prox = ImplicitProx(FieldNodes(T[t], zeros(T, 3, 1), T[1]); message = :mixture,
                                evidence = :belief, λ = (a / b)^2, generators = map(A -> T.(A), space(3))))
            ps, st = LuxCore.setup(Xoshiro(0), f)
            m = 0.6
            x = GaussianBelief(T[w * m], T[w;;])
            p = Polarity((x = O, y = U))
            out, = Mycelium.factor_message(f, :y, p, (x = x,), TrivialBelief(), ps, st)
            @test eltype(out.logw) == T
            P = [exp(-k * (x₁^2 + y₁^2 + y₂^2 - 1)^2 - w * (x₁ - m)^2 / 2) for x₁ in grid, y₁ in grid, y₂ in grid]
            μ, C = moments(out)
            v = sum(P .* reshape(grid, 1, :) .^ 2) / sum(P)
            @test norm(μ) < 1e-3
            @test C[1, 1] ≈ v rtol = 0.1
            @test C[2, 2] ≈ v rtol = 0.1
        end
    end
end
