# F58: the pose of a rigid body as one answer, and an orbit on some of the coordinates only.
#
# Two vectors a, b in space whose lengths and angle are fixed: exp(-k((|a|² - A²)² + (|b|² - B²)² + 2(a·b - c)²)), and a single point at 0 of weight w.
struct BodyEnergy{T} <: LuxCore.AbstractLuxLayer
    α::T
    k::T
    A::T
    B::T
    c::T
    w::T
end
LuxCore.initialparameters(::AbstractRNG, ::BodyEnergy) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::BodyEnergy) = NamedTuple()
body_shell(l, p, q, r) = -l.k * ((p - l.A^2)^2 + (q - l.B^2)^2 + 2 * (r - l.c)^2)
function (l::BodyEnergy)((x, _), ps, st)
    z = vec(x) ./ l.α
    p, q, r = z[1]^2 + z[2]^2 + z[3]^2, z[4]^2 + z[5]^2 + z[6]^2, z[1] * z[4] + z[2] * z[5] + z[3] * z[6]
    shell = body_shell(l, p, q, r)
    iszero(l.w) && return (-shell, st)
    point = log(l.w) - 30 * (p + q)
    top = max(shell, point)
    return (-top - log(exp(shell - top) + exp(point - top)), st)
end

@testset "F58: the pose of a rigid body, $T" for T in (Float64, Float32)
    VD = VariationalDiffusion
    tol = VD._orbit_tol(T[1])                                      # the library's
    turn(n, i, j) = (A = zeros(T, n, n); A[i, j] = -1; A[j, i] = 1; A)
    space = [turn(3, 2, 3), turn(3, 3, 1), turn(3, 1, 2)]
    basis = [T.(B ./ norm(B)) for B in ([0 1 0; 1 0 0; 0 0 0], [0 0 1; 0 0 0; 1 0 0], [0 0 0; 0 0 1; 0 1 0], [1 0 0; 0 -1 0; 0 0 0], [1 0 0; 0 1 0; 0 0 -2])]
    spin2(L) = T[dot(B, L * C - C * L) for B in basis, C in basis]
    both(A, B) = cat(A, B; dims = (1, 2))
    tensor(M) = T[dot(B, M) for B in basis]
    # quaternions under multiplication from the left
    left = [T.(M ./ 2) for M in ([0 -1 0 0; 1 0 0 0; 0 0 0 -1; 0 0 1 0], [0 0 -1 0; 0 0 0 1; 1 0 0 0; 0 -1 0 0], [0 0 0 -1; 0 0 -1 0; 0 1 0 0; 1 0 0 0])]
    mixed(rng, Ls) = (C = randn(rng, T, 3, 3) + 2I; [sum(C[i, j] * Ls[j] for j in 1:3) for i in 1:3])
    function moments(comps, w)
        μ = sum(w .* belief_mean.(comps))
        return (μ, sum(w .* [belief_cov(c) + (belief_mean(c) - μ) * (belief_mean(c) - μ)' for c in comps]))
    end
    rotation(rng, most = T(π)) = normalize(randn(rng, T, 3)) .* (most * rand(rng, T))
    tilt = exp(sum(T[0.3, -1, 0.5] .* space))
    accuracy = T == Float64 ? 1e-8 : 2e-3

    cases = (("two vectors", [both(A, A) for A in space], T[1, 0.2, -0.3, 0.1, 0.8, 0.4], 1),
             ("a biaxial tensor", map(spin2, space), tensor(tilt * Diagonal(T[1, 0.2, -1.2]) * tilt'), 4),
             ("a biaxial tensor and one of its axes", [both(spin2(A), A) for A in space], [tensor(tilt * Diagonal(T[1, 0.2, -1.2]) * tilt'); tilt[:, 1]], 2),
             ("a quaternion", left, T[0.5, -0.4, 0.9, 0.3], 1))
    @testset "volume, moments and distance, $name" for (name, Ls, z, order) in cases
        rng, n = Xoshiro(581), length(z)
        given = mixed(rng, Ls)
        orbit = VD._orbit_of(z, trues(n), given, tol)
        @test orbit isa VD._Body
        @test orbit.spin == (name == "a quaternion")
        @test VD._symmetry_order(orbit, z, Matrix{T}(100I, n, n)) == order
        D = reduce(hcat, [A * z for A in Ls])
        volume = 8π^2 * (orbit.spin ? 2 : 1) * sqrt(det(Float64.(D' * D))) / order
        name == "a quaternion" && @test volume ≈ 2π^2 * norm(z)^3 rtol = 1e-5
        U = svd(D).U
        # a curvature across the orbit, with the symmetry of z only as far as the volume is concerned: any will do for the moments
        B = randn(rng, T, n, n)
        J = (I - U * U') * (B * B' + 60I) * (I - U * U')
        J = (J + J') / 2
        Σ, logmass = VD._orbit_mass(J, orbit, z)
        Q = nullspace(Matrix(U'))
        @test logmass ≈ log(volume) - 3log(2π) / 2 - logdet(Symmetric(Float64.(Q' * J * Q))) / 2 rtol = (T == Float64 ? 1e-8 : 1e-4)
        @test Σ ≈ Q * inv(Symmetric(Q' * J * Q)) * Q' rtol = (T == Float64 ? 1e-10 : 1e-3)
        # averages over the group by a product rule in three angles, for frequencies up to 2
        c, wc = VD._gauss(Float64, zeros(6), [k / sqrt(4k^2 - 1) for k in 1:5])
        turns = orbit.spin ? 16 : 8
        L = [Float64.(A) for A in Ls]
        group = [(w / (8 * turns), exp(a * L[3]) * exp(acos(x) * L[1]) * exp(b * L[3])) for (x, w) in zip(c, wc) for a in (0:7) .* (2π / 8) for b in (0:(turns - 1)) .* (2π / 8)]
        comps, logw = VD._gaussians_along(orbit, z, Σ, Matrix{T}(I, n, n)[[1, n], :])
        @test sum(exp, logw) ≈ 1
        μ, C = moments(comps, exp.(logw))
        M = sum(w .* (G * z) for (w, G) in group)
        @test μ ≈ M[[1, n]] atol = accuracy
        @test C ≈ (sum(w .* (G * (z * z' + Σ) * G') for (w, G) in group) - M * M')[[1, n], [1, n]] atol = accuracy
        for _ in 1:3
            G = exp(sum(rotation(rng) .* Ls))
            @test VD._orbit_distance(orbit, z, G * z) < (T == Float64 ? 1e-6 : 3e-3)
            y = randn(rng, T, n)
            near = minimum(norm(exp(sum(rotation(rng, T(orbit.spin ? 2π : π)) .* Ls)) * z - y) for _ in 1:20_000)      # a quaternion returns after 4π
            name == "a quaternion" && @test VD._orbit_distance(orbit, z, y) ≈ abs(norm(z) - norm(y)) atol = (T == Float64 ? 1e-6 : 3e-3)
            @test near - 0.12 * norm(z) < VD._orbit_distance(orbit, z, y) <= near + 1e-4
        end
    end

    # the size of the second part and the width across the orbit decide, not the type
    @testset "nearly symmetric: $name, seed $seed" for (name, part, first_order, last_order) in (
            ("a biaxial tensor and a weak vector", Diagonal(T[1, 0.2, -1.2]), 4, 1), ("a rod and a weak vector along it", Diagonal(T[-1, -1, 2]), :half, :sphere),
            ("a rod and a weak tensor", Diagonal(T[-1, -1, 2]), :sphere, :body)), seed in 1:8
        rng = Xoshiro(seed)
        G = exp(sum(rotation(rng) .* space))
        tensor_ = name == "a rod and a weak tensor"
        Ls = tensor_ ? [cat(spin2(A), spin2(A), A; dims = (1, 2)) for A in space] : [both(spin2(A), A) for A in space]
        weak = name == "a biaxial tensor and a weak vector" ? G * normalize(randn(rng, T, 3)) : G[:, 3]
        answer(e) = tensor_ ? [normalize(tensor(G * part * G')); e .* tensor(G * Diagonal(T[1, -1, 0]) * G') ./ sqrt(T(2)); G[:, 3]] :
                              [normalize(tensor(G * part * G')); e .* weak]
        function count_(e, width)
            z = answer(T(e))
            orbit = VD._orbit_of(z, trues(length(z)), Ls, tol)
            axes_ = orbit isa VD._Body ? orbit.L : orbit.L[1:2]
            U = svd(reduce(hcat, [A * z for A in axes_])).U
            J = Matrix(Symmetric((I - U * U') ./ T(width)^2))
            VD._orbit_mass(J, orbit, z)                          # throws if the orbit overlaps itself
            return orbit isa VD._Body ? (last_order == :body ? :body : VD._symmetry_order(orbit, z, J)) : orbit.half ? :half : :sphere
        end
        @test count_(0, 0.1) == first_order
        @test count_(1e-7, 0.1) == first_order
        @test count_(0.05, 0.002) == last_order
        @test count_(0.03, 0.001) == last_order
        for e in (0.05, 0.1)
            @test_throws ArgumentError count_(e, 0.1)
        end
        # never a wrong count in silence
        for e in (1e-4, 1e-3, 1e-2, 0.03), width in (0.01, 0.1)
            c = try count_(e, width) catch err; err isa ArgumentError ? :refused : rethrow() end
            @test c == :refused || c == (e / width < 0.2 ? first_order : last_order)
        end
    end

    @testset "some coordinates of an orbit: $name" for (name, Ls, z, pos, most) in (
        ("a point of a body lies on a sphere", [both(A, A) for A in space], T[1, 0.2, -0.3, 0.1, 0.8, 0.4], 4:6, 1000),
        ("one circle of a torus", [turn(5, 1, 2), turn(5, 3, 4)], T[1, 0.2, -0.3, 0.6, 0.4], [3], 100),
        ("a coordinate that no rotation moves", [turn(5, 1, 2), turn(5, 3, 4)], T[1, 0.2, -0.3, 0.6, 0.4], [5], 1),
        ("two circles that turn together", [turn(5, 1, 2) + turn(5, 3, 4)], T[1, 0.2, -0.3, 0.6, 0.4], [3], 100),
        ("the vector of a rod with a tensor", [both(spin2(A), A) for A in space], [tensor(tilt * Diagonal(T[1, 1, -2]) * tilt'); tilt[:, 3]], 6:8, 1000),
        ("a point at the centre", [both(A, A) for A in space], T[1, 0.2, -0.3, 0, 0, 0], 4:6, 1))
        rng, n = Xoshiro(582), length(z)
        D = reduce(hcat, [A * z for A in Ls])
        F = svd(D)
        U = F.U[:, F.S .> 1e-3]
        B = randn(rng, T, n, n)
        J = (I - U * U') * (B * B' + 60I) * (I - U * U')
        orbit = VD._orbit_of(z, trues(n), Ls, tol)
        Σ, = VD._orbit_mass((J + J') / 2, orbit, z)
        comps, logw = VD._marginal_gaussians(Ls, z, Σ, pos, tol)
        @test length(comps) <= most
        @test sum(exp, logw) ≈ 1
        whole, logv = VD._gaussians_along(orbit, z, VD._average_over_kept(Ls, z, Σ, tol), Matrix{T}(I, n, n)[pos, :])
        a, b = moments(comps, exp.(logw)), moments(whole, exp.(logv))
        @test a[1] ≈ b[1] atol = accuracy
        @test a[2] ≈ b[2] atol = accuracy
    end

    s = VPSDE(βmin = T(0.1), βmax = T(20))
    t = T(0.05)
    a, b = alpha(s, t), sigma(s, t)
    generators = [both(A, A) for A in space]
    @testset "a body and a single point against quadrature" begin
        l = BodyEnergy{T}(a, 12, 1, 0.9, 0.3, 200)
        m = ImplicitDiffusion(NoisePredictor(EnergyNetwork(l), s; ad = AutoForwardDiff()), FieldNodes(T[t], zeros(T, 6, 1), T[1]); λ = (a / b)^2)
        ps, st = LuxCore.setup(Xoshiro(0), m.predictor)
        mix, = implicit_mixture(m, zeros(T, 6), zeros(T, 6), ps, st; generators, nstarts = 24, spread = 0.7, coords = 4:6)
        # da db = 8π² p² q² dp dq d(cos), with the lengths p, q
        h, u = 0.02, 0.02
        P = [8π^2 * p^2 * q^2 * exp(body_shell(l, p^2, q^2, p * q * c)) * h^2 * u for p in (h / 2):h:1.8, q in (h / 2):h:1.8, c in (-1 + u / 2):u:1]
        body, point = sum(P), 200 * (π / 30)^3
        w = mixture_weights(mix)
        centre = [norm(belief_mean(c)) < 1e-2 for c in mix.components]
        @test count(centre) == 1
        # Laplace's error: the radii have a width of a tenth and the volume grows with their fourth power
        @test sum(w[centre]) ≈ point / (point + body) rtol = 0.1
        _, C = moments(mix.components[.!centre], w[.!centre] ./ sum(w[.!centre]))
        exact = sum(P .* [q^2 for p in (h / 2):h:1.8, q in (h / 2):h:1.8, c in (-1 + u / 2):u:1]) / body / 3
        @test C ≈ exact * I rtol = 0.05
    end

    @testset "a factor on a body, evidence of precision $w on one coordinate" for w in (0.0, 1.0, 5.0)
        l = BodyEnergy{T}(a, 6, 1, 0.9, 0.6, 0)
        f = DiffusionFactor((x = 1, h = 2, y = 3), NoisePredictor(EnergyNetwork(l), s; ad = AutoForwardDiff());
                            prox = ImplicitProx(FieldNodes(T[t], zeros(T, 6, 1), T[1]); message = :mixture, evidence = :belief, λ = (a / b)^2, generators))
        ps, st = LuxCore.setup(Xoshiro(0), f)
        x = GaussianBelief(T[w * 0.6], T[w;;])
        out, = Mycelium.factor_message(f, :y, Polarity((x = Observed(), h = Unobserved(), y = Unobserved())), (x = x,), TrivialBelief(), ps, st)
        # lengths p, q, the angle between them, the angle of a with the x axis, and the angle of b about a
        W = [(p^2 * q^2 * exp(body_shell(l, p^2, q^2, p * q * c) - w * (p * g - 0.6)^2 / 2), q * (c * g - sqrt((1 - c^2) * (1 - g^2)) * cos(χ)), q^2)
             for p in 0.45:0.05:1.5, q in 0.35:0.05:1.4, c in -0.975:0.05:1, g in -0.975:0.05:1, χ in (0.5:11.5) .* (π / 12)]
        Z = sum(first, W)
        m₁, m₂, r = sum(v -> v[1] * v[2], W) / Z, sum(v -> v[1] * v[2]^2, W) / Z, sum(v -> v[1] * v[3], W) / Z
        μ, C = moments(out.components, mixture_weights(out))
        @test eltype(μ) == T
        @test μ ≈ [m₁, 0, 0] atol = 0.05
        @test C[1, 1] ≈ m₂ - m₁^2 rtol = 0.1
        @test C[2, 2] ≈ (r - m₂) / 2 rtol = 0.1
        @test C[3, 3] ≈ C[2, 2] rtol = 0.02
    end
end
