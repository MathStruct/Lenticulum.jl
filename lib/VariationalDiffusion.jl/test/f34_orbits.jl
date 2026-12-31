# F34: answers that form an orbit of a known symmetry: the stability test and the pullback across the orbit.
#
# The state is (u, w, b) with u ∈ ℝ³, w ∈ ℝ² and a clamped b. The energy
#     E = ¼(|u|² - a·w - b)² + ½ w'Kw - b d·w
# does not change when u is rotated, so its minimisers are spheres of u.
struct OrbitEnergy <: LuxCore.AbstractLuxLayer
    α::Float64
    sign::Float64                  # -1 turns the direction w₂ into a maximum
end
LuxCore.initialparameters(::AbstractRNG, ::OrbitEnergy) = (a = [0.2, -0.1], d = [0.3, 0.1], K = [2.0, 0.3, 1.5])
LuxCore.initialstates(::AbstractRNG, ::OrbitEnergy) = NamedTuple()
orbit_energy(s, w, b, ps, sign) = (s - ps.a[1] * w[1] - ps.a[2] * w[2] - b)^2 / 4 - b * (ps.d[1] * w[1] + ps.d[2] * w[2]) +
                                  (ps.K[1] * w[1]^2 + 2 * ps.K[2] * w[1] * w[2] + sign * ps.K[3] * w[2]^2) / 2
function (l::OrbitEnergy)((x, _), ps, st)
    z = vec(x) ./ l.α
    return (orbit_energy(sum(abs2, z[1:3]), z[4:5], z[6], ps, l.sign), st)
end

# r(z) = (|z|² - b)(z + Rz) with R a quarter turn: equivariant, no gradient, and J'U ≠ 0 on the circle of roots
struct TurningField <: LuxCore.AbstractLuxLayer
    α::Float64
end
LuxCore.initialparameters(::AbstractRNG, ::TurningField) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::TurningField) = NamedTuple()
function (l::TurningField)((x, _), ps, st)
    z = vec(x) ./ l.α
    return ((z[1]^2 + z[2]^2 - z[3]) .* [z[1] - z[2], z[2] + z[1], 0], st)
end

@testset "F34: answers on an orbit" begin
    t = 0.05
    α, σ = alpha(SCHED, t), sigma(SCHED, t)
    node = FieldNodes([t], zeros(6, 1), [1.0])
    relation(sign) = ImplicitDiffusion(NoisePredictor(EnergyNetwork(OrbitEnergy(α, sign)), SCHED; ad = AutoZygote()), node; λ = (α / σ)^2)
    m = relation(1.0)
    rotation(i, j) = (A = zeros(6, 6); A[i, j] = -1; A[j, i] = 1; A)
    so3 = (rotation(1, 2), rotation(1, 3), rotation(2, 3))
    random_ps(rng) = (a = 0.4 .* randn(rng, 2), d = 0.5 .* randn(rng, 2), K = [1.5 + rand(rng), 0.4randn(rng), 1.5 + rand(rng)])

    # The oracle: the same query on the slice u = (r, 0, 0), a regular problem in (r, w), by Newton's method with
    # ForwardDiff. Everything the answer depends on is in one vector q = (b, w targets, precisions, a, d, K).
    unpack(q) = (b = q[1], c = q[2:3], ρu = q[4], ρw = q[5:6], ps = (a = q[7:8], d = q[9:10], K = q[11:13]))
    function slice_energy(v, q)
        p = unpack(q)
        return orbit_energy(v[1]^2, v[2:3], p.b, p.ps, 1.0) + p.ρu^2 * v[1]^2 / 2 + sum(abs2, p.ρw .* (v[2:3] .- p.c)) / 2
    end
    function slice_solution(q)
        v = [sqrt(q[1]), 0.0, 0.0]
        for _ in 1:50
            v -= ForwardDiff.hessian(v -> slice_energy(v, q), v) \ ForwardDiff.gradient(v -> slice_energy(v, q), v)
        end
        return v
    end

    @testset "random invariant relations against the reduced problem ($(nameof(typeof(ls))))" for ls in (DenseSolve(), KrylovSolve(rtol = 1e-12))
        rng = Xoshiro(341)
        for trial in 1:8
            ps = random_ps(rng)
            q = [1.2 + rand(rng); 0.3 .* randn(rng, 2); 0.4rand(rng); 0.2 .+ rand(rng, 2); ps.a; ps.d; ps.K]
            p = unpack(q)
            z₀, ρ = [zeros(3); p.c; p.b], [fill(p.ρu, 3); p.ρw; Inf]
            start = [randn(rng, 3); 0.0; 0.0; p.b]
            sol, = implicit_infer(m, z₀, ρ, ps, (;); z_init = start, tol = 1e-12, linsolve = ls, generators = so3)
            v = slice_solution(q)
            @test sol.converged && sol.stable
            @test norm(sol.z[1:3]) ≈ abs(v[1]) rtol = 1e-9
            @test sol.z[4:5] ≈ v[2:3] atol = 1e-9
            U = orbit_tangents(m, sol.z, z₀, ρ, ps, (;), so3)
            @test size(U, 2) == 2 && norm(U[1:3, :]' * sol.z[1:3]) < 1e-9       # three rotations, two directions
            # the readout e·|u|² + f·w
            e, f = randn(rng), randn(rng, 2)
            z̄ = [2e .* sol.z[1:3]; f; 0.0]
            g = implicit_pullback(m, sol, z₀, ρ, z̄, ps, (;); linsolve = ls, generators = so3)
            H = ForwardDiff.hessian(v -> slice_energy(v, q), v)
            B = ForwardDiff.jacobian(q -> ForwardDiff.gradient(v -> slice_energy(v, q), v), q)
            exact = -B' * (H \ [2e * v[1]; f])
            ours = [g.z₀[6]; g.z₀[4:5]; sum(g.ρ[1:3]); g.ρ[4:5]; g.ps.a; g.ps.d; g.ps.K]
            @test ours ≈ exact rtol = 1e-6
        end
    end

    ps = LuxCore.initialparameters(Xoshiro(0), OrbitEnergy(α, 1.0))
    z₀, ρ = [zeros(5); 1.0], [zeros(5); Inf]
    solve(m, z₀, ρ; kw...) = first(implicit_infer(m, z₀, ρ, ps, (;); z_init = [0.6, -0.5, 0.7, 0, 0, 1.0], tol = 1e-12, kw...))
    sol = solve(m, z₀, ρ; generators = so3)
    z̄ = [2 .* sol.z[1:3]; 0.0; 0.0; 0.0]

    @testset "every answer on the orbit counts as stable, and a saddle does not" begin
        rng = Xoshiro(342)
        for _ in 1:20
            s, = implicit_infer(m, z₀, ρ, ps, (;); z_init = [randn(rng, 3); 0; 0; 1.0], tol = 1e-12, generators = so3)
            @test s.converged && s.stable
        end
        saddle = relation(-1.0)
        for ls in (DenseSolve(), KrylovSolve())
            # started at the saddle itself, found on the slice
            v = [1.0, 0.0, 0.0]
            E(v) = orbit_energy(v[1]^2, v[2:3], 1.0, ps, -1.0)
            for _ in 1:50
                v -= ForwardDiff.hessian(E, v) \ ForwardDiff.gradient(E, v)
            end
            s, = implicit_infer(saddle, z₀, ρ, ps, (;); z_init = [v[1]; 0; 0; v[2:3]; 1.0], tol = 1e-9, linsolve = ls, generators = so3)
            @test s.converged && !s.stable
        end
        # the centre u = 0 is a maximum in u, and no generator moves it
        centre, = implicit_infer(m, z₀, ρ, ps, (;); z_init = [zeros(3); 0.1; 0.05; 1.0], tol = 1e-9, method = :newton, generators = so3)
        @test !centre.stable || norm(centre.z[1:3]) > 0.5
        @test size(orbit_tangents(m, [zeros(5); 1.0], z₀, ρ, ps, (;), so3), 2) == 0
    end

    @testset "what is not a symmetry throws" begin
        tangents(z, z₀, ρ, A) = orbit_tangents(m, z, z₀, ρ, ps, (;), A)
        @test_throws "does not have the symmetry" tangents(sol.z .+ [0.1, 0, 0, 0.2, 0, 0], z₀, ρ, (rotation(1, 4),))
        @test_throws "clamped" tangents(sol.z, z₀, ρ, (rotation(5, 6),))
        @test_throws "skew" tangents(sol.z, z₀, ρ, (abs.(rotation(1, 2)),))
        # a sensor on u₁ breaks two rotations and keeps the third
        sensor, target = [1.0; zeros(4); Inf], [0.4; zeros(4); 1.0]
        @test_throws "evidence breaks" tangents(sol.z, target, sensor, so3)
        s = solve(m, target, sensor; generators = (rotation(2, 3),))
        @test s.stable && size(tangents(s.z, target, sensor, (rotation(2, 3),)), 2) == 1
        # tangent to the sphere: at this one point the evidence and the rotation agree to first order
        r = norm(sol.z[1:3])
        touching = [r; 0; 0; sol.z[4:5]; 1.0]
        @test norm(first(implicit_residual(m, touching, [r; zeros(4); 1.0], sensor, ps, (;)))[1:5]) < 1e-8
        @test_throws "evidence breaks" tangents(touching, [r; zeros(4); 1.0], sensor, so3)
        # a readout of one coordinate
        @test_throws "along the orbit" implicit_pullback(m, sol, z₀, ρ, [1.0; zeros(5)], ps, (;); generators = so3)
        # one rotation of three: a flat direction is left
        @test_throws "singular" implicit_pullback(m, sol, z₀, ρ, z̄, ps, (;); generators = (rotation(1, 2),))
    end

    @testset "a field that is no gradient" begin
        field = ImplicitDiffusion(NoisePredictor(TurningField(α), SCHED; ad = AutoForwardDiff()), FieldNodes([t], zeros(3, 1), [1.0]); λ = 1.0)
        A = [0.0 -1 0; 1 0 0; 0 0 0]
        for ls in (DenseSolve(), KrylovSolve(rtol = 1e-12))
            z = [sqrt(1.3) .* [cos(0.7), sin(0.7)]; 1.3]
            s, = implicit_infer(field, [0, 0, 1.3], [0, 0, Inf], (;), (;); z_init = z, linsolve = ls, generators = (A,))
            @test s.converged && s.stable
            J = prior_jacobian(field, z, (;), (;))[1:2, 1:2]
            @test norm(J * [-z[2], z[1]]) < 1e-9 && norm(J' * [-z[2], z[1]]) > 0.1 * norm(J)
            g = implicit_pullback(field, s, [0, 0, 1.3], [0, 0, Inf], [2 .* s.z[1:2]; 0.0], (;), (;); linsolve = ls, generators = (A,))
            @test g.z₀[3] ≈ 1 rtol = 1e-8                    # |z|² = b
        end
    end

    # V129: soft targets of equal precision at the centre keep the rotations, and a target that moves off it breaks them. The readout |u|²
    # is invariant, but its minimum has a kink there: the answer turns to the side of the target. The cotangent of the target is the slope on
    # the side of the answer that was found.
    # `vault/Design/Observable Derivatives at Constant Rank.md` §7; in Lean `tilted_circle`.
    @testset "a parameter that breaks the symmetry ($(nameof(typeof(ls))))" for ls in (DenseSolve(), KrylovSolve())
        soft = [0.3, 0.3, 0.3, 0, 0, Inf]
        answer(sign) = first(implicit_infer(m, z₀, soft, ps, (;); z_init = [sign * 0.6, sign * -0.5, sign * 0.7, 0, 0, 1.0], tol = 1e-12, linsolve = ls, generators = so3))
        pull(s) = implicit_pullback(m, s, z₀, soft, [2 .* s.z[1:3]; zeros(3)], ps, (;); linsolve = ls, generators = so3)
        s₊, s₋ = answer(1), answer(-1)
        @test s₊.z[1:3] ≈ -s₋.z[1:3] rtol = 1e-8
        g₊, g₋ = pull(s₊), pull(s₋)
        # what keeps the symmetry agrees: the clamped input, the common precision, the parameters
        @test g₊.z₀[6] ≈ g₋.z₀[6] rtol = 1e-8
        @test sum(g₊.ρ[1:3]) ≈ sum(g₋.ρ[1:3]) rtol = 1e-8
        @test g₊.ps.K ≈ g₋.ps.K rtol = 1e-8
        # what breaks it has the opposite sign at the opposite answer
        @test g₊.z₀[1:3] ≈ -g₋.z₀[1:3] rtol = 1e-8
        # the two slopes of |u|² when the target moves along e: the stable answer lies on the side of the target
        e, h = s₊.z[1:3] ./ norm(s₊.z[1:3]), 1e-4
        function moved(δ)
            s, = implicit_infer(m, [δ .* e; 0; 0; 1.0], soft, ps, (;); z_init = δ > 0 ? s₊.z : s₋.z, tol = 1e-12, linsolve = ls)
            @test s.converged && s.stable && sign(dot(s.z[1:3], e)) == sign(δ)
            return sum(abs2, s.z[1:3])
        end
        centre = sum(abs2, s₊.z[1:3])
        right, left = (moved(h) - centre) / h, (centre - moved(-h)) / h
        @test right > 0.05 && left < -0.05
        @test dot(g₊.z₀[1:3], e) ≈ right rtol = 1e-3
        @test dot(g₋.z₀[1:3], e) ≈ left rtol = 1e-3
    end

    @testset "in Float32, with rotations about random axes ($(nameof(typeof(ls))))" for ls in (DenseSolve(), KrylovSolve(rtol = 1e-6))
        rng = Xoshiro(343)
        node32 = FieldNodes(Float32[t], zeros(Float32, 6, 1), Float32[1])
        m32 = ImplicitDiffusion(NoisePredictor(EnergyNetwork(OrbitEnergy(Float32(α), 1.0f0)), SCHED; ad = AutoZygote()), node32; λ = Float32((α / σ)^2))
        ps32 = map(x -> Float32.(x), ps)
        ρ32 = Float32[0, 0, 0, 0, 0, Inf]
        for _ in 1:8
            Q = Matrix(LinearAlgebra.qr(randn(rng, Float32, 3, 3)).Q)
            tilted = map(so3) do A                                      # skew-symmetric up to rounding only
                B = zeros(Float32, 6, 6)
                B[1:3, 1:3] = Q * Float32.(A[1:3, 1:3]) * Q'
                B
            end
            s, = implicit_infer(m32, Float32.(z₀), ρ32, ps32, (;); z_init = [randn(rng, Float32, 3); 0; 0; 1], linsolve = ls, generators = tilted)
            @test s.converged && s.stable && eltype(s.z) == Float32
            g = implicit_pullback(m32, s, Float32.(z₀), ρ32, [2 .* s.z[1:3]; zeros(Float32, 3)], ps32, (;); linsolve = ls, generators = tilted)
            exact = implicit_pullback(m, sol, z₀, ρ, z̄, ps, (;); generators = so3)
            @test g.z₀[6] ≈ exact.z₀[6] rtol = 1e-3
            @test g.ps.K ≈ exact.ps.K rtol = 1e-3
        end
    end

    @testset "Zygote through the inference" begin
        radius(b) = sum(abs2, first(implicit_infer(m, [zeros(5); b], ρ, ps, (;); z_init = [0.6, -0.5, 0.7, 0, 0, b],
                                                   tol = 1e-12, generators = so3)).z[1:3])
        h = 1e-4
        @test only(Zygote.gradient(radius, 1.0)) ≈ (radius(1 + h) - radius(1 - h)) / 2h rtol = 1e-6
    end
end
