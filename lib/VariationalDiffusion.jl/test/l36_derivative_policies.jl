# L36: which derivative? Three relations whose four derivatives are known exactly (`derivatives.md`): two answers whose weights move, a gauge direction and a fold.
# Each policy is compared with the closed form in Float64 and Float32 and, in Float64, with central differences of its own `value`, solved again at the moved
# query. Then random mixtures, a product and an energy network, where the differences of `value` and the exact posterior are the oracles.
using VariationalDiffusion, Test, LinearAlgebra, LuxCore
using Random: Xoshiro
using ADTypes: AutoZygote
import ForwardDiff, DifferentiationInterface, Zygote, Lux

# A relation given by its energy U(z, θ); everything else is ForwardDiff on it.
struct L36Energy{F} <: VariationalDiffusion.AbstractImplicitRelation
    U::F
end
VariationalDiffusion._has_energy(::L36Energy) = true
VariationalDiffusion.implicit_energy(m::L36Energy, z, ps, st) = (m.U(z, ps.θ), st)
VariationalDiffusion.prior_field(m::L36Energy, z, ps, st) = (ForwardDiff.gradient(y -> m.U(y, ps.θ), z), st)
VariationalDiffusion.prior_jacobian(m::L36Energy, z, ps, st; coords = :) = ForwardDiff.hessian(y -> m.U(y, ps.θ), z)[coords, coords]
VariationalDiffusion._params_cotangent(m::L36Energy, z, λ, ps, st) =
    (θ = ForwardDiff.gradient(θ -> ForwardDiff.derivative(h -> m.U(z .+ h .* λ, θ), zero(eltype(z))), ps.θ),)
VariationalDiffusion._energy_cotangent(m::L36Energy, z, ps, st) = (θ = ForwardDiff.gradient(θ -> m.U(z, θ), ps.θ),)

# Two answers y = κc ± 1, for every c, with the energies ±s and the curvatures 2(1 ∓ 3s/2), s = c + τ: the answers move with κ and the weights with s.
# z = (y, c), θ = (κ, τ)
l36_wells(z, θ) = (u = z[1] - θ[1] * z[2]; s = z[2] + θ[2]; (u^2 - 1)^2 / 4 + s * (3u - u^3) / 2)
l36_mean(s) = tanh(-s - log((1 - 3s / 2) / (1 + 3s / 2)) / 4)                       # w₊ - w₋
l36_dmean(s) = (1 - l36_mean(s)^2) / 2 * (-2 + 3 / 2 / (1 - 9s^2 / 4))
# The circle |h|² = b + θ₁, tilted by θ₂. z = (h₁, h₂, b)
l36_circle(z, θ) = (z[1]^2 + z[2]^2 - z[3] - θ[1])^2 / 4 + θ[2] * z[1]
const L36_TURN = [0 -1.0 0; 1 0 0; 0 0 0]
# The fold y² = c. z = (y, c)
l36_fold(z, θ) = z[1]^3 / 3 - z[2] * z[1]

l36_solve(m, z₀, ρ, ps, start; kw...) = first(implicit_infer(m, z₀, ρ, ps, (;); z_init = start, kw...))
l36_sol(z) = ImplicitSolution(z, zero(eltype(z)), 0, true, true)
l36_y(z) = (z[1], [one(eltype(z)); zero(z)[2:end]])
# central differences of f at x
l36_fd(f, x; h = 1e-5) = [(f(x .+ h .* (eachindex(x) .== i)) - f(x .- h .* (eachindex(x) .== i))) / 2h for i in eachindex(x)]
l36_dot(x::AbstractArray, y) = dot(x, y)
l36_dot(x, y) = sum(map(l36_dot, values(x), values(y)); init = 0.0)
l36_tol(::Type{Float64}) = 1e-8
l36_tol(::Type{Float32}) = 1f-3

@testset verbose = true "L36: derivative policies" begin
    @testset "two answers with moving weights ($T)" for T in (Float64, Float32), (c, κ, τ) in ((0.1, 0.0, 0.0), (0.2, 0.3, -0.05), (-0.25, 0.3, 0.05))
        m, ps = L36Energy(l36_wells), (θ = T[κ, τ],)
        z₀, ρ, tol, s = T[0, c], T[0, Inf], l36_tol(T), c + τ
        sols = [l36_solve(m, z₀, ρ, ps, T[κ * c + u, c]) for u in (1, -1)]
        args = (z₀, ρ, ps, (;))
        # the branch moves with κ only
        for sol in sols
            g = implicit_gradient(m, l36_y, sol, args...)
            @test g.value ≈ sol.z[1]
            @test g.z₀[2] ≈ κ atol = tol
            @test g.ps.θ ≈ [c, 0] atol = tol
            p = implicit_pullback(m, sol, z₀, ρ, T[1, 0], ps, (;))
            @test (g.z₀, g.ρ, g.ps) == (p.z₀, p.ρ, p.ps)                            # the default is `implicit_pullback`
            @test eltype(g.z₀) === T
        end
        # the expectation moves with the weights as well
        e = implicit_gradient(ExpectationDerivative(), m, l36_y, sols, args...)
        @test e.value ≈ κ * c + l36_mean(s) atol = tol
        @test e.z₀[2] ≈ κ + l36_dmean(s) atol = tol
        @test e.ps.θ ≈ [c, l36_dmean(s)] atol = tol
        @test e.weights ≈ [1 + l36_mean(s), 1 - l36_mean(s)] ./ 2 atol = tol
        @test abs(l36_dmean(s)) > 0.1                                                # what the mean of the branch derivatives would miss
        @test eltype(e.z₀) === eltype(e.ps.θ) === T
        # the selected answer is the one of lower energy; its energy is ±s, so the other one takes over after a change of |s|
        b = implicit_gradient(BranchDerivative(select = :lowest_energy), m, l36_y, sols, args...)
        @test b.selected == (s > 0 ? 2 : 1)
        @test b.z₀[2] ≈ κ atol = tol
        @test b.margin ≈ min(abs(s) / (1 + norm(z₀)), abs(s) / (1 + norm(ps.θ))) rtol = 10tol
        @test_throws "no rule to select" implicit_gradient(m, l36_y, sols, args...)
        # from a fixed start, K steps
        K, step, start = 7, 0.1, T[0.4, 0]
        u = implicit_gradient(UnrolledDerivative(K; step), m, l36_y, start, args...)
        function steps(c, κ, τ, y)
            for _ in 1:K
                y -= step * ForwardDiff.derivative(y -> l36_wells([y, c], [κ, τ]), y)
            end
            return y
        end
        @test u.value ≈ steps(c, κ, τ, 0.4) atol = tol
        @test [u.z₀[2]; u.ps.θ; u.start[1]] ≈ ForwardDiff.gradient(x -> steps(x...), [c, κ, τ, 0.4]) atol = tol
    end

    @testset "the weights tie, and the selection changes ($T)" for T in (Float64, Float32)
        m, ps, ρ = L36Energy(l36_wells), (θ = zeros(T, 2),), T[0, Inf]
        at(c) = (T[0, c], ρ, ps, (;))
        sols(c) = [l36_solve(m, T[0, c], ρ, ps, T[u, c]) for u in (1, -1)]
        lowest = BranchDerivative(select = :lowest_energy)
        nearest(y) = z -> ((z[1] - y)^2 / 2, [z[1] - y, zero(y)])
        @test_throws "two answers tie" implicit_gradient(lowest, m, l36_y, sols(0), at(0)...)
        @test_logs (:warn, r"changes the selected answer") implicit_gradient(lowest, m, l36_y, sols(5e-4), at(5e-4)...)
        @test_logs implicit_gradient(lowest, m, l36_y, sols(0.01), at(0.01)...)
        @test_logs (:warn,) implicit_gradient(BranchDerivative(select = :lowest_energy, within = 0.1), m, l36_y, sols(0.01), at(0.01)...)
        # the jump that the warning is about
        value(c) = implicit_gradient(lowest, m, l36_y, sols(c), at(c)...).value
        @test value(0.01) ≈ -1 && value(-0.01) ≈ 1
        # the expectation has a derivative at the tie, and each branch has its own
        @test implicit_gradient(ExpectationDerivative(), m, l36_y, sols(0), at(0)...).z₀[2] ≈ l36_dmean(0.0) atol = l36_tol(T)
        # by the loss: the targets half way between the answers tie. The losses are (1 ∓ y)²/2, with the slopes ∓(1 ∓ y)κ in c and c(1 ∓ y) in κ
        by_loss = BranchDerivative(select = :lowest_loss)
        moving = (θ = T[0.5, 0],)
        @test_throws "two answers tie" implicit_gradient(by_loss, m, nearest(zero(T)), sols(0), T[0, 0], ρ, moving, (;))
        g = implicit_gradient(by_loss, m, nearest(T(0.3)), sols(0), T[0, 0], ρ, moving, (;))
        @test g.selected == 1
        @test g.z₀[2] ≈ 0.5 * 0.7 atol = l36_tol(T)
        @test g.margin ≈ 0.6 / (2 * 0.5) rtol = 1e-3                                 # the gap is 0.6, the slopes of the losses are 0.35 and -0.65
        # where the two answers of `wells` lose their stability (s = ±2/3) there is none of the two
        edge = l36_sol(T[1, 2 / 3])
        for p in (BranchDerivative(), ExpectationDerivative())
            @test_throws ArgumentError implicit_gradient(p, m, l36_y, edge, at(2 / 3)...)
        end
    end

    @testset "a gauge direction ($T)" for T in (Float64, Float32), b in (1.0, 0.25)
        m, ps = L36Energy(l36_circle), (θ = T[0, 0],)
        z₀, ρ, tol = T[0, 0, b], T[0, 0, Inf], l36_tol(T)
        args = (z₀, ρ, ps, (;))
        sol = l36_sol(T[sqrt(b) * cos(0.7), sqrt(b) * sin(0.7), b])
        size²(z) = (z[1]^2 + z[2]^2, [2z[1], 2z[2], zero(z[1])])
        observable(; kw...) = ObservableDerivative((T.(L36_TURN),); kw...)
        o = implicit_gradient(observable(wrt = (:z₀, :ρ)), m, size², sol, args...)
        @test o.value ≈ b
        @test o.z₀ ≈ [0, 0, 1] atol = tol
        @test o.ps === nothing
        # a parameter of the relation that breaks the symmetry, beside one that keeps it
        @test_throws "the gradient in ps depends on the point" implicit_gradient(observable(), m, size², sol, args...)
        untilted = L36Energy((z, θ) -> l36_circle(z, [θ[1], 0]))
        @test implicit_gradient(observable(), untilted, size², sol, z₀, ρ, (θ = T[0],), (;)).ps.θ ≈ [1] atol = tol
        # soft evidence around the centre: its target breaks the symmetry. The gradient in b is that of |h|² = b - ρ²
        soft = (z₀, T[0.3, 0.3, Inf], ps, (;))
        r = sqrt(T(b) - T(0.3)^2)
        sol_soft = l36_sol(T[r * cos(0.7), r * sin(0.7), b])
        @test_throws "the gradient in z₀ depends" implicit_gradient(observable(wrt = :z₀), m, size², sol_soft, soft...)
        one_θ = (z₀, soft[2], (θ = T[0],), (;))
        @test implicit_gradient(observable(wrt = :ps), untilted, size², sol_soft, one_θ...).ps.θ ≈ [1] atol = tol
        # no observable: refused at the point, and when it is stationary at the point by chance
        @test_throws "changes along the orbit" implicit_gradient(observable(), m, l36_y, sol, args...)
        top = l36_sol(T[sqrt(b), 0, b])
        @test_throws "no observable of the orbit" implicit_gradient(observable(wrt = :ρ), m, l36_y, top, args...)
        # the others do not exist, and say so
        @test_throws ArgumentError implicit_gradient(m, size², sol, args...)
        @test_throws ArgumentError implicit_gradient(ExpectationDerivative(), m, size², sol, args...)
        # the truncated iteration has one for every readout. From the circle itself |h|² moves by 1 - (1 - 2 step b)ᴷ, and h₁ by cos φ/(2√b) times that
        step, K = 0.1, 9
        part = 1 - (1 - 2step * b)^K
        unrolled(loss) = implicit_gradient(UnrolledDerivative(K; step), m, loss, sol.z, args...)
        @test unrolled(size²).z₀[3] ≈ part atol = tol
        @test unrolled(l36_y).z₀[3] ≈ part * cos(0.7) / 2sqrt(b) atol = tol
        # collapse of the circle: no derivative of |h|² = max(b, 0) at b = 0
        @test_throws ArgumentError implicit_gradient(observable(wrt = :z₀), m, size², l36_sol(zeros(T, 3)), zeros(T, 3), ρ, ps, (;))
    end

    @testset "a fold ($T)" for T in (Float64, Float32)
        m, ρ, ps, tol = L36Energy(l36_fold), T[0, Inf], (θ = T[],), l36_tol(T)
        for c in (1.0, 0.25, 0.01)
            sol = l36_solve(m, T[0, c], ρ, ps, T[sqrt(c) + 0.1, c])
            args = (T[0, c], ρ, ps, (;))
            @test implicit_gradient(m, l36_y, sol, args...).z₀[2] ≈ 1 / 2sqrt(c) rtol = 10tol
            @test implicit_gradient(m, z -> (z[1]^2, [2z[1], 0]), sol, args...).z₀[2] ≈ 1 rtol = 10tol          # the observable y²
            e = implicit_gradient(ExpectationDerivative(), m, l36_y, [sol], args...)                              # one answer has the weight 1
            @test e.z₀[2] ≈ 1 / 2sqrt(c) rtol = 10tol
            @test e.weights == [1]
            @test_throws "unstable root" implicit_gradient(m, l36_y, ImplicitSolution(T[-sqrt(c), c], zero(T), 0, true, false), args...)
            @test implicit_gradient(BranchDerivative(allow_unstable = true), m, l36_y, ImplicitSolution(T[-sqrt(c), c], zero(T), 0, true, false),
                                    args...).z₀[2] ≈ -1 / 2sqrt(c) rtol = 10tol
            u = implicit_gradient(UnrolledDerivative(20; step = 0.1), m, l36_y, T[sqrt(c), c], args...)
            @test u.z₀[2] ≈ (1 - (1 - 0.2sqrt(c))^20) / 2sqrt(c) rtol = 10tol
        end
        args = (T[0, 0], ρ, ps, (;))
        exact, near = l36_sol(zeros(T, 2)), l36_solve(m, T[0, 0], ρ, ps, T[0.5, 0])
        for sol in (exact, near), p in (BranchDerivative(allow_unstable = true), ExpectationDerivative())
            @test_throws ArgumentError implicit_gradient(p, m, l36_y, sol, args...)
        end
        # the truncated iteration is smooth there; its derivative step·K grows without a limit
        for K in (1, 10, 100)
            @test implicit_gradient(UnrolledDerivative(K; step = 0.1), m, l36_y, zeros(T, 2), args...).z₀[2] ≈ K / 10 rtol = 10tol
        end
        # beyond the fold there is no answer; the iteration still has its value after K steps, far from a root
        none = l36_solve(m, T[0, -0.1], ρ, ps, T[0.5, -0.1]; maxiters = 20)
        @test !none.converged
        @test_throws "did not converge" implicit_gradient(m, l36_y, none, T[0, -0.1], ρ, ps, (;))
        u = implicit_gradient(UnrolledDerivative(3; step = 0.1), m, l36_y, T[0.5, -0.1], T[0, -0.1], ρ, ps, (;))
        @test isfinite(u.z₀[2]) && u.residual > 0.1
        @test_throws "diverged" implicit_gradient(UnrolledDerivative(40; step = 0.1), m, l36_y, T[-5, 0], args...)
    end

    # Narrow components far apart in y: the Laplace mixture is the exact posterior of the smoothed mixture, up to terms of e⁻¹⁰⁰. Clamp on x, soft evidence on y.
    @testset "the exact posterior of a mixture ($T)" for T in (Float64, Float32)
        s = VPSDE(βmin = T(0.1), βmax = T(20), tmin = T(0.001))
        t = T(0.02)
        μ = T[0.1 -0.15 0.05; 1.5 -1.5 4.0]
        mix = GaussianMixtureEps(s, μ; s = T(0.2), weights = T[0.5, 0.3, 0.2])
        nodes = FieldNodes(T[t], zeros(T, 2, 1), T[1])
        m = ImplicitDiffusion(NoisePredictor(mix, s), nodes; λ = density_lambda(s, nodes))
        v = Float64(T(0.2))^2 + sigma(s, t)^2 / alpha(s, t)^2                      # of each component, in data units
        function posterior(x)                                                          # E y and E y² at the answers, from x = (x, y₀, ρ, μ...)
            M, D = reshape(x[4:end], 2, 3), x[3]^2
            y = (M[2, :] ./ v .+ D * x[2]) ./ (1 / v + D)
            ℓ = log.(Float64.([0.5, 0.3, 0.2])) .- (x[1] .- M[1, :]) .^ 2 ./ 2v .- (x[2] .- M[2, :]) .^ 2 ./ (2 * (v + 1 / D))
            w = exp.(ℓ .- maximum(ℓ))
            return sum(w .* (y .+ y .^ 2)) / sum(w)
        end
        loss(z) = (z[2] + z[2]^2, [zero(z[2]), 1 + 2z[2]])
        ps, ρ, z₀ = (μ = μ,), T[Inf, 0.4], T[0.07, 0.3]
        sols, _ = implicit_roots(m, z₀, ρ, ps, (;); starts = [T[0.07, y] for y in (1.5, -1.5, 4.0)])
        @test length(sols) == 3
        g = implicit_gradient(ExpectationDerivative(), m, loss, sols, z₀, ρ, ps, (;))
        x = Float64[z₀; ρ[2]; vec(μ)]
        exact = ForwardDiff.gradient(posterior, x)
        found = [g.z₀; g.ρ[2]; vec(g.ps.μ)]
        @test g.value ≈ posterior(x) rtol = (T === Float64 ? 1e-9 : 1e-4)
        @test found ≈ exact rtol = (T === Float64 ? 1e-7 : 1e-3)
        @test eltype(found) === T
        @test g.weights ≈ let b = first(implicit_mixture(m, z₀, ρ, ps, (;); starts = [s.z for s in sols])).logw
            exp.(b .- maximum(b)) ./ sum(exp.(b .- maximum(b)))
        end rtol = 1e-4
        # the mean of the branch derivatives is far off
        branches = sum(w .* implicit_gradient(m, loss, a, z₀, ρ, ps, (;)).z₀ for (w, a) in zip(g.weights, sols))
        @test norm(branches .- exact[1:2]) > 0.3 * norm(exact[1:2])
    end

    # Overlapping components, where the curvature moves with the query: against differences of the value, solved again at every point
    @testset "the same three against differences, solved again" begin
        value(policy, m, loss, starts, z₀, ρ, ps) =
            implicit_gradient(policy, m, loss, [l36_solve(m, z₀, ρ, ps, s; tol = 1e-13) for s in starts], z₀, ρ, ps, (;)).value
        gradient(policy, m, loss, starts, z₀, ρ, ps) = implicit_gradient(policy, m, loss, [l36_solve(m, z₀, ρ, ps, s; tol = 1e-13) for s in starts], z₀, ρ, ps, (;))
        size²(z) = (z[1]^2 + z[2]^2, [2z[1], 2z[2], 0.0])
        wells, fold, circle = L36Energy(l36_wells), L36Energy(l36_fold), L36Energy((z, θ) -> l36_circle(z, [θ[1], 0]))
        # with soft evidence on y as well, where there is no closed form
        for (policy, m, loss, starts, z₀, ρ, θ) in (
                (ExpectationDerivative(), wells, l36_y, ([1.0, 0.1], [-1.0, 0.1]), [0.3, 0.1], [0.4, Inf], [0.2, 0.05]),
                (BranchDerivative(select = :lowest_energy), wells, l36_y, ([1.0, 0.1], [-1.0, 0.1]), [0.3, 0.1], [0.4, Inf], [0.2, 0.05]),
                (BranchDerivative(), fold, l36_y, ([0.7, 0.3],), [0.4, 0.3], [0.5, Inf], Float64[]),
                (ObservableDerivative((L36_TURN,); wrt = :ps), circle, size², ([0.6, 0.7, 0.9],), [0.0, 0.0, 0.9], [0.3, 0.3, Inf], [0.1]))
            g = gradient(policy, m, loss, starts, z₀, ρ, (; θ))
            isempty(θ) || @test g.ps.θ ≈ l36_fd(θ -> value(policy, m, loss, starts, z₀, ρ, (; θ)), θ) atol = 1e-7
            policy isa ObservableDerivative && continue
            @test g.z₀ ≈ l36_fd(z₀ -> value(policy, m, loss, starts, z₀, ρ, (; θ)), z₀) atol = 1e-7
            @test g.ρ[1] ≈ only(l36_fd(r -> value(policy, m, loss, starts, z₀, [r; Inf], (; θ)), ρ[1:1])) atol = 1e-7
        end
    end

    several = Bool[]
    @testset "random relations against differences ($name, $seed)" for name in (:mixture, :product, :network), seed in 1:3
        rng, s = Xoshiro(seed), VPSDE()
        nodes = noisefree_nodes(3; levels = (0.02, 0.05))
        ρ = [0.5 + rand(rng), 0.8, Inf]
        mixture(J, width) = NoisePredictor(GaussianMixtureEps(s, 1.5 .* randn(rng, 3, J); s = width), s)
        relation(p) = ImplicitDiffusion(p, nodes; λ = density_lambda(s, nodes))
        m, ps, st = if name === :network
            net = EnergyNetwork(Lux.Chain(Lux.Dense(4 => 12, tanh), Lux.Dense(12 => 1)); reference = (zeros(3), ones(3)))
            p = NoisePredictor(net, s; ad = AutoZygote(), input = (x, t) -> vcat(x, t))
            θ, st = LuxCore.setup(rng, p)
            relation(p), Lux.f64(θ), st
        else
            p = mixture(4, 0.5)
            θ = (μ = p.model.μ₀,)
            name === :mixture ? (relation(p), θ, (;)) :
                (q = mixture(3, 0.7); (ProductRelation(relation(p), relation(q); weights = [1.0, 0.5]), (θ, (μ = q.model.μ₀,)), ((;), (;))))
        end
        z₀ = [0.3, -0.2, 0.4] .* randn(rng, 3)
        sols, _ = implicit_roots(m, z₀, ρ, ps, st; nstarts = 30, spread = 1.5, tol = 1e-12)
        a = randn(rng, 3)
        loss(z) = (sin(dot(a, z)) + z[1]^2, cos(dot(a, z)) .* a .+ [2z[1], 0, 0])
        name === :mixture && push!(several, length(sols) > 1)
        move(ps, d, h) = VariationalDiffusion._axpy(h, d, ps)
        direction(x::AbstractArray) = randn(rng, size(x)...)
        direction(x) = map(direction, x)
        for policy in (ExpectationDerivative(), BranchDerivative(select = :lowest_energy, within = 0), UnrolledDerivative(6; step = 0.02))
            start = policy isa UnrolledDerivative ? [0.5, 0.1, z₀[3]] : sols
            g = implicit_gradient(policy, m, loss, start, z₀, ρ, ps, st)
            value(z₀, ρ, ps) = policy isa UnrolledDerivative ? implicit_gradient(policy, m, loss, start, z₀, ρ, ps, st).value :
                implicit_gradient(policy, m, loss, [first(implicit_infer(m, z₀, ρ, ps, st; z_init = r.z, tol = 1e-12)) for r in sols], z₀, ρ, ps, st).value
            @test g.z₀ ≈ l36_fd(x -> value(x, ρ, ps), z₀) rtol = 1e-5 atol = 1e-7
            @test g.ρ[1:2] ≈ l36_fd(x -> value(z₀, [x; Inf], ps), ρ[1:2]) rtol = 1e-5 atol = 1e-7
            d = direction(ps)
            h = 1e-5
            slope = (value(z₀, ρ, move(ps, d, h)) - value(z₀, ρ, move(ps, d, -h))) / 2h
            @test l36_dot(g.ps, d) ≈ slope rtol = 1e-5 atol = 1e-7
        end
    end

    @test any(several)                                                                # some of them have more than one answer

    @testset "what is refused" begin
        m, ps, ρ, z₀ = L36Energy(l36_wells), (θ = [0.0, 0.0],), [0.0, Inf], [0.0, 0.1]
        sols = [l36_solve(m, z₀, ρ, ps, [u, 0.1]) for u in (1, -1)]
        args = (z₀, ρ, ps, (;))
        @test_throws "is there twice" implicit_gradient(ExpectationDerivative(), m, l36_y, sols[[1, 1]], args...)
        @test_throws "needs DenseSolve" implicit_gradient(ExpectationDerivative(), m, l36_y, sols, args...; linsolve = KrylovSolve())
        @test_throws "no answer was given" implicit_gradient(ExpectationDerivative(), m, l36_y, sols[1:0], args...)
        @test_throws "needs solutions" implicit_gradient(m, l36_y, z₀, args...)
        @test_throws "needs the start" implicit_gradient(UnrolledDerivative(3), m, l36_y, sols[1], args...)
        @test_throws "one orbit" implicit_gradient(ObservableDerivative((zeros(2, 2),)), m, l36_y, sols, args...)
        @test_throws DimensionMismatch implicit_gradient(m, z -> (z[1], [1.0]), sols[1], args...)
        @test_throws "generators of the orbit" ObservableDerivative(())
        @test_throws "wrt must name" ObservableDerivative((L36_TURN,); wrt = (:θ,))
        @test_throws "select must be" BranchDerivative(select = :first)
        @test_throws "steps must not" UnrolledDerivative(-1)
        # a field without an energy has no weights and no lowest answer, but a loss can select
        pred = NoisePredictor((x, t) -> x, VPSDE())
        field = ImplicitDiffusion(pred, noisefree_nodes(2, 0.02))
        two = [l36_sol([1.0, 0.1]), l36_sol([-1.0, 0.1])]
        for p in (ExpectationDerivative(), BranchDerivative(select = :lowest_energy))
            @test_throws "a relation with an energy" implicit_gradient(p, field, l36_y, two, z₀, ρ, (;), (;))
        end
    end

    @testset "matrix-free" begin
        m, ps, z₀, ρ = L36Energy(l36_circle), (θ = [0.0, 0.0],), [0.0, 0.0, 1.0], [0.0, 0.0, Inf]
        sol = l36_sol([cos(0.7), sin(0.7), 1.0])
        size²(z) = (z[1]^2 + z[2]^2, [2z[1], 2z[2], 0.0])
        p = ObservableDerivative((L36_TURN,); wrt = :z₀)
        @test implicit_gradient(p, m, size², sol, z₀, ρ, ps, (;); linsolve = KrylovSolve()).z₀ ≈ [0, 0, 1] atol = 1e-6
    end
end
