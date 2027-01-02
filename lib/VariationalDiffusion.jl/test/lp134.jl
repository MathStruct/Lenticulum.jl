# LP-134: two answers are compared on the free coordinates. A hard-clamped coordinate is the same in all of them, and a large one made different answers count as one.
using VariationalDiffusion, Test, LinearAlgebra, LuxCore, LenticulumCore
using Random: Xoshiro
import ForwardDiff

# A relation given by an energy U(z) in closed form.
struct LP134Energy{F} <: VariationalDiffusion.AbstractImplicitRelation
    U::F
end
VariationalDiffusion._has_energy(::LP134Energy) = true
VariationalDiffusion.implicit_energy(m::LP134Energy, z, ps, st) = (m.U(z), st)
VariationalDiffusion.prior_field(m::LP134Energy, z, ps, st) = (ForwardDiff.gradient(m.U, z), st)
VariationalDiffusion.prior_jacobian(m::LP134Energy, z, ps, st; coords = :) = ForwardDiff.hessian(m.U, z)[coords, coords]

# a mixture of Gaussians as a relation, with its parameters and state
function lp134_mixture(μ; s, weights = nothing)
    sched = VPSDE()
    m = ImplicitDiffusion(NoisePredictor(GaussianMixtureEps(sched, μ; s = eltype(μ)(s), weights), sched), noisefree_nodes(size(μ, 1); levels = [0.02]))
    return (m, LuxCore.setup(Xoshiro(0), m.predictor)...)
end

# The stable answers of a query with one free coordinate, the first, by brute force: where the residual changes from negative to positive on a fine grid, then bisection.
function lp134_count(m, z₀, ρ, ps, st, lo, hi; n = 6001)
    r(y) = first(implicit_residual(m, [y; z₀[2:end]], z₀, ρ, ps, st))[1]
    ys = range(lo, hi; length = n)
    rs = r.(ys)
    return map(filter(i -> rs[i] < 0 <= rs[i + 1], 1:(n - 1))) do i
        a, b = ys[i], ys[i + 1]
        for _ in 1:60
            c = (a + b) / 2
            r(c) < 0 ? (a = c) : (b = c)
        end
        (a + b) / 2
    end
end

@testset verbose = true "LP-134: answers are compared on the free coordinates" begin
    @testset "two answers beside a clamp of $c ($T)" for T in (Float64, Float32), c in (1, 100, 1000, 10_000)
        m, ps, st = lp134_mixture(T[1 -1; c c]; s = 0.2)
        z₀, ρ = T[0, c], T[0, Inf]
        query = (m, z₀, ρ, ps, st)
        starts = [T[1, c], T[-1, c], T[1, c]]
        roots, = implicit_roots(query...; starts)
        @test length(roots) == 2                                                       # and the answer found twice is there once
        mix, = implicit_mixture(query...; starts)
        @test length(mix.components) == 2
        @test sum(mixture_weights(mix) .* [belief_mean(g)[1] for g in mix.components]) ≈ 0 atol = 1e-3
        for (k, r) in enumerate(roots)
            report, = query_report(query...; z_init = r.z, starts)
            @test length(report.roots) == 2
            @test report.rank > 0
            @test report.roots[report.rank].z[1] ≈ r.z[1] atol = 1e-3
            @test :other_roots in report.flags
        end
        # many queries at once
        answers, = implicit_classify(m, reshape(z₀, 2, 1), ρ, ps, st; label = 1:1, classes = T[1 -1])
        @test length(only(answers).mixture.components) == 2
    end

    @testset "random mixtures against a count by brute force (clamp $c)" for c in (0.0, 1e2, 1e4, 1e5, 1e6)
        rng = Xoshiro(134)
        several = 0
        for _ in 1:12
            K = rand(rng, 2:5)
            μ = vcat(6 .* rand(rng, 1, K) .- 3, c .+ 0.1 .* randn(rng, 2, K))
            m, ps, st = lp134_mixture(μ; s = 0.15 + 0.2rand(rng), weights = 0.2 .+ rand(rng, K))
            z₀, ρ = [randn(rng), c, c], [0.5rand(rng), Inf, Inf]
            exact = lp134_count(m, z₀, ρ, ps, st, -4, 4)
            starts = [[y, c, c] for y in range(-3.5, 3.5; length = 60)]
            roots, = implicit_roots(m, z₀, ρ, ps, st; starts)
            @test length(roots) == length(exact)
            @test length(first(implicit_roots(m, z₀, ρ, ps, st; starts, linsolve = KrylovSolve()))) == length(exact)
            @test sort([r.z[1] for r in roots]) ≈ exact atol = (c < 1e6 ? 1e-3 : 3e-2)     # the solver stops at a residual relative to the clamp too
            several += length(exact) > 1
        end
        @test several >= 4                                                             # the instances do test something
    end

    @testset "two circles beside a clamp of $c" for c in (1.0, 1e4)
        m = LP134Energy(z -> (s = z[1]^2 + z[2]^2; ((s - 1) * (s - 4))^2 / 8))
        turn = [0 -1.0 0; 1 0 0; 0 0 0]
        query = (m, [0.0, 0, c], [0.0, 0, Inf], (;), (;))
        on(r, φ) = [r * cos(φ), r * sin(φ), c]
        starts = [on(1.05, 0.3), on(1.95, 2.0), on(0.97, 4.0), on(2.04, 5.0)]
        roots, = implicit_roots(query...; starts, generators = (turn,))
        @test length(roots) == 2
        @test sort([norm(r.z[1:2]) for r in roots]) ≈ [1, length(roots)] atol = 1e-5                 # the solver's tolerance is relative to the clamp too
        # the rank of a solution elsewhere on a circle
        for φ in (1.0, 3.0), r in (1, 2)
            sol, = implicit_infer(query...; z_init = on(1.01r, φ), generators = (turn,))
            rank = VariationalDiffusion._match_root_rank(DenseSolve(), query[1], sol, roots, query[2:end]..., (turn,), 1e-3)
            @test rank > 0 && isapprox(norm(roots[rank].z[1:2]), r; atol = 1e-5)
        end
        # Known limit, older than LP-134: the round trip of the report clamps what the generator turns, and throws.
        @test_broken first(query_report(query...; z_init = on(1.01, 1.0), starts, generators = (turn,))) isa QueryReport
    end

    @testset "a query that carries derivatives (clamp $c)" for c in (1.0, 1e5)
        m, ps, st = lp134_mixture([1.0 -1; c c]; s = 0.2)
        dual(x) = ForwardDiff.Dual(x, 1.0)
        starts = [dual.([y, c]) for y in range(-1.5, 1.5; length = 20)]
        # one answer is reached with different derivatives of the size of the rounding; the norm of their difference is NaN
        roots, = implicit_roots(m, dual.([0.0, c]), [0.0, Inf], ps, st; starts)
        @test sort([ForwardDiff.value(r.z[1]) for r in roots]) ≈ [-1, 1] atol = 1e-3
        rank(z) = VariationalDiffusion._match_root_rank(DenseSolve(), m, ImplicitSolution(z, 0.0, 0, true, true), roots, dual.([0.0, c]), [0.0, Inf], ps, st, (), 1e-3)
        @test sort([rank([1.0, c]), rank([-1.0, c])]) == [1, 2]
    end

    @testset "a solution at another clamp is not among the answers" begin
        m, ps, st = lp134_mixture([1.0 -1; 100 100]; s = 0.2)
        query = (m, [0.0, 100], [0.0, Inf], ps, st)
        starts = [[1.0, 100], [-1.0, 100]]
        sol = first(implicit_roots(query...; starts))[1]
        report(z) = first(query_report(query...; starts, solution = ImplicitSolution(z, sol.residual, 0, true, true)))
        @test report(sol.z).rank > 0
        @test report([sol.z[1], 90.0]).rank == 0
    end
end
