# Regression tests of the review of #318 (LP-133): every testset is one finding, reproduced before it was fixed. Relations and helpers are those of `l36_derivative_policies.jl`.
@isdefined(L36Energy) || include("l36_derivative_policies.jl")

@testset verbose = true "L36: findings of the review" begin
    l36_warnings(f) = (logger = Test.TestLogger(min_level = Base.CoreLogging.Warn); (Base.CoreLogging.with_logger(f, logger), length(logger.logs)))

    @testset "1: a loss that fills one buffer" begin
        m, ps, z₀, ρ = L36Energy((z, θ) -> ((z[1] - θ[1] - 2)^2 - 1)^2), (θ = [0.0],), [0.0], [0.0]
        sols = [l36_sol([1.0]), l36_sol([3.0])]
        buffer = zeros(1)
        filling(z) = (z[1]^2 / 2, buffer .= z)
        fresh(z) = (z[1]^2 / 2, copy(z))
        for policy in (BranchDerivative(select = :lowest_loss), ExpectationDerivative())
            a, b = implicit_gradient(policy, m, filling, sols, z₀, ρ, ps, (;)), implicit_gradient(policy, m, fresh, sols, z₀, ρ, ps, (;))
            @test a == b
        end
        g = implicit_gradient(BranchDerivative(select = :lowest_loss), m, filling, sols, z₀, ρ, ps, (;))
        @test g.ps.θ ≈ [1]
        @test g.margin ≈ 2                                                            # the gap is 4, the slopes are 1 and 3
    end

    @testset "2: a small loss does not silence the guards ($T, $scale)" for T in (Float32, Float64), scale in (1.0, 1e-23, 1e-30)
        m, z₀, ρ, ps = L36Energy((z, θ) -> ((z[1] - θ[1])^2 - 1)^2 / 8), T[0], T[0], (θ = T[0],)
        near = T === Float32 ? 5f-6 : 5e-10
        loss(z) = (T(scale) * (z[1] - near)^2 / 2, T(scale) .* (z .- near))
        @test_throws "two answers tie" implicit_gradient(BranchDerivative(select = :lowest_loss), m, loss, [l36_sol(T[1]), l36_sol(T[-1])], z₀, ρ, ps, (;))
        # the comparison at other points of an orbit
        circle, args = L36Energy(l36_circle), (T[0, 0, 1], T[0, 0, Inf], (θ = T[0, 0],), (;))
        size²(z) = (T(scale) * (z[1]^2 + z[2]^2), T(scale) .* [2z[1], 2z[2], 0])
        height(z) = (T(scale) * z[1], T(scale) .* [1, 0, 0])
        turn = (T.(L36_TURN),)
        @test_throws "the gradient in ps depends" implicit_gradient(ObservableDerivative(turn), circle, size², l36_sol(T[0.6, 0.8, 1]), args...)
        @test_throws "no observable of the orbit" implicit_gradient(ObservableDerivative(turn), circle, height, l36_sol(T[1, 0, 1]), args...)
        @test implicit_gradient(ObservableDerivative(turn; wrt = :z₀), circle, size², l36_sol(T[0.6, 0.8, 1]), args...).z₀ ./ T(scale) ≈ [0, 0, 1] atol = 1e-3
    end

    @testset "3: a curvature that changes within the step of its difference ($T)" for T in (Float32, Float64)
        m, z₀, ρ, ps = L36Energy((z, θ) -> (u = z[1]; a = z[2]; (u^2 - a^2)^2 / (8a^2) + θ[1] * u * (u^2 - a^2)^2 / (8a^3))), T[0, 0], T[0, Inf], (θ = T[0],)
        for a in (1, 0.1, 0.01)
            loss(z) = (z[1] / z[2], [1 / z[2], 0])
            sols = [l36_sol(T[a, a]), l36_sol(T[-a, a])]
            g, warnings = l36_warnings(() -> implicit_gradient(ExpectationDerivative(), m, loss, sols, T[0, a], ρ, ps, (;)))
            off = abs(g.ps.θ[1] + 0.5) / 0.5
            @test off < 0.01 || warnings > 0
            a == 1 && @test warnings == 0 && off < 1e-3
            T === Float64 && @test warnings == 0 && off < 1e-5
        end
        # a slope that is zero, or only rounding, raises no alarm
        flat = L36Energy((z, θ) -> (z[1] - θ[1])^2 / 2)
        @test l36_warnings(() -> implicit_gradient(ExpectationDerivative(), flat, l36_y, l36_sol(T[0, 0]), T[0, 0], ρ, ps, (;)))[2] == 0
    end

    @testset "4: the unrolled iteration keeps the widest type" begin
        m, ps = L36Energy((z, θ) -> z[1]^2 / 2), (θ = Float64[],)
        value(z) = (z[1], ones(Float32, 1))
        @test implicit_gradient(UnrolledDerivative(0), m, value, Float32[0], [16777217.0], [Inf], ps, (;)).value === 16777217.0
        # the targets, the precisions and the seed in turn
        args64 = ([0.1], [0.3], [0.7], [1.0])
        exact = implicit_gradient(UnrolledDerivative(5), m, z -> (z[1], args64[4]), args64[1], args64[2], args64[3], ps, (;))
        @test eltype(exact.z₀) === Float64
        mixed = implicit_gradient(UnrolledDerivative(5), m, value, args64[1], args64[2], args64[3], ps, (;))
        @test mixed.z₀ ≈ exact.z₀ rtol = 1e-14
        @test eltype(implicit_gradient(UnrolledDerivative(5), m, value, Float32[0.1], Float32[0.3], Float32[0.7], (θ = Float32[],), (;)).z₀) === Float32
    end

    @testset "5: two answers beside a large clamp are two" begin
        m, ps, z₀, ρ = L36Energy((z, θ) -> (z[1]^2 - 1)^2 / 8 + θ[1] * z[1]), (θ = [0.0],), [0.0, 1e4], [0.0, Inf]
        sols = [l36_sol([1.0, 1e4]), l36_sol([-1.0, 1e4])]
        @test implicit_gradient(ExpectationDerivative(), m, l36_y, sols, z₀, ρ, ps, (;)).weights ≈ [0.5, 0.5]
        @test_throws "is there twice" implicit_gradient(ExpectationDerivative(), m, l36_y, [sols; l36_sol([1.0001, 1e4])], z₀, ρ, ps, (;))
        close = L36Energy((z, θ) -> ((z[1] / 1e-4)^2 - 1)^2 / 8)                          # answers 2e-4 apart
        pair = [l36_sol([1e-4, 1e4]), l36_sol([-1e-4, 1e4])]
        @test_throws "is there twice" implicit_gradient(ExpectationDerivative(), close, l36_y, pair, z₀, ρ, ps, (;))
        @test implicit_gradient(ExpectationDerivative(unique_tol = 1e-5), close, l36_y, pair, z₀, ρ, ps, (;)).weights ≈ [0.5, 0.5]
    end

    @testset "6: the lowest energy of one answer needs an energy too" begin
        field = ImplicitDiffusion(NoisePredictor((x, t) -> x, VPSDE()), noisefree_nodes(2, 0.02))
        for answers in (l36_sol([1.0, 0.1]), [l36_sol([1.0, 0.1])])
            @test_throws "a relation with an energy" implicit_gradient(BranchDerivative(select = :lowest_energy), field, l36_y, answers, [0.0, 0.1], [0.0, Inf], (;), (;))
        end
    end

    @testset "8: a constant loss has the gradient zero, whatever all energies share ($T, $common)" for T in (Float32, Float64), common in (1e3, 1e8)
        for tilt in 0.05:0.05:0.5
            m = L36Energy((z, θ) -> (z[1]^2 - 1)^2 / 4 + T(tilt) * (3z[1] - z[1]^3) / 2 + T(common) * θ[1])
            g = implicit_gradient(ExpectationDerivative(), m, z -> (T(0.7), zero(z)), [l36_sol(T[1]), l36_sol(T[-1])], T[0], T[0], (θ = T[0],), (;))
            @test g.value == T(0.7)
            @test abs(g.ps.θ[1]) <= 10 * eps(T)
        end
    end

    # the second look (L-026)
    @testset "second look, 2: the field is asked only after the clamps are in" begin
        m, ps = L36Energy((z, θ) -> (z[1] - log(z[2]))^2 / 2), (θ = Float64[],)
        from(c) = implicit_gradient(UnrolledDerivative(3), m, l36_y, [0.5, c], [0.0, 2.0], [0.0, Inf], ps, (;))
        @test from(-1.0) == from(2.0)
        @test from(-1.0).value ≈ log(2) + 0.95^3 * (0.5 - log(2))
    end

    @testset "second look, 3 and 4: a loss gradient that is a tuple, and losses in integers" begin
        m, ps, z₀, ρ = L36Energy((z, θ) -> ((z[1] - θ[1] - 2)^2 - 1)^2), (θ = [0.0],), [0.0], [0.0]
        sols = [l36_sol([1.0]), l36_sol([3.0])]
        for (policy, at) in ((BranchDerivative(select = :lowest_loss), sols), (ExpectationDerivative(), sols), (UnrolledDerivative(3), [1.2]))
            @test implicit_gradient(policy, m, z -> (z[1]^2 / 2, (z[1],)), at, z₀, ρ, ps, (;)) == implicit_gradient(policy, m, z -> (z[1]^2 / 2, [z[1]]), at, z₀, ρ, ps, (;))
            counted(T) = z -> (T(z[1] > 2 ? 1 : 3), [1.0])
            @test implicit_gradient(policy, m, counted(UInt), at, z₀, ρ, ps, (;)) == implicit_gradient(policy, m, counted(Float64), at, z₀, ρ, ps, (;))
        end
        # losses whose difference overflows end in an error, not in a number
        huge(z) = (z[1] > 2 ? 2f38 : -2f38, ones(Float32, 1))
        @test_throws ArgumentError implicit_gradient(ExpectationDerivative(), m, huge, [l36_sol(Float32[1]), l36_sol(Float32[3])], Float32[0], Float32[0], (θ = Float32[0],), (;))
    end
end
