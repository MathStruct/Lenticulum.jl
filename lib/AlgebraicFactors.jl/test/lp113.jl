using Adapt: adapt
using ForwardDiff: ForwardDiff
using JLArrays: JLArrays, JLArray

lp113_energy(f, msgs, Θ) = first(Mycelium.local_free_energy(f, msgs, (; Θ), (;)))

@testset "LP-113 AlgebraicFactors" begin
    @testset "LP-113 AF-H1" begin
        f = PolynomialFactor((u = 3,), ExponentTable(3, 1), 1; iterations = 1)
        site(f, Θ) = first(factor_message(f, :u, only(supported_polarities(f)), (;), nothing, (; Θ), (;)))
        for seed in 1:5
            b = site(f, randn(MersenneTwister(seed), 1, 4))
            @test b.improper
            @test !isproper(b)
        end
        full = PolynomialFactor((u = 1,), ExponentTable(1, 1), 1; iterations = 1)
        b = site(full, [-1.0 2.0])
        @test isproper(b)
        @test belief_mean(b) ≈ [0.5]
        @test belief_cov(b) ≈ [1.0;;]
    end

    @testset "LP-113 AF-H2" begin
        f = PolynomialFactor((x = 1, y = 1), ExponentTable(2, 1), 1)
        JLArrays.allowscalar(false)
        fd = adapt(JLArray, f)
        for T in (Float64, Float32)
            θ = T[0.3, 1.2, -0.8]
            msgs = (x = Gaussian(T[0.5], T[0.7;;]), y = DiracBelief(T[0.2]))
            devmsgs = (x = Gaussian(JLArray(T[0.5]), JLArray(T[0.7;;])),
                       y = DiracBelief(JLArray(T[0.2])))
            cpu(t) = sum(values(lp113_energy(f, msgs, reshape(t, 1, :)).parts))
            dev(t) = sum(values(lp113_energy(fd, devmsgs, JLArray(reshape(t, 1, :))).parts))
            @test dev(θ) isa T
            @test dev(θ) ≈ cpu(θ)
            @test ForwardDiff.gradient(dev, θ) ≈ ForwardDiff.gradient(cpu, θ)
        end
    end

    @testset "LP-113 AF-H3" begin
        f = PolynomialFactor((x = 2, y = 1), ExponentTable(3, 1), 1)
        Θ = [0.3 1.2 0.5 -0.8]
        v = [0.3, -0.7]
        Λ = v * v'
        near = copy(Λ)
        near[1, 2] = nextfloat(near[1, 2])
        energy(f, η, Λ, y, Θ) = lp113_energy(f, (x = GaussianBelief(η, Λ, true), y = DiracBelief(y)), Θ).parts
        η, y = [0.1, 0.2], [0.2]
        ref = values(energy(f, η, Λ, y, Θ))
        @test collect(values(energy(f, η, near, y, Θ))) ≈ collect(ref)
        @test_throws ArgumentError energy(f, η, [1.0 0.2; 0.0 1.0], y, Θ)
        @test_throws ArgumentError energy(f, η, [1.0 0.0; 0.0 -0.1], y, Θ)

        f3 = PolynomialFactor((x = 3, y = 1), ExponentTable(4, 1), 1)
        Θ3 = [0.1 0.3 -0.2 0.5 -0.8]
        w = randn(MersenneTwister(4), 3, 2)
        roundoff = w * w'
        @test all(isfinite, values(energy(f3, zeros(3), roundoff, y, Θ3)))

        JLArrays.allowscalar(false)
        fd = adapt(JLArray, f)
        @test collect(values(energy(fd, JLArray(η), JLArray(near), JLArray(y), JLArray(Θ)))) ≈ collect(ref)
    end
end
