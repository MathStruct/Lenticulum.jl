# LP-125, R4 to R8: host and device arguments together, integer and empty device inputs, printing. Device arrays are JLArrays.
using LenticulumCore, LinearAlgebra, Test, ForwardDiff, ExponentialFamily
using ADTypes: AutoForwardDiff
using DifferentiationInterface: DifferentiationInterface
using JLArrays: JLArrays, JLArray
JLArrays.allowscalar(false)

@testset "LP-125 R4: gauss_newton_metric of host and device" begin
    M, J = [2.0 0.5; 0.5 1.0], [1.0 2.0; 3.0 4.0]
    want = Matrix(gauss_newton_metric(SquaredNorm(M), J))
    for (m, j) in ((JLArray(M), J), (M, JLArray(J)), (JLArray(M), JLArray(J)))
        G = gauss_newton_metric(SquaredNorm(m), j)
        @test parent(G) isa JLArray && Array(parent(G)) ≈ want
    end
end

@testset "LP-125 R5: sample moments of host and device" begin
    X, w = [1.0 3.0 4.0; 2.0 4.0 -1.0], [0.5, 0.2, 0.3]; b = SampleBelief(X, w)
    for (x, v) in ((X, JLArray(w)), (JLArray(X), w), (JLArray(X), JLArray(w)), ([X[:, i] for i in 1:3], JLArray(w)))
        @test Array(belief_mean(SampleBelief(x, v))) ≈ belief_mean(b)
        @test Array(belief_cov(SampleBelief(x, v))) ≈ belief_cov(b)
    end
end

@testset "LP-125 R6: a univariate distribution of a device belief" begin
    want = as_distribution(GaussianBelief([1.0], fill(2.0, 1, 1)); univariate = true)
    for Λ in (JLArray(fill(2.0, 1, 1)), Diagonal(JLArray([2.0])))
        @test as_distribution(GaussianBelief(JLArray([1.0]), Λ); univariate = true) == want
    end
    @test as_distribution(GaussianBelief(JLArray([1.0, 2.0]), Diagonal(JLArray([2.0, 3.0])))) == as_distribution(GaussianBelief([1.0, 2.0], [2.0 0; 0 3]))
end

@testset "LP-125 R7: ForwardDiff on integer and empty device inputs" begin
    ad = AutoForwardDiff()
    @test Array(LenticulumCore._gradient(ad, x -> sum(x) / 2, JLArray([1, 2]))) == [0.5, 0.5]
    @test Array(LenticulumCore._jacobian(ad, x -> x ./ 2, JLArray([1, 2]))) == [0.5 0; 0 0.5]
    for (f, n) in ((identity, 0), (x -> JLArray(Float32[1, 2]) .+ sum(x), 2))
        J = LenticulumCore._jacobian(ad, f, JLArray(Float32[]))
        @test J isa JLArray{Float32,2} && size(J) == (n, 0)
    end
end

@testset "LP-125 R8: printing a device belief" begin
    Λ, η = [2.0 0.5; 0.5 1.0], JLArray([1.0, 2.0])
    plain = repr(GaussianBelief(η, JLArray(Λ)))
    for W in (Symmetric, x -> Symmetric(x, :L))
        @test repr(GaussianBelief(η, W(JLArray(Λ)))) == replace(plain, repr(JLArray(Λ)) => "Symmetric($(repr(JLArray(Λ))))")
    end
end
