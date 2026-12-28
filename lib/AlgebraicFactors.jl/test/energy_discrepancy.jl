# Energy discrepancy (L13) for an unnormalised toric factor on observed states, which the free energy can only collapse
# (LP-022). Oracles: with every configuration enumerated the loss has its minimum at the law, and on samples of random
# models it finds the parameters of the maximum likelihood fit of the normalised factor, up to its sampling error.
using AlgebraicFactors, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, Random, Test
using ADTypes, DifferentiationInterface, ForwardDiff, Zygote
using JLArrays: jl

@testset "L13: toric factors by energy discrepancy" begin
    names, sizes = (:a, :b), (2, 3)
    A = vcat(independence(names, sizes)[[1, 3, 4], :], [1 0 0 0 0 0; 0 0 1 0 0 0])         # interactions; no constant, full rank
    @test rank(vcat(A, ones(Int, 1, 6))) == 6                                                # so η is determined
    f = ToricFactor(names, sizes, A)
    states = [(a = i, b = j) for j in 1:3 for i in 1:2]
    loss(points, P; kw...) = p -> energy_discrepancy(f, points, P, p, (;); kw...)
    kernels = (a = LabelPerturbation(1:2), b = LabelPerturbation(1:3))

    # Every configuration of one data point and M = 2 uniform states, for p = n/Σn: no sampling error.
    n = [3, 1, 2, 4, 1, 2]
    η = vec(hcat(A', ones(6)) \ log.(n))[1:5]                                                 # n ∝ exp(A'η), exactly
    pairs = [(s, t) for s in states for t in states]
    data = [states[k] for k in 1:6 for _ in 1:n[k]]
    points = repeat(data; inner = length(pairs))
    P = reduce(hcat, [[s, t] for _ in data for (s, t) in pairs])
    @test norm(parameter_gradient(loss(points, P), (η = η,); ad = AutoForwardDiff()).η) < 1e-14
    @test norm(parameter_gradient(loss(points, P; w = 0), (η = η,); ad = AutoForwardDiff()).η) > 1e-2      # w = 0 is biased

    # Random models, sampled; with the default kernel and with one that keeps half of the labels.
    rng = Xoshiro(13)
    fnorm = ToricFactor(names, sizes, A; normalised = true)
    for probability in (1.0, 0.5), _ in 1:2
        truth = randn(rng, 5) .* 0.8
        logp = -[first(LenticulumCore.energy(fnorm, (s.a, s.b), (η = truth,), (;))) for s in states]
        c = cumsum(exp.(logp))
        pts = [states[min(searchsortedfirst(c, rand(rng)), 6)] for _ in 1:4000]
        Q = perturbed_points(rng, pts, map(k -> LabelPerturbation(k.labels; probability), kernels); M = 8)
        # the energies are linear in η, so the fit is on the columns of A; the factor gives the same loss
        col(s) = A[:, s.a + 2 * (s.b - 1)]
        Φ, Ψ = -reduce(hcat, col.(pts))', -reduce(hcat, col.(vec(Q)))'
        fast(η) = energy_discrepancy(Φ * η, reshape(Ψ * η, size(Q)))
        @test fast(truth) ≈ loss(pts, Q)((η = truth,)) rtol = 1e-10
        η̂ = zeros(5)
        for _ in 1:15
            η̂ -= ForwardDiff.hessian(fast, η̂) \ ForwardDiff.gradient(fast, η̂)
        end
        @test norm(ForwardDiff.gradient(fast, η̂)) < 1e-10
        q = exp.(A' * η̂); q ./= sum(q)
        # the likelihood alone has the error √(p(1−p)/N); the kernels here cost less than a factor of 3 in it
        @test all(abs.(q .- exp.(logp)) .< 4.5 * 3 .* sqrt.(exp.(logp) ./ 4000))
        small = (pts[1:15], Q[:, 1:15])
        reference = parameter_gradient(loss(small...), (η = truth,))
        for ad in (AutoForwardDiff(), AutoZygote())
            @test parameter_gradient(loss(small...), (η = truth,); ad).η ≈ reference.η rtol = 1e-6
        end
    end
end

# The entropy of a belief with excluded states took 0 · log 0 = NaN under ForwardDiff, so the free energy at observed states had
# no derivative there. Oracle: at a point it is −η'a_x, plus log Σ exp(η'a) when normalised.
@testset "L13: the free energy of a toric factor at points has a derivative" begin
    rng = Xoshiro(1)
    A = rand(rng, 0:2, 3, 6)
    grid = CartesianIndices((2, 3))
    for normalised in (false, true), _ in 1:3
        f, η, k = ToricFactor((:a, :b), (2, 3), A; normalised), randn(rng, 3), rand(rng, 1:6)
        msgs = (a = DiracBelief(grid[k][1]), b = DiracBelief(grid[k][2]))
        p = exp.(A' * η); p ./= sum(p)
        exact = -A[:, k] .+ normalised .* (A * p)
        F(η) = first(Mycelium.local_free_energy(f, msgs, (η = η,), (;)))
        @test ForwardDiff.gradient(F, η) ≈ exact rtol = 1e-12
        @test only(Zygote.gradient(F, η)) ≈ exact rtol = 1e-12
    end
end

# Review L-005, finding 3: only −Inf is an excluded state. And states excluded beside others, against central differences.
@testset "L13: excluded states of a toric factor" begin
    for wrap in (identity, jl)                                                  # the two branches: host and device
        expected(q, E) = AlgebraicFactors._expected_energy(wrap(q), wrap(E))
        shannon(q) = AlgebraicFactors._shannon(wrap(q))
        @test expected([-Inf, 0.0], [1.0, 2.0]) == 2 && shannon([-Inf, log(0.5), log(0.5)]) ≈ log(2)
        @test expected([Inf, 0.0], [1.0, 2.0]) == Inf                             # +Inf is not masked
        @test shannon([Inf, 0.0]) == -Inf
        @test ForwardDiff.gradient(t -> expected(oftype.(t[1], [-Inf, 0.0]) .+ t, t .+ [1.0, 2.0]), zeros(2)) ≈ [0, 3]
        @test ForwardDiff.gradient(shannon, [-Inf, 0.0]) ≈ [0, -1]
    end
    # and invalid log weights are refused also as duals (review L-007, finding 3.1)
    dual(v, d) = ForwardDiff.Dual(v, d)
    for wrap in (identity, jl)
        lognormalise(l) = AlgebraicFactors._lognormalise(wrap(l))
        @test_throws "zero weight" lognormalise([dual(-Inf, 1.0), dual(-Inf, -2.0)])
        @test_throws "invalid" lognormalise([dual(Inf, 1.0), dual(0.0, 1.0)])
        @test_throws "invalid" lognormalise([dual(NaN, 1.0), dual(0.0, 1.0)])
        some = Array(lognormalise([dual(-Inf, 1.0), dual(log(3.0), 1.0), dual(0.0, 0.0)]))
        @test ForwardDiff.value.(some) ≈ [-Inf, log(0.75), log(0.25)]
        @test [ForwardDiff.partials(s, 1) for s in some[2:3]] ≈ [0.25, -0.75]
    end
    rng = Xoshiro(2)
    A = rand(rng, 0:2, 3, 6)
    for normalised in (false, true)
        f, η = ToricFactor((:a, :b), (2, 3), A; normalised), randn(rng, 3)
        msgs = (a = CategoricalBelief([0.6, 0.4]), b = CategoricalBelief([0.7, 0.0, 0.3]))
        F(η) = first(Mycelium.local_free_energy(f, msgs, (η = η,), (;)))
        slope = [(F(η .+ 1e-5 .* ((1:3) .== i)) - F(η .- 1e-5 .* ((1:3) .== i))) / 2e-5 for i in 1:3]
        @test ForwardDiff.gradient(F, η) ≈ slope rtol = 1e-7
    end
end
