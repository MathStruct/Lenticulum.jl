# Q15: the graphs that run while the package is precompiled. A workload that fails breaks `using`, so the
# suite notices; here: its gradients are finite and do not depend on the backend, also through an AD package.
using ADTypes, DifferentiationInterface, ForwardDiff, Lenticulum, LinearAlgebra, Zygote
@testset "Q15 precompile workload" begin
    flat(x) = x isa AbstractArray ? vec(x) : reduce(vcat, map(flat, values(x)); init = Float64[])
    grads = [flat(Lenticulum.Workload.first_gradient(ad)) for ad in (nothing, AutoForwardDiff(), AutoZygote())]
    @test all(isfinite, grads[2]) && !iszero(grads[2])
    @test grads[3] ≈ grads[2]
    @test isapprox(grads[1], grads[2]; rtol = 1e-5)

    # the EM half: a finite free energy that falls
    _, Fs, _ = Lenticulum.Workload.first_fit()
    @test length(Fs) == 3 && all(isfinite, Fs) && issorted(Fs; rev = true) && last(Fs) < first(Fs)

    # Q51, switches: the free energy of the one-cluster graph is −log p(y), here by enumerating the switches: given them y is
    # Gaussian with means cumsum(±1) and covariance V + 0.3 I, V_ij = 1 + 0.1 (min(i, j) − 1)
    ys, C = [-0.5, 0.0, 0.5], [1 + 0.1 * (min(i, j) - 1) + 0.3 * (i == j) for i in 1:3, j in 1:3]
    p = sum(Iterators.product(1:2, 1:2)) do (j, k)
        r = ys - cumsum([0.0, (-1.0, 1.0)[j], (-1.0, 1.0)[k]])
        (0.4, 0.6)[j] * (0.4, 0.6)[k] * exp(-r' * (C \ r) / 2) / sqrt((2π)^3 * det(C))
    end
    @test Lenticulum.Workload.first_switches() ≈ -log(p) rtol = 1e-10

    # a fresh process: the package image holds compiled code and no data of the workload
    code = "using Lenticulum; print(length(Lenticulum._RANK_MEMO), ' ', length(Lenticulum.Mycelium._INDEX_CACHE))"
    @test readchomp(`$(Base.julia_cmd()) --project=$(Base.active_project()) -e $code`) == "0 0"
end
