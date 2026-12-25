# Q15: the graphs that run while the package is precompiled. A workload that fails breaks `using`, so the
# suite notices; here: its gradients are finite and do not depend on the backend, also through an AD package.
using ADTypes, DifferentiationInterface, ForwardDiff, Zygote
@testset "Q15 precompile workload" begin
    flat(x) = x isa AbstractArray ? vec(x) : reduce(vcat, map(flat, values(x)); init = Float64[])
    grads = [flat(Lenticulum.Workload.first_gradient(ad)) for ad in (nothing, AutoForwardDiff(), AutoZygote())]
    @test all(isfinite, grads[2]) && !iszero(grads[2])
    @test grads[3] ≈ grads[2]
    @test isapprox(grads[1], grads[2]; rtol = 1e-5)

    # the EM half: a finite free energy that falls
    _, Fs, _ = Lenticulum.Workload.first_fit()
    @test length(Fs) == 3 && all(isfinite, Fs) && issorted(Fs; rev = true) && last(Fs) < first(Fs)

    # a fresh process: the package image holds compiled code and no data of the workload
    code = "using Lenticulum; print(length(Lenticulum._RANK_MEMO), ' ', length(Lenticulum.Mycelium._INDEX_CACHE))"
    @test readchomp(`$(Base.julia_cmd()) --project=$(Base.active_project()) -e $code`) == "0 0"
end
