# Q15: the graphs that run while the package is precompiled. A workload that fails breaks `using`, so the
# suite notices; here: its results are finite and do not depend on the backend, also through an AD package.
using ADTypes, DifferentiationInterface, ForwardDiff, Zygote
@testset "Q15 precompile workload" begin
    flat(x) = x isa AbstractArray ? vec(x) : reduce(vcat, map(flat, values(x)); init = Float64[])
    grads = [flat(Lenticulum.Workload.first_gradient(ad)) for ad in (nothing, AutoForwardDiff(), AutoZygote())]
    @test all(isfinite, grads[2]) && !iszero(grads[2])
    @test grads[3] ≈ grads[2]
    @test isapprox(grads[1], grads[2]; rtol = 1e-5)
end
