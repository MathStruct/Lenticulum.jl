using Test, Random, LinearAlgebra, ImplicitLayers

include(joinpath(@__DIR__, "..", "..", "LenticulumCore.jl", "test", "support", "thread_safety.jl"))

@testset "Q9 shared dense IFT system" begin
    @info "Q9 ImplicitLayers" threads = Threads.nthreads()
    n = 12
    J = Matrix{Float64}(I, n, n) + 0.1 * randn(Xoshiro(9), n, n)
    count = max(4, 2 * Threads.nthreads())
    bs = [randn(Xoshiro(i), isodd(i) ? Float64 : Float32, n) for i in 1:count]
    for transposed in (false, true)
        fresh() = ImplicitLayers._dense_ift_system(J, transposed)
        expected = [ImplicitLayers._ift_solve(fresh(), b) for b in bs]
        for _ in 1:3
            system = fresh()
            results = q9_concurrent(; count) do i
                [ImplicitLayers._ift_solve(system, bs[i]) for _ in 1:4]
            end
            @test all(all(isequal(ref), solves) for (ref, solves) in zip(expected, results))
        end
    end
end
