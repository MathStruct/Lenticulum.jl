using Test, Lenticulum

include(joinpath(@__DIR__, "..", "..", "LenticulumCore.jl", "test", "support", "thread_safety.jl"))

@testset "Q9 shared rank memo" begin
    @info "Q9 Lenticulum" threads = Threads.nthreads()
    count = max(4, 2 * Threads.nthreads())
    per_task = cld(Lenticulum._RANK_MEMO_MAX + 1, count)
    matrix(i, k) = (isodd(i) ? Float32 : Float64)[1 k; 0 (isodd(k) ? 0 : 1)]
    reference = [[Lenticulum._rank_deficient_svd(matrix(i, k)) for k in 1:per_task] for i in 1:count]
    same = [1.0 2.0; 0.0 0.0]
    for _ in 1:3
        results = q9_concurrent(; count) do i
            map(1:per_task) do k
                a = matrix(i, k)
                r = Lenticulum._rank_deficient(a)
                (r, Lenticulum._rank_deficient(a), Lenticulum._rank_deficient(same))
            end
        end
        @test all(result == [(r, r, true) for r in ref] for (result, ref) in zip(results, reference))
        @test lock(() -> length(Lenticulum._RANK_MEMO) <= Lenticulum._RANK_MEMO_MAX,
                   Lenticulum._RANK_MEMO_LOCK)
    end
end
