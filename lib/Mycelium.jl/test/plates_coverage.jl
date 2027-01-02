# Q60: the branch of `plates.jl` that no other test of this package reaches.
@testset "A plate weight outside Rational{Int} is refused (Q60)" begin
    for weight in (big(10)^30, big(1) // big(10)^30)
        @test_throws "cannot be held as a Rational{Int}" plate!((p, i) -> nothing, GraphBuilder(), :rep, 2; weight)
    end
end
