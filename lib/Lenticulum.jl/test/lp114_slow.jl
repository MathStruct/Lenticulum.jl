using Lenticulum: SwitchingConstraintFactor
using Mycelium: Mycelium
using Test: @test, @testset
using Zygote: Zygote

@testset "LP-114 (Q42): LT-M11d Zygote through switching block scores" begin
    f = SwitchingConstraintFactor((x = 1,), 2, 1; output = :x)
    block = (x = Mycelium.PointBlock(fill(3.0, 1, 2)),)
    replicas = [f, f]
    function score(b)
        ps = (A = (;), b = [0.0 b], logw = zeros(2))
        messages = first(Mycelium.factor_messages(replicas, :k, nothing, block, fill(nothing, 2), ps, (;)))
        return messages.logp[1, 1]
    end
    h = 1e-5
    finite = (score(2.0+h)-score(2.0-h))/(2h)
    @test finite ≈ -10 rtol=1e-8
    @test only(Zygote.gradient(score, 2.0)) ≈ finite rtol=1e-8
end
