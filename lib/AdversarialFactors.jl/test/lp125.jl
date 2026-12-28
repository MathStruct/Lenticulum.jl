# LP-125: a particle weight of +Inf under ForwardDiff. A dual with the value Inf equals Inf only if its partials are zero (review L-007, 3).
using AdversarialFactors, ForwardDiff, Test

@testset "LP-125: invalid log weights under ForwardDiff" begin
    D(v, p) = ForwardDiff.Dual{:lp125}(v, p); normalise = AdversarialFactors._normalise_logweights
    @test_throws "NaN or +Inf" normalise([Inf, 0.0])
    @test_throws "NaN or +Inf" normalise([D(Inf, 1.0), D(0.0, 1.0)])
    @test_throws "disjoint support" normalise([D(-Inf, 1.0), D(-Inf, 1.0)])
    @test ForwardDiff.value.(normalise([D(-Inf, 0.0), D(0.5, 1.0)])) == [0, 1]
end
