# LP-125: impossible outcomes under ForwardDiff in the switching and likelihood factors. A dual with the value −Inf equals −Inf only if its partials are zero.
using Test, Lenticulum, LenticulumCore, Mycelium, ForwardDiff
using LenticulumCore: CategoricalBelief, DiracBelief

@testset "LP-125: impossible outcomes under ForwardDiff" begin
    L = Lenticulum
    dual(v) = ForwardDiff.Dual{:lp125}(v, 3.0); value(x) = ForwardDiff.value(x); partial(x) = only(ForwardDiff.partials(x))
    # log(e^a + e^b) with both, or one, impossible
    @test value(L._logaddexp(dual(-Inf), dual(-Inf))) == -Inf && !isnan(partial(L._logaddexp(dual(-Inf), dual(-Inf))))
    @test L._logaddexp(dual(-Inf), dual(0.5)) == dual(0.5)
    # the standard normal truncated at +Inf is not truncated: mass 1, whatever moves the point
    @test map(value, L._normal_lower_stats(dual(Inf))) == (0, 0, 0, 1)
    @test all(iszero ∘ partial, L._normal_lower_stats(dual(Inf)))
    # the entropy of an ordinal outcome so far away that the other categories have the log-probability −Inf
    o = OrdinalProbitLikelihood([-1.0, 1.0]); H(z) = L._conditional_entropy(o, [z])
    for z in (1e200, -1e200); @test H(z) == 0 && ForwardDiff.derivative(H, z) == 0; end
    # a switch whose incoming belief excludes every outcome is refused under differentiation as without it
    f = SwitchingConstraintFactor((x = 1,), 2, 1; switch = :k); ps = (A = (x = [1.0;;],), b = [0.0 1.0], logw = [0.0, 0.0])
    none(t) = CategoricalBelief(Val(:log), [-Inf, -Inf] .+ t, nothing)
    F(t) = (E = first(Mycelium.local_free_energy(f, (x = GaussianBelief([t], [1.0;;]), k = none(t)), ps, NamedTuple())); sum(values(E.parts)))
    @test_throws "zero probability" F(0.3)
    @test_throws "zero probability" ForwardDiff.derivative(F, 0.3)
end
