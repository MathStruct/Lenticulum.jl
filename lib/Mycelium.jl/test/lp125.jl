# LP-125: two clamps at one value (R3), and impossible states under ForwardDiff.
using Mycelium, LenticulumCore, ForwardDiff, Test
using LenticulumCore: DiracBelief, CategoricalBelief, MixtureBelief

@testset "LP-125 R3: two clamps at one value under ForwardDiff" begin
    D(v, p...) = ForwardDiff.Dual{:lp125}(v, p...)
    # one computed value by two routes: value and derivative differ by rounding
    f(t) = sin(t)^2 / 3; h(t) = (1 - cos(t)^2) / 3
    @test ForwardDiff.derivative(t -> combine(DiracBelief(f(t)), DiracBelief(h(t))).value, 0.7) ≈ sin(1.4) / 3
    @test ForwardDiff.derivative(t -> combine(DiracBelief([f(t), t]), DiracBelief([h(t), t])).value[1], 0.7) ≈ sin(1.4) / 3
    @test ForwardDiff.derivative(s -> ForwardDiff.derivative(t -> combine(DiracBelief(f(t)), DiracBelief(h(t))).value, s), 0.7) ≈ 2cos(1.4) / 3
    @test combine(DiracBelief(1.0), DiracBelief(D(1.0, 0.0))).value == 1
    # equal values that move apart: no derivative exists, and the error says so
    for (a, b) in ((1.0, D(1.0, 5.0)), (D(1.0, 0.0), D(1.0, 5.0)), ([1.0, 2.0], [D(1.0, 0.0), D(2.0, 5.0)])), (x, y) in ((a, b), (b, a))
        @test_throws "not in their derivatives" combine(DiracBelief(x), DiracBelief(y))
    end
    # each partial of each coordinate and order by itself: a large one does not cover another (review L-007, 2)
    for (x, y) in ((D(1.0f0, -5.0f-8), D(1.0f0, 5.0f-8)), (D(1.0, 0.0), D(1.0, 1e-16)), (D(1.0, 1e12, 0.0), D(1.0, 1e12, 100.0)),
                   ([D(1.0, 1e12), D(2.0, 0.0)], [D(1.0, 1e12), D(2.0, 100.0)]), ([D(1.0, 1e12), D(2.0, 0.0)], [1.0, 2.0]))
        @test_throws "not in their derivatives" combine(DiracBelief(x), DiracBelief(y))
        @test_throws "not in their derivatives" combine(DiracBelief(y), DiracBelief(x))
    end
    second(f, t) = ForwardDiff.derivative(s -> ForwardDiff.derivative(f, s), t)
    @test_throws "not in their derivatives" second(t -> combine(DiracBelief(1e12 * t), DiracBelief(1e12 * t + 50 * t^2)).value, 0.0)
    @test second(t -> combine(DiracBelief(1e12 * t + 50 * t^2), DiracBelief(50 * t^2 + 1e12 * t)).value, 0.0) == 100
    # an inner derivative of one clamp and none of the other
    @test_throws "not in their derivatives" ForwardDiff.derivative(s -> ForwardDiff.derivative(t -> combine(DiracBelief(s), DiracBelief(s * t)).value, 1.0), 2.0)
    @test combine(DiracBelief([D(1.0, 1e12, 3.0)]), DiracBelief([D(1.0, 1e12 * (1 + 1e-15), 3.0 * (1 - 1e-15))])).value[1] == D(1.0, 1e12, 3.0)
    @test_throws "contradictory" combine(DiracBelief(1.0), DiracBelief(D(2.0, 5.0)))
    @test_throws "contradictory" combine(DiracBelief(1.0), DiracBelief(2.0))
end

@testset "LP-125: impossible states under ForwardDiff" begin
    # states 1 to 3 with the logits t·a, state 4 excluded: normalising gives −Inf partials that are not zero
    a = [0.3, -1.0, 2.0]
    belief(t) = CategoricalBelief(Val(:log), (l = [t .* a; -Inf]; l .- log(sum(exp, l))), nothing)
    p(t) = (q = exp.(t .* a); q ./ sum(q)); H(t) = -sum(p(t) .* log.(p(t)))
    d(f) = ForwardDiff.derivative(f, 0.4); dH = d(H)
    @test any(!iszero, ForwardDiff.partials(belief(ForwardDiff.Dual(0.4, 1.0)).logp[4]))
    @test d(t -> Mycelium.variable_entropy(belief(t))) ≈ dH
    @test d(t -> only(Mycelium._block_entropies(Mycelium.CategoricalBlock(reshape(belief(t).logp, :, 1), nothing)))) ≈ dH
    @test d(t -> Mycelium._lse(belief(t).logp[[4, 4]])) isa Real && Mycelium._lse(belief(ForwardDiff.Dual(0.4, 1.0)).logp[[4, 4]]) == Mycelium._lse(belief(ForwardDiff.Dual(0.4, 1.0)).logp[[4]])
    @test !isnan(d(t -> exp(Mycelium._lse(belief(t).logp[[4, 4]]))))
    @test all(!isnan, d(t -> Mycelium._finite_logw(belief(t).logp)))
    # disjoint supports are refused under differentiation too, not turned into NaN
    only4 = CategoricalBelief(Val(:log), [-Inf, -Inf, -Inf, 0.0], nothing)
    @test_throws "disjoint" d(t -> combine(belief(t), only4).logp[1])
    @test_throws "probability zero" d(t -> (combine(DiracBelief(4), belief(t)); t))
    @test last(Mycelium.combine_with_overlap(belief(ForwardDiff.Dual(0.4, 1.0)), only4)) == -Inf
    # a mixture with one component that the evidence excludes
    mix(t) = combine(MixtureBelief([belief(t), only4], [0.5, 0.5]), CategoricalBelief([0.2, 0.3, 0.5, 0.0]))
    @test d(t -> exp(Mycelium.belief_logdensity(mix(t), 1))) ≈ d(t -> (q = p(t) .* [0.2, 0.3, 0.5]; q[1] / sum(q)))
end
