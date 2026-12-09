# Regression tests of the medium and low findings of the Gemini Neon review (LP-114, Q39–Q44). Each
# testset follows the finding's probe (`../Lenticulum.jl-Review-2026-12-06/q35/`) and failed before its fix.
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random, JLArrays
using LenticulumCore: DiracBelief, CategoricalBelief

_lp114_parts(e) = collect(Float64, values(e.parts))
_lp114_invertible(rng, m) = (C = randn(rng, m, m); C + 3I)

@testset "LP-114 (Q39): tied replicas with different fixed output coefficients (LT-M10)" begin
    # A plate template may set `output_coeff` per replica while the parameters are shared
    # (`plate!` calls it once per replica). The batch methods must give each replica its own
    # message, belief and energy: the oracle is the single-replica method, replica by replica.
    rng = Xoshiro(114)
    nomsg = [nothing, nothing, nothing]
    @testset "LinearConstraintFactor, trial $trial" for trial in 1:5
        dx, m, n = rand(rng, 1:3), rand(rng, 1:3), 3
        coeffs = [_lp114_invertible(rng, m) for _ in 1:n]
        coeffs[2] = coeffs[1]                       # two replicas alike, one different
        noise = 0.1 + rand(rng)
        fs = [LinearConstraintFactor((x = dx, y = m), m; noise, output = :y, output_coeff = C) for C in coeffs]
        ps = (A = (x = randn(rng, m, dx),), c = randn(rng, m))
        X = randn(rng, dx, n)
        Y = randn(rng, m, n)
        st = (;)

        # to the output from points of x: the vector method (shared kernel and fallback) and blocks
        pts = [(x = DiracBelief(X[:, i]),) for i in 1:n]
        ref = [Lenticulum.belief_mean(first(factor_message(f, :y, nothing, p, nothing, ps, st))) for (f, p) in zip(fs, pts)]
        @test ref[1] ≉ ref[3]
        batch = first(Mycelium.factor_messages(fs, :y, nothing, pts, nomsg, ps, st))
        @test map(Lenticulum.belief_mean, batch) ≈ ref
        refcov = [belief_cov(first(factor_message(f, :y, nothing, p, nothing, ps, st))) for (f, p) in zip(fs, pts)]
        @test map(belief_cov, batch) ≈ refcov
        block = first(Mycelium.factor_messages(fs, :y, nothing, (x = Mycelium.PointBlock(X),), nomsg, ps, st))
        @test [Lenticulum.belief_mean(Mycelium.replica(block, i)) for i in 1:n] ≈ ref

        # replicas of different noise: the per-replica fallback, each with its own coefficient
        gs = [LinearConstraintFactor((x = dx, y = m), m; noise = noise * i, output = :y, output_coeff = C)
              for (i, C) in enumerate(coeffs)]
        refg = [Lenticulum.belief_mean(first(factor_message(g, :y, nothing, p, nothing, ps, st))) for (g, p) in zip(gs, pts)]
        @test map(Lenticulum.belief_mean, first(Mycelium.factor_messages(gs, :y, nothing, pts, nomsg, ps, st))) ≈ refg

        # to x from points of the output
        if dx <= m                                  # x determined by y (a proper message)
            ypts = [(y = DiracBelief(Y[:, i]),) for i in 1:n]
            refx = [Lenticulum.belief_mean(first(factor_message(f, :x, nothing, p, nothing, ps, st))) for (f, p) in zip(fs, ypts)]
            bx = first(Mycelium.factor_messages(fs, :x, nothing, (y = Mycelium.PointBlock(Y),), nomsg, ps, st))
            @test [Lenticulum.belief_mean(Mycelium.replica(bx, i)) for i in 1:n] ≈ refx
        end

        # the frozen factor beliefs and the free energies at blocks
        msgs = (x = Mycelium.PointBlock(X),)
        B = Mycelium.factor_beliefs(fs, msgs, ps, st)
        refb = [Mycelium.factor_belief(f, p, ps, st) for (f, p) in zip(fs, pts)]
        @test !(B isa Lenticulum.FrozenGaussianBeliefs)   # replica by replica: the coefficients differ
        @test [b.m for b in B] ≈ [b.m for b in refb]
        # replicas of one coefficient still share the batched beliefs
        same = fs[1:2]
        Bs = Mycelium.factor_beliefs(same, (x = Mycelium.PointBlock(X[:, 1:2]),), ps, st)
        @test Bs isa Lenticulum.FrozenGaussianBeliefs
        @test [Bs.M[:, i] for i in 1:2] ≈ [b.m for b in refb[1:2]]
        @test Bs.Σ ≈ refb[1].Σ
        # frozen beliefs of one relation are not evaluated with another (review of Q39, finding 3)
        @test_throws ArgumentError Mycelium.belief_free_energies([fs[1], fs[3]], Bs, ps, st)
        E = first(Mycelium.local_free_energies(fs, msgs, ps, st))
        refE = [first(local_free_energy(f, p, ps, st)) for (f, p) in zip(fs, pts)]
        @test map(_lp114_parts, E) ≈ map(_lp114_parts, refE)
    end

    @testset "SwitchingConstraintFactor, trial $trial" for trial in 1:5
        m, K, n = rand(rng, 1:2), rand(rng, 2:3), 3
        coeffs = [_lp114_invertible(rng, m) for _ in 1:n]
        coeffs[2] = coeffs[1]
        fs = [SwitchingConstraintFactor((x = m,), K, m; noise = 0.5, output = :x, output_coeff = C) for C in coeffs]
        ps = (A = (;), b = randn(rng, m, K), logw = randn(rng, K))
        X = randn(rng, m, n)
        st = (;)
        pts = [(x = DiracBelief(X[:, i]),) for i in 1:n]
        msgs = (x = Mycelium.PointBlock(X),)
        switch = first(fs).switch

        # to the outcome
        ref = [first(factor_message(f, switch, nothing, p, nothing, ps, st)).logp for (f, p) in zip(fs, pts)]
        @test ref[1] ≉ ref[3]
        block = first(Mycelium.factor_messages(fs, switch, nothing, msgs, nomsg, ps, st))
        @test [block.logp[:, i] for i in 1:n] ≈ ref

        # to the continuous channel: the mixture kernel (`_switch_mixture_block`), the outcome given
        LP = reduce(hcat, [log.(normalize(rand(rng, K) .+ 0.1, 1)) for _ in 1:n])
        mix = first(Mycelium.factor_messages(fs, :x, nothing, (; switch => Mycelium.CategoricalBlock(LP)), nomsg, ps, st))
        for (i, f) in enumerate(fs)
            r = first(factor_message(f, :x, nothing, (; switch => CategoricalBelief(exp.(LP[:, i]))), nothing, ps, st))
            b = Mycelium.replica(mix, i)
            @test b.logw ≈ r.logw
            @test map(Lenticulum.belief_mean, b.components) ≈ map(Lenticulum.belief_mean, r.components)
            @test map(belief_cov, b.components) ≈ map(belief_cov, r.components)
        end

        # the frozen factor beliefs and the free energies at blocks
        E = first(Mycelium.local_free_energies(fs, msgs, ps, st))
        refE = [first(local_free_energy(f, p, ps, st)) for (f, p) in zip(fs, pts)]
        @test map(_lp114_parts, E) ≈ map(_lp114_parts, refE)
    end

    @testset "the guard compares types first (review of Q39, findings 1 and 2)" begin
        # equal values of two element types are two relations: each replica keeps its own rounding
        f64 = LinearConstraintFactor((x = 1, y = 1), 1; noise = 0.1, output = :y, output_coeff = 3.0I)
        f32 = LinearConstraintFactor((x = 1, y = 1), 1; noise = 0.1, output = :y, output_coeff = 3f0I)
        @test !Lenticulum._same_relations([f64, f32])
        @test Lenticulum._same_relations([f64, LinearConstraintFactor((x = 1, y = 1), 1; noise = 0.1, output = :y, output_coeff = 3.0I)])
        # a host and a device coefficient are told apart without indexing the device one
        JLArrays.allowscalar(false)
        host = SwitchingConstraintFactor((y = 1,), 2, 1; noise = 1f0, output = :y, output_coeff = I)
        dev = SwitchingConstraintFactor((y = 1,), 2, 1; noise = 1f0, output = :y, output_coeff = JLArray(reshape(Float32[2], 1, 1)))
        @test !Lenticulum._same_switching([host, dev])
        dev2 = SwitchingConstraintFactor((y = 1,), 2, 1; noise = 1f0, output = :y, output_coeff = JLArray(reshape(Float32[2], 1, 1)))
        @test Lenticulum._same_switching([dev, dev2])
    end
end
