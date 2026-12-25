# Q56: replicas with identical factors hold one object, in the graph and in its device copy, so that the batched messages and
# energies need not compare arrays. Replicas that differ in anything keep their own. Oracle: the messages edge by edge.
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, LuxCore, Random, Adapt, JLArrays, ForwardDiff
using LenticulumCore: scalar_free_energy

# n replicas; `mean(i)`, `cov(i)` and `noise(i)` give replica i its own copy of the prior and the noise
function sr_graph(X; mean = _ -> [0.1, 0.2], cov = _ -> [1.0 0.2; 0.2 1.0], noise = _ -> [0.5 0.1; 0.1 0.6])
    b = GraphBuilder()
    plate!(b, :pts, size(X, 2)) do p, i
        variable!(p, :z, 2); variable!(p, :x, 2)
        factor!(p, :prior, GaussianPrior(:z, mean(i), cov(i))); factor!(p, :lik, LinearConstraintFactor((x = 2, z = 2), 2; noise = noise(i)))
        factor!(p, :data, DataFactor(:x, X[:, i]))
        connect!(p, :prior, :z, :z); connect!(p, :lik, :z, :z); connect!(p, :lik, :x, :x); connect!(p, :data, :x, :x; direction = Emitting())
    end
    return build(b)
end
const SR_PS = (prior = NamedTuple(), lik = (A = (x = [1.0 0; 0 1], z = [-0.7 0.1; 0.2 -0.4]), c = [0.2, -0.1]), data = NamedTuple())
sr_nodes(g, k) = [f.factor for f in g.factors if f.params === k]
sr_one(g, k) = allequal(map(objectid, sr_nodes(g, k)))
function sr_run(g, sched, ps)
    m, _, st, s = infer!(g, sched, ps, NamedTuple())
    return [getfield(m[replica_name(:z, i)], f) for i in 1:only(plates(g)).n for f in (:η, :Λ)], first(scalar_free_energy(s, g, ps, st))
end

@testset "identical replicas share a factor, others do not" begin
    X = randn(Xoshiro(1), 2, 4); g = sr_graph(X)
    @test sr_one(g, :prior) && sr_one(g, :lik) && !sr_one(g, :data)
    @test [f.name for f in g.factors] == [f.name for f in sr_graph(X; noise = i -> [i 0.0; 0 i]).factors]
    same = Mycelium._identical
    @test same([1.0 2; 3 4], [1.0 2; 3 4]) && same(Symmetric([1.0 2; 2 4]), Symmetric([1.0 2; 2 4])) && same((a = [1], b = :x), (a = [1], b = :x))
    @test !same([1.0], [1f0]) && !same([1.0], [2.0]) && !same([1.0], [1.0;;]) && !same([1.0, 2], [1.0]) && !same([0.0], [-0.0])
    @test !same(ForwardDiff.Dual(1.0, 0.0), ForwardDiff.Dual(1.0, 1.0)) && !same([ForwardDiff.Dual(1.0, 0.0)], [ForwardDiff.Dual(1.0, 1.0)])
    @test !same(Ref(1), Ref(1)) && !same(JLArray([1.0]), JLArray([1.0]))
    d = adapt(JLArray, g)
    @test sr_one(d, :prior) && sr_one(d, :lik) && sr_nodes(d, :lik)[1].Q !== sr_nodes(g, :lik)[1].Q
end

@testset "replicas that differ give different messages (random)" begin
    for seed in 1:4, dev in (identity, adapt(JLArray))
        rng = Xoshiro(seed); X = randn(rng, 2, 4); psd() = (L = randn(rng, 2, 2); L * L' + I)
        means, covs, noises = [randn(rng, 2) for _ in 1:4], [psd() for _ in 1:4], [psd() for _ in 1:4]
        odd = [1, 1, 3, 1]                                  # one replica of four differs
        for kw in ((;), (; mean = i -> copy(means[odd[i]])), (; cov = i -> copy(covs[odd[i]])), (; noise = i -> copy(noises[odd[i]])), (; mean = i -> copy(means[i]), noise = i -> copy(noises[i])))
            g = sr_graph(X; kw...); sched = plate_schedule(g)
            out, F = sr_run(dev(g), plate_schedule(dev(g)), dev(SR_PS))
            for i in 1:4                                     # each replica as a graph of its own
                one = sr_graph(X[:, i:i]; map(f -> (_ -> f(i)), kw)...)
                ref, Fi = sr_run(one, SequentialSchedule(all_tasks(one)), SR_PS)
                @test Array(out[2i-1]) ≈ ref[1] rtol = 1e-10
                @test Array(out[2i]) ≈ ref[2] rtol = 1e-10
                F -= Fi
            end
            @test abs(F) < 1e-9
        end
    end
end

@testset "derivatives in one replica's prior and noise" begin
    X = randn(Xoshiro(2), 2, 3)
    # the noise is converted to the parameters' type, so they carry the duals too
    typed(θ) = merge(SR_PS, (lik = (A = map(A -> A .+ 0θ[1], SR_PS.lik.A), c = SR_PS.lik.c .+ 0θ[1]),))
    # all three replicas have the same values; only the second depends on θ
    F(θ) = sr_run((g = sr_graph(X; mean = i -> i == 2 ? [0.1 + θ[1], 0.2] : [0.1 + 0θ[1], 0.2 + 0θ[1]],
                                   noise = i -> [0.5+(i == 2)*θ[2] 0.1; 0.1 0.6+0θ[2]]); g), plate_schedule(g), typed(θ))[2]
    G = ForwardDiff.gradient(F, [0.0, 0.0]); h = 1e-5
    @test G ≈ [(F([h, 0]) - F([-h, 0])) / 2h, (F([0, h]) - F([0, -h])) / 2h] rtol = 1e-6
    @test all(abs.(G) .> 1e-3)
end
