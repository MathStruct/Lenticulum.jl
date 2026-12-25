# validate_parameters (review of 2026-11-04, LP-023): a graph-wide parameter tree is checked against
# the nodes' initial parameters before inference reads a missing key as an empty tree.
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, LuxCore, Random
using MyceliumLearning

@testset "validate_parameters" begin
    function graph(f; freeze = ())
        b = GraphBuilder(); variable!(b, :y, 1); variable!(b, :x, 1)
        factor!(b, :dy, DataFactor(:y, [0.3])); connect!(b, :dy, :y, :y; direction = Emitting())
        factor!(b, :rel, f; freeze); connect!(b, :rel, :y, :y); connect!(b, :rel, :x, :x)
        return build(b)
    end
    g = graph(LinearConstraintFactor((y = 1, x = 1), 1))
    good = (rel = (A = (y = ones(1, 1), x = ones(1, 1)), c = [0.0]),)
    @test validate_parameters(g, good) === nothing                        # the data node needs no entry
    @test_throws ArgumentError validate_parameters(g, NamedTuple())        # missing :rel
    @test_throws ArgumentError validate_parameters(g, (rel = (A = (y = ones(1, 1), x = ones(2, 1)), c = [0.0]),))   # a size
    @test_throws ArgumentError validate_parameters(g, (rel = (A = (y = ones(1, 1),), c = [0.0]),))                   # a key
    @test_logs (:warn, r"no node reads: rell") validate_parameters(g, merge(good, (rell = NamedTuple(),)))
    # a declared output's coefficient passed as a parameter
    go = graph(LinearConstraintFactor((y = 1, x = 1), 1; output = :y))
    @test validate_parameters(go, (rel = (A = (x = ones(1, 1),), c = [0.0]),)) === nothing
    @test_throws ArgumentError validate_parameters(go, good)
    # frozen paths must exist
    @test validate_parameters(graph(LinearConstraintFactor((y = 1, x = 1), 1); freeze = (:A, :x)), good) === nothing
    @test_throws ArgumentError validate_parameters(graph(LinearConstraintFactor((y = 1, x = 1), 1); freeze = (:A, :z)), good)
end

@testset "inference refuses a missing parameter key (L6)" begin
    b = GraphBuilder(); foreach(v -> variable!(b, v, 1), (:x, :y))
    factor!(b, :pr, GaussianPrior(:x, 0.0, 1.0)); connect!(b, :pr, :x, :x)
    factor!(b, :rel, GaussianFactor(1 => 1; noise = 0.5)); connect!(b, :rel, :x, :x); connect!(b, :rel, :y, :y)
    factor!(b, :dy, DataFactor(:y, [0.3])); connect!(b, :dy, :y, :y; direction = Emitting())
    g = build(b); ps, st = LuxCore.setup(Xoshiro(1), g); sched = tree_schedule(g)
    @test infer!(g, sched, ps, st)[2].converged
    @test infer!(g, sched, (rel = ps.rel,), st)[2].converged                        # nodes without parameters need no entry
    @test_throws r"no parameters for :rel.*no node reads: :rell" infer!(g, sched, (rell = ps.rel,), st)
    @test_throws "no parameters for :rel" fit_em(g, (;), st; schedule = sched, iters = 1)
    @test_throws "no parameters for :rel" train!(MessageStore(g), g, (;), st; schedule = sched, steps = 1)
    # a hard relation has parameters that are never learned, and they are needed as well
    b = GraphBuilder(); foreach(v -> variable!(b, v, 1), (:x, :y))
    factor!(b, :h, HardConstraintFactor((x = 1, y = 1), 1)); connect!(b, :h, :x, :x); connect!(b, :h, :y, :y)
    factor!(b, :pr, GaussianPrior(:x, 0.0, 1.0)); connect!(b, :pr, :x, :x)
    @test_throws "no parameters for :h" infer!(build(b), flooding_schedule(build(b)), (;), (;))
end
