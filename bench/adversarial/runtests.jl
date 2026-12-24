# Local harness checks only. Never included by package runtests.jl or bench/smoke.jl.
using Test, Random
include("Adversarial.jl")
using .Adversarial

@testset "manual adversarial suite" begin
    suite = cases()
    ids = getproperty.(suite,:id)
    @test allunique(ids)
    @test length(ids) == 35
    @test all(c->length(c.labels)==length(c.expected),suite)
    @test all(r->r.status==:pass,evaluate(reference))
    bad = evaluate(controls)
    @test Set(r.id for r in bad if r.status==:miss) ==
        Set([:RQ003,:RQ005,:RQ008,:T1,:T9,:T10,:T11,:correlation,:F27,:F28,:F29,:L28,:L29,:L30])
    @test all(r->r.status in (:miss,:skip),bad)
    subset = filter(c->c.id in (:T1,:T10),suite)
    toy(id,d,rng) = id == :T1 ? [rand(rng),rand(rng)] : nothing
    rows = evaluate(toy; suite=subset)
    @test rows[1].actual == last(evaluate(toy; suite=reverse(subset))).actual
    @test rows[1].actual != first(evaluate(toy; suite=subset,seed=13)).actual
    @test rows[2].status == :skip
    @test ismissing(rows[2].error)
    for invalid in ([NaN,1.], [Inf,1.], "bad")
        @test first(evaluate((args...)->invalid; suite=subset)).status == :error
    end
    @test first(evaluate((args...)->[1.]; suite=subset)).status == :miss
    @test last(evaluate((args...)->[1.,2.]; suite=subset)).status == :error
    function broken(id,d,rng)
        id == :T1 && error("adapter failed")
        reference(id,d,rng)
    end
    @test getproperty.(evaluate(broken; suite=subset),:status) == [:error,:pass]
    @test_throws InterruptException evaluate((args...)->throw(InterruptException());suite=subset)
end

@testset "latent symmetry experiments" begin
    suite = Adversarial.symmetry_cases()
    @test getproperty.(suite,:id) == [:F27,:F28,:F29,:L28,:L29,:L30]
    for seed in (0, 13, 101)
        @test all(r -> r.status == :pass, evaluate(reference; suite,seed))
        @test all(r -> r.status == :miss, evaluate(controls; suite,seed))
    end
    # Change inputs independently of the default oracle vectors.
    input(i) = suite[i].input
    measure(i,params) = reference(suite[i].id, merge(input(i),params), Xoshiro(7))
    @test_throws ErrorException measure(1,(offsets=(.9,),))
    @test measure(2,(tilt=.2,))[3:4] ≈ [.2,.1]
    @test measure(3,(shift=0.,))[4] == 0
    @test measure(4,(sensors=(.5,1.,2.),))[7:8] == [2,1]
    # Deleting the sensor restores the angle. The control forgets the deletion.
    @test last(controls(:L28,input(4),Xoshiro(7))) == 0
    @test last(measure(4,(sensors=(.5,1.,2.),))) == 1
    @test last(measure(4,(sensors=(prevfloat(1.),.5,1.,2.),))) == 1
    @test_throws ArgumentError measure(4,(sensors=(1.,2.),))
    @test_throws ArgumentError measure(4,(sensors=(prevfloat(1.),2.),))
    @test measure(5,(speed=0.,))[7] == 0
    @test measure(5,(damping=1.,))[6] ≈ 2/3
    @test measure(6,(steps=(.01,.001),))[4] ≈ .001
end

include("formulas.jl")

if "--families" in ARGS
    include("families.jl")
    @testset "repository adapter measurements" begin
        expected = Dict("bp"=>[:RQ006], "regime"=>[:RQ008,:RQ009], "switching"=>[:RQ008],
                        "categorical"=>[:T10,:duplicate,:impossible], "solver"=>[:T1,:T8,:T11],
                        "table"=>[:T9,:labels,:correlation,:deletion,:copy,:bridge], "diffusion"=>[:RQ008,:ring],
                        "circle"=>[:F27,:F29,:L28,:L29,:L30])
        known_misses = [("bp",:RQ006),("circle",:F29),("circle",:L28),("circle",:L30)]
        @test keys(families) == keys(expected)
        for (name, f) in families
            rows = filter(r->r.status!=:skip,evaluate(f))
            @test Set(r.id for r in rows) == Set(expected[name])
            for r in rows
                if name == "bp"
                    @test r.actual ≈ [.5,inv(sqrt(5))] atol=1e-8
                end
                @test r.status == ((name,r.id) in known_misses ? :miss : :pass)
                # Where the curvature vanishes, the gradient tolerance leaves a radius of about 1e-3.
                # The entries that are right are pinned too, so that a known miss cannot hide a new one.
                if name == "circle" && r.id == :F29
                    @test r.actual[[1,2,4,5]] == [2,0,1,1]
                    @test r.actual[3] ≈ r.expected[3] atol=1e-8
                    @test 1e-5 < r.actual[6] < 2e-3
                elseif name == "circle" && r.id == :L28
                    # The answer at tangency lies beside the tangent point, so the broken tangent is seen at once.
                    @test r.actual == [2,1,0,2,0,1,5,0,1]
                elseif name == "circle" && r.id == :L30
                    @test 1e-4 < r.actual[1] < 2e-2
                    @test abs(r.actual[1]-r.expected[1]) > 1e-8
                    # The radius at zero enters both slopes, and its fourth power those of the square.
                    # It cancels in the sum of the slopes. What remains is the error of h'h at b = 1e-4, at most
                    # the gradient tolerance 1e-9 over the radius 1e-2, divided by the step 1e-4: 1e-3.
                    @test r.actual[1]+r.actual[2] ≈ sum(r.expected[1:2]) atol=1.1e-3
                    @test r.actual[3:4] ≈ r.expected[3:4] atol=1e-6
                    @test r.actual[5:7] ≈ r.expected[5:7] atol=2e-6
                    @test r.actual[8:9] == [0,1]
                end
            end
        end
    end
end
