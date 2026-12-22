# Local harness checks only. Never included by package runtests.jl or bench/smoke.jl.
using Test, Random
include("Adversarial.jl")
using .Adversarial

@testset "manual adversarial suite" begin
    suite = cases()
    ids = getproperty.(suite,:id)
    @test allunique(ids)
    @test length(ids) == 29
    @test all(c->length(c.labels)==length(c.expected),suite)
    @test all(r->r.status==:pass,evaluate(reference))
    bad = evaluate(controls)
    @test Set(r.id for r in bad if r.status==:miss) ==
        Set([:RQ003,:RQ005,:RQ008,:T1,:T9,:T10,:T11,:correlation])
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

if "--families" in ARGS
    include("families.jl")
    @testset "repository adapter measurements" begin
        expected = Dict("bp"=>[:RQ006], "regime"=>[:RQ008,:RQ009], "switching"=>[:RQ008],
                        "categorical"=>[:T10,:duplicate,:impossible], "solver"=>[:T1,:T8,:T11],
                        "table"=>[:T9,:labels,:correlation,:deletion,:copy,:bridge], "diffusion"=>[:RQ008,:ring])
        @test keys(families) == keys(expected)
        for (name, f) in families
            rows = filter(r->r.status!=:skip,evaluate(f))
            @test Set(r.id for r in rows) == Set(expected[name])
            for r in rows
                if name == "bp"
                    @test r.actual ≈ [.5,inv(sqrt(5))] atol=1e-8
                    @test r.status == :miss
                else
                    @test r.status == :pass
                end
            end
        end
    end
end
