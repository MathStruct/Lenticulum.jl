using Test, Random, LuxCore, Reactant, VariationalDiffusion
using Lux: Dense
using ADTypes: AutoReactant

include(joinpath(@__DIR__, "..", "..", "..", "LenticulumCore.jl", "test", "support", "thread_safety.jl"))

@testset "Q9 shared Reactant compilation memo" begin
    @info "Q9 Reactant" threads = Threads.nthreads()
    Reactant.set_default_backend("cpu")
    schedule = VPSDE()
    model = Dense(2 => 2)
    ps, st = LuxCore.setup(Xoshiro(9), model)
    function predictor()
        input = let scale = [1.0f0]
            (x, t) -> x .* only(scale)
        end
        return NoisePredictor(model, schedule; input, ad = AutoReactant())
    end
    count = max(4, 2 * Threads.nthreads())
    xs = [randn(Xoshiro(i), Float32, 2, 1) for i in 1:count]
    query(p, i) = first(epsilon(p, xs[i], 0.3, ps, st))
    ref = predictor()
    expected = [query(ref, i) for i in 1:count]
    ext = Base.get_extension(VariationalDiffusion, :VariationalDiffusionReactantExt)
    for _ in 1:3
        shared = predictor()
        @test isequal(q9_concurrent(i -> query(shared, i); count), expected)
        @test Base.count(key -> key[2] === shared, keys(ext.COMPILED)) == 1
    end
end
