# Whole models in portable files (Q66): a training is stopped, stored, loaded in another Julia process and goes on, and does there what it would
# have done here, bit for bit. Graphs, schedules, damaged files and what is refused are tested in lib/Mycelium.jl/test/portable.jl.
module PortableModelTests

include(joinpath(@__DIR__, "support", "portable_trainings.jl"))
using .PortableTrainings
using .PortableTrainings: go_on, outcome, trainings, save, bits
using Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, LuxCore, Random, Serialization, Test
const PT = PortableTrainings
const LC = LenticulumCore

# the training without one of its parts, as if it had not been stored
without(m, part) = part === :messages ? merge(m, (; messages = MessageStore(m.graph))) :
    part === :memory ? (delete!(m.schedule.memory, m.messages); m) :
    part === :rng ? merge(m, (; rng = Xoshiro(99))) : part === :running ? merge(m, (; running = RunningStatistics())) : merge(m, NamedTuple{(part,)}((nothing,)))

@testset "Trainings in portable files (Q66)" begin
    dir = mktempdir()
    before, after = 3, 3                                                    # steps; an epoch of the batches, too
    paths, expected = String[], Any[]
    @testset "$name" for (i, (name, (m, needs))) in enumerate(trainings())
        m, _ = go_on(m, before)
        path = joinpath(dir, "$i.safetensors")
        save(path, m)
        lacking = [try outcome(without(load_model(path), part), after) catch; nothing end for part in needs]
        here = outcome(load_model(path), after)
        whole = outcome(m, after)                                           # the training that was never stopped
        @test isequal(here, whole)
        @test !isequal(whole.ps, bits(load_model(path).ps))                # it moves
        for (part, x) in zip(needs, lacking)                                # and each part is needed: the comparison can fail
            @test !isequal(x, whole) || part
        end
        push!(paths, path); push!(expected, whole)
    end
    @testset "in another process" begin
        script = joinpath(@__DIR__, "support", "portable_trainings.jl")
        cmd = addenv(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $script $after $paths`, "JULIA_LOAD_PATH" => join(LOAD_PATH, Sys.iswindows() ? ';' : ':'))
        @test success(pipeline(cmd; stdout, stderr))
        @testset "$(basename(path))" for (path, whole) in zip(paths, expected)
            @test isequal(deserialize(path * ".out"), whole)
        end
    end
end

end # module
