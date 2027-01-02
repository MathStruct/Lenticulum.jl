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

struct Unregistered <: Mycelium.AbstractUpdateRule      # a rule of a user's own
    η::Float64
end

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
            isequal(x, whole) && @info "the same without" part
            @test !isequal(x, whole)
        end
        push!(paths, path); push!(expected, whole)
    end
    @testset "the memories of an AndersonSchedule" begin            # L-025-323
        g = PortableTrainings.gaussian_graph(Xoshiro(4), Float64, 5; loops = 3, dims = fill(2, 5))
        ps, st = LuxCore.initialparameters(Xoshiro(1), g), LuxCore.initialstates(Xoshiro(1), g)
        sweeps(store, g, s, n) = foreach(_ -> Mycelium.sweep!(store, g, s, ps, st), 1:n)
        data(mem) = (mem.layout, mem.w, mem.X, mem.G, mem.restarts)
        means(store) = [(m.belief.η, m.belief.Λ) for m in store.to_factor if m !== nothing]
        again(s, store) = (save_model(joinpath(dir, "memory"), g, ps, st; schedule = s, messages = store); load_model(joinpath(dir, "memory")))
        # one within another: both have a memory, and both go on
        s, store = AndersonSchedule(AndersonSchedule(flooding_schedule(g); m = 3); m = 2), MessageStore(g)
        sweeps(store, g, s, 8)
        m = again(s, store)
        for (new, old) in ((m.schedule, s), (m.schedule.inner, s.inner))
            @test !isempty(old.memory[store].X) && isequal(data(new.memory[m.messages]), data(old.memory[store]))
        end
        forgets = AndersonSchedule(AndersonSchedule(flooding_schedule(g); m = 3); m = 2)     # the same with an empty inner memory
        store2 = again(s, store).messages
        forgets.memory[store2] = deepcopy(s.memory[store])
        sweeps(store, g, s, 3); sweeps(m.messages, m.graph, m.schedule, 3); sweeps(store2, g, forgets, 3)
        @test isequal(means(m.messages), means(store)) && !isequal(means(store2), means(store))
        # a message that cannot be mixed empties the memory, and the state can still be stored
        s, store = AndersonSchedule(flooding_schedule(g); m = 2), MessageStore(g)
        sweeps(store, g, s, 8)
        @test !isempty(s.memory[store].X)
        pin!(store, g, first(g.variables).name, [0.5, 0.5])
        sweeps(store, g, s, 2)
        @test isempty(s.memory[store].layout) && isempty(s.memory[store].w)
        m = again(s, store)
        @test isequal(data(m.schedule.memory[m.messages]), data(s.memory[store]))
    end
    @testset "refused, with the reason" begin
        function saving(f; parts...)
            b = GraphBuilder(); variable!(b, :x, 1); factor!(b, :f, f); connect!(b, :f, :in, :x)
            g = build(b)
            return () -> save_model(joinpath(dir, "no"), g, LuxCore.initialparameters(Xoshiro(1), g), LuxCore.initialstates(Xoshiro(1), g); parts...)
        end
        f = GaussianFactor(1 => 1; channels = (:in, :out))
        for (save_, part) in ((saving(StraightThroughFactor(round, identity)), "its forward function and its surrogate"),
                              (saving(NonlinearFactor(x -> x .^ 2, 1 => 1; channels = (:in, :out))), "holds the function f"),
                              (saving(f; rule = Unregistered(0.1)), "parts/rule is a"), (saving(f; rule = Unregistered(0.1)), "no registered type tag"),
                              (saving(f; optimiser_state = (; f = x -> x)), "parts/optimiser_state/f is a function"),
                              (saving(f; data = zip([1], [2])), "no registered type tag"))
            @test_throws PortableError save_()
            @test_throws part save_()
        end
        @test !isfile(joinpath(dir, "no"))
        saving(f; rule = GradientDescent(0.1))()
        @test load_model(joinpath(dir, "no")).rule === GradientDescent(0.1)
    end
    # Files of earlier versions of this package. The first was written by the code of O2 (format 1), from the lines in the test
    @testset "a node of format 1" begin
        n = load_node(joinpath(@__DIR__, "fixtures", "node_format1.safetensors"))
        rng = Xoshiro(66)
        a = GaussianFactor(2 => 1; noise = [0.5;;], learn_noise = true)
        p = LuxCore.initialparameters(rng, a)
        f = TensorFactor((u = a, v = a, w = GaussianPrior(:x, Float32[1, 2], Diagonal(Float32[1, 4])), l = LikelihoodFactor(OrdinalProbitLikelihood([-1.0, 0.5]), 2; A = [1.0 -0.5])))
        ps = (u = p, v = merge(p, (; b = [0.25])), w = (;), l = (;))
        @test LC._same_plain(n.factor, f) && isequal(bits(n.ps), bits(ps)) && n.ps.u.A === n.ps.v.A
        beliefs = (x = Gaussian([0.3, -1.0], [1.0 0.2; 0.2 2.0]), y = Gaussian([0.7], [0.5;;]))
        for k in (:u, :v), t in (:x, :y)                                    # the same predictions
            message(f, ps) = first(Mycelium.factor_message(f.parts[k], t, nothing, Base.structdiff(beliefs, NamedTuple{(t,)}), beliefs[t], ps[k], (;)))
            @test LC._same_plain(message(n.factor, n.ps), message(f, ps))
        end
    end
    @testset "a training of format 2" begin
        m = load_model(joinpath(@__DIR__, "fixtures", "training2.safetensors"))
        new, Fs = go_on(m, 3)
        @test Fs ≈ m.expected.Fs rtol = 1e-9                                # another processor may round otherwise
        @test LC._flatten(new.ps) ≈ m.expected.ps rtol = 1e-9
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
