using Adapt, JLArrays, LinearAlgebra, Test, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning
isdefined(@__MODULE__, :EltypeMatrix) || include("../../LenticulumCore.jl/test/support/eltype_matrix.jl")
isdefined(@__MODULE__, :DeviceMatrix) || include("../../LenticulumCore.jl/test/support/device_matrix.jl")

function q7_chain(; rule = BeliefPropagation(), freeze = ())
    b = GraphBuilder()
    variable!(b, :x, 2)
    variable!(b, :y, 2)
    variable!(b, :z, 1)
    factor!(b, :prior, GaussianPrior(:x, [0.2, 0.4], [1.0 0.1; 0.1 0.8]))
    transition = rule isa MeanField ?
        LinearConstraintFactor((x = 2, y = 2), 2; noise = [0.4 0.1; 0.1 0.6]) :
        GaussianFactor(2 => 2; noise = [0.4 0.1; 0.1 0.6])
    factor!(b, :transition, transition; rule, freeze)
    factor!(b, :observation, GaussianFactor(2 => 1; noise=0.3))
    factor!(b, :data, DataFactor(:z, [0.8]))
    connect!(b, :prior, :x, :x)
    connect!(b, :transition, :x, :x)
    connect!(b, :transition, :y, :y)
    connect!(b, :observation, :x, :y)
    connect!(b, :observation, :y, :z)
    connect!(b, :data, :z, :z; direction=Emitting())
    ps = (transition=(A=[0.9 0.1; 0.0 0.8], b=[0.0, 0.1]), observation=(A=[0.3 0.5], b=[0.1]))
    if rule isa MeanField
        ps = merge(ps, (transition = (A = (x = ps.transition.A, y = -Matrix(1.0I, 2, 2)), c = ps.transition.b),))
    end
    return build(b), ps
end

function q7_switch(; rule = BeliefPropagation())
    b = GraphBuilder()
    variable!(b, :x, 1)
    variable!(b, :y, 1)
    variable!(b, :k, 2)
    factor!(b, :switch, SwitchingConstraintFactor((x=1, y=1), 2, 1; noise=0.4); rule)
    factor!(b, :data, DataFactor(:x, [0.8]))
    connect!(b, :switch, :x, :x)
    connect!(b, :switch, :y, :y)
    connect!(b, :switch, :k, :k)
    connect!(b, :data, :x, :x; direction=Emitting())
    if rule isa ExpectationPropagationRule
        factor!(b, :cavity, GaussianPrior(:y, 0.2, 1.5))
        connect!(b, :cavity, :y, :y)
    end
    ps = (switch=(A=(x=fill(-0.9, 1, 1), y=ones(1, 1)), b=[-0.3 0.5], logw=[0.2, -0.5]),)
    return build(b), ps
end

isdefined(DeviceMatrix, :device_block_payload) || include("../../Mycelium.jl/test/support/device_blocks.jl")

function check_adapted_graph(g, ps, schedule)
    D = DeviceMatrix.device_array()
    cpu, report, _, s = infer!(g, schedule(g), ps, (;))
    dg, dp = adapt(D, (g, ps))
    gpu, dev_report, _, ds = infer!(dg, schedule(dg), dp, (;))
    @test report.converged && dev_report.converged
    @test keys(gpu) == keys(cpu)
    for n in keys(cpu)
        @test DeviceMatrix.device_agrees(gpu[n], cpu[n], 1e-10)
        @test DeviceMatrix.on_device(DeviceMatrix.device_payload(gpu[n]))
    end
    @test first(LenticulumCore.scalar_free_energy(ds, dg, dp, (;))) ≈
          first(LenticulumCore.scalar_free_energy(s, g, ps, (;))) rtol=1e-10 atol=1e-12
    for (host, device) in ((s.to_variable, ds.to_variable), (s.to_factor, ds.to_factor))
        @test map(isnothing, host.blocks) == map(isnothing, device.blocks)
        for (a, b) in zip(host.blocks, device.blocks)
            b === nothing && continue
            @test DeviceMatrix.device_agrees(b.belief, a.belief, 1e-10)
            @test DeviceMatrix.on_device(DeviceMatrix.device_payload(b.belief))
        end
    end
    copied = adapt(D, s)
    @test DeviceMatrix.on_device(DeviceMatrix.device_payload(marginal(copied, dg, 1)))
    return dg, dp, ds
end

function q20_plate(; clustered)
    b = GraphBuilder()
    plate!(b, :replicas, 2) do p, i
        variable!(p, :x, 1)
        variable!(p, :y, 1)
        factor!(p, :data, DataFactor(:x, [0.4i]); tie = false)
        connect!(p, :data, :x, :x; direction = Emitting())
        if clustered
            variable!(p, :k, 2)
            factor!(p, :transition, SwitchingConstraintFactor((x = 1, y = 1), 2, 1; noise = 0.4))
            connect!(p, :transition, :k, :k)
        else
            factor!(p, :transition, GaussianFactor(1 => 1; noise = 0.4))
        end
        connect!(p, :transition, :x, :x)
        connect!(p, :transition, :y, :y)
    end
    g = build(b)
    if clustered
        ps = (transition = (A = (x = [-0.9;;], y = [1.0;;]), b = [-0.3 0.5], logw = [0.2, -0.5]),)
        cg = cluster(g, :replicas, :cluster, [:transition])
        return cg, cluster_parameters(cg, ps)
    end
    return g, (transition = (A = [0.9;;], b = [0.1]),)
end

# x = A z + b + ε for three observed points, with learned noise
function weighted_plate(obs; T, clustered, weight)
    b = GraphBuilder()
    plate!(b, :points, 3; weight) do p, i
        variable!(p, :z, 1); variable!(p, :x, 2)
        factor!(p, :data, obs(i)); connect!(p, :data, :x, :x; direction = Emitting())
        factor!(p, :prior, GaussianPrior(:z, zeros(T, 1), Matrix{T}(I, 1, 1))); connect!(p, :prior, :z, :z)
        factor!(p, :lik, GaussianFactor(1 => 2; noise = T[0.5, 0.8], learn_noise = :diagonal))
        connect!(p, :lik, :x, :z); connect!(p, :lik, :y, :x)
    end
    g = build(b)
    ps = (prior = (;), lik = (A = T[0.7; -0.4;;], b = T[0.1, 0.2], noise = (log_precision = T[0.3, -0.2],)))
    clustered || return g, ps
    cg = cluster(g, :points, :model, [:prior, :lik])
    return cg, cluster_parameters(cg, ps)
end

@testset "Adapted factor graphs" begin
    JLArrays.allowscalar(false)
    @testset "Belief propagation" begin
        for (g, ps) in (q7_chain(), q7_switch())
            check_adapted_graph(g, ps, tree_schedule)
        end
    end
    @testset "Mean field" begin
        check_adapted_graph(q7_chain(; rule = MeanField())..., g -> SequentialSchedule(all_tasks(g)))
    end
    @testset "EP mixture site" begin
        check_adapted_graph(q7_switch(; rule = ExpectationPropagationRule())...,
                            g -> SequentialSchedule(all_tasks(g)))
    end
    @testset "Frozen coordinates" begin
        g, ps = q7_chain(; freeze = (:b,))
        dg, dp, _ = check_adapted_graph(g, ps, tree_schedule)
        node = dg.factors[dg.factor_index[:transition]]
        pinned = Mycelium._factor_parameters(node, dp.transition)
        @test DeviceMatrix.device_agrees(pinned, ps.transition, 1e-10)
        @test DeviceMatrix.on_device(pinned)
    end
    @testset "Plate and batched cluster" begin
        for clustered in (false, true)
            g, ps = q20_plate(; clustered)
            _, _, store = check_adapted_graph(g, ps, plate_schedule)
            @test !isempty(Mycelium._energy_rows(store, g))
        end
    end
    # U6: a device batch at call time equals the graph built with it, over two batches of one graph and store
    @testset "Data at call time" begin
        for T in (Float32, Float64), clustered in (false, true)
            D = DeviceMatrix.device_array(); tol = T == Float32 ? 1e-5 : 1e-10
            g, ps = weighted_plate(i -> InputFactor(:x, i); T, clustered, weight = 1)
            dg, dp = adapt(D, (g, ps))
            store = MessageStore(dg)
            for X in (T[0.4 -0.3 1.1; 0.2 0.5 -0.7], T[-0.9 0.6 0.1; 0.3 1.2 -0.2])
                h, _ = weighted_plate(i -> DataFactor(:x, X[:, i]); T, clustered, weight = 1)
                _, _, _, host = infer!(h, plate_schedule(h), ps, (;))
                F = first(LenticulumCore.scalar_free_energy(host, h, ps, (;)))
                st = with_data(dg, (;); data = D(X))
                for schedule in (plate_schedule(dg), SequentialSchedule(all_tasks(dg)))
                    foreach(_ -> sweep!(store, dg, schedule, dp, st), 1:3)
                    dF = first(LenticulumCore.scalar_free_energy(store, dg, dp, st))
                    @test dF isa T
                    @test dF ≈ F rtol = tol
                    for v in eachindex(h.variables)
                        b = marginal(store, dg, v)
                        @test DeviceMatrix.device_agrees(b, marginal(host, h, v), 10tol)
                        @test DeviceMatrix.on_device(DeviceMatrix.device_payload(b))
                    end
                end
            end
        end
    end
    # L20: the weight enters the free energy and the EM statistics on the device as on the host
    @testset "Weighted plate" begin
        for T in (Float32, Float64), clustered in (false, true)
            X = T[0.4 -0.3 1.1; 0.2 0.5 -0.7]
            g, ps = weighted_plate(i -> DataFactor(:x, X[:, i]); T, clustered, weight = 7 // 2)
            one, _ = weighted_plate(i -> DataFactor(:x, X[:, i]); T, clustered, weight = 1)
            dg, dp = adapt(DeviceMatrix.device_array(), (g, ps))
            _, _, _, host = infer!(g, plate_schedule(g), ps, (;))
            _, _, _, store = infer!(dg, plate_schedule(dg), dp, (;))
            tol = T == Float32 ? 1e-5 : 1e-10
            F = first(LenticulumCore.scalar_free_energy(host, g, ps, (;)))
            dF = first(LenticulumCore.scalar_free_energy(store, dg, dp, (;)))
            @test dF isa T
            @test dF ≈ F rtol = tol
            @test F ≈ 3.5 * first(LenticulumCore.scalar_free_energy(host, one, ps, (;))) rtol = tol
            clustered || continue
            @test DeviceMatrix.device_agrees(em_step(store, dg, dp, (;)), em_step(host, g, ps, (;)), 20tol)
            running, device_running = RunningStatistics(), RunningStatistics()
            for _ in 1:2
                new, dnew = em_step!(running, host, g, ps, (;)), em_step!(device_running, store, dg, dp, (;))
                @test DeviceMatrix.device_agrees(dnew, new, 20tol)
                @test DeviceMatrix.on_device(dnew.model.lik.A)
            end
        end
    end
end
