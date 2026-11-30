using Test, Random, LenticulumCore, Mycelium

include(joinpath(@__DIR__, "..", "..", "LenticulumCore.jl", "test", "support", "thread_safety.jl"))

function q9_plate()
    b = GraphBuilder()
    plate!(b, :rep, 3) do p, i
        variable!(p, :x, 1)
        variable!(p, :y, 1)
        factor!(p, :prior, PriorFactor(:x, Gaussian(i, 2), _ -> 0.0); freeze = :all)
        factor!(p, :other_prior, PriorFactor(:y, Gaussian(0, 3), _ -> 0.0))
        factor!(p, :relay, RelayFactor(:x, :y))
        connect!(p, :prior, :x, :x)
        connect!(p, :other_prior, :y, :y)
        connect!(p, :relay, :x, :x)
        connect!(p, :relay, :y, :y)
    end
    return build(b)
end

q9_belief(::Nothing) = nothing
q9_belief(::TrivialBelief) = ()
q9_belief(b::GaussianBelief) = (b.η, b.Λ, b.improper)
q9_belief(b::DiracBelief) = b.value
q9_messages(s) = map((s.to_factor, s.to_variable)) do edges
    [m === nothing ? nothing : (m.iteration, q9_belief(m.belief)) for m in edges]
end

function q9_run(g, sched, ps, st)
    s = MessageStore(g)
    sweeps = [first(sweep!(s, g, sched, ps, st; damping = 0.25)) for _ in 1:5]
    energy, _ = scalar_free_energy(s, g, ps, st)
    m, report, _, store = infer!(g, sched, ps, st; maxsweeps = 8)
    memory = sched isa Union{ResidualSchedule,AndersonSchedule} ? get(sched.memory, s, nothing) : nothing
    return (sweeps, energy, q9_messages(s), map(q9_belief, m), report.converged, q9_messages(store),
            memory === nothing ? nothing : typeof(memory))
end

@testset "Q9 shared graph, schedules and sampler" begin
    @info "Q9 Mycelium" threads = Threads.nthreads()
    ps, st = (prior = (q9_frozen = [1.0, 2.0, 3.0, 4.0, 5.0],),), (;)
    schedules = (flooding_schedule, _ -> ResidualSchedule(), g -> AndersonSchedule(flooding_schedule(g)),
                 plate_schedule)
    for (kind, schedule) in enumerate(schedules)
        ref = q9_plate()
        expected = q9_run(ref, schedule(ref), ps, st)
        if kind in (2, 3)
            @test last(expected) !== nothing
        end
        for round in 1:3
            g = q9_plate()
            sched = schedule(g)
            # A unique shape key forces a cold global index memo on each repetition.
            # The same frozen node also passes through the ordinary emission path above.
            entries = q9_concurrent() do i
                fn = factornode(g, replica_name(:prior, 1))
                frozen = Mycelium._active_indices(fn, (q9_unique = zeros(2, kind, round, i),))
                return (frozen, q9_run(g, sched, ps, st))
            end
            @test all(result -> isempty(result[1]) && isequal(result[2], expected), entries)
            lock(g.polarity_lock) do
                @test !isempty(g.polarities[1])
                @test g.energy_rows[] !== nothing
                if kind != 4
                    @test !isempty(g.emit_plans)
                end
                if sched isa ResidualSchedule
                    @test g.repeatable[] === true
                end
            end
        end
    end

    draw_chain(sampler, seed) = begin
        rng = Xoshiro(seed)
        state, _ = gibbs_init(sampler, ps, st; rng)
        [begin
            gibbs_sweep!(state, sampler, ps, st; rng)
            gibbs_points(state, sampler)
         end for _ in 1:4]
    end
    count = max(4, 2 * Threads.nthreads())
    sampler_for(g) = GibbsSampler(g, (replica_name(:x, 1),); schedule = flooding_schedule(g))
    ref = sampler_for(q9_plate())
    expected = [draw_chain(ref, i) for i in 1:count]
    for _ in 1:3
        sampler = sampler_for(q9_plate())
        @test isequal(q9_concurrent(i -> draw_chain(sampler, i); count), expected)
    end
end
