module ParallelFloodingTests

using Test, Random, Mycelium, LenticulumCore
using LenticulumCore: Channel, Polarity, Unobserved, TrivialBelief
using OhMyThreads: SerialScheduler, DynamicScheduler, StaticScheduler
using ForwardDiff: derivative

const SCHEDULERS = (DynamicScheduler(), StaticScheduler(), DynamicScheduler(; ntasks = 3),
                    DynamicScheduler(; chunksize = 1))

# A pair potential N(x - y; 0, variance), with the same convolution in both directions.
struct GaussianLink <: AbstractLenticulumFactor
    variance::Float64
end
LenticulumCore.channels(::GaussianLink) = (Channel(:x, 1), Channel(:y, 1))
LenticulumCore.supports_polarity(::GaussianLink, ::Polarity) = true
Mycelium.repeatable_messages(::GaussianLink) = true
function Mycelium.factor_message(f::GaussianLink, target::Symbol, pol, inputs, prior, ps, st)
    source = target === :x ? :y : :x
    haskey(inputs, source) || return TrivialBelief(), st
    b = inputs[source]
    return Gaussian(only(belief_mean(b)), only(belief_cov(b)) + f.variance), st
end

# The same potential without the opt-in, and one whose message on :y always throws.
struct PlainLink <: AbstractLenticulumFactor
    variance::Float64
end
LenticulumCore.channels(::PlainLink) = (Channel(:x, 1), Channel(:y, 1))
LenticulumCore.supports_polarity(::PlainLink, ::Polarity) = true
Mycelium.factor_message(f::PlainLink, target::Symbol, pol, inputs, prior, ps, st) =
    Mycelium.factor_message(GaussianLink(f.variance), target, pol, inputs, prior, ps, st)

struct ThrowingLink <: AbstractLenticulumFactor end
LenticulumCore.channels(::ThrowingLink) = (Channel(:x, 1), Channel(:y, 1))
LenticulumCore.supports_polarity(::ThrowingLink, ::Polarity) = true
Mycelium.repeatable_messages(::ThrowingLink) = true
function Mycelium.factor_message(::ThrowingLink, target::Symbol, pol, inputs, prior, ps, st)
    target === :y && error("probe refused")
    return Mycelium.factor_message(GaussianLink(1.0), target, pol, inputs, prior, ps, st)
end

function gaussian_graph(rng, n, pairs)
    b = GraphBuilder()
    for i in 1:n
        v, f = Symbol(:x, i), Symbol(:p, i)
        variable!(b, v, 1)
        factor!(b, f, PriorFactor(:x, Gaussian(randn(rng), 0.1 + rand(rng)), _ -> 0.0))
        connect!(b, f, :x, v; direction = Emitting())
    end
    for (k, (i, j)) in enumerate(pairs)
        f = Symbol(:link, k)
        factor!(b, f, GaussianLink(0.5 + rand(rng)))
        connect!(b, f, :x, Symbol(:x, i))
        connect!(b, f, :y, Symbol(:x, j))
    end
    return build(b)
end

belief_value(::Nothing) = nothing
belief_value(::TrivialBelief) = ()
belief_value(b::GaussianBelief) = (b.η, b.Λ, b.improper)

function messages(store)
    return map((store.to_factor, store.to_variable)) do edges
        [m === nothing ? nothing : (m.iteration, belief_value(m.belief)) for m in edges]
    end
end

marginal_values(s, g) =
    [(belief_mean(b), belief_cov(b)) for b in (marginal(s, g, i) for i in 1:nvariables(g))]

function compare_runs(initial, g, ps, st; damping)
    serial = flooding_schedule(g; scheduler = SerialScheduler())
    @test Mycelium._repeatable_graph_messages(g)
    for scheduler in SCHEDULERS
        threaded = flooding_schedule(g; scheduler)
        a, b = deepcopy(initial), deepcopy(initial)
        sa = sb = st
        for _ in 1:4
            ra, sa = sweep!(a, g, serial, ps, sa; damping)
            rb, sb = sweep!(b, g, threaded, ps, sb; damping)
            @test ra === rb
            @test a.iteration == b.iteration
            @test isequal(messages(a), messages(b))
            @test isequal(marginal_values(a, g), marginal_values(b, g))
            @test sa == sb
        end
        a, b = deepcopy(initial), deepcopy(initial)
        ra, sa = propagate!(a, g, serial, ps, st; damping, tol = 1e-10, rtol = 1e-9)
        rb, sb = propagate!(b, g, threaded, ps, st; damping, tol = 1e-10, rtol = 1e-9)
        @test ra.converged && rb.converged
        @test ra.sweeps == rb.sweeps == a.iteration - initial.iteration == b.iteration - initial.iteration
        @test ra.residual === rb.residual
        @test isequal(messages(a), messages(b))
        @test isequal(marginal_values(a, g), marginal_values(b, g))
        @test sa == sb
        @test all(f -> haskey(sb, f.params), g.factors)
    end
end

struct CountingGaussian{Count} <: AbstractLenticulumFactor end
LenticulumCore.channels(::CountingGaussian) = (Channel(:x, 1),)
LenticulumCore.supports_polarity(::CountingGaussian, p::Polarity) = p[:x] isa Unobserved
Mycelium.repeatable_messages(::CountingGaussian) = true
LenticulumCore.islearnable(::CountingGaussian) = true
function Mycelium.factor_message(::CountingGaussian{Count}, target::Symbol, pol, inputs, prior, ps, st) where {Count}
    μ = ps.μ
    Count || return Gaussian(μ, one(μ)), st
    n = st.n
    return Gaussian(μ + n, one(μ)), (n = n + 1,)
end

function source_graph(; counting)
    b = GraphBuilder()
    for i in 1:3
        v, f = Symbol(:x, i), Symbol(:f, i)
        variable!(b, v, 1)
        factor!(b, f, CountingGaussian{counting}(); params = :source)
        connect!(b, f, :x, v; direction = Emitting())
    end
    return build(b)
end

@testset "Parallel flooding" begin
    @testset "Gaussian trees and loopy grids" begin
        for seed in 1:2
            rng = Xoshiro(seed)
            g = gaussian_graph(rng, 12, [(rand(rng, 1:i-1), i) for i in 2:12])
            @test istree(g)
            for damping in (0.0, 0.25)
                compare_runs(MessageStore(g), g, (;), (;); damping)
            end
        end
        links = [(i + 4*(j-1), i+di + 4*(j+dj-1))
                 for i in 1:4 for j in 1:4 for (di, dj) in ((1, 0), (0, 1)) if i+di <= 4 && j+dj <= 4]
        g = gaussian_graph(Xoshiro(3), 16, links)
        @test !istree(g)
        for damping in (0.0, 0.25)
            compare_runs(MessageStore(g), g, (;), (;); damping)
        end
    end

    @testset "Live plate rows" begin
        b = GraphBuilder()
        plate!(b, :rep, 5) do p, i
            variable!(p, :x, 1)
            variable!(p, :y, 1)
            factor!(p, :prior_x, PriorFactor(:x, Gaussian(Float64(i), 2.0), _ -> 0.0))
            factor!(p, :prior_y, PriorFactor(:y, Gaussian(0.0, 3.0), _ -> 0.0))
            factor!(p, :link, RelayFactor(:x, :y))
            connect!(p, :prior_x, :x, :x)
            connect!(p, :prior_y, :y, :y)
            connect!(p, :link, :x, :x)
            connect!(p, :link, :y, :y)
        end
        g = build(b)
        s = MessageStore(g)
        st = (;)
        for _ in 1:2
            _, st = sweep!(s, g, plate_schedule(g), (;), st)
        end
        @test any(!isnothing, s.to_variable.blocks)
        @test any(!isnothing, s.to_factor.blocks)
        compare_runs(s, g, (;), st; damping = 0.25)
    end

    @testset "EP skip preserves an edge" begin
        b = GraphBuilder()
        variable!(b, :x, 1)
        variable!(b, :y, 1)
        factor!(b, :ep, RelayFactor(:x, :y); rule = ExpectationPropagationRule())
        ein = connect!(b, :ep, :x, :x; direction = Absorbing())
        eout = connect!(b, :ep, :y, :y; direction = Emitting())
        g = build(b)
        for old in (nothing, Message(Gaussian(2.0, 3.0), 0))
            for scheduler in SCHEDULERS
                a, s = MessageStore(g), MessageStore(g)
                for store in (a, s)
                    store.to_factor[ein] = Message(GaussianBelief([2.0], fill(-1.0, 1, 1), true), 0)
                    store.to_variable[eout] = old
                end
                r, st = sweep!(a, g, flooding_schedule(g), (;), (;))
                rp, stp = sweep!(s, g, flooding_schedule(g; scheduler), (;), (;))
                @test r === rp && st == stp
                @test isequal(messages(a), messages(s))
                @test s.to_variable[eout] === old
            end
        end
    end

    @testset "State fallback and ForwardDiff" begin
        g = source_graph(; counting = true)
        ps, st = (source = (μ = 1.0,),), (source = (n = 0,),)
        @test Mycelium._repeatable_graph_messages(g)
        a = MessageStore(g)
        r, sa = sweep!(a, g, flooding_schedule(g), ps, st)
        @test sa == (source = (n = 3,),)
        @test first.(first.(marginal_values(a, g))) == [1, 2, 3]
        for scheduler in SCHEDULERS
            s = MessageStore(g)
            rp, sp = sweep!(s, g, flooding_schedule(g; scheduler), ps, st)
            @test r === rp && sa == sp
            @test a.iteration == s.iteration == 1
            @test isequal(messages(a), messages(s))
        end

        g = source_graph(; counting = false)
        function objective(μ, scheduler)
            s = MessageStore(g)
            sched = flooding_schedule(g; scheduler)
            sweep!(s, g, sched, (source = (; μ),), (;))
            return sum(i -> only(belief_mean(marginal(s, g, i)))^2, 1:3)
        end
        serial = SerialScheduler()
        @test derivative(μ -> objective(μ, serial), 1.5) === 9.0
        for scheduler in SCHEDULERS
            @test objective(1.5, scheduler) === objective(1.5, serial)
            @test derivative(μ -> objective(μ, scheduler), 1.5) ===
                  derivative(μ -> objective(μ, serial), 1.5)
        end
    end

    @testset "Empty and one-task schedules" begin
        g = source_graph(; counting = false)
        @test flooding_schedule(g).scheduler isa SerialScheduler
        @test_throws ArgumentError flooding_schedule(g; scheduler = DynamicScheduler(; threadpool = :interactive))
        ps = (source = (μ = 1.0,),)
        for n in 0:1, st in (nothing, (;), (source = nothing,)), scheduler in SCHEDULERS
            ts = all_tasks(g)[1:n]
            a, b = MessageStore(g), MessageStore(g)
            @test sweep!(a, g, FloodingSchedule(ts), ps, st) ===
                  sweep!(b, g, FloodingSchedule(ts; scheduler), ps, st)
            @test a.iteration == b.iteration == 1
            @test isequal(messages(a), messages(b))
        end
    end

    # Review of Q10a (Sonnet, 2026-12-02): the comparisons above also pass if the threaded path
    # always fell back to serial; these pin which path runs, and the throw fallback.
    @testset "Which path runs" begin
        g = gaussian_graph(Xoshiro(4), 6, [(i, i + 1) for i in 1:5])
        s = MessageStore(g)
        propagate!(s, g, flooding_schedule(g), (;), (;); maxsweeps = 2, tol = -1.0)
        threaded_compute(g, s, ps, st) = (ts = all_tasks(g);
            Mycelium._flooding_threaded!(Vector{Any}(undef, length(ts)), Vector{Bool}(undef, length(ts)), s, g, ts,
                                         Mycelium._indexed(ps), Mycelium._statebuffer(st), 0.0, DynamicScheduler()))
        @test threaded_compute(g, s, (;), (;)) !== nothing           # repeatable and stateless: parallel
        gc = source_graph(; counting = true)
        @test threaded_compute(gc, MessageStore(gc), (source = (μ = 1.0,),), (source = (n = 0,),)) === nothing
        gs = source_graph(; counting = false)
        @test threaded_compute(gs, MessageStore(gs), (source = (μ = 1.0,),), (;)) !== nothing
    end

    @testset "A factor without repeatable_messages keeps the graph serial" begin
        b = GraphBuilder()
        for i in 1:2
            variable!(b, Symbol(:x, i), 1)
            factor!(b, Symbol(:p, i), PriorFactor(:x, Gaussian(Float64(i), 1.0), _ -> 0.0))
            connect!(b, Symbol(:p, i), :x, Symbol(:x, i); direction = Emitting())
        end
        factor!(b, :link, PlainLink(0.5))
        connect!(b, :link, :x, :x1); connect!(b, :link, :y, :x2)
        g = build(b)
        @test !Mycelium._repeatable_graph_messages(g)
        a, c = MessageStore(g), MessageStore(g)
        for _ in 1:3
            @test sweep!(a, g, flooding_schedule(g), (;), (;)) ===
                  sweep!(c, g, flooding_schedule(g; scheduler = DynamicScheduler()), (;), (;))
        end
        @test isequal(messages(a), messages(c))
    end

    @testset "A probe that throws: serial redo, the same exception" begin
        b = GraphBuilder()
        for i in 1:2
            variable!(b, Symbol(:x, i), 1)
            factor!(b, Symbol(:p, i), PriorFactor(:x, Gaussian(Float64(i), 1.0), _ -> 0.0))
            connect!(b, Symbol(:p, i), :x, Symbol(:x, i); direction = Emitting())
        end
        factor!(b, :link, ThrowingLink())
        connect!(b, :link, :x, :x1); connect!(b, :link, :y, :x2)
        g = build(b)
        a, c = MessageStore(g), MessageStore(g)
        @test_throws ErrorException("probe refused") sweep!(a, g, flooding_schedule(g), (;), (;))
        @test_throws ErrorException("probe refused") sweep!(c, g, flooding_schedule(g; scheduler = DynamicScheduler()), (;), (;))
        @test a.iteration == c.iteration
        @test isequal(messages(a), messages(c))
    end
end

end
