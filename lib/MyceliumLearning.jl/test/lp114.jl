module LP114Learning
using Test
using MyceliumLearning, Mycelium, LenticulumCore, ForwardDiff, Zygote, ADTypes, Random, LinearAlgebra, DifferentiationInterface, LuxCore

const M = Mycelium
const ML = MyceliumLearning
const LC = LenticulumCore
const nt = (;)
struct NormalProbe <: AbstractLenticulumFactor end
LC.channels(::NormalProbe) = (LC.Channel(:x,1),)
LC.supports_polarity(::NormalProbe,p::Polarity) = p[:x] isa Unobserved
LC.islearnable(::NormalProbe) = true
M.factor_message(::NormalProbe,::Symbol,pol,msgs,prior,ps,st) =
    (LC.Gaussian(ps.mu,fill(eltype(ps.mu)(0.5),1,1)),st)
M.local_free_energy(::NormalProbe,msgs,ps,st) = (sum(abs2,msgs.x.value .- ps.mu),st)
M.factor_belief(::NormalProbe,msgs,ps,st) = msgs.x
M.belief_free_energy(::NormalProbe,b::DiracBelief,ps,st) = (sum(abs2,b.value .- ps.mu),st)
function normalgraph()
    b=GraphBuilder(); variable!(b,:x,1); variable!(b,:pin,1)
    factor!(b,:p,NormalProbe()); connect!(b,:p,:x,:x)
    factor!(b,:relay,RelayFactor(:x,:pin)); connect!(b,:relay,:x,:x); connect!(b,:relay,:pin,:pin)
    return build(b)
end
function catgraph(mixed=false)
    b=GraphBuilder();variable!(b,:x,2)
    for (n,p) in ((:a,[0.4,0.6]),(:b,[0.7,0.3]))
        factor!(b,n,PriorFactor(:x,CategoricalBelief(p),k->-log(p[k])))
        connect!(b,n,:x,:x; coupling=mixed && n === :b ? ExactCoupling() : DiagonalCoupling())
    end
    return build(b)
end
const state_history=Tuple{Symbol,Int}[]
struct StateProbe <: AbstractLenticulumFactor end
LuxCore.parameterlength(::StateProbe) = 0
LC.channels(::StateProbe) = (LC.Channel(:x,1),)
LC.supports_polarity(::StateProbe,p::Polarity) = p[:x] isa Unobserved
M.factor_message(::StateProbe,::Symbol,pol,msgs,prior,ps,st) =
    (push!(state_history,(:message,st)); (LC.Gaussian([Float64(st)],ones(1,1)),st+1))
M.local_free_energy(::StateProbe,msgs,ps,st) = (push!(state_history,(:energy,st)); (Float64(st),st+1))

LC.islearnable(::StateProbe) = true
function emproblem()
    b = GraphBuilder()
    variable!(b,:x,1)
    factor!(b,:f,StateProbe())
    connect!(b,:f,:x,:x)
    return EMProblem(build(b),(f=[1.0],),(f=0,))
end

@testset "LP-114 ML-M15 state" begin
    prob = emproblem()
    seen = Int[]
    mstep = (s,g,p,st) -> (push!(seen,st.f); (f=p.f ./ 2,))
    for accelerate in (false,true)
        empty!(seen)
        empty!(state_history)
        cache = ML.init(prob, EM(tree_schedule(prob.g); accelerate, mstep, sweeps=2); iters=3)
        ML.step!(cache)
        @test last.(state_history) == collect(0:length(state_history)-1)
        if accelerate
            # Energy increases with every read, so the trial is rejected.
            @test cache.ps.f == [0.25]
            @test seen == [3,6,9]
            @test cache.st.f == 6
        else
            @test seen == [3]
            @test cache.st.f == length(state_history)
        end
    end
end

@testset "LP-114 ML-M15 budgets" begin
    prob = emproblem()
    sc = tree_schedule(prob.g)
    @test_throws ArgumentError EM(sc;sweeps=0)
    @test_throws ArgumentError ML.init(prob,EM(sc);iters=-1)
end

@testset "LP-114 ML-M9" begin
    for isolated in (false,true)
        b = GraphBuilder()
        isolated && variable!(b,:x,2)
        g = build(b)
        F(t) = ML._graph_scalar(MessageStore(g),g,(unused=t,),nt)
        @test F(1.) == 0
        @test ForwardDiff.derivative(F,1.) == 0
        # Zygote: `nothing` is its zero for a parameter the scalar does not read
        @test something(only(Zygote.gradient(F,1.)),0.0) == 0
    end
end

@testset "LP-114 ML-M8 record" begin
    g = catgraph()
    sc = ResidualSchedule()
    events = MessageTask[]
    f(t) = (infer!(g,sc,nt,nt;record=events); t^2)
    f(2.)
    reference = copy(events)
    empty!(events)
    @test only(Zygote.gradient(f,2.)) == 4
    @test length(reference) == 7
    @test events == reference
end

@testset "LP-114 ML-M8 zero sweeps" begin
    g = catgraph()
    sc = SequentialSchedule(M.all_tasks(g))
    f(t) = (infer!(g,sc,nt,nt;maxsweeps=0); t^2)
    @test only(Zygote.gradient(f,2.)) == 4
    # with parameters the rule must carry back (Gemini's review of Q41, finding 3)
    gn = normalgraph(); scn = SequentialSchedule(M.all_tasks(gn))
    h(mu) = (first(infer!(gn,scn,(p=(mu=mu,),relay=nt),nt;maxsweeps=0)); sum(abs2,mu))
    @test only(Zygote.gradient(h,[0.3])) ≈ [0.6]
end

@testset "LP-114 ML-M8 plate/hybrid replay" begin
    g = catgraph()
    ts = M.all_tasks(g)
    for sc in (PlateSchedule([ts]),HybridSchedule(ts),grouped_schedule(g,SequentialSchedule(ts)))
        f(t) = (infer!(g,sc,nt,nt;maxsweeps=2); t^2)
        err = try Zygote.gradient(f,2.); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin(string(nameof(typeof(sc))),sprint(showerror,err))
        @test occursin("TreeSchedule",sprint(showerror,err))
        @test occursin("free_energy_gradient",sprint(showerror,err))
        @test_broken only(Zygote.gradient(f,2.)) == 4
    end
end

function pinned_derivative(ad)
    ps = (p=(mu=Float32[0.3],),)
    sampler = GibbsSampler(normalgraph(),(:pin,))
    buf = SampleBuffer(WindowFilter(4))
    M.record!(buf,sampler,(pin=Float32[0.6],),ps,nt)
    return only(ML.sample_gradient(buf,sampler,ps,nt;ad,through_inference=true).p.mu)
end
@testset "LP-114 ML-M14 reverse mode" begin
    @test_throws "ForwardDiff" pinned_derivative(AutoZygote())
    @test_throws ArgumentError pinned_derivative(AutoZygote())
    @test_broken pinned_derivative(AutoZygote()) ≈ -0.6f0
end
@testset "LP-114 ML-M14 weights" begin
    @test pinned_derivative(AutoForwardDiff()) === -0.6f0
end

@testset "LP-114 ML-M7" begin
    g = catgraph(true)
    sc = tree_schedule(g)
    @test free_energy_gradient(MessageStore(g),g,nt,nt;adjoint=:implicit,schedule=sc) == (a=nt,b=nt)
    # an unconverged reference is refused with the convergence error, not the coordinate one the mixed
    # branch threw before (Gemini's review of Q41, finding 4). The full-update check placed before the
    # mixed branch has no failing input yet: tested by reading only.
    @test_throws r"did not converge" free_energy_gradient(MessageStore(g),g,nt,nt;adjoint=:implicit,schedule=sc,maxsweeps=1)
end

@testset "LP-114 ML-L8 draw" begin
    b = GaussianBelief(Float32[0],Diagonal(Float32[1]),false)
    @test ML._draw(MersenneTwister(4),b) isa Vector{Float32}
end

# ML-L8 unused key: not changed. The replay driver refuses a key no factor reads (I17-3 in
# lib/Lenticulum.jl/test/coupled_spec.jl), so a misspelt key cannot get a silent zero gradient.
@testset "LP-114 ML-L8 unused key refused by the replay pin map" begin
    @test_throws ArgumentError ML._graph_posmap(normalgraph(),(p=(mu=[0.3],),surplus=[1.0]))
end
end
