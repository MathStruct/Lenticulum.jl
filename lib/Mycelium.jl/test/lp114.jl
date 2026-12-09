using Test, Mycelium, LenticulumCore, Random, LinearAlgebra

function lp114_priorgraph()
    b = GraphBuilder()
    variable!(b, :x)
    factor!(b, :p, PriorFactor(:x, LenticulumCore.Gaussian([0.0], ones(1,1)), x -> sum(abs2,x)/2))
    connect!(b, :p, :x, :x)
    return build(b)
end

@testset "LP-114 ML-M1" begin
    g = lp114_priorgraph()
    sched = ResidualSchedule(reuse=true)
    cache = Mycelium.init(Mycelium.InferenceProblem(g, (;), (;)), sched)
    Mycelium.solve!(cache)
    @test haskey(sched.memory, cache.store)
    Mycelium.reinit!(cache; reset=true)
    @test !haskey(sched.memory, cache.store)
    fresh = MessageStore(g)
    for (s, sc) in ((cache.store, sched), (fresh, ResidualSchedule(reuse=true)))
        sweep!(s, g, sc, (;), (;))
    end
    @test belief_distance(marginal(cache.store,g,1), marginal(fresh,g,1)) == 0
end

@testset "LP-114 ML-M3" begin
    layout = [(:to_variable, 1, 1)]
    @test !Mycelium._anderson_admissible([0.,-5e-13], [0.,1.], layout)
    @test Mycelium._anderson_admissible([0.,1e-14], [0.,1.], layout)
end

@testset "LP-114 ML-M4" begin
    gauss(d,n) = Mycelium.GaussianBlock(zeros(d,n), ones(d,d), falses(n))
    p = Mycelium.PointBlock(zeros(1,1))
    for b in (gauss(1,2), gauss(2,1))
        @test_throws DimensionMismatch Mycelium.combine_blocks(p,b)
        @test_throws DimensionMismatch Mycelium.combine_blocks(b,p)
    end
    for b in (gauss(1,1), Mycelium.GaussianBlock(zeros(1,1), [ones(1,1)], falses(1)))
        @test_throws DimensionMismatch Mycelium.combine_blocks(gauss(1,2),b)
    end
end

@testset "LP-114 Q41 review: Float32 Dirac damping" begin
    d = Mycelium.damp(DiracBelief(Float32[0,2]),DiracBelief(Float32[1,4]),0.25)
    @test d.value isa Vector{Float32}
    @test d.value == Float32[0.75,3.5]
    @test Mycelium.damp(DiracBelief([1,2]),DiracBelief([3,4]),0.5).value == [2.0,3.0]
end

@testset "LP-114 ML-M5" begin
    for (a,b,valid) in (([1,2],[1,2,3],false), (["a"],["b"],false),
                        ([1.,2.],[0,1],true), (1,2.,true))
        @test Mycelium.can_damp(DiracBelief(a),DiracBelief(b)) == valid
    end
end

@testset "LP-114 ML-M6" begin
    g = build(GraphBuilder())
    for schedule in (tree_schedule, spanning_tree_schedule), root in (nothing, :x)
        @test isempty(Mycelium.tasks(schedule(g; root)))
    end
end

module LP114Sampling
using Mycelium, LenticulumCore, Random, Test, LuxCore
const M = Mycelium
const LC = LenticulumCore
const nt = (;)
struct StatefulProbe <: AbstractLenticulumFactor
    calls::Base.RefValue{Int}
end
LC.channels(::StatefulProbe) = (LC.Channel(:x,2),)
LC.supports_polarity(::StatefulProbe,p::Polarity) = p[:x] isa Unobserved
LuxCore.parameterlength(::StatefulProbe)=0
M.exact_messages(::StatefulProbe)=true
M.repeatable_messages(::StatefulProbe)=true
M.factor_message(f::StatefulProbe,::Symbol,pol,msgs,prior,ps,st) =
    (f.calls[] += 1; (CategoricalBelief(st == 0 ? [1.0,0.0] : [0.0,1.0 ]),st isa Integer ? st+1 : st))
M.local_free_energy(::StatefulProbe,msgs,ps,st) = (10.0+st,st+1)
function stategraph(with_relay, calls=Ref(0))
    b=GraphBuilder(); variable!(b,:x,2)
    factor!(b,:p,StatefulProbe(calls)); connect!(b,:p,:x,:x)
    if with_relay
        variable!(b,:y,2)
        factor!(b,:r,RelayFactor(:x,:y)); connect!(b,:r,:x,:x);connect!(b,:r,:y,:y)
    end
    return build(b)
end

@testset "LP-114 ML-M10 record state" begin
    g = stategraph(false)
    buf = SampleBuffer(WindowFilter(2))
    state = M._record!(buf, MessageStore(g), g, nt, (p=0,), 1)
    entry = only(buf.entries)
    @test entry.energies.factors.p == entry.total == 10
    @test state.p == 1
    b = GraphBuilder()
    variable!(b,:x,2)
    for (name,p) in ((:a,[0.3,0.7]),(:b,[0.8,0.2]))
        factor!(b,name,PriorFactor(:x,CategoricalBelief(p),k -> -log(p[k])))
        connect!(b,name,:x,:x)
    end
    graph = build(b)
    store = MessageStore(graph)
    _, st = propagate!(store,graph,tree_schedule(graph),nt,nt)
    M._record!(buf,store,graph,nt,st,1)
    @test last(buf.entries).total ≈ first(LC.scalar_free_energy(store,graph,nt,st))
end

@testset "LP-114 ML-L10" begin
    for st in ((p=0,), nt)
        calls = Ref(0)
        g = stategraph(true,calls)
        results = map((false,true)) do incremental
            calls[] = 0
            sampler = GibbsSampler(g,(:x,:y);incremental)
            k,out = gibbs_init(sampler,nt,st;rng=MersenneTwister(1))
            (gibbs_points(k,sampler), out, calls[])
        end
        full, inc = results
        @test full[1] == inc[1]
        @test full[2].p == inc[2].p
        @test isempty(st) ? inc[3] < full[3] : inc[3] == full[3]
    end
end
end

module LP114Numerics
using Test, LinearAlgebra, Random, Mycelium, LenticulumCore, ForwardDiff, Zygote, JLArrays
const M = Mycelium
const LC = LenticulumCore
const nt = (;)

@testset "LP-114 ML-M2 product" begin
    for T in (Float32,Float64)
        v = T[1,5,-4]
        J = v*v'
        flat = LC.extended(TrivialBelief(),3,T)
        product = M._potential_conjoin(GaussianBelief(v,J,true),flat)
        @test product.μ ≈ v/sum(abs2,v)
        @test_throws ArgumentError M._potential_conjoin(GaussianBelief(v+T[5,-1,0],J,true),flat)
    end
end

@testset "LP-114 ML-M2 EP" begin
    for T in (Float32,Float64)
        v = T[-3,-9,9]
        S = v*v'
        c = ExtendedGaussian(zeros(T,3),S)
        for scale in (one(T),T(0.3))
            @test M.ep_divide(ExtendedGaussian(v,scale*S),c) !== nothing
        end
        w = T[9,-3,0]
        @test M.ep_divide(ExtendedGaussian(w,S),c) === nothing
        @test M.ep_divide(ExtendedGaussian(v,w*w'),c) === nothing
    end
end

@testset "LP-114 ML-M2 indefinite" begin
    for T in (Float32,Float64)
        v = T[-0.93502194,2.1929567,0.47850066]
        J = v*v'
        @test !M._indefinite(GaussianBelief(zeros(T,3),J,true))
        @test M._indefinite(GaussianBelief(zeros(T,3),J-I,true))
    end
end

@testset "LP-114 ML-M10 Gaussian sampling" begin
    b = GaussianBelief(Float32[0],Diagonal(Float32[1]),false)
    @test sample_belief(MersenneTwister(4),b) isa Vector{Float32}
end

const cats = [CategoricalBelief([0.9,0.1]),CategoricalBelief([0.2,0.8])]
@testset "LP-114 ML-M12" begin
    f(w) = M.variable_entropy(MixtureBelief(cats,[w,1-w]))
    @test only(Zygote.gradient(f,0.3)) ≈ 0.7log(0.59/0.41)
end
struct OverlayProbe{T} <: AbstractLenticulumFactor end
LC.channels(::OverlayProbe)=(LC.Channel(:y,1),)
M.cluster_switch(::OverlayProbe)=nothing
M.cluster_form(::OverlayProbe{T},ps) where {T} =
    M.ClusterForm((y=ones(T,1,1),),ones(T,1,1),ones(T,1,1),zeros(T,1),nothing)
struct HostDeviceForm <: AbstractLenticulumFactor end
LC.channels(::HostDeviceForm)=(LC.Channel(:x,2),)
M.cluster_switch(::HostDeviceForm)=nothing
M.cluster_form(::HostDeviceForm,ps)=
    M.ClusterForm((x=[1.0 0.;0. 1.],),zeros(2,1),[1.0 0.;0. 1.],zeros(1),nothing)

@testset "LP-114 ML-L5 bounds" begin
    c = M.as_cluster(TableFactor((x=2,),zeros(2)))
    @test_throws ArgumentError M.factor_belief(c,(x=DiracBelief(3),),(factor=nt,),nt)
end

@testset "LP-114 ML-L6" begin
    for T in (Float32,BigFloat), normalise in (nothing,:y)
        o = M.OverlayFactor(:f=>OverlayProbe{T}();normalise)
        f = M.cluster_form(o,(f=nt,))
        @test all(x -> eltype(x) === T,(f.A.y,f.C,f.Q,f.logw))
    end
end

if get(ENV,"LENTICULUM_DEVICE_TESTS","false") == "true"
    JLArrays.allowscalar(false)
    @testset "LP-114 ML-M2 mixed residual" begin
        a = ExtendedGaussian([1.,2.],Matrix(1.0I,2,2))
        b = ExtendedGaussian(JLArray(a.μ),JLArray(a.Σ))
        @test relative_residual(a,b,1e-6,1e-6) == 0
    end
    @testset "LP-114 ML-M10 Gaussian device" begin
        b = GaussianBelief(JLArray(Float32[0]),Diagonal(JLArray(Float32[1])),false)
        @test sample_belief(MersenneTwister(4),b) isa JLArray{Float32}
    end
    @testset "LP-114 ML-M11" begin
        a = M._clamped_value(DiracBelief(JLArray(Float32[1,2])),(2,1))
        @test a isa JLArray
        @test Array(a) == reshape(Float32[1,2],2,1)
    end
    @testset "LP-114 ML-M12 device" begin
        expected = -0.41log(0.41)-0.59log(0.59)
        @test M.variable_entropy(MixtureBelief(cats,JLArray([0.3,0.7]))) ≈ expected
    end
    @testset "LP-114 ML-M13" begin
        df = ForwardDiff.derivative(0.0) do t
            J = JLArray([2+t zero(t); zero(t) zero(t)])
            f = M._flat_factor(J,nothing)
            @test f.U isa JLArray && f.N isa JLArray
            sum(abs2,LC._lower_matrix(f.K))
        end
        @test df ≈ 1
    end
    @testset "LP-114 ML-L5 device" begin
        c = M.as_cluster(HostDeviceForm())
        ps = (factor=nt,)
        for (x,expected) in ((DiracBelief(JLArray([1.,2.])),2.5),
                            (GaussianBelief(JLArray([0.,0.]),Diagonal(JLArray([1.,1.])),false),0.5))
            b = M.factor_belief(c,(;x),ps,nt)
            F,_ = M.belief_free_energy(c,b,ps,nt)
            @test F.parts.fit ≈ expected
        end
    end
    @testset "LP-114 ML-L7" begin
        a = DiracBelief(JLArray(Float32[1]))
        b = DiracBelief(JLArray(Float64[0]))
        @test only(Array(M.damp(a,b,0.123456789123).value)) == 0.123456789123
        # Gemini's review of Q41, finding 2: integer device points, and a scalar beside a device point
        @test Array(M.damp(DiracBelief(JLArray([1,2])),DiracBelief(JLArray([3,4])),0.5).value) == [2.0,3.0]
        @test M.damp(DiracBelief(0f0),DiracBelief(JLArray(Float32[1])),0.5).value isa JLArray{Float32}
    end
end

@testset "LP-114 ML-L11" begin
    b = GraphBuilder()
    f = DataFactor(:x,1)
    factor!(b,:f,f)
    @test_throws ArgumentError M.replace_factor!(b,:f,f;freeze=42)
    @test only(b.factors).freeze == ()
end

@testset "LP-114 ML-L2" begin
    m = M.EdgeMessages(2,[[1,2]])
    fill!(m,M.Message(DiracBelief([0.]),1))
    M._set_block!(m,1,M.PointBlock([1. 2.]),2)
    @test all(isnothing,m.beliefs)
    @test [only(m[i].belief.value) for i in 1:2] == [1,2]
    @test all(i -> m[i].iteration == 2,1:2)
end
function residual_grid()
    b = GraphBuilder()
    name(i,j) = Symbol(:x,i,:_,j)
    for i in 1:3, j in 1:3
        variable!(b,name(i,j),2)
    end
    for i in 1:3, j in 1:3, (di,dj) in ((0,1),(1,0))
        i+di <= 3 && j+dj <= 3 || continue
        a, c = name(i,j), name(i+di,j+dj)
        f = Symbol(a,c)
        factor!(b,f,TableFactor((a=2,b=2),log.([0.6 0.4;0.4 0.6])))
        connect!(b,f,:a,a)
        connect!(b,f,:b,c)
    end
    return build(b)
end


@testset "LP-114 ML-L1" begin
    g = residual_grid()
    store = MessageStore(g)
    sc = ResidualSchedule()
    _, st = sweep!(store,g,sc,nt,nt)
    sweep!(store,g,sc,nt,st)
    mem = sc.memory[store]
    # Saving the edge buffers should retain each original belief and its stamp.
    for (saved,m) in ((mem.to_variable,store.to_variable),(mem.to_factor,store.to_factor))
        @test saved.beliefs == m.beliefs
        @test saved.iterations == m.iterations
        @test saved.beliefs !== m.beliefs
    end
end
end
