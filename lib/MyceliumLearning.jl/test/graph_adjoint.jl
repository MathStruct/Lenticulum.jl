using Test, Mycelium, LenticulumCore, LinearAlgebra, ADTypes, Random
using DifferentiationInterface, ForwardDiff, Zygote

include("support/adjoint_gaussian.jl")

@testset "LP-002 C realised flooding/residual/damped replay" begin
    for loopy in (false,true), coupling in (ExactCoupling(),PathwiseCoupling())
        g,p,st=adjoint_gaussian_graph(;loopy,coupling)
        for sched in (SequentialSchedule(all_tasks(g)),flooding_schedule(g),ResidualSchedule(maxtasks=5)), damping in (0.0,0.35)
            n=12
            ops=MyceliumLearning._realised_tasks(g,sched,n,p,st;damping)
            tape,store,state=MyceliumLearning._reference_tape(g,ops,p,st,nothing,damping)
            reference=adjoint_reference_loss(p,g,st,sched,n,damping)
            @test MyceliumLearning._graph_scalar(store,g,p,state) ≈ reference atol=2e-12
            # Residual choices are fixed before perturbation, including at ties.
            realised=sched isa ResidualSchedule ? SequentialSchedule(ops) : sched
            count=sched isa ResidualSchedule ? 1 : n
            fd=parameter_gradient(q -> adjoint_reference_loss(q,g,st,realised,count,damping),p)
            for ad in (nothing,AutoForwardDiff(),AutoZygote())
                grad=free_energy_gradient(MessageStore(g),g,p,st;ad,schedule=sched,nsweeps=n,damping)
                @test adjoint_flat(grad) ≈ adjoint_flat(fd) atol=5e-7 rtol=5e-7
            end
            # Raw ChainRules inference uses the realised count/choices and damping.
            # SequentialSchedule avoids TreeSchedule's intentional one-sweep stop.
            raw=parameter_gradient(p;ad=AutoZygote()) do q
                _,_,_,s=infer!(g,sched,q,st;maxsweeps=n,tol=0.0,damping)
                first(scalar_free_energy(s,g,q,st))
            end
            @test adjoint_flat(raw) ≈ adjoint_flat(fd) atol=5e-7 rtol=5e-7
        end
    end
end

@testset "LP-002 C implicit graph adjoint and Gaussian closed forms" begin
    reference_errors=Float64[]
    for loopy in (false,true), coupling in (ExactCoupling(),PathwiseCoupling())
        g,p,st=adjoint_gaussian_graph(;loopy,coupling)
        sched=loopy ? flooding_schedule(g) : tree_schedule(g)
        _,report,_,s=infer!(g,sched,p,st;tol=1e-12,maxsweeps=1000)
        @test report.converged
        # Dense exact global Gaussian oracle. Bethe is exact on the tree only;
        # loopy Bethe references reconverge at every parameter perturbation.
        function closed(q)
            Q=diagm([q.u.q,q.v.q,q.w.q])+q.a.k*[1 -1 0;-1 1 0;0 0 0]+q.b.k*[0 0 0;0 1 -1;0 -1 1]
            h=[q.u.h,q.v.h,q.w.h]
            return (logdet(Q)-3log(2π)-dot(h,Q\h))/2
        end
        reference=parameter_gradient(p) do q
            if loopy
                _,r,_,ss=infer!(g,sched,q,st;tol=1e-13,maxsweeps=1000)
                r.converged || error("reference not converged")
                first(scalar_free_energy(ss,g,q,st))
            else
                closed(q)
            end
        end
        if !loopy
            @test first(scalar_free_energy(s,g,p,st)) ≈ closed(p) atol=1e-12
        end
        for ad in (nothing,AutoForwardDiff(),AutoZygote()), solver in (:dense,:gmres,:krylov)
            grad=free_energy_gradient(s,g,p,st;ad,adjoint=:implicit,schedule=sched,
                linear_solver=solver,tol=1e-12,linear_tol=ad===nothing ? 2e-7 : 1e-10)
            @test adjoint_flat(grad) ≈ adjoint_flat(reference) atol=5e-7 rtol=5e-7
            push!(reference_errors,norm(adjoint_flat(grad)-adjoint_flat(reference))/max(1,norm(adjoint_flat(reference))))
            unroll=free_energy_gradient(s,g,p,st;ad,schedule=sched,nsweeps=loopy ? 100 : 2)
            @test adjoint_flat(grad) ≈ adjoint_flat(unroll) atol=5e-7 rtol=5e-7
        end
        if loopy && coupling isa ExactCoupling
            implicit=free_energy_gradient(s,g,p,st;ad=AutoForwardDiff(),adjoint=:implicit,schedule=sched,tol=1e-12)
            errors=map((4,8,16,32,64)) do n
                d=free_energy_gradient(s,g,p,st;ad=AutoForwardDiff(),schedule=sched,nsweeps=n)
                norm(adjoint_flat(d)-adjoint_flat(implicit))
            end
            @test all(diff(collect(errors)) .< 0)
            @test last(errors) < 1e-8
            @info "LP-002 C unrolled convergence to implicit Bethe gradient" sweeps=(4,8,16,32,64) errors
        end
    end
    @info "LP-002 C maximum scaled implicit gradient error to Gaussian references" error=maximum(reference_errors)
end

@testset "LP-002 C implicit cuts, freezing, damping, failures" begin
    for opts in ((cut=true,),(diagonal=true,),(freeze=(:h,),),(freeze=:all,))
        g,p,st=adjoint_gaussian_graph(;loopy=true,opts...)
        sched=SequentialSchedule(all_tasks(g))
        for ad in (nothing,AutoForwardDiff(),AutoZygote())
            d=free_energy_gradient(MessageStore(g),g,p,st;ad,schedule=sched,adjoint=:implicit,tol=1e-12,
                linear_tol=ad===nothing ? 2e-7 : 1e-10)
            if MyceliumLearning._mixed_cuts(g)
                # LP-021 option 3: on a mixed graph the implicit adjoint is the envelope gradient at
                # the fixed point, not the derivative of the cut replay
                _,_,stc,sc=infer!(g,sched,p,st;tol=1e-12,maxsweeps=1000)
                @test adjoint_flat(d) ≈ adjoint_flat(free_energy_gradient(sc,g,p,stc;ad)) atol=5e-7 rtol=5e-7
            else
                u=free_energy_gradient(MessageStore(g),g,p,st;ad,schedule=sched,nsweeps=60)
                @test adjoint_flat(d) ≈ adjoint_flat(u) atol=5e-7 rtol=5e-7
            end
            damped=free_energy_gradient(MessageStore(g),g,p,st;ad,schedule=ResidualSchedule(maxtasks=10),
                damping=0.3,adjoint=:implicit,tol=1e-12,linear_tol=ad===nothing ? 2e-7 : 1e-10)
            @test adjoint_flat(damped) ≈ adjoint_flat(d) atol=5e-7 rtol=5e-7
        end
    end
    gd,pd,sd=adjoint_gaussian_graph(;loopy=true,coupling=DiagonalCoupling())
    dsched=flooding_schedule(gd)
    _,_,_,ds=infer!(gd,dsched,pd,sd;tol=1e-12,maxsweeps=1000)
    for ad in (nothing,AutoForwardDiff(),AutoZygote())
        fixed=free_energy_gradient(ds,gd,pd,sd;ad)
        @test any(!iszero,adjoint_flat(fixed))
        for solver in (:dense,:gmres,:krylov)
            d=free_energy_gradient(ds,gd,pd,sd;ad,schedule=dsched,adjoint=:implicit,
                linear_solver=solver,tol=1e-12,linear_tol=ad===nothing ? 2e-7 : 1e-10)
            @test adjoint_flat(d) ≈ adjoint_flat(fixed) atol=2e-8 rtol=2e-8
        end
    end
    g,p,st=adjoint_gaussian_graph(;loopy=true)
    alias_gradient(solver) = free_energy_gradient(MessageStore(g),g,p,st;
        ad=AutoZygote(),schedule=flooding_schedule(g),adjoint=:implicit,linear_solver=solver)
    @test reinterpret(UInt64, adjoint_flat(alias_gradient(:krylov))) ==
          reinterpret(UInt64, adjoint_flat(alias_gradient(:gmres)))
    for kw in ((maxsweeps=1,), (linear_solver=:bad,), (tol=0.0,), (linear_maxiter=0,),
            (schedule=SequentialSchedule(all_tasks(g)[1:1]),), (adjoint=:bad,), (damping=1.0,))
        args=merge((schedule=flooding_schedule(g),adjoint=:implicit),kw)
        @test_throws ArgumentError free_energy_gradient(MessageStore(g),g,p,st;args...)
    end
    @test_throws ArgumentError free_energy_gradient(MessageStore(g),g,p,merge(st,(u=(counter=1,),));schedule=flooding_schedule(g),adjoint=:implicit)
    @test_throws ArgumentError free_energy_gradient(MessageStore(g),g,p,st;ad=AutoZygote(),schedule=flooding_schedule(g),adjoint=:implicit,linear_solver=:krylov,linear_maxiter=1)
    @test_throws ArgumentError("implicit graph GMRES did not converge: maxiters") free_energy_gradient(
        MessageStore(g),g,p,st;ad=AutoZygote(),schedule=flooding_schedule(g),adjoint=:implicit,
        linear_solver=:gmres,linear_maxiter=1)
    # A zero-budget ResidualSchedule is now refused at construction (LP-019 item 9).
    @test_throws ArgumentError ResidualSchedule(maxtasks=0)
    for sched in (SequentialSchedule([MessageTask(0,:to_factor)]),
            SequentialSchedule([MessageTask(1,:bad)]))
        for adjoint in (:unrolled,:implicit)
            @test_throws ArgumentError free_energy_gradient(MessageStore(g),g,p,st;schedule=sched,adjoint)
        end
    end
    for ad in (AutoEnzyme(),AutoMooncake()), adjoint in (:unrolled,:implicit)
        @test_throws ArgumentError free_energy_gradient(MessageStore(g),g,p,st;ad,
            schedule=flooding_schedule(g),adjoint)
    end
    edge=g.edges[1]
    g.edges[1]=Edge(edge.factor,edge.channel,edge.variable,edge.direction,ScoreFunctionCoupling())
    @test_throws (msg -> occursin("score estimators are unsupported",msg)) free_energy_gradient(
        MessageStore(g),g,p,st;schedule=flooding_schedule(g),adjoint=:implicit)
end

struct AdjointDirac <: AbstractLenticulumFactor end
LenticulumCore.channels(::AdjointDirac) = channels(AdjointUnary())
LenticulumCore.supported_polarities(::AdjointDirac) = supported_polarities(AdjointUnary())
LenticulumCore.supports_polarity(::AdjointDirac,p::Polarity) = p in supported_polarities(AdjointUnary())
LenticulumCore.islearnable(::AdjointDirac) = true
Mycelium.factor_message(::AdjointDirac,t::Symbol,pol,inputs,prior,p,st) = (DiracBelief(p.a),st)
Mycelium.local_free_energy(::AdjointDirac,bs,p,st) = (0.0,st)

struct AdjointIntroducesState <: AbstractLenticulumFactor end
LenticulumCore.channels(::AdjointIntroducesState) = channels(AdjointDirac())
LenticulumCore.supported_polarities(::AdjointIntroducesState) = supported_polarities(AdjointDirac())
LenticulumCore.supports_polarity(::AdjointIntroducesState,p::Polarity) = p in supported_polarities(AdjointDirac())
Mycelium.factor_message(::AdjointIntroducesState,t::Symbol,pol,inputs,prior,p,st) = (DiracBelief(0.7),(counter=1,))
Mycelium.local_free_energy(::AdjointIntroducesState,bs,p,st) = (0.0,st)

struct AdjointSolveTestContext{A,F}
    x::Vector{Float64}
    ps::NamedTuple{(),Tuple{}}
    ad::A
    ε::Float64
    map::F
end
MyceliumLearning._graph_state_map(x,p,c::AdjointSolveTestContext) = c.map(x)
MyceliumLearning._graph_map_dot(x,p,c::AdjointSolveTestContext,v) = dot(v,c.map(x))

@testset "LP-002 C Dirac fixed point, parameter step and singular system" begin
    b=GraphBuilder(); variable!(b,:x)
    factor!(b,:source,AdjointDirac()); factor!(b,:loss,LossFactor((:x,),x->x*x/2))
    connect!(b,:source,:x,:x;direction=Emitting(),coupling=ExactCoupling())
    connect!(b,:loss,:x,:x;direction=Absorbing(),coupling=ExactCoupling())
    g=build(b); p=(source=(a=0.7,),loss=(;)); st=(source=(;),loss=(;))
    for ad in (nothing,AutoForwardDiff(),AutoZygote()), solver in (:dense,:gmres,:krylov)
        kw=(;ad,schedule=flooding_schedule(g),adjoint=:implicit,linear_solver=solver)
        d=free_energy_gradient(MessageStore(g),g,p,st;kw...)
        @test d.source.a ≈ p.source.a atol=1e-8
        pn,sn,on=parameter_step(MessageStore(g),g,p,st;kw...)
        @test pn.source.a ≈ 0.99p.source.a atol=1e-8
        @test sn == st
    end
    for (coupling,detach) in ((DiagonalCoupling(),false),(ExactCoupling(),true))
        for i in eachindex(g.edges)
            e=g.edges[i]
            g.edges[i]=Edge(e.factor,e.channel,e.variable,e.direction,coupling,detach)
        end
        _,_,_,store=infer!(g,flooding_schedule(g),p,st)
        for ad in (nothing,AutoForwardDiff(),AutoZygote()), solver in (:dense,:gmres,:krylov)
            d=free_energy_gradient(store,g,p,st;ad,schedule=flooding_schedule(g),
                adjoint=:implicit,linear_solver=solver)
            @test d.source.a == 0.0
            @test d == free_energy_gradient(store,g,p,st;ad,schedule=flooding_schedule(g),nsweeps=3)
        end
    end
    ctx=AdjointSolveTestContext([0.0],(;),AutoForwardDiff(),1e-6,identity)
    for rhs in ([1.0], [0.0])
        @test_throws ArgumentError("implicit graph adjoint: I-DT is singular") MyceliumLearning._graph_linear_solve(
            Val(:dense),nothing,rhs,ctx,1e-10,100)
    end
    ctx=AdjointSolveTestContext([0.0],(;),AutoForwardDiff(),1e-6,-)
    @test_throws ArgumentError("implicit graph adjoint produced nonfinite values") MyceliumLearning._graph_linear_solve(
        Val(:dense),nothing,[NaN],ctx,1e-10,100)
    b2=GraphBuilder(); variable!(b2,:x); factor!(b2,:source,AdjointIntroducesState())
    connect!(b2,:source,:x,:x;direction=Emitting(),coupling=ExactCoupling())
    g2=build(b2)
    @test_throws (msg -> occursin("preserve empty factor state",msg)) free_energy_gradient(
        MessageStore(g2),g2,(source=(;),),(source=(;),);schedule=flooding_schedule(g2),adjoint=:implicit)
end

# LP-081 (review of W4, M1 and M2): the matrix-free :gmres solves (I - Dᵀ)λ = r on a nonsymmetric system that needs
# more Arnoldi steps than one restart cycle (30), and :dense solves the same system.
@testset "P14 W4: graph adjoint solvers on a nonsymmetric system across GMRES restarts" begin
    n=50; rng=Random.Xoshiro(81)
    D=Matrix(Diagonal(range(0.05,0.95,length=n)))+triu(0.2randn(rng,n,n)/sqrt(n),1)
    rhs=randn(rng,n); expected=(I-D')\rhs
    @test norm(expected-(I-D)\rhs) > 0.1norm(expected)    # the transposed system differs
    ctx=AdjointSolveTestContext(zeros(n),(;),AutoForwardDiff(),1e-6,x->D*x)
    for solver in (:dense,:gmres)
        λ=MyceliumLearning._graph_linear_solve(Val(solver),nothing,rhs,ctx,1e-10,200)
        @test λ ≈ expected rtol=1e-8
    end
    @test_throws ArgumentError("implicit graph GMRES did not converge: maxiters") MyceliumLearning._graph_linear_solve(
        Val(:gmres),nothing,rhs,ctx,1e-10,30)
end

# Q59: with ForwardDiff or differences one product J'v takes as many evaluations of the message map as all of J, so
# :gmres must not evaluate the map once per iteration. The counts are of calls, not of time.
@testset "Q59: map evaluations of the :gmres adjoint" begin
    n=50; rng=Random.Xoshiro(59)
    D=Matrix(Diagonal(range(0.05,0.95,length=n)))+triu(0.2randn(rng,n,n)/sqrt(n),1)
    rhs=randn(rng,n); expected=(I-D')\rhs; count=Ref(0)
    function evaluations(ad,solver)
        ctx=AdjointSolveTestContext(zeros(n),(;),ad,1e-6,x->(count[]+=1; D*x))
        count[]=0
        λ=MyceliumLearning._graph_linear_solve(Val(solver),nothing,rhs,ctx,ad===nothing ? 2e-7 : 1e-10,200)
        @test λ ≈ expected rtol=(ad===nothing ? 1e-6 : 1e-8)
        return count[]
    end
    @test evaluations(AutoForwardDiff(),:gmres) == evaluations(AutoForwardDiff(),:dense) == cld(n,12)
    @test evaluations(nothing,:gmres) == evaluations(nothing,:dense) == 2n+1
    # Zygote stays matrix-free: one evaluation per product, so more of them than iterations (more than one cycle of 30 here).
    products=evaluations(AutoZygote(),:gmres)
    @test 30 < products <= 200
end

# A unary factor that counts the messages computed from it, for the same count through `free_energy_gradient`.
struct AdjointCounted <: AbstractLenticulumFactor
    calls::Base.RefValue{Int}
end
LenticulumCore.channels(::AdjointCounted) = channels(AdjointUnary())
LenticulumCore.supported_polarities(::AdjointCounted) = supported_polarities(AdjointUnary())
LenticulumCore.supports_polarity(::AdjointCounted,p::Polarity) = p in supported_polarities(AdjointUnary())
LenticulumCore.islearnable(::AdjointCounted) = true
Mycelium.uses_cavity(::AdjointCounted) = true
function Mycelium.factor_message(f::AdjointCounted,target::Symbol,pol,inputs,prior,ps,st)
    f.calls[]+=1
    return Mycelium.factor_message(AdjointUnary(),target,pol,inputs,prior,ps,st)
end
Mycelium.local_free_energy(::AdjointCounted,beliefs,ps,st) = Mycelium.local_free_energy(AdjointUnary(),beliefs,ps,st)

function adjoint_chain(n,calls,rng)
    b=GraphBuilder(); ps=Pair{Symbol,Any}[]
    for i in 1:n
        variable!(b,Symbol(:x,i))
        factor!(b,Symbol(:u,i),i==1 ? AdjointCounted(calls) : AdjointUnary())
        connect!(b,Symbol(:u,i),:x,Symbol(:x,i);coupling=ExactCoupling())
        push!(ps,Symbol(:u,i)=>(q=0.3+rand(rng),h=randn(rng)))
    end
    for i in 1:n-1
        factor!(b,Symbol(:p,i),AdjointPair())
        connect!(b,Symbol(:p,i),:x,Symbol(:x,i);coupling=ExactCoupling())
        connect!(b,Symbol(:p,i),:y,Symbol(:x,i+1);coupling=ExactCoupling())
        push!(ps,Symbol(:p,i)=>(k=1+2rand(rng),))
    end
    p=(;ps...)
    return build(b),p,map(_->(;),p)
end

@testset "Q59: :gmres on chains, against :dense, differences and the joint Gaussian" begin
    rng=Random.Xoshiro(590); calls=Ref(0)
    for n in (5,18)      # the longest path of the messages of the second one exceeds a GMRES cycle of 30
        g,p,st=adjoint_chain(n,calls,rng); sched=tree_schedule(g)
        function closed(q)
            Q=diagm([q[Symbol(:u,i)].q for i in 1:n]); h=[q[Symbol(:u,i)].h for i in 1:n]
            for i in 1:n-1
                k=q[Symbol(:p,i)].k
                Q+=k*[(a==b)-(a!=b) for a in 1:n, b in 1:n].*[a in (i,i+1) && b in (i,i+1) for a in 1:n, b in 1:n]
            end
            return (logdet(Q)-n*log(2π)-dot(h,Q\h))/2
        end
        function gradient(ad,solver)
            calls[]=0
            d=free_energy_gradient(MessageStore(g),g,p,st;ad,schedule=sched,adjoint=:implicit,
                linear_solver=solver,tol=1e-12,linear_tol=ad===nothing ? 2e-7 : 1e-10)
            return adjoint_flat(d),calls[]
        end
        dense,ndense=gradient(AutoForwardDiff(),:dense)
        gmres,ngmres=gradient(AutoForwardDiff(),:gmres)
        @test ngmres == ndense
        @test gmres ≈ dense rtol=1e-9
        @test gmres ≈ adjoint_flat(parameter_gradient(closed,p;ad=AutoForwardDiff())) rtol=1e-8
        differences=parameter_gradient(p) do q
            _,_,_,s=infer!(g,sched,q,st;tol=1e-13,maxsweeps=100)
            first(scalar_free_energy(s,g,q,st))
        end
        @test gmres ≈ adjoint_flat(differences) rtol=1e-6
        n == 5 || continue      # the other backends compile for long on a new structure
        @test first(gradient(AutoZygote(),:gmres)) ≈ dense rtol=1e-8
        @test first(gradient(nothing,:gmres)) ≈ dense rtol=1e-6
    end
end

# Review of Q59 (L-016-290, 1): the right-hand side of Float32 messages is Float64. A Jacobian differenced in Float32, where
# ε = 1e-6 is about 8 rounding units, had a residual of 1e-2 and the gradient was refused.
@testset "Q59: Float32 messages with an assembled Jacobian" begin
    for loopy in (false,true)
        g,p,st=adjoint_gaussian_graph(;loopy)
        p32=map(f->map(Float32,f),p); p64=map(f->map(Float64,f),p32)
        sched=loopy ? flooding_schedule(g) : tree_schedule(g)
        gradient(q;kw...)=adjoint_flat(free_energy_gradient(MessageStore(g),g,q,st;schedule=sched,adjoint=:implicit,kw...))
        reference=gradient(p64;ad=AutoForwardDiff(),tol=1e-12)
        for ad in (nothing,AutoForwardDiff(),AutoZygote()), linear_solver in (:dense,:gmres), linear_tol in (1e-8,1e-4)
            ad isa AutoZygote && linear_tol < eps(Float32) && continue      # its right-hand side and system stay Float32
            @test gradient(p32;ad,linear_solver,linear_tol,tol=1e-5) ≈ reference rtol=(loopy ? 2e-5 : 1e-6)
        end
    end
end

# A pair whose y is clamped by a data factor; the clamped edges are cut. Their rows of the message map are constant, and
# the graph is not a mixed one, so the linear solver is reached (a mixed graph gets the envelope gradient instead).
struct AdjointClampedPair <: AbstractLenticulumFactor end
LenticulumCore.channels(::AdjointClampedPair) = channels(AdjointPair())
LenticulumCore.supported_polarities(::AdjointClampedPair) = supported_polarities(AdjointPair())
LenticulumCore.supports_polarity(::AdjointClampedPair,p::Polarity) = p in supported_polarities(AdjointPair())
LenticulumCore.islearnable(::AdjointClampedPair) = true
Mycelium.uses_cavity(::AdjointClampedPair) = true
function Mycelium.factor_message(::AdjointClampedPair,target::Symbol,pol,inputs,prior,ps,st)
    target === :y && return Mycelium.factor_message(AdjointPair(),target,pol,inputs,prior,ps,st)
    return GaussianBelief([ps.k*only(inputs.y.value)],fill(ps.k,1,1)),st
end
function Mycelium.local_free_energy(::AdjointClampedPair,beliefs,ps,st)
    q,h=adjoint_qh(beliefs.x); y=only(beliefs.y.value)
    C=inv(ps.k+q); m=C*(ps.k*y+h)
    return ps.k*((m-y)^2+C)/2-log(2π*exp(1)*C)/2,st
end

@testset "Q59: assembled Jacobian with a clamped variable and cut edges" begin
    y=0.8; b=GraphBuilder(); foreach(v->variable!(b,v),(:x,:z,:y))
    factor!(b,:u,AdjointUnary()); connect!(b,:u,:x,:x;coupling=ExactCoupling())
    factor!(b,:w,AdjointUnary()); connect!(b,:w,:x,:z;coupling=ExactCoupling())
    factor!(b,:a,AdjointPair())
    connect!(b,:a,:x,:x;coupling=ExactCoupling()); connect!(b,:a,:y,:z;coupling=ExactCoupling())
    factor!(b,:c,AdjointClampedPair())
    connect!(b,:c,:x,:z;coupling=ExactCoupling()); connect!(b,:c,:y,:y;coupling=ExactCoupling(),detach=true)
    factor!(b,:d,DataFactor(:v,[y])); connect!(b,:d,:v,:y;direction=Emitting(),coupling=DiagonalCoupling())
    g=build(b); sched=tree_schedule(g)
    p=(u=(q=0.7,h=0.4),w=(q=0.6,h=-0.3),a=(k=2.0,),c=(k=1.3,),d=(;)); st=map(_->(;),p)
    @test any(e->e.detach,g.edges) && !MyceliumLearning._mixed_cuts(g)
    function closed(q)
        Q=[q.u.q+q.a.k -q.a.k; -q.a.k q.w.q+q.a.k+q.c.k]; h=[q.u.h,q.w.h+q.c.k*y]
        return (logdet(Q)-2log(2π)-dot(h,Q\h)+q.c.k*y^2)/2
    end
    _,_,_,s=infer!(g,sched,p,st)
    @test first(scalar_free_energy(s,g,p,st)) ≈ closed(p) atol=1e-10
    reference=adjoint_flat(parameter_gradient(closed,p;ad=AutoForwardDiff()))
    for ad in (nothing,AutoForwardDiff(),AutoZygote()), linear_solver in (:dense,:gmres)
        d=free_energy_gradient(MessageStore(g),g,p,st;ad,schedule=sched,adjoint=:implicit,linear_solver,
            tol=1e-12,linear_tol=ad===nothing ? 2e-7 : 1e-10)
        @test adjoint_flat(d) ≈ reference rtol=(ad===nothing ? 1e-6 : 1e-8)
    end
end

# Correlated two-dimensional messages exercise full precision coordinates,
# including symmetric off-diagonal directions (the scalar fixture cannot).
struct AdjointDenseUnary <: AbstractLenticulumFactor end
LenticulumCore.channels(::AdjointDenseUnary) = channels(AdjointUnary())
LenticulumCore.supported_polarities(::AdjointDenseUnary) = supported_polarities(AdjointUnary())
LenticulumCore.supports_polarity(::AdjointDenseUnary,p::Polarity) = p in supported_polarities(AdjointUnary())
LenticulumCore.islearnable(::AdjointDenseUnary) = true
Mycelium.uses_cavity(::AdjointDenseUnary) = true
adjoint_symmetric(Q) = (Q + Q') / 2
Mycelium.factor_message(::AdjointDenseUnary,t::Symbol,pol,inputs,prior,p,st) =
    (GaussianBelief(p.h,adjoint_symmetric(p.Q)),st)
function Mycelium.local_free_energy(::AdjointDenseUnary,bs,p,st)
    Q = adjoint_symmetric(p.Q)
    cavity = bs.x
    Λ = Q + cavity.Λ
    C = inv(Λ); m = C * (p.h + cavity.η)
    H = (2*(1+log(2π))-logdet(Λ))/2
    return (dot(m,Q*m)+tr(Q*C))/2-dot(p.h,m)-H,st
end

@testset "LP-002 C correlated dense Gaussian message coordinates" begin
    b=GraphBuilder(); variable!(b,:x)
    for f in (:a,:b)
        factor!(b,f,AdjointDenseUnary())
        connect!(b,f,:x,:x;coupling=ExactCoupling())
    end
    g=build(b)
    p=(a=(Q=[1.2 0.3;0.3 0.8],h=[0.4,-0.2]),
       b=(Q=[0.7 -0.1;-0.1 1.1],h=[-0.1,0.3]))
    st=(a=(;),b=(;)); sched=tree_schedule(g)
    function closed(q)
        Q=adjoint_symmetric(q.a.Q+q.b.Q); h=q.a.h+q.b.h
        (logdet(Q)-2log(2π)-dot(h,Q\h))/2
    end
    _,_,_,store=infer!(g,sched,p,st)
    @test first(scalar_free_energy(store,g,p,st)) ≈ closed(p) atol=1e-12
    reference=parameter_gradient(closed,p;ad=AutoForwardDiff())
    for ad in (nothing,AutoForwardDiff(),AutoZygote()), solver in (:dense,:gmres,:krylov)
        d=free_energy_gradient(store,g,p,st;ad,schedule=sched,adjoint=:implicit,
            linear_solver=solver,linear_tol=ad===nothing ? 2e-7 : 1e-10)
        u=free_energy_gradient(store,g,p,st;ad,schedule=sched,nsweeps=2)
        @test adjoint_flat(d) ≈ adjoint_flat(reference) atol=2e-8 rtol=2e-8
        @test adjoint_flat(d) ≈ adjoint_flat(u) atol=2e-8 rtol=2e-8
    end
end
