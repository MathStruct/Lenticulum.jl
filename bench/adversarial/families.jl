# Optional repository adapters, loaded only on request under --project=bench.
using Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, VariationalDiffusion
import ImplicitSolvers as IS
import LuxCore
using Random, LinearAlgebra

function gaussian_bp(id,d,rng)
    id == :RQ006 || return nothing
    b = GraphBuilder()
    params = Dict{Symbol,Any}()
    for i in 1:3
        v, u = Symbol(:x,i), Symbol(:u,i)
        variable!(b,v,1)
        precision = sum(d.precision[i,:])
        factor!(b,u,GaussianPrior(:x,[d.field[i]/precision],fill(inv(precision),1,1)))
        connect!(b,u,:x,v)
        params[u] = (;)
    end
    for (i,j) in ((1,2),(2,3),(3,1))
        f = Symbol(:s,i)
        Q = fill(-1/d.precision[i,j],1,1)
        factor!(b,f,LinearConstraintFactor((a=1,b=1),1; noise=Q))
        connect!(b,f,:a,Symbol(:x,i))
        connect!(b,f,:b,Symbol(:x,j))
        params[f] = (A=(a=ones(1,1),b=-ones(1,1)),c=[0.])
    end
    g = build(b)
    ps = NamedTuple(params)
    st = NamedTuple(k=>(;) for k in keys(ps))
    marg, rep, _, _ = infer!(g,flooding_schedule(g),ps,st; maxsweeps=100,tol=1e-12)
    rep.converged || error("triangle BP did not converge")
    [belief_mean(marg[:x1])[1],belief_cov(marg[:x1])[1,1]]
end

function switching(id,d,rng; varying=false)
    id == :RQ008 || return nothing
    function energy(x)
        b = GraphBuilder()
        variable!(b,:z,1)
        variable!(b,:k,2)
        factor!(b,:data,DataFactor(:z,[x]))
        connect!(b,:data,:z,:z; direction=Emitting())
        f = varying ? RegimeFactor((z=1,),2,1; noise=[ones(1,1),ones(1,1)]) :
                      SwitchingConstraintFactor((z=1,),2,1; noise=ones(1,1))
        factor!(b,:sw,f)
        connect!(b,:sw,:z,:z)
        connect!(b,:sw,:k,:k)
        g = build(b)
        A = varying ? ones(1,1,2) : ones(1,1)
        ps = (data=(;),sw=(A=(z=A,),b=[-d.offset d.offset],logw=zeros(2)))
        _, _, _, store = infer!(g,tree_schedule(g),ps,(;))
        first(scalar_free_energy(store,g,ps,(;)))
    end
    [energy(d.points[2])-energy(d.points[1])]
end

function regime(id,d,rng)
    id == :RQ008 && return switching(id,d,rng; varying=true)
    id == :RQ009 || return nothing
    # RegimeFactor uses normalised Gaussians. Equal peak heights require weights ∝ width.
    f = RegimeFactor((z=1,),2,1; noise=[fill(s^2,1,1) for s in d.widths])
    ps = (A=(z=ones(1,1,2),), b=zeros(1,2), logw=log.(d.widths))
    clamp, _ = factor_message(f,:k,nothing,(z=DiracBelief([0.]),),nothing,ps,(;))
    mix, _ = factor_message(f,:z,nothing,(k=CategoricalBelief([.5,.5]),),nothing,ps,(;))
    [mixture_weights(mix)[2],probabilities(clamp)[2],
     (belief_cov(c)[1,1] for c in mix.components)...]
end

function diffusion(id,d,rng)
    if id == :RQ008
        mix = GaussianMixtureEps(VPSDE(),[-d.offset d.offset]; s=1.)
        params, _ = LuxCore.setup(rng,mix)
        logp(x) = mixture_logdensity(mix,[x],0.,params)
        return [logp(d.points[1])-logp(d.points[2])]
    end
    id == :ring || return nothing
    θ = 2π .* (0:d.n-1) ./ d.n
    centers = permutedims(hcat(cos.(θ),sin.(θ)))
    sched = VPSDE()
    p = NoisePredictor(GaussianMixtureEps(sched,centers; s=d.width),sched)
    ps, st = LuxCore.setup(rng,p)
    nodes = field_nodes(rng,2; samples=8)
    m = ImplicitDiffusion(p,nodes; λ=density_lambda(sched,nodes))
    mix, _ = implicit_mixture(m,[d.x,0.],[Inf,0.],ps,st; rng)
    sort([belief_mean(c)[1] for c in mix.components])
end

function solver(id,d,rng)
    if id == :T1
        roots = map(d.starts) do y
            z, _ = IS.solve_root(u->4 .* u .* (u.^2 .- 1),[y],IS.Picard(damping=.1))
            round(only(z),digits=8)
        end
        return sort(unique(roots))
    elseif id == :T11
        x, _ = IS.solve_root(z->z.-d.map.(z),[d.start],IS.Picard(damping=.5); maxiters=d.steps)
        return x
    elseif id == :T8
        return [first(first(IS.solve_root(z->(a+b).*z.-b,[0.],IS.Broyden()))) for (a,b) in d.weights]
    end
    nothing
end

# Evidence IDs are tracked by the adapter. combine itself multiplies messages.
function categorical(id,d,rng)
    if id == :duplicate
        evidence = CategoricalBelief([d.accuracy,1-d.accuracy])
        return map(d.ids) do ids
            belief = foldl((b,_)->combine(b,evidence),unique(ids); init=CategoricalBelief([.5,.5]))
            first(probabilities(belief))
        end
    elseif id == :impossible
        a, b = [CategoricalBelief([1-x,x] .* 1.) for x in d.clamps]
        try
            combine(a,b)
        catch e
            e isa ArgumentError && occursin("disjoint",e.msg) || rethrow()
            return [0.]
        end
        error("disjoint supports accepted")
    elseif id == :T10
        local_belief = CategoricalBelief(d.prior)
        likelihood = CategoricalBelief(probabilities(local_belief) ./ d.prior)
        return [first(probabilities(combine(local_belief,likelihood)))]
    end
    nothing
end

# For binary sources the alphabet is (0,1) or (a,b). Condition the second
# endpoint on the first with the actual factor message implementation.
function transition(table, state)
    f = TableFactor((x=2,y=2),log.(table))
    q, _ = factor_message(f,:y,nothing,(x=DiracBelief([state]),),nothing,(;),(;))
    probabilities(q)
end

function endpoints(strings, alphabet)
    [count(s->first(s)==x && last(s)==y,strings) for x in alphabet, y in alphabet]
end

function table_model(id,d,rng)
    if id == :bridge
        # F18: EM estimates only the private-state coupling. Send the likelihood
        # from a single observed symbol through that table in either direction.
        A, B = d.A, d.B
        C = fill(1/6,2,3)
        for _ in 1:500
            C .*= A * (d.counts ./ (A' * C * B)) * B'
            C ./= sum(C)
        end
        f = TableFactor((x=2,y=3),log.(C))
        y, _ = factor_message(f,:y,nothing,(x=CategoricalBelief(A[:,1]),),nothing,(;),(;))
        x, _ = factor_message(f,:x,nothing,(y=CategoricalBelief(B[:,1]),),nothing,(;),(;))
        return [B' * probabilities(y); A' * probabilities(x)]
    elseif id == :labels
        table = [count(==((i,j)),d.pairs) for i in 0:1, j in 0:1]
        return [transition(table,1)[2]]
    elseif id == :copy
        state = first(d.prefix)=='a' ? 1 : 2
        return [transition(endpoints(src,"ab"),state)[1] for src in d.sources]
    elseif id in (:T9,:correlation)
        sources = id == :T9 ? [d.strings] : d.pairs
        alphabet = id == :T9 ? "ab" : "01"
        return map(sources) do src
            table = endpoints(src,alphabet)
            sum(sum(table[i,:])*transition(table,i)[i] for i in 1:2)/sum(table)
        end
    elseif id == :deletion
        # Rebuild after edits as the baseline for incremental implementations.
        table = ones(2,2)
        return map(d.edits) do edit
            edit == :insert && (table = Matrix{Float64}(I,2,2))
            edit == :remove && (table = ones(2,2))
            transition(table,d.first+1)[2]
        end
    end
    nothing
end

# The solver and the adjoint of VariationalDiffusion on the exact circle energy. The Hessians, residuals and
# solutions come from the library, only the energy and its derivatives are written down (circle.jl). F28 fits
# learners and is measured in bench/symmetry_learner.jl. A unit-precision sensor on the first coordinate and a
# quadratic perturbation are both soft anchors of the query.
include("circle.jl")
function circle(id,d,rng)
    m = Circle.exact()
    free(b) = [0.,0.,Inf]
    solve(h,b; z₀=[0.,0.,b], ρ=free(b)) = first(implicit_infer(m,z₀,ρ,(;),(;); z_init=[h;b]))
    H(h,b) = prior_jacobian(m,[h;b],(;),(;); coords=1:2)
    gradient(h,b) = first(prior_field(m,[h;b],(;),(;)))[1:2]
    unit(t) = [cos(t),sin(t)]
    if id == :F27
        ratios = [begin
            h = [r*(1+o),0.]
            # Distance to the orbit of the answer. The answer itself may lie at another angle.
            abs(norm(h)-norm(solve(h,r^2).z[1:2])) / (2norm(gradient(h,r^2))/(2r^2))
        end for r in d.radii for o in d.offsets]
        # The circle's centre through the solver. The flat saddle through the solver's own stability test.
        flat = VariationalDiffusion._stable(Matrix(Diagonal([0.,2.,-2.])))
        false_minima = solve(zeros(2),1.).stable + flat
        residual(x) = norm(gradient([x,0.],0.))
        return [length(ratios),maximum(ratios),count(>(1+1e-8),ratios),false_minima,log2(residual(.5)/residual(.25))]
    elseif id == :F29
        certified = violations = collapsed = zero_gap = 0
        worst = radius_error = 0.
        for b in d.b
            r = sqrt(max(b,0.))
            a = sqrt(d.shift)
            observed = norm(solve([max(r,.3),0.],b; ρ=[a,a,Inf]).z[1:2])
            radius_error = max(radius_error,abs(observed-sqrt(max(b-d.shift,0.))))
            collapsed += r > 0 && observed < 1e-10
            zero_gap += norm(H([r,0.],b)) == 0
            w = r*d.tube
            mu = H([r-w,0.],b)[1,1]
            delta = d.shift*(r+w)
            if r > 0 && mu > 0 && delta < mu*w && d.shift <= mu/2
                certified += 1
                worst = max(worst,abs(observed-r))
                violations += abs(observed-r) > delta/mu + 1e-8
            end
        end
        return [certified,violations,worst,collapsed,zero_gap,radius_error]
    elseif id == :L28
        counts, nullities = Int[], Int[]
        lost = stale = hidden = 0
        starts = [[1.3unit(t);d.b] for t in 2π*(0:15)/16 .+ .05]
        sensor = Diagonal([1.,0.])
        nullity(A) = 2-rank(A; atol=1e-6)
        for c in d.sensors
            roots, _ = implicit_roots(m,[c,0.,d.b],[1.,0.,Inf],(;),(;); starts)
            # A stable compromise between sensor and circle is no intersection.
            points = [s.z[1:2] for s in roots if norm([s.z[1]-c,norm(s.z[1:2])-sqrt(d.b)]) < 1e-6]
            push!(counts,length(points))
            lost = max(lost,length(points)-Int(c==sqrt(d.b)))
            for h in points
                A = H(h,d.b)+sensor
                tangent = [-h[2],h[1]]/norm(h)
                push!(nullities,nullity(A))
                broken = norm(A*tangent) > 1e-10
                stale += broken
                hidden += !broken && abs(-h[2]-c) > 1e-10
            end
        end
        c = d.sensors[1]
        restored = nullity(H(solve([c,sqrt(d.b-c^2)],d.b).z[1:2],d.b))
        return [first(counts),counts[end-1],last(counts),lost,first(nullities),last(nullities),stale,hidden,restored]
    elseif id == :L29
        worst = zeros(8)
        for b in d.b, angle in d.angles
            n = unit(angle)
            t = [-n[2],n[1]]
            s = solve(1.1sqrt(b)*n,b)
            h = s.z[1:2]
            A, rhs = H(h,b), 2h
            zbar = [rhs;0.]
            pull(method) = implicit_pullback(m,s,[h;b],free(b),zbar,(;),(;); linsolve=KrylovSolve(; method)).z₀[3]
            w = ([A t; t' 0.] \ [rhs;0.])[1:2]
            a = sqrt(d.damping)
            anchored = solve(h,b; z₀=[h;b], ρ=[a,a,Inf])
            damped = implicit_pullback(m,anchored,[h;b],[a,a,Inf],zbar,(;),(;)).z₀[3]
            lift(x,speed) = solve(1.1sqrt(x)*unit(angle+speed*(x-b)),x).z[1:2]
            fd(f,speed) = (f(lift(b+d.step,speed))-f(lift(b-d.step,speed)))/(2d.step)
            square(x) = dot(x,x)
            trial = w + .01n + .3t
            residual = A*trial-rhs
            bound = norm(h)*norm(residual-t*dot(t,residual))/(2b)
            # MINRES in the slot of the normal solve, GMRES in that of the pseudoinverse
            worst = max.(worst,[abs(dot(h,w)-1),abs(pull(:minres)-1),abs(pull(:gmres)-1),
                                abs(fd(square,0.)-1),abs(fd(square,d.speed)-1),abs(damped-1),
                                abs(fd(first,d.speed)-fd(first,0.)),max(0.,abs(dot(h,trial-w))-bound)])
        end
        return worst
    elseif id == :L30
        radius(b) = norm(solve([max(sqrt(max(b,0.)),.3),0.],b).z[1:2])
        gap(b) = b > 0 ? H([radius(b),0.],b)[1,1] : eigmin(Symmetric(H([radius(b),0.],b)))
        value(b,k) = radius(b)^(2k)
        slopes(s,k) = ((value(0.,k)-value(-s,k))/s,(value(s,k)-value(0.,k))/s)
        smooth(k) = (j = [abs(-(slopes(s,k)...)) for s in d.steps]; last(j) < first(j)/2)
        s = last(d.steps)
        return [slopes(s,1)...,slopes(s,2)...,gap(s),gap(-s),gap(0.),Int(smooth(1)),Int(smooth(2))]
    end
    nothing
end

const families = Dict("circle"=>circle, "table"=>table_model, "categorical"=>categorical, "bp"=>gaussian_bp, "switching"=>switching, "regime"=>regime,
                      "diffusion"=>diffusion, "solver"=>solver)
