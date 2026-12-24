# Small numerical or enumerated references. These never read the scoring targets.
function triangle_gain(J)
    S = inv(J)
    path = copy(S)
    path[1,3] = path[3,1] = S[1,2]*S[2,3]/S[2,2]
    gain = (logdet(path)-logdet(S))/2
    m = zeros(3,3)
    for _ in 1:50
        prev = copy(m)
        for i in 1:3, j in 1:3
            i == j && continue
            m[i,j] = -J[i,j]^2/(J[i,i]+prev[6-i-j,i])
        end
    end
    p = diag(J) + vec(sum(m,dims=1))
    # Pair entropies minus node entropies, omitting universal constants.
    entropy = sum(log,p)/2
    energy = sum(diag(J)./p)/2
    for (i,j) in ((1,2),(2,3),(3,1))
        C = inv([p[i]-m[j,i] J[i,j]; J[i,j] p[j]-m[i,j]])
        entropy += logdet(C)/2
        energy += J[i,j]*C[1,2]
    end
    bias = entropy-energy+1.5+logdet(J)/2
    [gain,gain-bias]
end

difference(f,x; h=1e-5) = (f(x+h)-f(x-h))/(2h)
function descent(starts)
    map(starts) do y
        for _ in 1:100
            y -= .1*4y*(y^2-1)
        end
        y
    end
end

function radius(s)
    c = cos.(2π .* (0:1023) ./ 1024)
    r = 1.
    for _ in 1:20
        w = exp.(r .* (c .- 1) ./ s^2)
        r = dot(w,c)/sum(w)
    end
    r
end

function reference(id, d, rng)
    Base.@nospecialize d
    if id == :RQ001
        U(x,y) = (x*x+y*y-1)^2/2
        curv = map(d.x) do x
            y = sqrt(max(0.,1-x*x))
            difference(t->2t*(x*x+t*t-1),y)
        end
        return [curv; U(last(d.x),0)]
    elseif id == :RQ002
        h = d.h
        w = cis(2π/3)
        f(x) = cis(2π*x/(3h))
        H(x) = x*f(x)/(h*(w+2w^2))
        shifts(g,x) = real(sum(g(x+k*h) for k in 0:2))
        return [maximum(x->abs(shifts(f,x)),d.grid),
                maximum(x->abs(shifts(H,x)-real(f(x))),d.grid)]
    elseif id == :RQ003
        return [difference(t->sum(e->loss(t+e),d.noise)/length(d.noise),d.theta)
                for loss in (x->x^2/2,x->1.)]
    elseif id == :RQ004
        return triangle_gain(d.J)
    elseif id == :RQ005
        return [sum(d.cov \ ones(2))]
    elseif id == :RQ006
        return [(d.precision \ d.field)[1],inv(d.precision)[1,1]]
    elseif id == :RQ007
        return [maximum(sum,ls) for ls in (d.losses,d.other)]
    elseif id == :RQ008
        energy(x) = -log(sum(exp(-.5*(x-a)^2) for a in (-d.offset,d.offset)))
        return [energy(d.points[2])-energy(d.points[1])]
    elseif id == :switches
        return map([false,true]) do clamped
            mass = [exp(clamped ? -(a*a+b*b)/2 : -(a-b)^2/4) for a in d.signs,b in d.signs]
            tr(mass)/sum(mass)
        end
    elseif id == :RQ009
        grid = -30.:.02:30.
        weights = [exp.(-.5 .* (grid ./ s).^2) for s in d.widths]
        masses = sum.(weights)
        peaks = maximum.(weights)
        return [masses[2]/sum(masses),peaks[2]/sum(peaks),
                (dot(grid.^2,w)/sum(w) for w in weights)...]
    elseif id == :T1
        return sort(unique(round.(descent(d.starts), digits=12)))
    elseif id == :T2
        return radius.(d.widths)
    elseif id == :T3
        roots = [x < 0 ? Float64[] : unique(sqrt(x) .* [-1.,1.] .+ 0.) for x in d.x]
        return [length.(roots); 2first(roots[2])]
    elseif id == :T4
        return [abs(d.x)<=1,0.,abs(d.x)-1]
    elseif id == :T5
        return [minimum(d.train_angles)<=d.query<=maximum(d.train_angles)]
    elseif id == :T6
        corners = [[0.,0.],[1.,0.],[1.,1.],[0.,1.],[0.,0.]]
        return [sum(dot(collect(d.field(a...)),b-a) for (a,b) in zip(corners,corners[2:end]))]
    elseif id == :T7
        root(b,sign) = (1-b+sign*sqrt((b-1)^2+4b))/2
        return [difference(b->root(b,s),d.b) for s in (1,-1)]
    elseif id == :T8
        return [last(w)/sum(w) for w in d.weights]
    elseif id == :T9
        return [count(s->first(s)==last(s),d.strings)/length(d.strings)]
    elseif id == :T10
        w = d.prior.^2 ./ d.prior
        return [first(w)/sum(w)]
    elseif id == :T11
        x = d.start
        for _ in 1:d.steps
            x = (x+d.map(x))/2
        end
        return [x]
    elseif id == :labels
        return [only(y for (x,y) in d.pairs if x==0)]
    elseif id == :correlation
        return [count(s->first(s)==last(s),pair)/length(pair) for pair in d.pairs]
    elseif id == :duplicate
        return [1/(1+((1-d.accuracy)/d.accuracy)^length(unique(ids))) for ids in d.ids]
    elseif id == :deletion
        linked = false
        return map(d.edits) do edit
            edit == :insert && (linked = true)
            edit == :remove && (linked = false)
            allowed = [x for x in 0:1 if !linked || x==d.first]
            sum(allowed)/length(allowed)
        end
    elseif id == :impossible
        return [count(x->all(==(x),d.clamps),0:1)/2]
    elseif id == :copy
        return [only(last(s)=='a' for s in src if startswith(s,d.prefix)) for src in d.sources]
    elseif id == :bridge
        a, b = d.counts[1,:], d.counts[:,1]
        return [a ./ sum(a); b ./ sum(b)]
    elseif id == :ring
        return sort([sin(t) for t in (acos(d.x),-acos(d.x))])
    end
    symmetry_measurement(id,d,rng)
end

# Deliberately lossy models. A useful benchmark must detect each of these.
function controls(id,d,rng)
    if id == :RQ003
        return [0.,0.]  # freeze the downstream distribution
    elseif id == :RQ005
        return [sum(inv,diag(d.cov))]
    elseif id == :RQ008
        hard(x) = min((x-d.offset)^2,(x+d.offset)^2)/2
        return [hard(d.points[2])-hard(d.points[1])]
    elseif id == :T1
        return [first(descent(filter(>(0), d.starts)))]
    elseif id == :T9
        return [sum(count(s->first(s)==a,d.strings)*count(s->last(s)==a,d.strings)
                    for a in unique(first.(d.strings)))/length(d.strings)^2]
    elseif id == :T10
        return [first(d.prior)^2/sum(abs2,d.prior)]
    elseif id == :T11
        return [foldl((x,_)->d.map(x),1:d.steps; init=d.start)]
    elseif id == :correlation
        return fill(.5,length(d.pairs))
    end
    symmetry_measurement(id,d,rng; naive=true)
end
