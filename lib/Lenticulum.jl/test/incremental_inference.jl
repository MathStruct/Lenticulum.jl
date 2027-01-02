# I10: incremental inference on random linear-Gaussian trees under random sequences of edits.
#
# The model is kept beside the edited graph as plain data. After every edit three things are checked
# against it: the marginals against the dense joint solve; every message against a fresh tree sweep
# on the edited graph, bit for bit; and the number of messages touched against a count by search
# (the messages with an edited node behind them), which knows nothing of the library's bookkeeping.
module I10Incremental

using Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random, Test
import LuxCore

spd(rng, T, n) = (M = randn(rng, n, n); Matrix{T}(Symmetric(M * M' + 0.3I)))
mat(rng, T, m, n) = T.(0.7 .* randn(rng, m, n))
vec_(rng, T, n) = T.(randn(rng, n))

# The model as plain data, keyed by the names in the graph.
struct Model{T}
    dim::Dict{Symbol,Int}
    link::Dict{Symbol,Any}      # child = A parent + b + N(0, Q)
    obs::Dict{Symbol,Any}       # y = H x + c + N(0, R)
    prior::Dict{Symbol,Any}     # x ~ N(μ, P)
    pin::Dict{Symbol,Any}
    next::Base.RefValue{Int}
end
Model{T}() where {T} = Model{T}(Dict{Symbol,Int}(), Dict{Symbol,Any}(), Dict{Symbol,Any}(), Dict{Symbol,Any}(), Dict{Symbol,Any}(), Ref(0))
fresh!(m, c) = Symbol(c, m.next[] += 1)
yname(h) = Symbol(:y_, h); dname(h) = Symbol(:d_, h)

# Each adds to the builder and to the model, and returns the parameters of the new factor.
function add_variable!(b, m, rng)
    v = fresh!(m, :x); m.dim[v] = rand(rng, 1:3); variable!(b, v, m.dim[v])
    return v
end
link_factor(m, l) = GaussianFactor(m.dim[l.a] => m.dim[l.b]; noise = l.Q, channels = (:a, :b))
function add_link!(b, m::Model{T}, rng, a, c) where {T}
    f = fresh!(m, :f)
    l = m.link[f] = (; a, b = c, A = mat(rng, T, m.dim[c], m.dim[a]), c = vec_(rng, T, m.dim[c]), Q = spd(rng, T, m.dim[c]))
    factor!(b, f, link_factor(m, l)); connect!(b, f, :a, a); connect!(b, f, :b, c)
    return f => (A = l.A, b = l.c)
end
function add_obs!(b, m::Model{T}, rng, x) where {T}
    h = fresh!(m, :h); n = rand(rng, 1:m.dim[x])
    o = m.obs[h] = (; x, H = mat(rng, T, n, m.dim[x]), c = vec_(rng, T, n), R = spd(rng, T, n), y = vec_(rng, T, n))
    variable!(b, yname(h), n)
    factor!(b, h, GaussianFactor(m.dim[x] => n; noise = o.R, channels = (:a, :b)))
    connect!(b, h, :a, x); connect!(b, h, :b, yname(h))
    factor!(b, dname(h), DataFactor(:v, o.y)); connect!(b, dname(h), :v, yname(h); direction = Emitting())
    return h => (A = o.H, b = o.c)
end
function add_prior!(b, m::Model{T}, rng, x) where {T}
    p = fresh!(m, :p); q = m.prior[p] = (; x, μ = vec_(rng, T, m.dim[x]), P = spd(rng, T, m.dim[x]))
    factor!(b, p, GaussianPrior(:x, q.μ, q.P)); connect!(b, p, :x, x)
    return p => NamedTuple()
end

params(m) = Dict{Symbol,Any}(vcat([f => (A = l.A, b = l.c) for (f, l) in m.link], [h => (A = o.H, b = o.c) for (h, o) in m.obs]))

function random_model(::Type{T}, rng, n; chain = false) where {T}
    m, b = Model{T}(), GraphBuilder()
    xs = [add_variable!(b, m, rng)]
    add_prior!(b, m, rng, xs[1])
    for i in 2:n
        push!(xs, add_variable!(b, m, rng))
        add_link!(b, m, rng, chain ? xs[i-1] : rand(rng, xs[1:i-1]), xs[i])
    end
    for x in xs
        rand(rng) < 0.5 && add_obs!(b, m, rng, x)
    end
    return m, build(b)
end

# The joint over all x given data and pins, densely in Float64: means and covariances by name.
function dense(m::Model)
    names = sort!(collect(keys(m.dim))); off = Dict{Symbol,UnitRange{Int}}(); N = 0
    for v in names; off[v] = (N+1):(N+m.dim[v]); N += m.dim[v]; end
    Λ, η = zeros(N, N), zeros(N)
    function add!(G, Q, r)                       # G x ~ N(r, Q)
        W = inv(Symmetric(Float64.(Q))); Λ .+= G' * W * G; η .+= G' * W * r
    end
    for l in values(m.link)
        G = zeros(m.dim[l.b], N); G[:, off[l.b]] = I(m.dim[l.b]); G[:, off[l.a]] = -Float64.(l.A); add!(G, l.Q, Float64.(l.c))
    end
    for o in values(m.obs)
        G = zeros(length(o.y), N); G[:, off[o.x]] = o.H; add!(G, o.R, Float64.(o.y) - Float64.(o.c))
    end
    for q in values(m.prior)
        G = zeros(m.dim[q.x], N); G[:, off[q.x]] = I(m.dim[q.x]); add!(G, q.P, Float64.(q.μ))
    end
    μ = zeros(N); Σ = zeros(N, N)
    fixed = reduce(vcat, [collect(off[v]) for v in keys(m.pin)]; init = Int[])
    for (v, x) in m.pin; μ[off[v]] = x; end
    free = setdiff(1:N, fixed)
    if !isempty(free)
        S = Symmetric(Λ[free, free])
        μ[free] = S \ (η[free] - Λ[free, fixed] * μ[fixed]); Σ[free, free] = inv(S)
    end
    return Dict(v => (μ[off[v]], Σ[off[v], off[v]]) for v in names)
end

moments(b::DiracBelief) = (b.value, zeros(length(b.value), length(b.value)))
moments(b) = (belief_mean(b), belief_cov(b))
function check_dense(m, marginal_of, tol)
    worst = 0.0
    ref = dense(m)
    for (v, (μ, Σ)) in ref
        a, S = moments(marginal_of(v))
        scale = 1 + maximum(abs, Σ) + maximum(abs, μ)
        worst = max(worst, maximum(abs, a - μ) / scale, maximum(abs, S - Σ) / scale)
    end
    @test worst <= tol
    return worst
end

# A full solve of the same graph from an empty store. A forest has no `tree_schedule`; the spanning
# forest's tasks cover it, and `propagate!` checks that one sweep of them is the fixed point.
function full_solve(g, m)
    s = MessageStore(g)
    for (v, x) in m.pin; pin!(s, g, v, x); end
    sched = istree(g) ? tree_schedule(g) : TreeSchedule(spanning_tree_schedule(g).tasks, MessageTask[])
    # keyed by a `Dict`, not a `NamedTuple`: each of the hundreds of graphs would compile its own
    rep, _ = propagate!(s, g, sched, Mycelium._KeyedTree(params(m)), NamedTuple())
    @test rep.converged && rep.sweeps == 1
    return s, rep
end
# Float32 digits can go in some of the random trees. Whether the marginals may be called exact is then the full
# solve's answer, and with it the reasons (LP-130), not something these trees guarantee.
why_not(r) = r.exact ? "" : last(split(r.reason, "not exact: "; limit = 2))
same_report(r, rep) = r.exact == rep.exact && why_not(r) == why_not(rep)
same_messages(a, b, g) = all(1:nedges(g)) do e
    Mycelium._same(Mycelium._belief(a.to_variable, e), Mycelium._belief(b.to_variable, e)) &&
        Mycelium._same(Mycelium._belief(a.to_factor, e), Mycelium._belief(b.to_factor, e))
end

# The messages with one of the `touched` nodes behind them, by a search from each: the ones an edit
# there can alter. A pinned variable's message has only the variable behind it.
function touched_messages(g, m, touched)
    pinned(v) = haskey(m.pin, g.variables[v].name)
    function reaches(t)
        stack = [t]
        while !isempty(stack)
            u = pop!(stack); e = g.edges[u.edge]
            if u.kind === :to_variable
                g.factors[e.factor].name in touched && return true
                append!(stack, MessageTask(i, :to_factor) for i in g.edges_of_factor[e.factor] if i != u.edge)
            else
                g.variables[e.variable].name in touched && return true
                pinned(e.variable) && continue
                append!(stack, MessageTask(i, :to_variable) for i in g.edges_of_variable[e.variable] if i != u.edge && emits(g.edges[i].direction))
            end
        end
        return false
    end
    return count(reaches, all_tasks(g))
end

pick(rng, d) = rand(rng, sort!(collect(keys(d))))
degree(m, x) = count(l -> l.a === x || l.b === x, values(m.link))

# One random edit of the graph and the model. Returns its kind, the nodes it touches and the report.
function random_edit!(inc, m::Model{T}, rng, targets) where {T}
    kind = rand(rng, (:data, :data, :obs_params, :link_noise, :link_params, :append, :append, :add_obs, :remove_obs, :clear_obs,
                      :remove_leaf, :cut, :join, :prior, :pin, :unpin, :nothing))
    touched = Set{Symbol}(); ps = Dict{Symbol,Any}(); pins = nothing
    put!(p::Pair) = (ps[p.first] = p.second; push!(touched, p.first); p.first)
    rep = nothing
    run!(f) = (b = GraphBuilder(inc.graph); f(b); edit!(inc, build(b); ps = NamedTuple(ps), pins, targets))
    drop_obs!(b, h) = (remove_factor!(b, h); remove_factor!(b, dname(h)); remove_variable!(b, yname(h)); push!(touched, m.obs[h].x); delete!(m.obs, h))
    if kind === :data && !isempty(m.obs)
        h = pick(rng, m.obs); o = m.obs[h] = merge(m.obs[h], (; y = vec_(rng, T, length(m.obs[h].y))))
        push!(touched, dname(h))
        rep = run!(b -> replace_factor!(b, dname(h), DataFactor(:v, o.y)))
    elseif kind === :obs_params && !isempty(m.obs)
        h = pick(rng, m.obs); o = m.obs[h] = merge(m.obs[h], (; H = mat(rng, T, size(m.obs[h].H)...)))
        put!(h => (A = o.H, b = o.c))
        rep = edit!(inc; ps = NamedTuple(ps), targets)
    elseif kind === :link_noise && !isempty(m.link)
        f = pick(rng, m.link); l = m.link[f] = merge(m.link[f], (; Q = spd(rng, T, size(m.link[f].Q, 1))))
        push!(touched, f)
        rep = run!(b -> replace_factor!(b, f, link_factor(m, l)))
    elseif kind === :link_params && !isempty(m.link)
        f = pick(rng, m.link); l = m.link[f] = merge(m.link[f], (; A = mat(rng, T, size(m.link[f].A)...), c = vec_(rng, T, length(m.link[f].c))))
        put!(f => (A = l.A, b = l.c))
        rep = edit!(inc; ps = NamedTuple(ps), targets)
    elseif kind === :append
        a = pick(rng, m.dim)
        rep = run!() do b
            v = add_variable!(b, m, rng); push!(touched, a, v)
            put!(add_link!(b, m, rng, a, v))
            if rand(rng) < 0.5
                h = put!(add_obs!(b, m, rng, v)); push!(touched, dname(h), yname(h))
            end
        end
    elseif kind === :add_obs
        x = pick(rng, m.dim); push!(touched, x)
        rep = run!(b -> (h = put!(add_obs!(b, m, rng, x)); push!(touched, dname(h), yname(h))))
    elseif kind === :remove_obs && !isempty(m.obs)
        rep = run!(b -> drop_obs!(b, pick(rng, m.obs)))
    elseif kind === :clear_obs && !isempty(m.obs)           # all the evidence there is
        rep = run!(b -> foreach(h -> drop_obs!(b, h), sort!(collect(keys(m.obs)))))
    elseif kind === :remove_leaf && any(x -> degree(m, x) == 1 && !any(q -> q.x === x, values(m.prior)), keys(m.dim))
        x = first(sort!([x for x in keys(m.dim) if degree(m, x) == 1 && !any(q -> q.x === x, values(m.prior))]))
        f = only(f for (f, l) in m.link if l.a === x || l.b === x); l = m.link[f]
        rep = run!() do b
            for h in sort!([h for (h, o) in m.obs if o.x === x]); drop_obs!(b, h); end
            remove_factor!(b, f); remove_variable!(b, x)
        end
        push!(touched, l.a, l.b); foreach(d -> delete!(d, x), (m.dim, m.pin)); delete!(m.link, f)
    elseif kind === :cut && !isempty(m.link)                # two trees, each with a prior
        f = pick(rng, m.link); l = m.link[f]; push!(touched, l.a, l.b)
        rep = run!(b -> (remove_factor!(b, f); put!(add_prior!(b, m, rng, l.a)); put!(add_prior!(b, m, rng, l.b))))
        delete!(m.link, f)
    elseif kind === :join && !istree(inc.graph)
        a = pick(rng, m.dim); seen = Set([a])
        while any(l -> (l.a in seen) != (l.b in seen), values(m.link))
            for l in values(m.link); (l.a in seen || l.b in seen) && push!(seen, l.a, l.b); end
        end
        c = first(sort!(collect(setdiff(keys(m.dim), seen)))); push!(touched, a, c)
        rep = run!(b -> put!(add_link!(b, m, rng, a, c)))
    elseif kind === :prior                                  # at the root the model was built from, or a cut's
        p = pick(rng, m.prior); q = m.prior[p] = merge(m.prior[p], (; μ = vec_(rng, T, length(m.prior[p].μ)))); push!(touched, p)
        rep = run!(b -> replace_factor!(b, p, GaussianPrior(:x, q.μ, q.P)))
    elseif kind === :pin
        x = pick(rng, m.dim); m.pin[x] = vec_(rng, T, m.dim[x]); push!(touched, x)
        rep = edit!(inc; pins = (; x => m.pin[x]), targets)
    elseif kind === :unpin && !isempty(m.pin)
        x = pick(rng, m.pin); delete!(m.pin, x); push!(touched, x)
        rep = edit!(inc; pins = (; x => nothing), targets)
    else                                                    # everything given again, nothing changed
        kind = :nothing
        rep = edit!(inc, build(GraphBuilder(inc.graph)); ps = NamedTuple(params(m)), targets)
    end
    return kind, touched, rep
end

balanced(r) = r.total == r.kept + r.restored + r.computed + r.missing

@testset "incremental inference: random edits of random trees, $T (I10)" for (T, tol) in ((Float64, 1e-9), (Float32, 3e-3))
    worst, kinds, n_edits, n_computed, n_total, n_inexact = 0.0, Dict{Symbol,Int}(), 0, 0, 0, 0
    for seed in 1:20
        rng = Xoshiro(seed)
        m, g = random_model(T, rng, rand(rng, 1:8); chain = isodd(seed))
        inc = IncrementalInference(g, NamedTuple(params(m)), NamedTuple())
        r0 = propagate!(inc)
        @test r0.computed == r0.total == length(all_tasks(g)) && same_report(r0, full_solve(g, m)[2])
        for _ in 1:15
            # Half of the edits are followed by one marginal only, so messages stay missing over later edits.
            one_target = rand(rng, Bool)
            complete = Mycelium._npresent(inc) == length(all_tasks(inc.graph))
            kind, touched, rep = random_edit!(inc, m, rng, ())
            kinds[kind] = get(kinds, kind, 0) + 1
            @test balanced(rep) && rep.computed == rep.restored == 0
            k = touched_messages(inc.graph, m, touched)
            complete ? (@test rep.missing == k) : (@test rep.missing >= k)
            kind === :nothing && @test rep.cleared == 0
            s, full = full_solve(inc.graph, m)
            full.exact || (n_inexact += 1)
            if one_target
                x = pick(rng, m.dim)
                @test Mycelium._same(marginal(inc, x), marginal(s, inc.graph, inc.graph.variable_index[x]))
                again = propagate!(inc; targets = x)
                @test again.computed == again.restored == 0
                # of the messages that are there, the estimate is at most the full solve's
                @test again.exact || !full.exact
                part, whole = Mycelium._rounding(inc.store, inc.graph), Mycelium._rounding(s, inc.graph)
                @test part[1] <= whole[1] && part[2] <= whole[2]
            else
                r = propagate!(inc)
                @test balanced(r) && r.missing == 0 && same_report(r, full) && r.computed + r.restored == rep.missing
                @test same_messages(inc.store, s, inc.graph)
                worst = max(worst, check_dense(m, x -> marginal(inc, x), tol))
                n_edits += 1; n_computed += r.computed; n_total += r.total
            end
        end
        # the graph built from the model alone, in another order, has the same marginals
        r = propagate!(inc)
        s, full = full_solve(inc.graph, m)
        @test same_report(r, full) && same_messages(inc.store, s, inc.graph)
        worst = max(worst, check_dense(m, x -> marginals(inc)[x], tol))
        @test eltype(moments(marginal(inc, first(keys(m.dim))))[1]) === T
    end
    T === Float64 && @test n_inexact == 0
    @test length(kinds) == 15                       # every kind of edit was drawn
    @info "I10, $T: largest relative difference from the dense solve; messages computed of a full solve's" worst n_edits n_computed n_total n_inexact
end

# A chain x1 … xn with data on every state.
function chain_model(n; q = 0.5, A = [0.9;;])
    b = GraphBuilder(); ps = Dict{Symbol,Any}()
    for i in 1:n; variable!(b, Symbol(:x, i), 1); end
    factor!(b, :p, GaussianPrior(:x, [0.0], [1.0;;])); connect!(b, :p, :x, :x1)
    for i in 2:n
        f = Symbol(:f, i); factor!(b, f, GaussianFactor(1 => 1; noise = fill(q, 1, 1), channels = (:a, :b))); ps[f] = (; A, b = [0.0])
        connect!(b, f, :a, Symbol(:x, i - 1)); connect!(b, f, :b, Symbol(:x, i))
    end
    for i in 1:n
        h, d, y = Symbol(:h, i), Symbol(:d, i), Symbol(:y, i)
        variable!(b, y, 1); factor!(b, h, GaussianFactor(1 => 1; noise = [0.5;;], channels = (:a, :b))); ps[h] = (A = [1.0;;], b = [0.0])
        connect!(b, h, :a, Symbol(:x, i)); connect!(b, h, :b, y)
        factor!(b, d, DataFactor(:v, [sin(i)])); connect!(b, d, :v, y; direction = Emitting())
    end
    return build(b), NamedTuple(ps)
end
new_data(d, y) = b -> replace_factor!(b, d, DataFactor(:v, [y]))

@testset "incremental inference: what is counted on a chain (I10)" begin
    g, ps = chain_model(200)
    inc = IncrementalInference(g, ps, NamedTuple())
    full = propagate!(inc).total
    @test full == 2 * (1 + 2 * 199 + 2 * 200) + 200
    # the marginal at the edit needs the three messages from the data to it, wherever it is
    for i in (1, 100, 200)
        propagate!(inc)
        r = edit!(new_data(Symbol(:d, i), 7.0 + i), inc; targets = Symbol(:x, i))
        @test r.computed == 3 && r.restored == 0 && r.missing > 0
    end
    # an edit reaches as far as it changes a bit: in a mixing chain, not to the ends
    propagate!(inc)
    r = edit!(new_data(:d100, -3.0), inc)
    @test r.missing == 0 && 0.4 * full < r.cleared < 0.5 * full && r.computed < r.cleared ÷ 2 && r.restored > 0
    # an edit undone before anything is asked for costs nothing
    y = inc.graph.factors[inc.graph.factor_index[:d50]].factor
    edit!(new_data(:d50, 1.0), inc; targets = ())
    r = edit!(b -> replace_factor!(b, :d50, y), inc)
    @test r.computed == 1 && r.restored > 0         # the data factor's own message, found equal
end

@testset "incremental inference: the only evidence, removed (I10)" begin
    # with a prior the marginals go back to it; without one nothing is left, and the old belief is not returned
    for prior in (true, false)
        b = GraphBuilder(); variable!(b, :x, 1); variable!(b, :y, 1); variable!(b, :z, 1)
        prior && (factor!(b, :p, GaussianPrior(:x, [1.0], [2.0;;])); connect!(b, :p, :x, :x))
        factor!(b, :f, GaussianFactor(1 => 1; noise = [0.5;;], channels = (:a, :b))); connect!(b, :f, :a, :x); connect!(b, :f, :b, :z)
        factor!(b, :h, GaussianFactor(1 => 1; noise = [0.5;;], channels = (:a, :b))); connect!(b, :h, :a, :z); connect!(b, :h, :b, :y)
        factor!(b, :d, DataFactor(:v, [3.0])); connect!(b, :d, :v, :y; direction = Emitting())
        one_ = (A = [1.0;;], b = [0.0])
        inc = IncrementalInference(build(b), (f = one_, h = one_), NamedTuple())
        before = marginals(inc)
        @test belief_mean(before.x)[1] ≈ (prior ? 1 + 2 / 3 * 2 : 3.0)
        r = edit!(b -> remove_factor!(b, :d), inc)
        @test r.missing == 0
        after = marginals(inc)
        s = MessageStore(inc.graph)
        propagate!(s, inc.graph, tree_schedule(inc.graph), (f = one_, h = one_), NamedTuple())
        @test same_messages(inc.store, s, inc.graph)
        for v in (:x, :y, :z)
            if prior
                @test belief_mean(after[v]) ≈ [1.0] && belief_cov(after[v]) ≈ [v === :x ? 2.0 : v === :z ? 2.5 : 3.0;;]
            else
                @test LenticulumCore.isuninformative(after[v])
            end
        end
    end
end

@testset "incremental inference: refusals leave it as it was (I10)" begin
    g, ps = chain_model(4)
    inc = IncrementalInference(g, ps, NamedTuple()); propagate!(inc)
    before = marginals(inc)
    unchanged() = inc.revision == 0 && propagate!(inc).computed == 0 && Mycelium._same(marginals(inc), before)
    loop(b) = (factor!(b, :l, GaussianFactor(1 => 1; noise = [0.5;;], channels = (:a, :b))); connect!(b, :l, :a, :x1); connect!(b, :l, :b, :x4))
    @test_throws "loop" edit!(loop, inc; ps = (l = (A = [1.0;;], b = [0.0]),))
    @test_throws "no parameters for :l" edit!(b -> (loop(b); disconnect!(b, :l, :a)), inc)
    @test_throws "no factor reads" edit!(inc; ps = (h9 = (A = [1.0;;], b = [0.0]),))
    @test_throws "no variable :x9" edit!(inc; pins = (x9 = [1.0],))
    @test_throws "no variable :x9" edit!(new_data(:d1, 1.0), inc; targets = :x9)
    @test_throws "exact_messages" edit!(b -> replace_factor!(b, :f2, NonlinearFactor(identity, 1 => 1; channels = (:a, :b))), inc)
    @test_throws "exact_messages" edit!(b -> replace_factor!(b, :f2, b.factors[b.factor_index[:f2]].factor; rule = MeanField()), inc)
    @test_throws "state" edit!(inc; st = (f2 = (n = 1,),))
    @test_throws ErrorException edit!(_ -> error("in the edit"), inc)
    @test unchanged()
    # loops from the start, and plates
    b = GraphBuilder(g); loop(b)
    @test_throws "loop" IncrementalInference(build(b), merge(ps, (l = (A = [1.0;;], b = [0.0]),)), NamedTuple())
    b = GraphBuilder()
    plate!(b, :pl, 2) do p, i
        variable!(p, :x, 1); factor!(p, :d, GaussianPrior(:x, [0.0], [1.0;;])); connect!(p, :d, :x, :x)
    end
    @test_throws "plates" IncrementalInference(build(b), NamedTuple(), NamedTuple())
end

@testset "incremental inference: nothing old is returned silently (I10)" begin
    g, ps = chain_model(3)
    A = ps.f2.A; y = g.factors[g.factor_index[:d3]].factor
    inc = IncrementalInference(g, ps, NamedTuple()); propagate!(inc)
    before = marginals(inc)
    full(gr, p) = first(infer!(gr, tree_schedule(gr), p, NamedTuple()))
    # an array changed in place outside is not read until it is given, and then found
    A[1] = -2.0
    @test propagate!(inc).computed == 0 && Mycelium._same(marginals(inc), before)
    r = edit!(inc; ps)
    @test r.computed > 0 && Mycelium._same(marginals(inc), full(inc.graph, ps))
    y.value[1] = 9.0
    r = edit!(inc, g; ps)
    @test r.computed > 0 && Mycelium._same(marginals(inc), full(g, ps))
    # a variable put back under its name with another dimension keeps nothing
    b = GraphBuilder(inc.graph)
    foreach(f -> remove_factor!(b, f), (:d3, :h3, :f3)); foreach(v -> remove_variable!(b, v), (:x3, :y3))
    variable!(b, :x3, 2); factor!(b, :f3, GaussianFactor(1 => 2; noise = [1.0 0; 0 1], channels = (:a, :b)))
    connect!(b, :f3, :a, :x2); connect!(b, :f3, :b, :x3)
    p3 = (A = [1.0; 2.0;;], b = [0.0, 0.0])
    edit!(inc, build(b); ps = (f3 = p3,))
    @test Mycelium._same(marginals(inc), full(inc.graph, merge(ps, (f3 = p3,))))
    # a contradiction: the error is passed on, nothing computed before it is returned, and undoing it helps
    good = marginals(inc)
    clash(b) = foreach(v -> (factor!(b, Symbol(:c, v), DataFactor(:v, [Float64(v)])); connect!(b, Symbol(:c, v), :v, :x1; direction = Emitting())), 1:2)
    @test_throws "contradictory" edit!(clash, inc)
    @test_throws "contradictory" marginal(inc, :x1)
    edit!(b -> foreach(f -> remove_factor!(b, f), (:c1, :c2)), inc)
    @test Mycelium._same(marginals(inc), good)
end

@testset "incremental inference: a factor changed in place by the edit's function (I10, review of #311)" begin
    b = GraphBuilder(); variable!(b, :x, 1); variable!(b, :y, 1)
    factor!(b, :p, GaussianPrior(:x, [0.0], [1.0;;])); connect!(b, :p, :x, :x)
    factor!(b, :f, GaussianFactor(1 => 1; noise = [1.0;;], channels = (:a, :b))); connect!(b, :f, :a, :x); connect!(b, :f, :b, :y)
    factor!(b, :d, DataFactor(:v, [2.0])); connect!(b, :d, :v, :y; direction = Emitting())
    inc = IncrementalInference(build(b), (f = (A = [1.0;;], b = [0.0]),), NamedTuple()); propagate!(inc)
    mean_x() = only(belief_mean(marginal(inc, :x)))
    held() = only(factornode(inc.graph, :d).factor.value)
    change!(b) = (b.factors[b.factor_index[:d]].factor.value[1] = 8.0)
    @test mean_x() ≈ 1
    # the function throws: nothing has changed, in the held factor either
    @test_throws "abort" edit!(b -> (change!(b); error("abort")), inc)
    @test inc.revision == 0 && held() == 2 && mean_x() ≈ 1
    # the edit is refused: the same
    @test_throws "no factor reads" edit!(change!, inc; ps = (g = NamedTuple(),))
    @test inc.revision == 0 && held() == 2 && propagate!(inc).computed == 0
    # it goes through: the change is found
    r = edit!(change!, inc)
    @test r.computed > 0 && held() == 8 && mean_x() ≈ 4
    # an edit that changes nothing clears nothing, though every factor was copied
    @test edit!(identity, inc).cleared == 0
    # a mutable space: the same, for the function's graph and for the one given at first
    b = GraphBuilder(); space = [1]; variable!(b, :x, space); variable!(b, :z, "label")
    factor!(b, :p, GaussianPrior(:x, [0.0], [1.0;;])); connect!(b, :p, :x, :x)
    factor!(b, :q, GaussianPrior(:x, [0.0], [1.0;;])); connect!(b, :q, :x, :z)
    inc = IncrementalInference(build(b), NamedTuple(), NamedTuple()); edit!(inc; pins = (x = [2.0],))
    held_space() = variable(inc.graph, :x).space
    respace!(b) = (b.variables[1].space[1] = 7)
    @test_throws "abort" edit!(b -> (respace!(b); error("abort")), inc)
    space[1] = 5
    @test inc.revision == 1 && held_space() == [1] && edit!(identity, inc).cleared == 0 && marginal(inc, :x).value == [2.0]
    edit!(respace!, inc)                                # another space is another variable: its pin is gone
    @test held_space() == [7] && belief_mean(marginal(inc, :x)) == [0.0]
    # a space that no copy equals could not be recognised
    b = GraphBuilder(); variable!(b, :x, Ref(1)); factor!(b, :p, GaussianPrior(:x, [0.0], [1.0;;])); connect!(b, :p, :x, :x)
    @test_throws "isequal" IncrementalInference(build(b), NamedTuple(), NamedTuple())
end

@testset "incremental inference: a pin must fit its variable (I10, review of #311)" begin
    for declared in (true, false)                   # the dimension from the variable, or from a channel on it
        b = GraphBuilder(); variable!(b, :x, declared ? 1 : nothing); variable!(b, :z, declared ? 2 : nothing); variable!(b, :k, declared ? 2 : nothing)
        factor!(b, :p, GaussianPrior(:x, [0.0], [1.0;;])); connect!(b, :p, :x, :x)
        factor!(b, :f, GaussianFactor(1 => 2; noise = [1.0 0; 0 1], channels = (:a, :b))); connect!(b, :f, :a, :x); connect!(b, :f, :b, :z)
        factor!(b, :s, SwitchingConstraintFactor((u = 2,), 2, 2; noise = 1.0)); connect!(b, :s, :u, :z); connect!(b, :s, :k, :k)
        ps = (f = (A = [1.0; 1.0;;], b = zeros(2)), s = (A = (u = [1.0 0; 0 1],), b = [0.0 1.0; 0.0 1.0], logw = log.([0.5, 0.5])))
        inc = IncrementalInference(build(b), ps, NamedTuple()); propagate!(inc)
        for pin in ((x = [3.0, 4.0],), (z = [1.0],), (z = [1.0 2.0],), (z = 1.5,), (k = 3,), (k = 0,))
            @test_throws DimensionMismatch edit!(inc; pins = pin, targets = first(keys(pin)))
        end
        for value in ([NaN], [Inf], ["bad"], [1im], [missing], NaN, -Inf, 1im, missing)
            @test_throws "finite real numbers" edit!(inc; pins = (x = value,), targets = :x)
        end
        @test_throws DimensionMismatch edit!(inc; pins = (x = "bad",), targets = :x)
        @test inc.revision == 0 && isempty(inc.store.pins) && propagate!(inc).computed == 0
        edit!(inc; pins = (z = [1.0, 2.0], k = 2))
        @test marginal(inc, :z).value == [1.0, 2.0] && marginal(inc, :k).value == 2
        edit!(inc; pins = (x = 3.0, z = nothing))
        @test only(marginal(inc, :x).value) == 3.0
    end
end

@testset "incremental inference: a tree that is not exact says so (I10)" begin
    # a switch sends a mixture through a relation that collapses it: the full sweep's answer, called inexact
    b = GraphBuilder(); foreach(v -> variable!(b, v, 1), (:u, :x)); variable!(b, :k, 2)
    factor!(b, :sw, SwitchingConstraintFactor((u = 1,), 2, 1; noise = [0.1;;])); connect!(b, :sw, :u, :u); connect!(b, :sw, :k, :k)
    factor!(b, :f, GaussianFactor(1 => 1; noise = [0.5;;], channels = (:a, :b))); connect!(b, :f, :a, :u); connect!(b, :f, :b, :x)
    factor!(b, :q, GaussianPrior(:x, [0.5], [1.0;;])); connect!(b, :q, :x, :x)
    g = build(b)
    ps = (sw = (A = (u = [1.0;;],), b = [0.0 2.0], logw = log.([0.7, 0.3])), f = (A = [1.0;;], b = [0.0]))
    inc = IncrementalInference(g, ps, NamedTuple())
    @test !propagate!(inc).exact
    r = edit!(b -> replace_factor!(b, :q, GaussianPrior(:x, [1.5], [1.0;;])), inc)
    @test !r.exact && occursin("collapses", r.reason)
    m, rep, _, _ = infer!(inc.graph, tree_schedule(g), ps, NamedTuple())
    @test !rep.exact && Mycelium._same(marginals(inc), m)
end

@testset "incremental inference: digits lost to rounding are reported as by a full sweep (I10, LP-130)" begin
    # two nearly equal, nearly noiseless looks at a two-dimensional state: the products lose digits
    sensor(q) = GaussianFactor(2 => 1; noise = fill(q, 1, 1), channels = (:a, :b))
    function two_looks(q)
        b = GraphBuilder(); ps = Dict{Symbol,Any}()
        variable!(b, :x, 2); factor!(b, :p, GaussianPrior(:x, zeros(2), [1.0 0.0; 0.0 1.0])); connect!(b, :p, :x, :x)
        for (i, A) in enumerate(([1.0 1.0], [1.0 1.0001]))
            h, d, y = Symbol(:h, i), Symbol(:d, i), Symbol(:y, i)
            variable!(b, y, 1); factor!(b, h, sensor(q)); ps[h] = (; A, b = [0.0]); connect!(b, h, :a, :x); connect!(b, h, :b, y)
            factor!(b, d, DataFactor(:v, [1.0])); connect!(b, d, :v, y; direction = Emitting())
        end
        variable!(b, :z, 1); factor!(b, :f, sensor(0.5)); ps[:f] = (A = [1.0 0.0], b = [0.0]); connect!(b, :f, :a, :x); connect!(b, :f, :b, :z)
        return build(b), NamedTuple(ps)
    end
    quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
    full(inc, ps) = quiet(() -> infer!(inc.graph, tree_schedule(inc.graph), ps, NamedTuple())[2])
    g, ps = two_looks(1e-14)
    inc = IncrementalInference(g, ps, NamedTuple())
    set_noise(q) = b -> foreach(h -> replace_factor!(b, h, sensor(q)), (:h1, :h2))
    # every edit makes a new graph, but the warning stays the same one, which a logger shows once
    warning(f) = ((logs, r) = Test.collect_test_logs(f); (only(l for l in logs if occursin("rounding", l.message)), r))
    w1, r = warning(() -> propagate!(inc))
    @test !r.exact && occursin("rounding", r.reason) && same_report(r, full(inc, ps))
    old = inc.graph
    w2, r = warning(() -> edit!(new_data(:d1, 2.0), inc))
    @test !r.exact && same_report(r, full(inc, ps))
    @test inc.graph !== old && w1.id === w2.id && w2.kwargs[:maxlog] == 1
    # an edit mends it, and another brings it back; asked for one variable the answer is the same
    for (q, exact) in ((0.5, true), (1e-14, false))
        r = quiet(() -> edit!(set_noise(q), inc; targets = :z))
        @test r.missing > 0 && r.exact == exact
        r = quiet(() -> propagate!(inc))
        @test r.exact == exact && same_report(r, full(inc, ps))
    end
end

@testset "incremental inference: only products that were formed are estimated (I10, LP-130)" begin
    # Two looks at :x in nearly the same direction say nearly nothing about the other one. Multiplied with the message from
    # :u or from :w that loses no digits, alone it would. Towards :w the message from :w is missing, and the message to :u,
    # the only one that would be made of the looks alone, was not formed.
    b = GraphBuilder(); foreach(v -> variable!(b, v, 2), (:x, :u, :w)); ps = Dict{Symbol,Any}()
    for v in (:w, :u)
        f, q = Symbol(:f, v), Symbol(:q, v)
        factor!(b, f, GaussianFactor(2 => 2; noise = [0.5 0.0; 0.0 0.5], channels = (:a, :b))); ps[f] = (A = [1.0 0.0; 0.0 1.0], b = zeros(2))
        connect!(b, f, :a, :x); connect!(b, f, :b, v)
        factor!(b, q, GaussianPrior(:x, zeros(2), [1.0 0.0; 0.0 1.0])); connect!(b, q, :x, v)
    end
    for (i, A) in enumerate(([1.0 1.0], [1.0 1.0000001]))
        h, d, y = Symbol(:h, i), Symbol(:d, i), Symbol(:y, i)
        variable!(b, y, 1); factor!(b, h, GaussianFactor(2 => 1; noise = [0.5;;], channels = (:a, :b))); ps[h] = (; A, b = [0.0])
        connect!(b, h, :a, :x); connect!(b, h, :b, y); factor!(b, d, DataFactor(:v, [1.0])); connect!(b, d, :v, y; direction = Emitting())
    end
    g = build(b)
    @test infer!(g, tree_schedule(g), NamedTuple(ps), NamedTuple())[2].exact
    inc = IncrementalInference(g, NamedTuple(ps), NamedTuple())
    r = propagate!(inc; targets = :w)
    @test r.missing > 0 && r.exact
    @test propagate!(inc).exact
end

end # module
