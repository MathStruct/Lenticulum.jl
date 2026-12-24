# L25: train only an appended factor. Which derivatives does the frozen host still have to carry?
#
# A chain of Gaussian factors is edited three times; each edit adds one GaussianFactor (A, b), which is trained
# and then frozen. Two losses: a prediction loss (posterior mean of one variable against a target), and the free
# energy of the observations. (`vault/Research Questions/RQ-011 Local Gradients After Graph Edits.md`.)
#
# 1. The frozen doubler and the quadratic boundary of RQ-011, by the library.
# 2. Prediction loss, per edit: all parameters differentiated, the new ones only, the wires between the new factor
#    and the host detached, and the host eliminated exactly. The forward values must be identical, the references are central
#    differences of the same computation. Then training by each gradient.
# 3. Free energy: at a fixed point the gradient of a factor needs its own belief only, so nothing is lost by
#    detaching; a converged replay with only those wires cut agrees. A replay that is too short is another function. Training by `parameter_step` with a frozen host, whose parameters must stay equal.
# 4. Work against the size of the host: message updates that carry a derivative, time and allocations.
#   julia --project=bench bench/appended_factor.jl          (LENTICULUM_SMOKE=true: small hosts, few steps)
# Nearly all of the time is compilation. Parts can be run alone: examples, prediction, evidence, work.
using ADTypes: AutoForwardDiff, AutoZygote
using DifferentiationInterface: DifferentiationInterface     # loads the AD extensions of the library
using ForwardDiff: ForwardDiff
using Lenticulum, LenticulumCore, Mycelium, MyceliumLearning
using LinearAlgebra: Symmetric, cholesky, dot, logdet, norm
using Printf: @printf, @sprintf
using Random: Xoshiro, randn
using Zygote: Zygote

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const LOG2π = log(2π)
flat(p) = LenticulumCore._flatten(p)
mean_of(s, g, v) = only(belief_mean(marginal(s, g, g.variable_index[v])))
rel(a, b) = norm(a - b) / norm(b)
central(f, θ; ε = 1e-5) = [(e = [i == j ? ε : 0.0 for j in eachindex(θ)]; (f(θ + e) - f(θ - e)) / 2ε) for i in eachindex(θ)]
# no tag: the gradients are not nested, and one Dual type for all closures saves compilation
forward(f, θ) = ForwardDiff.gradient(f, θ, ForwardDiff.GradientConfig(nothing, θ))
weights(θ) = (A = reshape(θ[1:1], 1, 1), b = θ[2:2])

# --- models ---------------------------------------------------------------------------------------------

"Scalar states joined by links y = A x + b + noise, and sensors N(y; x, r) on some states."
struct Model
    links::Vector{Tuple{Symbol,Symbol,Symbol,Float64}}     # name, x, y, noise variance
    sensors::Vector{Tuple{Symbol,Float64}}                 # state, noise variance
end
states(m) = unique!(vcat([[l[2], l[3]] for l in m.links]..., [s[1] for s in m.sensors]))

"The graph for one record of sensor values. `new`: the only link that is not frozen; `cut`: the wires detached there."
function graph(m::Model, record; new = nothing, cut = (), coupling = DiagonalCoupling())
    b = GraphBuilder()
    foreach(v -> variable!(b, v), states(m))
    for (name, x, y, q) in m.links
        factor!(b, name, GaussianFactor(1 => 1; noise = q); freeze = new === nothing || name === new ? () : :all)
        connect!(b, name, :x, x; coupling, detach = name === new && x in cut)
        connect!(b, name, :y, y; coupling, detach = name === new && y in cut)
    end
    for ((v, r), value) in zip(m.sensors, record)
        factor!(b, Symbol(:sensor_, v), GaussianPrior(:x, value, r))
        connect!(b, Symbol(:sensor_, v), :x, v; coupling)
    end
    return build(b)
end
parameters(m, links) = merge(links, NamedTuple(Symbol(:sensor_, v) => (;) for (v, _) in m.sensors))
blank(ps) = NamedTuple{keys(ps)}(map(_ -> (;), values(ps)))

istree(m) = length(m.links) == length(states(m)) - 1
schedule_of(m, g) = istree(m) ? tree_schedule(g) : SequentialSchedule(all_tasks(g))

"Posterior mean of `v` after `sweeps` sweeps (one is exact on a tree), and the store."
function predict(m, g, ps, v; sweeps = Zygote.ignore(() -> istree(m) ? 1 : 200))
    # the schedule and the empty state are built outside AD
    _, _, _, s = infer!(g, Zygote.ignore(() -> schedule_of(m, g)), ps, Zygote.ignore(() -> blank(ps)); maxsweeps = sweeps, tol = 0.0)
    return mean_of(s, g, v), s
end

# --- the reference: the joint Gaussian, -x'Λx/2 + h'x + c -------------------------------------------------

function joint(m::Model, record, links; vs = states(m))
    T = promote_type(Float64, eltype(flat(links)))
    n = length(vs); at = Dict(v => i for (i, v) in enumerate(vs))
    Λ, h, c = zeros(T, n, n), zeros(T, n), zero(T)
    for (name, x, y, q) in m.links
        haskey(links, name) || continue
        a, b = only(links[name].A), only(links[name].b); i, j = at[x], at[y]
        Λ[i, i] += a^2 / q; Λ[j, j] += 1 / q; Λ[i, j] -= a / q; Λ[j, i] -= a / q
        h[i] -= a * b / q; h[j] += b / q; c -= (b^2 / q + log(q) + LOG2π) / 2
    end
    for ((v, r), value) in zip(m.sensors, record)
        i = at[v]; Λ[i, i] += 1 / r; h[i] += value / r; c -= (value^2 / r + log(r) + LOG2π) / 2
    end
    return Λ, h, c
end
"Integrate out all but `keep`."
function eliminate(Λ, h, c, keep)
    out = setdiff(eachindex(h), keep); isempty(out) && return Λ[keep, keep], h[keep], c
    F = cholesky(Symmetric(Λ[out, out])); B = Λ[out, keep]
    return Λ[keep, keep] - B' * (F \ B), h[keep] - B' * (F \ h[out]), c + (dot(h[out], F \ h[out]) - logdet(F) + length(out) * LOG2π) / 2
end
function dense_mean(m, record, links, v)
    Λ, h, _ = joint(m, record, links)
    return (Λ \ h)[findfirst(==(v), states(m))]
end
function evidence(m, record, links)
    Λ, h, c = joint(m, record, links)
    return -last(eliminate([Λ zero(h); zero(h)' 1], [h; 0], c, [length(h) + 1]))
end

"The host without `new`, once, as a potential on the wires of `new` and the readout; then the mean of the readout."
function compress(m, record, links, new, v)
    host = NamedTuple(k => links[k] for k in keys(links) if k !== new)
    link = only(l for l in m.links if l[1] === new); vs = states(m)
    keep = unique([link[2], link[3], v])
    Λ, h, _ = joint(m, record, host)
    # a state that only the new factor reaches has an empty row; it must be kept
    return (; keep, link, reduced = eliminate(Λ, h, 0.0, [findfirst(==(k), vs) for k in keep]))
end
function compressed_mean(c, θ, v)
    Λ, h, _ = joint(Model([c.link], []), [], NamedTuple{(c.link[1],)}((weights(θ),)); vs = c.keep)
    return ((Λ + c.reduced[1]) \ (h + c.reduced[2]))[findfirst(==(v), c.keep)]
end

"""
The exact mean of `v` when the messages on the wires `cut` of `new` are constants: each such wire gets its own copy
of the variable, and both ends the message that arrives there in the converged store `s`, as a sensor.
"""
function cut_mean(m, g, s, record, links, new, cut, v)
    sensors, values_ = copy(m.sensors), collect(Float64, record)
    copies = Dict(w => Symbol(w, :_copy) for w in cut)
    for (i, e) in enumerate(g.edges)
        w = g.variables[e.variable].name
        g.factors[e.factor].name === new && w in cut || continue
        for (at, b) in ((copies[w], s.to_factor[i].belief), (w, s.to_variable[i].belief))
            b isa TrivialBelief && continue
            push!(sensors, (at, 1 / only(b.Λ))); push!(values_, only(b.η) / only(b.Λ))
        end
    end
    links_ = [l[1] === new ? (new, get(copies, l[2], l[2]), get(copies, l[3], l[3]), l[4]) : l for l in m.links]
    return dense_mean(Model(links_, sensors), values_, links, v)
end

# --- 1. the two examples of RQ-011 ------------------------------------------------------------------------

function examples()
    println("the examples of RQ-011, at θ = 1")
    doubler(θ; detach = false) = begin
        b = GraphBuilder(); variable!(b, :u); variable!(b, :y)
        factor!(b, :new, LinearConstraintFactor((u = 1,), 1; noise = 0.1)); connect!(b, :new, :u, :u; detach)
        factor!(b, :host, GaussianFactor(1 => 1; noise = 0.1)); connect!(b, :host, :x, :u); connect!(b, :host, :y, :y)
        g = build(b); ps = (new = (A = (u = ones(1, 1),), c = [θ]), host = (A = fill(2.0, 1, 1), b = [0.0]))
        _, _, _, s = infer!(g, tree_schedule(g), ps, blank(ps))
        mean_of(s, g, :y)^2 / 2
    end
    d, z = ForwardDiff.derivative(doubler, 1.0), ForwardDiff.derivative(θ -> doubler(θ; detach = true), 1.0)
    @printf("  frozen doubler, loss y²/2:       derivative %.6f, wire detached %.6f\n", d, z)
    @assert d ≈ 4 && z == 0 && doubler(1.0) == doubler(1.0; detach = true)
    # ((u - x)² + u²)/2 + (x - θ)²/2: the interior u by message passing, and held at its old value
    boundary(θ) = begin
        b = GraphBuilder(); variable!(b, :u); variable!(b, :x)
        factor!(b, :old, GaussianPrior(:x, 0.0, 1.0)); connect!(b, :old, :x, :u)
        factor!(b, :host, GaussianFactor(1 => 1; noise = 1.0)); connect!(b, :host, :x, :u); connect!(b, :host, :y, :x)
        factor!(b, :new, LinearConstraintFactor((x = 1,), 1; noise = 1.0)); connect!(b, :new, :x, :x)
        g = build(b); ps = (old = (;), host = (A = ones(1, 1), b = [0.0]), new = (A = (x = ones(1, 1),), c = [θ]))
        _, _, _, s = infer!(g, tree_schedule(g), ps, blank(ps))
        mean_of(s, g, :x)
    end
    d = ForwardDiff.derivative(boundary, 1.0); stale = 1 / 3          # u* = x*/2 = 1/3 at θ = 1
    held = ForwardDiff.derivative(θ -> (stale + θ) / 2, 1.0)
    @printf("  quadratic boundary: x* = %.6f, derivative %.6f, with the interior held %.6f\n", boundary(1.0), d, held)
    @assert boundary(1.0) ≈ 2 / 3 && d ≈ 2 / 3 && held ≈ 1 / 2 && (stale + 1) / 2 ≈ boundary(1.0)
    # a loop, read on the new side of the cut: x, y ~ N(0, 1), y = x + ε, and the new link y = x + b + ε′ with its wire to x cut
    m = Model([(:old, :x, :y, 1.0), (:new, :x, :y, 1.0)], [(:x, 1.0), (:y, 1.0)]); record = [0.0, 0.0]
    links(b) = (old = weights([1.0, 0.0]), new = weights([1.0, b]))
    read_(cut) = (g = graph(m, record; new = :new, cut); ForwardDiff.derivative(b -> first(predict(m, g, parameters(m, links(b)), :y)), 0.0))
    d, z = read_(()), read_((:x,))
    g = graph(m, record); _, s = predict(m, g, parameters(m, links(0.0)), :y)
    @printf("  two links in a loop:             derivative %.6f, wire to x cut %.6f\n", d, z)
    @assert d ≈ 1 / 5 && only(central(b -> dense_mean(m, record, links(only(b)), :y), [0.0])) ≈ d
    @assert isapprox(z, only(central(b -> cut_mean(m, g, s, record, links(only(b)), :new, (:x,), :y), [0.0])); rtol = 1e-6) && abs(z - d) > 0.05
end

# --- the three edits --------------------------------------------------------------------------------------

const TRUTH = (host = [0.9, 1.1, 0.8, 1.05], input = [1.2, 0.5], output = [0.7, -0.6], long = [0.8, 0.9])

"""
A host x_1 → … → x_n and three edits: a link x_n → out read at `out`, a link in → x_1 read at the far end x_n, and a
second path x_1 → x_n read at x_{n-1}. Returns (name, model, readout) per edit, with the sensors that go with it.
"""
function edits(n)
    x(i) = Symbol(:x, i)
    links = [(Symbol(:h, i), x(i), x(i + 1), 0.05) for i in 1:n-1]
    sensors = [(x(1), 1.0), (x(n), 1.0)]
    out = [links; (:output, x(n), :out, 0.05)]; in_ = [out; (:input, :in, x(1), 0.05)]
    return [(:output, Model(out, sensors), :out), (:input, Model(in_, [sensors; (:in, 0.05)]), x(n)),
        (:long, Model([in_; (:long, x(1), x(n), 0.05)], [sensors; (:in, 0.05)]), x(n - 1))]
end
truth(m, n) = NamedTuple(l[1] => (haskey(TRUTH, l[1]) ? weights(TRUTH[l[1]]) : (i = parse(Int, string(l[1])[2:end]); weights([TRUTH.host[mod1(i, 4)], 0.1]))) for l in m.links)
"Sensor values and the value of the readout, sampled from the model with the true parameters."
function records(rng, m, n, v, count)
    ps = truth(m, n); vs = states(m)
    # broad N(0, 4) on every state makes the sampling distribution proper
    Λ, h, _ = joint(Model(m.links, [(w, 4.0) for w in vs]), zeros(length(vs)), ps)
    F = cholesky(Symmetric(Λ)); μ = F \ h
    return map(1:count) do _
        z = μ + F.U \ randn(rng, length(vs)); value(w) = z[findfirst(==(w), vs)]
        ([value(w) + sqrt(r) * randn(rng) for (w, r) in m.sensors], value(v))
    end
end

"Tasks whose message changes with the parameters of `new`, those the readout depends on, and both; and all tasks."
function carrying(m, g, new, v; cut = ())
    ts = all_tasks(g); id = Dict((t.edge, t.kind) => i for (i, t) in enumerate(ts))
    edges_of(field, k) = [i for (i, e) in enumerate(g.edges) if getfield(e, field) == k]
    reads = map(ts) do t
        e = g.edges[t.edge]
        others, kind = t.kind === :to_variable ? (edges_of(:factor, e.factor), :to_factor) : (edges_of(:variable, e.variable), :to_variable)
        [id[(i, kind)] for i in others if i != t.edge && haskey(id, (i, kind))]
    end
    closure(start, next) = (seen = Set(start); todo = collect(start); while !isempty(todo); for j in next(pop!(todo)); j in seen || (push!(seen, j); push!(todo, j)); end; end; seen)
    blocked(i) = g.edges[ts[i].edge].detach
    starts = [i for (i, t) in enumerate(ts) if t.kind === :to_variable && g.factors[g.edges[t.edge].factor].name === new && !blocked(i)]
    down = closure(starts, i -> [j for j in eachindex(ts) if i in reads[j] && !blocked(j)])
    var = findfirst(w -> w.name === v, g.variables)
    up = closure([i for (i, t) in enumerate(ts) if t.kind === :to_variable && g.edges[t.edge].variable == var], i -> reads[i])
    return length(down), length(up), length(intersect(down, up)), length(ts)
end

function prediction(n, steps)
    rng = Xoshiro(25); trained = truth(first(edits(n))[2], n)           # the host starts at its true parameters
    trained = Base.structdiff(trained, NamedTuple{(:output,)})
    println("\nprediction loss, host of ", n, " states: gradient of the new (A, b), relative error against central differences")
    for (new, m, v) in edits(n)
        link = only(l for l in m.links if l[1] === new)
        train, held = records(rng, m, n, v, SMOKE ? 4 : 16), records(rng, m, n, v, 1000)
        ps(θ) = parameters(m, merge(trained, NamedTuple{(new,)}((weights(θ),))))
        links(θ) = merge(trained, NamedTuple{(new,)}((weights(θ),)))
        θ0 = [0.3, 0.0]
        host = link[2] === :in ? (link[3],) : link[3] === :out ? (link[2],) : (link[2], link[3])
        whole, detached, open_ = ([graph(m, r; new, kw...) for (r, _) in train] for kw in ((;), (; cut = host), (; new = nothing)))
        ys = last.(train)
        fit(q, gs; kw...) = sum(map((g, y) -> (first(predict(m, g, q, v; kw...)) - y)^2, gs, ys)) / 2length(ys)
        loss(θ, gs = whole; kw...) = fit(ps(θ), gs; kw...)
        dense(θ, data) = sum((dense_mean(m, r, links(θ), v) - y)^2 for (r, y) in data) / 2length(data)
        reference = central(loss, θ0)
        println("  ", new, ": ", link[2], " → ", link[3], ", read at ", v, istree(m) ? "" : " (a loop: converged sweeps)")
        @assert isapprox(loss(θ0), dense(θ0, train); rtol = 1e-9) && rel(reference, central(θ -> dense(θ, train), θ0)) < 1e-6
        all_ = SMOKE && new !== :output ? nothing : Zygote.gradient(q -> fit(q, open_), ps(θ0))[1][new]       # slow to compile
        cs = [(compress(m, r, links(θ0), new, v), y) for (r, y) in train]
        small(θ) = sum((compressed_mean(c, θ, v) - y)^2 for (c, y) in cs) / 2length(cs)
        arms = [("all parameters (Zygote)", θ -> [only(all_.A), only(all_.b)]),
            ("new only", θ -> forward(loss, θ)), ("host wire detached", θ -> forward(q -> loss(q, detached), θ)),
            ("host eliminated", θ -> forward(small, θ))]
        all_ === nothing && popfirst!(arms)
        for (what, f) in arms
            grad = f(θ0); e = rel(grad, reference)
            @printf("    %-26s %.1e\n", what, e)
            # a detached leaf has the full gradient; the other two readouts lie behind the cut
            @assert what == "host wire detached" && new !== :output ? iszero(grad) : e < 1e-6
        end
        one_by_one(gs) = [first(predict(m, g, ps(θ0), v)) for g in gs]
        @assert one_by_one(whole) == one_by_one(detached)
        @assert isapprox(small(θ0), loss(θ0); rtol = 1e-9)
        if !istree(m)
            for wire in host
                gs = [graph(m, r; new, cut = (wire,)) for (r, _) in train]
                stores = [last(predict(m, g, ps(θ0), v)) for g in gs]
                oracle(θ) = sum((cut_mean(m, g, s, r, links(θ), new, (wire,), v) - y)^2 for (g, s, (r, y)) in zip(gs, stores, train)) / 2length(train)
                grad, own = forward(q -> loss(q, gs), θ0), central(oracle, θ0)
                @printf("    only the wire to %-10s%.1e, against the oracle with constant messages %.1e\n", string(wire, " cut"), rel(grad, reference), rel(grad, own))
                @assert rel(grad, own) < 1e-6 && rel(grad, reference) > 1e-2 && one_by_one(gs) == one_by_one(whole)
            end
            for sweeps in (2, 4, 8, 16)
                short, own = forward(q -> loss(q; sweeps), θ0), central(q -> loss(q; sweeps), θ0)
                if iszero(short)
                    @assert iszero(own)
                    @printf("    replay of %2d sweeps         gradient 0, as its own differences: the parameters have not reached the readout\n", sweeps)
                else
                    @assert rel(short, own) < 1e-6
                    @printf("    replay of %2d sweeps         %.1e, against its own differences %.1e\n", sweeps, rel(short, reference), rel(short, own))
                end
            end
        end
        down, up, both, total = carrying(m, graph(m, train[1][1]; new), new, v)
        cutdown = carrying(m, graph(m, train[1][1]; new, cut = host), new, v)[3]
        println("    message updates per sweep: ", total, "; read by the loss ", up, ", changed by the new factor ", down, ", both ", both, "; both after detaching ", cutdown)
        final = Dict{String,Vector{Float64}}()
        for (what, f) in arms[end-2:end]
            θ = copy(θ0)
            for _ in 1:steps
                θ -= 0.3f(θ)
            end
            final[what] = θ
            @printf("    trained, %-20s held-out loss %.4f\n", what, dense(θ, held))
        end
        @printf("    %-29s %.4f before, %.4f at the generating parameters\n", "", dense(θ0, held), dense(TRUTH[new], held))
        @assert isapprox(final["new only"], final["host eliminated"]; rtol = 1e-6)
        trained = links(final["new only"])
    end
end

# --- 3. the free energy -----------------------------------------------------------------------------------

bethe_at(m, g, p) = first(scalar_free_energy(last(predict(m, g, p, :x1)), g, p, blank(p)))

function free_energies(n, steps)
    println("\nfree energy, host of ", n, " states: gradient of the new (A, b), one record")
    links = truth(last(edits(n))[2], n)
    for (new, plain, _) in (SMOKE ? edits(n)[2:2] : edits(n))
        # without a sensor on it the leaf `out` integrates to 1, and the evidence does not depend on its factor
        m = Model(plain.links, [(:out, 0.1); plain.sensors])
        record = [0.5, 0.8, -0.4, 0.3][1:length(m.sensors)]
        use = NamedTuple(l[1] => links[l[1]] for l in m.links); θ0 = [0.3, 0.0]
        ps(θ) = parameters(m, merge(use, NamedTuple{(new,)}((weights(θ),))))
        plain_graph = graph(m, record)
        bethe(θ) = bethe_at(m, plain_graph, ps(θ))
        exact(θ) = evidence(m, record, merge(use, NamedTuple{(new,)}((weights(θ),))))
        reference = central(bethe, θ0); p = ps(θ0)
        link = only(l for l in m.links if l[1] === new)
        println("  ", new, istree(m) ? "" : @sprintf(" (a loop: the reference is the Bethe free energy; the gradient of -log p is %.1e away)", rel(central(exact, θ0), reference)))
        istree(m) && @assert bethe(θ0) ≈ exact(θ0) && rel(reference, central(exact, θ0)) < 1e-6
        for (what, kw, options) in (("at the fixed point", (;), (;)), ("  wires detached", (; cut = link[2:3]), (;)),
                ("implicit adjoint", (; coupling = ExactCoupling()), (; adjoint = :implicit)),
                ("replay, converged", (; coupling = ExactCoupling()), (; nsweeps = istree(m) ? 1 : 200)),
                ("  wires detached", (; coupling = ExactCoupling(), cut = link[2:3]), (; nsweeps = istree(m) ? 1 : 200)))
            g = graph(m, record; new, kw...); _, s = predict(m, g, p, :x1)
            grad = isempty(options) ? free_energy_gradient(s, g, p, blank(p); ad = AutoForwardDiff()) :
                free_energy_gradient(s, g, p, blank(p); ad = AutoForwardDiff(), schedule = schedule_of(m, g), options...)
            e = rel(flat(grad[new]), reference)
            @assert all(k -> k === new || all(iszero, flat(grad[k])), keys(grad))
            @printf("    %-28s %.1e\n", what, e)
            @assert e < 1e-6
        end
        open_ = graph(m, record; new, coupling = ExactCoupling())
        for nsweeps in (1, 3, 6, 12)
            grad = try
                free_energy_gradient(MessageStore(open_), open_, p, blank(p); ad = AutoForwardDiff(), schedule = flooding_schedule(open_), nsweeps)[new]
            catch e
                e isa ArgumentError && occursin("needs a proper belief", e.msg) || rethrow()
                nothing
            end
            # the value of the same replay
            replayed(θ) = (q = ps(θ); t = last(infer!(open_, flooding_schedule(open_), q, blank(q); maxsweeps = nsweeps, tol = 0.0)); first(scalar_free_energy(t, open_, q, blank(q))))
            text = if grad === nothing
                "refused: a belief is still improper"
            else
                own = central(replayed, θ0); @assert rel(flat(grad), own) < 1e-6
                @sprintf("%.1e, against its own differences %.1e", rel(flat(grad), reference), rel(flat(grad), own))
            end
            @printf("    replay of %2d flooding sweeps %s\n", nsweeps, text)
        end
        q = p; g = graph(m, record; new); before = deepcopy(p)
        os = nothing; start = bethe(θ0)
        for _ in 1:steps
            _, s = predict(m, g, q, :x1)
            q, _, os = parameter_step(s, g, q, blank(q); ad = AutoForwardDiff(), rule = GradientDescent(0.02), optimiser_state = os)
        end
        @assert all(k -> isequal(q[k], before[k]) == (k !== new), keys(before))
        @printf("    %d steps with a frozen host: %.4f → %.4f, old parameters bitwise unchanged\n", steps, start, bethe(flat(q[new])))
    end
end

# --- 4. work ------------------------------------------------------------------------------------------------

best(f; times = SMOKE ? 1 : 5) = (f(); GC.gc(); (minimum(@elapsed(f()) for _ in 1:times), @allocated f()))
function work(sizes)
    println("\nwork for one gradient, one record: milliseconds and MiB")
    @printf("  %6s %-7s %15s", "states", "edit", "updates (both)")
    names_ = ("inference", "Zygote, all", "Zygote, new", "Forward, new", "eliminate once", "eliminated", "free energy", "same, frozen")
    foreach(k -> @printf(" %17s", k), names_); println()
    for n in sizes, (new, m, v) in edits(n)[(SMOKE ? 2 : 1):2]
        links = truth(m, n); record = [0.8, -0.4, 0.3][1:length(m.sensors)]; θ0 = [0.3, 0.0]
        base = parameters(m, links); ps(θ) = merge(base, NamedTuple{(new,)}((weights(θ),)))
        g, open_ = graph(m, record; new), graph(m, record); p = ps(θ0)
        loss(q) = first(predict(m, g, q, v))^2 / 2
        _, s = predict(m, g, p, v); c = compress(m, record, links, new, v)
        _, _, both, total = carrying(m, g, new, v)
        @printf("  %6d %-7s %15s", n, new, "$total ($both)")
        for f in (() -> loss(p), () -> Zygote.gradient(loss, p), () -> Zygote.gradient(θ -> loss(ps(θ)), θ0), () -> forward(θ -> loss(ps(θ)), θ0),
                () -> compress(m, record, links, new, v), () -> forward(θ -> compressed_mean(c, θ, v)^2 / 2, θ0),
                () -> free_energy_gradient(s, open_, p, blank(p); ad = AutoForwardDiff()), () -> free_energy_gradient(s, g, p, blank(p); ad = AutoForwardDiff()))
            t, bytes = best(f)
            @printf(" %8.3f %8.3f", 1e3t, bytes / 2^20)
        end
        println()
    end
end

function main()
    part(name) = isempty(ARGS) || name in ARGS
    part("examples") && examples()
    part("prediction") && prediction(SMOKE ? 3 : 5, SMOKE ? 5 : 60)
    part("evidence") && free_energies(SMOKE ? 3 : 5, SMOKE ? 5 : 40)
    part("work") && work(SMOKE ? (4,) : (4, 16, 64))
    return nothing
end

main()
