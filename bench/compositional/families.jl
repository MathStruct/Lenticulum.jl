# The families of the compositional benchmark (`PROTOCOL.md`): instances, methods, and what each method answers.

const SEEDS = SMOKE ? 2 : 10
const SWEEPS = SMOKE ? 200 : 1000
const TOL = 1e-10
const TOLERANCE = Ref(TOL)          # of the iterative methods; the Float32 families set 1e-5
rng_of(i) = Xoshiro(1000 + i)
claim_of(rep) = rep.exact ? :exact : rep.converged ? :converged : :none
sd_of(b) = sqrt.(max.(diag(belief_cov(b)), 0))

"Every method on every instance, in one order; each method first runs once on `warmup` so that compilation is not measured."
function sweep_family(family, instances, methods; warmup = first(instances), exact = 1e-6)
    for (_, f) in methods
        try; Logging.with_logger(() -> f(warmup.data), Warnings(String[])); catch; end
    end
    return [keep(run_row(family, x.case, x.seed, name, () -> f(x.data), x.ref; exact)) for x in instances for (name, f) in methods]
end

# ── chain, singular, clamp ───────────────────────────────────────────────────────────────────────────────

function chain_answer(d; schedule = tree_schedule, kw...)
    g, ps, st = Chains.ssm_lenticulum_graph(d.m; d.seen)
    marg, rep, _, s = infer!(g, schedule(g), ps, st; kw...)
    b = [marg[Symbol(:x, t)] for t in 0:d.m.T]
    return answer(; mean = reduce(hcat, belief_mean.(b)), sd = reduce(hcat, sd_of.(b)), logz = -first(scalar_free_energy(s, g, ps, st)),
                  claim = claim_of(rep), rep.converged, rep.sweeps, detail = rep.exact ? "" : rep.reason)
end
function chain_flooding(d)
    # a message crosses one factor in two sweeps, and has to go through the chain: the cost grows like T^2
    d.m.T >= 100 && d.seed > 2 && throw(Skip("only two seeds: several seconds a run"))
    2 * d.m.T > SWEEPS && throw(Skip("information needs at least $(2 * d.m.T) sweeps, the limit is $SWEEPS"))
    chain_answer(d; schedule = flooding_schedule, maxsweeps = SWEEPS, tol = TOLERANCE[])
end
columns_sd(C) = [sqrt(max(C[i, i, k], 0.0)) for i in axes(C, 1), k in axes(C, 3)]
function chain_kalman(d; method)
    (; m, seen) = d
    E = eltype(m.A)
    H = zeros(E, 1, 2, m.T + 1); foreach(t -> seen[t] && (H[:, :, t+1] = m.H), 1:m.T)
    y = zeros(E, 1, m.T + 1); foreach(t -> seen[t] && (y[1, t+1] = m.ys[t][1]), 1:m.T)
    r = kalman_smoother(; m.A, m.Q, H, m.R, y, m0 = m.μ0, m.P0, method)
    # the steps without a sensor count the density of y = 0 under N(0, R)
    unseen = m.T + 1 - count(seen)
    return answer(; r.mean, sd = columns_sd(r.cov), logz = r.logZ + unseen * log(2π * m.R[1]) / 2, claim = :exact)
end
function chain_potential(d)
    (; m, seen) = d
    E = eltype(m.A)
    p = chain_potentials(m.A, zeros(E, 2), m.Q; m.H, m.R, y = zeros(E, 1, m.T + 1), m0 = m.μ0, m.P0)
    Λ, η = zeros(E, 2, 2, m.T + 1), zeros(E, 2, m.T + 1)
    Λ[:, :, 1] = inv(m.P0); η[:, 1] = m.P0 \ m.μ0
    logc = p.logc + (m.T + 1) * log(2π * m.R[1]) / 2
    for t in findall(seen)
        Λ[:, :, t+1] = m.H' * m.H / m.R[1]; η[:, t+1] = m.H' * m.ys[t] / m.R[1]
        logc -= (m.ys[t][1]^2 / m.R[1] + log(2π * m.R[1])) / 2
    end
    r = smooth_chain(p.J, p.h, Λ, η)
    return answer(; r.mean, sd = columns_sd(r.cov), logz = r.logZ + logc, claim = :exact)
end
"The joint precision matrix of the whole chain, factorised densely in Float64."
function chain_dense(d)
    (; m, seen) = d
    N = 2 * (m.T + 1); at(t) = 2t+1:2t+2
    E = eltype(m.A)
    J, h = zeros(E, N, N), zeros(E, N)
    Pi, Qi = inv(m.P0), inv(m.Q)
    J[at(0), at(0)] += Pi; h[at(0)] += Pi * m.μ0
    c = dot(m.μ0, Pi, m.μ0) + logdet(2π * m.P0) + m.T * logdet(2π * m.Q)
    for t in 1:m.T
        G = [-m.A Matrix{E}(I, 2, 2)]; r = [at(t - 1); at(t)]
        J[r, r] += G' * Qi * G
        seen[t] || continue
        J[at(t), at(t)] += m.H' * m.H / m.R[1]; h[at(t)] += m.H' * m.ys[t] / m.R[1]
        c += m.ys[t][1]^2 / m.R[1] + log(2π * m.R[1])
    end
    C = cholesky(Symmetric(J)); μ = C \ h
    return answer(; mean = reshape(μ, 2, :), sd = reshape(sqrt.(diag(inv(C))), 2, :), logz = (dot(h, μ) - logdet(C) + N * log(2π) - c) / 2, claim = :exact)
end
"Each state from the prior of its step and its own sensor."
function chain_local(d)
    (; m, seen) = d
    μ, P = m.μ0, m.P0; means, sds = [μ], [sqrt.(diag(P))]
    for t in 1:m.T
        μ, P = m.A * μ, m.A * P * m.A' + m.Q
        x, V = μ, P
        if seen[t]
            K = P * m.H' / ((m.H*P*m.H')[1] + m.R[1]); x = μ + K[:, 1] * (m.ys[t][1] - (m.H*μ)[1]); V = P - K * m.H * P
        end
        push!(means, x); push!(sds, sqrt.(max.(diag(V), 0.0)))
    end
    return answer(; mean = reduce(hcat, means), sd = reduce(hcat, sds))
end
"A new mask is a new structure, and compiling for T = 1000 takes about a minute."
chain_tree(d) = d.m.T >= 1000 && get(d, :kind, "") == "half" && d.seed > 2 ? throw(Skip("only two seeds: each random mask of T = 1000 is compiled anew")) : chain_answer(d)
const DIRECT = ["tree" => chain_tree, "kalman_smoother" => d -> chain_kalman(d; method = :sequential),
                "kalman_smoother scan" => d -> chain_kalman(d; method = :scan), "smooth_chain" => chain_potential, "dense" => chain_dense]

mask(rng, T, kind) = kind == "all" ? trues(T) : kind == "half" ? BitVector(rand(rng, T) .< 0.5) :
                     kind == "gap" ? BitVector([!(0.1T < t <= 0.9T) for t in 1:T]) : BitVector([t == T for t in 1:T])
function chain_family()
    instances = map(Iterators.product(1:SEEDS, ("all", "half", "gap", "last"), SMOKE ? (10, 40) : (10, 100, 1000))) do (i, kind, T)
        rng = rng_of(i); m = Chains.ssm_data(rng, T); seen = mask(rng, T, kind)
        (; case = "T=$T;mask=$kind", seed = i, data = (; m, seen, seed = i, kind), ref = smoother_reference(m; seen))
    end
    methods = Any[DIRECT...; "flooding" => chain_flooding; "local" => chain_local]
    SMOKE || push!(methods, "RxInfer" => d -> answer(; External.smooth(d.m, d.seen)..., claim = :exact))
    return sweep_family("chain", vec(instances), methods)
end

power(x) = x in (1, 10) ? string(Int(x)) : @sprintf("1e%d", round(Int, log10(x)))
function singular_family()
    levels = (1.0, 1e-6, 1e-12); T = SMOKE ? 5 : 20
    instances = map(Iterators.product(1:SEEDS, levels, levels, (1.0, 1e12))) do (i, r, q, p)
        m = Chains.ssm_data(rng_of(i), T; q, r, p); seen = trues(T)
        (; case = "motion=$(power(q));sensor=$(power(r));prior=$(power(p))", seed = i, data = (; m, seen), ref = smoother_reference(m))
    end
    return sweep_family("singular", vec(instances), DIRECT)
end

"The chain with its position at step `at` clamped to each of `values`, by an exact constraint or by one with noise."
function clamp_answer(d; noise)
    g, ps, st = Chains.ssm_lenticulum_graph(d.m)
    b = GraphBuilder(g); position = (A = (x = [1.0 0.0],),)
    names = Symbol.(:clamp, eachindex(d.values))
    for n in names
        factor!(b, n, noise == 0 ? HardConstraintFactor((x = 2,), 1) : LinearConstraintFactor((x = 2,), 1; noise)); connect!(b, n, :x, Symbol(:x, d.at))
    end
    g = validate(build(b))
    ps = merge(ps, NamedTuple(n => merge(position, (c = [v],)) for (n, v) in zip(names, d.values)))
    st = merge(st, NamedTuple(n => (;) for n in names))
    marg, rep, _, s = infer!(g, tree_schedule(g), ps, st)
    x = [marg[Symbol(:x, t)] for t in 0:d.m.T]
    # the free energy can be refused where the marginals are not; then the marginals are the answer
    logz, why = try -first(scalar_free_energy(s, g, ps, st)), "" catch e; e isa ArgumentError || rethrow(); NaN, "free energy refused: " * sprint(showerror, e) end
    return answer(; mean = reduce(hcat, belief_mean.(x)), sd = reduce(hcat, sd_of.(x)), logz, claim = claim_of(rep), rep.converged, rep.sweeps, detail = rep.exact ? why : rep.reason * why)
end
function clamp_family()
    T = SMOKE ? 5 : 20; at = T ÷ 2
    instances = map(Iterators.product(1:SEEDS, ("once", "0", "1e-6", "1"))) do (i, δ)
        m = Chains.ssm_data(rng_of(i), T); v = m.ys[at][1] + 0.5
        values = δ == "once" ? [v] : [v, v + parse(Float64, δ)]
        ref = smoother_reference(m; clamps = [(at, u) for u in values])
        δ == "0" && (ref = merge(ref, (logz = NaN,)))       # the density of the second clamp given the first is infinite
        (; case = δ == "once" ? "clamps=1" : "clamps=2;difference=$δ", seed = i, data = (; m, at, values), ref)
    end
    return sweep_family("clamp", vec(instances), ["hard" => d -> clamp_answer(d; noise = 0), "soft" => d -> clamp_answer(d; noise = 1e-8)])
end

# ── grids: width, wide, edits ────────────────────────────────────────────────────────────────────────────

function graph_answer(g, ps, st, schedule; kw...)
    marg, rep, _, s = infer!(g, schedule(g), ps, st; maxsweeps = SWEEPS, tol = TOLERANCE[], kw...)
    return read_graph(g, ps, st, s, rep)
end
function read_graph(g, ps, st, s, rep)
    b = [marginal(s, g, v) for v in 1:nvariables(g)]
    return answer(; mean = [belief_mean(x)[1] for x in b], sd = [sd_of(x)[1] for x in b], logz = -first(scalar_free_energy(s, g, ps, st)),
                  claim = claim_of(rep), rep.converged, rep.sweeps, detail = rep.converged ? "" : @sprintf("%s, residual %.1e", rep.reason, rep.residual))
end
"All factors but one prior in one cluster node, which is exact elimination."
function graph_cluster(g, ps, st)
    outside = findfirst(f -> f.factor isa GaussianPrior, g.factors)
    gc = cluster(g, :all, [f.name for f in g.factors if f.id != outside])
    pc = cluster_parameters(gc, ps)
    _, rep, _, s = infer!(gc, tree_schedule(gc), pc, (;))
    b = [cluster_marginal(s, gc, :all, v.name, pc) for v in g.variables]
    return answer(; mean = [belief_mean(x)[1] for x in b], sd = [sd_of(x)[1] for x in b], logz = -first(scalar_free_energy(s, gc, pc, (;))),
                  claim = claim_of(rep), rep.converged, rep.sweeps, detail = rep.exact ? "" : rep.reason)
end
"The element type of the numbers a graph of priors and linear constraints holds."
graph_eltype(g) = eltype(first(x.factor for x in g.factors if x.factor isa GaussianPrior).μ)
graph_dense((g, ps, st)) = answer(; joint_solve(nvariables(g), equations(g, ps), graph_eltype(g))..., claim = :exact)
"Each variable from the equations that contain it alone."
function graph_local((g, ps, st))
    own = [(a, b, v) for (a, b, v) in equations(g, ps) if length(a) == 1]
    r = joint_solve(nvariables(g), own, graph_eltype(g))
    return answer(; r.mean, r.sd)
end
spanning(g) = spanning_tree_schedule(g)
const LOOPY = ["flooding" => ((g, ps, st),) -> graph_answer(g, ps, st, flooding_schedule),
               "flooding+damping" => ((g, ps, st),) -> graph_answer(g, ps, st, flooding_schedule; damping = 0.5),
               "spanning" => ((g, ps, st),) -> graph_answer(g, ps, st, spanning),
               "spanning+anderson" => ((g, ps, st),) -> graph_answer(g, ps, st, g -> AndersonSchedule(spanning(g); m = 3)),
               "residual" => ((g, ps, st),) -> graph_answer(g, ps, st, _ -> ResidualSchedule()),
               "cluster" => x -> graph_cluster(x...), "dense" => graph_dense, "local" => graph_local]

function width_family()
    instances = map(Iterators.product(1:SEEDS, (1.0, 1e2, 1e4), SMOKE ? (2, 4) : (2, 4, 8, 12))) do (i, pv, n)
        n == 12 && i > 2 && return nothing           # half a minute for one instance
        g, ps, st, = Wide.grid_graph(n, pv; seed = 1000 + i)
        (; case = "n=$n;prior=$(power(pv))", seed = i, data = (g, ps, st), ref = joint_solve(n^2, equations(g, ps)))
    end
    return sweep_family("width", filter(!isnothing, vec(instances)), LOOPY)
end
function wide_family()
    data = Wide.wide_graph(); g, ps, = data
    return sweep_family("wide", [(; case = "factors of three", seed = 0, data, ref = joint_solve(4, equations(g, ps)))], LOOPY)
end

scalar_link(q) = LinearConstraintFactor((a = 1, b = 1), 1; noise = fill(q, 1, 1))
"One random edit: the graph after it, from the graph before. Returns (before, after), each (g, ps, st)."
function edited(rng, kind, n, pv; seed)
    g, ps, st, = Wide.grid_graph(n, pv; seed)
    node() = Symbol(:x, rand(rng, 1:n), :_, rand(rng, 1:n))
    link(q = 1.0) = (A = (a = ones(1, 1), b = -ones(1, 1)), c = [0.0])
    with(b, ps, st) = (new = validate(build(b)); k = Tuple(f.name for f in new.factors); (new, NamedTuple{k}(ps), NamedTuple{k}(st)))
    function sensor()
        b = GraphBuilder(g); factor!(b, :sensor, GaussianPrior(:x, [3randn(rng)], fill(0.1, 1, 1))); connect!(b, :sensor, :x, node())
        with(b, merge(ps, (sensor = (;),)), merge(st, (sensor = (;),)))
    end
    kind == "add sensor" && return (g, ps, st), sensor()
    kind == "remove sensor" && return sensor(), (g, ps, st)
    some = rand(rng, [f.name for f in g.factors if f.factor isa LinearConstraintFactor]); b = GraphBuilder(g)
    if kind == "strengthen link"
        replace_factor!(b, some, scalar_link(0.01))
    elseif kind == "remove link"
        remove_factor!(b, some)
    else                                              # between two opposite corners
        factor!(b, :long, scalar_link(1.0)); connect!(b, :long, :a, :x1_1); connect!(b, :long, :b, Symbol(:x, n, :_, n))
        return (g, ps, st), with(b, merge(ps, (long = link(),)), merge(st, (long = (;),)))
    end
    return (g, ps, st), with(b, ps, st)
end
function edits_family()
    n = SMOKE ? 3 : 6
    kinds = ("add sensor", "remove sensor", "strengthen link", "remove link", "close long loop")
    instances = map(Iterators.product(1:SEEDS, SMOKE ? (1.0, 1e2) : (1.0, 10.0, 1e2), kinds)) do (i, pv, kind)
        pv == 1e2 && i > 2 && return nothing         # the start takes more than 5,000 sweeps
        before, after = edited(rng_of(i), kind, n, pv; seed = 1000 + i)
        g, ps, st = before
        _, rep, _, store = infer!(g, flooding_schedule(g), ps, st; maxsweeps = 10_000, tol = TOLERANCE[])    # not measured
        stale = joint_solve(n^2, equations(g, ps), Float64)
        (; case = "edit=$kind;prior=$(power(pv))", seed = i, data = (; before, after, store, stale, started = rep.converged), ref = joint_solve(n^2, equations(after[1], after[2])))
    end
    function warm(d)
        d.started || throw(Skip("the messages before the edit did not converge in 10,000 sweeps"))
        g, ps, st = d.after
        s = transfer(d.store, d.before[1], g)
        rep, _ = propagate!(s, g, flooding_schedule(g), ps, st; maxsweeps = SWEEPS, tol = TOLERANCE[])
        return read_graph(g, ps, st, s, rep)
    end
    return sweep_family("edits", filter(!isnothing, vec(instances)), ["fresh" => d -> graph_answer(d.after..., flooding_schedule), "warm" => warm,
                                                  "dense" => d -> graph_dense(d.after), "stale" => d -> answer(; d.stale...)])
end

# ── switching: rare × conflicting ────────────────────────────────────────────────────────────────────────

"""
The switching chain `c` as a graph: x_t with its sensor as a prior factor, s_t with tables. The last sensor is a relation to an
observed variable, so that something other than a belief is left outside when everything is clustered.
"""
function switching_graph(c, ::Type{E} = Float64) where {E}
    n = length(c.y); b = GraphBuilder(); ps = Dict{Symbol,Any}()
    foreach(t -> variable!(b, Symbol(:x, t), 1), 1:n); foreach(t -> variable!(b, Symbol(:s, t), 2), 1:n-1)
    add!(name, f, edges, p = (;)) = (factor!(b, name, f); foreach(((ch, v),) -> connect!(b, name, ch, v), edges); ps[name] = p)
    add!(:start, GaussianPrior(:x, E[c.m], fill(E(c.v), 1, 1)), [(:x, :x1)])
    foreach(t -> add!(Symbol(:sensor, t), GaussianPrior(:x, E[c.y[t]], fill(E(c.r), 1, 1)), [(:x, Symbol(:x, t))]), 1:n-1)
    variable!(b, :y, 1); factor!(b, :data, DataFactor(:v, E[c.y[n]])); connect!(b, :data, :v, :y; direction = Emitting()); ps[:data] = (;)
    add!(Symbol(:sensor, n), LinearConstraintFactor((x = 1, y = 1), 1; noise = fill(E(c.r), 1, 1)), [(:x, Symbol(:x, n)), (:y, :y)],
         (A = (x = ones(E, 1, 1), y = -ones(E, 1, 1)), c = E[0]))
    add!(:first, TableFactor((k = 2,), E.(log.(c.first))), [(:k, :s1)])
    foreach(t -> add!(Symbol(:table, t), TableFactor((k = 2, l = 2), E.(log.(c.P))), [(:k, Symbol(:s, t)), (:l, Symbol(:s, t + 1))]), 1:n-2)
    for t in 1:n-1                                     # x_{t+1} = a_s x_t + b_s + noise of variance q_s
        f = RegimeFactor((x = 1, y = 1), 2, 1; switch = :s, noise = [fill(E(q), 1, 1) for q in c.q])
        add!(Symbol(:step, t), f, [(:x, Symbol(:x, t)), (:y, Symbol(:x, t + 1)), (:s, Symbol(:s, t))],
             (A = (x = reshape(E.(-c.a), 1, 1, 2), y = ones(E, 1, 1, 2)), b = reshape(E.(c.b), 1, 2), logw = zeros(E, 2)))
    end
    g = validate(build(b)); names = Tuple(f.name for f in g.factors)
    return g, NamedTuple{names}(Tuple(ps[k] for k in names)), NamedTuple{names}(map(_ -> (;), names))
end
moments(b) = b isa GaussianBelief ? b : moment_match(b)
function read_switching(find, n; kw...)
    x = [moments(find(Symbol(:x, t))) for t in 1:n]
    prob = [probabilities(find(Symbol(:s, t)))[1] for t in 1:n-1]
    return answer(; mean = [belief_mean(b)[1] for b in x], sd = [sd_of(b)[1] for b in x], prob, kw...)
end
"The groups of factors named in `groups` as cluster nodes; the first form of all is one exact cluster."
function switching_cluster(c; width = nothing, graph = switching_graph(c))
    g, ps, st = graph; n = length(c.y)
    if width === nothing
        gc = cluster(g, :all, [f.name for f in g.factors if f.name !== :data]); pc = cluster_parameters(gc, ps)
        _, rep, _, s = infer!(gc, tree_schedule(gc), pc, (;))
        # the switch of each step carries the weight 1/2 in its RegimeFactor
        logz = -first(scalar_free_energy(s, gc, pc, (;))) + (n - 1) * log(2)
        return read_switching(v -> cluster_marginal(s, gc, :all, v, pc), n; logz, claim = claim_of(rep), rep.converged, rep.sweeps)
    end
    groups = [Symbol(:window, k) => [[Symbol(:step, t) for t in ts]; [Symbol(:table, t) for t in ts if t <= n - 2]; [Symbol(:sensor, t + 1) for t in ts]]
              for (k, ts) in enumerate(Iterators.partition(1:n-1, width))]
    gc = cluster(g, groups); pc = cluster_parameters(gc, ps)
    _, rep, _, s = infer!(gc, flooding_schedule(gc), pc, (;); maxsweeps = SWEEPS, tol = TOLERANCE[])
    function find(v)
        haskey(gc.variable_index, v) && return marginal(s, gc, gc.variable_index[v])
        near = [g.factors[g.edges[e].factor].name for e in g.edges_of_variable[g.variable_index[v]]]
        name = first(only(gr for gr in groups if any(in(last(gr)), near)))
        cluster_marginal(s, gc, name, v, pc)
    end
    return read_switching(find, n; claim = claim_of(rep), rep.converged, rep.sweeps, detail = "no log evidence")
end
function switching_loopy(c; damping = 0.0, graph = switching_graph(c))
    g, ps, st = graph
    marg, rep, = infer!(g, flooding_schedule(g), ps, st; maxsweeps = SWEEPS, tol = TOLERANCE[], damping)
    return read_switching(v -> marg[v], length(c.y); claim = claim_of(rep), rep.converged, rep.sweeps, detail = "no log evidence")
end
function switching_elimination(c)
    r = Switches.answers(c, Switches.states_first(length(c.y)))
    return answer(; mean = r.means, logz = r.total, prob = r.switches, claim = :exact, detail = "no standard deviations")
end
function switching_forward(c, B)
    r = Switches.budgeted(c, B)
    return answer(; logz = r.logZ, prob = [fill(NaN, length(c.y) - 2); r.last], detail = "of the switches only the last one")
end
function switching_prior(c)
    p = c.first'; out = Float64[]
    foreach(_ -> (push!(out, p[1]); p = p * c.P), 1:length(c.y)-1)
    return answer(; prob = out)
end
function switching_family()
    n = SMOKE ? 6 : 10
    instances = map(Iterators.product(1:SEEDS, (0.0, 5.0, 20.0), (0.15, 1e-3, 1e-6))) do (i, k, ε)
        c = Switches.instance(rng_of(i), n)
        y = copy(c.y); y[n÷2+1] += k * sqrt(c.r)
        c = Switches.Chain([1 - ε, ε], [1-ε ε; 0.25 0.75], c.m, c.v, c.a, c.b, c.q, y, c.r, c.clamp)
        r = Switches.enumerated(c)
        (; case = "rare=$(ε == 0.15 ? "0.15" : power(ε));outlier=$(Int(k))", seed = i, data = c, ref = (mean = r.means, sd = sqrt.(r.vars), logz = r.logZ, prob = r.switches))
    end
    return sweep_family("switching", vec(instances), ["cluster" => switching_cluster, "windows" => c -> switching_cluster(c; width = 3), "loopy" => switching_loopy,
        "loopy+damping" => c -> switching_loopy(c; damping = 0.5), "elimination" => switching_elimination, "forward B=1" => c -> switching_forward(c, 1),
        "forward B=4" => c -> switching_forward(c, 4), "prior" => switching_prior])
end

# ── fixtures ─────────────────────────────────────────────────────────────────────────────────────────────

function fixtures_family()
    A = Fixtures.Adversarial; suite = A.cases(); rows = Any[]
    for name in sort!(collect(keys(Fixtures.families))), c in suite
        f = Fixtures.families[name]
        first_ = only(A.evaluate(f; suite = [c])); first_.status == :skip && continue
        t = @timed only(A.evaluate(f; suite = [c])); r = t.value
        status, claim, verdict = r.status == :error ? ("error", "none", "wrong") : ("ok", "none", r.status == :pass ? "exact" : "wrong")
        verdict == "exact" && c.atol > 1e-6 && (verdict = "close")
        push!(rows, keep((; family = "fixtures", case = String(c.id), seed = 0, method = name, status, claim, verdict, expected = "answer", err_abs = r.error === missing ? nothing : r.error,
                     time_s = max(t.time - t.compile_time, 0.0), compile_s = t.compile_time, alloc_bytes = t.bytes, detail = oneline("tolerance $(c.atol); " * r.detail))))
    end
    return rows
end

const FAMILIES = ["chain" => chain_family, "singular" => singular_family, "clamp" => clamp_family, "width" => width_family, "wide" => wide_family,
                  "edits" => edits_family, "switching" => switching_family, "fixtures" => fixtures_family,
                  # the second part (`families2.jl`), looked up when run
                  "masks" => () -> masks_family(), "switching_edits" => () -> switching_edits_family(), "sequences" => () -> sequences_family(),
                  "discrete" => () -> discrete_family(), "f32_chain" => () -> f32_chain_family(), "f32_grid" => () -> f32_grid_family(),
                  "f32_switching" => () -> f32_switching_family()]

"What has to hold whatever is measured: exact methods are exact on easy cases, and controls fail."
function check(rows)
    of(family, method, case = "") = [r for r in rows if r.family == family && r.method == method && occursin(case, r.case * "|")]
    for (family, method, case) in (("chain", "tree", "T=10;"), ("chain", "dense", "T=10;"), ("width", "cluster", "n=2;"), ("width", "dense", "n=2;"), ("switching", "cluster", "outlier=0"),
                                   ("switching", "elimination", "outlier=0"), ("singular", "tree", "motion=1;sensor=1;prior=1|"),
                                   ("masks", "dense", ""), ("switching_edits", "cluster", ""), ("sequences", "dense", ""), ("discrete", "cluster", "n=3;"))
        bad = [r for r in of(family, method, case) if r.verdict != "exact"]
        isempty(bad) || error("$method is not exact on an easy case of $family: ", first(bad))
    end
    for (family, method) in (("chain", "local"), ("width", "local"), ("edits", "stale"), ("switching", "prior"),
                             ("masks", "local"), ("switching_edits", "stale"), ("sequences", "stale"), ("discrete", "local"),
                             ("f32_chain", "local"), ("f32_grid", "local"), ("f32_switching", "prior"))
        c = of(family, method); isempty(c) || count(r -> r.verdict == "wrong", c) >= length(c) / 2 || error("the control $method of $family is too good")
    end
    return nothing
end


