# The second part of the compositional benchmark (`PROTOCOL.md`, "Second part"): masks on loopy graphs, edits of switching
# graphs, sequences of many edits, binary grids of growing treewidth, and Float32. Included after `families.jl`.

# ── masks on loopy graphs ────────────────────────────────────────────────────────────────────────────────

"Graph, parameters and states after an edit of `b`, with the entries of the factors that are left."
function rebuilt(b, ps, st)
    g = validate(build(b)); k = Tuple(f.name for f in g.factors)
    return g, NamedTuple{k}(map(x -> ps[x], k)), NamedTuple{k}(map(x -> st[x], k))
end

"""
An `n × n` grid of scalar variables: a prior of variance `pv` on each, links x_a − x_b ~ N(0, q), and a sensor of variance `r`
where `seen(i, j)`. With `means`, the priors have random means; else zero.
"""
function sensor_grid(rng, n; pv, q = 0.1, r = 0.1, seen, means = false, E = Float64)
    name(i, j) = Symbol(:x, i, :_, j)
    b = GraphBuilder(); ps = Dict{Symbol,Any}()
    for j in 1:n, i in 1:n
        variable!(b, name(i, j), 1)
        u = Symbol(:u, i, :_, j); m = randn(rng); y = (i + j) / n + 0.3randn(rng)      # drawn for every variable, whatever the mask
        factor!(b, u, GaussianPrior(:x, E[means ? m : 0], fill(E(pv), 1, 1))); connect!(b, u, :x, name(i, j)); ps[u] = (;)
        seen(i, j) || continue
        s = Symbol(:y, i, :_, j)
        factor!(b, s, GaussianPrior(:x, E[y], fill(E(r), 1, 1))); connect!(b, s, :x, name(i, j)); ps[s] = (;)
    end
    for j in 1:n, i in 1:n, (di, dj) in ((1, 0), (0, 1))
        (i + di <= n && j + dj <= n) || continue
        f = Symbol(:s, i, :_, j, :_, di)
        factor!(b, f, LinearConstraintFactor((a = 1, b = 1), 1; noise = fill(E(q), 1, 1)))
        connect!(b, f, :a, name(i, j)); connect!(b, f, :b, name(i + di, j + dj))
        ps[f] = (A = (a = ones(E, 1, 1), b = -ones(E, 1, 1)), c = E[0])
    end
    return rebuilt(b, ps, Dict(k => (;) for k in keys(ps)))
end

function grid_mask(rng, n, kind)
    kind == "all" && return (i, j) -> true
    kind == "half" && (M = rand(rng, n, n) .< 0.5; return (i, j) -> M[i, j])
    kind == "hole" && return (i, j) -> !(n ÷ 4 < i <= n - n ÷ 4 && n ÷ 4 < j <= n - n ÷ 4)
    return (i, j) -> i == 1 && j == 1                    # corner
end
function masks_family()
    instances = map(Iterators.product(1:SEEDS, ("all", "half", "hole", "corner"), SMOKE ? (3,) : (4, 8), (1.0, 1e2))) do (i, kind, n, pv)
        rng = rng_of(i); seen = grid_mask(rng, n, kind)
        g, ps, st = sensor_grid(rng, n; pv, seen)
        (; case = "n=$n;prior=$(power(pv));mask=$kind", seed = i, data = (g, ps, st), ref = joint_solve(n^2, equations(g, ps)))
    end
    return sweep_family("masks", vec(instances), LOOPY)
end

# ── edits of switching graphs ────────────────────────────────────────────────────────────────────────────

"""
What an edited switching chain says: `sensors` (step, value) of variance c.r, evidence `hint` = (step, probabilities) on a
switch, and `cut`, a step whose dynamics are removed (0: none).
"""
chain_model(c) = (; sensors = Dict(Symbol(:sensor, t) => (t, c.y[t]) for t in eachindex(c.y)), hint = nothing, cut = 0)
"All switch sequences that `keep`, each with the joint Gaussian of the states. Returns moments, switch probabilities and log evidence."
function sequences_reference(c, model; keep = s -> true)
    n = length(c.y)
    runs = Any[]
    for code in 0:2^(n-1)-1
        s = [1 + (code >> (t - 1)) & 1 for t in 1:n-1]
        keep(s) || continue
        rows = Tuple{Vector{Pair{Int,Float64}},Float64,Float64}[([1 => 1.0], c.m, c.v)]
        foreach(((t, y),) -> push!(rows, ([t => 1.0], y, c.r)), values(model.sensors))
        foreach(t -> t == model.cut || push!(rows, ([t + 1 => 1.0, t => -c.a[s[t]]], c.b[s[t]], c.q[s[t]])), 1:n-1)
        x = joint_solve(n, rows, Float64)
        lw = log(c.first[s[1]]) + sum(t -> log(c.P[s[t], s[t+1]]), 1:n-2; init = 0.0) + x.logz
        model.hint === nothing || (lw += log(model.hint[2][s[model.hint[1]]]))
        push!(runs, (s, x, lw))
    end
    logz = Switches.lse([r[3] for r in runs]); p = [exp(r[3] - logz) for r in runs]
    mean = sum(p[k] .* runs[k][2].mean for k in eachindex(runs))
    second = sum(p[k] .* (runs[k][2].sd .^ 2 .+ runs[k][2].mean .^ 2) for k in eachindex(runs))
    prob = [sum((p[k] for k in eachindex(runs) if runs[k][1][t] == 1); init = 0.0) for t in 1:n-1]
    return (; mean, sd = sqrt.(max.(second .- mean .^ 2, 0.0)), logz, prob)
end

const SWITCH_EDITS = ("new reading", "drop sensor", "add sensor", "switch evidence", "cut step")
"The edit `kind` of the chain `c` at step k: the graph after it and what it says."
function switching_edit(c, kind, k)
    g, ps, st = switching_graph(c); b = GraphBuilder(g)
    model = chain_model(c); sensors = copy(model.sensors); name = Symbol(:sensor, k)
    pd, sd = Dict{Symbol,Any}(pairs(ps)), Dict{Symbol,Any}(pairs(st))
    add!(f, factor, ch, v) = (factor!(b, f, factor); connect!(b, f, ch, v); pd[f] = (;); sd[f] = (;))
    if kind == "new reading"
        y = c.y[k] + 5sqrt(c.r); replace_factor!(b, name, GaussianPrior(:x, [y], fill(c.r, 1, 1))); sensors[name] = (k, y)
    elseif kind == "drop sensor"
        remove_factor!(b, name); delete!(sensors, name)
    elseif kind == "add sensor"
        y = c.y[k] - 3sqrt(c.r); add!(:extra, GaussianPrior(:x, [y], fill(c.r, 1, 1)), :x, Symbol(:x, k)); sensors[:extra] = (k, y)
    elseif kind == "switch evidence"
        add!(:hint, TableFactor((k = 2,), log.([0.05, 0.95])), :k, Symbol(:s, k))
        return rebuilt(b, pd, sd), merge(model, (hint = (k, [0.05, 0.95]),))
    else
        remove_factor!(b, Symbol(:step, k))
        return rebuilt(b, pd, sd), merge(model, (cut = k,))
    end
    return rebuilt(b, pd, sd), merge(model, (sensors = sensors,))
end

"One exact cluster of everything but the data: the graph, its parameters, the store and the report after inference from `start`."
function exact_cluster(graph; start = nothing)
    g, ps, _ = graph
    gc = cluster(g, :all, [f.name for f in g.factors if f.name !== :data]); pc = cluster_parameters(gc, ps)
    if start === nothing
        _, rep, _, s = infer!(gc, tree_schedule(gc), pc, (;))
    else
        s = transfer(start.s, start.gc, gc)
        rep, _ = propagate!(s, gc, tree_schedule(gc), pc, (;))
    end
    return (; gc, pc, s, rep)
end
function read_exact(x, graph, n)
    steps = count(f -> f.factor isa RegimeFactor, graph[1].factors)      # each carries the weight 1/2 of its switch
    logz = -first(scalar_free_energy(x.s, x.gc, x.pc, (;))) + steps * log(2)
    return read_switching(v -> cluster_marginal(x.s, x.gc, :all, v, x.pc), n; logz, claim = claim_of(x.rep), x.rep.converged, x.rep.sweeps)
end
loopy_start(graph) = infer!(graph[1], flooding_schedule(graph[1]), graph[2], graph[3]; maxsweeps = SWEEPS, tol = TOLERANCE[])
function loopy_warm(d)
    g, ps, st = d.after
    s = transfer(d.loopy, d.before[1], g)
    rep, _ = propagate!(s, g, flooding_schedule(g), ps, st; maxsweeps = SWEEPS, tol = TOLERANCE[])
    return read_switching(v -> marginal(s, g, g.variable_index[v]), d.n; claim = claim_of(rep), rep.converged, rep.sweeps, detail = "no log evidence")
end

function switching_edits_family()
    n = SMOKE ? 5 : 8
    instances = map(Iterators.product(1:SEEDS, (0.15, 1e-3), SWITCH_EDITS)) do (i, ε, kind)
        rng = rng_of(i); c = Switches.instance(rng, n)
        c = Switches.Chain([1 - ε, ε], [1-ε ε; 0.25 0.75], c.m, c.v, c.a, c.b, c.q, c.y, c.r, c.clamp)
        # the reference of this family against the one of `switching`, on the unedited chain
        e, r = Switches.enumerated(c), sequences_reference(c, chain_model(c))
        isapprox(e.logZ, r.logz; atol = 1e-8) && isapprox(e.means, r.mean; atol = 1e-8) && isapprox(e.switches, r.prob; atol = 1e-8) ||
            error("the two references disagree at seed $i")
        k = rand(rng, 2:n-2)
        before = switching_graph(c); after, model = switching_edit(c, kind, k)
        _, _, _, loopy = loopy_start(before)
        data = (; c, n, before, after, model, loopy, exact = exact_cluster(before), stale = r)
        (; case = "edit=$kind;rare=$(ε == 0.15 ? "0.15" : power(ε))", seed = i, data, ref = sequences_reference(c, model))
    end
    answered(r) = answer(; r.mean, r.sd, r.logz, r.prob)
    return sweep_family("switching_edits", vec(instances),
        ["cluster" => d -> read_exact(exact_cluster(d.after), d.after, d.n),
         "cluster warm" => d -> read_exact(exact_cluster(d.after; start = d.exact), d.after, d.n),
         "loopy" => d -> switching_loopy(d.c; graph = d.after), "loopy warm" => loopy_warm,
         "two rare steps" => d -> answered(sequences_reference(d.c, d.model; keep = s -> count(==(2), s) <= 2)),
         "stale" => d -> answered(d.stale)])
end

# ── sequences of many edits ──────────────────────────────────────────────────────────────────────────────

"One random edit of a grid with priors `u…`, links `s…` or `l…` and added sensors `y…`; `count` numbers the new names."
function random_edit(rng, graph, n, count)
    g, ps, st = graph
    b = GraphBuilder(g); pd, sd = Dict{Symbol,Any}(pairs(ps)), Dict{Symbol,Any}(pairs(st))
    node() = Symbol(:x, rand(rng, 1:n), :_, rand(rng, 1:n))
    sensors = [f.name for f in g.factors if startswith(String(f.name), "y")]
    links = [f.name for f in g.factors if f.factor isa LinearConstraintFactor]
    reading() = GaussianPrior(:x, [3randn(rng)], fill(0.1, 1, 1))
    kind = rand(rng, ["add sensor", "remove sensor", "new reading", "reweigh link", "remove link", "add link"])
    isempty(sensors) && kind in ("remove sensor", "new reading") && (kind = "add sensor")
    if kind == "add sensor"
        f = Symbol(:y, count); factor!(b, f, reading()); connect!(b, f, :x, node()); pd[f] = (;); sd[f] = (;)
    elseif kind == "remove sensor"
        remove_factor!(b, rand(rng, sensors))
    elseif kind == "new reading"
        replace_factor!(b, rand(rng, sensors), reading())
    elseif kind == "reweigh link"
        replace_factor!(b, rand(rng, links), scalar_link(rand(rng, (0.05, 0.5, 5.0))))
    elseif kind == "remove link"
        remove_factor!(b, rand(rng, links))
    else
        a = node(); c = node()
        while c == a
            c = node()
        end
        f = Symbol(:l, count); factor!(b, f, scalar_link(1.0)); connect!(b, f, :a, a); connect!(b, f, :b, c)
        pd[f] = (A = (a = ones(1, 1), b = -ones(1, 1)), c = [0.0]); sd[f] = (;)
    end
    return rebuilt(b, pd, sd)
end

function sequences_family()
    n = SMOKE ? 3 : 5; checkpoints = SMOKE ? (1, 3, 6) : (1, 5, 10, 25, 50)
    schedules = ["flooding" => flooding_schedule, "spanning+anderson" => g -> AndersonSchedule(spanning(g); m = 3)]
    # one run of inference from the store of the graph before, or from nothing
    function step(schedule, after, carried = nothing)
        g, ps, st = after
        s = carried === nothing ? MessageStore(g) : transfer(carried.s, carried.g, g)
        rep, _ = propagate!(s, g, schedule(g), ps, st; maxsweeps = SWEEPS, tol = TOLERANCE[])
        return (; s, g, rep)
    end
    rows = Any[]; warmed = false
    for pv in (1.0, 10.0), i in 1:SEEDS
        rng = rng_of(i)
        g0, ps0, st0, = Wide.grid_graph(n, pv; seed = 1000 + i)
        graphs = Any[(g0, ps0, st0)]
        foreach(k -> push!(graphs, random_edit(rng, last(graphs), n, k)), 1:last(checkpoints))
        stale = joint_solve(n^2, equations(g0, ps0), Float64)
        if !warmed                                       # compilation is not measured, as far as that goes with new structures
            for (_, sc) in schedules
                x = step(sc, graphs[1]); read_graph(graphs[2]..., step(sc, graphs[2], x).s, x.rep)
            end
            warmed = true
        end
        carried = Dict{String,Any}(); broken = Dict{String,String}(); total = Dict{String,Int}()
        for (name, sc) in schedules
            x = step(sc, graphs[1]); carried[name] = x; total[name] = 0
        end
        for k in 1:last(checkpoints)
            after = graphs[k+1]
            at = k in checkpoints
            at && (ref = joint_solve(n^2, equations(after[1], after[2])); case = "edits=$k;prior=$(power(pv))")
            record(method, f) = at && push!(rows, keep(run_row("sequences", case, i, method, f, ref)))
            for (name, sc) in schedules
                function advance()
                    haskey(broken, name) && throw(Skip("an earlier step of the sequence failed: " * broken[name]))
                    x = step(sc, after, carried[name])
                    carried[name] = x; total[name] += x.rep.sweeps
                    return x
                end
                try
                    if at
                        record("carried " * name, () -> (x = advance(); a = read_graph(after..., x.s, x.rep);
                                                         merge(a, (detail = join(filter(!isempty, (a.detail, "sweeps over all edits: $(total[name])")), "; "),))))
                        record("fresh " * name, () -> (x = step(sc, after); read_graph(after..., x.s, x.rep)))
                    else
                        advance()
                    end
                catch e
                    e isa InterruptException && rethrow()
                    broken[name] = oneline(sprint(showerror, e))
                end
                at && rows[end-1].status in ("error", "refused") && (broken[name] = rows[end-1].detail)      # the carried row, before the fresh one
            end
            record("dense", () -> graph_dense(after))
            record("stale", () -> answer(; stale...))
        end
    end
    return rows
end

# ── discrete: binary grids of growing treewidth ──────────────────────────────────────────────────────────

"""
A binary `n × n` grid with states σ = ∓1 (state 1 is −1): weight exp(Σ h_v σ_v + Σ J_e σ_u σ_v). `h[i, j]` is the field,
`right[i, j]` couples (i, j) and (i, j+1), `down[i, j]` couples (i, j) and (i+1, j).
"""
function ising(rng, n, J, mixed)
    sign_() = mixed && rand(rng) < 0.5 ? -1 : 1
    return (; n, J, h = 0.5 .* randn(rng, n, n), right = [J * sign_() for i in 1:n, j in 1:n-1], down = [J * sign_() for i in 1:n-1, j in 1:n])
end
spin(state, i) = (state >> (i - 1)) & 1 == 0 ? -1 : 1
"Forward–backward over whole columns, 2^n states each: P(state 1) of every variable (column by column) and log Z."
function column_reference(m)
    n = m.n; S = 0:2^n-1
    φ = [[sum(m.h[i, j] * spin(s, i) for i in 1:n) + sum(m.down[i, j] * spin(s, i) * spin(s, i + 1) for i in 1:n-1; init = 0.0) for s in S] for j in 1:n]
    ψ = [[sum(m.right[i, j] * spin(a, i) * spin(b, i) for i in 1:n) for a in S, b in S] for j in 1:n-1]
    α = Any[φ[1]]; foreach(j -> push!(α, φ[j+1] .+ [Switches.lse(view(ψ[j], :, b) .+ α[j]) for b in eachindex(S)]), 1:n-1)
    β = Any[zeros(2^n)]; foreach(j -> pushfirst!(β, [Switches.lse(view(ψ[j], a, :) .+ φ[j+1] .+ β[1]) for a in eachindex(S)]), n-1:-1:1)
    logz = Switches.lse(α[n])
    prob = [sum(exp(α[j][s+1] + β[j][s+1] - logz) for s in S if spin(s, i) == -1) for j in 1:n for i in 1:n]
    return (; prob, logz)
end
"The same by all 2^(n²) states."
function brute_reference(m)
    n = m.n
    lw = map(0:2^(n^2)-1) do code
        σ(i, j) = spin(code, (j - 1) * n + i)
        sum(m.h[i, j] * σ(i, j) for i in 1:n, j in 1:n) + sum(m.right[i, j] * σ(i, j) * σ(i, j + 1) for i in 1:n, j in 1:n-1) +
            sum(m.down[i, j] * σ(i, j) * σ(i + 1, j) for i in 1:n-1, j in 1:n)
    end
    logz = Switches.lse(lw)
    prob = [sum(exp(lw[c+1] - logz) for c in 0:2^(n^2)-1 if spin(c, v) == -1) for v in 1:n^2]
    return (; prob, logz)
end

vertex(i, j) = Symbol(:x, i, :_, j)
pair_table(J) = [J -J; -J J]
function ising_graph(m)
    n = m.n; b = GraphBuilder()
    for j in 1:n, i in 1:n
        variable!(b, vertex(i, j), 2)
    end
    add!(name, f, edges) = (factor!(b, name, f); foreach(((ch, v),) -> connect!(b, name, ch, v), edges))
    for j in 1:n, i in 1:n
        add!(Symbol(:u, i, :_, j), TableFactor((k = 2,), [-m.h[i, j], m.h[i, j]]), [(:k, vertex(i, j))])
    end
    for j in 1:n-1, i in 1:n
        add!(Symbol(:r, i, :_, j), TableFactor((k = 2, l = 2), pair_table(m.right[i, j])), [(:k, vertex(i, j)), (:l, vertex(i, j + 1))])
    end
    for j in 1:n, i in 1:n-1
        add!(Symbol(:d, i, :_, j), TableFactor((k = 2, l = 2), pair_table(m.down[i, j])), [(:k, vertex(i, j)), (:l, vertex(i + 1, j))])
    end
    g = validate(build(b)); names = Tuple(f.name for f in g.factors)
    return g, NamedTuple{names}(map(_ -> (;), names)), NamedTuple{names}(map(_ -> (;), names))
end
read_discrete(find, n; kw...) = answer(; prob = [probabilities(find(vertex(i, j)))[1] for j in 1:n for i in 1:n], kw...)
function discrete_loopy(d, schedule; damping = 0.0)
    g, ps, st = d.graph
    marg, rep, = infer!(g, schedule(g), ps, st; maxsweeps = SWEEPS, tol = TOLERANCE[], damping)
    return read_discrete(v -> marg[v], d.m.n; claim = claim_of(rep), rep.converged, rep.sweeps, detail = "no log evidence")
end
function discrete_cluster(d)
    d.m.n == 4 && d.seed > 2 && throw(Skip("only two seeds: ten seconds a run"))
    g, ps, _ = d.graph
    gc = cluster(g, :all, [f.name for f in g.factors]); pc = cluster_parameters(gc, ps)
    _, rep, _, s = infer!(gc, tree_schedule(gc), pc, (;))
    logz = -first(scalar_free_energy(s, gc, pc, (;)))
    return read_discrete(v -> cluster_marginal(s, gc, :all, v, pc), d.m.n; logz, claim = claim_of(rep), rep.converged, rep.sweeps)
end
"One cluster per column: its tables and the links to the next column. Neighbouring clusters share a whole column, variable by variable."
function discrete_columns(d)
    g, ps, _ = d.graph; n = d.m.n
    n == 6 && (d.seed > 1 || d.m.J > 0.2) && throw(Skip("only seed 1 at J = 0.2: minutes a run"))
    column(j) = [[Symbol(:u, i, :_, j) for i in 1:n]; [Symbol(:d, i, :_, j) for i in 1:n-1]; j < n ? [Symbol(:r, i, :_, j) for i in 1:n] : Symbol[]]
    groups = [Symbol(:column, j) => column(j) for j in 1:n]
    gc = cluster(g, groups); pc = cluster_parameters(gc, ps)
    _, rep, _, s = infer!(gc, flooding_schedule(gc), pc, (;); maxsweeps = SWEEPS, tol = TOLERANCE[])
    function find(v)
        haskey(gc.variable_index, v) && return marginal(s, gc, gc.variable_index[v])
        j = findfirst(j -> any(vertex(i, j) == v for i in 1:n), 1:n)
        cluster_marginal(s, gc, Symbol(:column, j), v, pc)
    end
    return read_discrete(find, n; claim = claim_of(rep), rep.converged, rep.sweeps, detail = "no log evidence")
end
function mean_field(d)
    m = d.m; n = m.n; μ = zeros(n, n); sweeps = 0; change = Inf
    at(i, j) = 1 <= i <= n && 1 <= j <= n
    pull(i, j) = m.h[i, j] + (at(i, j - 1) ? m.right[i, j-1] * μ[i, j-1] : 0) + (at(i, j + 1) ? m.right[i, j] * μ[i, j+1] : 0) +
                 (at(i - 1, j) ? m.down[i-1, j] * μ[i-1, j] : 0) + (at(i + 1, j) ? m.down[i, j] * μ[i+1, j] : 0)
    while change > TOLERANCE[] && sweeps < SWEEPS
        change = 0.0; sweeps += 1
        for j in 1:n, i in 1:n
            new = tanh(pull(i, j)); change = max(change, abs(new - μ[i, j])); μ[i, j] = new
        end
    end
    p = vec((1 .- μ) ./ 2)                              # P(state 1)
    entropy = sum(q -> q <= 0 || q >= 1 ? 0.0 : -q * log(q) - (1 - q) * log1p(-q), p)
    logz = entropy + sum(m.h .* μ) + sum((m.right[i, j] * μ[i, j] * μ[i, j+1] for i in 1:n, j in 1:n-1); init = 0.0) +
           sum((m.down[i, j] * μ[i, j] * μ[i+1, j] for i in 1:n-1, j in 1:n); init = 0.0)
    return answer(; prob = p, logz, claim = :converged, converged = change <= TOLERANCE[], sweeps)
end

function discrete_family()
    instances = map(Iterators.product(1:SEEDS, (0.2, 0.6, 1.2), (false, true), SMOKE ? (2, 3) : (3, 4, 6, 10))) do (i, J, mixed, n)
        m = ising(rng_of(i), n, J, mixed); ref = column_reference(m)
        if n <= 3 || (n == 4 && i == 1)
            b = brute_reference(m)
            isapprox(b.logz, ref.logz; atol = 1e-9) && isapprox(b.prob, ref.prob; atol = 1e-9) || error("column elimination disagrees with enumeration")
        end
        (; case = "n=$n;J=$J;sign=$(mixed ? "random" : "positive")", seed = i, data = (; m, graph = ising_graph(m), seed = i),
         ref = (; mean = zeros(0), sd = zeros(0), ref.logz, ref.prob))
    end
    return sweep_family("discrete", vec(instances),
        ["flooding" => d -> discrete_loopy(d, flooding_schedule), "flooding+damping" => d -> discrete_loopy(d, flooding_schedule; damping = 0.5),
         "residual" => d -> discrete_loopy(d, _ -> ResidualSchedule()), "spanning" => d -> discrete_loopy(d, spanning),
         "spanning+anderson" => d -> discrete_loopy(d, g -> AndersonSchedule(spanning(g); m = 3)),
         "cluster" => discrete_cluster, "columns" => discrete_columns, "mean field" => mean_field,
         "local" => d -> answer(; prob = vec(1 ./ (1 .+ exp.(2 .* d.m.h))))])
end

# ── Float32 ──────────────────────────────────────────────────────────────────────────────────────────────

const F32_EXACT = 1e-3
single(x::AbstractArray{<:AbstractFloat}) = Float32.(x)
single(x::NamedTuple) = map(single, x)
single(x::Tuple) = map(single, x)
single(x) = x
"Notes an answer of the library that is not held in Float32."
function in_single(method)
    return d -> begin
        a = method(d)
        wide = [String(k) for (k, x) in (("mean", a.mean), ("sd", a.sd), ("prob", a.prob)) if x !== nothing && !isempty(x) && eltype(x) !== Float32]
        isempty(wide) ? a : merge(a, (detail = join(filter(!isempty, (a.detail, "not Float32: " * join(wide, ", "))), "; "),))
    end
end
"`sweep_family` with the tolerance and the threshold of Float32."
function single_family(family, instances, library, outside)
    TOLERANCE[] = 1e-5
    try
        return sweep_family(family, instances, Any[[k => in_single(f) for (k, f) in library]; outside]; exact = F32_EXACT)
    finally
        TOLERANCE[] = TOL
    end
end

function f32_chain_answer(d; kw...)
    m = d.m
    g, ps, st = Chains.ssm_lenticulum_graph(m; d.seen); ps = single(ps)
    marg, rep, _, s = infer!(g, get(kw, :schedule, tree_schedule)(g), ps, st; Base.structdiff(values(kw), NamedTuple{(:schedule,)})...)
    b = [marg[Symbol(:x, t)] for t in 0:m.T]
    return answer(; mean = reduce(hcat, belief_mean.(b)), sd = reduce(hcat, sd_of.(b)), logz = -first(scalar_free_energy(s, g, ps, st)),
                  claim = claim_of(rep), rep.converged, rep.sweeps, detail = rep.exact ? "" : rep.reason)
end
function f32_chain_family()
    levels = (1.0, 1e-3, 1e-6)
    instances = map(Iterators.product(1:SEEDS, SMOKE ? (10,) : (10, 100), levels, levels)) do (i, T, q, r)
        m = Chains.ssm_data(rng_of(i), T; q, r); m = (; m.T, ys = single.(m.ys), single((; m.A, m.H, m.Q, m.R, m.μ0, m.P0))...)
        seen = trues(T)
        (; case = "T=$T;motion=$(power(q));sensor=$(power(r))", seed = i, data = (; m, seen), ref = smoother_reference(m))
    end
    flood(d) = d.m.T >= 100 ? throw(Skip("flooding on long chains is measured in `chain`")) :
               f32_chain_answer(d; schedule = flooding_schedule, maxsweeps = SWEEPS, tol = TOLERANCE[])
    return single_family("f32_chain", vec(instances),
        ["tree" => f32_chain_answer, "kalman_smoother" => d -> chain_kalman(d; method = :sequential),
         "kalman_smoother scan" => d -> chain_kalman(d; method = :scan), "smooth_chain" => chain_potential, "flooding" => flood],
        ["dense" => chain_dense, "local" => chain_local])
end
function f32_grid_family()
    instances = map(Iterators.product(1:SEEDS, SMOKE ? (2, 3) : (4, 8), (1.0, 1e2, 1e4))) do (i, n, pv)
        g, ps, st = sensor_grid(rng_of(i), n; pv, q = 1.0, seen = (_, _) -> false, means = true, E = Float32)
        (; case = "n=$n;prior=$(power(pv))", seed = i, data = (g, ps, st), ref = joint_solve(n^2, equations(g, ps)))
    end
    return single_family("f32_grid", vec(instances), filter(p -> !(first(p) in ("dense", "local")), LOOPY),
                         filter(p -> first(p) in ("dense", "local"), LOOPY))
end
function f32_switching_family()
    n = SMOKE ? 5 : 8
    round32(x) = Float64.(Float32.(x))                   # the reference solves the numbers that the Float32 model holds
    instances = map(Iterators.product(1:SEEDS, (0.0, 20.0), (0.15, 1e-6))) do (i, k, ε)
        c = Switches.instance(rng_of(i), n)
        y = copy(c.y); y[n÷2+1] += k * sqrt(c.r)
        c = Switches.Chain(round32([1 - ε, ε]), round32([1-ε ε; 0.25 0.75]), c.m, c.v, round32(c.a), round32(c.b), round32(c.q), round32(y), c.r, c.clamp)
        r = Switches.enumerated(c)
        (; case = "rare=$(ε == 0.15 ? "0.15" : power(ε));outlier=$(Int(k))", seed = i, data = c, ref = (mean = r.means, sd = sqrt.(r.vars), logz = r.logZ, prob = r.switches))
    end
    graph(c) = switching_graph(c, Float32)
    return single_family("f32_switching", vec(instances),
        ["cluster" => c -> switching_cluster(c; graph = graph(c)), "loopy" => c -> switching_loopy(c; graph = graph(c))],
        ["prior" => switching_prior])
end
