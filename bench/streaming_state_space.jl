# T6: a streaming state-space pilot. A linear Gaussian tracking model grows by one time step per
# observation; a fresh solve, a warm start and `edit!` of `IncrementalInference` answer the same
# questions after every step.
#
# Model. The state is (position, velocity) in the plane; x_t = F x_{t-1} + N(0, Q); a position sensor and
# a velocity sensor (every 7th step). The position sensor drops out in bursts and comes back; some of its
# readings are delayed and arrive up to 20 steps late. In the switching variant a few transitions have a
# latent regime k ∈ {1, 2} (2: a kick of the velocity), and one sensor reads the whole state, with the same
# dropouts and delays: with partial sensors the regime graphs cannot be solved at all (the last table, and
# the note). That sensor was chosen after the first smoke run showed this.
#
# Methods, all on the graph that the step's edit gives (building it is timed in each):
#   fresh      an empty store, one tree sweep, then the marginals of all states
#   fresh one  the same, then the marginal of the newest state only
#   warm       the previous step's messages carried over by `transfer`, then `ResidualSchedule`
#   edit all   `edit!`, every message
#   edit one   `edit!` with `targets` the newest state
#
# Criterion, fixed before the first measured run (2027-01-02):
#   C1 correctness. Every marginal a method is asked for is within 1e-8 of the reference (a Kalman
#      filter and RTS smoother written here; with regimes, over all assignments), the mean in reference
#      standard deviations, the covariance entries relative to the product of the two standard deviations.
#      A report with `exact = true` and an error above 1e-8 is a false claim and is listed. The variants
#      that collapse mixtures (`BP`) are approximations and are only held to the second sentence.
#      Also: after every step the messages of `edit all` equal those of `fresh` bit for bit.
#   C2 latency. A method is called faster than `fresh` if, over the last sixth of the stream, its median
#      and its 99th percentile are both at most half of `fresh`'s, in every repetition separately.
# Changed after the first full run (review of #319): `fresh one` was added, and `edit one`, which asks another question than
# `fresh`, is judged against it. The threshold and the window are as before; the regime tables had judged the last third.
#
# The methods take turns, in an order that rotates with the step, on the same stream; a young-generation
# collection runs before each timed call. `warm` is run every `WARM_EVERY`th step, from the full solve of
# the step before (the same fixed point as its own last answer, to the tolerance).
#
# Recorded in `vault/Gaussian Graphs/Streaming State Estimation.md`.
# Run:  julia --project=bench bench/streaming_state_space.jl
# Smoke: LENTICULUM_SMOKE=true: a short stream, one repetition.

@isdefined(provenance) || include(joinpath(@__DIR__, "provenance.jl"))
abspath(PROGRAM_FILE) == (@__FILE__) && provenance()

using Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Logging, Random, Printf, Statistics

const SMOKE_T6 = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const TOL = 1e-8

# ── the model ────────────────────────────────────────────────────────────────────────────────────
const DT = 0.5
const FT = [1.0 0 DT 0; 0 1 0 DT; 0 0 0.95 0; 0 0 0 0.95]
const QT = 0.1 * [DT^3/3 0 DT^2/2 0; 0 DT^3/3 0 DT^2/2; DT^2/2 0 DT 0; 0 DT^2/2 0 DT]
const HP = [1.0 0 0 0; 0 1 0 0]
const HV = [0.0 0 1 0; 0 0 0 1]
const RP = 0.25 * Matrix(1.0I, 2, 2)
const RV = 0.1 * Matrix(1.0I, 2, 2)
const HF = Matrix(1.0I, 4, 4)
const RF = Matrix(Diagonal([0.25, 0.25, 0.1, 0.1]))
const SENSORS = (pos = (HP, RP), vel = (HV, RV), full = (HF, RF))
const P0 = 10.0 * Matrix(1.0I, 4, 4)
const KICK = [0.0, 0.0, 1.5, -1.0]
const LOGW = log.([0.85, 0.15])
const KICKS = [zeros(4) KICK]

# ── the stream ───────────────────────────────────────────────────────────────────────────────────
struct Reading
    kind::Symbol        # :pos, :vel or :full
    step::Int           # the time it was taken at
    y::Vector{Float64}
end
struct Step
    t::Int
    switched::Bool      # the transition into t has a latent regime
    readings::Vector{Reading}
    event::Symbol       # :plain, :dropout, :return, :late
end

"""
The stream of `N` steps: simulated from the model, with the regimes 2 at every second switching step. With `full`, one
sensor of the whole state stands for the two.
"""
function stream(N, switches; seed = 1, full = false)
    rng = Xoshiro(seed)
    LQ = cholesky(Symmetric(QT)).L
    x = sqrt(10.0) * randn(rng, 4)
    steps = Step[]
    late = Dict{Int,Vector{Reading}}()
    out = 0                     # steps left of the current outage
    wasout = false
    nsw = 0
    for t in 1:N
        sw = t in switches
        if t > 1
            x = FT * x + LQ * randn(rng, 4)
            sw && isodd(nsw += 1) && (x += KICK)
        end
        rs = Reading[]
        out == 0 && t > 8 && rand(rng) < 0.06 && (out = rand(rng, 3:25))
        down = out > 0
        if !down
            r = full ? Reading(:full, t, x + sqrt.(diag(RF)) .* randn(rng, 4)) : Reading(:pos, t, HP * x + 0.5 * randn(rng, 2))
            t > 5 && rand(rng) < 0.08 ? push!(get!(late, t + rand(rng, 1:20), Reading[]), r) : push!(rs, r)
        end
        !full && t % 7 == 1 && push!(rs, Reading(:vel, t, HV * x + sqrt(0.1) * randn(rng, 2)))
        arrived = pop!(late, t, Reading[])
        append!(rs, arrived)
        event = !isempty(arrived) ? :late : down ? :dropout : wasout ? :return : :plain
        down && (out -= 1)
        wasout = down
        push!(steps, Step(t, sw, rs, event))
    end
    return steps
end

# ── the graphs ───────────────────────────────────────────────────────────────────────────────────
state(t) = Symbol(:x, t)
switchvar(t) = Symbol(:s, t)

# `kind` :gauss (the stream without regimes), :expand (regimes, mixtures carried exactly:
# `MixtureReduction` on every relation) or :collapse (regimes, belief propagation).
rule_of(kind) = kind === :expand ? MixtureReduction(1024) : BeliefPropagation()

function relation(kind, name)
    if kind === :gauss
        name === :move && return GaussianFactor(4 => 4; noise = QT, channels = (:a, :b))
        H, R = SENSORS[name]
        return GaussianFactor(4 => size(H, 1); noise = R, channels = (:a, :b))
    end
    name === :switch && return SwitchingConstraintFactor((a = 4, b = 4), 2, 4; switch = :k, noise = QT, output = :b)
    name === :move && return LinearConstraintFactor((a = 4, b = 4), 4; noise = QT, output = :b)
    H, R = SENSORS[name]
    return LinearConstraintFactor((a = 4, b = size(H, 1)), size(H, 1); noise = R, output = :b)
end
# Parameters are tied by key, so their type does not change as the graph grows.
function parameters(kind)
    if kind === :gauss
        return merge((move = (A = FT, b = zeros(4)),), map(((H, R),) -> (A = H, b = zeros(size(H, 1))), SENSORS))
    end
    return merge((move = (A = (a = -FT,), c = zeros(4)), switch = (A = (a = -FT,), b = KICKS, logw = LOGW)),
                 map(((H, R),) -> (A = (a = -H,), c = zeros(size(H, 1))), SENSORS))
end
# The entries that some factor of `g` reads (`edit!` refuses the others).
read_by(g, ps) = NamedTuple(k => v for (k, v) in pairs(ps) if any(f -> f.params === k, g.factors))

function add_reading!(b, kind, r)
    tag = Symbol(r.kind, r.step)
    v, h, d = Symbol(:y_, tag), Symbol(:h_, tag), Symbol(:d_, tag)
    variable!(b, v, length(r.y))
    factor!(b, h, relation(kind, r.kind); params = r.kind, rule = rule_of(kind))
    connect!(b, h, :a, state(r.step)); connect!(b, h, :b, v)
    factor!(b, d, DataFactor(:v, r.y)); connect!(b, d, :v, v; direction = Emitting())
    return b
end

"The edit of one step: the new state, its transition, and the readings that arrive."
function apply!(b, kind, s::Step)
    variable!(b, state(s.t), 4)
    if s.t == 1
        factor!(b, :prior, GaussianPrior(:x, zeros(4), P0)); connect!(b, :prior, :x, state(1))
    else
        sw = s.switched && kind !== :gauss
        f = Symbol(:f, s.t)
        factor!(b, f, relation(kind, sw ? :switch : :move); params = sw ? :switch : :move, rule = rule_of(kind))
        connect!(b, f, :a, state(s.t - 1)); connect!(b, f, :b, state(s.t))
        if sw
            variable!(b, switchvar(s.t), 2); connect!(b, f, :k, switchvar(s.t))
        end
    end
    foreach(r -> add_reading!(b, kind, r), s.readings)
    return b
end

# ── the reference ────────────────────────────────────────────────────────────────────────────────
# Kalman filter and Rauch–Tung–Striebel smoother for known offsets; shares nothing with the library.
function smooth(data, offsets)
    T = length(data)
    mp, Pp = Vector{Vector{Float64}}(undef, T), Vector{Matrix{Float64}}(undef, T)
    mf, Pf = similar(mp), similar(Pp)
    logz = 0.0
    m, P = zeros(4), copy(P0)
    for t in 1:T
        if t > 1
            m = FT * m + offsets[t]
            P = FT * P * FT' + QT
        end
        mp[t], Pp[t] = m, P
        for r in data[t]
            H, R = SENSORS[r.kind]
            S = Symmetric(H * P * H' + R)
            v = r.y - H * m
            C = cholesky(S)
            logz -= (dot(v, C \ v) + logdet(C) + length(v) * log(2π)) / 2
            K = (C \ (H * P))'
            m = m + K * v
            IKH = I - K * H
            P = IKH * P * IKH' + K * R * K'
            P = (P + P') / 2
        end
        mf[t], Pf[t] = m, P
    end
    ms, Ps = copy(mf), copy(Pf)
    for t in T-1:-1:1
        G = (cholesky(Symmetric(Pp[t+1])) \ (FT * Pf[t]))'
        ms[t] = mf[t] + G * (ms[t+1] - mp[t+1])
        S = Pf[t] + G * (Ps[t+1] - Pp[t+1]) * G'
        Ps[t] = (S + S') / 2
    end
    return ms, Ps, logz
end

"Moments of every state and the regime probabilities, by enumeration of the regimes met so far."
function reference(data, switched)
    T = length(data)
    n = length(switched)
    runs = map(0:2^n-1) do a
        ks = [1 + ((a >> (j - 1)) & 1) for j in 1:n]
        offs = [zeros(4) for _ in 1:T]
        for (j, t) in enumerate(switched); offs[t] = KICKS[:, ks[j]]; end
        ms, Ps, logz = smooth(data, offs)
        (; ks, ms, Ps, logw = logz + sum(k -> LOGW[k], ks; init = 0.0))
    end
    top = maximum(r -> r.logw, runs)
    w = [exp(r.logw - top) for r in runs]
    w ./= sum(w)
    mean = [sum(w[i] * runs[i].ms[t] for i in eachindex(runs)) for t in 1:T]
    cov = [sum(w[i] * (runs[i].Ps[t] + (runs[i].ms[t] - mean[t]) * (runs[i].ms[t] - mean[t])') for i in eachindex(runs)) for t in 1:T]
    probs = [sum(w[i] for i in eachindex(runs) if runs[i].ks[j] == 2; init = 0.0) for j in 1:n]
    return (; mean, cov, probs)
end

moments(b::LenticulumCore.MixtureBelief) = moments(moment_match(b))
moments(b) = (belief_mean(b), belief_cov(b))
function state_error(b, μ, Σ)
    m, C = moments(b)
    sd = sqrt.(diag(Σ))
    return max(maximum(abs.(m .- μ) ./ sd), maximum(abs.(C .- Σ) ./ (sd * sd')))
end
prob2(b) = (p = exp.(b.logp); p[2] / sum(p))

# The largest error of the beliefs `ans` of the states `ts` (and of all regimes, if given).
function error_of(ans, ref, ts, regimes = nothing)
    e = 0.0
    for (b, t) in zip(ans, ts)
        e = max(e, state_error(b, ref.mean[t], ref.cov[t]))
    end
    regimes === nothing || for (b, p) in zip(regimes, ref.probs)
        e = max(e, abs(prob2(b) - p))
    end
    return isnan(e) ? Inf : e
end

# ── the methods ──────────────────────────────────────────────────────────────────────────────────
answers(s::MessageStore, g, names) = [marginal(s, g, g.variable_index[v]) for v in names]
build_step(g, kind, s) = (b = GraphBuilder(g); apply!(b, kind, s); build(b))

function fresh(g, kind, s, ps, names)
    g2 = build_step(g, kind, s)
    store = MessageStore(g2)
    report, _ = propagate!(store, g2, tree_schedule(g2), ps, NamedTuple())
    return (; g = g2, store, ans = answers(store, g2, names), exact = report.exact, n = length(Mycelium.all_tasks(g2)))
end
function warm(g, old, kind, s, ps, names)
    g2 = build_step(g, kind, s)
    store = transfer(old, g, g2)
    report, _ = with_logger(NullLogger()) do
        propagate!(store, g2, ResidualSchedule(), ps, NamedTuple(); tol = 1e-10, maxsweeps = 10_000)
    end
    report.converged || error("warm start did not converge: $(report.reason)")
    return (; ans = answers(store, g2, names), exact = report.exact, n = report.sweeps)
end
function edit(inc, kind, s, ps, names, targets)
    report = edit!(b -> apply!(b, kind, s), inc; ps, targets)
    ans = [marginal(inc.store, inc.graph, inc.graph.variable_index[v]) for v in names]
    return (; ans, exact = report.exact, n = report.computed, restored = report.restored)
end

# ── one stream ───────────────────────────────────────────────────────────────────────────────────
struct Sample
    rep::Int
    method::Symbol
    t::Int
    event::Symbol
    seconds::Float64
    bytes::Int
    gcseconds::Float64
    compileseconds::Float64
    messages::Int           # computed by an edit; the sweeps of a warm start
    restored::Int
end

mutable struct Tally
    checked::Int
    worst::Float64
    worst_exact::Float64    # over the answers reported exact
    false_exact::Vector{Int}
    exact_said::Int
end
Tally() = Tally(0, 0.0, 0.0, Int[], 0)
function tally!(tl::Tally, t, err, exact)
    tl.checked += 1
    tl.worst = max(tl.worst, err)
    if exact
        tl.exact_said += 1
        tl.worst_exact = max(tl.worst_exact, err)
        err > TOL && push!(tl.false_exact, t)
    end
    return tl
end

function same_messages(a::MessageStore, b::MessageStore, g, h)
    key(g, e) = (g.factors[e.factor].name, e.channel)
    ids = Dict(key(g, e) => i for (i, e) in enumerate(g.edges))
    return all(enumerate(h.edges)) do (j, e)
        i = ids[key(h, e)]
        Mycelium._same(Mycelium._belief(a.to_variable, i), Mycelium._belief(b.to_variable, j)) &&
            Mycelium._same(Mycelium._belief(a.to_factor, i), Mycelium._belief(b.to_factor, j))
    end
end

"""
Run the stream: `kind` as for `relation`. Returns the samples, and fills `tallies`, `mismatch` (steps at which `edit all` and `fresh`
differ in a bit) and `memory` when `check` is set.
"""
function run_stream(kind, steps, rep; check, warm_every, burn = 5, checkpoints = (), tallies = Dict{Symbol,Tally}(),
                    mismatch = Int[], memory = [])
    ps = parameters(kind)
    # the first `burn` steps make the starting graph; it holds both sensors, so every key is read
    b = GraphBuilder()
    for s in steps[1:burn]; apply!(b, kind, s); end
    g = build(b)
    start_ps = read_by(g, ps)
    first_store = MessageStore(g)
    propagate!(first_store, g, tree_schedule(g), ps, NamedTuple())
    inc_all = IncrementalInference(g, start_ps, NamedTuple()); propagate!(inc_all)
    inc_one = IncrementalInference(g, start_ps, NamedTuple()); propagate!(inc_one)

    data = [Reading[] for _ in 1:burn]
    switched = Int[]
    for s in steps[1:burn]
        foreach(r -> push!(data[r.step], r), s.readings)
        s.switched && push!(switched, s.t)
    end
    old = first_store
    samples = Sample[]
    tl(m) = get!(Tally, tallies, m)
    for s in steps[burn+1:end]
        t = s.t
        push!(data, Reading[])
        foreach(r -> push!(data[r.step], r), s.readings)
        s.switched && push!(switched, t)
        regimes = kind === :gauss ? () : Tuple(switched)
        all_names = vcat([state(u) for u in 1:t], [switchvar(u) for u in regimes])
        one_name = [state(t)]
        # a stream starts with every sensor it has; the switching key joins with the first regime
        read_now = isempty(switched) ? read_by(g, ps) : merge(read_by(g, ps), kind === :gauss ? (;) : (; ps.switch))
        methods = [:fresh, :fresh_one, :edit_all, :edit_one]
        (t - burn - 1) % warm_every == 0 && push!(methods, :warm)
        order = circshift(methods, t + rep)
        results = Dict{Symbol,Any}()
        for m in order
            GC.gc(false)
            r = if m === :fresh
                @timed fresh(g, kind, s, ps, all_names)
            elseif m === :fresh_one
                @timed fresh(g, kind, s, ps, one_name)
            elseif m === :warm
                @timed warm(g, old, kind, s, ps, all_names)
            elseif m === :edit_all
                @timed edit(inc_all, kind, s, read_now, all_names, :all)
            else
                @timed edit(inc_one, kind, s, read_now, one_name, state(t))
            end
            v = r.value
            results[m] = v
            push!(samples, Sample(rep, m, t, s.event, r.time, r.bytes, r.gctime, r.compile_time, v.n,
                                  hasproperty(v, :restored) ? v.restored : 0))
        end
        f = results[:fresh]
        if check
            ref = reference(data, collect(regimes))
            n = length(regimes)
            for (m, v) in results
                err = m in (:edit_one, :fresh_one) ? error_of(v.ans, ref, (t,)) :
                    error_of(view(v.ans, 1:t), ref, 1:t, view(v.ans, t+1:t+n))
                tally!(tl(m), t, err, v.exact)
            end
            same_messages(inc_all.store, f.store, inc_all.graph, f.g) || push!(mismatch, t)
        end
        g, old = f.g, f.store
        if t in checkpoints
            push!(memory, (; t, edges = nedges(g), fresh = Base.summarysize((g, f.store)),
                             edit_all = Base.summarysize(inc_all), edit_one = Base.summarysize(inc_one)))
            if check
                # what `edit one` left uncomputed over the stream, asked for now
                c = deepcopy(inc_one)
                rep_all = propagate!(c)
                ref = reference(data, collect(regimes))
                ans = [marginal(c.store, c.graph, c.graph.variable_index[v]) for v in all_names]
                tally!(tl(:edit_one_then_all), t, error_of(view(ans, 1:t), ref, 1:t, view(ans, t+1:length(ans))), rep_all.exact)
            end
        end
    end
    return samples
end

# ── tables ───────────────────────────────────────────────────────────────────────────────────────
const NAMES = (fresh = "fresh", fresh_one = "fresh one", warm = "warm", edit_all = "edit all", edit_one = "edit one",
               edit_one_then_all = "edit one, then all")
const ORDER = (:fresh, :fresh_one, :warm, :edit_all, :edit_one, :edit_one_then_all)
q(x, p) = 1e3 * quantile(x, p)

# One row per timed call, so that every number of the latency tables can be recomputed.
function write_samples(path, runs)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "variant\trep\tstep\tevent\tmethod\tms\tbytes\tgc_ms\tcompile_ms\tmessages\trestored")
        for (variant, samples) in runs, x in samples
            @printf(io, "%s\t%d\t%d\t%s\t%s\t%.3f\t%d\t%.3f\t%.3f\t%d\t%d\n", variant, x.rep, x.t, x.event, x.method,
                    1e3x.seconds, x.bytes, 1e3x.gcseconds, 1e3x.compileseconds, x.messages, x.restored)
        end
    end
    println("\nsamples in ", path)
end

function correctness_table(title, variants)
    println("\n### ", title, ": correctness\n")
    println("| variant | method | steps checked | largest error | said exact | largest error when said exact | said exact and above 1e-8 |")
    println("|---|---|---|---|---|---|---|")
    for (name, tallies, mismatch) in variants
        for m in ORDER
            haskey(tallies, m) || continue
            t = tallies[m]
            @printf("| %s | %s | %d | %.1e | %d | %s | %d%s |\n", name, NAMES[m], t.checked, t.worst, t.exact_said,
                    t.exact_said == 0 ? "–" : @sprintf("%.1e", t.worst_exact), length(t.false_exact),
                    isempty(t.false_exact) ? "" : " (steps $(join(first(t.false_exact, 8), ", ")))")
        end
        println("| ", name, " | `edit all` ≠ `fresh` in some bit | ", length(mismatch), " steps",
                isempty(mismatch) ? "" : " ($(join(first(mismatch, 8), ", ")))", " | | | | |")
    end
end

function latency_table(title, samples, windows)
    println("\n### ", title, ": latency per step in ms, over the stream (all repetitions)\n")
    println("| steps | method | samples | median | p95 | p99 | max | MB allocated (median) | GC share | samples with compilation | compilation share | messages (median; warm: sweeps) |")
    println("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for w in windows, m in ORDER
        s = filter(x -> x.method === m && x.t in w, samples)
        isempty(s) && continue
        sec = [x.seconds for x in s]
        @printf("| %d–%d | %s | %d | %.2f | %.2f | %.2f | %.2f | %.1f | %.0f%% | %d | %.0f%% | %.0f |\n", first(w), last(w), NAMES[m], length(s),
                q(sec, 0.5), q(sec, 0.95), q(sec, 0.99), 1e3 * maximum(sec), median([x.bytes for x in s]) / 1e6,
                100 * sum(x -> x.gcseconds, s) / sum(sec), count(x -> x.compileseconds > 0, s),
                100 * sum(x -> x.compileseconds, s) / sum(sec), median([x.messages for x in s]))
    end
end

function event_table(title, samples, window)
    println("\n### ", title, ": median ms by what happened at the step, steps $(first(window))–$(last(window))\n")
    events = (:plain, :dropout, :return, :late)
    println("| method | ", join(events, " | "), " |")
    println("|---|", "---|"^length(events))
    for m in ORDER
        cells = map(events) do e
            s = [x.seconds for x in samples if x.method === m && x.event === e && x.t in window]
            isempty(s) ? "–" : @sprintf("%.2f (%d)", q(s, 0.5), length(s))
        end
        any(!=("–"), cells) && println("| ", NAMES[m], " | ", join(cells, " | "), " |")
    end
end

function criterion_table(title, samples, window, reps)
    println("\n### ", title, ": C2, steps $(first(window))–$(last(window)), per repetition (time of the fresh solve asking the same / method time)\n")
    println("| method | ", join(("rep $r: median, p99" for r in 1:reps), " | "), " | faster |")
    println("|---|", "---|"^(reps + 1))
    of(m, r) = [x.seconds for x in samples if x.method === m && x.rep == r && x.t in window]
    for m in (:warm, :edit_all, :edit_one)
        base = m === :edit_one ? :fresh_one : :fresh
        ratios = [(median(of(base, r)) / median(of(m, r)), quantile(of(base, r), 0.99) / quantile(of(m, r), 0.99)) for r in 1:reps]
        println("| ", NAMES[m], " against ", NAMES[base], " | ", join((@sprintf("%.2f, %.2f", a, b) for (a, b) in ratios), " | "), " | ",
                all(x -> min(x...) >= 2, ratios) ? "yes" : "no", " |")
    end
end

function memory_table(title, memory)
    println("\n### ", title, ": memory held (`Base.summarysize`, MB)\n")
    println("| step | edges | graph and store of fresh | `edit all` | `edit one` |")
    println("|---|---|---|---|---|")
    for m in memory
        @printf("| %d | %d | %.2f | %.2f | %.2f |\n", m.t, m.edges, m.fresh / 1e6, m.edit_all / 1e6, m.edit_one / 1e6)
    end
end

canonical(b::GaussianBelief) = b
canonical(b) = GaussianBelief(b)

# How far the change of an appended reading reaches in the backward messages, and how small it gets.
function restore_diagnostic(steps, T)
    b = GraphBuilder()
    for s in steps[1:T-1]; apply!(b, :gauss, s); end
    g = build(b)
    ps = parameters(:gauss)
    a = fresh(g, :gauss, steps[T], ps, Symbol[])
    store = MessageStore(g)
    propagate!(store, g, tree_schedule(g), ps, NamedTuple())
    println("\n### Change of the message from the transition into step t to x_{t-1} when step $T is appended\n")
    println("| steps back | relative change of the precision | of the information vector | bits equal |")
    println("|---|---|---|---|")
    edge(g, t) = findfirst(e -> g.factors[e.factor].name === Symbol(:f, t) && e.channel === :a, g.edges)
    for d in unique((1, 3, 10, 30, 100, 200, T - 10))
        d < T - 1 || continue
        t = T - d
        b0, b1 = Mycelium._belief(store.to_variable, edge(g, t)), Mycelium._belief(a.store.to_variable, edge(a.g, t))
        m0, m1 = canonical(b0), canonical(b1)
        @printf("| %d | %.1e | %.1e | %s |\n", d, norm(m1.Λ - m0.Λ) / norm(m0.Λ), norm(m1.η - m0.η) / norm(m0.η),
                Mycelium._same(b0, b1) ? "yes" : "no")
    end
end

# The regime graphs with the two partial sensors, solved from scratch by one tree sweep: which steps of the stream can be.
function partial_sensor_limit(N, switches)
    steps = stream(N, switches; seed = 2)
    println("\n### Regimes with the partial sensors (another stream than the measured one): one fresh tree sweep per step\n")
    println("| variant | steps tried | solved | refused | first refused step | message |")
    println("|---|---|---|---|---|---|")
    for (kind, name) in ((:expand, "exact mixtures"), (:collapse, "BP"))
        ps = parameters(kind)
        b = GraphBuilder()
        refused, why, tried = Int[], "", 0
        for s in steps
            apply!(b, kind, s)
            s.t < 9 && continue
            g = build(b)
            tried += 1
            try
                propagate!(MessageStore(g), g, tree_schedule(g), ps, NamedTuple())
            catch e
                e isa ArgumentError || rethrow()
                isempty(refused) && (why = first(split(e.msg, '\n')))
                push!(refused, s.t)
            end
        end
        println("| ", name, " | ", tried, " | ", tried - length(refused), " | ", length(refused), " | ",
                isempty(refused) ? "–" : first(refused), " | ", why, " |")
    end
end

function main()
    reps = SMOKE_T6 ? 1 : 3
    N = SMOKE_T6 ? 40 : 600
    warm_every = SMOKE_T6 ? 5 : 10
    Ns, switches = SMOKE_T6 ? (20, [8, 14]) : (60, [10, 20, 30, 40, 50])
    burn = 8
    windows = SMOKE_T6 ? [9:20, 21:40] : [9:100, 101:200, 201:300, 301:400, 401:500, 501:600]
    checkpoints = SMOKE_T6 ? (20, 40) : (50, 100, 200, 300, 400, 500, 600)
    swindows = SMOKE_T6 ? [9:16, 17:20] : [9:20, 21:40, 41:50, 51:60]     # the last is the last sixth
    gauss = stream(N, Int[])
    regime = stream(Ns, switches; seed = 2, full = true)
    @printf("stream: %d steps, %d readings, events: %s\n", N, sum(s -> length(s.readings), gauss),
            join(("$e $(count(s -> s.event === e, gauss))" for e in (:plain, :dropout, :return, :late)), ", "))
    @printf("switching stream: %d steps, regimes latent at steps %s; steps with a reading (x) and without (.):\n%s\n", Ns,
            join(switches, ", "), join(isempty(s.readings) ? '.' : 'x' for s in regime))
    flush(stdout)

    # compile every method first: on a short stream, and for the regimes on the measured one, whose mixtures have more types
    run_stream(:gauss, stream(24, Int[]; seed = 3), 0; check = true, warm_every = 1, burn, checkpoints = (24,))
    for kind in (:expand, :collapse)
        run_stream(kind, regime, 0; check = true, warm_every = 1, burn, checkpoints = (Ns,))
    end

    t0 = time()
    tallies, mismatch, memory = Dict{Symbol,Tally}(), Int[], []
    samples = Sample[]
    for r in 1:reps
        GC.gc()
        append!(samples, run_stream(:gauss, gauss, r; check = r == 1, warm_every, burn, checkpoints,
                                    tallies, mismatch, memory = r == 1 ? memory : []))
        @printf("repetition %d of the stream done after %.0f s\n", r, time() - t0); flush(stdout)
    end
    sw = Dict(k => (Sample[], Dict{Symbol,Tally}(), Int[], []) for k in (:expand, :collapse))
    for r in 1:reps, kind in (:expand, :collapse)
        GC.gc()
        s, tl, mm, mem = sw[kind]
        append!(s, run_stream(kind, regime, r; check = r == 1, warm_every = SMOKE_T6 ? 4 : 2, burn,
                              checkpoints = SMOKE_T6 ? (20,) : (20, 40, 60), tallies = tl, mismatch = mm, memory = r == 1 ? mem : []))
        @printf("switching %s, repetition %d done after %.0f s\n", kind, r, time() - t0); flush(stdout)
    end

    correctness_table("C1", [("no regimes", tallies, mismatch), ("regimes, exact mixtures", sw[:expand][2], sw[:expand][3]),
                             ("regimes, BP", sw[:collapse][2], sw[:collapse][3])])
    latency_table("No regimes", samples, windows)
    event_table("No regimes", samples, last(windows))
    criterion_table("No regimes", samples, last(windows), reps)
    memory_table("No regimes", memory)
    for (kind, name) in ((:expand, "Regimes, exact mixtures"), (:collapse, "Regimes, BP"))
        latency_table(name, sw[kind][1], swindows)
        event_table(name, sw[kind][1], burn+1:Ns)
        criterion_table(name, sw[kind][1], last(swindows), reps)
        memory_table(name, sw[kind][4])
    end
    # the last step that reads its own position, so that the appended step says something about the past
    restore_diagnostic(gauss, findlast(s -> any(r -> r.kind === :pos && r.step == s.t, s.readings), gauss))
    partial_sensor_limit(Ns, switches)
    out = get(ENV, "OUT", joinpath(homedir(), ".cache", "lenticulum", "t6"))
    write_samples(joinpath(out, SMOKE_T6 ? "samples_smoke.tsv" : "samples.tsv"),
                  [("no regimes", samples), ("regimes, exact mixtures", sw[:expand][1]), ("regimes, BP", sw[:collapse][1])])
    @printf("\ntotal %.0f s\n", time() - t0)
end
abspath(PROGRAM_FILE) == (@__FILE__) && main()
