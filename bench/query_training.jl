# L37: does a good average joint fit hide a failed direction, and does training over queries repair it?
# Plan, criteria and results: vault/Research Questions/Training over Queries.md.
#
# Five binary variables, 32 states, so that every conditional law is exact. A source S (common, or rare with mass m) with a 90 %
# reading R, a fair first letter A with a 90 % reading M, a last letter Z. Two worlds from the fixtures:
#   copy     the common source copies A to Z, the rare one reverses it (`:copy`, `:duplicate` of adversarial/Adversarial.jl)
#   weights  Z has branch weights 9/10, 1/10, swapped for the rare source (F22, rare_evidence.jl, part 3); A plays no part
# Learner: the latent class model of frozen_models.jl (F18), K classes, trained by Adam in place of EM, from N samples.
# A query is a set of observed variables, and the answer is the joint law of the others: 30 masks, 10 of them held out.
#
# Arms, all with the same number of gradients of a log marginal (one for the joint loss, two for a conditional one):
#   joint   -log q(x)
#   masks   -log q(rest | observed), masks drawn uniformly from the 20 trained ones
#   rare    the same, but the evidence is drawn uniformly from the values seen in the data: weight 1 / frequency
#   worst   the same as masks, with weights on the masks that rise with their excess loss (group DRO)
# Controls: the exact table, the table of counts, the joint loss started at the exact parameters, m = 1/2, and the joint loss
# with both sources weighted equally (`balanced`, and `restored` with the frequency of the source put back).
#   julia -t auto bench/query_training.jl     (standard library only; LENTICULUM_SMOKE=true: smaller; OUT=dir: writes tables)
#   PILOT=true: seeds from 1001, for choosing settings
using Printf: @printf, @sprintf
using Random: Xoshiro, randperm
using Statistics: mean, std
include("adversarial/Adversarial.jl")

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const SEEDS = (get(ENV, "PILOT", "false") == "true" ? 1000 : 0) .+ (1:(SMOKE ? 2 : 20))
const T_QUANTILE = SMOKE ? 12.706 : 2.093                      # 97.5 % of Student's t with 1 and 19 degrees of freedom
const N = 4096
const UNITS = 256                                              # gradients of a log marginal in one step
const STEPS = SMOKE ? 500 : 4000
const RATE = 0.03
const MASSES = SMOKE ? (1/2, 1/64) : (1/2, 1/8, 1/64, 1/512)
const CLASSES = SMOKE ? (4,) : (3, 4, 8)
const ARMS = (:joint, :masks, :rare, :worst)

# ── worlds ───────────────────────────────────────────────────────────────────────────────────────
const S, R, A, M, Z = 1, 2, 3, 4, 5
const D = 5
const STATES = 1 << D
const FULL = STATES - 1
bit(x, f) = (x >> (f - 1)) & 1                                 # states are 0 … 31
has(O, f) = bit(O, f) == 1                                     # and so are sets of variables

fixture_input(id) = only(c.input for c in Adversarial.cases() if c.id == id)
const COPY = [Dict(first(s) - 'a' => last(s) - 'a' for s in source) for source in fixture_input(:copy).sources]
const ACCURACY = fixture_input(:duplicate).accuracy
const BRANCHES = (0.1, 0.9)                                    # p(Z = 1 | source) in the world `weights`

"p(Z = 1 | S, A)"
last_letter(world, s, a) = world == :copy ? Float64(COPY[s + 1][a]) : BRANCHES[s + 1]
agree(x, y) = x == y ? ACCURACY : 1 - ACCURACY
function table(world, m)
    return map(0:FULL) do x
        s, a, z = bit(x, S), bit(x, A), last_letter(world, bit(x, S), bit(x, A))
        (s == 1 ? m : 1 - m) * agree(bit(x, R), s) * 0.5 * agree(bit(x, M), a) * (bit(x, Z) == 1 ? z : 1 - z)
    end
end
"The queries for which the two sources give different answers: Z from S (and A), and in `copy` also A from S and Z."
direction(world) = [O for O in 1:FULL-1 if has(O, S) && (world == :copy ? has(O, A) != has(O, Z) : !has(O, Z))]

"Ten masks held out: `random`, two of them from the direction, or `direction`, all eight of it and two others."
function hold_out(rng, world, kind)
    F = direction(world)
    others = setdiff(1:FULL-1, F)
    k = kind == :random ? 2 : 8
    return sort([F[randperm(rng, 8)[1:k]]; others[randperm(rng, 22)[1:10-k]]])
end

# ── the learner ──────────────────────────────────────────────────────────────────────────────────
# θ: K logits of the prior, then a K × D matrix of logits of p(variable = 1 | class).
"Working memory, and the number of gradients of a log marginal that were asked for."
mutable struct Work
    r::Vector{Float64}
    logprior::Vector{Float64}
    on::Matrix{Float64}                                        # log p(1 | class), log p(0 | class), p(1 | class)
    off::Matrix{Float64}
    p::Matrix{Float64}
    gradients::Int
end
Work(K) = Work(zeros(K), zeros(K), zeros(K, D), zeros(K, D), zeros(K, D), 0)
softplus(x) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))
function prepare!(w, θ)
    K = length(w.r)
    top = maximum(view(θ, 1:K))
    z = top + log(sum(k -> exp(θ[k] - top), 1:K))
    for k in 1:K
        w.logprior[k] = θ[k] - z
    end
    for i in eachindex(w.p)
        w.on[i], w.off[i] = -softplus(-θ[K + i]), -softplus(θ[K + i])
        w.p[i] = exp(w.on[i])
    end
    return w
end
"Adds `weight` times the gradient of log q(x_O) to g and returns log q(x_O)."
function marginal!(g, w, x, O, weight)
    w.gradients += 1
    K, top = length(w.r), -Inf
    for k in 1:K
        l = w.logprior[k]
        for f in 1:D
            has(O, f) && (l += bit(x, f) == 1 ? w.on[k, f] : w.off[k, f])
        end
        w.r[k] = l
        top = max(top, l)
    end
    total = 0.0
    for k in 1:K
        w.r[k] = exp(w.r[k] - top)
        total += w.r[k]
    end
    for k in 1:K
        r = weight * w.r[k] / total
        g[k] += r - weight * exp(w.logprior[k])
        for f in 1:D
            has(O, f) && (g[K + (f - 1) * K + k] += r * (bit(x, f) - w.p[k, f]))
        end
    end
    return top + log(total)
end
"The joint table of the model."
function model_table(θ, K)
    w, g = prepare!(Work(K), θ), zero(θ)
    return [exp(marginal!(g, w, x, FULL, 0.0)) for x in 0:FULL]
end
start(rng, K) = [zeros(K); randn(rng, K * D)]
"One class for each pair (S, A). Probabilities are kept 1e-3 away from 0 and 1."
function exact_start(world, m)
    logit(p) = (q = clamp(p, 1e-3, 1 - 1e-3); log(q / (1 - q)))
    pairs = [(s, a) for a in 0:1 for s in 0:1]
    rows = [[s, agree(1, s), a, agree(1, a), last_letter(world, s, a)] for (s, a) in pairs]
    return [[log(s == 1 ? m : 1 - m) for (s, _) in pairs]; [logit(rows[k][f]) for f in 1:D for k in 1:4]]
end

# ── training ─────────────────────────────────────────────────────────────────────────────────────
draw(rng, c) = min(searchsortedfirst(c, rand(rng) * c[end]), length(c))
"Sums of a table over the states that agree on O, for every state."
function sums(t, O)
    s = zeros(STATES)
    for x in 0:FULL
        s[(x & O) + 1] += t[x + 1]
    end
    return [s[(x & O) + 1] for x in 0:FULL]
end
"What the arms draw from: for every mask the cumulative weights of the 32 states."
function samplers(counts, masks, arm)
    arm == :rare || return [cumsum(counts) for _ in masks]
    return [cumsum([c > 0 ? c / n : 0.0 for (c, n) in zip(counts, sums(counts, O))]) for O in masks]
end
"Entropy of the answer given the evidence, in the data."
answer_entropy(counts, O) = (n = sums(counts, O); -sum(c > 0 ? c * log(c / s) : 0.0 for (c, s) in zip(counts, n)) / sum(counts))

"""
Adam on one arm. The rate falls by 0.3 after every quarter of the steps. `worst` keeps weights q on the masks,
multiplied in each step by exp(0.01 · excess loss of the mask in the batch) (Sagawa et al. 2020, algorithm 1).
The excess is over the entropy in the data; the plain loss would only find the mask with the most uncertain answer.
"""
function train(rng, θ, K, counts, masks, arm; steps = STEPS, rate = RATE)
    θ, w = copy(θ), Work(K)
    g, m1, m2 = zero(θ), zero(θ), zero(θ)
    G = length(masks)
    cumulative = samplers(counts, masks, arm)
    H = [answer_entropy(counts, O) for O in masks]
    q, excess, seen = fill(1 / G, G), zeros(G), zeros(Int, G)
    batch = arm == :joint ? UNITS : UNITS ÷ 2
    for i in 1:steps
        prepare!(w, θ)
        fill!(g, 0.0)
        if arm == :joint
            for _ in 1:batch
                marginal!(g, w, draw(rng, cumulative[1]) - 1, FULL, 1 / batch)
            end
        else
            fill!(excess, 0.0); fill!(seen, 0)
            for _ in 1:batch
                j = rand(rng, 1:G)
                x = draw(rng, cumulative[j]) - 1
                v = arm == :worst ? G * q[j] / batch : 1 / batch
                excess[j] -= marginal!(g, w, x, FULL, v) - marginal!(g, w, x, masks[j], -v) + H[j]
                seen[j] += 1
            end
            if arm == :worst
                for j in 1:G
                    seen[j] > 0 && (q[j] *= exp(0.01 * excess[j] / seen[j]))
                end
                q ./= sum(q)
            end
        end
        a = rate * 0.3^((4 * (i - 1)) ÷ steps)
        for l in eachindex(θ)                                  # ascent on the log likelihood
            m1[l] = 0.9 * m1[l] + 0.1 * g[l]
            m2[l] = 0.999 * m2[l] + 0.001 * g[l]^2
            θ[l] += a * (m1[l] / (1 - 0.9^i)) / (sqrt(m2[l] / (1 - 0.999^i)) + 1e-8)
        end
    end
    return (θ, w.gradients)
end

# ── measures ─────────────────────────────────────────────────────────────────────────────────────
const BINS = (0.1, 0.01, 0.001, 0.0)                           # lower ends of the frequencies of the evidence
"""
Every query against the exact law p. For one value of the evidence: the total variation of the answers; the calibration
error of the most probable answer, |confidence - chance of being right|; the recall, the share of the branches (answers
with p ≥ 0.05) that get at least half of their probability; and whether an impossible answer (p = 0) gets 0.05 or more
(NaN in `weights`, where no answer is impossible).
"""
function measure(world, m, p, q, held)
    F = direction(world)
    bins = [Float64[] for _ in 1:4, _ in BINS, _ in 1:2]       # measure, frequency, trained or held out
    average, rare, common = [Float64[] for _ in 1:2], [Vector{Float64}[] for _ in 1:2], Float64[]
    for O in 1:FULL-1
        P, Q, h = sums(p, O), sums(q, O), O in held ? 2 : 1
        total, on_rare, on_common = 0.0, zeros(4), 0.0
        for e in 0:FULL
            (e & O == e && P[e + 1] > 0) || continue
            a = [p[x + 1] / P[e + 1] for x in 0:FULL if x & O == e]
            b = Q[e + 1] > 0 ? [q[x + 1] / Q[e + 1] for x in 0:FULL if x & O == e] : fill(1 / length(a), length(a))
            c, top = findmax(b)
            branches = findall(>=(0.05), a)
            v = [sum(abs, a .- b) / 2, abs(c - a[top]), count(i -> b[i] >= a[i] / 2, branches) / length(branches),
                 world == :copy ? Float64(any(i -> a[i] == 0 && b[i] >= 0.05, eachindex(a))) : NaN]
            k = findfirst(<=(P[e + 1] * (1 + 1e-9)), BINS)
            foreach(i -> push!(bins[i, k, h], v[i]), 1:4)
            total += P[e + 1] * v[1]
            has(e, S) ? (on_rare .+= P[e + 1] / m .* v) : (on_common += P[e + 1] / (1 - m) * v[1])
        end
        push!(average[h], total)
        O in F && (push!(rare[h], on_rare); push!(common, on_common))
    end
    of(v, i) = isempty(v) ? NaN : mean(x[i] for x in v)
    all_rare = [rare[1]; rare[2]]
    return (joint = sum(abs, p .- q) / 2, average = mean([average[1]; average[2]]), average_held = mean(average[2]),
            rare = of(all_rare, 1), rare_trained = of(rare[1], 1), rare_held = of(rare[2], 1), common = mean(common),
            calibration = of(all_rare, 2), recall = of(all_rare, 3), false_accept = of(all_rare, 4),
            bins = map(v -> isempty(v) ? NaN : mean(v), bins))
end

# ── one cell: a world, a mass, a number of classes and a way to hold out, for all seeds and arms ─
"Streams that do not depend on the Julia version, unlike `hash`."
stream(numbers...) = Xoshiro(foldl((s, n) -> 1009s + n, numbers))
"Counts of the N samples: the same for every K, arm and way to hold out."
function data(world, m, seed)
    rng, c, counts = stream(1, world == :copy ? 1 : 2, round(Int, 1 / m), seed), cumsum(table(world, m)), zeros(STATES)
    foreach(_ -> counts[draw(rng, c)] += 1, 1:N)
    return counts
end
function run_seed(world, m, K, kind, seed; steps = STEPS, rate = RATE)
    p = table(world, m)
    counts = data(world, m, seed)
    held = hold_out(stream(2, seed), world, kind)
    masks = setdiff(1:FULL-1, held)
    θ = start(stream(3, K, seed), K)             # the same start for every arm
    out = Dict{Symbol,Any}(:exact => measure(world, m, p, p, held), :counts => measure(world, m, p, counts ./ N, held))
    cost = Dict{Symbol,Tuple{Int,Float64}}()
    for (i, arm) in enumerate(ARMS)
        t = @elapsed (θ1, n) = train(stream(4, i, seed), θ, K, counts, masks, arm; steps, rate)
        cost[arm] = (n, t)
        out[arm] = measure(world, m, p, model_table(θ1, K), held)
    end
    if K == 4
        θ1, _ = train(stream(4, 1, seed), exact_start(world, m), K, counts, masks, :joint; steps, rate)
        out[:from_exact] = measure(world, m, p, model_table(θ1, K), held)
    end
    @assert out[:exact].rare == 0 && out[:exact].recall == 1 && (world == :weights || out[:exact].false_accept == 0) && out[:exact].calibration < 1e-12
    @assert allequal(first.(values(cost))) && first(cost[:joint]) == steps * UNITS
    return (; out, cost)
end

"Mean and 95 % interval over the seeds."
function interval(v)
    any(isnan, v) && return (NaN, NaN, NaN)
    h = T_QUANTILE * std(v) / sqrt(length(v))
    return (mean(v), mean(v) - h, mean(v) + h)
end
show_interval((a, l, h)) = isnan(a) ? "—" : @sprintf("%.3f [%.3f, %.3f]", a, l, h)

const COLUMNS = (:joint, :average, :average_held, :rare, :rare_trained, :rare_held, :common, :calibration, :recall, :false_accept)
const NAMES = (:exact, :counts, :from_exact, ARMS..., :balanced, :restored)
values_of(runs, arm, column) = [getproperty(r.out[arm], column) for r in runs]

"The criteria of the plan for one cell. `scope` is the measure of the rare direction they are applied to."
function verdict(runs; scope = :rare)
    good = median_of(values_of(runs, :joint, :joint)) <= 0.05
    joint = values_of(runs, :joint, scope)
    _, l, h = interval(joint)
    hidden = !good ? "joint fit not good" : l >= 0.25 ? "yes" : h < 0.25 ? "no" : "undecided"
    repairs = map(ARMS[2:end]) do arm
        v = values_of(runs, arm, scope)
        _, a, b = interval(joint .- v)
        price = interval(values_of(runs, arm, :average) .- values_of(runs, :joint, :average))
        word = b < 0 ? "harm" : a <= 0 ? "undecided" : mean(v) <= mean(joint) / 2 ? "repaired" : "partly"
        word in ("repaired", "partly") && price[3] > 0.02 && (word *= ", at a price")
        string(arm, " ", word)
    end
    return string("hidden: ", hidden, " | ", join(repairs, " | "))
end
median_of(v) = (s = sort(v); (s[(end + 1) ÷ 2] + s[end ÷ 2 + 1]) / 2)

function show_cell(title, runs)
    println("\n", title)
    println("   ", rpad("", 11), join(rpad.(["joint TV", "average query TV", "rare direction TV", "same, held out", "common source"], 23)), "failed  recall  false acc.  calibration")
    for arm in NAMES
        haskey(runs[1].out, arm) || continue
        cells = [show_interval(interval(values_of(runs, arm, c))) for c in (:joint, :average, :rare, :rare_held, :common)]
        rare = values_of(runs, arm, :rare)
        println("   ", rpad(arm, 11), join(rpad.(cells, 23)),
                @sprintf("%2d/%-4d %.2f    %.2f        %.3f", count(>=(0.25), rare), length(rare), (mean(values_of(runs, arm, c)) for c in (:recall, :false_accept, :calibration))...))
    end
    println("   all of the direction: ", verdict(runs))
    println("   held-out part:        ", verdict(runs; scope = :rare_held))
end
function show_bins(runs)
    println("   by the frequency of the evidence: total variation, calibration error, recall, false acceptance (trained masks / held-out masks)")
    for (k, low) in enumerate(BINS)
        println("   evidence ≥ ", low, k > 1 ? " and < $(BINS[k-1])" : "")
        for arm in (:counts, ARMS...)
            values = [mean(r.out[arm].bins[i, k, h] for r in runs) for i in 1:4, h in 1:2]
            println("     ", rpad(arm, 8), join([@sprintf("%.3f / %.3f", values[i, 1], values[i, 2]) for i in 1:4], "   "))
        end
    end
end

# ── checks of the code, and the run ──────────────────────────────────────────────────────────────
"Marginals against sums of the joint table, gradients against central differences, the exact start against p."
function self_test()
    rng = Xoshiro(37)
    for K in (3, 4, 8), _ in 1:5
        θ = start(rng, K) .+ [randn(rng, K); zeros(K * D)]
        q = model_table(θ, K)
        @assert abs(sum(q) - 1) < 1e-12
        x, O = rand(rng, 0:FULL), rand(rng, 1:FULL)
        g, none = zero(θ), zero(θ)
        value = marginal!(g, prepare!(Work(K), θ), x, O, 1.0)
        @assert abs(exp(value) - sums(q, O)[x + 1]) < 1e-12
        for l in eachindex(θ)
            f(h) = marginal!(none, prepare!(Work(K), [θ[i] + h * (i == l) for i in eachindex(θ)]), x, O, 0.0)
            @assert abs((f(1e-5) - f(-1e-5)) / 2e-5 - g[l]) < 1e-8
        end
    end
    for world in (:copy, :weights), m in MASSES
        p = table(world, m)
        @assert abs(sum(p) - 1) < 1e-12 && length(direction(world)) == 8
        @assert sum(abs, p .- model_table(exact_start(world, m), 4)) / 2 < 5e-3
    end
end

cell(args...; kw...) = fetch.([Threads.@spawn run_seed(args..., seed; kw...) for seed in SEEDS])
label(world, m, K, kind) = "$world, m = 1/$(round(Int, 1 / m)), $K classes, held out: $kind"

function write_tables(dir, cells, sensitivity)
    mkpath(dir)
    number(x) = isnan(x) ? "" : @sprintf("%.4f", x)
    open(joinpath(dir, "cells.tsv"), "w") do io                # mean and half width of the 95 % interval
        println(io, join(["world", "one_over_m", "classes", "held_out", "arm", (string(c, s) for c in COLUMNS for s in ("", "_pm"))..., "failed_seeds"], '\t'))
        for ((world, m, K, kind), runs) in cells, arm in NAMES
            (haskey(runs[1].out, arm) && arm != :exact) || continue
            v = [interval(values_of(runs, arm, c)) for c in COLUMNS]
            println(io, join([world, round(Int, 1 / m), K, kind, arm, (number(y) for (a, _, h) in v for y in (a, h - a))..., count(>=(0.25), values_of(runs, arm, :rare))], '\t'))
        end
    end
    open(joinpath(dir, "bins.tsv"), "w") do io                 # 4 classes, means over the seeds
        println(io, "world\tone_over_m\theld_out\tarm\tevidence_from\tmasks\ttv\tcalibration\trecall\tfalse_acceptance")
        for ((world, m, K, kind), runs) in cells, arm in (:counts, ARMS...), (k, low) in enumerate(BINS), h in 1:2
            K == 4 || continue
            v = [mean(r.out[arm].bins[i, k, h] for r in runs) for i in 1:4]
            all(isnan, v) || println(io, join([world, round(Int, 1 / m), kind, arm, low, ("trained", "held out")[h], number.(v)...], '\t'))
        end
    end
    open(joinpath(dir, "sensitivity.tsv"), "w") do io          # the main cell with another rate or more steps
        println(io, join(["change", "arm", (string(c, s) for c in COLUMNS for s in ("", "_pm"))..., "failed_seeds"], '\t'))
        for (change, runs) in sensitivity, arm in NAMES
            (haskey(runs[1].out, arm) && arm != :exact) || continue
            v = [interval(values_of(runs, arm, c)) for c in COLUMNS]
            println(io, join([change, arm, (number(y) for (a, _, h) in v for y in (a, h - a))..., count(>=(0.25), values_of(runs, arm, :rare))], '\t'))
        end
    end
    open(joinpath(dir, "seeds.tsv"), "w") do io                # the main cell, every seed
        println(io, join(["seed", "arm", COLUMNS...], '\t'))
        runs = cells[findfirst(c -> c[1] == MAIN, cells)][2]
        for (seed, r) in zip(SEEDS, runs), arm in NAMES
            arm != :exact && haskey(r.out, arm) && println(io, join([seed, arm, (number(getproperty(r.out[arm], c)) for c in COLUMNS)...], '\t'))
        end
    end
end

"""
Added after the first full run: is it the queries that repair, or the weights? The joint loss on data in which both
sources have the same weight, so with 1/frequency of S as in `rare`. `balanced` is that model; `restored` is the same
model times a factor on S that gives S its frequency in the data again. Returns the runs with these two arms added.
"""
function balanced(world, m, K, kind, runs)
    return fetch.([Threads.@spawn begin
        p, counts = table(world, m), data(world, m, seed)
        held = hold_out(stream(2, seed), world, kind)
        by_source = sums(counts, 1)
        θ, n = train(stream(4, 5, seed), start(stream(3, K, seed), K), K, counts ./ by_source, [FULL], :joint)
        @assert n == STEPS * UNITS
        q = model_table(θ, K)
        back = q .* by_source ./ N ./ sums(q, 1)
        merge(run, (; out = merge(run.out, Dict(:balanced => measure(world, m, p, q, held), :restored => measure(world, m, p, back, held)))))
    end for (seed, run) in zip(SEEDS, runs)])
end

const MAIN = (:copy, 1/64, 4, :random)
function main()
    self_test()
    cells = Pair[]
    for world in (:copy, :weights), K in CLASSES, kind in (:random, :direction), m in MASSES
        runs = cell(world, m, K, kind)
        K > 3 && m < 1/2 && kind == :random && (runs = balanced(world, m, K, kind, runs))
        push!(cells, (world, m, K, kind) => runs)
        show_cell(label(world, m, K, kind), runs)
        K == 4 && m == 1/64 && show_bins(runs)
        flush(stdout)
    end
    println("\nGradients of a log marginal per run and seconds (mean): ",
            join([(c = [r.cost[arm] for (_, runs) in cells for r in runs]; @sprintf("%s %d, %.2f s", arm, c[1][1], mean(last.(c)))) for arm in ARMS], "; "))
    sensitivity = Pair[]
    for (change, kw) in (SMOKE ? (("rate 0.1", (; rate = 0.1)),) :
                         (("rate 0.01", (; rate = 0.01)), ("rate 0.1", (; rate = 0.1)), ("four times the steps", (; steps = 4STEPS))))
        runs = cell(MAIN...; kw...)
        push!(sensitivity, change => runs)
        show_cell(string("sensitivity, ", change, ": ", label(MAIN...)), runs)
    end
    haskey(ENV, "OUT") && write_tables(ENV["OUT"], cells, sensitivity)
    # the controls that must succeed
    for (key, runs) in cells
        world, m, K, kind = key
        K == 4 && @assert mean(values_of(runs, :from_exact, :rare)) < 0.25 "started at the exact parameters, the joint fit fails: $key"
        SMOKE || (m == 1/2 && K == 8 && @assert mean(values_of(runs, :joint, :rare)) < 0.1 "the joint fit fails with balanced sources: $key")
    end
    return nothing
end
main()
