# Training through inference when a query has several answers (Feature Backlog L23, T7): which branches survive, and with
# what weight, when the answer that is differentiated is any one, the nearest to the target (forward), or a state matched
# to an answer that no other state has (reverse). Recorded in `examples/branch_exploration.md`.
#
# Run: julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/branch_exploration.jl
#
# The relation to learn is the circle with x clamped: y = ±√(1 - x²). Both learners start from a wrong relation:
#   - a mixture with 64 free means (closed form). Starts: "displaced", both arcs flattened to 0.8 of their height;
#     "extra", the same with a third branch y = 0; "one arc", the upper arc alone; "learned", trained by denoising on "3:1" rows;
#   - an energy network, pretrained by denoising: on the flattened circle ("displaced"), or on "3:1" rows ("learned").
# Rows: "all", every input once with each of its answers; "3:1", four rows per input, the upper answer with probability 3/4.
# Rules, all with 128 solves per step (rows × K), the starts y ~ N(0, 1), solved without gradients:
#   - single: K = 1, the answer reached is graded against the row's target;
#   - forward: K = 2, 4, 16, of the converged stable answers the one nearest the row's target is graded against it;
#   - reverse: K = 1, graded against the nearest answer of its input that no earlier row of it has (all free again at 75 %);
#   - both: forward chooses the state, reverse its target (the paper's order);
#   - matched: the distinct answers found from K = 16 starts, paired one to one with the valid answers, nearest pair first;
#   - denoising: no inference, the denoising loss on 32 rows; "with forward": the sum of the two gradients, each clipped.
# First the gradients: the pathwise gradient that the rules follow against the derivative of the expected loss by differences
# (they differ by the change of the basins), and against that of the conditional likelihood.
# Smoke: LENTICULUM_SMOKE=true.
using VariationalDiffusion, Lux, LuxCore, Optimisers, Zygote, ForwardDiff
using ADTypes: AutoForwardDiff, AutoZygote
using DifferentiationInterface: SecondOrder
using LinearAlgebra, Printf, Random, Statistics

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const SCHED = VPSDE()
const NODES = noisefree_nodes(2; levels = range(0.002, 0.05; length = 4))
const λ = density_lambda(SCHED, NODES)                         # the field is that of a mean negative log-density
const ρ = [Inf, 0.0]                                           # x clamped, y free
const τ = 0.1                                                  # an answer counts for a branch within this distance
const X_TEST = range(-0.8, 0.8; length = SMOKE ? 3 : 17)
const SOLVES = 128                                             # per step
const RULES = [(name = "single", kind = :forward, K = 1), (name = "forward, K = 2", kind = :forward, K = 2), (name = "forward, K = 4", kind = :forward, K = 4),
               (name = "forward, K = 16", kind = :forward, K = 16), (name = "reverse", kind = :reverse, K = 1), (name = "both, K = 4", kind = :both, K = 4),
               (name = "both, K = 16", kind = :both, K = 16), (name = "matched, K = 16", kind = :matched, K = 16), (name = "denoising", kind = :denoising, K = 0),
               (name = "denoising with forward", kind = :sum, K = 16)]
answers(x) = (y = sqrt(1 - x^2); (y, -y))
relation(pred) = ImplicitDiffusion(pred, NODES; λ, batched = true)

# --- the rows and the targets -------------------------------------------------------------------------
"Inputs, targets, and the input each row belongs to."
function draw_rows(rng, law, B)
    r = law === :all ? 2 : 4
    x = repeat(1.8 .* rand(rng, B ÷ r) .- 0.9; inner = r)
    y = [law === :all ? answers(x[i])[mod1(i, 2)] : answers(x[i])[rand(rng) < 0.75 ? 1 : 2] for i in eachindex(x)]
    return (x, y, repeat(1:(B ÷ r); inner = r))
end
"The nearest answer not yet used by an earlier state of the same input; all are free again once 75 % are used."
function unused_answer!(used, y, x)
    free = [a for a in eachindex(answers(x)) if !(a in used)]
    a = free[argmin([abs(answers(x)[a] - y) for a in free])]
    push!(used, a)
    length(used) ≥ 0.75 * length(answers(x)) && empty!(used)
    return answers(x)[a]
end

# --- one gradient -------------------------------------------------------------------------------------
add(a::NamedTuple, b::NamedTuple) = map(add, a, b)
add(a, b) = a .+ b
rescale(a::NamedTuple, c) = map(v -> rescale(v, c), a)
rescale(a, c) = c .* a
"Pairs of an answer found and a valid one, nearest first, none used twice."
function matched_pairs(sols, targets)
    pairs, S, T = Tuple{Int,Int}[], collect(eachindex(sols)), collect(eachindex(targets))
    while !isempty(S) && !isempty(T)
        _, i, j = minimum((abs(sols[i].z[2] - targets[j]), i, j) for i in S for j in T)
        push!(pairs, (i, j)); filter!(!=(i), S); filter!(!=(j), T)
    end
    return pairs
end
distinct(sols) = [s for (i, s) in enumerate(sols) if all(r -> abs(r.z[2] - s.z[2]) > 1e-3, sols[1:(i - 1)])]
"The mean over the graded answers of the pathwise gradient of ½(y* - target)²; `nothing` if no row has a stable answer."
function inference_gradient(m, ps, st, rng, rule, law)
    K = rule.K
    x, y, input = draw_rows(rng, law, SOLVES ÷ K)
    rule.kind === :matched && (x = 1.8 .* rand(rng, SOLVES ÷ K) .- 0.9)
    B = length(x)
    Z₀ = [repeat(x; inner = K)'; zeros(1, K * B)]
    sols, _ = implicit_infer_many(m, Z₀, ρ, ps, st; Z_init = [Z₀[1:1, :]; randn(rng, 1, K * B)])
    used = [Int[] for _ in 1:maximum(input)]
    g, n, dropped = nothing, 0, 0
    for b in 1:B
        good = filter(s -> s.converged && s.stable, sols[(K * (b - 1) + 1):(K * b)])
        isempty(good) && (dropped += 1; continue)
        graded = if rule.kind === :matched
            d = distinct(good)
            [(d[i], answers(x[b])[j]) for (i, j) in matched_pairs(d, answers(x[b]))]
        else
            sol = good[argmin([abs(s.z[2] - y[b]) for s in good])]
            [(sol, rule.kind in (:reverse, :both) ? unused_answer!(used[input[b]], sol.z[2], x[b]) : y[b])]
        end
        for (sol, target) in graded
            ḡ = implicit_pullback(m, sol, [x[b], 0.0], ρ, [0.0, sol.z[2] - target], ps, st).ps
            g, n = g === nothing ? ḡ : add(g, ḡ), n + 1
        end
    end
    return (g === nothing ? nothing : rescale(g, 1 / n), K * B, dropped)
end
total(a::NamedTuple) = sum(total, values(a))
total(a) = sum(abs2, a)
clip(g) = rescale(g, 1 / max(1, sqrt(total(g))))
function denoise(pred, ps, st, rng, law, B = 32)
    x, y, _ = draw_rows(rng, law, B)
    return denoising_gradient(pred, [x'; y'] .+ 0.03 .* randn(rng, 2, B), 0.001 .+ 0.4 .* rand(rng, 1, B) .^ 2, randn(rng, 2, B), ps, st)[2]
end

# --- training and measurement -------------------------------------------------------------------------
function train(pred, ps, st, rule, law, seed; steps, lr)
    rng, m = Xoshiro(seed), relation(pred)
    ps = deepcopy(ps)                                          # `update!` writes into the arrays, which the other rules start from
    opt = Optimisers.setup(OptimiserChain(ClipNorm(1.0), Optimisers.Adam(lr)), ps)
    solves = dropped = 0
    for k in 1:steps
        k == 1 + 2steps ÷ 3 && Optimisers.adjust!(opt, lr / 5)
        g = rule.kind in (:denoising, :sum) ? denoise(pred, ps, st, rng, law) : nothing
        if rule.kind !== :denoising
            h, s, d = inference_gradient(m, ps, st, rng, rule, law)
            solves += s; dropped += d
            h === nothing || (g = g === nothing ? h : add(clip(g), clip(h)))
        end
        g === nothing && continue
        opt, ps = Optimisers.update!(opt, ps, g)
    end
    return (ps, solves, dropped)
end
"Standard normal quantiles, the starts of the measurement."
function quantiles(n)
    g = range(-5, 5; length = 20_001)
    c = cumsum(exp.(-g .^ 2 ./ 2)); c ./= c[end]
    return [g[searchsortedfirst(c, (i - 0.5) / n)] for i in 1:n]
end
"Half the distance between the outermost answers on the two sides, relative to the circle's; 0 if they do not lie on both."
height(roots, y) = (any(>(0), roots) && any(<(0), roots)) ? (maximum(roots) - minimum(roots)) / 2y : 0.0
const STARTS = quantiles(SMOKE ? 5 : 40)
function measure(pred, ps, st)
    m = relation(pred)
    fine = range(-2, 2; length = 801)
    rows = map(X_TEST) do x
        Z₀ = repeat([x, 0.0], 1, length(STARTS))
        sols, _ = implicit_infer_many(m, Z₀, ρ, ps, st; Z_init = [Z₀[1:1, :]; STARTS'])
        ends = [s.converged && s.stable ? s.z[2] : NaN for s in sols]
        roots = Float64[]
        foreach(y -> isnan(y) || any(r -> abs(r - y) < 1e-3, roots) || push!(roots, y), ends)
        near(a) = minimum(abs.(roots .- a); init = Inf)
        off(y) = minimum(abs.(answers(x) .- y))
        up, low = near.(answers(x))
        U = [first(implicit_energy(m, [x, y], ps, st)) for y in fine]
        p = exp.(minimum(U) .- U); p ./= sum(p)
        laplace = map(r -> begin
            z = [x, r]
            exp(minimum(U) - first(implicit_energy(m, z, ps, st))) / sqrt(only(prior_jacobian(m, z, ps, st; coords = [false, true])))
        end, roots)
        (; upper = up < τ, lower = low < τ, both = max(up, low) < τ, error = min(max(up, low), 2.0), height = height(roots, answers(x)[1]), extra = count(>(τ) ∘ off, roots),
         valid = count(y -> !isnan(y) && off(y) < τ, ends) / length(ends), visited = count(>(0), ends) / max(1, count(!isnan, ends)),
         laplace = isempty(roots) ? NaN : sum(laplace[roots .> 0]; init = 0.0) / sum(laplace), density = sum(p[fine .> 0]))
    end
    return NamedTuple{keys(rows[1])}(Tuple(mean(getfield.(rows, k)) for k in keys(rows[1])))
end

# --- the learners -------------------------------------------------------------------------------------
function mixture(start, seed)
    if start === :learned
        pred, ps, st = mixture(:displaced, seed)
        q, = train(pred, ps, st, last(RULES, 2)[1], :law, 50 + seed; steps = SMOKE ? 2 : 1000, lr = 0.003)
        return (pred, q, st)
    end
    rng = Xoshiro(100 + seed)
    arc(n, sign) = [cos.(range(0, π; length = n))'; sign .* 0.8 .* sin.(range(0, π; length = n))']
    μ = start === :displaced ? [arc(32, 1) arc(32, -1)] : start === :one_arc ? arc(64, 1) :
        [arc(24, 1) arc(24, -1) [range(-1, 1; length = 16)'; zeros(1, 16)]]
    pred = NoisePredictor(GaussianMixtureEps(SCHED, μ .+ 0.01 .* randn(rng, size(μ)); s = 0.05), SCHED)
    return (pred, LuxCore.setup(rng, pred)...)
end
embed(t) = vcat(sin.((2π .* t) .* [0.5, 1.0, 2.0, 4.0]), cos.((2π .* t) .* [0.5, 1.0, 2.0, 4.0]))
net_input(x, t) = vcat(x, embed(t) .* ones(1, size(x, 2)))
f64(x::NamedTuple) = map(f64, x)
f64(x) = Float64.(x)
function network(start, seed)
    rng = Xoshiro(200 + seed)
    net = Chain(Dense(10 => 48, swish), Dense(48 => 48, swish), Dense(48 => 1))
    pred = NoisePredictor(EnergyNetwork(net), SCHED; input = net_input, ad = SecondOrder(AutoForwardDiff(), AutoZygote()))
    ps, st = Lux.setup(rng, net)
    ps = f64(ps)
    opt, steps = Optimisers.setup(Optimisers.Adam(3e-3), ps), SMOKE ? 3 : 4000
    for k in 1:steps
        k == 1 + 2steps ÷ 3 && Optimisers.adjust!(opt, 5e-4)
        φ = 2π .* rand(rng, 1, 256)
        x, y, _ = draw_rows(rng, :law, 256)
        z = (start === :learned ? [x'; y'] : [cos.(φ); 0.8 .* sin.(φ)]) .+ 0.03 .* randn(rng, 2, 256)
        t = 0.001 .+ 0.999 .* rand(rng, 1, 256) .^ 2
        opt, ps = Optimisers.update!(opt, ps, denoising_gradient(pred, z, t, randn(rng, 2, 256), ps, st)[2])
    end
    return (pred, ps, st)
end

# --- which gradient ------------------------------------------------------------------------------------
"""
On random mixtures at one input, the derivative along a random direction of the means of: the expected loss of a rule over
its starts, by central differences; the same with the basins held fixed, which is what the adjoint returns; and
-log p(y | x) of the relation. The starts y ~ N(0, 1) enter through the exact mass of each basin (edges by bisection).
"""
function gradient_check(seed)
    rng = Xoshiro(300 + seed)
    pred, ps, st = mixture(:displaced, seed)
    m, x = relation(pred), 1.2 * rand(rng) - 0.6
    y = answers(x)[rand(rng, 1:2)] + 0.05 * randn(rng)
    d = randn(rng, size(ps.μ)); d ./= norm(d)
    solve(q, start) = first(implicit_infer(m, [x, 0.0], ρ, q, st; z_init = [x, start]))
    Φ(b) = (g = range(-8, b; length = 4001); step(g) * (sum(exp, -g .^ 2 ./ 2) - exp(-b^2 / 2) / 2) / sqrt(2π))
    function parts(q)
        low, up = solve(q, -1.0), solve(q, 1.0)
        a, b = -1.0, 1.0
        while b - a > 1e-9
            c = (a + b) / 2
            abs(solve(q, c).z[2] - low.z[2]) < 1e-6 ? (a = c) : (b = c)
        end
        return (low, up, Φ(a))
    end
    loss(s) = (s.z[2] - y)^2 / 2
    low, up, P = parts(ps)
    # the mass with which each of the two losses is selected
    single(l, u, P) = P * loss(l) + (1 - P) * loss(u)
    mass(P) = (k = 4; loss(low) < loss(up) ? (1 - (1 - P)^k, (1 - P)^k) : (P^k, 1 - P^k))
    forward(l, u, P) = ((a, b) = mass(P); a * loss(l) + b * loss(u))
    h = 1e-4
    at(s) = parts((μ = ps.μ .+ s .* d,))
    slope(f) = (f(at(h)...) - f(at(-h)...)) / 2h
    grad(s) = implicit_pullback(m, s, [x, 0.0], ρ, [0.0, s.z[2] - y], ps, st).ps.μ
    gl, gu = grad(low), grad(up)
    a, b = mass(P)
    logp(q) = (g = range(-2.5, 2.5; length = 2001); U = [first(implicit_energy(m, [x, v], q, st)) for v in g];
               -first(implicit_energy(m, [x, y], q, st)) - (c = -minimum(U); c + log(sum(exp.(-U .- c)) * step(g))))
    nll = -(logp((μ = ps.μ .+ h .* d,)) - logp((μ = ps.μ .- h .* d,))) / 2h
    return (; single = (slope(single), dot(P .* gl .+ (1 - P) .* gu, d)), forward = (slope(forward), dot(a .* gl .+ b .* gu, d)),
            frozen = slope((l, u, _) -> min(loss(l), loss(u))), nearest = dot(loss(low) < loss(up) ? gl : gu, d), nll)
end

# --- the report ----------------------------------------------------------------------------------------
function table(learner, start, law, seeds; steps, lr, rules = RULES)
    jobs = [(rule, s) for rule in rules for s in seeds]
    models = Dict(s => learner(start, s) for s in seeds)
    before = [measure(models[s]...) for s in seeds]
    start_ps = deepcopy(Dict(s => models[s][2] for s in seeds))
    tasks = map(jobs) do (rule, s)
        Threads.@spawn begin
            pred, ps, st = models[s]
            clock = @elapsed ((q, solves, dropped) = train(pred, ps, st, rule, law, s; steps, lr))
            (; rule, clock, solves, dropped, m = measure(pred, q, st))
        end
    end
    done = fetch.(tasks)
    all(s -> total(add(models[s][2], rescale(start_ps[s], -1))) == 0, seeds) || error("a run changed the model it started from")
    line(name, ms, tail) = (avg(k) = mean(getfield.(ms, k)); sd(k) = length(ms) > 1 ? std(getfield.(ms, k)) : 0.0;
        @printf("| %-22s | %.2f ± %.2f | %.2f | %.2f | %.3f | %.2f | %.2f | %.2f | %.2f | %.2f ± %.2f | %.2f | %s |\n", name, avg(:both), sd(:both), avg(:upper), avg(:lower),
                avg(:error), avg(:height), avg(:extra), avg(:valid), avg(:visited), avg(:density), sd(:density), avg(:laplace), tail))
    println("\n### $learner, start: $start, rows: $law, $steps steps, $(length(seeds)) seeds\n")
    println("| rule | both kept | upper | lower | worse error | height | extra roots | valid | visits upper | density upper | Laplace upper | solves, dropped, s |")
    println("|---|---|---|---|---|---|---|---|---|---|---|---|")
    line("before", before, "")
    for rule in rules
        rs = [r for r in done if r.rule == rule]
        line(rule.name, getfield.(rs, :m), @sprintf("%d, %.1f, %.0f", rs[1].solves, mean(getfield.(rs, :dropped)), mean(getfield.(rs, :clock))))
    end
    flush(stdout)
end

function report()
    BLAS.set_num_threads(1)
    n = SMOKE ? 2 : 200
    checks = fetch.([Threads.@spawn gradient_check(s) for s in 1:n])
    println("Slopes along random directions, $n random mixtures: median |difference| / median |slope of the expected loss|, and the correlation")
    cmp(name, a, b) = @printf("  %-58s %.1e  %.3f\n", name, median(abs.(a .- b)) / median(abs.(a)), n > 2 ? cor(a, b) : NaN)
    f = [c.frozen for c in checks]
    cmp("nearest answer, all branches found: differences, adjoint", f, [c.nearest for c in checks])
    cmp("single, expected over starts: differences, adjoint", [c.single[1] for c in checks], [c.single[2] for c in checks])
    cmp("forward, K = 4, expected: differences, adjoint", [c.forward[1] for c in checks], [c.forward[2] for c in checks])
    nll = [c.nll for c in checks]
    n > 2 && @printf("  correlation with the slope of -log p(y|x): nearest %.3f, single %.3f; opposite signs: %.2f, %.2f\n", cor(nll, f), cor(nll, [c.single[2] for c in checks]),
            mean(sign.(nll) .!= sign.(f)), mean(sign.(nll) .!= sign.([c.single[2] for c in checks])))
    flush(stdout)
    for (start, law) in ((:displaced, :all), (:displaced, :law), (:extra, :all), (:one_arc, :all), (:learned, :law))
        table(mixture, start, law, 1:(SMOKE ? 1 : 4); steps = SMOKE ? 2 : 300, lr = 0.003)
    end
    for (start, law) in ((:displaced, :all), (:learned, :law))
        table(network, start, law, 1:(SMOKE ? 1 : 3); steps = SMOKE ? 2 : 150, lr = 3e-4)
    end
end
@isdefined(EXPLORATION_SETUP_ONLY) || report()
