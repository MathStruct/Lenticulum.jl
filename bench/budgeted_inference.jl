# I55: how good is the predicted cost of `inference_methods`, and how often does a certificate fail?
# The results are recorded in `lib/Mycelium.jl/src/budgeted.md`.
#
# 1. Predicted operations against seconds, per method: the spread of seconds per operation over the graphs.
# 2. The choice by the prediction against the fastest of the methods that were certified.
# 3. Predicted memory against the bytes that were allocated.
# 4. Cut loops: how often the bound reaches a requested error, and how far it is above the error.
#   julia --project=bench bench/budgeted_inference.jl    (about a minute; LENTICULUM_SMOKE=true: few graphs)
using LenticulumCore, Mycelium
using Printf: @printf
using Random: Xoshiro
using Statistics: median

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const nt = (;)

name(v) = Symbol(:v, v)
function pairwise(rng, n, K, E, β)
    b = GraphBuilder()
    foreach(v -> variable!(b, name(v), K), 1:n)
    for (f, (i, j)) in enumerate(E)
        factor!(b, Symbol(:f, f), TableFactor((x = K, y = K), β .* randn(rng, K, K)))
        connect!(b, Symbol(:f, f), :x, name(i)); connect!(b, Symbol(:f, f), :y, name(j))
    end
    for v in 1:n
        factor!(b, Symbol(:u, v), TableFactor((x = K,), randn(rng, K) ./ 2)); connect!(b, Symbol(:u, v), :x, name(v))
    end
    return build(b)
end
chain(n) = [(i, i + 1) for i in 1:n-1]
ring(n) = [chain(n); [(n, 1)]]
grid(r, c) = [[((i - 1) * c + j, (i - 1) * c + j + 1) for i in 1:r for j in 1:c-1]; [((i - 1) * c + j, i * c + j) for i in 1:r-1 for j in 1:c]]

"The smallest of a few times, after a first run that compiles."
function seconds(f)
    f()
    t = @elapsed f()
    for _ in 1:(SMOKE ? 1 : clamp(round(Int, 0.05 / t), 2, 50))
        t = min(t, @elapsed f())
    end
    return t
end

"The run of one method alone, without the planning."
function runner(g, p, m)
    m.method === :elimination && return () -> Mycelium._run_elimination(p, m)
    m.method === :tree_messages && return () -> Mycelium._run_tree(g, p, m, nt, nt)
    m.method === :cut_messages && return () -> Mycelium._run_cut(g, p, m, nt, nt, 50)
    m.method === :messages && return () -> Mycelium._run_messages(g, p, nt, nt, 50)
    c, _ = Mycelium._whole_cluster(g)
    return () -> Mycelium._run_cluster(g, p, c, m, nt)
end

const shapes = [("chain", 5, chain(5)), ("chain", 20, chain(20)), ("chain", 100, chain(100)), ("ring", 6, ring(6)), ("ring", 30, ring(30)),
    ("grid", 9, grid(3, 3)), ("grid", 20, grid(4, 5)), ("grid", 36, grid(6, 6)), ("grid", 64, grid(8, 8))]
const cases = [(s, n, K, E) for (s, n, E) in (SMOKE ? shapes[[1, 4]] : shapes) for K in (SMOKE ? (2,) : (2, 4, 8))]

function costs()
    rng = Xoshiro(1)
    rate = Dict(m => Float64[] for m in (:elimination, :tree_messages, :cluster, :cut_messages, :messages))
    bytes, loss, plans = Float64[], Float64[], Float64[]
    println("graph    n  states  method          predicted ops  counted/predicted  seconds     ns per operation")
    for (shape, n, K, E) in cases
        g = pairwise(rng, n, K, E, 0.1)
        ms = inference_methods(g, :v1, nt, nt)
        times = Dict{Symbol,Float64}()
        problem = Mycelium._budget_problem(g, :v1, nt, nt)
        planning = seconds(() -> inference_methods(g, :v1, nt, nt)); push!(plans, planning)
        for m in ms
            haskey(rate, m.method) && property_status(m, :applicable) === :verified && m.cost < (SMOKE ? 1e5 : 2e7) || continue
            a = budgeted_infer(g, :v1, nt, nt; methods = m.method)
            run = runner(g, problem, m)
            t = seconds(run); times[m.method] = t
            push!(rate[m.method], 1e9t / a.operations)
            m.method === :elimination && push!(bytes, (@allocated run()) / m.memory)
            @printf("%-6s %3d  %d       %-14s  %9.3g      %5.2f              %.2e    %.3g\n", shape, n, K, m.method, m.cost, a.operations / m.cost, t, 1e9t / a.operations)
        end
        certified = [m for m in ms if haskey(times, m.method) && m.error <= 1e-6]
        length(certified) > 1 && push!(loss, times[argmin(m -> m.cost, certified).method] / minimum(times[m.method] for m in certified))
    end
    @printf("\nplanning: median %.2e s, largest %.2e s; it is not part of the times above\n", median(plans), maximum(plans))
    println("ns per operation: median, smallest, largest")
    for (m, r) in sort(collect(rate); by = first)
        isempty(r) || @printf("%-14s  %8.3g %8.3g %8.3g  (%d graphs)\n", m, median(r), extrema(r)..., length(r))
    end
    isempty(loss) || @printf("time of the chosen certified method / time of the fastest: median %.2f, largest %.2f (%d graphs with a choice)\n", median(loss), maximum(loss), length(loss))
    @printf("bytes allocated by elimination / predicted peak: median %.1f, smallest %.1f, largest %.1f\n", median(bytes), extrema(bytes)...)
end

function cuts()
    println("\nCut loops, graphs of 2 states, requested error 0.1, all variables: share certified before the run, after it, median bound / error")
    for (shape, n, E) in (("ring", 6, ring(6)), ("grid", 9, grid(3, 3))), β in (0.01, 0.03, 0.1, 0.3, 1.0)
        rng = Xoshiro(7); before = after = 0; ratio = Float64[]; N = SMOKE ? 3 : 100
        for _ in 1:N
            g = pairwise(rng, n, 2, E, β); q = name.(1:n)
            m = only(m for m in inference_methods(g, q, nt, nt) if m.method === :cut_messages)
            a = budgeted_infer(g, q, nt, nt, InferenceBudget(error = 0.1); methods = :cut_messages)
            e = budgeted_infer(g, q, nt, nt; methods = :elimination)
            worst = maximum(sum(abs, exp.(x.logp) .- exp.(y.logp)) / 2 for (x, y) in zip(a.marginals, e.marginals))
            worst <= a.error || error("the bound $(a.error) is below the error $worst")
            before += m.error <= 0.1; after += a.error <= 0.1; push!(ratio, a.error / max(worst, 1e-15))
        end
        @printf("%-5s β = %-5s %3d%%  %3d%%  %.3g\n", shape, β, round(Int, 100before / N), round(Int, 100after / N), median(ratio))
    end
end
costs()
cuts()
