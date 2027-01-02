# What a typed execution plan (I2: factors grouped by type and rule, one kernel per group) would save in a sweep. Three times per message:
#  - the library's sweep;
#  - the prototype plan of `typed_plan/plan.jl`, whose messages and residuals must equal the sweep's bit for bit;
#  - the arithmetic alone: what every message is computed from is recorded, grouped by its concrete type, and computed in typed loops: the
#    cavities, the factors' messages and the residuals, with no store, planning or dispatch. An estimate of what is left
#    for a plan to save, not a bound: on the tree of d = 1 to 3 it has taken longer than the sweep.
# And what the plan costs: the time Julia compiles in its first sweeps, after the library's sweep of the same graph has compiled.
# The second table is the first use of a graph whose structure is new, part by part, with the share that Julia spent compiling.
#
# Recorded in `lib/Mycelium.jl/src/passing.md`, "Typed execution plans, measured and not adopted (I2)".
# Run:  julia -t 1 --project=bench bench/execution_plan.jl          (one to two minutes)
# Smoke: LENTICULUM_SMOKE=true (bench/smoke.jl) runs the smallest graphs, one timed run each.

@isdefined(provenance) || include(joinpath(@__DIR__, "provenance.jl"))
abspath(PROGRAM_FILE) == (@__FILE__) && provenance()
const SMOKE_EP = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
using Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, Random, Printf, LuxCore
include(joinpath(@__DIR__, "typed_plan", "plan.jl"))
using .TypedPlans: TypedPlan, typed_sweep!

spd(rng, d) = (M = randn(rng, d, d); Matrix(Symmetric(M * M' / d + I)))
ordered(g, ps) = NamedTuple{parameter_keys(g)}((; ps...))

# relations on the links (i, j) between `n` variables of dimension `dim(i)`, a prior on each; `mixed` alternates three factor types
function links_graph(rng, n, links, dim; mixed = false)
    b, ps = GraphBuilder(), Pair{Symbol,Any}[]
    for i in 1:n
        variable!(b, Symbol(:x, i), dim(i)); p = Symbol(:p, i)
        factor!(b, p, GaussianPrior(:x, randn(rng, dim(i)), spd(rng, dim(i)))); connect!(b, p, :x, Symbol(:x, i)); push!(ps, p => (;))
    end
    for (k, (i, j)) in enumerate(links)
        f, di, dj = Symbol(:f, k), dim(i), dim(j)
        kind = mixed ? mod1(k, 3) : 1
        if kind == 1
            factor!(b, f, GaussianFactor(di => dj; noise = spd(rng, dj), channels = (:a, :b)))
            push!(ps, f => (A = randn(rng, dj, di) ./ 3, b = randn(rng, dj)))
        elseif kind == 2
            factor!(b, f, LinearConstraintFactor((a = di, b = dj), dj; noise = spd(rng, dj)))
            push!(ps, f => (A = (a = randn(rng, dj, di) ./ 3, b = Matrix(-1.0I, dj, dj)), c = randn(rng, dj)))
        else
            factor!(b, f, SwitchingConstraintFactor((a = di, b = dj), 2, dj; noise = 1.0))
            push!(ps, f => LuxCore.initialparameters(rng, SwitchingConstraintFactor((a = di, b = dj), 2, dj; noise = 1.0)))
            k_ = Symbol(:k, k); variable!(b, k_, 2); connect!(b, f, :k, k_)
        end
        connect!(b, f, :a, Symbol(:x, i)); connect!(b, f, :b, Symbol(:x, j))
    end
    g = build(b)
    return g, ordered(g, ps)
end
chain_links(n) = [(i - 1, i) for i in 2:n]
tree_links(rng, n) = [(rand(rng, 1:(i - 1)), i) for i in 2:n]
grid_links(k) = [(i + k * (j - 1), i + di + k * (j + dj - 1)) for i in 1:k for j in 1:k for (di, dj) in ((1, 0), (0, 1)) if i + di <= k && j + dj <= k]

shapes(rng, m) = (       # m: about the number of variables
    "chain, d = 1" => (links_graph(rng, m, chain_links(m), _ -> 1), tree_schedule),
    "chain, d = 4" => (links_graph(rng, m, chain_links(m), _ -> 4), tree_schedule),
    "tree, d = 1 to 3" => (links_graph(rng, m, tree_links(rng, m), i -> mod1(i, 3)), tree_schedule),
    "grid, d = 2" => (links_graph(rng, isqrt(m)^2, grid_links(isqrt(m)), _ -> 2), flooding_schedule),
    "mixed tree, d = 2" => (links_graph(rng, m, tree_links(rng, m), _ -> 2; mixed = true), tree_schedule),
)

# --- the arithmetic of a sweep with every type known -------------------------------------------------------------------------------
struct Emit{P,I,C,PS,S,O}; plan::P; inputs::I; cavity::C; ps::PS; st::S; old::O; end     # a factor -> variable message
struct Absorb{C,O}; cavity::C; old::O; end                                              # a variable -> factor message
pool(::Tuple{}) = TrivialBelief()
pool(bs::Tuple) = foldl(combine, bs; init = TrivialBelief())
message(r::Absorb) = pool(r.cavity)
message(r::Emit) = first(Mycelium._rule_message(r.plan.rule, r.plan.factor, r.plan.target, r.plan.polarity, r.inputs, pool(r.cavity), r.ps, r.st))
function kernel!(out, rs::Vector{<:Union{Emit,Absorb}})
    worst = 0.0
    for (i, r) in enumerate(rs)
        b = message(r); out[i] = b
        worst = max(worst, belief_distance(r.old, b))
    end
    return worst
end
run_groups(groups) = maximum(((out, rs),) -> kernel!(out, rs), groups)

function typed_groups(g, sched, ps, s)
    recs = Dict{DataType,Vector{Any}}()
    belief(m, e) = m[e] === nothing ? nothing : m[e].belief
    for t in tasks(sched)
        e = g.edges[t.edge]
        cavity = Tuple(belief(s.to_variable, ei) for ei in g.edges_of_variable[e.variable] if ei != t.edge && s.to_variable[ei] !== nothing)
        r = if t.kind === :to_factor
            Absorb(cavity, belief(s.to_factor, t.edge))
        else
            plan = Mycelium._emit_plan(s, g, e.factor, t.edge)
            plan === nothing && continue
            fn = factornode(g, e.factor); key = Mycelium.parameter_key(fn)
            inputs = Mycelium._inputs(s, g, e.factor, Mycelium.available_channels(s, g, e.factor; skip = t.edge))
            Emit(plan, inputs, cavity, Mycelium._factor_parameters(fn, getfield(ps, key)), (;), belief(s.to_variable, t.edge))
        end
        push!(get!(recs, typeof(r), Any[]), r)
    end
    return [(r = identity.(rs); O = Union{unique(typeof(message(x)) for x in r)...}; (Vector{O}(undef, length(r)), r)) for rs in values(recs)]
end

best(f, n) = (f(); GC.gc(); minimum(_ -> @elapsed(f()), 1:(SMOKE_EP ? 1 : n)))

bits(b::GaussianBelief) = (b.η, b.Λ, b.improper)
bits(b::ExtendedGaussian) = (b.μ, b.Σ, b.D)
bits(b::MixtureBelief) = (map(bits, b.components), b.logw)
bits(b::CategoricalBelief) = b.logp
bits(::TrivialBelief) = nothing
messages(s) = [bits(m.belief) for dir in (s.to_variable, s.to_factor) for m in dir if m !== nothing]

function sweep_row(name, (g, ps), schedule)
    sched = schedule(g); s = MessageStore(g); st = map(_ -> (;), ps)
    c = MessageStore(g); p = TypedPlan(g, sched); compiling = 0.0
    for _ in 1:5                                    # the plan's kernels settle in the fourth sweep at the latest
        res, _ = sweep!(s, g, sched, ps, st)
        (planned, _), _, ms = timed(() -> typed_sweep!(c, g, p, ps, st))
        compiling += ms
        planned === res && isequal(messages(c), messages(s)) || error("$name: the planned sweep differs")
    end
    groups = typed_groups(g, sched, ps, s); run_groups(groups)
    n = length(tasks(sched))
    plain, planned, alone = (best(f, 15) for f in (() -> sweep!(s, g, sched, ps, st), () -> typed_sweep!(c, g, p, ps, st), () -> run_groups(groups)))
    @printf("| %s | %d | %.2f | %.2f | %.2f | %.0f %% | %d | %.1f | %s |\n", name, n, 1e6plain / n, 1e6planned / n, 1e6alone / n,
            100 * (1 - planned / plain), length(unique(map(typeof, p.kernels))), compiling / 1e3,
            planned < plain ? string(round(Int, compiling / (1e3 * (plain - planned)))) : "never")
end

# --- the first use of a new structure ------------------------------------------------------------------------------------------------
function timed(f)
    Base.cumulative_compile_timing(true)
    c0, t0 = first(Base.cumulative_compile_time_ns()), time_ns()
    r = f()
    t, c = time_ns() - t0, first(Base.cumulative_compile_time_ns()) - c0
    Base.cumulative_compile_timing(false)
    return r, t / 1e6, c / 1e6
end
function first_row(name, (g, ps0), sched; print = true)
    ps, st = Ref{Any}(ps0), Ref{Any}(map(_ -> (;), ps0))        # closures over the trees would themselves be compiled for every structure
    s = Ref{Any}()
    calls = (() -> (s[] = last(infer!(g, sched, ps[], st[]; maxsweeps = 5))), () -> scalar_free_energy(s[], g, ps[], st[]),
             () -> free_energy_gradient(s[], g, ps[], st[]))
    cells = map(calls) do f
        _, t, c = timed(f)
        @sprintf("%.0f (%.0f) | %.1f", t, c, 1e3best(f, 3))
    end
    print && println("| ", name, " | ", length(g.factors), " | ", join(cells, " | "), " |")
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    m = SMOKE_EP ? 9 : 400
    println("| graph | messages | sweep, μs per message | typed plan | arithmetic alone | plan saves | kernels | compiling them, s | sweeps to pay that back |\n|---|---|---|---|---|---|---|---|---|")
    for (name, (gp, schedule)) in shapes(Xoshiro(1), m); Base.invokelatest(sweep_row, name, gp, schedule); end
    println("\nFirst use of a new structure, ms (of it compiling); the same factor and belief types were used before.\n")
    println("| graph | factors | `infer!` | warm | free energy | warm | gradient | warm |\n|---|---|---|---|---|---|---|---|")
    r = Xoshiro(2)
    for (name, links, schedule) in (("tree", n -> tree_links(r, n), tree_schedule), ("grid", n -> grid_links(isqrt(n)), flooding_schedule)),
        n in (SMOKE_EP ? (9, 16) : (9, 16, 25, 100, 225))       # the two smallest compile what every structure shares
        gp = links_graph(r, n, links(n), _ -> 2)
        first_row(name, gp, schedule(first(gp)); print = SMOKE_EP || n > 16)
    end
end
