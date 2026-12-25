# Q51: what do the first calls of the other paths cost, and what would a precompile workload in the package save of it?
# One mode per process: `switches`, `cluster`, `deq`, `flow`, `query`, `gradient`.
#   julia --project=bench bench/first_call_paths.jl switches          numbers in `lib/Lenticulum.jl/src/precompile.md`
# Each path runs on a first model and then on another one with types (or a graph structure) of its own. A workload cannot know the user's
# types, so the second time is about what would remain with one, and the difference is the most it could save.
const MODE = isempty(ARGS) ? "switches" : only(ARGS)
const MODES = ("switches", "cluster", "deq", "flow", "query", "gradient")
MODE in MODES || error("unknown mode $MODE, not one of $MODES")
const PACKAGE = MODE in ("switches", "cluster") ? :Lenticulum : MODE in ("deq", "flow") ? :ImplicitLayers : :VariationalDiffusion
const USING = @elapsed @eval using $PACKAGE
@eval using LenticulumCore, Mycelium, LinearAlgebra, LuxCore, Random
if MODE in ("deq", "flow", "query", "gradient")
    @eval using ADTypes, DifferentiationInterface, Lux, Zygote
end

# --- a chain of scalar states with a two-outcome switch on every step, alone or with everything in one cluster ---
function switching_chain(T, one)
    b = GraphBuilder(); m(x) = fill(x, 1, 1)
    ps = Pair{Symbol,Any}[:prior => (;), :obs => (A = (x = m(1.0), y = m(-1.0)), c = [0.0]),
                          :dyn => (A = (a = m(-one), b = m(1.0)), b = [-1.0 1.0], logw = log.([0.4, 0.6]))]
    foreach(t -> (variable!(b, Symbol(:x, t), 1); variable!(b, Symbol(:y, t), 1)), 1:T)
    factor!(b, :prior, GaussianPrior(:x, 0.0, 1.0)); connect!(b, :prior, :x, :x1)
    for t in 1:T
        o, d = Symbol(:o, t), Symbol(:d, t)
        factor!(b, d, DataFactor(:y, [sin(t)])); connect!(b, d, :y, Symbol(:y, t); direction = Emitting()); push!(ps, d => (;))
        factor!(b, o, LinearConstraintFactor((x = 1, y = 1), 1; noise = 0.3); params = :obs)
        connect!(b, o, :x, Symbol(:x, t)); connect!(b, o, :y, Symbol(:y, t))
        t == T && continue
        f, k = Symbol(:f, t), Symbol(:k, t); variable!(b, k, 2)
        factor!(b, f, SwitchingConstraintFactor((a = 1, b = 1), 2, 1; noise = 0.1); params = :dyn)
        connect!(b, f, :a, Symbol(:x, t)); connect!(b, f, :b, Symbol(:x, t + 1)); connect!(b, f, :k, k)
    end
    return build(b), (; ps...)
end
function switches(timed, second)
    g, ps = timed(() -> switching_chain(second ? 5 : 4, second ? 0.8 : 1.0), "build")
    s = last(timed(() -> infer!(g, tree_schedule(g), ps, (;)), "tree"))
    timed(() -> moment_match(marginal(s, g, 1)), "marginal")            # the free energy of mixture messages needs a cluster
end
function clusters(timed, second)
    g, ps = switching_chain(second ? 5 : 4, second ? 0.8 : 1.0)
    gc, pc = timed(() -> (gc = cluster(g, :all, [f.name for f in g.factors if !(f.factor isa DataFactor)]); (gc, cluster_parameters(gc, :all, ps))), "cluster")
    s = last(timed(() -> infer!(gc, tree_schedule(gc), pc, (;)), "tree"))
    timed(() -> cluster_marginal(s, gc, :all, :x2, pc), "marginal")
    timed(() -> scalar_free_energy(s, gc, pc, (;)), "free energy")
end

# --- networks: the second one has another type (more layers) ---
network(in, out, second) = second ? Chain(Dense(in => 8, tanh), Dense(8 => 6, tanh), Dense(6 => out)) : Chain(Dense(in => 8, tanh), Dense(8 => out))
shrink(ps) = map(l -> map(x -> 0.3f0 .* x, l), ps)                       # so that the fixed point is a contraction
function deq(timed, second)
    f = DEQFactor(network(4, 2, second), (x = 2, z = 2); input = vcat); ps, st = Lux.setup(Xoshiro(1), f)
    ps = Lux.f64(ps isa NamedTuple && haskey(ps, :layer_1) ? shrink(ps) : ps)
    timed(() -> solve_state(f, [0.3, -0.2], ps, st), "solve")
    timed(() -> only(Zygote.gradient(p -> sum(abs2, first(solve_state(f, [0.3, -0.2], p, st; ad = AutoZygote()))), ps)), "gradient")
end
function flow(timed, second)
    f = NeuralODEFactor(network(2, 2, second), 2; input = (z, t) -> z); ps, st = Lux.setup(Xoshiro(1), f); ps = Lux.f64(ps)
    timed(() -> flow_forward(f, [0.3, -0.2], ps, st), "forward")
    timed(() -> only(Zygote.gradient(p -> sum(abs2, first(flow_forward(f, [0.3, -0.2], p, st))), ps)), "gradient")
end
function relation(second)
    input(x, t) = vcat(x, sin.(6 .* t) .* ones(eltype(x), 1, size(x, 2)), cos.(6 .* t) .* ones(eltype(x), 1, size(x, 2)))
    net = network(4, 1, second); ps, st = Lux.setup(Xoshiro(15), net)
    model = ImplicitDiffusion(NoisePredictor(EnergyNetwork(net), VPSDE(); input, ad = AutoZygote()), noisefree_nodes(2); batched = true)
    return p -> implicit_infer(model, [0.6, 0.5], [Inf, 4.0], p, st), Lux.f64(ps)
end
query(timed, second) = ((f, ps) = relation(second); timed(() -> f(ps), "query"))
gradient(timed, second) = ((f, ps) = relation(second); timed(() -> only(Zygote.gradient(p -> sum(abs2, first(f(p)).z), ps)), "gradient"))

function pass(second)
    times = Pair{String,Float64}[]
    # `invokelatest` also hides `f` from the compiler: else it compiles what `f` calls together with `pass`, before the clock starts
    timed(f, name) = (t = @elapsed (r = Base.invokelatest(f)); push!(times, name => t); r)
    (; switches, cluster = clusters, deq, flow, query, gradient)[Symbol(MODE)](timed, second)
    return times
end

println(MODE, ": using ", PACKAGE, " ", round(USING; digits = 2), " s")
for (what, second) in ("first" => false, "other types" => true, "again" => true)
    times = Base.invokelatest(pass, second)
    println("  ", rpad(what, 13), join((rpad(string(k, " ", round(t; digits = 3)), 20) for (k, t) in times)), "sum ", round(sum(last, times); digits = 2), " s")
end
