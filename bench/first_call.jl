# Q15: how long do the first calls of a session take, and how much of it does a new graph structure pay again?
# One mode per process: `none` (gradient without an AD package), `fd` (ForwardDiff), `zygote`, `em` (regime plate).
#   julia --project=bench bench/first_call.jl none        numbers in `lib/Lenticulum.jl/src/precompile.md`
# The code runs through `invokelatest` after the packages are loaded; the time to compile this script's own functions is in the numbers.
const MODE = isempty(ARGS) ? "none" : only(ARGS)
MODE in ("none", "fd", "zygote", "em") || error("unknown mode $MODE")
const USING = @elapsed @eval using Lenticulum
@eval using LenticulumCore, Mycelium, MyceliumLearning
MODE in ("fd", "zygote") && @eval using ADTypes, DifferentiationInterface
MODE == "fd" && @eval using ForwardDiff
MODE == "zygote" && @eval using Zygote
backend() = MODE == "fd" ? AutoForwardDiff() : MODE == "zygote" ? AutoZygote() : nothing

"A chain of `steps` states of dimension 2 with a noisy observation each. Not the graph of the workload in the package."
function chain(steps)
    b = GraphBuilder(); ps = Pair{Symbol,Any}[:prior => (;)]; unit = [1.0 0.0; 0.0 1.0]
    foreach(t -> variable!(b, Symbol(:x, t)), 0:steps)
    factor!(b, :prior, GaussianPrior(:x, zeros(2), unit)); connect!(b, :prior, :x, :x0)
    for t in 1:steps
        f, o, y, s = Symbol(:f, t), Symbol(:o, t), Symbol(:y, t), Symbol(:s, t); variable!(b, y)
        factor!(b, f, GaussianFactor(2 => 2; noise = 0.1)); connect!(b, f, :x, Symbol(:x, t - 1)); connect!(b, f, :y, Symbol(:x, t))
        factor!(b, o, GaussianFactor(2 => 2; noise = 0.5)); connect!(b, o, :x, Symbol(:x, t)); connect!(b, o, :y, y)
        factor!(b, s, GaussianPrior(:x, [0.3, -0.1], 0.01 .* unit)); connect!(b, s, :x, y)
        push!(ps, f => (A = [0.9 0.1; 0.0 0.9], b = zeros(2)), o => (A = copy(unit), b = zeros(2)), s => (;))
    end
    return build(b), (; ps...)
end
function regimes(n)
    b = GraphBuilder(); ps = Pair{Symbol,Any}[]
    for i in 1:n
        d, e, r, x, y, k = (replica_name(s, i) for s in (:d, :e, :r, :x, :y, :k))
        variable!(b, x, 1); variable!(b, y, 1); variable!(b, k, 2)
        factor!(b, d, DataFactor(:x, [sin(i)])); connect!(b, d, :x, x; direction = Emitting())
        factor!(b, e, DataFactor(:y, [abs(sin(i))])); connect!(b, e, :y, y; direction = Emitting())
        factor!(b, r, RegimeFactor((y = 1, x = 1), 2, 1; learn_noise = true, output = :y); params = :r)
        connect!(b, r, :x, x); connect!(b, r, :y, y); connect!(b, r, :k, k); push!(ps, d => (;), e => (;))
    end
    push!(ps, :r => (A = (x = reshape([-0.5, 0.5], 1, 1, 2),), b = zeros(1, 2), logw = fill(log(0.5), 2), L = zeros(1, 1, 2)))
    return as_plate(build(b), :points, n), (; ps...)
end

function passes(steps)
    times = Pair{String,Float64}[]
    timed(f, name) = (t = @elapsed (r = Base.invokelatest(f)); push!(times, name => t); r)
    if MODE == "em"
        g, ps = timed(() -> regimes(steps), "build")
        timed(() -> fit_em(g, ps, (;); schedule = plate_schedule(g), iters = 2), "fit_em")
    else
        g, ps = timed(() -> chain(steps), "build"); st = map(_ -> (;), ps)
        s = last(timed(() -> infer!(g, tree_schedule(g), ps, st), "tree"))
        timed(() -> belief_mean(marginal(s, g, 1)), "marginal")
        timed(() -> scalar_free_energy(s, g, ps, st), "free energy")
        timed(() -> free_energy_gradient(s, g, ps, st; ad = backend()), "gradient")
        # an uninformed message warns on the first flooding sweep
        timed(() -> Base.CoreLogging.with_logger(() -> infer!(g, flooding_schedule(g), ps, st), Base.CoreLogging.NullLogger()), "flooding")
    end
    return times
end

println(MODE, ": using ", round(USING; digits = 2), " s")
for (what, steps) in ("first" => 3, "new structure" => 5, "larger" => 12, "again" => 12)
    times = Base.invokelatest(passes, steps)
    println("  ", rpad(what, 14), join((rpad(string(k, " ", round(t; digits = 3)), 20) for (k, t) in times)), "sum ", round(sum(last, times); digits = 2), " s")
end
