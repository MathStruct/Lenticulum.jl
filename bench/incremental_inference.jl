# I10: the cost of one edit with `IncrementalInference` against a fresh solve, in messages and time.
#
# A chain x_1 … x_T of two-dimensional states (constant velocity with friction, so that the influence
# of a measurement dies out) with a one-dimensional position measurement at every step. One edit at
# the root, in the middle or at the end of the chain:
#
#   data     another measured value (`replace_factor!` of its `DataFactor`)
#   noise    another measurement noise (`replace_factor!` of the relation)
#   remove   the measurement removed: three nodes go, all ids change
#   append   a measurement added (at the end: also a new state, as a filter does)
#
# After it, one of two questions: the marginal at the edit (`one`), or every message (`all`). The fresh solve
# is `propagate!` with a `tree_schedule` on the edited graph, from an empty store. Its schedule is not
# timed; its parameters are given keyed by a `Dict`, so that no compilation per structure is in it. The
# graph is built anew, as every edit's is: a graph keeps its plans of messages (I18), and a new one has none. The
# edit's time is everything `edit!` does: building the graph, comparing it, clearing, computing, reporting.
# `edit s` is the same with `targets = ()`: no message is computed.
# `all, no restore` is the count without the bitwise comparison: every cleared message computed.
# Checked for every row: all messages equal those of the fresh solve bit for bit.
#
# Recorded in `lib/Mycelium.jl/src/incremental.md`.
# Run:  julia --project=bench bench/incremental_inference.jl
# Smoke: LENTICULUM_SMOKE=true (bench/smoke.jl) runs T = 5 and 10, one repetition.

@isdefined(provenance) || include(joinpath(@__DIR__, "provenance.jl"))
abspath(PROGRAM_FILE) == (@__FILE__) && provenance()

const SMOKE_I10 = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
using Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random, Printf, Statistics

const A2 = [1.0 0.5; -0.1 0.8]
const Q2 = [0.1 0.02; 0.02 0.1]
const H1 = [1.0 0.0]
state_factor() = GaussianFactor(2 => 2; noise = Q2, channels = (:a, :b))
sensor(r) = GaussianFactor(2 => 1; noise = fill(r, 1, 1), channels = (:a, :b))
nm(c, i) = Symbol(c, i)

function add_state!(b, i)
    variable!(b, nm(:x, i), 2)
    factor!(b, nm(:f, i), state_factor()); connect!(b, nm(:f, i), :a, nm(:x, i - 1)); connect!(b, nm(:f, i), :b, nm(:x, i))
end
function add_sensor!(b, i, y; tag = "")
    h, d, v = Symbol(:h, i, tag), Symbol(:d, i, tag), Symbol(:y, i, tag)
    variable!(b, v, 1)
    factor!(b, h, sensor(0.2)); connect!(b, h, :a, nm(:x, i)); connect!(b, h, :b, v)
    factor!(b, d, DataFactor(:v, [y])); connect!(b, d, :v, v; direction = Emitting())
end
function chain(T, rng)
    b = GraphBuilder(); variable!(b, :x1, 2)
    factor!(b, :p, GaussianPrior(:x, zeros(2), Matrix(1.0I, 2, 2))); connect!(b, :p, :x, :x1)
    for i in 2:T; add_state!(b, i); end
    for i in 1:T; add_sensor!(b, i, randn(rng)); end
    ps = Dict{Symbol,Any}()
    for i in 2:T; ps[nm(:f, i)] = (A = A2, b = zeros(2)); end
    for i in 1:T; ps[nm(:h, i)] = (A = H1, b = zeros(1)); end
    return build(b), ps
end

# The edit `kind` at step i: what is done to the builder, and the new parameters.
function edit_of(kind, i, T, rng)
    y = randn(rng)
    kind === :data && return (b -> replace_factor!(b, nm(:d, i), DataFactor(:v, [y])), (;))
    kind === :noise && return (b -> replace_factor!(b, nm(:h, i), sensor(0.3)), (;))
    kind === :remove && return (b -> (remove_factor!(b, nm(:h, i)); remove_factor!(b, nm(:d, i)); remove_variable!(b, nm(:y, i))), (;))
    h = (A = H1, b = zeros(1))
    if i == T
        return (b -> (add_state!(b, T + 1); add_sensor!(b, T + 1, y)), NamedTuple{(nm(:f, T + 1), nm(:h, T + 1))}(((A = A2, b = zeros(2)), h)))
    end
    return (b -> add_sensor!(b, i, y; tag = "b"), NamedTuple{(Symbol(:h, i, "b"),)}((h,)))
end

function fresh(g, ps)
    s, sched, tree = MessageStore(g), tree_schedule(g), Mycelium._KeyedTree(ps)
    t = @elapsed rep, _ = propagate!(s, g, sched, tree, NamedTuple())
    @assert rep.exact
    return t, s
end
same_store(a, b, g) = all(e -> Mycelium._same(Mycelium._belief(a.to_variable, e), Mycelium._belief(b.to_variable, e)) &&
                               Mycelium._same(Mycelium._belief(a.to_factor, e), Mycelium._belief(b.to_factor, e)), 1:nedges(g))

function measure(kind, T, where_, reps)
    rng = Xoshiro(T)
    i = where_ === :root ? 1 : where_ === :middle ? T ÷ 2 : T
    g, ps = chain(T, rng)
    base = IncrementalInference(g, NamedTuple(ps), NamedTuple()); propagate!(base)
    tf, t0, t1, ta = Float64[], Float64[], Float64[], Float64[]
    local r1, ra
    f, p = edit_of(kind, i, T, rng)
    target = kind === :append && i == T ? nm(:x, T + 1) : nm(:x, i)
    for _ in 1:reps
        a, b, c = deepcopy(base), deepcopy(base), deepcopy(base)
        push!(t0, @elapsed edit!(f, a; ps = p, targets = ()))
        push!(t1, @elapsed r1 = edit!(f, b; ps = p, targets = target))
        push!(ta, @elapsed ra = edit!(f, c; ps = p))
        t, s = fresh(build(GraphBuilder(c.graph)), merge(ps, Dict{Symbol,Any}(pairs(p))))
        push!(tf, t)
        @assert same_store(c.store, s, c.graph)
        vid = c.graph.variable_index[target]
        @assert Mycelium._same(marginal(b, target), marginal(s, c.graph, vid))
    end
    return (; total = ra.total, one = r1.computed, all = ra.computed, cleared = ra.computed + ra.restored,
            tf = median(tf), t0 = median(t0), t1 = median(t1), ta = median(ta))
end

function main()
    reps = SMOKE_I10 ? 1 : 5
    for k in (:data, :noise, :remove, :append), w in (:root, :middle, :end); measure(k, 6, w, 1); end     # compile
    println("| edit | at | T | messages, fresh | one | all | all, no restore | fresh ms | edit ms | one ms | all ms | fresh/one | fresh/all |")
    println("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in (:data, :noise, :remove, :append), w in (:root, :middle, :end), T in (SMOKE_I10 ? (5, 10) : k === :data ? (100, 300, 1000, 3000) : (100, 1000))
        r = measure(k, T, w, reps)
        @printf("| %s | %s | %d | %d | %d | %d | %d | %.2f | %.2f | %.2f | %.2f | %.1f | %.1f |\n", k, w, T, r.total, r.one, r.all, r.cleared,
                1e3r.tf, 1e3r.t0, 1e3r.t1, 1e3r.ta, r.tf / r.t1, r.tf / r.ta)
    end
end
main()
