# The trainings of portable_models.jl, and how each goes on. The test includes this file, and so does the other process that
# it starts: that one gets file names, loads each model, goes on with it and writes down what came out.
module PortableTrainings

using Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, LuxCore, Random, Serialization
using Mycelium: DynamicScheduler
using ADTypes, DifferentiationInterface, ForwardDiff
using MLUtils: DataLoader

const AD = AutoForwardDiff()

# --- Graphs ------------------------------------------------------------------------

# a random linear-Gaussian graph: a tree with `loops` edges more, with evidence on every variable, tied nodes and frozen blocks
function gaussian_graph(rng, T, n; loops = 0, chain = false, learn = true)
    b = GraphBuilder()
    dims = chain ? fill(2, n) : rand(rng, 1:2, n)
    x(i) = Symbol(:x, i)
    foreach(i -> variable!(b, x(i), dims[i]), 1:n)
    factor!(b, :prior, GaussianPrior(:x, randn(rng, T, dims[1]), Matrix{T}(I, dims[1], dims[1]); learn_noise = learn && :diagonal)); connect!(b, :prior, :x, x(1))
    pairs_ = vcat([(chain ? i - 1 : rand(rng, 1:(i - 1)), i) for i in 2:n], [Tuple(sort(randperm(rng, n)[1:2])) for _ in 1:loops])
    for (k, (i, j)) in enumerate(pairs_)
        key = Symbol(:f, dims[i], dims[j])                       # all edges of one shape read one parameter vector
        f = GaussianFactor(dims[i] => dims[j]; noise = T(0.5) * ones(T, dims[j]), learn_noise = learn && :diagonal)
        name = Symbol(:e, k)
        factor!(b, name, f; params = key, freeze = isodd(dims[i]) ? (:b,) : ())
        connect!(b, name, :x, x(i)); connect!(b, name, :y, x(j))
    end
    for i in 1:n
        factor!(b, Symbol(:obs, i), GaussianPrior(:x, randn(rng, T, dims[i]), Matrix{T}(I, dims[i], dims[i]) ./ 4)); connect!(b, Symbol(:obs, i), :x, x(i))
    end
    return build(b)
end
at_type(T, x::AbstractArray) = T.(x) ./ 5                       # small coefficients: the loops settle
at_type(T, x::NamedTuple) = map(v -> at_type(T, v), x)
trees(rng, T, g) = (at_type(T, LuxCore.initialparameters(rng, g)), LuxCore.initialstates(rng, g))

# factor analysis on a plate of n points, which are given at each call
function points_graph(n; weight = 1, d = 3)
    b = GraphBuilder()
    plate!(b, :pts, n; weight) do p, i
        variable!(p, :z, 1); variable!(p, :x, d)
        factor!(p, :data, InputFactor(:y, i)); connect!(p, :data, :y, :x; direction = Emitting())
        factor!(p, :prior, GaussianPrior(:z, 0.0, 1.0)); connect!(p, :prior, :z, :z)
        factor!(p, :lik, GaussianFactor(1 => d; noise = ones(d), learn_noise = :diagonal)); connect!(p, :lik, :x, :z); connect!(p, :lik, :y, :x)
    end
    return build(b)
end

# --- Trainings: everything a model file can hold ---------------------------------------

# with every message there, so that one sweep a step is enough
function state(rng, g, schedule; T = Float64, rule = GradientDescent(0.01), settings = (;), how = :train, more...)
    ps, st = trees(rng, T, g)
    messages = MessageStore(g)
    how === :train && foreach(_ -> sweep!(messages, g, flooding_schedule(g), ps, st), 1:3)
    return (; graph = g, ps, st, schedule, messages, rule, optimiser_state = nothing, settings, how, more...)
end

# name => (training, the parts without which it would not go on in the same way)
function trainings()
    out = Pair{String,Any}[]
    add(name, m, needs...) = push!(out, name => (m, needs))
    rng = Xoshiro(1)
    g = points_graph(5)
    m = state(rng, g, plate_schedule(g); rule = Momentum(0.005, 0.9), how = :points)
    add("plate, Momentum", merge(m, (; how = :train, st = with_data(g, m.st; data = randn(rng, 3, 5)))), :optimiser_state)
    for (seed, T) in ((2, Float64), (3, Float32))
        rng = Xoshiro(seed)
        g = gaussian_graph(rng, T, 5; loops = 2)
        order = SequentialSchedule(shuffle(rng, all_tasks(g)))
        add("loops, one sweep, GradientDescent, $T", state(rng, g, order; T, rule = GradientDescent(T(0.01)), settings = (; sweeps = 1)), :messages)
        add("loops, AndersonSchedule, Nesterov, $T", state(rng, g, AndersonSchedule(order; m = 2); T, rule = Nesterov(T(0.01), T(0.9)), settings = (; sweeps = 2)), :messages, :optimiser_state, :memory)
    end
    rng = Xoshiro(4)
    g = gaussian_graph(rng, Float64, 6; loops = 1)
    sweeps = (; sweeps = 1)
    add("residual", state(rng, g, ResidualSchedule(9); settings = sweeps), :messages)
    add("grouped", state(rng, g, grouped_schedule(g, flooding_schedule(g); atleast = 2); settings = sweeps), :messages)
    add("flooding, several tasks at once", state(rng, g, FloodingSchedule(all_tasks(g); scheduler = DynamicScheduler()); settings = sweeps), :messages)
    g = gaussian_graph(rng, Float64, 5)
    add("tree, implicit gradient", state(rng, g, tree_schedule(g); rule = Nesterov(0.01, 0.8), settings = (; sweeps = 1)), :optimiser_state)
    g = gaussian_graph(rng, Float64, 7; chain = true, learn = false)
    add("chain", state(rng, g, chain_schedule(g; ends = (:x1, :x7)); rule = Momentum(0.01, 0.5), settings = sweeps), :optimiser_state)
    # batches of a shuffling loader; the last one of an epoch is smaller. Its generator is stored at the end of an epoch
    g = points_graph(3; weight = 8 // 3)
    add("shuffled batches", state(rng, g, plate_schedule(g); rule = Momentum(0.005, 0.9), how = :batches, X = randn(rng, 3, 8), batchsize = 3, rng = Xoshiro(5)), :optimiser_state, :rng)
    # a gradient from samples
    b = GraphBuilder()
    variable!(b, :x, 1); variable!(b, :y, 1)
    factor!(b, :prior, GaussianPrior(:x, 0.0, 1.0)); connect!(b, :prior, :x, :x)
    factor!(b, :f, GaussianFactor(1 => 1; noise = 0.5)); connect!(b, :f, :x, :x); connect!(b, :f, :y, :y; direction = Emitting(), coupling = ExactCoupling())
    factor!(b, :obs, GaussianPrior(:x, 1.0, 0.5)); connect!(b, :obs, :x, :y; direction = Absorbing(), coupling = ScoreFunctionCoupling(baseline = 0.3))
    g = build(b)
    add("sampled gradient", state(rng, g, forward_backward_schedule(g); how = :sampled, settings = (; nsamples = 5), rng = Xoshiro(6)), :rng)
    # stochastic EM
    g = points_graph(3; weight = 9 // 3)
    g = cluster(g, :pts, :c, [:prior, :lik]; params = :mix)
    add("stochastic EM", (; graph = g, ps = cluster_state(g), st = LuxCore.initialstates(rng, g), schedule = plate_schedule(g), messages = MessageStore(g), how = :em, X = randn(rng, 3, 9), running = RunningStatistics(), optimiser_state = nothing, batch = 0), :running)
    return out
end
cluster_state(g) = (ps = LuxCore.initialparameters(Xoshiro(7), g); merge(ps, (; mix = merge(ps.mix, (; lik = merge(ps.mix.lik, (; A = [0.5; -0.2; 0.4;;])))))))

# --- Going on --------------------------------------------------------------------------

go_on(m, steps) = go_on(Val(m.how), m, steps)
function go_on(::Val{:train}, m, steps)
    r = train!(m.messages, m.graph, m.ps, m.st; m.schedule, m.rule, m.optimiser_state, steps, ad = AD, m.settings...)
    return merge(m, (; r.ps, r.st, r.optimiser_state)), r.free_energies
end
function go_on(::Val{:batches}, m, steps)
    data = DataLoader((; data = m.X); m.batchsize, shuffle = true, m.rng)
    steps % length(data) == 0 || error("go on from the end of an epoch")
    r = train!(m.messages, m.graph, m.ps, m.st; m.schedule, m.rule, m.optimiser_state, steps, data, ad = AD, m.settings...)
    return merge(m, (; r.ps, r.st, r.optimiser_state)), r.free_energies
end
function go_on(::Val{:sampled}, m, steps)
    ps, st, os, errors = m.ps, m.st, m.optimiser_state, Any[]
    for _ in 1:steps
        ps, st, os, estimate = parameter_step(m.messages, m.graph, ps, st; ad = AD, m.rule, optimiser_state = os, m.schedule, m.rng, m.settings...)
        push!(errors, estimate.standard_error)
    end
    return merge(m, (; ps, st, optimiser_state = os)), errors
end
function go_on(::Val{:em}, m, steps)
    ps, st, Fs, t = m.ps, m.st, Float64[], m.batch
    for _ in 1:steps
        st = with_data(m.graph, st; data = m.X[:, (1:3) .+ 3 * mod(t, 3)])
        reset!(m.messages)
        for _ in 1:2
            _, st = sweep!(m.messages, m.graph, m.schedule, ps, st)
        end
        push!(Fs, first(scalar_free_energy(m.messages, m.graph, ps, st)))
        ps = em_step!(m.running, m.messages, m.graph, ps, st)
        t += 1
    end
    return merge(m, (; ps, st, batch = t)), Fs
end

save(path, m) = save_model(path, m.graph, m.ps, m.st; m[filter(k -> !(k in (:graph, :ps, :st)), keys(m))]...)
# what two runs are compared by: the exact numbers, without types of the package
bits(x::AbstractArray) = (size(x), eltype(x), copy(vec(x)))
bits(x::Union{Tuple,NamedTuple}) = (keys(x), map(bits, values(x))...)
bits(x) = x
function outcome(m, steps)
    m, Fs = go_on(m, steps)
    return (; ps = bits(m.ps), st = bits(m.st), optimiser_state = bits(m.optimiser_state), Fs = bits(Tuple(Fs)), rng = haskey(m, :rng) ? (m.rng.s0, m.rng.s1, m.rng.s2, m.rng.s3) : nothing)
end

end # module

# as a script: the number of steps, then the files of the models; `<file>.out` gets what came out
if abspath(PROGRAM_FILE) == @__FILE__
    steps = parse(Int, ARGS[1])
    for path in ARGS[2:end]
        PortableTrainings.serialize(path * ".out", PortableTrainings.outcome(PortableTrainings.load_model(path), steps))
    end
end
