# Q15: the first inference, free energy, gradient and EM step of a session compile the same generic code
# whatever the graph. These small graphs run while the package is precompiled, so that it is cached.
# Measurements and how to switch it off: `precompile.md`.
module Workload

using Logging: NullLogger, with_logger
using PrecompileTools: @compile_workload, @setup_workload
using LenticulumCore: belief_cov, belief_mean, free_energy_gradient, scalar_free_energy
using Mycelium: DataFactor, Emitting, GraphBuilder, as_plate, build, connect!, factor!, flooding_schedule, infer!, marginal,
    plate_schedule, replica_name, tree_schedule, variable!
using MyceliumLearning: fit_em
using ..Lenticulum: GaussianFactor, GaussianPrior, LinearConstraintFactor, RegimeFactor, _RANK_MEMO, _RANK_MEMO_LOCK

# Observations as data and as tight priors, transitions, and one linear constraint.
function chain(steps)
    b = GraphBuilder(); ps = Pair{Symbol,Any}[]
    add!(name, factor, p, wires...) = begin
        factor!(b, name, factor); push!(ps, name => p)
        foreach(w -> connect!(b, name, w[1], w[2]), wires)
    end
    unit = [1.0 0.0; 0.0 1.0]
    foreach(t -> variable!(b, Symbol(:x, t), 2), 0:steps)
    add!(:prior, GaussianPrior(:x, zeros(2), unit), (;), (:x, :x0))
    for t in 1:steps
        x, y = Symbol(:x, t), Symbol(:y, t)
        variable!(b, y, 2)
        add!(Symbol(:f, t), GaussianFactor(2 => 2; noise = 0.1), (A = [1.0 0.1; 0.0 1.0], b = zeros(2)), (:x, Symbol(:x, t - 1)), (:y, x))
        add!(Symbol(:h, t), GaussianFactor(2 => 2; noise = 0.5), (A = copy(unit), b = zeros(2)), (:x, x), (:y, y))
        d = Symbol(:d, t)
        if isodd(t)
            factor!(b, d, DataFactor(:v, [0.3, -0.1])); connect!(b, d, :v, y; direction = Emitting()); push!(ps, d => (;))
        else
            add!(d, GaussianPrior(:x, [0.3, -0.1], 0.01 .* unit), (;), (:x, y))
        end
    end
    add!(:c, LinearConstraintFactor((x = 2,), 1; noise = 0.5), (A = (x = ones(1, 2),), c = [0.2]), (:x, :x0))
    return build(b), (; ps...)
end

# Two regimes of a scalar regression, a plate of `n` rows.
function regimes(n)
    b = GraphBuilder(); ps = Pair{Symbol,Any}[]
    for i in 1:n
        dx, dy, reg, x, y, k = (replica_name(s, i) for s in (:dx, :dy, :reg, :x, :y, :k))
        variable!(b, x, 1); variable!(b, y, 1); variable!(b, k, 2)
        factor!(b, dx, DataFactor(:x, [i - 2.5])); factor!(b, dy, DataFactor(:y, [abs(i - 2.5)]))
        connect!(b, dx, :x, x; direction = Emitting()); connect!(b, dy, :y, y; direction = Emitting())
        factor!(b, reg, RegimeFactor((y = 1, x = 1), 2, 1; learn_noise = true, output = :y); params = :reg)
        connect!(b, reg, :x, x); connect!(b, reg, :y, y); connect!(b, reg, :k, k)
        push!(ps, dx => (;), dy => (;))
    end
    push!(ps, :reg => (A = (x = reshape([-0.5, 0.5], 1, 1, 2),), b = zeros(1, 2), logw = fill(log(0.5), 2), L = zeros(1, 1, 2)))
    return as_plate(build(b), :points, n), (; ps...)
end

# What a session does first with a graph; `ad` as in `free_energy_gradient`.
function first_inference(g, ps)
    st = map(_ -> (;), ps)
    for schedule in (tree_schedule(g), flooding_schedule(g))
        _, _, _, s = infer!(g, schedule, ps, st)
        m = marginal(s, g, 1); belief_mean(m); belief_cov(m)
        scalar_free_energy(s, g, ps, st)
    end
    return last(infer!(g, tree_schedule(g), ps, st)), st
end

# `ad = nothing` here. An extension cannot do this for an AD package (`precompile.md`); a user's package can.
function first_gradient(ad)
    g, ps = chain(2)
    s, st = first_inference(g, ps)
    return free_energy_gradient(s, g, ps, st; ad)
end

function first_fit()
    g, ps = regimes(4)
    return fit_em(g, ps, (;); schedule = plate_schedule(g), iters = 2)
end

@setup_workload begin
    @compile_workload begin
        # an uninformed message warns on the first flooding sweep
        with_logger(NullLogger()) do
            first_gradient(nothing)
            first_fit()
        end
    end
    # the rank memo of the workload's matrices would be stored in the package image
    @lock _RANK_MEMO_LOCK empty!(_RANK_MEMO)
end

end # module Workload
