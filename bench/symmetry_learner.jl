# F32: a network trained on the circle energy E(h, b) = (|h|² - b)²/4, and the library's solver and adjoint on it.
# The minimisers for b > 0 form the circle |h| = √b. What is left of it after training, and what do the answers of
# VariationalDiffusion and of a factor graph look like?
#
# Models: `exact` (closed form), `plain` (an MLP of h1, h2, b), `mean of k` (the same trained MLP averaged over k
# rotations, no new training) and `invariant` (an MLP of |h|² and b). All are trained on energy values only.
#
# 1. Errors on fresh points, and the learned answers from 64 starts against the residual bound.
#    1b. The same answers with the rotation given to the library: its stability flag and its pullback across the orbit.
# 2. Which part of the circle is covered by the answers.
# 3. The orbit as b goes to zero.
# 4. The derivative of the invariant readout |h|² with respect to b (truth: 1): `implicit_pullback` against the
#    adjoint bordered with the tangent of the rotation.
# 5. A sensor on h1 as an anchor of the query, and as a factor that is inserted in a graph and deleted again.
# The seeds run in parallel with `-t 3`.
#   julia -t 3 --project=bench bench/symmetry_learner.jl     (LENTICULUM_SMOKE=true: smaller)
using ADTypes: AutoForwardDiff
import DifferentiationInterface, ForwardDiff, LuxCore, Zygote
using LinearAlgebra: I, Symmetric, dot, eigmin, norm
using Lenticulum, LenticulumCore, Mycelium, VariationalDiffusion
using Lux: Chain, Dense
using Optimisers: Adam, adjust!, setup, update!
using Printf: @printf
using Random: Xoshiro
using Statistics: mean
include("adversarial/circle.jl")

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const SEEDS = SMOKE ? (1,) : (1, 2, 3)
const STEPS = SMOKE ? 100 : 8000
const STARTS = SMOKE ? 8 : 64
const WIDTH = 48
unit(t) = [cos(t), sin(t)]

# ── models ───────────────────────────────────────────────────────────────────────────────────────
"The features `f` of the state, then the network. The predictor's input αz is undone first."
struct Learner{N} <: LuxCore.AbstractLuxContainerLayer{(:net,)}
    features::Function                                         # untyped: both feature maps share compiled code
    net::N
    turns::Vector{Matrix{Float64}}                             # average over these rotations of the state
end
function (l::Learner)(z::AbstractMatrix, ps, st)
    E = sum(R -> first(l.net(l.features(R * z), ps.net, st.net)), l.turns) ./ length(l.turns)
    return (E, st)
end
rotation(t) = [cos(t) -sin(t) 0; sin(t) cos(t) 0; 0 0 1]
plain(z) = z
invariant(z) = vcat(sum(abs2, z[1:2, :]; dims = 1), z[3:3, :])
network(n) = Chain(Dense(n => WIDTH, tanh), Dense(WIDTH => WIDTH, tanh), Dense(WIDTH => 1))
const NO_TURN = [Matrix(1.0I, 3, 3)]

const LEVEL_ALPHA = alpha(VPSDE(), Circle.LEVEL)
struct Undo{L} <: LuxCore.AbstractLuxContainerLayer{(:learner,)}
    learner::L
end
(u::Undo)((x, t), ps, st) = (first(u.learner(reshape(x, 3, :) ./ LEVEL_ALPHA, ps.learner, st.learner)), st)

"States: h uniform in the disk of radius 1.6, b uniform in [-0.2, 1.5]."
function states(rng, n)
    r, t = 1.6 .* sqrt.(rand(rng, n)), 2π .* rand(rng, n)
    return permutedims([r .* cos.(t) r .* sin.(t) 1.7 .* rand(rng, n) .- 0.2])
end
energies(Z) = [Circle.energy(z) for _ in 1:1, z in eachcol(Z)]

function train(features, nin, seed)
    rng = Xoshiro(seed)
    learner = Learner(features, network(nin), NO_TURN)
    ps, st = LuxCore.setup(rng, learner)
    ps = map64(ps)
    opt = setup(Adam(3e-3), ps)
    for i in 1:STEPS
        i % (STEPS ÷ 4) == 0 && adjust!(opt, 3e-3 * 0.3^(4i ÷ STEPS))
        Z = states(rng, 256)
        target = energies(Z)
        g = only(Zygote.gradient(p -> mean(abs2, first(learner(Z, p, st)) .- target), ps))
        opt, ps = update!(opt, ps, g)
    end
    return (learner, ps, st)
end
map64(p::NamedTuple) = map(map64, p)
map64(p::AbstractArray) = Float64.(p)

"The learner as a relation of VariationalDiffusion, averaged over `turns`."
function relation((learner, ps, st), turns = NO_TURN)
    net = Undo(Learner(learner.features, learner.net, turns))
    m = Circle.relation(NoisePredictor(EnergyNetwork(net), VPSDE(); ad = AutoForwardDiff()))
    return (m, (learner = ps,), (learner = st,))
end

# ── measurements ─────────────────────────────────────────────────────────────────────────────────
free(b) = [0.0, 0.0, Inf]
start(b, t) = [1.2 * max(sqrt(max(b, 0)), 0.3) .* unit(t); b]
angles(n) = 2π .* ((0:n-1) .+ 0.13) ./ n
"""
All answers from starts around the circle, and the distinct ones that are minima: converged, with curvature at
least -1e-7. The library's own flag `stable` asks for a positive definite Hessian, which on an orbit is decided by
rounding, so it is counted and not used.
"""
function answers((m, ps, st), b; ρ = free(b), z₀ = [0.0, 0.0, b])
    all = [first(implicit_infer(m, z₀, ρ, ps, st; z_init = start(b, t))) for t in angles(STARTS)]
    distinct = typeof(all)()
    for s in all
        s.converged && !any(r -> norm(r.z - s.z) < 1e-3, distinct) || continue
        H = prior_jacobian(m, s.z, ps, st; coords = 1:2)
        eigmin(Symmetric((H + H') / 2)) + minimum(ρ[1:2])^2 > -1e-7 && push!(distinct, s)
    end
    return (all, distinct)
end
"Largest distance from a point of the true circle to the nearest answer."
uncovered(roots, b) = isempty(roots) ? NaN :
    maximum(t -> minimum(s -> norm(s.z[1:2] - sqrt(b) * unit(t)), roots), angles(720))

"d|h|²/db at a solution: by `implicit_pullback` (NaN where it refuses) and by the bordered system."
function derivatives((m, ps, st), s, b; linsolve = DenseSolve())
    h, z₀ = s.z[1:2], [0.0, 0.0, b]
    z̄ = [2h; 0.0]
    pull = try
        implicit_pullback(m, s, z₀, free(b), z̄, ps, st; linsolve).z₀[3]
    catch e
        e isa ArgumentError || rethrow()
        NaN
    end
    J = prior_jacobian(m, s.z, ps, st)
    t = [-h[2], h[1]] / norm(h)
    w = ([J[1:2, 1:2] t; t' 0.0] \ [2h; 0.0])[1:2]
    return (pull, -dot(w, J[1:2, 3]))
end

"Largest gradient error on fresh points of the annulus 0.7 to 1.3 times the radius."
function errors((m, ps, st), rng, b)
    pts = [[sqrt(b) * (0.7 + 0.6rand(rng)) .* unit(2π * rand(rng)); b] for _ in 1:(SMOKE ? 20 : 400)]
    return maximum(z -> norm((first(prior_field(m, z, ps, st)) - Circle.gradient(z))[1:2]), pts)
end

worst(x) = (k = filter(!isnan, x); isempty(k) ? NaN : maximum(abs, k .- 1))
function table(io, name, model, rng)
    for b in (1.0, 0.25)
        δ = errors(model, rng, b)
        all, distinct = answers(model, b)
        radii = [norm(s.z[1:2]) for s in distinct]
        # the residual bound at the learned answers, |∇E| over half the normal gap 2b, valid in a tube around the circle
        r = sqrt(b)
        tube = abs.(radii .- r) .<= 0.1r
        over = [abs(norm(s.z[1:2]) - r) > norm(Circle.gradient(s.z)[1:2]) / b + 1e-8 for s in distinct]
        dense = [derivatives(model, s, b) for s in distinct]
        krylov = [first(derivatives(model, s, b; linsolve = KrylovSolve())) for s in distinct]
        # |∇E| / b ≥ 0.9 · 1.9 · distance in the tube, whatever the learner
        @assert !any(over .& tube)
        if name == "exact"
            @assert length(distinct) == STARTS && worst(krylov) < 1e-7 && worst(last.(dense)) < 1e-7
        end
        @printf(io, "   %-10s %.2f  %.1e | %2d %2d %2d  %.3f  %.1e  %2d %2d | %2d  %.1e  %.1e  %.1e\n",
                name, b, δ, count(s -> s.converged, all), count(s -> s.converged && s.stable, all), length(distinct),
                uncovered(distinct, b), maximum(abs, radii .- r; init = 0.0), count(tube), count(over .& tube),
                count(isnan, first.(dense)), worst(first.(dense)), worst(krylov), worst(last.(dense)))
    end
end
const TURN = [0.0 -1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0]           # the generator of the rotation of (h1, h2)
"Answers the library accepts as stable, and its largest error of d|h|²/db, when it is told the rotation."
function across(io, name, (m, ps, st))
    for b in (1.0, 0.25)
        z₀, ρ, stable, worst_error, refused = [0.0, 0.0, b], free(b), 0, zeros(2), 0
        for t in angles(STARTS)
            try
                s, = implicit_infer(m, z₀, ρ, ps, st; z_init = start(b, t), generators = (TURN,))
                stable += s.converged && s.stable
                for (i, linsolve) in enumerate((DenseSolve(), KrylovSolve()))
                    g = implicit_pullback(m, s, z₀, ρ, [2s.z[1:2]; 0.0], ps, st; linsolve, generators = (TURN,))
                    worst_error[i] = max(worst_error[i], abs(g.z₀[3] - 1))
                end
            catch e
                e isa ArgumentError || rethrow()
                refused += 1
            end
        end
        refused == STARTS ? @printf(io, "   %-10s %.2f  no symmetry of the relation: all refused\n", name, b) :
            @printf(io, "   %-10s %.2f  stable %d of %d, refused %d, errors of d|h|²/db: dense %.1e, Krylov %.1e\n",
                    name, b, stable, STARTS, refused, worst_error...)
        name == "exact" && @assert stable == STARTS && maximum(worst_error) < 1e-7
    end
end
const HEAD = """
    columns: b, gradient error | converged, flagged stable, distinct, uncovered, radius error, in tube, over bound
             | dense pullback refuses, errors of d|h|²/db: dense, Krylov, bordered"""

function collapse(io, name, model)
    @printf(io, "   %-10s", name)
    for b in (0.1, 0.05, 0.02, 0.01, 0.0, -0.05)
        _, distinct = answers(model, b)
        r = [norm(s.z[1:2]) for s in distinct]
        isempty(r) ? print(io, "      none     ") : @printf(io, "  %.3f–%.3f (%2d)", minimum(r), maximum(r), length(r))
    end
    println(io)
end

"With a sensor of unit precision on h1: intersections with a minimum within 0.1, and minima that are near none."
function sensor(io, name, model)
    @printf(io, "   %-10s", name)
    for c in (0.0, 0.5, 1.0, 1.25)
        _, distinct = answers(model, 1.0; ρ = [1.0, 0.0, Inf], z₀ = [c, 0.0, 1.0])
        y = c > 1 ? Float64[] : c == 1 ? [0.0] : [sqrt(1 - c^2), -sqrt(1 - c^2)]
        near(s, v) = norm(s.z[1:2] - [c, v]) < 0.1
        found = count(v -> any(s -> near(s, v), distinct), y)
        elsewhere = count(s -> !any(v -> near(s, v), y), distinct)
        @printf(io, "  %d of %d + %d", found, length(y), elsewhere)
    end
    println(io)
end

# ── the sensor as a factor of a graph ────────────────────────────────────────────────────────────
function graph(m, c, message, evidence)
    b = GraphBuilder()
    foreach(v -> variable!(b, v, 1), (:x, :y, :b))
    factor!(b, :data, DataFactor(:b, [1.0]))
    connect!(b, :data, :b, :b; direction = Emitting())
    factor!(b, :circle, DiffusionFactor((x = 1, y = 1, b = 1), m.predictor; prox = ImplicitProx(m.nodes; message, evidence)))
    foreach(v -> connect!(b, :circle, v, v), (:x, :y))
    connect!(b, :circle, :b, :b; direction = Absorbing())
    factor!(b, :sensor, GaussianPrior(:x, [c], ones(1, 1)))
    connect!(b, :sensor, :x, :x)
    return build(b)
end
point(q::DiracBelief) = q.value[1]
point(q::GaussianBelief) = q.Λ[1] > 0 ? belief_mean(q)[1] : NaN     # an improper marginal has no mean
point(q::MixtureBelief) = sum(mixture_weights(q) .* point.(q.components))
answers_of(q) = q isa MixtureBelief ? length(q.components) : 1
function read(g)
    ps = NamedTuple(f.name => (;) for f in g.factors)
    q = try
        first(infer!(g, tree_schedule(g), ps, (;)))
    catch e
        e isa ArgumentError || rethrow()
        return "infer! refuses"
    end
    if answers_of(q[:y]) > 1
        parts = [string(round(100w; digits = 1), " % at ", round(belief_mean(c)[1]; digits = 3)) for (w, c) in zip(mixture_weights(q[:y]), q[:y].components)]
        return string("x ", round(point(q[:x]); digits = 3), ", y ", join(sort(parts), " and "))
    end
    x, y = point(q[:x]), point(q[:y])
    isnan(x) || isnan(y) || return string("(", round(x; digits = 3), ", ", round(y; digits = 3), "), off the circle by ",
                                          round(abs(hypot(x, y) - 1); digits = 3))
    return string("improper marginal, precision of y ", round(q[:y].Λ[1]; digits = 3))
end
function graph_edits(m)
    for evidence in (:polarity, :belief), message in (:point, :gaussian, :mixture), c in (0.0, 0.5, 1.0, 1.25)
        g = graph(m, c, message, evidence)
        deleted = build(remove_factor!(GraphBuilder(g), :sensor))
        @printf("   %-8s  %-8s  c=%.2f  with sensor %-42s  deleted %s\n", evidence, message, c, read(g), read(deleted))
    end
end

"The factor alone, with precision 0 on y in place of the graph's default anchor at 0, started on either side."
function factor_alone(m, c)
    f = DiffusionFactor((x = 1, y = 1, b = 1), m.predictor; prox = ImplicitProx(m.nodes))
    O, U = Observed(), Unobserved()
    return map((1.0, -1.0)) do y
        p = Polarity((x = O, y = U, b = O), (x = Inf, y = 0.0, b = Inf))
        s, = implicit_solution(f, p, (x = DiracBelief([c]), b = DiracBelief([1.0])), DiracBelief([y]), (;), (;))
        @assert abs(hypot(c, s.z[2]) - 1) < 1e-3
        round(s.z[2]; digits = 3)
    end
end

# ── run ──────────────────────────────────────────────────────────────────────────────────────────
function trained(seed)
    io = IOBuffer()
    p, q = train(plain, 3, seed), train(invariant, 2, seed)
    rng = Xoshiro(1000 + seed)                                 # evaluation has its own stream
    phase = 2π * rand(rng)
    mean_of(k) = "mean of $k" => relation(p, [rotation(phase + 2π * j / k) for j in 0:k-1])
    models = ["plain" => relation(p); [mean_of(k) for k in (SMOKE ? (3,) : (3, 8))]; "invariant" => relation(q)]
    Z = states(rng, 4096)
    rms(l) = sqrt(mean(abs2, first(l[1](Z, l[2], l[3])) .- energies(Z)))
    @printf(io, "seed %d: rms energy error on fresh states: plain %.1e, invariant %.1e\n", seed, rms(p), rms(q))
    println(io, " 1, 2, 4. answers, coverage and derivative\n", HEAD)
    foreach(((n, m),) -> table(io, n, m, rng), models)
    println(io, " 1b. with the rotation given to the library")
    foreach(((n, m),) -> across(io, n, m), models)
    println(io, " 3. radii of the distinct answers at b = 0.1, 0.05, 0.02, 0.01, 0, -0.05")
    foreach(((n, m),) -> collapse(io, n, m), models)
    println(io, " 5a. sensor at 0, 0.5, 1, 1.25: intersections found + minima elsewhere")
    foreach(((n, m),) -> sensor(io, n, m), models)
    return String(take!(io))
end

function main()
    exact = (Circle.exact(), (;), (;))
    println("0. the exact energy: the same measurements as for the models below\n", HEAD)
    table(stdout, "exact", exact, Xoshiro(100))
    across(stdout, "exact", exact)
    collapse(stdout, "exact", exact)
    sensor(stdout, "exact", exact)
    foreach(t -> print(fetch(t)), [Threads.@spawn trained(seed) for seed in SEEDS])
    println("5b. exact energy in a graph, evidence read from the polarity (default) or from the beliefs: marginals of x and y")
    graph_edits(exact[1])
    println("    the factor alone, no anchor on y: ", join(["c=$c: $(factor_alone(exact[1], c))" for c in (0.0, 0.5, 1.0)], ", "))
end
main()
