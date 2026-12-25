# F3: is a root on the relation, judged by its energy? Recorded in `examples/calibration.md`, "An energy threshold".
#
# Run: julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/energy_threshold.jl
# Smoke: LENTICULUM_SMOKE=true.
#
# The relations, queries, metrics and other filters of `calibration.jl`, at its low noise levels, with an energy network in place of the
# noise predictor: the same width, steps, batch and data. A root passes the threshold when its energy (`implicit_energy`) is at most the 0.95
# quantile of the energies of 300 held-out points, the data that `coverage` is calibrated on.
# Also, per query: how well do the lowest energy of its roots, and the Laplace estimate of its evidence, tell the queries inside
# the relation's x range from those outside (AUROC; 1 is perfect, 0.5 is chance; a query without a root counts as the least likely)?
include(joinpath(@__DIR__, "calibration_setup.jl"))
using ForwardDiff
using ADTypes: AutoForwardDiff

const ENERGY_FILTERS = (("all roots", r -> true), ("energy", r -> r.low), ("ridge", r -> r.ridge), ("round trip", r -> r.trip), ("coverage", r -> r.cov),
                        ("energy+ridge", r -> r.low && r.ridge))
input32(x, t) = vcat(x, Float32.(embed(t)) .* ones(Float32, 1, size(x, 2)))     # t is never differentiated
function train_energy(rng, sample; steps = SMOKE ? 2 : 6000, B = SMOKE ? 4 : 256)
    net = Chain(Dense(12 => 64, swish), Dense(64 => 64, swish), Dense(64 => 1))
    predictor(input) = NoisePredictor(EnergyNetwork(net), sched; input, ad = SecondOrder(AutoForwardDiff(), AutoZygote()))
    pred = predictor(input32)
    ps, st = Lux.setup(rng, net)
    opt = Optimisers.setup(Optimisers.Adam(1.0f-3), ps)
    for _ in 1:steps
        x₀ = Float32.(sample(rng, B) .+ 0.02 .* randn(rng, 2, B))
        _, g, _ = denoising_gradient(pred, x₀, Float32.(1e-3 .+ 0.2 .* rand(rng, 1, B)), randn(rng, Float32, 2, B), ps, st)
        opt, ps = Optimisers.update!(opt, ps, g)
    end
    return (predictor(input), f64(ps), st)
end
auroc(inside, outside) = mean((a > b) + (a == b) / 2 for a in inside, b in outside)

function run_relation(k, seed)
    rel = RELATIONS[k]
    pred, ps, st = train_energy(Xoshiro(100seed + k), rel.sample)
    rng = Xoshiro(200 + k)
    data = rel.sample(rng, SMOKE ? 4 : 2000) .+ 0.02 .* randn(rng, 2, SMOKE ? 4 : 2000)
    cal = rel.sample(rng, SMOKE ? 2 : 300) .+ 0.02 .* randn(rng, 2, SMOKE ? 2 : 300)
    nodes = field_nodes(Xoshiro(1), 2; samples = SMOKE ? 2 : 8, levels = range(0.001, 0.01; length = SMOKE ? 2 : 8))
    m = ImplicitDiffusion(pred, nodes; λ = density_lambda(sched, nodes), batched = true)
    U(z) = first(implicit_energy(m, z, ps, st))
    level = quantile(U.(eachcol(cal)), 0.95)
    ref = coverage_reference(m, data, ps, st; t = 0.01, calibration = cal)
    grid = map(enumerate(query_grid(m, ps, st, rel, ref))) do (q, roots)
        map(roots) do r
            z = [rel.xs[q], r.y]
            u = U(z)
            J = first(epsilon_curvature(m, z, ps, st))
            (; r..., u, low = u <= level, evidence = -u + (log(2π) - log(J)) / 2)
        end
    end
    asked = SMOKE ? [1, cld(length(rel.xs), 2)] : collect(eachindex(rel.xs))
    inside = [q for q in asked if !isempty(rel.branches(rel.xs[q]))]
    outside = setdiff(asked, inside)
    best(f, q) = maximum(f, grid[q]; init = -Inf)
    # the outer circle alone, and how far its true points lie above the threshold
    minority = rel.name == RELATIONS[3].name ? mean(U([2cos(θ), 2sin(θ)]) <= level for θ in range(0, 2π; length = 60)) : NaN
    return (; rel, seed, level, minority, rows = [(name, calibrate(rel, grid, keep)) for (name, keep) in ENERGY_FILTERS],
            energy = auroc([best(r -> -r.u, q) for q in inside], [best(r -> -r.u, q) for q in outside]),
            evidence = auroc([best(r -> r.evidence, q) for q in inside], [best(r -> r.evidence, q) for q in outside]))
end
"The curvature of the query's energy in y at z = (x, y)."
epsilon_curvature(m, z, ps, st) = (max(Matrix(prior_jacobian(m, z, ps, st))[2, 2], 1e-6), st)

function main()
    BLAS.set_num_threads(1)
    results = fetch.([Threads.@spawn run_relation(k, s) for k in eachindex(RELATIONS) for s in 1:(SMOKE ? 1 : 3)])
    for r in results
        @printf("%s, seed %d: threshold %.3f; AUROC of the range of x: lowest energy %.3f, evidence %.3f%s\n", r.rel.name, r.seed, r.level, r.energy, r.evidence,
                isnan(r.minority) ? "" : @sprintf("; part of the outer circle below the threshold %.2f", r.minority))
        for (name, c) in r.rows
            @printf("  %-13s recall %.3f, spurious %.3f of %3d roots, off-domain %d/%d\n", name, c.recall, c.spurious, c.roots, c.offdomain, c.offqueries)
        end
    end
end
main()
