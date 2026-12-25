# Branch shares of implicit relations: does a query give each branch its probability, not only its place?
# Recorded in `examples/branch_shares.md`; the recall of roots is measured in `calibration.jl`.
#
# Run: julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/branch_shares.jl
#
# Four laws on curves in R², data noise 0.02, both coordinates clamped in turn:
#   - circle, uniform in angle;
#   - D-curve: upper half of the unit circle, lower half of the ellipse y = -2√(1 - x²), uniform in arc length;
#   - two circles of radius 1 and 2 with weights 0.9 and 0.1, uniform in angle;
#   - pitchfork x y = y³: the line y = 0 for |x| ≤ 1 and the parabola x = y² for |y| ≤ 1, uniform in arc length.
# The exact share of a branch is its part of the conditional density on the slice, by quadrature. Against it:
#   - exact field: `implicit_sample` with the closed-form predictor of the law (sampler error alone), with and
#     without RePaint's resampling, and with sequential Monte Carlo weights (`smc`), which needs the energy;
#   - learned: `implicit_sample` with an MLP trained on samples (model and sampler error);
#   - roots: the stable roots of the trained field with equal weights, which is what `implicit_mixture` returns
#     for a predictor without an energy;
#   - equal: the true branches with equal weights.
# Smoke: LENTICULUM_SMOKE=true.
include(joinpath(@__DIR__, "calibration_setup.jl"))

const S₀ = 0.02                                                # width of the data noise

# --- the laws: points and weights along the curves ------------------------------------------------
"Points (2 × N) at equal arc length along t ↦ curve(t), t ∈ [a, b], and the length."
function along(curve, a, b, N)
    fine = reduce(hcat, [curve(t) for t in range(a, b; length = 20N)])
    s = [0.0; cumsum(vec(sqrt.(sum(abs2, diff(fine; dims = 2); dims = 1))))]
    at = [(i - 0.5) * s[end] / N for i in 1:N]
    return (fine[:, [searchsortedfirst(s, x) for x in at]], s[end])
end
"Curves given as (function, range, weight per length); a law with about N points."
function law(pieces, N)
    parts = [(along(c, a, b, 1000), w) for (c, a, b, w) in pieces]
    lengths = [l for ((_, l), _) in parts]
    pts, ws = Matrix{Float64}[], Vector{Float64}[]
    for ((c, a, b, w), l) in zip(pieces, lengths)
        n = max(8, round(Int, N * l / sum(lengths)))
        push!(pts, first(along(c, a, b, n)))
        push!(ws, fill(w * l / n, n))
    end
    w = reduce(vcat, ws)
    return (reduce(hcat, pts), w ./ sum(w))
end
ring(r) = t -> [r * cos(t), r * sin(t)]
const LAWS = (
    (name = "circle", pieces = [(ring(1.0), 0.0, 2π, 1.0)], clamps = ((1, (0.0, 0.4, 0.8)),)),
    (name = "D-curve", pieces = [(ring(1.0), 0.0, 1.0π, 1.0), (t -> [cos(t), 2sin(t)], 1.0π, 2π, 1.0)],
     clamps = ((1, (0.0, 0.4, 0.8, 0.9)), (2, (-1.5, -0.8, 0.5)))),
    (name = "two circles", pieces = [(ring(1.0), 0.0, 2π, 0.9), (ring(2.0), 0.0, 2π, 0.1 / 2)], clamps = ((1, (0.0, 0.5, 0.9, 1.5)),)),
    (name = "pitchfork", pieces = [(t -> [t, 0.0], -1.0, 1.0, 1.0), (t -> [t^2, t], -1.0, 1.0, 1.0)],
     clamps = ((1, (-0.5, 0.25, 0.5, 0.8)), (2, (-0.7, 0.5)))),
)
"True positions of the free coordinate at x_c = value, sorted."
function branches(name, c, v)
    b = name == "circle" ? [sqrt(1 - v^2), -sqrt(1 - v^2)] :
        name == "D-curve" ? (c == 1 ? [sqrt(1 - v^2), -2sqrt(1 - v^2)] : (h = sqrt(1 - (v > 0 ? v : v / 2)^2); [h, -h])) :
        name == "two circles" ? reduce(vcat, [abs(v) < r ? [sqrt(r^2 - v^2), -sqrt(r^2 - v^2)] : Float64[] for r in (1.0, 2.0)]) :
        c == 1 ? (v > 0 ? [0.0, sqrt(v), -sqrt(v)] : [0.0]) : [v^2]
    return sort(b)
end
nearest(b, y) = argmin(abs.(b .- y))

"Shares by quadrature: the conditional density of the free coordinate, cut half way between the branches."
function exact_shares(pts, w, c, v, b)
    g = w .* exp.(.-abs2.(pts[c, :] .- v) ./ (2S₀^2))
    keep = findall(>(1e-14 * maximum(g)), g)
    share = zeros(length(b))
    for y in -2.4:0.002:2.4
        share[nearest(b, y)] += sum(g[i] * exp(-abs2(y - pts[3-c, i]) / (2S₀^2)) for i in keep)
    end
    return share ./ sum(share)
end
"The small-noise formula, for the check of the quadrature: 1 / |cosine| of the slice with the normal, times the density."
function small_noise(name, c, v, b)
    q = map(b) do y
        name == "circle" && return 1.0
        name == "two circles" && return (r = hypot(v, y); (r > 1.5 ? 0.1 : 0.9) / sqrt(r^2 - v^2))   # dangle / dx
        if name == "D-curve"
            x, z = c == 1 ? (v, y) : (y, v)
            k = z > 0 ? 1.0 : 2.0
            slope = k * x / sqrt(1 - x^2)                      # |dz/dx|
            return c == 1 ? sqrt(1 + slope^2) : sqrt(1 + 1 / slope^2)
        end
        c == 1 ? (y == 0 ? 1.0 : sqrt(1 + 1 / (4v))) : 1.0
    end
    return q ./ sum(q)
end

# --- the learned field, over all noise levels, as sampling needs it --------------------------------
function train_all_levels(seed, pts, w)
    rng = Xoshiro(seed)
    c = cumsum(w)
    net = Chain(Dense(12 => 128, swish), Dense(128 => 128, swish), Dense(128 => 2))
    ps, st = Lux.setup(rng, net)
    steps = SMOKE ? 2 : 8000
    ts = Training.TrainState(net, ps, st, Optimisers.Adam(2.0f-3))
    for k in 1:steps
        B = SMOKE ? 4 : 512
        i = [min(searchsortedfirst(c, rand(rng)), length(c)) for _ in 1:B]
        x₀ = pts[:, i] .+ S₀ .* randn(rng, 2, B)
        t = 1e-3 .+ (1 - 1e-3) .* rand(rng, 1, B) .^ 2
        ε = randn(rng, 2, B)
        xₜ = alpha.(Ref(sched), t) .* x₀ .+ sigma.(Ref(sched), t) .* ε
        k == 1 + steps * 2 ÷ 3 && Optimisers.adjust!(ts.optimizer_state, 2.0f-4)
        _, _, _, ts = Training.single_train_step!(AutoZygote(), MSELoss(), (Float32.(vcat(xₜ, embed(t))), Float32.(ε)), ts)
    end
    return (net, f64(ts.parameters), ts.states)
end

# --- one query -------------------------------------------------------------------------------------
"Share of each branch among the samples (each goes to the nearest one), and the part farther than τ from all."
function measured(b, y)
    s = zeros(length(b))
    foreach(v -> s[nearest(b, v)] += 1 / length(y), y)
    return (s, count(v -> minimum(abs.(b .- v)) > τ, y) / length(y))
end
tv(p, q) = sum(abs, p .- q) / 2
function query(m, ps, st, c, v; n, seed, resample = 0, smc = false)
    z₀ = [0.0, 0.0]; z₀[c] = v
    ρ = [0.0, 0.0]; ρ[c] = Inf
    Z, _ = implicit_sample(m, z₀, ρ, ps, st; n, steps = SMOKE ? 5 : 100, resample, smc, rng = Xoshiro(seed))
    return Z[3-c, :]
end
"The stable roots with equal weights. An empty answer is `nothing`."
function root_shares(m, ps, st, c, v, b)
    z₀ = [0.0, 0.0]; z₀[c] = v
    ρ = [0.0, 0.0]; ρ[c] = Inf
    sols, _ = implicit_roots(m, z₀, ρ, ps, st; nstarts = SMOKE ? 1 : 32, spread = 1.5, rng = Xoshiro(1))
    return isempty(sols) ? nothing : measured(b, [s.z[3-c] for s in sols])
end

function run_law(k, seeds)
    L = LAWS[k]
    pts, w = law(L.pieces, SMOKE ? 60 : 400)                   # the components of the closed form, 0.02 to 0.05 apart
    fine, wf = law(L.pieces, 20_000)
    mix = GaussianMixtureEps(sched, pts; s = S₀, weights = w)
    exact_field = ImplicitDiffusion(NoisePredictor(mix, sched), field_nodes(Xoshiro(1), 2; samples = 2, levels = range(0.001, 0.01; length = 2)))
    pse, ste = LuxCore.setup(Xoshiro(0), mix)
    nets = map(seeds) do s
        net, ps, st = train_all_levels(1000k + s, fine, wf)
        nodes = field_nodes(Xoshiro(1), 2; samples = SMOKE ? 2 : 8, levels = range(0.001, 0.01; length = SMOKE ? 2 : 8))
        (ImplicitDiffusion(NoisePredictor(net, sched; input, ad = AutoZygote()), nodes; batched = true), ps, st)
    end
    rows = []
    for (c, values) in L.clamps, v in (SMOKE ? values[1:1] : values)
        b = branches(L.name, c, v)
        p = exact_shares(fine, wf, c, v, b)
        q = exact_shares(pts, w, c, v, b)                      # the law of the closed form itself
        n = SMOKE ? 10 : 1000
        push!(rows, (; law = L.name, c, v, p, formula = tv(p, small_noise(L.name, c, v, b)), discrete = tv(p, q),
                     plain = measured(b, query(exact_field, pse, ste, c, v; n, resample = 0, seed = 1)),
                     repaint = measured(b, query(exact_field, pse, ste, c, v; n, resample = 3, seed = 2)),
                     smc = measured(b, query(exact_field, pse, ste, c, v; n, smc = true, seed = 4)),
                     learned = [measured(b, query(m, ps, st, c, v; n, resample = 3, seed = 3)) for (m, ps, st) in nets],
                     roots = [root_shares(m, ps, st, c, v, b) for (m, ps, st) in nets],
                     equal = tv(p, fill(1 / length(b), length(b))),
                     noise = sum(sqrt.(2 .* p .* (1 .- p) ./ (π * n))) / 2))
    end
    return rows
end

function main()
    BLAS.set_num_threads(1)
    seeds = 1:(SMOKE ? 1 : 2)
    rows = reduce(vcat, fetch.([Threads.@spawn run_law(k, seeds) for k in eachindex(LAWS)]))
    println("total variation of the branch shares (and the part of the samples farther than $τ from every branch)")
    println("  clamp: exact shares, lowest branch first | formula | exact field: plain, resample = 3, smc, noise of $(SMOKE ? 10 : 1000) exact draws | learned, per seed | roots with equal weights, per seed | equal")
    show2((s, off), p) = @sprintf("%.3f (%.2f)", tv(s, p), off)
    for r in rows
        @printf("  %-11s %s=%5.2f: %-27s | %.3f | %s, %s, %s, %.3f | %s | %s | %.3f\n", r.law, r.c == 1 ? "x" : "y", r.v, join([@sprintf("%.3f", x) for x in r.p], " "),
                r.formula, show2(r.plain, r.p), show2(r.repaint, r.p), show2(r.smc, r.p), r.noise, join([show2(x, r.p) for x in r.learned], ", "),
                join([x === nothing ? "none" : show2(x, r.p) for x in r.roots], ", "), r.equal)
    end
    several = [r for r in rows if length(r.p) > 1]
    println("means over the queries with several branches")
    for name in [L.name for L in LAWS]
        rs = [r for r in several if r.law == name]
        isempty(rs) && continue
        found = [x for r in rs for x in [y === nothing ? nothing : tv(y[1], r.p) for y in r.roots] if x !== nothing]
        @printf("  %-11s plain %.3f, resample %.3f, smc %.3f (noise %.3f), learned %.3f, roots %.3f, equal %.3f\n", name, mean(r -> tv(r.plain[1], r.p), rs),
                mean(r -> tv(r.repaint[1], r.p), rs), mean(r -> tv(r.smc[1], r.p), rs), mean(r -> r.noise, rs), mean(r -> mean(x -> tv(x[1], r.p), r.learned), rs),
                isempty(found) ? NaN : mean(found), mean(r -> r.equal, rs))
    end
    # the quadrature against the small-noise formula, and the points of the closed form against the curves
    @assert SMOKE || (maximum(r -> r.formula, rows) < 0.002 && maximum(r -> r.discrete, rows) < 0.005)
end
@isdefined(SHARES_SETUP_ONLY) || main()                       # `energy_shares.jl` includes the laws and the metric
