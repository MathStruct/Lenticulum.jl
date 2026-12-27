# A redundant arm: three joint angles and the position of the hand. Given the angles there is one answer, given the
# position the answers form a curve. Does a query return the whole curve, with the right density along it?
# Recorded in `examples/redundant_arm.md`; it completes `calibration.jl` (roots) and `branch_shares.jl` (shares of branches).
#
# Run: julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/redundant_arm.jl
#
# State z = (q₁, q₂, q₃, p₁, p₂): links of length 1/2, joints |qᵢ| ≤ 1.2, hand p = f(q). The law is a mixture of Gaussians of
# width 0.06 around (q, f(q)) for q on a grid of 22³ points, which is a uniform law on the box up to its edges. So
#   - its conditional given p is a mixture too, and exact draws of it cost nothing;
#   - its noise predictor is known in closed form: the errors of the sampler and of the training can be told apart.
# Compared for hand positions: exact draws, `implicit_sample` with the exact field (plain, `resample = 3`, `smc`) and with an MLP
# trained on samples, and the distinct stable roots of both fields.
# Smoke: LENTICULUM_SMOKE=true.
include(joinpath(@__DIR__, "calibration_setup.jl"))

const S₀, LINK, REACH = 0.06, 0.5, 1.2
const HAND, JOINTS = 4:5, 1:3
hand(q) = (φ = cumsum(q); LINK .* [sum(cos, φ), sum(sin, φ)])

# --- the law ----------------------------------------------------------------------------------------
function law(n)
    g = REACH .* ((2 .* (1:n) .- 1) ./ n .- 1)
    q = reduce(hcat, [[a, b, c] for a in g for b in g for c in g])
    return vcat(q, reduce(hcat, hand.(eachcol(q))))
end
draw(rng, centres, w, n) = (c = cumsum(w); centres[:, [min(searchsortedfirst(c, rand(rng) * c[end]), length(c)) for _ in 1:n]] .+ S₀ .* randn(rng, size(centres, 1), n))
"Exact draws of the free coordinates, and the log density of the clamp, up to a constant that all clamps of one kind share."
function exact_draws(rng, centres, clamp, value, n)
    d = vec(sum(abs2, centres[clamp, :] .- value; dims = 1)) ./ (2S₀^2)
    return (draw(rng, centres[setdiff(1:5, clamp), :], exp.(minimum(d) .- d), n), -minimum(d) + log(sum(exp.(minimum(d) .- d)) / length(d)))
end

"""
The curve of answers for a hand position without noise: the direction φ₃ of the last link leaves two links and hence two
elbows (sign of q₂). The density in φ₃ is 1 / |sin q₂|, since the Jacobian of the first two links is LINK² sin q₂.
Returns the mass of each cell of `cells`.
"""
function curve_masses(p, cells)
    masses = zeros(size(cells))
    for φ in range(-3.6, 3.6; length = 200_001), up in (1, 2)
        w = p .- LINK .* [cos(φ), sin(φ)]
        c = sum(abs2, w) / (2LINK^2) - 1                       # cos q₂
        abs(c) < 1 || continue
        q₂ = (up == 1 ? -1 : 1) * acos(c)
        q₁ = rem2pi(atan(w[2], w[1]) - q₂ / 2, RoundNearest)
        q₃ = φ - q₁ - q₂
        max(abs(q₁), abs(q₂), abs(q₃)) <= REACH || continue
        masses[cell(cells, [q₁, q₂, q₃])] += 1 / abs(sin(q₂))
    end
    return masses ./ sum(masses)
end

"""
The energies -log p_t of the law for the columns of X, and their gradients. `GaussianMixtureEps` has the same field, but
allocates several arrays of the size of the law for every chain and step, which is too slow for this many components.
"""
function law_energy(C, X, a, v)
    J = size(C, 2)
    E, G, D = zeros(1, size(X, 2)), zeros(size(X)), zeros(J)
    for b in axes(X, 2)
        @inbounds @simd for j in 1:J
            D[j] = -(abs2(X[1, b] - a * C[1, j]) + abs2(X[2, b] - a * C[2, j]) + abs2(X[3, b] - a * C[3, j]) +
                     abs2(X[4, b] - a * C[4, j]) + abs2(X[5, b] - a * C[5, j])) / 2v
        end
        top, total = maximum(D), 0.0
        @inbounds for j in 1:J
            D[j] > top - 40 || continue
            w = exp(D[j] - top)
            total += w
            for i in 1:5
                G[i, b] += w * (X[i, b] - a * C[i, j]) / v
            end
        end
        E[b] = 5 / 2 * log(2π * v) + log(J) - top - log(total)
        G[:, b] ./= total
    end
    return (E, G)
end
Zygote.@adjoint function law_energy(C, X, a, v)
    E, G = law_energy(C, X, a, v)
    return ((E, G), Δ -> (nothing, G .* Δ[1], nothing, nothing))
end
struct LawEnergy <: LuxCore.AbstractLuxLayer
    centres::Matrix{Float64}
end
LuxCore.initialparameters(::AbstractRNG, ::LawEnergy) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::LawEnergy) = NamedTuple()
function (l::LawEnergy)((x, t), ps, st)
    τₜ = t isa Number ? t : first(t)                           # one time for the whole batch
    a = alpha(sched, τₜ)
    E = first(law_energy(l.centres, reshape(x, 5, :), a, a^2 * S₀^2 + sigma(sched, τₜ)^2))
    return (x isa AbstractVector ? E[1] : E, st)
end

# --- cells along the curve ---------------------------------------------------------------------------
"Five cells of φ₃ for either elbow, cut at the quantiles of exact draws: a 5 × 2 matrix of their upper ends."
cells_of(Q) = reduce(hcat, [(φ = [sum(q) for q in eachcol(Q) if (q[2] > 0) == up]; [quantile(φ, (1:4) ./ 5); Inf]) for up in (false, true)])
cell(cells, q) = (up = q[2] > 0 ? 2 : 1; CartesianIndex(searchsortedfirst(view(cells, :, up), sum(q)), up))
function masses(cells, Q)
    m = zeros(size(cells))
    foreach(q -> m[cell(cells, q)] += 1 / size(Q, 2), eachcol(Q))
    return m
end
tv(a, b) = sum(abs, a .- b) / 2
misses(Q, p) = [norm(hand(q) .- p) for q in eachcol(Q)]

# --- the learned field --------------------------------------------------------------------------------
function train_arm(seed, centres)
    rng = Xoshiro(seed)
    net = Chain(Dense(15 => 128, swish), Dense(128 => 128, swish), Dense(128 => 5))
    ps, st = Lux.setup(rng, net)
    steps = SMOKE ? 2 : 10_000
    ts = Training.TrainState(net, ps, st, Optimisers.Adam(2.0f-3))
    for k in 1:steps
        B = SMOKE ? 4 : 512
        x₀ = centres[:, rand(rng, axes(centres, 2), B)] .+ S₀ .* randn(rng, 5, B)
        t = 1e-3 .+ (1 - 1e-3) .* rand(rng, 1, B) .^ 2
        ε = randn(rng, 5, B)
        xₜ = alpha.(Ref(sched), t) .* x₀ .+ sigma.(Ref(sched), t) .* ε
        k == 1 + steps * 2 ÷ 3 && Optimisers.adjust!(ts.optimizer_state, 2.0f-4)
        _, _, _, ts = Training.single_train_step!(AutoZygote(), MSELoss(), (Float32.(vcat(xₜ, embed(t))), Float32.(ε)), ts)
    end
    return (net, f64(ts.parameters), ts.states)
end

# --- queries -----------------------------------------------------------------------------------------
function clamped(clamp, value)
    z₀, ρ = zeros(5), zeros(5)
    z₀[clamp] .= value; ρ[clamp] .= Inf
    return (z₀, ρ)
end
function samples((m, ps, st), clamp, value; n, seed, kw...)
    Z, _ = implicit_sample(m, clamped(clamp, value)..., ps, st; n, steps = SMOKE ? 5 : 100, rng = Xoshiro(seed), kw...)
    return Z[setdiff(1:5, clamp), :]
end
function roots((m, ps, st), clamp, value; nstarts)
    sols, _ = implicit_roots(m, clamped(clamp, value)..., ps, st; nstarts, spread = 0.7, rng = Xoshiro(1))
    return reduce(hcat, [s.z[setdiff(1:5, clamp)] for s in sols]; init = zeros(5 - length(clamp), 0))
end

const REACHED = ([1.3, 0.1], [1.15, 0.35], [0.9, -0.2])         # the last one at the limit of the joints
const BEYOND = ([1.7, 0.5], [0.0, 0.0], [-0.5, 0.5])           # out of reach, and folded further than the joints allow
const ANGLES = ([0.0, 0.5, -0.5], [0.8, -0.9, 0.3], [-1.0, 1.0, 1.0])

function position(p, centres, exact, fast, nets)
    Q, logp = exact_draws(Xoshiro(1), centres, HAND, p, SMOKE ? 2000 : 200_000)
    cells = cells_of(Q)
    truth = masses(cells, Q)
    limit = quantile(misses(Q[:, 1:min(end, 20_000)], p), 0.99)
    n = SMOKE ? 10 : 300
    row(name, Y) = (; name, tv = tv(masses(cells, Y), truth), miss = median(misses(Y, p)), off = count(>(limit), misses(Y, p)) / size(Y, 2))
    jobs = Any[() -> row("exact draws", first(exact_draws(Xoshiro(2), centres, HAND, p, n))),
               () -> row("exact field, plain", samples(fast, HAND, p; n, seed = 1)),
               () -> row("exact field, resample = 3", samples(fast, HAND, p; n, seed = 2, resample = 3)),
               () -> row("exact field, smc", samples(fast, HAND, p; n, seed = 3, smc = true))]
    for (s, net) in enumerate(nets)
        push!(jobs, () -> row("learned $s, resample = 3", samples(net, HAND, p; n, seed = 4, resample = 3)))
    end
    rootjobs = [(name, () -> roots(f, HAND, p; nstarts = SMOKE ? 1 : k)) for (name, f, k) in (("exact field", exact, 16), [("learned $s", net, 64) for (s, net) in enumerate(nets)]...)]
    rows = [Threads.@spawn j() for j in jobs]
    found = [(name, Threads.@spawn j()) for (name, j) in rootjobs]
    return (; p, logp, truth, curve = tv(curve_masses(p, cells), truth), noise = sum(m -> sqrt(2m * (1 - m) / (π * n)), truth) / 2,
            rows = fetch.(rows), roots = [(; name, n = size(R, 2), hit = count(>(0), masses(cells, R)), miss = isempty(R) ? NaN : median(misses(R, p)), worst = maximum(misses(R, p); init = 0.0)) for (name, R) in ((a, fetch(b)) for (a, b) in found)])
end
function angle(q, centres, nets)
    Y, _ = exact_draws(Xoshiro(1), centres, JOINTS, q, SMOKE ? 2000 : 200_000)
    centre, width = vec(mean(Y; dims = 2)), sqrt(sum(var(Y; dims = 2)) / 2)
    learned = map(nets) do net
        Z, R = samples(net, JOINTS, q; n = SMOKE ? 10 : 500, seed = 5, resample = 3), roots(net, JOINTS, q; nstarts = SMOKE ? 1 : 32)
        (; bias = norm(vec(mean(Z; dims = 2)) .- centre), width = sqrt(sum(var(Z; dims = 2)) / 2), roots = size(R, 2),
         off = isempty(R) ? NaN : maximum(r -> norm(r .- hand(q)), eachcol(R)))
    end
    return (; q, curved = norm(centre .- hand(q)), width, learned)
end

function main()
    BLAS.set_num_threads(1)
    centres = law(SMOKE ? 8 : 22)
    mix = GaussianMixtureEps(sched, centres; s = S₀)
    nodes(k) = field_nodes(Xoshiro(1), 5; samples = k, levels = range(0.001, 0.01; length = k))
    exact = (ImplicitDiffusion(NoisePredictor(mix, sched), nodes(2)), LuxCore.setup(Xoshiro(0), mix)...)
    fast = (ImplicitDiffusion(NoisePredictor(EnergyNetwork(LawEnergy(centres)), sched; ad = AutoZygote()), nodes(2); batched = true), (;), (;))
    let x = randn(Xoshiro(2), 5, 3) ./ 2
        for t in (0.002, 0.1, 0.8)
            ε(f) = first(epsilon(f[1].predictor, x, t, f[2], f[3]))
            @assert ε(fast) ≈ ε(exact) rtol = 1e-8
        end
    end
    nets = fetch.([Threads.@spawn train_arm(s, centres) for s in 1:(SMOKE ? 1 : 2)])
    nets = [(ImplicitDiffusion(NoisePredictor(net, sched; input, ad = AutoZygote()), nodes(SMOKE ? 2 : 6); batched = true), ps, st) for (net, ps, st) in nets]

    println("1. hand clamped: total variation over ten cells of the curve | median distance of f(q) from the hand | part farther than 99 % of exact draws")
    println("   roots: how many distinct stable ones, the cells of the curve they hit, their median and their largest distance")
    for p in (SMOKE ? REACHED[1:1] : REACHED)
        r = position(p, centres, exact, fast, nets)
        @printf("   hand (%.2f, %.2f): expected for exact draws %.3f; the curve without noise %.3f from the law; elbow masses %.2f, %.2f\n", p..., r.noise, r.curve, sum(r.truth; dims = 1)...)
        foreach(x -> @printf("      %-28s %.3f | %.3f | %.2f\n", x.name, x.tv, x.miss, x.off), r.rows)
        foreach(x -> @printf("      roots, %-21s %d, in %d of 10 cells, %.3f, %.3f\n", x.name, x.n, x.hit, x.miss, x.worst), r.roots)
    end
    println("2. hand out of reach: log density of the clamp minus that of hand (1.3, 0.1), median distance of f(q) for exact draws, and for each net: samples, roots, the closest root (number)")
    base = last(exact_draws(Xoshiro(1), centres, HAND, REACHED[1], 1))
    for p in (SMOKE ? BEYOND[1:1] : BEYOND)
        Q, logp = exact_draws(Xoshiro(1), centres, HAND, p, SMOKE ? 100 : 5000)
        answers = map(nets) do net
            R = roots(net, HAND, p; nstarts = SMOKE ? 1 : 32)
            @sprintf("%.2f, %s (%d)", median(misses(samples(net, HAND, p; n = SMOKE ? 10 : 200, seed = 6, resample = 3), p)), isempty(R) ? "-" : @sprintf("%.2f, %.2f", median(misses(R, p)), minimum(misses(R, p))), size(R, 2))
        end
        @printf("   hand (%.2f, %.2f): %.0f, %.2f | %s\n", p..., logp - base, median(misses(Q, p)), join(answers, " | "))
    end
    println("3. angles clamped: distance of the exact mean from f(q), exact width | for each net: error of the mean, width, roots, their largest distance from f(q)")
    for q in (SMOKE ? ANGLES[1:1] : ANGLES)
        r = angle(q, centres, nets)
        @printf("   angles (%.1f, %.1f, %.1f): %.3f, %.3f | %s\n", q..., r.curved, r.width, join([@sprintf("%.3f, %.3f, %d, %.3f", x.bias, x.width, x.roots, x.off) for x in r.learned], " | "))
    end
end
main()
