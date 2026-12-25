# Branch shares of learned models with a density: is an error made in training, in sampling, or in the search for roots?
# Recorded in `examples/energy_shares.md`. The laws, their exact shares and the metric are those of `branch_shares.jl`.
#
# Run: julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/energy_shares.jl
#
# On the D-curve and the two circles, for each clamp:
#   - energy network, trained by denoising at all noise levels. Its own shares are read off exp(-E(αz, t)) at a small t
#     by quadrature on the slice (training error alone). Then `implicit_sample` with `resample = 3` and with `smc`, and
#     `implicit_mixture`, against the data (all errors) and against the model's own shares (sampler error alone).
#     At six noise levels: the weight of the outer circle (of the lower half for the D-curve) in exp(-E(x, t)) against
#     the smoothed law, and the denoising loss of the network against the smallest one possible.
#   - Gaussian mixtures with K full covariances, fitted by EM. Shares of a query in closed form (training error alone).
# On the whole plane, by quadrature: the weight of the outer circle, and the part of the mass off the curve.
# Smoke: LENTICULUM_SMOKE=true.
@isdefined(SHARES_SETUP_ONLY) || const SHARES_SETUP_ONLY = true
include(joinpath(@__DIR__, "branch_shares.jl"))
using ForwardDiff
using ADTypes: AutoForwardDiff, AutoZygote
using LenticulumCore: LenticulumCore

const T_READ = 0.002                                           # the level at which the energy is read, σ ≈ 0.02
const NAMES = SMOKE ? ("D-curve",) : ("D-curve", "two circles")
const SEEDS = 1:(SMOKE ? 1 : 2)
const FINE = -2.6:(SMOKE ? 0.05 : 0.002):2.6

function draw(rng, pts, cw, B)
    i = [min(searchsortedfirst(cw, rand(rng)), length(cw)) for _ in 1:B]
    return pts[:, i] .+ S₀ .* randn(rng, 2, B)
end

# --- the energy network -----------------------------------------------------------------------------
input32(x, t) = vcat(x, Float32.(embed(t)) .* ones(Float32, 1, size(x, 2)))     # t is never differentiated
function train_energy(seed, pts, w; steps = SMOKE ? 2 : 8000, B = SMOKE ? 4 : 512)
    rng, cw = Xoshiro(seed), cumsum(w)
    net = Chain(Dense(12 => 128, swish), Dense(128 => 128, swish), Dense(128 => 1))
    ps, st = Lux.setup(rng, net)
    predictor(input) = NoisePredictor(EnergyNetwork(net), sched; input, ad = SecondOrder(AutoForwardDiff(), AutoZygote()))
    pred = predictor(input32)
    opt = Optimisers.setup(Optimisers.Adam(2.0f-3), ps)
    losses = Float64[]
    for k in 1:steps
        t = Float32.(1e-3 .+ (1 - 1e-3) .* rand(rng, 1, B) .^ 2)
        k == 1 + steps * 2 ÷ 3 && Optimisers.adjust!(opt, 2.0f-4)
        l, g, _ = denoising_gradient(pred, Float32.(draw(rng, pts, cw, B)), t, randn(rng, Float32, 2, B), ps, st)
        opt, ps = Optimisers.update!(opt, ps, g)
        push!(losses, l)
    end
    return (predictor(input), f64(ps), st, mean(last(losses, 500)))
end
"-E(αz, t) for the columns of Z."
function logdensity(pred, ps, st, Z, t = T_READ)
    net = pred.model.model
    return -vec(first(net(input(alpha(sched, t) .* Z, t), ps, st)))
end
slice(c, v, ys) = c == 1 ? [fill(v, 1, length(ys)); ys'] : [ys'; fill(v, 1, length(ys))]
"Shares of a density on the slice, each point counted for the nearest branch, and its part farther than τ from all."
function density_shares(logp, c, v, b)
    l = logp(slice(c, v, FINE))
    p = exp.(l .- maximum(l))
    p ./= sum(p)
    s = zeros(length(b))
    foreach((y, q) -> s[nearest(b, y)] += q, FINE, p)
    return (s, sum(p[[minimum(abs.(b .- y)) > τ for y in FINE]]))
end
"On the plane: the part of the mass beyond radius 1.5, and the part farther than τ from the curve."
function plane(logp, pts)
    g = range(-2.6, 2.6; length = SMOKE ? 40 : 521)
    Z = reduce(hcat, [[x, y] for x in g for y in g])
    l = logp(Z)
    p = exp.(l .- maximum(l)); p ./= sum(p)
    heavy = findall(>(1e-9), p)
    off = sum(i -> minimum(abs2(Z[1, i] - pts[1, j]) + abs2(Z[2, i] - pts[2, j]) for j in axes(pts, 2)) > τ^2 ? p[i] : 0.0, heavy)
    return (sum(p[i] for i in heavy if hypot(Z[1, i], Z[2, i]) > 1.5; init = 0.0), off)
end

# --- the energy and the loss at each noise level --------------------------------------------------------
const LEVELS = (0.002, 0.02, 0.05, 0.1, 0.2, 0.4)
"The part of a density on the plane of z = x/α that lies in the second piece of the law. The grid reaches 3σ/α further."
function second_part(logp, name, t)
    e = 2.6 + 3 * sigma(sched, t) / alpha(sched, t)
    g = range(-e, e; length = SMOKE ? 40 : 601)
    Z = reduce(hcat, [[x, y] for x in g for y in g])
    l = logp(Z)
    p = exp.(l .- maximum(l))
    inside = name == "D-curve" ? Z[2, :] .< 0 : vec(sum(abs2, Z; dims = 1)) .> 1.5^2
    return sum(p[inside]) / sum(p)
end
"log p_t(αz) of the law itself, up to a constant."
function smoothed(pts, w, Z, t)
    a, s = alpha(sched, t), sigma(sched, t)
    v = S₀^2 + (s / a)^2
    return map(eachcol(Z)) do z
        e = [log(w[j]) - ((z[1] - pts[1, j])^2 + (z[2] - pts[2, j])^2) / 2v for j in eachindex(w)]
        (m = maximum(e); m + log(sum(exp, e .- m)))
    end
end
"The denoising losses at level t: of the network, and of the exact noise predictor of the law, on the same draws."
function losses(pred, ps, st, pts, w, t)
    rng, n = Xoshiro(7), SMOKE ? 20 : 20_000
    a, s = alpha(sched, t), sigma(sched, t)
    ε = randn(rng, 2, n)
    X = a .* draw(rng, pts, cumsum(w), n) .+ s .* ε
    v = a^2 * S₀^2 + s^2
    exact = similar(X)
    for i in axes(X, 2)
        e = [log(w[j]) - ((X[1, i] - a * pts[1, j])^2 + (X[2, i] - a * pts[2, j])^2) / 2v for j in eachindex(w)]
        q = exp.(e .- maximum(e)); q ./= sum(q)
        exact[:, i] .= s .* (X[:, i] .- a .* (pts * q)) ./ v
    end
    learned = first(epsilon(pred, X, t, ps, st))
    return (sum(abs2, learned .- ε) / 2n, sum(abs2, exact .- ε) / 2n)
end

# --- Gaussian mixtures by EM ------------------------------------------------------------------------
struct Mixture
    w::Vector{Float64}
    μ::Matrix{Float64}
    Σ::Vector{Matrix{Float64}}
end
function component_logs(m::Mixture, X)
    L = zeros(length(m.w), size(X, 2))
    for k in eachindex(m.w)
        P, d = inv(m.Σ[k]), X .- m.μ[:, k]
        L[k, :] .= log(m.w[k]) - logdet(m.Σ[k]) / 2 - log(2π) .- vec(sum(d .* (P * d); dims = 1)) ./ 2
    end
    return L
end
logsum(L) = (m = maximum(L; dims = 1); vec(m .+ log.(sum(exp.(L .- m); dims = 1))))
(m::Mixture)(X) = logsum(component_logs(m, X))
"The best of three starts by likelihood."
function fit_mixture(rng, X, K; steps = SMOKE ? 2 : 300)
    best, value = nothing, -Inf
    for _ in 1:3
        m = Mixture(fill(1 / K, K), X[:, rand(rng, axes(X, 2), K)], [0.1 * Matrix(1.0I, 2, 2) for _ in 1:K])
        for _ in 1:steps
            L = component_logs(m, X)
            R = exp.(L .- logsum(L)')
            n = vec(sum(R; dims = 2)) .+ 1e-8
            μ = (X * R') ./ n'
            m = Mixture(n ./ sum(n), μ, [Symmetric(((X .- μ[:, k]) .* R[k, :]') * (X .- μ[:, k])') ./ n[k] + 1e-6I for k in 1:K])
        end
        l = mean(m(X))
        l > value && ((best, value) = (m, l))
    end
    return best
end

# --- one model, all queries -------------------------------------------------------------------------
function energy_rows(L, seed, fine, wf)
    clock = @elapsed ((pred, ps, st, loss) = train_energy(100seed + length(L.name), fine, wf))
    nodes = field_nodes(Xoshiro(1), 2; samples = SMOKE ? 2 : 8, levels = range(0.001, 0.01; length = SMOKE ? 2 : 8))
    m = ImplicitDiffusion(pred, nodes; λ = density_lambda(sched, nodes), batched = true)
    logp(Z) = logdensity(pred, ps, st, Z)
    rows = map([(c, v) for (c, vs) in L.clamps for v in (SMOKE ? vs[1:1] : vs)]) do (c, v)
        b = branches(L.name, c, v)
        z₀, ρ = [0.0, 0.0], [0.0, 0.0]
        z₀[c], ρ[c] = v, Inf
        n = SMOKE ? 10 : 1000
        roots = try
            mix, _ = implicit_mixture(m, z₀, ρ, ps, st; coords = [3 - c], nstarts = SMOKE ? 1 : 32, spread = 1.5, rng = Xoshiro(1))
            s, off = zeros(length(b)), 0.0
            for (w, comp) in zip(LenticulumCore.mixture_weights(mix), mix.components)
                y = LenticulumCore.belief_mean(comp)[1]
                s[nearest(b, y)] += w
                minimum(abs.(b .- y)) > τ && (off += w)
            end
            (s, off)
        catch e
            e isa ArgumentError || rethrow()                   # no stable root
            nothing
        end
        (; c, v, p = exact_shares(fine, wf, c, v, b), own = density_shares(logp, c, v, b),
         repaint = measured(b, query(m, ps, st, c, v; n, resample = 3, seed = 3)),
         smc = measured(b, query(m, ps, st, c, v; n, smc = true, seed = 4)), roots)
    end
    pts, w = law(L.pieces, SMOKE ? 60 : 400)
    levels = [(; t, own = second_part(Z -> logdensity(pred, ps, st, Z, t), L.name, t), exact = second_part(Z -> smoothed(pts, w, Z, t), L.name, t),
               loss = losses(pred, ps, st, pts, w, t)) for t in LEVELS]
    return (; law = L.name, seed, loss, clock, plane = plane(logp, first(law(L.pieces, 400))), levels, rows)
end
function mixture_rows(L, K, seed, fine, wf)
    X = draw(Xoshiro(seed), fine, cumsum(wf), SMOKE ? 200 : 10_000)
    m = fit_mixture(Xoshiro(10seed + K), X, K)
    held = draw(Xoshiro(99), fine, cumsum(wf), SMOKE ? 200 : 10_000)
    rows = [(; c, v, p = exact_shares(fine, wf, c, v, branches(L.name, c, v)), own = density_shares(m, c, v, branches(L.name, c, v)))
            for (c, vs) in L.clamps for v in (SMOKE ? vs[1:1] : vs)]
    return (; law = L.name, K, seed, fit = mean(m(held)), plane = plane(m, first(law(L.pieces, 400))), rows)
end

function report()
    BLAS.set_num_threads(1)
    laws = [L for L in LAWS if L.name in NAMES]
    data = Dict(L.name => law(L.pieces, 20_000) for L in laws)
    nets = [Threads.@spawn energy_rows(L, s, data[L.name]...) for L in laws for s in SEEDS]
    mixes = [Threads.@spawn mixture_rows(L, K, s, data[L.name]...) for L in laws for K in (SMOKE ? (4,) : (8, 16, 32)) for s in SEEDS]
    nets, mixes = fetch.(nets), fetch.(mixes)
    show2(::Nothing, p) = "none        "
    show2((s, off), p) = @sprintf("%.3f (%.2f)", tv(s, p), off)
    println("total variation of the branch shares from the data's (and the part farther than $τ from every branch)")
    println("  model's own shares by quadrature | resample = 3 | smc | roots with Laplace weights || from the model's own: resample, smc, roots | model's own shares, exact shares")
    for r in nets
        @printf("energy network, %s, seed %d: loss %.4f, %.0f s; on the plane: beyond radius 1.5 %.3f, off the curve %.3f\n", r.law, r.seed, r.loss, r.clock, r.plane...)
        println("  level t, σ/α: weight of the second piece in the energy, in the law | denoising loss per coordinate, smallest possible")
        for q in r.levels
            @printf("  %.3f, %.3f: %.3f, %.3f | %.4f, %.4f\n", q.t, sigma(sched, q.t) / alpha(sched, q.t), q.own, q.exact, q.loss...)
        end
        for q in r.rows
            o = q.own[1]
            @printf("  %s=%5.2f: %s | %s | %s | %s || %.3f %.3f %s | %s, %s\n", q.c == 1 ? "x" : "y", q.v, show2(q.own, q.p), show2(q.repaint, q.p), show2(q.smc, q.p),
                    show2(q.roots, q.p), tv(q.repaint[1], o), tv(q.smc[1], o), q.roots === nothing ? "none " : @sprintf("%.3f", tv(q.roots[1], o)),
                    join([@sprintf("%.3f", x) for x in o], " "), join([@sprintf("%.3f", x) for x in q.p], " "))
        end
    end
    println("Gaussian mixtures: held-out log-likelihood | plane | per query")
    for r in mixes
        @printf("K = %2d, %-11s seed %d: %.3f | %.3f %.3f | %s\n", r.K, r.law, r.seed, r.fit, r.plane..., join([show2(q.own, q.p) for q in r.rows], ", "))
    end
    println("means over the queries, both seeds")
    for L in laws
        rs = [q for r in nets if r.law == L.name for q in r.rows]
        got = [q for q in rs if q.roots !== nothing]
        @printf("  %-11s energy: own %.3f, resample %.3f, smc %.3f, roots %.3f (%d of %d) | from own: resample %.3f, smc %.3f, roots %.3f | equal %.3f\n", L.name,
                mean(q -> tv(q.own[1], q.p), rs), mean(q -> tv(q.repaint[1], q.p), rs), mean(q -> tv(q.smc[1], q.p), rs), isempty(got) ? NaN : mean(q -> tv(q.roots[1], q.p), got),
                length(got), length(rs), mean(q -> tv(q.repaint[1], q.own[1]), rs), mean(q -> tv(q.smc[1], q.own[1]), rs),
                isempty(got) ? NaN : mean(q -> tv(q.roots[1], q.own[1]), got), mean(q -> tv(q.p, fill(1 / length(q.p), length(q.p))), rs))
        for K in unique(r.K for r in mixes)
            @printf("  %-11s mixture of %d: %.3f\n", L.name, K, mean(q -> tv(q.own[1], q.p), [q for r in mixes if r.law == L.name && r.K == K for q in r.rows]))
        end
    end
end
@isdefined(ENERGY_SETUP_ONLY) || report()                    # `smc_level.jl` includes the training
