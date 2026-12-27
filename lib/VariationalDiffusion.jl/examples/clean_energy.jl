# One energy for clean data, trained by different losses: which of them gives the branches the right weights?
# Recorded in `examples/clean_energy.md`; F12 (a), stage X3 of RQ-009.
#
# Run: julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/clean_energy.jl
# Smoke: LENTICULUM_SMOKE=true.
#
# The laws and queries of `energy_shares.jl` (data noise 0.02). The energy is E(x) = |x|²/(2·1.5²) + net(x), with the hidden layers, steps and
# optimiser of the energy network there, and no noise level. The losses:
#   - score:     score matching, here by denoising at σ/α = 0.015 alone. Its population objective is that of score matching (and of sliced
#                score matching) for the data smoothed by this σ;
#   - ED:        energy discrepancy, contrastive form, 16 perturbed points per sample; perturbation √t log-uniform in [0.02, 1];
#   - NCE broad: noise contrastive estimation against N(0, 1.5² I), 4 noise points per sample;
#   - NCE mix:   the same against a Gaussian mixture with 8 components, fitted by EM to 10000 samples.
# Everything is measured by quadrature, without a sampler: the shares of the queries, the weight of the second piece on the plane, the
# mass off the curve, the held-out log-likelihood, and log Z (0 where the absolute level is learned).
const ENERGY_SETUP_ONLY = true
include(joinpath(@__DIR__, "energy_shares.jl"))

const R = 1.5                                                  # width of the reference and of the broad noise
const LOSSES = ("score", "ED", "NCE broad", "NCE mix")
const WIDTHS = (0.02f0, 1.0f0)
broad(X) = -vec(sum(abs2, X; dims = 1)) ./ (2R^2) .- log(2π * R^2)
"A sample of a Gaussian mixture."
function draw(rng, m::Mixture, B)
    c = cumsum(m.w)
    ch = [cholesky(Symmetric(S)).L for S in m.Σ]
    return reduce(hcat, [(k = min(searchsortedfirst(c, rand(rng)), length(c)); m.μ[:, k] .+ ch[k] * randn(rng, size(m.μ, 1))) for _ in 1:B])
end

function train_clean(loss, seed, pts, w; steps = SMOKE ? 2 : 8000, B = SMOKE ? 4 : 256, keep = Ref{Any}())
    rng, cw = Xoshiro(seed), cumsum(w)
    net = Chain(Dense(2 => 128, swish), Dense(128 => 128, swish), Dense(128 => 1))
    ps, st = Lux.setup(rng, net)
    E(X, p) = vec(sum(abs2, X; dims = 1)) ./ Float32(2R^2) .+ vec(first(net(X, p, st)))
    data(n) = draw(rng, pts, cw, n)
    noise, logq = if loss == "NCE mix"
        q = fit_mixture(Xoshiro(seed), data(SMOKE ? 200 : 10_000), 8)
        keep[] = q                                             # for `clean_sampling.jl`
        (n -> draw(rng, q, n), q)
    else
        (n -> R .* randn(rng, 2, n), broad)
    end
    # the predictor for the score: ε̂ = σ∇E at one level
    reference(x) = sum(abs2, x; dims = 1) ./ Float32(2R^2)
    pred = NoisePredictor(EnergyNetwork(net), sched; input = (x, t) -> x, ad = SecondOrder(AutoForwardDiff(), AutoZygote()))
    a, s = Float32(alpha(sched, T_READ)), Float32(sigma(sched, T_READ))
    softplus(x) = max(x, 0) + log1p(exp(-abs(x)))
    opt = Optimisers.setup(Optimisers.Adam(2.0f-3), ps)
    for k in 1:steps
        k == 1 + steps * 2 ÷ 3 && Optimisers.adjust!(opt, 2.0f-4)
        X = Float32.(data(B))
        g = if loss == "score"
            # the reference's part of ε̂ moves to the target: σ x_t / R²
            ε = randn(rng, Float32, 2, B)
            xt = a .* X .+ s .* ε
            last_two = denoising_gradient(pred, X, fill(Float32(T_READ), 1, B), ε, ps, st)
            r = s .* xt ./ Float32(R^2)
            extra = epsilon_vjp_params(pred, xt, fill(Float32(T_READ), 1, B), ps, st, (2.0f0 / B) .* r)
            Optimisers.fmap((p, q) -> p isa AbstractArray ? p .+ q : p, last_two[2], extra)
        elseif loss == "ED"
            M = 16
            h = WIDTHS[1] .* (WIDTHS[2] / WIDTHS[1]) .^ rand(rng, Float32, 1, B)
            centre = X .+ h .* randn(rng, Float32, 2, B)
            Y = reshape(reshape(centre, 2, 1, B) .+ reshape(h, 1, 1, B) .* randn(rng, Float32, 2, M, B), 2, :)
            Zygote.gradient(ps) do p
                e = E(hcat(X, Y), p)
                D = e[1:B]' .- reshape(e[(B + 1):end], M, B)
                top = Zygote.@ignore max.(maximum(D; dims = 1), 0)
                sum(top .+ log.((exp.(-top) .+ sum(exp.(D .- top); dims = 1)) ./ M)) / B
            end[1]
        else
            ν = 4
            Y = Float32.(noise(ν * B))
            lx, ly = Float32.(logq(X)), Float32.(logq(Y))
            Zygote.gradient(ps) do p
                e = E(hcat(X, Y), p)
                dx = .-e[1:B] .- lx .- log(Float32(ν))
                dy = .-e[(B + 1):end] .- ly .- log(Float32(ν))
                (sum(softplus.(.-dx)) + sum(softplus.(dy))) / B
            end[1]
        end
        opt, ps = Optimisers.update!(opt, ps, g)
    end
    p64 = f64(ps)
    return Z -> -vec(sum(abs2, Z; dims = 1)) ./ (2R^2) .- vec(first(net(Z, p64, st)))
end

"log Z by quadrature on the plane; the spacing is half the data noise."
function lognormaliser(logp)
    g = range(-4, 4; length = SMOKE ? 40 : 801)
    l = logp(reduce(hcat, [[x, y] for x in g for y in g]))
    return maximum(l) + log(sum(exp, l .- maximum(l))) + 2log(step(g))
end
function clean_rows(L, loss, seed, fine, wf)
    clock = @elapsed logp = train_clean(loss, 100seed + length(L.name), fine, wf)
    return (; law = L.name, loss, seed, clock, score_clean(L, logp, fine, wf)...)
end
function score_clean(L, logp, fine, wf)
    held = draw(Xoshiro(99), fine, cumsum(wf), SMOKE ? 200 : 10_000)
    z = lognormaliser(logp)
    coarse = first(law(L.pieces, SMOKE ? 60 : 400))
    return (; z, fit = mean(logp(held)) - z, plane = plane(logp, coarse), second = second_part(logp, L.name, 1e-3),
            rows = [(; p = exact_shares(fine, wf, c, v, branches(L.name, c, v)), own = density_shares(logp, c, v, branches(L.name, c, v)))
                    for (c, vs) in L.clamps for v in (SMOKE ? vs[1:1] : vs)])
end
"log density of the law itself, normalised."
function truth(pts, w)
    return Z -> [(e = log.(w) .- (view(pts, 1, :) .- z[1]) .^ 2 ./ (2S₀^2) .- (view(pts, 2, :) .- z[2]) .^ 2 ./ (2S₀^2);
                  m = maximum(e); m + log(sum(exp, e .- m)) - log(2π * S₀^2)) for z in eachcol(Z)]
end

function clean_report()
    BLAS.set_num_threads(1)
    laws = [L for L in LAWS if L.name in NAMES]
    data = Dict(L.name => law(L.pieces, 20_000) for L in laws)
    println("held-out log-likelihood | log Z | second piece (outer circle, lower half) | off the curve | mean TV of the shares | per query (part farther than $τ from every branch)")
    show_row(name, r) = @printf("  %-18s %7.3f | %7.3f | %.3f | %.3f | %.3f | %s\n", name, r.fit, r.z, r.second, r.plane[2], mean(q -> tv(q.own[1], q.p), r.rows),
                                join([@sprintf("%.3f (%.2f)", tv(q.own[1], q.p), q.own[2]) for q in r.rows], ", "))
    jobs = [(L, loss, s) for L in laws for loss in LOSSES for s in SEEDS]
    out = fetch.([Threads.@spawn clean_rows(L, loss, s, data[L.name]...) for (L, loss, s) in jobs])
    for L in laws
        println(L.name)
        show_row("the law", score_clean(L, truth(law(L.pieces, SMOKE ? 60 : 400)...), data[L.name]...))
        for r in out
            r.law == L.name && show_row("$(r.loss), seed $(r.seed)", r)
        end
    end
    println("seconds of training, all at once on $(Threads.nthreads()) threads: ", join(["$l $(round(Int, mean(r.clock for r in out if r.loss == l)))" for l in LOSSES], ", "))
end
@isdefined(CLEAN_SETUP_ONLY) || clean_report()             # `clean_sampling.jl` includes the losses
