# Weights of `smc` down to one noise level only, and replacement of the clamps below it: does it repair `smc` with a learned
# energy? Recorded in `examples/energy_shares.md`, "Weights at high noise only".
#
# Run: julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/smc_level.jl
# Smoke: LENTICULUM_SMOKE=true.
#
# The laws, queries and networks of `energy_shares.jl` (trained again here, with the same seeds), and the closed form of the law.
const ENERGY_SETUP_ONLY = true
include(joinpath(@__DIR__, "energy_shares.jl"))
const VD = VariationalDiffusion
const CUTS = SMOKE ? (0.0, 0.1, 2.0) : (0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 2.0)     # 0: `smc` throughout; 2: `resample` throughout

"""
As `implicit_sample`: with `smc = true` down to the level `until`, then with `resample`. At the change the chains are resampled by their
weights and the clamps get their noise. Also returns, for each weighted step, the effective part of the chains by that step's weights alone.
"""
function hybrid(m, z₀, ρ, ps, st; n, steps = SMOKE ? 5 : 100, until, resample = 3, rng)
    s = VD._schedule(m)
    C = isinf.(ρ); F = .!C
    ts = VD._logsnr_grid(s, 1.0, s.tmin, steps)
    X = randn(rng, length(z₀), n)
    ess = fill(NaN, steps)
    weighted = until < 1
    L, logw = zeros(n), zeros(n)
    if weighted
        X[C, :] .= alpha(s, ts[1]) .* z₀[C]
        L, st = VD._logdensity_columns(m, X, ts[1], ps, st)
        logw = L .+ vec(sum(abs2, X[F, :]; dims = 1)) ./ 2
    else
        VD._replace!(X, C, z₀, s, ts[1], rng)
    end
    for k in 1:steps
        t, u = ts[k], ts[k + 1]
        if weighted && u < until
            X = X[:, VD._systematic(rng, logw)]
            VD._replace!(X, C, z₀, s, t, rng)
            weighted = false
        end
        if weighted
            M, sd, st = VD._ancestral_parts(m, X, t, u, ps, st)
            Y = copy(X)
            Y[F, :] .= M[F, :] .+ sd .* randn(rng, count(F), n)
            Y[C, :] .= alpha(s, u) .* z₀[C]
            Lu, st = VD._logdensity_columns(m, Y, u, ps, st)
            a, v = alpha(s, t) / alpha(s, u), VD._transition_variance(s, t, u)
            δ = Lu .- L .- vec(sum(abs2, X[F, :] .- a .* Y[F, :]; dims = 1)) ./ (2v) .+ vec(sum(abs2, Y[F, :] .- M[F, :]; dims = 1)) ./ (2sd^2)
            ess[k] = VD._ess(δ) / n
            logw = logw .+ δ
            X, L = Y, Lu
            if VD._ess(logw) < n / 2
                i = VD._systematic(rng, logw)
                X, L, logw = X[:, i], L[i], zeros(n)
            end
        else
            for r in 0:resample
                X, st = VD._ancestral(m, X, t, u, ps, st, rng)
                VD._replace!(X, C, z₀, s, u, rng)
                r < resample && (X = VD._renoise(s, X, u, t, rng))
            end
        end
    end
    weighted && (X = X[:, VD._systematic(rng, logw)])
    X̂, st = VD._denoise_columns(m, X, last(ts), ps, st)
    X̂[C, :] .= z₀[C]
    return (X̂, ess, ts)
end

function compare()
    BLAS.set_num_threads(1)
    laws = [L for L in LAWS if L.name in NAMES]
    data = Dict(L.name => law(L.pieces, 20_000) for L in laws)
    coarse = Dict(L.name => law(L.pieces, SMOKE ? 60 : 400) for L in laws)
    keys = [(L, s) for L in laws for s in SEEDS]
    nets = Dict(zip([(L.name, s) for (L, s) in keys], fetch.([Threads.@spawn train_energy(100s + length(L.name), data[L.name]...) for (L, s) in keys])))
    nodes = field_nodes(Xoshiro(1), 2; samples = 2, levels = range(0.001, 0.01; length = 2))
    function model(name, src)
        if src == 0
            mix = GaussianMixtureEps(sched, coarse[name][1]; s = S₀, weights = coarse[name][2])
            return (ImplicitDiffusion(NoisePredictor(mix, sched), nodes), LuxCore.setup(Xoshiro(0), mix)...)
        end
        pred, ps, st, _ = nets[(name, src)]
        return (ImplicitDiffusion(pred, nodes; batched = true), ps, st)
    end
    jobs = [(; L, c, v, src, cut) for L in laws for (c, vs) in L.clamps for v in (SMOKE ? vs[1:1] : vs) for src in (0, SEEDS...) for cut in CUTS]
    n = SMOKE ? 10 : 1000
    out = fetch.(map(jobs) do j
        Threads.@spawn begin
            m, ps, st = model(j.L.name, j.src)
            z₀, ρ = [0.0, 0.0], [0.0, 0.0]
            z₀[j.c], ρ[j.c] = j.v, Inf
            Z, ess, ts = hybrid(m, z₀, ρ, ps, st; n, until = j.cut, rng = Xoshiro(11))
            # at both ends this is `implicit_sample`, draw for draw
            j.cut == 0 && @assert Z ≈ first(implicit_sample(m, z₀, ρ, ps, st; n, steps = SMOKE ? 5 : 100, smc = true, rng = Xoshiro(11)))
            j.cut == 2 && @assert Z ≈ first(implicit_sample(m, z₀, ρ, ps, st; n, steps = SMOKE ? 5 : 100, resample = 3, rng = Xoshiro(11)))
            b = branches(j.L.name, j.c, j.v)
            share, off = measured(b, Z[3 - j.c, :])
            (; tv = tv(share, exact_shares(data[j.L.name]..., j.c, j.v, b)), off, ess, ts)
        end
    end)
    println("mean TV over the queries, largest TV, part farther than $τ from every branch")
    for L in laws, src in (0, SEEDS...)
        println(L.name, src == 0 ? ", exact energy" : ", learned energy, seed $src")
        of(cut) = [out[i] for i in eachindex(jobs) if jobs[i].L.name == L.name && jobs[i].src == src && jobs[i].cut == cut]
        for cut in CUTS
            r = of(cut)
            @printf("  weights down to t = %.2f: %.3f, %.3f, %.2f\n", cut, mean(x -> x.tv, r), maximum(x -> x.tv, r), mean(x -> x.off, r))
        end
        r = of(0.0)
        println("  effective part of the chains after one step, mean over the queries: ",
                join([@sprintf("t = %.3f: %.3f", r[1].ts[k + 1], mean(x -> x.ess[k], r)) for k in (SMOKE ? (1:5) : (50:10:100))], ", "))
    end
end
compare()
