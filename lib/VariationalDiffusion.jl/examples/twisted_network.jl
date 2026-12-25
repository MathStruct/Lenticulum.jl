# The twisted diffusion sampler with trained energy networks: soft evidence and clamps on the D-curve and the 90/10 circles.
# Recorded in `src/sampler.md` §6; F55.
#
# Run: julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/twisted_network.jl      (about 10 minutes, most of it training)
# Smoke: LENTICULUM_SMOKE=true.
#
# The networks and queries of `energy_shares.jl` and the soft evidence x ~ N(0.5, 0.3²) of `clean_sampling.jl`. Two references: the law, by quadrature; and
# for soft evidence the network's own reverse process, 40000 draws weighted by the likelihood, which is what the sampler converges to.
const SAMPLING_SETUP_ONLY = true
include(joinpath(@__DIR__, "clean_sampling.jl"))
const REPEATS = SMOKE ? 2 : 5

function network_rows(L, seed, fine, wf)
    s0, n = 100seed + length(L.name), SMOKE ? 20 : 1000
    pred, ps, st, _ = train_energy(s0, fine, wf)
    m = ImplicitDiffusion(pred, field_nodes(Xoshiro(1), 2; samples = 2, levels = range(0.001, 0.01; length = 2)); batched = true)
    steps = SMOKE ? 5 : 100
    rows = []
    for (c, vs) in L.clamps, v in (SMOKE ? vs[1:1] : vs)
        b = branches(L.name, c, v)
        p = exact_shares(fine, wf, c, v, b)
        z, ρ = c == 1 ? ([v, 0.0], [Inf, 0.0]) : ([0.0, v], [0.0, Inf])
        twisted = [measured(b, first(implicit_sample(m, z, ρ, ps, st; n, steps, twisted = true, rng = Xoshiro(r)))[3 - c, :])[1] for r in 1:REPEATS]
        repaint = [measured(b, query(m, ps, st, c, v; n, resample = 3, seed = r))[1] for r in 1:REPEATS]
        push!(rows, (; name = "$(c == 1 ? "x" : "y") = $v", twisted = [tv(q, p) for q in twisted], repaint = [tv(q, p) for q in repaint], own = NaN))
    end
    k = ngroups(L.name, :soft)
    exact = truth(law(L.pieces, SMOKE ? 60 : 400)...)
    p, _ = plane_shares(L.name, :soft, Z -> exact(Z) .+ soft(Z))
    P, _ = implicit_sample(m, zeros(2), zeros(2), ps, st; n = 40n, steps, rng = Xoshiro(99))
    own = count_shares(group(L.name, :soft, P), exp.(soft(P)), k)
    time = @elapsed draws = [first(implicit_sample(m, [0.5, 0.0], [1 / 0.3, 0.0], ps, st; n, steps, twisted = true, rng = Xoshiro(r))) for r in 1:REPEATS]
    q = [count_shares(group(L.name, :soft, Z), ones(n), k) for Z in draws]
    push!(rows, (; name = "soft", twisted = [tv(x, p) for x in q], repaint = [NaN], own = tv(own, p), limit = tv(mean(q), own), seconds = time / REPEATS))
    return (; law = L.name, seed, rows)
end
function network_report()
    BLAS.set_num_threads(1)
    laws = [L for L in LAWS if L.name in NAMES]
    data = Dict(L.name => law(L.pieces, 20_000) for L in laws)
    res = fetch.([Threads.@spawn network_rows(L, s, data[L.name]...) for L in laws for s in SEEDS])
    f(v) = join([@sprintf("%.3f", x) for x in v], " ")
    println("TV of the shares from the law, per run: twisted | resample = 3")
    for r in res, q in r.rows
        println(r.law, ", seed ", r.seed, ", ", q.name, ": ", f(q.twisted), " | ", f(q.repaint),
                q.name == "soft" ? @sprintf(" | the reverse process reweighted %.3f, mean of the runs from it %.3f, %.1f s per query", q.own, q.limit, q.seconds) : "")
    end
    for L in laws
        c = [q for r in res if r.law == L.name for q in r.rows if q.name != "soft"]
        e = [q for r in res if r.law == L.name for q in r.rows if q.name == "soft"]
        @printf("%s: clamps, twisted %.3f, resample = 3 %.3f; soft evidence, twisted %.3f, the reverse process reweighted %.3f\n", L.name,
                mean(q -> mean(q.twisted), c), mean(q -> mean(q.repaint), c), mean(q -> mean(q.twisted), e), mean(q -> q.own, e))
    end
end
network_report()
