# Sampling a clean energy, its product with another relation, and soft evidence. Recorded in `examples/clean_energy.md`, "Sampling".
# F12 (b), stage X3 of RQ-009.
#
# Run: julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/clean_sampling.jl
# Smoke: LENTICULUM_SMOKE=true.
#
# The energies of `clean_energy.jl` trained by NCE against a fitted mixture, on the D-curve and the 90/10 circles. Three tasks:
#   - clamps: the queries of `energy_shares.jl`;
#   - product: the law times the relation y = x, 97 Gaussians of width 0.05 along the line;
#   - soft evidence: x ~ N(0.5, 0.3²).
# Two samplers of exp(-E) times the evidence:
#   - importance: draws from the fitted mixture given the evidence, in closed form (with a tenth from the broad reference), weighted by the energy;
#   - tempering: sequential Monte Carlo from the reference N(0, 1.5² I) with adaptive temperatures and at least three MALA moves at each.
# The baseline is the energy network with noise levels: `resample = 3` for clamps, MALA at every level for the product, without and with `smc`,
# and `twisted` for soft evidence. Every sampler but the baseline's clamps is repeated. The variance of the shares over the runs gives the effective number of draws,
# the number of independent draws with the same variance, and with it the cost of one. Without weights the chains of the baseline are independent.
# References by quadrature with the law, and with the energy itself (the error of the sampler alone).
const CLEAN_SETUP_ONLY = true
include(joinpath(@__DIR__, "clean_energy.jl"))

const LINE = [[u, u] for u in range(-2.4, 2.4; length = 97)]
const WL = 0.05
const RUNS = SMOKE ? 2 : 10
# the baseline's product: smc or not, MALA steps per level
const PRODUCTS = ((false, 3), (false, 10), (true, 3))
line(Z) = logsum(reduce(vcat, [.-(sum(abs2, Z .- c; dims = 1)) ./ (2WL^2) for c in LINE])) .- log(length(LINE) * 2π * WL^2)
soft(Z) = .-(Z[1, :] .- 0.5) .^ 2 ./ (2 * 0.3^2) .- log(2π * 0.3^2) / 2
ess(l) = (w = exp.(l .- maximum(l)); sum(w)^2 / sum(abs2, w))
pick(rng, w, n) = (c = cumsum(w ./ sum(w)); u = rand(rng) / n; [min(searchsortedfirst(c, u + (k - 1) / n), length(w)) for k in 1:n])

# --- the fitted mixture given the evidence, and its log density ----------------------------------------
"The mixture times the Gaussian N(c, diag(v)) as a function; v = Inf leaves a coordinate free."
function given(q::Mixture, c, v)
    parts = map(eachindex(q.w)) do k
        P = inv(q.Σ[k]) + Diagonal(1 ./ v)
        Σ = Matrix(Symmetric(inv(P)))
        μ = Σ * (q.Σ[k] \ q.μ[:, k] .+ c ./ v)
        s = findall(isfinite, v)
        d, C = c[s] .- q.μ[s, k], q.Σ[k][s, s] + Diagonal(v[s])
        (log(q.w[k]) - (logdet(C) + dot(d, C \ d)) / 2, μ, Σ)
    end
    l = first.(parts); w = exp.(l .- maximum(l))
    return Mixture(w ./ sum(w), reduce(hcat, getindex.(parts, 2)), getindex.(parts, 3))
end
function join_mixtures(ms, ls)
    w = exp.(ls .- maximum(ls))
    return Mixture(reduce(vcat, [a .* m.w for (a, m) in zip(w ./ sum(w), ms)]), reduce(hcat, [m.μ for m in ms]), reduce(vcat, [m.Σ for m in ms]))
end
level(q::Mixture, c, v) = first(logsum(reduce(vcat, [log(q.w[k]) - logdet(q.Σ[k] + v * I) / 2 - dot(c - q.μ[:, k], (q.Σ[k] + v * I) \ (c - q.μ[:, k])) / 2 for k in eachindex(q.w)][:, :])))

"The mixture for the free coordinate, given that coordinate c has the value v."
function clamped(q::Mixture, c, v)
    parts = map(eachindex(q.w)) do k
        o, Σ = 3 - c, q.Σ[k]
        (log(q.w[k]) - log(Σ[c, c]) / 2 - (v - q.μ[c, k])^2 / (2Σ[c, c]), q.μ[o, k] + Σ[o, c] / Σ[c, c] * (v - q.μ[c, k]), Σ[o, o] - Σ[o, c]^2 / Σ[c, c])
    end
    w = exp.(first.(parts) .- maximum(first.(parts)))
    return Mixture(w ./ sum(w), reshape(getindex.(parts, 2), 1, :), [fill(x[3], 1, 1) for x in parts])
end
logmean(l) = maximum(l) + log(mean(exp, l .- maximum(l)))

# --- the samplers. `target` is a log density on the free coordinates (a matrix with one column per point) ---------
"Weighted draws from the proposal: the points, log weights, evaluations of the energy."
function importance(rng, target, proposal, d, n)
    broad_ = rand(rng, n) .< 0.1
    X = draw(rng, proposal, n)
    X[:, broad_] .= R .* randn(rng, d, count(broad_))
    logr(X) = .-vec(sum(abs2, X; dims = 1)) ./ (2R^2) .- d * log(2π * R^2) / 2
    return (X, target(X) .- logsum(vcat((logdensity_of(proposal, X) .+ log(0.9))', (logr(X) .+ log(0.1))')), n)
end
function logdensity_of(m::Mixture, X)
    L = reduce(vcat, [begin
        P, d = inv(m.Σ[k]), X .- m.μ[:, k]
        (log(m.w[k]) - logdet(m.Σ[k]) / 2 - size(X, 1) * log(2π) / 2) .- sum(d .* (P * d); dims = 1) ./ 2
    end for k in eachindex(m.w)])
    return logsum(L)
end
function value_and_gradient(f, X)
    r = Zygote.withgradient(Z -> (v = f(Z); (sum(v), v)), X)
    return (r.val[2], r.grad[1])
end
"Tempering from a reference with log density `logr` and draws `X`: log π_β = log r + β (target - log r)."
function tempering(rng, target, d, n; moves = 3, X = R .* randn(rng, d, n),
                   logr = X -> .-vec(sum(abs2, X; dims = 1)) ./ (2R^2) .- d * log(2π * R^2) / 2)
    β, h, calls, levels, logz = 0.0, 0.5, n, 0, 0.0
    D = target(X) .- logr(X)
    while β < 1
        # the next temperature halves the effective sample size
        lo, hi = 0.0, 1 - β
        if ess(hi .* D) < n / 2
            for _ in 1:50
                mid = (lo + hi) / 2
                ess(mid .* D) < n / 2 ? (hi = mid) : (lo = mid)
            end
            hi = max(lo, 1e-6)
        end
        w = exp.(hi .* (D .- maximum(D)))
        logz += log(mean(w)) + hi * maximum(D)
        X = X[:, pick(rng, w, n)]
        β = min(β + hi, 1.0)
        levels += 1
        f = let β = β
            X -> logr(X) .+ β .* (target(X) .- logr(X))
        end
        value_grad(X) = value_and_gradient(f, X)
        l, g = value_grad(X)
        calls += 3n
        # moves until the step size fits, at most 40, then `moves` more
        done, k = 0, 0
        while done < moves
            k += 1
            Y = X .+ h .* g .+ sqrt(2h) .* randn(rng, d, n)
            lY, gY = value_grad(Y)
            a = lY .- l .+ (vec(sum(abs2, Y .- X .- h .* g; dims = 1)) .- vec(sum(abs2, X .- Y .- h .* gY; dims = 1))) ./ (4h)
            yes = log.(rand(rng, n)) .< a
            X[:, yes] .= Y[:, yes]; l[yes] .= lY[yes]; g[:, yes] .= gY[:, yes]
            calls += 2n                                        # a value and a gradient count as two
            (k > 40 || 0.4 < mean(yes) < 0.8) && (done += 1)
            h *= exp(2 * (mean(yes) - 0.57))
        end
        D = target(X) .- logr(X)
        levels > 300 && error("no end of the temperatures")
    end
    return (X, logz, calls, levels)
end

# --- tasks: groups of the answer, and their exact shares ------------------------------------------------
"The crossings of the law with y = x."
crossings(name) = name == "D-curve" ? [[1, 1] ./ sqrt(2), [-2, -2] ./ sqrt(5)] : [[s, s] .* r ./ sqrt(2) for r in (1, 2) for s in (1, -1)]
"The group of each column: the nearest crossing, or half (and circle) for soft evidence."
function group(name, task, Z)
    task == :product && return [argmin([sum(abs2, z .- c) for c in crossings(name)]) for z in eachcol(Z)]
    return [(z[2] > 0 ? 1 : 2) + (name == "D-curve" || hypot(z...) < 1.5 ? 0 : 2) for z in eachcol(Z)]
end
ngroups(name, task) = name == "D-curve" ? 2 : 4
count_shares(g, w, k) = [sum(w[g .== i]; init = 0.0) for i in 1:k] ./ sum(w)
function plane_shares(name, task, logp)
    g = range(-2.8, 2.8; length = SMOKE ? 60 : 701)
    Z = reduce(hcat, [[x, y] for x in g for y in g])
    l = logp(Z)
    w = exp.(l .- maximum(l))
    return (count_shares(group(name, task, Z), w, ngroups(name, task)), maximum(l) + log(sum(w)) + 2log(step(g)))
end

function sampling_rows(L, seed, fine, wf)
    rng, n = Xoshiro(seed), SMOKE ? 20 : 1000
    # the number of proposals: a point costs one evaluation of the energy
    N = SMOKE ? 50 : 10_000
    s0 = 100seed + length(L.name)
    fitted = Ref{Any}()
    logp = train_clean("NCE mix", s0, fine, wf; keep = fitted)
    q = fitted[]::Mixture                                      # the noise of the training is the proposal here
    pred, ps, st, _ = train_energy(s0, fine, wf)
    m = ImplicitDiffusion(pred, field_nodes(Xoshiro(1), 2; samples = 2, levels = range(0.001, 0.01; length = 2)); batched = true)
    exact = truth(law(L.pieces, SMOKE ? 60 : 400)...)
    out = []
    for (c, vs) in L.clamps, v in (SMOKE ? vs[1:1] : vs)
        b = branches(L.name, c, v)
        p = exact_shares(fine, wf, c, v, b)
        own = density_shares(logp, c, v, b)[1]
        full(Y) = c == 1 ? vcat(fill(v, 1, size(Y, 2)), Y) : vcat(Y, fill(v, 1, size(Y, 2)))
        target(Y) = logp(full(Y))
        proposal = clamped(q, c, v)
        t1 = @elapsed (X, l, k1) = importance(rng, target, proposal, 1, N)
        shares(X, l) = count_shares([nearest(b, y) for y in vec(X)], exp.(l .- maximum(l)), length(b))
        sI = shares(X, l)
        again = [shares(importance(rng, target, proposal, 1, N)[1:2]...) for _ in 1:RUNS]
        t2 = @elapsed runs = [tempering(rng, target, 1, n) for _ in 1:RUNS]
        sT = [measured(b, vec(Y[1]))[1] for Y in runs]
        t3 = @elapsed base = measured(b, query(m, ps, st, c, v; n, resample = 3, seed))
        # the log density of the clamp's value under the law, by quadrature
        lt = exact(slice(c, v, FINE)); zt = maximum(lt) + log(sum(exp, lt .- maximum(lt))) + log(step(FINE))
        push!(out, (; law = L.name, seed, task = :clamp, p, own, importance = sI, again, free = (true,), tempering = sT, base = [[base[1]]], ess = ess(l), z = zt,
                     zI = logmean(l), zT = getindex.(runs, 2), calls = (k1, mean(getindex.(runs, 3)), [2 * (400 + 1) * n]), times = (t1, t2 / RUNS, [t3])))
    end
    for task in (:product, :soft)
        evidence = task == :product ? line : soft
        target(Z) = logp(Z) .+ evidence(Z)
        k = ngroups(L.name, task)
        p, zt = plane_shares(L.name, task, Z -> exact(Z) .+ evidence(Z))
        own, _ = plane_shares(L.name, task, target)
        proposal = if task == :soft
            given(q, [0.5, 0.0], [0.09, Inf])
        else
            join_mixtures([given(q, c, [WL^2, WL^2]) for c in LINE], [level(q, c, WL^2) for c in LINE])
        end
        t1 = @elapsed (X, l, k1) = importance(rng, target, proposal, 2, N)
        shares(X, l) = count_shares(group(L.name, task, X), exp.(l .- maximum(l)), k)
        again = [shares(importance(rng, target, proposal, 2, N)[1:2]...) for _ in 1:RUNS]
        t2 = @elapsed runs = [tempering(rng, target, 2, n) for _ in 1:RUNS]
        steps = SMOKE ? 5 : 100
        if task == :product
            mix = GaussianMixtureEps(sched, reduce(hcat, LINE); s = WL)
            other = NoisePredictor(mix, sched)
            pr = ProductRelation(m, ImplicitDiffusion(other, m.nodes))
            so = LuxCore.setup(Xoshiro(0), other)
            function shares_of(smc, moves, k_)
                Z, _ = implicit_sample(pr, zeros(2), zeros(2), (ps, so[1]), (st, so[2]); n, steps, smc, corrector = :mala, corrector_steps = moves,
                                       corrector_step = 0.5, rng = Xoshiro(100k_ + seed))
                return count_shares(group(L.name, task, Z), ones(n), k)
            end
            # a prediction counts as two and an energy as one. Per step the prediction of the step, both before the moves (with smc the energy is known from its weight), both for
            # each move; at the end the denoising, with smc also the first energy
            timed = [@timed([shares_of(v..., k_) for k_ in 1:RUNS]) for v in PRODUCTS]
            base, t3, k3 = [x.value for x in timed], [x.time / RUNS for x in timed], [n * (steps * (5 + 3v[2]) + 2 + v[1]) for v in PRODUCTS]
        else
            draws(k_) = count_shares(group(L.name, task, first(implicit_sample(m, [0.5, 0.0], [1 / 0.3, 0.0], ps, st; n, steps, twisted = true, rng = Xoshiro(100k_ + seed)))), ones(n), k)
            timed = @timed([draws(k_) for k_ in 1:RUNS])
            # at every level, the first included, a noise prediction and its derivative by the input, each counted as two
            base, t3, k3 = [timed.value], [timed.time / RUNS], [4n * (steps + 1)]
        end
        push!(out, (; law = L.name, seed, task, p, own, importance = shares(X, l), again, free = task == :product ? .!first.(PRODUCTS) : (false,),
                     tempering = [count_shares(group(L.name, task, Y[1]), ones(n), k) for Y in runs], base, ess = ess(l), z = zt, zI = logmean(l), zT = getindex.(runs, 2),
                     calls = (k1, mean(getindex.(runs, 3)), k3), times = (t1, t2 / RUNS, t3)))
    end
    # is a value of x in the law's range? By the estimated log density of x
    span = L.name == "D-curve" ? 1.0 : 2.0
    xs = (-span - 0.4):0.1:(span + 0.4)
    by_quadrature = [(l = logp(slice(1, x, FINE)); maximum(l) + log(sum(exp, l .- maximum(l)))) for x in xs]
    estimated = [logmean(importance(rng, Y -> logp(vcat(fill(x, 1, size(Y, 2)), Y)), clamped(q, 1, x), 1, N)[2]) for x in xs]
    inside = abs.(xs) .<= span + 1e-9
    auc(s) = mean((a > b) + (a == b) / 2 for a in s[inside], b in s[.!inside])
    return (; rows = out, auc = (auc(by_quadrature), auc(estimated)))
end

"Both samplers on a Gaussian of width 0.02, where every answer is known. This caught an error in the acceptance test."
function check_samplers()
    n = 4000
    known(X) = .-vec(sum(abs2, X .- 0.7; dims = 1)) ./ (2 * 0.02^2) .- log(2π * 0.02^2) / 2
    X, z, _ = tempering(Xoshiro(1), known, 1, n)
    @assert abs(z) < 0.3 && abs(mean(X) - 0.7) < 0.002 && abs(std(X) / 0.02 - 1) < 0.1
    X, l, _ = importance(Xoshiro(1), known, Mixture([1.0], fill(0.69, 1, 1), [fill(0.03^2, 1, 1)]), 1, n)
    w = exp.(l)
    @assert abs(mean(w) - 1) < 0.05 && abs(sum(w .* vec(X)) / sum(w) - 0.7) < 0.002
end

function sampling_report()
    BLAS.set_num_threads(1)
    check_samplers()
    laws = [L for L in LAWS if L.name in NAMES]
    data = Dict(L.name => law(L.pieces, 20_000) for L in laws)
    res = fetch.([Threads.@spawn sampling_rows(L, s, data[L.name]...) for L in laws for s in SEEDS])
    rows = reduce(vcat, [r.rows for r in res])
    show_(x) = join([@sprintf("%.3f", y) for y in x], " ")
    # the TV of every run from the law, and the mean and the range of these
    all_(runs, p) = join([@sprintf("%.3f", tv(x, p)) for x in runs], " ")
    println("shares: the law | the energy itself | importance; TV of each run: tempering | network with noise levels (product: ", join(["smc = $a, $b moves" for (a, b) in PRODUCTS], "; "),
            "); effective part of the proposals; log evidence: the law, importance, tempering")
    for r in rows
        @printf("%s, seed %d, %s: %s | %s | %s; %s | %s; %.3f; %.2f %.2f %s\n", r.law, r.seed, r.task, show_(r.p), show_(r.own), show_(r.importance), all_(r.tempering, r.p),
                join([all_(b, r.p) for b in r.base], "; "), r.ess / r.calls[1], r.z, r.zI, join([@sprintf("%.2f", z) for z in r.zT], " "))
    end
    println("mean TV from the law | from the energy itself; mean error of the log evidence; evaluations and seconds per query")
    for L in laws, task in (:clamp, :product, :soft)
        rs = [r for r in rows if r.law == L.name && r.task == task]
        a(f) = mean(f, rs)
        over(runs, p) = mean(x -> tv(x, p), runs)
        each(v) = join([@sprintf("%.3g", x) for x in v], " ")
        base = each([a(r -> over(r.base[i], r.p)) for i in eachindex(first(rs).base)])
        @printf("%s, %s: energy %.3f, importance %.3f, tempering %.3f (means of single repetitions: %s), noise levels %s | %.3f, %.3f | %.3f, %.3f | effective part %.3f (smallest %.3f) | evaluations %d, %d, %s | seconds %.2f, %.2f, %s\n",
                L.name, task, a(r -> tv(r.own, r.p)), a(r -> tv(r.importance, r.p)), a(r -> over(r.tempering, r.p)), each([a(r -> tv(r.tempering[i], r.p)) for i in 1:RUNS]), base,
                a(r -> tv(r.importance, r.own)), a(r -> over(r.tempering, r.own)), a(r -> abs(r.zI - r.z)), a(r -> mean(z -> abs(z - r.z), r.zT)),
                a(r -> r.ess / r.calls[1]), minimum(r -> r.ess / r.calls[1], rs), a(r -> r.calls[1]), a(r -> r.calls[2]), each(first(rs).calls[3]), a(r -> r.times[1]), a(r -> r.times[2]),
                each([a(r -> r.times[3][i]) for i in eachindex(first(rs).times[3])]))
    end
    println("median TV of the queries from the law: importance, tempering, noise levels | effective draws of one run (importance, tempering, noise levels) | evaluations per effective draw")
    for L in laws, task in (:clamp, :product, :soft)
        rs = [r for r in rows if r.law == L.name && r.task == task]
        med(f) = median(map(f, rs))
        over(runs, p) = mean(x -> tv(x, p), runs)
        K = eachindex(first(rs).base)
        # independent draws would have the variance p(1 - p)/n in each share
        spread_(runs) = (s = reduce(hcat, runs); (m = vec(mean(s; dims = 2)); (sum(m .* (1 .- m)), sum(var(s; dims = 2)))))
        effective(f) = (v = map(spread_ ∘ f, rs); sum(first, v) / sum(last, v))
        ne = [effective(r -> r.again); effective(r -> r.tempering); [first(rs).free[i] ? float(SMOKE ? 20 : 1000) : effective(r -> r.base[i]) for i in K]]
        calls = [mean(r -> r.calls[1], rs); mean(r -> r.calls[2], rs); [first(rs).calls[3][i] for i in K]]
        show3(v, f) = join([Printf.format(Printf.Format(f), x) for x in v], " ")
        @printf("%s, %s: %s | %s | %s\n", L.name, task, show3([med(r -> tv(r.importance, r.p)); med(r -> over(r.tempering, r.p)); [med(r -> over(r.base[i], r.p)) for i in K]], "%.3f"),
                show3(ne, "%.0f"), show3(calls ./ ne, "%.1f"))
    end
    println("AUROC of the log density of x for the range of the law, per network, by quadrature and by importance sampling: ", join([@sprintf("%.3f %.3f", r.auc...) for r in res], ", "))
end
@isdefined(SAMPLING_SETUP_ONLY) || sampling_report()       # `clean_dimensions.jl` includes the samplers
