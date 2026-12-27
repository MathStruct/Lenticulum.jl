# F11 (a), RQ-009 X1: does "draw noise, solve the relation" sample the relation's Boltzmann law? No learning.
#
# A relation is a residual r_k(x) with outcomes k of weight w_k and noise σ. A query clamps one coordinate at c and asks
# for the other one, u. The Boltzmann law is
#     p(u | c) ∝ Σ_k w_k N(r_k(c, u); 0, σ²),
# proper here without a reference density, since all relations are bounded. Its shares of the branches come from
# quadrature. Compared with them, by total variation (TV):
#   solve       draw k ~ w and v ~ N(0, σ²), find all roots u of r_k(c, u) = v, and take one at random
#   reweighted  the same with the weight R / |∂r/∂u|, R the number of roots
#   descent     gradient flow on the energy, from Gaussian starts of width 1.5
#   equal       the stable answers with equal weights
#   Laplace     the stable answers with their Laplace masses
#   julia -t 4 bench/solve_sampler.jl     (standard library only; LENTICULUM_SMOKE=true: smaller)
using Printf: @printf, @sprintf
using Random: Xoshiro

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const DRAWS = SMOKE ? 500 : 40_000
const GRID = range(-4, 4; length = SMOKE ? 2_001 : 8_001)
const σs = SMOKE ? (0.05,) : (0.02, 0.05, 0.1, 0.2)

# A case: r(x, y, k), the outcomes' weights, and the clamps (axis that is clamped, value).
struct Case{F}
    name::String
    r::F
    w::Vector{Float64}
    clamps::Vector{Tuple{Symbol,Float64}}
    limit::Function          # (axis, c, roots) -> the shares for σ → 0 by the formulas of RQ-009, or nothing
end
function dcurve(x, y)        # the unit semicircle above, the semi-ellipse of height 2 below
    h = y < 0 ? 2.0 : 1.0
    return (x^2 + (y / h)^2 - 1, hypot(2x, 2y / h^2))
end
share(a) = a ./ sum(a)
const CASES = [
    Case("cubic", (x, y, k) -> y^3 - y, [1.0], [(:x, 0.0)], (axis, c, u) -> [1 / 4, 1 / 2, 1 / 4]),
    Case("warped circle", (x, y, k) -> exp(tanh(y)) * (x^2 + y^2 - 1), [1.0],
         [(:x, 0.0), (:x, 0.6), (:x, 0.95), (:y, 0.0), (:y, 0.6)],
         (axis, c, u) -> axis === :y ? [0.5, 0.5] : share(exp.(-tanh.(u)))),
    # divided by its gradient the residual is a distance, so the law is uniform in arc length
    Case("D-curve", (x, y, k) -> (q = dcurve(x, y); q[1] / q[2]), [1.0], [(:x, 0.0), (:x, 0.8), (:x, 0.95), (:y, 0.5), (:y, -1.0)],
         (axis, c, u) -> axis === :y ? [0.5, 0.5] : share([sqrt(1 + 3c^2), 1.0])),
    Case("D-curve, plain r", (x, y, k) -> dcurve(x, y)[1], [1.0], [(:x, 0.0), (:x, 0.8), (:x, 0.95), (:y, 0.5), (:y, -1.0)],
         (axis, c, u) -> axis === :y ? [0.5, 0.5] : [2 / 3, 1 / 3]),
    # outcome weights per arc length: 0.9/2π against 0.1/4π
    Case("rings 90/10", (x, y, k) -> hypot(x, y) - k, [18 / 19, 1 / 19], [(:x, 0.0), (:x, 0.9)],
         (axis, c, u) -> share([2 / sqrt(4 - c^2), 18 / sqrt(1 - c^2), 18 / sqrt(1 - c^2), 2 / sqrt(4 - c^2)])),
]

at(case, axis, c, u, k) = axis === :x ? case.r(c, u, k) : case.r(u, c, k)
slope(r, u) = (h = 1e-5; (r(u + h) - r(u - h)) / 2h)
function bisect(f, a, b)
    fa = f(a)
    for _ in 1:50
        m = (a + b) / 2
        fm = f(m)
        (fm > 0) == (fa > 0) ? (a = m) : (b = m)
    end
    return (a + b) / 2
end
"The point of [a, b] where f, with one minimum there, is smallest."
function lowest(f, a, b)
    for _ in 1:60
        c, d = a + (b - a) / 3, b - (b - a) / 3
        f(c) < f(d) ? (b = d) : (a = c)
    end
    return (a + b) / 2
end
"""
All u on the grid's interval where r(u) = v; `R` holds r on the grid. A sign change between two neighbours gives a root, unless r jumps through infinity. Where the
grid touches v without a sign change, two roots may lie between the points: there the extremum is searched, and it is crossed or not.
Not found: roots closer together than the search resolves, two roots in the first or last interval, a third root in an interval, and u = 4. A root where r only touches v is missed, or found twice on a grid point.
A sign change at a pole is dropped, since |r - v| is large there.
"""
function solve_all!(out, r, R, v)
    empty!(out)
    for i in 1:(length(GRID) - 1)
        a, b = R[i] - v, R[i + 1] - v
        isfinite(a) && isfinite(b) || continue
        if (a > 0) != (b > 0)
            u = bisect(u -> r(u) - v, GRID[i], GRID[i + 1])
            abs(r(u) - v) <= max(abs(a), abs(b)) && push!(out, u)     # at a pole r is larger next to u than on the grid
        elseif i > 1
            before = R[i - 1] - v
            s = a > 0 ? 1.0 : -1.0
            # a is the closest of three to v, all on one side
            (s * before > s * a && s * b >= s * a && isfinite(before)) || continue
            m = lowest(u -> s * (r(u) - v), GRID[i - 1], GRID[i + 1])
            s * (r(m) - v) < 0 && push!(out, bisect(u -> r(u) - v, GRID[i - 1], m), bisect(u -> r(u) - v, m, GRID[i + 1]))
        end
    end
    return out
end

"Shares of the branches: the branch of u is the zero next to it, with borders where the law without noise is smallest."
function borders(zeros_, E)
    return map(1:(length(zeros_) - 1)) do j
        inside = findall(u -> zeros_[j] < u < zeros_[j + 1], GRID)
        GRID[inside[argmax(E[inside])]]
    end
end
branch(cuts, u) = 1 + count(<(u), cuts)

function query(case, axis, c, σ, rng)
    K = length(case.w)
    r = [u -> at(case, axis, c, u, k) for k in 1:K]
    R = [r[k].(GRID) for k in 1:K]
    density(u, k) = (e = r[k](u); isfinite(e) ? case.w[k] * exp(-(e / σ)^2 / 2) : 0.0)
    total(u) = sum(k -> density(u, k), 1:K)
    buf = Float64[]
    found = [(u, k) for k in 1:K for u in copy(solve_all!(buf, r[k], R[k], 0.0))]
    sort!(found)
    zs = first.(found)
    n = length(zs)
    residual = [minimum(k -> (e = abs(R[k][i]); isfinite(e) ? e : 1e6), 1:K) for i in eachindex(GRID)]
    cuts = borders(zs, residual)
    tally(us, ws) = (s = zeros(n); foreach((u, w) -> s[branch(cuts, u)] += w, us, ws); share(s))
    exact = tally(GRID, total.(GRID))

    us, plain, weights, none = Float64[], Float64[], Float64[], 0
    for _ in 1:DRAWS
        k = 1 + (rand(rng) > case.w[1])
        roots = solve_all!(buf, r[k], R[k], σ * randn(rng))
        isempty(roots) && (none += 1; continue)
        u = rand(rng, roots)
        push!(us, u); push!(plain, 1.0)
        push!(weights, length(roots) / abs(slope(r[k], u)))
    end
    # gradient flow: every start runs down to the local minimum of -log of the law; on the grid that is a walk downhill
    U = [-log(max(total(u), 0.0)) for u in GRID]
    # far from the zeros the law underflows; there the energy is the residual's square
    U = [isfinite(U[i]) ? U[i] : minimum(k -> (R[k][i] / σ)^2 / 2 - log(case.w[k]), 1:K) for i in eachindex(U)]
    function descend(i)
        while true
            j = i
            i > 1 && U[i - 1] < U[j] && (j = i - 1)
            i < length(U) && U[i + 1] < U[j] && (j = i + 1)
            j == i && return i
            i = j
        end
    end
    ends = map(1:(DRAWS ÷ 10)) do _
        i = clamp(round(Int, (1.5 * randn(rng) - first(GRID)) / step(GRID)) + 1, 1, length(GRID))
        GRID[descend(i)]
    end
    # the largest distance between the distribution functions, on the whole line
    cdf = cumsum(total.(GRID)); cdf ./= cdf[end]
    function ks(us, ws)
        h = zeros(length(GRID))
        foreach((u, w) -> h[clamp(ceil(Int, (u - first(GRID)) / step(GRID)) + 1, 1, length(h))] += w, us, ws)
        return maximum(abs, cumsum(h) ./ sum(h) .- cdf)
    end
    tv(p) = sum(abs, p .- exact) / 2
    mass = [case.w[k] / abs(slope(r[k], u)) for (u, k) in found]
    return (; exact, limit = case.limit(axis, c, zs), solve = tv(tally(us, plain)), reweighted = tv(tally(us, weights)),
            descent = tv(tally(ends, ones(length(ends)))), equal = tv(fill(1 / n, n)), laplace = tv(share(mass)),
            ess = sum(weights)^2 / sum(abs2, weights) / DRAWS, none = none / DRAWS,
            ks_solve = ks(us, plain), ks = ks(us, weights))
end

# two roots in one interval of the grid, from the review of F11
let r = u -> u^3 - u, u = solve_all!(Float64[], r, r.(GRID), 0.38490007322987524)
    @assert length(u) == 3 && maximum(abs, r.(u) .- 0.38490007322987524) < 1e-12
    pole(u) = 1 / (u - 0.00025)
    @assert isempty(solve_all!(u, pole, pole.(GRID), 0.0))
end
jobs = [(case, axis, c, σ) for case in CASES for (axis, c) in case.clamps for σ in σs]
results = Vector{Any}(undef, length(jobs))
Threads.@threads :dynamic for i in eachindex(jobs)
    results[i] = query(jobs[i]..., Xoshiro(1100 + i))
end
println("shares by quadrature | their limit for σ → 0 | TV to quadrature: solve, reweighted, descent, equal, Laplace | largest difference of the distribution functions: solve, reweighted | effective part of the draws, part without a root")
for ((case, axis, c, σ), q) in zip(jobs, results)
    @printf("%-16s %s = %5.2f  σ = %.2f  %-27s | %-27s | %.3f %.3f %.3f %.3f %.3f | %.3f %.3f | %.2f %.2f\n", case.name, axis, c, σ,
            join([@sprintf("%.3f", p) for p in q.exact], " "), join([@sprintf("%.3f", p) for p in q.limit], " "),
            q.solve, q.reweighted, q.descent, q.equal, q.laplace, q.ks_solve, q.ks, q.ess, q.none)
end
@printf("reweighted: largest difference of the distribution functions %.3f, smallest effective part %.2f\n",
        maximum(q -> q.ks, results), minimum(q -> q.ess, results))
for name in (:solve, :reweighted, :descent, :equal, :laplace)
    v = [getfield(q, name) for q in results]
    @printf("%-11s largest TV %.3f; above 0.08 in %d, below 0.02 in %d of %d queries\n", name, maximum(v), count(>(0.08), v), count(<(0.02), v), length(v))
end
