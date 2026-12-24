# F21: a line intersected with a transverse line, then with a tangent parabola. How large does the
# error of the answer x get when each factor is right to a vertical tolerance δ?
#
# The factors are y = 0 and y = x^k on [-1, 1]²; k = 1 is the transverse line, k = 2 the parabola,
# k = 3, 4 a higher contact.
#
# 1. Representation, accepted sets. Both factors are widened to |y - f(x)| <= δ. The largest accepted x
#    is bracketed by a best-first search over boxes with interval bounds, which does not know the
#    formula (2δ)^(1/k); slopes of log error against log δ. With the line moved to y = -c, below the
#    parabola, there is no answer: when is one accepted all the same?
# 2. Representation, exact zero sets. Each factor gets a random smooth error of size at most δ and the
#    two curves are intersected exactly. How often is the answer lost, and how far are the others?
# 3. Retrieval. y = c and y = x², whose roots ±√c merge as c → 0, against y = c and y = x. The smallest
#    singular value of the Jacobian, and what Newton's method and the library's `Broyden` return from
#    random starts at one residual tolerance. A Newton-Kantorovich test says which answers are certified.
# A statement that the note calls proved is asserted here.
#   julia --project=bench bench/tangent_intersection.jl     (LENTICULUM_SMOKE=true: fewer cases)
using ImplicitSolvers: Broyden, Tolerance, solve_root
using LinearAlgebra: det, norm, svdvals
using Printf: @printf, @sprintf
using Random: Xoshiro
using Statistics: mean, median

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

"Least-squares slope of log(e) against log(δ)."
function slope(δs, es)
    u, v = log.(δs), log.(es)
    return sum((u .- mean(u)) .* (v .- mean(v))) / sum(abs2, u .- mean(u))
end

# ── 1. accepted sets ─────────────────────────────────────────────────────────────────────────────
"Bounds of x^k on [a, b]."
function power_range(a, b, k)
    lo, hi = minmax(a^k, b^k)
    return iseven(k) && a <= 0 <= b ? (zero(lo), hi) : (lo, hi)
end

"""
Bracket the largest x in [-1, 1] for which some y has |y - c| <= δ and |y - x^k| <= δ. Returns
`(inner, outer)`, or `nothing` if every box is excluded. The box with the largest right end is split
first, so the first small box that is not excluded gives the outer bound; `inner` is an accepted point.
"""
function largest_accepted(k, δ; c = 0.0, rtol = 1e-4)
    boxes = [(-1.0, 1.0, -1.0, 1.0)]
    inner = -Inf
    while !isempty(boxes)
        i = argmax(map(b -> b[2], boxes))
        a, b, l, h = boxes[i]
        boxes[i] = boxes[end]; pop!(boxes)
        (l - c > δ || h - c < -δ) && continue
        lo, hi = power_range(a, b, k)
        (l - hi > δ || h - lo < -δ) && continue
        # the best accepted x among the corners and the centre of the box
        for x in (a, (a + b) / 2, b), y in (l, (l + h) / 2, h)
            abs(y - c) <= δ && abs(y - x^k) <= δ && (inner = max(inner, x))
        end
        inner > 0 && b - inner <= rtol * inner && return (inner, b)
        if hi - lo >= h - l                                   # the coordinate that blurs the constraint more
            m = (a + b) / 2; push!(boxes, (a, m, l, h), (m, b, l, h))
        else
            m = (l + h) / 2; push!(boxes, (a, b, l, m), (a, b, m, h))
        end
    end
    return nothing
end

function accepted_sets()
    δs = [2.0^-j for j in (SMOKE ? (4:2:8) : (4:20))]
    println("1. largest accepted |x| (upper end of the bracket), both factors within δ")
    @printf("   %-10s %s\n", "δ", join((@sprintf("k = %d     ", k) for k in 1:4)))
    outer = zeros(length(δs), 4)
    for (i, δ) in pairs(δs), k in 1:4
        lo, hi = largest_accepted(k, δ)
        @assert lo <= (2δ)^(1 / k) * (1 + 1e-12) && (2δ)^(1 / k) <= hi * (1 + 1e-12)
        outer[i, k] = hi
    end
    for i in unique(round.(Int, range(1, length(δs), 5)))
        @printf("   2^-%-7d %s\n", -log2(δs[i]), join((@sprintf("%-10.3e", e) * " " for e in outer[i, :])))
    end
    slopes = [slope(δs, outer[:, k]) for k in 1:4]
    println("   slopes ", join((@sprintf("%.4f", s) for s in slopes), ", "))
    @assert all(abs(slopes[k] - 1 / k) < 1e-3 for k in 1:4)
    # the line below the parabola: no answer, but one is accepted while c <= 2δ
    for δ in δs, (factor, accepted) in ((1.9, true), (2.1, false))
        @assert (largest_accepted(2, δ; c = -factor * δ) !== nothing) == accepted
    end
    println("   line at y = -c below the parabola: accepted at c = 1.9δ, refused at c = 2.1δ, for every δ")
end

# ── 2. exact zero sets of factors with an error ──────────────────────────────────────────────────
"A random smooth function with |e| <= δ on the line: cosines whose weights add to δ."
function random_error(rng, δ)
    w = rand(rng, 4); w ./= sum(w)
    ω, φ = 6 .* rand(rng, 4), 2π .* rand(rng, 4)
    return x -> δ * sum(w[j] * cos(ω[j] * x + φ[j]) for j in 1:4)
end

"""
Roots of x^k = e(x) with |e| <= 2δ, found as sign changes. They all lie in |x| <= (2δ)^(1/k), so the
grid is scaled to that interval. A pair of roots closer than one grid cell is missed.
"""
function zero_set(k, e, δ, n)
    s = (2δ)^(1 / k)
    grid = range(-1.0, 1.0, n) .* s .* (1 + 1e-9)
    g = [x^k - e(x) for x in grid]
    return [(grid[i] + grid[i + 1]) / 2 for i in 1:n-1 if (g[i] < 0) != (g[i + 1] < 0)]
end

function zero_sets(rng)
    trials, n = SMOKE ? (50, 200) : (4000, 1000)
    println("2. factors with random errors of size <= δ, curves intersected exactly, ", trials, " pairs each")
    println("   k  δ        lost     one     two    more   median |x|   largest |x| / (2δ)^(1/k)")
    for k in 1:4, δ in (SMOKE ? (1e-2,) : (1e-2, 1e-4, 1e-6))
        count = zeros(Int, 4)
        far = Float64[]
        for _ in 1:trials
            e1, e2 = random_error(rng, δ), random_error(rng, δ)
            e = x -> e1(x) - e2(x)
            roots = zero_set(k, e, δ, n)
            count[min(length(roots), 3) + 1] += 1
            isempty(roots) || push!(far, maximum(abs, roots))
            isodd(k) && @assert !isempty(roots)               # the sign change of x^k survives
            iseven(k) && e(0.0) > 0 && @assert length(roots) >= 2
            # the true answer (0, 0) is accepted by both factors whatever became of the zero set
            @assert abs(e1(0.0)) <= δ && abs(e2(0.0)) <= δ
        end
        p = 100 .* count ./ trials
        @printf("   %d  %.0e  %5.1f%%  %5.1f%%  %5.1f%%  %5.1f%%   %.2e     %.3f\n", k, δ, p..., median(far), maximum(far) / (2δ)^(1 / k))
    end
end

# ── 3. retrieval near the merger ─────────────────────────────────────────────────────────────────
residual(u, c, k) = [u[2] - c, u[2] - u[1]^k]
jacobian(u, k) = [0.0 1.0; -k*u[1]^(k-1) 1.0]

"Newton's method, stopped at |F| <= tol. Returns (u, converged, iterations)."
function newton(u, c, k, tol; maxiters = 100)
    for i in 0:maxiters
        r = residual(u, c, k)
        norm(r) <= tol && return u, true, i
        J = jacobian(u, k)
        (i == maxiters || det(J) == 0) && return u, false, i
        u = u - J \ r
    end
end

"""
Newton-Kantorovich at u: with β = |J⁻¹|, η = |J⁻¹F| and K a Lipschitz constant of J (2 for the
parabola, 0 for the line), h = βKη <= 1/2 proves a root within 2η / (1 + √(1 - 2h)). Rounding is not
accounted for. Returns that radius, or `Inf`.
"""
function certified_radius(u, c, k)
    J = jacobian(u, k)
    s = svdvals(J)[2]
    s == 0 && return Inf
    η = norm(J \ residual(u, c, k))
    h = (k == 1 ? 0.0 : 2.0) * η / s
    return h <= 1 / 2 ? 2η / (1 + sqrt(1 - 2h)) : Inf
end

function retrieval(rng)
    starts = SMOKE ? 50 : 2000
    tol = 1e-9                                                # `Tolerance()`'s own atol
    println("3. y = c and y = x^k from ", starts, " random starts in [-1, 1]², stopped at |F| <= ", tol)
    println("   k  c        σ_min     solver   found   ± in 8      iterations   median error  largest error  certified")
    σs, cs = Float64[], Float64[]
    for k in 1:2, c in (SMOKE ? (2.0^-4, 0.0) : (2.0^-2, 2.0^-6, 2.0^-10, 2.0^-16, 2.0^-22, 2.0^-28, 0.0))
        roots = k == 1 ? [c] : c == 0 ? [0.0] : [-sqrt(c), sqrt(c)]
        σ = svdvals(jacobian([roots[end], c], k))[2]
        k == 2 && 0 < c < 0.01 && (push!(σs, σ); push!(cs, c))
        us = [2 .* rand(rng, 2) .- 1 for _ in 1:starts]
        for solver in ("Newton", "Broyden")
            out = map(us) do u0
                if solver == "Newton"
                    newton(u0, c, k, tol)
                else
                    u, report = solve_root(u -> residual(u, c, k), u0, Broyden(); tol = Tolerance(atol = tol, rtol = 0.0), maxiters = 100)
                    copy(u), report.converged, report.iterations
                end
            end
            good = [u for (u, ok, _) in out if ok]
            errors = [minimum(abs.(u[1] .- roots)) for u in good]
            # x² - c is F₁ - F₂, so |x² - c| <= √2 tol and the error is at most min(√(√2 tol), √2 tol/√c)
            bound = k == 1 ? sqrt(2) * tol : min(sqrt(sqrt(2) * tol), c == 0 ? Inf : sqrt(2) * tol / sqrt(c))
            @assert all(<=(bound * (1 + 1e-6) + 1e-15), errors)
            radius = [certified_radius(u, c, k) for u in good]
            @assert all(errors[i] <= radius[i] * (1 + 1e-6) + 1e-15 for i in eachindex(good))
            # do 8 starts return answers of both signs? For c > 0 these are both roots, for c = 0 one root twice
            both = "-"
            if k == 2
                groups = [out[i:i+7] for i in 1:8:starts-7]
                hit(g, s) = any(o -> o[2] && sign(o[1][1]) == s, g)
                both = @sprintf("%.0f%%", 100 * mean(hit(g, 1) && hit(g, -1) for g in groups))
            end
            @printf("   %d  %.1e  %.1e   %-8s %5.1f%%  %-9s   %-10.0f   %.1e       %.1e        %.1f%%\n", k, c, σ, solver,
                100 * length(good) / starts, both, median(i for (_, ok, i) in out if ok), median(errors), maximum(errors),
                100 * count(isfinite, radius) / length(good))
        end
    end
    length(cs) > 1 && @printf("   slope of log σ_min against log c for the parabola, c < 0.01: %.4f\n", slope(cs, σs))
end

function main()
    rng = Xoshiro(21)
    accepted_sets()
    zero_sets(rng)
    retrieval(rng)
    return nothing
end

main()
