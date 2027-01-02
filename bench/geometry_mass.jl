# V130, vault/Relation Learners/Geometry and Mass of a Relation.md: the steps that are argued by hand there, by quadrature.
#
# The scaled mass σ^-m ∫ exp(-|r|²/2σ²) f of a region tends, for a regular relation, to (2π)^(m/2) ∫ f / J over the
# volume of the relation in it, with J = √det(Dr Drᵀ). Compared here are shares of four sectors, by total variation (TV):
#   ellipse           x² + y²/4 = 1, one equation, plain, with a factor φ in the residual, with J in the density, and in
#                     other coordinates with and without the determinant
#   curve in space    two equations in three unknowns, plain and with a factor φ, which divides the density by φ²
# and for the crossing x y = 0 in a square the growth of the plain mass, and the corrected mass with a density along it.
# The last table has the shift of the ridge, -σ² (∂U/∂n) / J², for one equation.
#   julia bench/geometry_mass.jl     (standard library only, some seconds; LENTICULUM_SMOKE=true: smaller)
using LinearAlgebra: cross, norm
using Printf: @printf

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const σs = SMOKE ? (0.16, 0.08) : (0.08, 0.04, 0.02)
const σs3 = SMOKE ? (0.16,) : (0.12, 0.06)

tv(a, b) = sum(abs, a ./ sum(a) .- b ./ sum(b)) / 2
sector(x, y) = x > 0 ? (y > 0 ? 1 : 4) : (y > 0 ? 2 : 3)

# ---- a curve in the plane
tilt(x, y) = exp(0.5x - 0.3y)                   # the density exp(-U), not constant along the curve
φ(x, y) = exp(tanh(x + y))
ellipse(x, y) = x^2 + y^2 / 4 - 1
J(x, y) = hypot(2x, y / 2)
# mass of the four sectors, scaled; `sec` says which sector a point belongs to
function sectors(r, f, σ; L = 2.6, sec = sector)
    h = σ / 10
    out = zeros(4)
    g = (-L + h / 2):h:L
    for y in g, x in g
        v = r(x, y) / σ
        abs(v) < 9 && (out[sec(x, y)] += exp(-v^2 / 2) * f(x, y))
    end
    return out .* (h^2 / σ)
end
# ∫ w over the length of the ellipse, by sector
function along(w; n = 200_000)
    out = zeros(4)
    for i in 1:n
        t = 2π * (i - 0.5) / n
        x, y = cos(t), 2sin(t)
        out[sector(x, y)] += w(x, y) * hypot(sin(t), 2cos(t)) * 2π / n
    end
    return out .* sqrt(2π)
end
# other coordinates: x = ψ(a), y = ψ(b), ψ increasing, so the sectors are kept
ψ(a) = a + 0.3a^2 * exp(-a^2)
dψ(a) = 1 + 0.6(a - a^3) * exp(-a^2)

println("Shares of four sectors of the ellipse against their limit, TV; and total mass / limit")
@printf("%-46s %s\n", "", join([rpad("σ = $σ", 20) for σ in σs]))
arc = along((x, y) -> 1.0)
plain = along((x, y) -> tilt(x, y) / J(x, y))
warped = along((x, y) -> tilt(x, y) / (φ(x, y) * J(x, y)))
corrected = along(tilt)
for (name, r, f, limit) in (
    ("plain, limit f/J", ellipse, tilt, plain),
    ("residual φ r, limit f/(φ J)", (x, y) -> φ(x, y) * ellipse(x, y), tilt, warped),
    ("residual φ r, against the limit without φ", (x, y) -> φ(x, y) * ellipse(x, y), tilt, plain),
    ("density f J, limit f", ellipse, (x, y) -> tilt(x, y) * J(x, y), corrected),
    ("plain, against f along the length", ellipse, tilt, corrected),
    ("coordinates ψ, density f |det ψ'|", (a, b) -> ellipse(ψ(a), ψ(b)), (a, b) -> tilt(ψ(a), ψ(b)) * dψ(a) * dψ(b), plain),
    ("coordinates ψ, density f alone", (a, b) -> ellipse(ψ(a), ψ(b)), (a, b) -> tilt(ψ(a), ψ(b)), plain),
)
    @printf("%-46s", name)
    for σ in σs
        m = sectors(r, f, σ)
        @printf(" %.6f  %.5f   ", tv(m, limit), sum(m) / sum(limit))
    end
    println()
end

# ---- a curve in space: |p|² = 1 and z = x y / 2, two equations
r3(x, y, z) = (x^2 + y^2 + z^2 - 1, z - x * y / 2)
φ3(x, y) = exp(0.5tanh(x + 2y))
function J3(x, y, z)
    a, b = [2x, 2y, 2z], [-y / 2, -x / 2, 1.0]
    return norm(cross(a, b))                    # √det(Dr Drᵀ) for two equations in three unknowns
end
function point(t)
    lo, hi = 0.0, 1.0
    for _ in 1:60
        ρ = (lo + hi) / 2
        ρ^2 + (ρ^2 * sin(2t) / 4)^2 < 1 ? (lo = ρ) : (hi = ρ)
    end
    return [lo * cos(t), lo * sin(t), lo^2 * sin(2t) / 4]
end
function along3(w; n = 20_000)
    out = zeros(4)
    for i in 1:n
        t = 2π * (i - 0.5) / n
        p = point(t)
        out[sector(p[1], p[2])] += w(p...) * norm(point(t + 1e-4) - point(t - 1e-4)) / 2e-4 * 2π / n
    end
    return out .* 2π
end
function sectors3(k, σ)                         # the residual φ3^k r3
    h = σ / 5
    out = zeros(4)
    g = (-1.5 + h / 2):h:1.5
    for z in (-0.9 + h / 2):h:0.9, y in g, x in g
        u, v = r3(x, y, z)
        s = φ3(x, y)^k / σ
        q = (s * u)^2 + (s * v)^2
        q < 80 && (out[sector(x, y)] += exp(-q / 2))
    end
    return out .* (h^3 / σ^2)
end
println("\nThe curve in space, m = 2 equations: TV; and total mass / limit")
@printf("%-46s %s\n", "", join([rpad("σ = $σ", 20) for σ in σs3]))
for (name, k, e) in (("plain, limit 1/J", 0, 0), ("residual φ r, limit 1/(φ² J)", 1, 2), ("residual φ r, against 1/(φ J)", 1, 1))
    @printf("%-46s", name)
    limit = along3((x, y, z) -> 1 / (φ3(x, y)^e * J3(x, y, z)))
    for σ in σs3
        m = sectors3(k, σ)
        @printf(" %.6f  %.5f   ", tv(m, limit), sum(m) / sum(limit))
    end
    println()
end

# ---- the crossing x y = 0 in [-1, 1]²
# plain: 4 ∫₀^{1/σ} (1/s) ∫₀^s exp(-t²/2) dt ds, in the coordinate log s
function crossing(σ; n = 200_000)
    s = inner = 1e-6
    q = log(1 / (σ * s)) / n
    e, total = exp(q), 0.0
    for _ in 1:n
        next = s * e
        mid = (s + next) / 2
        half = inner + (mid - s) * exp(-((s + mid) / 2)^2 / 2)
        total += half * q
        inner += (next - s) * exp(-mid^2 / 2)
        s = next
    end
    return 4total
end
println("\nThe crossing x y = 0 in the square, plain: growth of the mass per factor 10 of σ, / (2 √(2π) log 10)")
for σ in (SMOKE ? (1e-1, 1e-2) : (1e-1, 1e-2, 1e-3, 1e-4))
    @printf("  σ = %.0e: mass %.4f, growth to σ/10: %.5f\n", σ, crossing(σ), (crossing(σ / 10) - crossing(σ)) / (2sqrt(2π) * log(10)))
end
println("The same with the density f √(x² + y²), f = exp(x + y/2), by half-line; limit ∫ f over its length")
lines = [exp(1) - 1, 2(exp(0.5) - 1), 1 - exp(-1), 2(1 - exp(-0.5))]
halfline(x, y) = abs(x) > abs(y) ? (x > 0 ? 1 : 3) : (y > 0 ? 2 : 4)
for σ in σs
    m = sectors((x, y) -> x * y, (x, y) -> exp(x + y / 2) * hypot(x, y), σ; L = 1.0, sec = halfline)
    @printf("  σ = %.2f: TV %.5f, mass / limit %.5f\n", σ, tv(m, lines), sum(m) / (sqrt(2π) * sum(lines)))
end

# ---- the ridge: along the normal of the ellipse at a point, the minimum of |r|²/2σ² + U
println("\nThe ridge at a point of the ellipse: shift along the normal / (-σ² ∂U/∂n / J²)")
for t in (0.4, 2.0), σ in σs
    x, y = cos(t), 2sin(t)
    n = [2x, y / 2] ./ J(x, y)
    E(s) = ellipse(x + s * n[1], y + s * n[2])^2 / (2σ^2) - log(tilt(x + s * n[1], y + s * n[2]))
    lo, hi = -0.2, 0.2                          # golden section
    g = (sqrt(5) - 1) / 2
    for _ in 1:80
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        E(a) < E(b) ? (hi = b) : (lo = a)
    end
    slope = -0.5n[1] + 0.3n[2]
    @printf("  t = %.1f, σ = %.2f: %.4f\n", t, σ, (lo + hi) / 2 / (-σ^2 * slope / J(x, y)^2))
end
