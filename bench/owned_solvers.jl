# G15: which solver finds the equilibrium of a small owned game, and what does a small residual say?
#
# Costs are minimised by their owners on the box [-1, 1]ⁿ, simultaneously unless said otherwise. g stacks
# the owners' own gradients. Methods, with the same number of evaluations of g:
#   descent       x ← x - η g(x), without projection
#   projected     x ← Π(x - η g(x))
#   extragradient y = Π(x - η g(x)), x ← Π(x - η g(y)), two evaluations a step
# Reported at the last iterate: the distance to the equilibrium, the projected residual ‖x - Π(x - g(x))‖
# (its step fixed at 1), and the exact largest regret of one owner over the box.
#
# 1. The saddle J1 = xy = -J2, and with μx²/2, μy²/2 added.
# 2. The triangle of G12 without a weighted potential, made strongly monotone.
# 3. A stationary maximum. 4. The leader and follower, by backward induction.
#   julia bench/owned_solvers.jl           (standard library only; LENTICULUM_SMOKE=true: fewer evaluations)
using LinearAlgebra: I, Symmetric, eigmin, norm, opnorm
using Printf: @printf, @sprintf

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const BUDGET = SMOKE ? 200 : 2000
Π(x) = clamp.(x, -1, 1)

"Quadratic game: owner i has the cost x_i²M_ii/2 + Σ_{j≠i} M_ij x_i x_j, so g(x) = Mx; the equilibrium is 0."
cost(M, x, i) = M[i, i] * x[i]^2 / 2 + sum((M[i, j] * x[i] * x[j] for j in eachindex(x) if j != i); init = 0.0)
"The exact largest reduction one owner can get alone: a quadratic on [-1, 1], at an end or at its vertex."
function regret(M, x)
    best(i) = begin
        b = sum((M[i, j] * x[j] for j in eachindex(x) if j != i); init = 0.0)
        candidates = M[i, i] > 0 ? (-1.0, 1.0, clamp(-b / M[i, i], -1, 1)) : (-1.0, 1.0)
        minimum(M[i, i] * c^2 / 2 + b * c for c in candidates)
    end
    return maximum(cost(M, x, i) - best(i) for i in eachindex(x))
end
residual(M, x) = norm(x - Π(x - M * x))

steps = (
    descent = (M, x, η) -> x - η * (M * x),
    projected = (M, x, η) -> Π(x - η * (M * x)),
    extragradient = (M, x, η) -> Π(x - η * (M * Π(x - η * (M * x)))),
)

function sweep(name, M, x0, ηs)
    μ, L = eigmin(Symmetric((M + M') / 2)), opnorm(M)
    @printf("%s: μ = %.3f, L = %.3f, the projected step is certified for η < %.3f, 1/L = %.3f\n", name, μ, L, max(2μ / L^2, 0), 1 / L)
    @printf("  %-14s %6s %10s %10s %10s\n", "method", "η", "distance", "residual", "regret")
    result = Dict{Tuple{Symbol,Float64},Float64}()
    for (method, step) in pairs(steps), η in ηs
        x = copy(x0)
        for _ in 1:(method == :extragradient ? BUDGET ÷ 2 : BUDGET)
            y = step(M, x, η)
            if method == :projected && 0 < η < 2μ / L^2      # the contraction factor of the note
                @assert norm(y) <= sqrt(1 - 2η * μ + η^2 * L^2) * norm(x) + 1e-15
            end
            x = y
            norm(x) > 1e100 && break
        end
        result[method, η] = norm(x)
        inside = all(<=(1), abs.(x))
        @printf("  %-14s %6.2f %10.2e %10s %10s\n", method, η, norm(x),
            inside ? @sprintf("%.2e", residual(M, x)) : "outside", inside ? @sprintf("%.2e", regret(M, x)) : "outside")
    end
    return result
end

function main()
    ηs = (0.01, 0.1, 0.5, 0.9)
    x0 = [0.5, 0.25]
    saddle = [0.0 1.0; -1.0 0.0]
    # one step inside the box, against the closed forms of the note
    for η in ηs
        @assert norm(steps.descent(saddle, x0, η))^2 ≈ (1 + η^2) * norm(x0)^2
        @assert norm(steps.extragradient(saddle, x0, η))^2 ≈ (1 - η^2 + η^4) * norm(x0)^2
    end
    r = sweep("bilinear saddle", saddle, x0, ηs)
    @assert all(r[:projected, η] > norm(x0) && r[:extragradient, η] < norm(x0) for η in ηs)
    r = sweep("saddle with μ = 0.1", saddle + 0.1I, x0, ηs)
    @assert r[:projected, 0.1] < norm(x0)

    # ratios 2, 3, 1/5 of G12: a12/a21 = 2, a23/a32 = 3, a31/a13 = 1/5
    loop = [0.0 2 5; 1 0 3; 1 1 0] / 10 + I
    @assert loop[1, 2] / loop[2, 1] * loop[2, 3] / loop[3, 2] * loop[3, 1] / loop[1, 3] ≈ 6 / 5
    r = sweep("G12's loop, no weighted potential", loop, [0.5, 0.25, -1.0], ηs)
    @assert r[:projected, 0.5] < 1e-8

    # one owner, J = -x²: M = -2
    hill = fill(-2.0, 1, 1)
    println("J = -x² at 0: residual ", residual(hill, [0.0]), ", regret ", regret(hill, [0.0]), "; at 1: residual ",
        residual(hill, [1.0]), ", regret ", regret(hill, [1.0]))
    @assert residual(hill, [0.0]) == 0 && regret(hill, [0.0]) == 1

    # J1 = (x - 1)² + y², J2 = (y - x)²; exact, on a grid that holds both solutions
    grid = -1//1:1//20:1//1
    J1(x, y) = (x - 1)^2 + y^2
    J2(x, y) = (y - x)^2
    follow(x) = argmin(y -> J2(x, y), grid)
    lead = argmin(x -> J1(x, follow(x)), grid)
    leader = (lead, follow(lead))
    alone(x, y) = (J1(x, y) - minimum(J1(c, y) for c in grid), J2(x, y) - minimum(J2(x, c) for c in grid))
    nash = [(x, y) for x in grid for y in grid if alone(x, y) == (0, 0)]
    println("leader and follower: backward induction ", leader, ", simultaneous equilibria ", nash)
    println("  cost of the leader ", J1(leader...), " and ", J1(only(nash)...),
        "; regrets of the leader's solution in the simultaneous game ", alone(leader...))
    @assert leader == (1//2, 1//2) && nash == [(1//1, 1//1)]
    return nothing
end

main()
