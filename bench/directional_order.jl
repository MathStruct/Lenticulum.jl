# F25: two VP steps that each diffuse along one direction only. How much does their order matter?
#
# The step along the unit vector a for the integrated time u is x ↦ N(M_A x, I - M_A²), M_A = I - p A, A = aa',
# p = 1 - exp(-u / 2). Likewise B = bb' and q for the time v. θ is the angle between a and b.
#
# 1. Point input: the gaps of the conditional mean and covariance between the two orders, against closed forms,
#    for random directions, and for random subspaces in place of the directions.
# 2. The gaps over angle and step size. Parallel and orthogonal directions are the controls.
# 3. A stationary start N(0, I): both orders give N(0, I) again; only the joint law with the start differs.
#    A start N(0, κI) shows how far from stationary a start has to be.
# 4. Many small steps: the two orders and the symmetric splitting against diffusing along both at once.
#   julia bench/directional_order.jl     (standard library only; LENTICULUM_SMOKE=true: smaller)
using LinearAlgebra: I, Symmetric, eigvals, norm, opnorm, qr, svdvals, tr
using Printf: @printf
using Random: Xoshiro, randexp

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

shrink(u) = -expm1(-u / 2)                                     # p
"Mean map and covariance of a step along the range of the projector P."
step(P, u) = (M = I - shrink(u) * P; (M, I - M * M))
"First s, then t."
compose(s, t) = (t[1] * s[1], t[1] * s[2] * t[1]' + t[2])
commutator(A, B) = B * A - A * B

mean_gap(A, B, p, q) = p * q * commutator(A, B)
"Covariance of `B after A` minus that of `A after B`."
covariance_gap(A, B, p, q) = -p * q * ((q - p) * (A * B + B * A) + p * (2 - q) * A * B * A - q * (2 - p) * B * A * B)

"Wasserstein-2 distance of two Gaussians."
function wasserstein(m1, S1, m2, S2)
    root(S) = sqrt(Symmetric(S))
    r = root(S1)
    return sqrt(max(sum(abs2, m1 - m2) + tr(S1) + tr(S2) - 2tr(root(r * S2 * r)), 0))
end

# ── 1. closed forms ──────────────────────────────────────────────────────────────────────────────
projector(rng, n, k) = (Q = Matrix(qr(randn(rng, n, k)).Q)[:, 1:k]; Q * Q')

function closed_forms(rng)
    trials = SMOKE ? 50 : 5000
    worst = zeros(4)
    for i in 1:trials
        n = rand(rng, 2:6)
        lines = isodd(i)
        k = lines ? (1, 1) : (rand(rng, 1:n-1), rand(rng, 1:n-1))
        A, B = projector(rng, n, k[1]), projector(rng, n, k[2])
        u, v = randexp(rng), randexp(rng)
        ab, ba = compose(step(A, u), step(B, v)), compose(step(B, v), step(A, u))
        p, q = shrink(u), shrink(v)
        worst[1] = max(worst[1], norm(ab[1] - ba[1] - mean_gap(A, B, p, q)))
        worst[2] = max(worst[2], norm(ab[2] - ba[2] - covariance_gap(A, B, p, q)))
        # the size of the commutator: the largest |sin 2θ| / 2 over the principal angles
        cosines = min.(svdvals(A * B), 1)
        worst[3] = max(worst[3], abs(opnorm(commutator(A, B)) - maximum(c -> c * sqrt(1 - c^2), cosines)))
        # both orders have the same covariance spectrum
        worst[4] = max(worst[4], norm(eigvals(Symmetric(ab[2])) - eigvals(Symmetric(ba[2]))))
    end
    @assert all(<(1e-7), worst[[3]]) && all(<(1e-12), worst[[1, 2, 4]])
    @printf("1. %d random pairs, dimension 2 to 6, half of them subspaces: largest deviation of the closed forms\n", trials)
    @printf("   mean %.1e, covariance %.1e, size of the commutator %.1e; difference of the covariance spectra %.1e\n", worst...)
end

# ── 2. angle and step size ───────────────────────────────────────────────────────────────────────
line(θ) = (a = [cos(θ), sin(θ)]; a * a')

function angles_and_steps()
    println("2. start x with |x| = 1 in the plane of a and b, u = v; gaps between the two orders")
    println("   angle   u      mean gap    / (u² |sin 2θ| / 8)   covariance gap   / (u³ cos²θ |sin θ| √2 / 4)")
    A = line(0.0)
    for degrees in (0, 1, 15, 45, 75, 90), u in (SMOKE ? (0.1, 1.0) : (0.01, 0.1, 1.0, 4.0))
        θ = deg2rad(degrees)
        B = line(θ)
        ab, ba = compose(step(A, u), step(B, u)), compose(step(B, u), step(A, u))
        gaps = [norm((ab[1] - ba[1]) * [cos(φ), sin(φ)]) for φ in range(0, 2π; length = 13)]
        @assert maximum(gaps) - minimum(gaps) < 1e-14           # the same for every start in the plane
        cov = norm(ab[2] - ba[2])
        if degrees in (0, 90)
            @assert gaps[1] < 1e-15 && cov < 1e-15
            u == 1.0 && @printf("   %3d°    all    0 (below 1e-15)                    0 (below 1e-15)\n", degrees)
            continue
        end
        m0, c0 = u^2 * abs(sin(2θ)) / 8, u^3 * cos(θ)^2 * abs(sin(θ)) * sqrt(2) / 4
        @printf("   %3d°    %-5g  %.3e   %.3f                 %.3e        %.3f\n", degrees, u, gaps[1], gaps[1] / m0, cov, cov / c0)
        u <= 0.01 && @assert isapprox(gaps[1], m0; rtol = 0.02) && isapprox(cov, c0; rtol = 0.02)
    end
end

# ── 3. what a stationary start hides ─────────────────────────────────────────────────────────────
"Draws of the end after the steps along the unit vectors in `order`, each with its own time."
function simulate(rng, X, order)
    for (a, u) in order
        p = shrink(u)
        X = X .+ a * (-p .* (a' * X) .+ sqrt(1 - (1 - p)^2) .* randn(rng, 1, size(X, 2)))
    end
    return X
end

function stationary(rng)
    u, θ = 1.0, π / 4
    a, b = [1.0, 0.0], [cos(θ), sin(θ)]
    ab, ba = compose(step(a * a', u), step(b * b', u)), compose(step(b * b', u), step(a * a', u))
    println("3. angle 45°, u = v = 1")
    println("   start                 W₂ between the laws of the end   gap of the cross-covariance with the start")
    law(s, m, S) = (s[1] * m, s[1] * S * s[1]' + s[2])
    x = [2.0, 0.0]
    @printf("   the point (2, 0)      %.4f                          -\n", wasserstein(law(ab, x, zeros(2, 2))..., law(ba, x, zeros(2, 2))...))
    for κ in (0.0, 0.5, 0.9, 1.0, 1.1, 2.0, 4.0)
        S = κ * Matrix(1.0I, 2, 2)
        d = wasserstein(law(ab, zeros(2), S)..., law(ba, zeros(2), S)...)
        g = κ * opnorm(ab[1] - ba[1])
        @assert κ != 1 || d < 1e-7
        @printf("   N(0, %.1f I)           %.4f                          %.4f\n", κ, d, g)
    end
    # samples: at the point start the means differ as computed, at the stationary start nothing does but the joint law
    N = SMOKE ? 20_000 : 1_000_000
    for κ in (0.0, 1.0)
        X = κ == 0 ? repeat(x, 1, N) : randn(rng, 2, N)
        Y, Z = simulate(rng, X, ((a, u), (b, u))), simulate(rng, X, ((b, u), (a, u)))
        second(Y) = Y * Y' / N
        if κ == 0
            @assert norm(sum(Y - Z; dims = 2) / N - (ab[1] - ba[1]) * x) < 8 / sqrt(N)
        else
            @assert norm(second(Y) - I) < 10 / sqrt(N) && norm(second(Z) - I) < 10 / sqrt(N)
        end
        @assert norm((Y - Z) * X' / N - (ab[1] - ba[1]) * X * X' / N) < 25 / sqrt(N)
    end
    println("   simulation with ", N, " draws agrees")
end

# ── 4. many small steps ──────────────────────────────────────────────────────────────────────────
function many_steps()
    A, B, U, V = line(0.0), line(π / 4), 2.0, 2.0
    M = exp(Symmetric(-(U * A + V * B) / 2))
    limit = (M, I - M * M)
    x = [1.0, 0.0]
    error(s) = wasserstein(s[1] * x, s[2], limit[1] * x, limit[2])
    println("4. total times 2 and 2 in n rounds, angle 45°, start (1, 0); W₂")
    println("   n     a first to b first   a first to both at once   symmetric (a/2, b, a/2) to both at once")
    rows = map(SMOKE ? (1, 4) : (1, 2, 4, 8, 16, 32)) do n
        repeated(s) = foldl(compose, fill(s, n))
        a, b, h = step(A, U / n), step(B, V / n), step(A, U / 2n)
        ab, ba, sym = repeated(compose(a, b)), repeated(compose(b, a)), repeated(compose(compose(h, b), h))
        r = (wasserstein(ab[1] * x, ab[2], ba[1] * x, ba[2]), error(ab), error(sym))
        @printf("   %-4d  %.5f              %.5f                   %.6f\n", n, r...)
        r
    end
    if !SMOKE                                                   # first order for the plain orders, second for the symmetric one
        r = rows[end-1] ./ rows[end]
        @assert 1.9 < r[1] < 2.1 && 1.9 < r[2] < 2.1 && 3.8 < r[3] < 4.2
    end
end

function main()
    rng = Xoshiro(25)
    closed_forms(rng)
    angles_and_steps()
    stationary(rng)
    many_steps()
    return nothing
end

main()
