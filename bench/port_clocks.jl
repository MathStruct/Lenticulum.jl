# F24: two frozen Gaussian experts joined at a clean latent y, each through its own noisy copy of y.
#
# Expert i sees y_i = a_i y + s_i ξ_i, a_i = exp(-u_i / 2), s_i² = 1 - a_i², at its own integrated time u_i, and
# has evidence e_i = H_i y_i + noise of covariance R_i. Its message to y has the precision
# J_i = a_i² H_i' (R_i + s_i² H_i H_i')⁻¹ H_i. The experts use different VP schedules: `linear` (the rates 0.1 to 20 of
# the library's `VPSDE()`) and `cosine` (a = cos(πt/2)).
#
# 1. Prior plus messages against conditioning in the dense joint law of (y, y_1, y_2, e_1, e_2).
# 2. Experts that send posteriors: the prior is counted again. Dividing by the prior each was trained with repairs
#    it, dividing by the intended one does not if they differ.
# 3. Times matched by the number t: one message is computed with the integrated time of the other schedule at t.
# 4. Both see one noisy copy of y, but their messages are added as if there were two.
#
# The errors in 2-4 are averages over the model's own data, from covariances and not from samples: the
# coverage of the claimed 90 % interval and the mean KL divergence from the exact posterior. A
# simulation checks some of them.
#   julia bench/port_clocks.jl     (standard library only; LENTICULUM_SMOKE=true: smaller)
using LinearAlgebra: I, Symmetric, cholesky, dot, norm
using Printf: @printf, @sprintf
using Random: Xoshiro

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

# ── schedules: integrated time at t, and its inverse ─────────────────────────────────────────────
const LINEAR = (time = t -> 0.1t + 9.95t^2, inverse = u -> (sqrt(0.01 + 39.8u) - 0.1) / 19.9)
const COSINE = (time = t -> -2log(cos(π * t / 2)), inverse = u -> 2 / π * acos(exp(-u / 2)))
scales(u) = (exp(-u / 2), -expm1(-u))                          # a and s²

struct Expert
    H::Matrix{Float64}
    R::Matrix{Float64}
end
"Gain G and precision J of the message: h = G e."
function message(E::Expert, u)
    a, s² = scales(u)
    G = a * E.H' / Symmetric(E.R + s² * E.H * E.H')
    return G, a * G * E.H
end

"The probability |z| <= x of a standard normal z, by the error function's series and continued fraction."
function central(x)
    x == 0 && return 0.0
    if x < 4                                                    # 2φ(x) Σ x^(2k+1) / (2k+1)!!
        term = total = x
        for k in 1:200
            term *= x^2 / (2k + 1)
            total += term
        end
        return 2total * exp(-x^2 / 2) / sqrt(2π)
    end
    f = 0.0
    for k in 60:-1:1
        f = k / (x + f)
    end
    return 1 - 2exp(-x^2 / 2) / sqrt(2π) / (x + f)
end
const Z90 = 1.6448536269514722

# ── 1. messages against the dense joint law ──────────────────────────────────────────────────────
spd(rng, n) = (A = randn(rng, n, n); Symmetric(A * A' + 0.1I))

function dense(rng)
    trials = SMOKE ? 20 : 2000
    worst_mean = worst_cov = 0.0
    deficient = 0
    for _ in 1:trials
        d = rand(rng, 1:4)
        μ, P = randn(rng, d), Matrix(spd(rng, d))
        n = rand(rng, 1:4, 2)
        E = [Expert(randn(rng, n[i], d), Matrix(spd(rng, n[i]))) for i in 1:2]
        deficient += any(n .< d)
        t = rand(rng, 2) .* 0.7 .+ 0.02
        u = [LINEAR.time(t[1]), COSINE.time(t[2])]
        # the joint law of w = (y, y_1, y_2, e_1, e_2) as a linear map of independent innovations
        blocks = [d, d, d, n[1], n[2]]
        at = [sum(blocks[1:i-1]) .+ (1:blocks[i]) for i in 1:5]
        N = sum(blocks)
        A, D = zeros(N, N), zeros(N, N)                         # w = A w + innovation of covariance D
        D[at[1], at[1]] = P
        for i in 1:2
            a, s² = scales(u[i])
            A[at[1+i], at[1]] = a * I(d)
            D[at[1+i], at[1+i]] = s² * I(d)
            A[at[3+i], at[1+i]] = E[i].H
            D[at[3+i], at[3+i]] = E[i].R
        end
        T = inv(I - A)
        Σ = Symmetric(T * D * T')
        m = T * [μ; zeros(N - d)]
        o = [at[4]; at[5]]
        e = m[o] + cholesky(Symmetric(Σ[o, o])).L * randn(rng, length(o))
        K = Σ[at[1], o] / Symmetric(Σ[o, o])
        mean_dense = μ + K * (e - m[o])
        cov_dense = P - K * Σ[o, at[1]]
        # prior once, plus the messages
        (G1, J1), (G2, J2) = message(E[1], u[1]), message(E[2], u[2])
        V = inv(Symmetric(inv(P) + J1 + J2))
        mean_port = V * (P \ μ + G1 * e[1:n[1]] + G2 * e[n[1]+1:end])
        worst_mean = max(worst_mean, norm(mean_port - mean_dense) / (1 + norm(mean_dense)))
        worst_cov = max(worst_cov, norm(V - cov_dense) / norm(cov_dense))
    end
    @assert worst_mean < 1e-9 && worst_cov < 1e-9
    @printf("1. %d random models, %d with an expert that sees fewer directions than y has\n", trials, deficient)
    @printf("   largest relative difference from dense conditioning: mean %.1e, covariance %.1e\n", worst_mean, worst_cov)
end

# ── calibration of a scalar estimate ─────────────────────────────────────────────────────────────
"""
The data are e = c y + noise of covariance S, y of variance 1. An estimate claims the mean g'e and the variance v.
Returns the true mean squared error, the coverage of the claimed 90 % interval and the mean KL divergence
KL(exact posterior | claimed one).
"""
function calibration(c, S, g, v)
    mse = (1 - dot(g, c))^2 + dot(g, S * g)
    exact = 1 / (1 + dot(c, S \ c))
    kl = (mse / v - 1 + log(v / exact)) / 2
    return (; mse, exact, coverage = central(Z90 * sqrt(v / mse)), kl)
end

"Data of two scalar experts with evidence noise r at the times u, with one noisy copy of y each or a common one."
function data(u, r; common = false)
    (a1, s1), (a2, s2) = scales.(u)
    c = [a1, a2]
    # a common copy is at one time; the innovation is then the same number in both
    cross = common ? s1 : 0.0
    @assert !common || u[1] == u[2]
    return c, [r+s1 cross; cross r+s2]
end
"Gains and precisions of the two messages."
messages(u, r) = [(a / (r + s²), a^2 / (r + s²)) for (a, s²) in scales.(u)]

"The share of draws of (y, e) whose claimed 90 % interval contains y."
function simulated(rng, c, S, g, v; n = SMOKE ? 2000 : 200_000)
    L = cholesky(Symmetric(S)).L
    w = Z90 * sqrt(v)
    return count(1:n) do _
        y = randn(rng)
        abs(y - dot(g, c * y + L * randn(rng, 2))) <= w
    end / n, n
end
function check(rng, c, S, g, v, coverage)
    share, n = simulated(rng, c, S, g, v)
    @assert abs(share - coverage) <= 5 * sqrt(coverage * (1 - coverage) / n) + 1 / n
end

const TIMES = SMOKE ? (0.2, 0.5) : (0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
const NOISE = 0.1                                              # evidence noise r of the scalar experts

# ── 2. the prior counted again ───────────────────────────────────────────────────────────────────
row(r) = @sprintf("%.4f/%.4f %.1f%%", r.v, r.mse, 100r.coverage)

function repeated_prior(rng)
    println("2. experts that send posteriors under a unit prior, r = ", NOISE, "; claimed / true variance and coverage of the 90 % interval")
    println("   t     u linear  cosine   exact variance  prior once       twice            three times      KL twice, three times")
    for t in TIMES
        u = [LINEAR.time(t), COSINE.time(t)]
        c, S = data(u, NOISE)
        G = messages(u, NOISE)
        rows = map(1:3) do k
            v = 1 / (k + G[1][2] + G[2][2])
            g = v .* [G[1][1], G[2][1]]
            r = calibration(c, S, g, v)
            check(rng, c, S, g, v, r.coverage)
            (; v, r...)
        end
        @assert abs(rows[1].kl) < 1e-12 && isapprox(rows[1].v, rows[1].mse; rtol = 1e-10)
        @assert issorted([r.kl for r in rows]) && issorted([r.coverage for r in rows]; rev = true)
        @printf("   %.2f  %-7.3f   %-7.3f  %.4f          %s  %.4f, %.4f\n", t, u..., rows[1].exact,
            join(row.(rows), "  "), rows[2].kl, rows[3].kl)
    end
    # without evidence the estimate is the prior mean with the claimed variance 1/k
    @printf("   without evidence: coverage %.1f%% (twice), %.1f%% (three times)\n", 100 * central(Z90 / sqrt(2)), 100 * central(Z90 / sqrt(3)))

    println("   experts trained with prior variances q = 0.5 and 2; the product of the posteriors, divided by")
    println("   t     their own priors: coverage, KL   the intended prior: coverage, KL")
    for t in TIMES
        u = [LINEAR.time(t), COSINE.time(t)]
        c, S = data(u, NOISE)
        G = messages(u, NOISE)
        sent = [1 / 0.5 + G[1][2], 1 / 2.0 + G[2][2]]           # the precisions the experts send; priors have mean 0
        own = 1 / (1 + (sent[1] - 1 / 0.5) + (sent[2] - 1 / 2.0))
        intended = 1 / (1 + (sent[1] - 1) + (sent[2] - 1))
        A, B = (calibration(c, S, v .* [G[1][1], G[2][1]], v) for v in (own, intended))
        @assert abs(A.kl) < 1e-12
        @printf("   %.2f  %.1f%%, %.1e                 %.1f%%, %.4f\n", t, 100A.coverage, abs(A.kl), 100B.coverage, B.kl)
    end
end

# ── 3. matched numerical times ───────────────────────────────────────────────────────────────────
function numerical_time(rng)
    println("3. one message is computed with the other schedule's time at the same t; r = ", NOISE)
    println("        cosine expert read as linear                       linear expert read as cosine")
    println("   t     u used/true    variance claimed/true, coverage, KL   u used/true    variance claimed/true, coverage, KL    cosine t with the u of the linear one")
    for t in TIMES
        l, k = LINEAR.time(t), COSINE.time(t)
        text = map((([l, k], [l, l], 1), ([l, k], [k, k], -1))) do (true_u, used_u, sign)
            c, S = data(true_u, NOISE)
            G = messages(used_u, NOISE)
            v = 1 / (1 + G[1][2] + G[2][2])
            g = v .* [G[1][1], G[2][1]]
            r = calibration(c, S, g, v)
            check(rng, c, S, g, v, r.coverage)
            # l > k at these times: too much assumed noise is cautious, too little is overconfident
            @assert l > k && sign * (r.coverage - 0.9) > 0
            i = sign == 1 ? 2 : 1
            @sprintf("%.3f/%.3f    %s %.4f", used_u[i], true_u[i], row((; v, r...)), r.kl)
        end
        # matched by the integrated time the message is right
        matched = COSINE.inverse(l)
        c, S = data([l, COSINE.time(matched)], NOISE)
        G = messages([l, l], NOISE)
        v = 1 / (1 + G[1][2] + G[2][2])
        @assert abs(calibration(c, S, v .* [G[1][1], G[2][1]], v).kl) < 1e-10
        @printf("   %.2f  %s     %s     %.3f\n", t, text..., matched)
    end
end

# ── 4. one noisy copy for both ───────────────────────────────────────────────────────────────────
function common_copy(rng)
    println("4. both experts see the same noisy copy at the integrated time u; their messages are added")
    println("   u      r      claimed/true variance, coverage   exact variance  KL")
    for u in (0.1, 0.5, 2.0), r in (0.01, 0.1, 1.0)
        c, S = data([u, u], r; common = true)
        G = messages([u, u], r)
        v = 1 / (1 + G[1][2] + G[2][2])
        g = v .* [G[1][1], G[2][1]]
        k = calibration(c, S, g, v)
        check(rng, c, S, g, v, k.coverage)
        # the precision that is right: the evidence noises average, the copy's noise does not
        a, s² = scales(u)
        @assert isapprox(k.exact, 1 / (1 + a^2 / (r / 2 + s²)); rtol = 1e-10)
        @assert v < k.exact && k.kl > 0
        @printf("   %-5.1f  %-5.2f  %.4f/%.4f, %.1f%%                 %.4f          %.4f\n", u, r, v, k.mse, 100k.coverage, k.exact, k.kl)
    end
end

function main()
    @assert isapprox(central(Z90), 0.9; atol = 1e-12) && isapprox(central(5.0), 0.9999994266968563; atol = 1e-14)
    for S in (LINEAR, COSINE), t in 0.05:0.05:0.95
        @assert isapprox(S.inverse(S.time(t)), t; rtol = 1e-10)
    end
    rng = Xoshiro(24)
    dense(rng)
    repeated_prior(rng)
    numerical_time(rng)
    common_copy(rng)
    return nothing
end

main()
