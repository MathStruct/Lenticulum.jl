# F26: may a scheduler look at the current sample to choose the block it updates next?
#
# Two kinds of block updates behave differently.
#   Invariant kernels (Gibbs, correctors): every update keeps the law π. Choosing by the sample can break it.
#   Reverse kernels of block clocks: every order of the steps leads to the same law. Choosing by the sample is harmless.
#
# 1. A fair bit with identity and flip, all choices enumerated.
# 2. Two correlated bits with Gibbs updates, exact stationary laws. Any choice by the state is biased in general.
#    Choosing block i with a probability that does not depend on block i's own value, and else doing
#    nothing, is not. Counting only the updates brings the bias back; weights remove it.
# 3. Two correlated bits under block noise with exact reverse kernels, random feedback policies, enumerated.
# 4. A Gaussian pair with Gibbs updates: fixed, random and feedback schedules at equal calls, simulated.
# 5. A Gaussian pair with block clocks and DDPM's ancestral step, exact denoiser: the same comparison.
#   julia -t 4 bench/feedback_schedules.jl     (standard library only; LENTICULUM_SMOKE=true: smaller)
using LinearAlgebra: Diagonal, I, Symmetric, cholesky, norm
using Printf: @printf, @sprintf
using Random: Xoshiro

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
tv(p, q) = sum(abs, p - q) / 2

# ── 1. a fair bit ────────────────────────────────────────────────────────────────────────────────
function fair_bit()
    println("1. a fair bit; the choice of the update as a function of the bit")
    for (name, at0, at1) in (("always keep", 0, 0), ("always flip", 1, 1), ("flip a 1", 0, 1), ("flip a 0", 1, 0), ("toss a coin", 1//2, 1//2))
        p1 = 1//2 * at0 + 1//2 * (1 - at1)                      # flip probability at 0 and at 1
        @assert (p1 == 1//2) == (at0 == at1)
        println("   ", rpad(name, 14), "P(bit = 1) after one step: ", p1)
    end
end

# ── 2. two bits, Gibbs updates ───────────────────────────────────────────────────────────────────
# states 1:4 are (x1, x2) = (0,0), (1,0), (0,1), (1,1)
const BITS = [(0, 0), (1, 0), (0, 1), (1, 1)]
"Row-stochastic Gibbs update of block i."
function gibbs(π, i)
    K = zeros(4, 4)
    for x in 1:4
        ys = [y for y in 1:4 if BITS[y][3-i] == BITS[x][3-i]]
        K[x, ys] = π[ys] / sum(π[ys])
    end
    return K
end
"Stationary law of a row-stochastic matrix."
stationary(K) = [(K' - I)[1:3, :]; ones(1, 4)] \ [0, 0, 0, 1.0]

function two_bits(rng)
    trials = SMOKE ? 20 : 2000
    worst = zeros(4)                                           # stationary laws: rule, tilted law, reweighted, fixed random
    biased = Float64[]; counted = Float64[]
    for _ in 1:trials
        π = 0.05 .+ rand(rng, 4); π ./= sum(π)
        K = [gibbs(π, 1), gibbs(π, 2)]
        c = rand(rng)
        worst[4] = max(worst[4], tv(stationary(c * K[1] + (1 - c) * K[2]), π))
        w = rand(rng, 4)                                       # choose block 1 with probability w(x)
        push!(biased, tv(stationary(w .* K[1] + (1 .- w) .* K[2]), π))
        # the rule: probabilities w1(x2) and w2(x1) with w1 + w2 <= 1
        g = rand(rng, 2, 2) ./ 2
        w1, w2 = [g[1, x[2]+1] for x in BITS], [g[2, x[1]+1] for x in BITS]
        L = w1 .* K[1] + w2 .* K[2] + Diagonal(1 .- w1 .- w2)
        worst[1] = max(worst[1], tv(stationary(L), π))
        s = w1 + w2
        J = (w1 ./ s) .* K[1] + (w2 ./ s) .* K[2]               # only the updates are counted
        ν = stationary(J)
        push!(counted, tv(ν, π))
        worst[2] = max(worst[2], tv(ν, π .* s / sum(π .* s)))
        worst[3] = max(worst[3], tv(ν ./ s / sum(ν ./ s), π))
    end
    @assert all(<(1e-10), worst)
    q(v) = @sprintf("mean %.3f, largest %.3f", sum(v) / length(v), maximum(v))
    println("2. two correlated bits, Gibbs updates, ", trials, " random laws and policies; total variation from the target")
    @printf("   choice by an independent coin:             %.1e\n", worst[4])
    println("   choice by the state:                       ", q(biased))
    @printf("   rule (own value not used, else wait):      %.1e\n", worst[1])
    println("   the same, only updates counted:            ", q(counted))
    @printf("   the same, weighted by 1 / (w1 + w2):       %.1e\n", worst[3])
end

# ── 3. two bits, block noise, exact reverse kernels ──────────────────────────────────────────────
function reverse_bits(rng)
    trials, K = SMOKE ? 5 : 300, 4
    worst = 0.0
    for _ in 1:trials
        data = 0.05 .+ rand(rng, 2, 2); data ./= sum(data)
        e = 0.05 .+ 0.3 .* rand(rng, K, 2)                     # flip probability of each forward step, per block
        F(ε) = [1-ε ε; ε 1-ε]
        forward(k, i) = foldl(*, [F(e[l, i]) for l in 1:k]; init = Matrix(1.0I, 2, 2))
        law(i, j) = forward(i, 1)' * data * forward(j, 2)
        policy = rand(rng, K + 1, K + 1, 2, 2)                  # probability of moving clock 1, by clocks and state
        mass = Dict((K, K) => law(K, K))
        for total in 2K:-1:1, i in max(0, total - K):min(K, total)
            j = total - i
            haskey(mass, (i, j)) || continue
            now, p = mass[(i, j)], law(i, j)
            for x in 1:2, y in 1:2
                c = i == 0 ? 0.0 : j == 0 ? 1.0 : policy[i+1, j+1, x, y]
                if c > 0
                    next, f = get!(() -> zeros(2, 2), mass, (i - 1, j)), F(e[i, 1])
                    r = law(i - 1, j)
                    for z in 1:2
                        next[z, y] += now[x, y] * c * r[z, y] * f[z, x] / p[x, y]
                    end
                end
                if c < 1
                    next, f = get!(() -> zeros(2, 2), mass, (i, j - 1)), F(e[j, 2])
                    r = law(i, j - 1)
                    for z in 1:2
                        next[x, z] += now[x, y] * (1 - c) * r[x, z] * f[z, y] / p[x, y]
                    end
                end
            end
        end
        worst = max(worst, tv(mass[(0, 0)], data))
    end
    @assert worst < 1e-12
    @printf("3. two bits under block noise, exact reverse kernels, %d random feedback policies: total variation of the end from the data at most %.1e\n", trials, worst)
end

# ── 4. Gaussian pair, Gibbs updates ──────────────────────────────────────────────────────────────
"""
Moments of N chains after each number of calls in `at`, from the point `x0`. `choose(rng, k, x, y)` returns the
block for call k + 1, or 0 to wait. Waiting costs no call; with `waits` the chains stop at a number of rounds instead.
"""
function chains(rng, ρ, choose, x0, at, N; waits = false)
    s = sqrt(1 - ρ^2)
    sums = zeros(5, length(at)); calls = zeros(length(at))
    for _ in 1:N
        x, y = x0
        k = rounds = 0
        for (m, target) in enumerate(at)
            while (waits ? rounds : k) < target
                b = choose(rng, k, x, y)
                rounds += 1
                b == 1 && (x = ρ * y + s * randn(rng))
                b == 2 && (y = ρ * x + s * randn(rng))
                k += b != 0
            end
            sums[1, m] += x; sums[2, m] += y; sums[3, m] += x^2; sums[4, m] += y^2; sums[5, m] += x * y
            calls[m] += k
        end
    end
    return sums ./ N, calls ./ N
end
function moment_errors(m, Σ)
    C = [m[3]-m[1]^2 m[5]-m[1]*m[2]; m[5]-m[1]*m[2] m[4]-m[2]^2]
    return hypot(m[1], m[2]), norm(C - Σ) / norm(Σ), C
end

# feedback that keeps to the rule: a block is updated more often when the other one is far from 0
rate(z) = 0.1 + 0.4 * min(abs(z) / 2, 1)
function ruled(rng, k, x, y)
    c = rand(rng)
    return c < rate(y) ? 1 : c < rate(y) + rate(x) ? 2 : 0
end

function gaussian_gibbs(rng)
    ρ, N = 0.9, SMOKE ? 5000 : 200_000
    Σ = [1 ρ; ρ 1]
    at = SMOKE ? (2, 20) : (2, 4, 8, 16, 32, 64, 256)
    schedules = (("fixed, in turns", (rng, k, x, y) -> 1 + k % 2, false),
        ("independent coin", (rng, k, x, y) -> 1 + (rand(rng) < 0.5), false),
        # the larger residual is here also the larger value: (x - ρy)² - (y - ρx)² = (1 - ρ²)(x² - y²)
        ("larger residual", (rng, k, x, y) -> abs(x - ρ * y) >= abs(y - ρ * x) ? 1 : 2, false),
        ("smaller residual", (rng, k, x, y) -> abs(x - ρ * y) < abs(y - ρ * x) ? 1 : 2, false),
        ("rule, by rounds", ruled, true),
        ("rule, by calls", ruled, false))
    println("4. Gaussian pair, ρ = ", ρ, ", Gibbs updates from the point (3, 3), ", N, " chains; |mean| and relative covariance error")
    println("   after calls (rounds)  ", join((lpad(a, 13) for a in at), "  "), "    last covariance: var, var, cov")
    seeds = rand(rng, UInt, length(schedules))
    results = map(fetch, [Threads.@spawn chains(Xoshiro(seed), ρ, f, (3.0, 3.0), at, N; waits) for (seed, (_, f, waits)) in zip(seeds, schedules)])
    final = Dict{String,Float64}()
    for ((name, _, waits), (sums, calls)) in zip(schedules, results)
        e = [moment_errors(sums[:, m], Σ) for m in eachindex(at)]
        final[name] = e[end][2]
        C = e[end][3]
        println("   ", rpad(name, 20), "  ", join((@sprintf("%.3f, %.3f", x[1], x[2]) for x in e), "   "), @sprintf("     %.3f %.3f %.3f", C[1, 1], C[2, 2], C[1, 2]),
            waits ? @sprintf("   (%.1f calls)", calls[end]) : "")
    end
    if !SMOKE
        # one stationary standard error of the covariance is about 0.003 in this norm
        @assert all(final[k] < 0.02 for k in ("fixed, in turns", "independent coin", "rule, by rounds"))
        @assert all(final[k] > 0.03 for k in ("larger residual", "smaller residual", "rule, by calls"))
    end
end

# ── 5. Gaussian pair, block clocks ───────────────────────────────────────────────────────────────
const UMIN = 0.1e-3 + 9.95e-6                                   # integrated time of the linear VP schedule at t = 1e-3
const U3 = 0.03 + 9.95 * 0.09                                  # and at t = 0.3
scales(u) = (exp(-u / 2), -expm1(-u))                          # a and s²
function grid(n)
    l(u) = -log(expm1(u)) / 2
    us = [log1p(exp(-2x)) for x in range(l(U3), l(UMIN); length = n + 1)]
    us[1], us[end] = U3, UMIN
    return us
end
"Coefficients of DDPM's step u → w: x(w) = p x(u) + q x̂ + sd noise."
function ancestral(u, w)
    (a, s²), (b, r²) = scales(u), scales(w)
    d² = -expm1(-(u - w))
    return a / b * r² / s², b * d² / s², sqrt(d² * r² / s²)
end
marginal(Σ, u, v) = (A = Diagonal([scales(u)[1], scales(v)[1]]); Symmetric(A * Σ * A + Diagonal([scales(u)[2], scales(v)[2]])))
denoiser(Σ, u, v) = Σ * Diagonal([scales(u)[1], scales(v)[1]]) / marginal(Σ, u, v)

"The gain and covariance of the exact reverse kernel from (U3, U3) to (UMIN, UMIN)."
function exact_reverse(Σ)
    a = scales(U3)[1] / scales(UMIN)[1]
    W = marginal(Σ, UMIN, UMIN)
    M = a * W / marginal(Σ, U3, U3)
    return M, W - a * M * W
end

"""
Runs N samples; each takes n/2 steps per clock, one clock per call. `choose(rng, i, j, x, x̂)` picks the clock when both
have steps left; i and j are the steps taken. Returns the average conditional covariance of the end around the exact
conditional mean, and correlations of the deviation with functions of the start.
"""
function clocked(rng, Σ, n, choose, N)
    h = n ÷ 2
    g = grid(h)
    D = [denoiser(Σ, g[i], g[j]) for i in 1:h+1, j in 1:h+1]
    c = [ancestral(g[k], g[k+1]) for k in 1:h]
    M, _ = exact_reverse(Σ)
    L = cholesky(marginal(Σ, U3, U3)).L
    V = zeros(2, 2); drift = zeros(2, 4)
    for _ in 1:N
        z1, z2 = randn(rng), randn(rng)
        x0 = (L[1, 1] * z1, L[2, 1] * z1 + L[2, 2] * z2)
        x, i, j = x0, 0, 0
        while i < h || j < h
            d = D[i+1, j+1]
            x̂ = (d[1, 1] * x[1] + d[1, 2] * x[2], d[2, 1] * x[1] + d[2, 2] * x[2])
            b = i == h ? 2 : j == h ? 1 : choose(rng, i, j, x, x̂)
            if b == 1
                i += 1
                x = (c[i][1] * x[1] + c[i][2] * x̂[1] + c[i][3] * randn(rng), x[2])
            else
                j += 1
                x = (x[1], c[j][1] * x[2] + c[j][2] * x̂[2] + c[j][3] * randn(rng))
            end
        end
        r1 = x[1] - M[1, 1] * x0[1] - M[1, 2] * x0[2]
        r2 = x[2] - M[2, 1] * x0[1] - M[2, 2] * x0[2]
        V[1, 1] += r1^2; V[2, 2] += r2^2; V[1, 2] += r1 * r2
        for (m, f) in enumerate((1.0, x0[1], x0[2], abs(x0[1]) - abs(x0[2])))
            drift[1, m] += r1 * f; drift[2, m] += r2 * f
        end
    end
    V[2, 1] = V[1, 2]
    return V ./ N, drift ./ N
end

function gaussian_clocks(rng)
    ρ, N = 0.9, SMOKE ? 2000 : 400_000
    Σ = [1 ρ; ρ 1]
    V★ = exact_reverse(Σ)[2]
    calls = SMOKE ? (8, 16) : (8, 16, 32, 64, 128, 256)
    schedules = (("fixed, in turns", (rng, i, j, x, x̂) -> i <= j ? 1 : 2),
        ("independent coin", (rng, i, j, x, x̂) -> 1 + (rand(rng) < 0.5)),
        ("larger change", (rng, i, j, x, x̂) -> abs(x̂[1] - x[1]) >= abs(x̂[2] - x[2]) ? 1 : 2),
        ("smaller change", (rng, i, j, x, x̂) -> abs(x̂[1] - x[1]) < abs(x̂[2] - x[2]) ? 1 : 2),
        ("larger value", (rng, i, j, x, x̂) -> abs(x[1]) >= abs(x[2]) ? 1 : 2))
    println("5. Gaussian pair, ρ = ", ρ, ", block clocks from t = 0.3, one clock per call, exact denoiser, ", N, " samples")
    println("   relative error of the conditional covariance at n calls; drift: largest |E[r f]| / (exact sd of r), r the deviation from the exact conditional mean, f = 1, x1, x2, |x1| - |x2|")
    println("   schedule              ", join((@sprintf("n = %-5d", n) for n in calls), ""), " calls for 0.05   drift")
    jobs = [(s, n, rand(rng, UInt)) for s in schedules, n in calls]
    out = map(fetch, [Threads.@spawn clocked(Xoshiro(seed), Σ, n, s[2], N) for (s, n, seed) in jobs])
    for (k, (name, _)) in enumerate(schedules)
        e = [norm(out[k, m][1] - V★) / norm(V★) for m in eachindex(calls)]
        drift = maximum(maximum(abs, out[k, m][2]) for m in eachindex(calls)) / sqrt(V★[1, 1])
        @assert drift < 6 / sqrt(N)                            # the conditional mean is exact on every schedule
        # the error is close to C / n between the last points on either side of the tolerance
        m = findfirst(<(0.05), e)
        need = m === nothing ? "> $(calls[end])" : m == 1 ? "<= $(calls[1])" : string(round(Int, exp(log(calls[m-1]) + log(e[m-1] / 0.05) / log(e[m-1] / e[m]) * log(calls[m] / calls[m-1]))))
        println("   ", rpad(name, 20), "  ", join((@sprintf("%.4f   ", x) for x in e), ""), lpad(need, 12), @sprintf("       %.4f", drift))
    end
end

function main()
    rng = Xoshiro(26)
    fair_bit()
    two_bits(rng)
    reverse_bits(rng)
    gaussian_gibbs(rng)
    gaussian_clocks(rng)
    return nothing
end

main()
