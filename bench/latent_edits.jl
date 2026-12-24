# L27: which answers of a least-squares graph stay stable when states and sensors are added?
#
# Residuals A h - b with minimisers h, a readout C h (`vault/Design/Latent Variables and Identifiable Answers.md`,
# `vault/Research Questions/RQ-021 Observable Stability with Latent Variables.md`). The control has one row for the sum
# h1 + h2 = b and a weak sensor η(h1 - h2) = c. All of it is rotated with some unused states, so that no kernel lies
# along a coordinate. References are exact or in BigFloat.
#
# 1. Width: unused states change neither the sum nor its gradient. A proper prior does.
# 2. Coupling η → 0: errors of the sum and the difference, by the library's QR (`readout`), by the normal equations, by a
#    proper prior and by damped (proximal) steps.
# 3. Edits: appending rows, with or without new states, keeps a determined readout determined, and its gain to the data
#    never grows. Random edits. Removing rows can do both. A reduction cached before the edit is wrong after it.
# 4. Gradients: against differences at fixed rank; the gradient in a coefficient grows like 1/η although the gain to the data does not.
#   julia --project=bench bench/latent_edits.jl            (LENTICULUM_SMOKE=true: fewer random edits)
using LenticulumCore: RowQR, determined, readout, readout_adjoint
using LinearAlgebra: I, Symmetric, cholesky, dot, issuccess, norm, nullspace, pinv, qr, rank, svdvals
using Printf: @printf, @sprintf
using Random: Xoshiro, randn, randperm

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
rotation(rng, n) = Matrix(qr(randn(rng, n, n)).Q)
"Rows, data and readout (sum, difference) with `width` unused states, rotated by Q."
function control(η, width; b = 1.0, c = 0.01, a = 1.0, Q = rotation(Xoshiro(27), 2 + width))
    A = zeros(eltype(Q), 2, 2 + width); A[1, 1:2] = [a, 1]; A[2, 1:2] = [η, -η]
    C = zeros(eltype(Q), 2, 2 + width); C[1, 1:2] = [1, 1]; C[2, 1:2] = [1, -1]
    return A * Q', eltype(Q)[b, c], C * Q'
end
gain(A, C) = norm(C * pinv(A))             # of one readout row to the data, for whitened rows
"Conjugate gradients on A'A h = A'b, the number of steps."
function cg(A, b; tol = 1e-10)
    h = zero(A[1, :]); r = A' * b; p = copy(r); ρ = dot(r, r); start = ρ
    for k in 1:10_000
        ρ <= tol^2 * start && return h, k - 1
        q = A' * (A * p); α = ρ / dot(p, q); h += α * p; r -= α * q
        new = dot(r, r); p = r + new / ρ * p; ρ = new
    end
    return h, 10_000
end
prior(A, b, λ) = (A'A + λ * I) \ (A'b)
"Damped steps argmin ‖A h - b‖² + λ‖h - h_old‖² from 0: how many until the readout `c` is within `tol` of `target`?"
function damped(A, b, λ, c, target; tol = 1e-6, most = 10^6)
    F = cholesky(Symmetric(A'A + λ * I)); h = zeros(size(A, 2))
    for k in 1:most
        h += F \ (A' * (b - A * h)); abs(dot(c, h) - target) <= tol * abs(target) && return k
    end
    return nothing
end

function width()
    println("1. no difference sensor (η = 0), unused states added")
    println("   unused  rank  sum - b    gain   gradient in b  CG steps  difference      sum with a prior of precision 0.01")
    for w in (SMOKE ? (0, 10) : (0, 10, 100, 300))
        A, b, C = control(0.0, w); S = RowQR(A, b); s = only(readout(S, C[1:1, :]))
        ∂b = readout_adjoint(S, C[1:1, :], [1.0]).offsets       # in the coordinates of the stored rows: compared by its norm
        refused = !only(determined(S, C[2:2, :]))
        p = dot(C[1, :], prior(A, b, 0.01))
        @printf("   %6d  %4d  %8.1e  %5.3f  %12.6f  %8d  %-12s  %.6f (2b/2.01 = %.6f)\n", w, rank(S), s - 1, gain(A, C[1:1, :]), norm(∂b), cg(A, b)[2], refused ? "refused" : "given", p, 2 / 2.01)
        @assert abs(s - 1) < 1e-12 && refused && gain(A, C[1:1, :]) ≈ 1 && norm(∂b) ≈ 1 && p ≈ 2 / 2.01
        # a penalty on the null direction only does not move the sum
        N = nullspace(A; rtol = 1e-12); @assert dot(C[1, :], (A'A + N * N') \ (A'b)) ≈ 1
    end
end

function coupling()
    println("\n2. weak difference sensor η(h1 - h2) = c, b = 1, c = 0.01, 4 unused states: relative errors, sum | difference")
    println("   η       rank  gain of diff.  QR readout           normal equations       prior 1e-6           damped steps, λ = 1e-3   CG steps, error of difference")
    setprecision(BigFloat, 256)
    for k in 0:10
        η = 10.0^-k
        # rank deficient by the 4 unused states: these are pinned by rows on the known kernel, so that Cholesky has a chance
        A, b, C = control(η, 4); Q = rotation(Xoshiro(27), 6); pins = Q[:, 3:6]'
        S = RowQR(A, b); truth = [1.0, 0.01 / η]
        # the exact answer of the rounded rows
        big_ = big.([A; pins]) \ [big.(b); zeros(BigFloat, 4)]; exact = big.(C) * big_
        err(x) = @sprintf("%7.1e | %7.1e", Float64.(abs.(x .- exact) ./ abs.(exact))...)
        ok = determined(S, C)
        q = [ok[i] ? only(readout(S, C[i:i, :])) : NaN for i in 1:2]
        F = cholesky(Symmetric(A'A + pins'pins); check = false)
        n = issuccess(F) ? err(C * (F \ (A'b))) : "not positive definite"
        steps = map(i -> damped(A, b, 1e-3, C[i, :], truth[i]; most = SMOKE ? 10^4 : 10^6), 1:2)
        @printf("   %-7.0e %4d  %13.1e  %-19s  %-21s  %-19s  %6s | %-8s      %3d, %.1e\n", η, rank(S), gain(A, C[2:2, :]), err(q), n, err(C * prior(A, b, 1e-6)), something.(steps, "> max")..., ((x, k) = cg(A, b); (k, abs(dot(C[2, :], x) - exact[2]) / abs(exact[2])))...)
        # the sum has gain 0 to c, but it is the difference of two entries of size c/η
        @assert ok[1] && abs(q[1] - 1) < 20eps() * (1 + 0.01 / η)
        k <= 5 && @assert abs(q[2] / exact[2] - 1) < 1e-14 / η && gain(A, C[2:2, :]) ≈ 1 / η
    end
end

"A random graph: rows over few states each, and a readout that its rows determine."
function random_system(rng)
    n = rand(rng, 3:8); m = rand(rng, 2:n); A = randn(rng, m, n) .* (rand(rng, m, n) .< 0.6)
    C = randn(rng, 1, m) * A
    return A, C
end
function edits(trials)
    grown = lost = changed = steeper = 0
    for seed in 1:trials
        rng = Xoshiro(seed); A, C = random_system(rng); n = size(A, 2); norm(C) < 1e-6 && continue
        # well separated from rank changes, so that the statements are not about rounding
        σ = filter(>(1e-12), svdvals(A)); minimum(σ) < 1e-2 && continue
        extra = rand(rng, 0:3); rows = rand(rng, 1:4)
        B = [A zeros(size(A, 1), extra); randn(rng, rows, n + extra)]
        σ = filter(>(1e-12), svdvals(B)); minimum(σ) < 1e-2 && continue
        D = [C zeros(1, extra)]
        @assert only(determined(RowQR(A, randn(rng, size(A, 1))), C)) && only(determined(RowQR(B, randn(rng, size(B, 1))), D))
        before, after = gain(A, C), gain(B, D)
        @assert after <= before * (1 + 1e-9); grown += 1; after < 0.99before && (changed += 1)
        # removing the first row
        size(A, 1) > 1 || continue
        R = A[2:end, :]; σ = filter(>(1e-12), svdvals(R)); isempty(σ) || minimum(σ) < 1e-2 && continue
        only(determined(RowQR(R, randn(rng, size(R, 1))), C)) ? (gain(R, C) > before * (1 + 1e-9) && (steeper += 1)) : (lost += 1)
    end
    println("\n3. ", grown, " random edits that append rows and states: determined after every one, gain never larger, smaller by over 1 % in ", changed)
    println("   removing one row instead: ", lost, " readouts lost, ", steeper, " kept with a larger gain")
    # the reduction h1 = h2 = t is exact at η = 0; a sensor on h1 makes it wrong
    b, e = 1.0, 0.8; A = [1.0 1; 1 0]; C = [1.0 1; 1 -1]
    sum_(b) = readout(RowQR(A, [b, e]), C)[1]; stale(b) = 2 * (([2.0; 1.0;;] \ [b, e])[1])
    slope(f) = (f(b + 1e-4) - f(b - 1e-4)) / 2e-4
    @printf("   sensor h1 = 0.8 added: sum %.4f, slope in b %.4f; with the cached h1 = h2: %.4f, %.4f\n", sum_(b), slope(sum_), stale(b), slope(stale))
    @assert sum_(b) ≈ 1 && slope(sum_) ≈ 1 && stale(b) ≈ 2(2b + e) / 5 && isapprox(slope(stale), 4 / 5; atol = 1e-8)
    @printf("   gain of the difference: undetermined before, %.4f after\n", gain(A, C[2:2, :]))
end

function gradients()
    println("\n4. sum read, first row a h1 + h2 = b at a = 1: gradients, and their errors against differences")
    println("   η        in b      in a          -(b + c/η)/2    error (b)   error (a)")
    for η in (1.0, 1e-1, 1e-2, 1e-3, 1e-4)
        Q = rotation(Xoshiro(27), 6)
        value(b, a) = (X = control(η, 4; b, a, Q); only(readout(RowQR(X[1], X[2]), X[3][1:1, :])))
        A, d, C = control(η, 4; Q); w = C[1:1, :] * pinv(A; rtol = 1e-10); h = pinv(A; rtol = 1e-10) * d
        # A has full row rank here, no residual: d(C h) = w (db - dA h)
        db, da = w[1], -w[1] * dot(Q[:, 1], h)
        full = readout_adjoint(RowQR(A, d), C[1:1, :], [1.0])
        # the library's adjoint is for its triangular rows: only the norm of its gradient in the data is compared
        δ = 1e-4 * η; fb = (value(1 + δ, 1.0) - value(1 - δ, 1.0)) / 2δ; fa = (value(1.0, 1 + δ) - value(1.0, 1 - δ)) / 2δ
        @printf("   %-7.0e  %.4f  %12.4f  %12.4f   %.1e   %.1e\n", η, db, da, -(1 + 0.01 / η) / 2, abs(fb - db), abs(fa - da) / abs(da))
        @assert abs(fb - db) < 1e-6 && abs(fa / da - 1) < 1e-5 && da ≈ -(1 + 0.01 / η) / 2 && norm(full.offsets) ≈ norm(w)
    end
    # η itself: the difference jumps at the rank change, the sum does not
    at(η) = (X = control(η, 4); pinv(X[1]; rtol = 1e-14) * X[2] |> h -> X[3] * h)
    println("   least-norm difference at η = 1e-3, 1e-6, 0: ", join((@sprintf("%.3g", at(η)[2]) for η in (1e-3, 1e-6, 0.0)), ", "), "; sum: ", join((@sprintf("%.6f", at(η)[1]) for η in (1e-3, 1e-6, 0.0)), ", "))
end

width(); coupling(); edits(SMOKE ? 100 : 3000); gradients()
