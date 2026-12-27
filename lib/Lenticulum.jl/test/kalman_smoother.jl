# The Kalman smoother over square roots of covariances (I50, I51), by a scan and sequentially. Oracle: the joint covariance of all states and observations in BigFloat.
using Test, Mycelium, LinearAlgebra, Random, JLArrays, ForwardDiff

function km_model(rng, d, p, N; q = 1.0, r = 1.0, varying = false, rankQ = d)
    psd(n, k, s) = (B = randn(rng, n, k); Matrix(Symmetric(s * B * B' / k)))
    pd(n, s) = psd(n, n, s) + 0.2s * I
    many(f, n) = varying && n > 0 ? stack([f() for _ in 1:n]) : f()
    m = (A = many(() -> 0.95 * Matrix(qr(randn(rng, d, d)).Q), N - 1), Q = many(() -> rankQ == d ? pd(d, q) : psd(d, rankQ, q), N - 1), b = many(() -> randn(rng, d), N - 1),
         H = many(() -> randn(rng, p, d), N), R = many(() -> pd(p, r), N), m0 = randn(rng, d), P0 = pd(d, 1.0))
    # observations simulated from the model; with data that contradict it by many standard deviations, rounding errors grow with the misfit
    at(M, k) = ndims(M) == 3 ? M[:, :, k] : M; atv(v, k) = ndims(v) == 2 ? v[:, k] : v; draw(C) = (e = eigen(Symmetric(C)); e.vectors * (sqrt.(max.(e.values, 0)) .* randn(rng, length(e.values))))
    x = m.m0 + draw(m.P0); y = zeros(p, N)
    for k in 1:N
        y[:, k] = at(m.H, k) * x + draw(at(m.R, k)); k < N && (x = at(m.A, k) * x + atv(m.b, k) + draw(at(m.Q, k)))
    end
    return merge(m, (; y))
end
function km_oracle(m)
    B = BigFloat; p, N = size(m.y); d = length(m.m0); at(M, k) = B.(ndims(M) == 3 ? M[:, :, k] : M); atv(v, k) = B.(ndims(v) == 2 ? v[:, k] : v)
    X, μ = zeros(B, d * N, d * N), zeros(B, d * N); i(k) = (k-1)*d+1:k*d; X[i(1), i(1)] = m.P0; μ[i(1)] = m.m0
    for k in 2:N
        A, past = at(m.A, k - 1), 1:(k-1)*d
        μ[i(k)] = A * μ[i(k-1)] + atv(m.b, k - 1); X[i(k), past] = A * X[i(k-1), past]; X[past, i(k)] = X[i(k), past]'; X[i(k), i(k)] = A * X[i(k-1), i(k-1)] * A' + at(m.Q, k - 1)
    end
    H, R = zeros(B, p * N, d * N), zeros(B, p * N, p * N); for k in 1:N; o = (k-1)*p+1:k*p; H[o, i(k)] = at(m.H, k); R[o, o] = at(m.R, k); end
    post(n) = (o = 1:n*p; h = H[o, :]; S = cholesky(Symmetric(h * X * h' + R[o, o])); K = X * h'; e = B.(vec(m.y))[o] - h * μ; (μ + K * (S \ e), X - K * (S \ K'), -(logdet(S) + dot(e, S \ e) + n * p * log(2B(π))) / 2))
    mean, C, logZ = post(N); f = [post(k) for k in 1:N]
    return (mean = reshape(mean, d, N), cov = stack([C[i(k), i(k)] for k in 1:N]), cross = N == 1 ? zeros(d, d, 0) : stack([C[i(k), i(k+1)] for k in 1:N-1]), logZ,
            filtered_mean = stack([f[k][1][i(k)] for k in 1:N]), filtered_cov = stack([f[k][2][i(k), i(k)] for k in 1:N]))
end
# the largest error in units of the posterior standard deviations (relative for logZ)
function km_error(o, x)
    x = map(v -> v isa Number ? v : Array(v), x); sd(C) = stack([sqrt.(max.(diag(C[:, :, k]), 1e-30)) for k in axes(C, 3)]); s, f = sd(o.cov), sd(o.filtered_cov); N = size(s, 2)
    cov_err(a, b, s, t) = maximum(k -> maximum(abs, (a[:, :, k] - b[:, :, k]) ./ (s[:, k] * t[:, k]')), axes(a, 3); init = 0.0)
    return Float64(max(maximum(abs, (x.mean - o.mean) ./ s), cov_err(x.cov, o.cov, s, s), cov_err(x.cross, o.cross, s[:, 1:N-1], s[:, 2:N]),
        maximum(abs, (x.filtered_mean - o.filtered_mean) ./ f), cov_err(x.filtered_cov, o.filtered_cov, f, f), abs(x.logZ - o.logZ) / (1 + abs(o.logZ))))
end
km_to(f, m) = map(f, m)

@testset "kalman_smoother against the joint covariance (random)" begin
    for seed in 1:24
        rng = Xoshiro(seed); d, p, N = rand(rng, 1:4), rand(rng, 1:3), rand(rng, 1:17)
        m = km_model(rng, d, p, N; q = 10.0^rand(rng, -6:0), r = 10.0^rand(rng, -4:1), varying = isodd(seed)); o = km_oracle(m)
        for method in (:scan, :sequential)
            x = kalman_smoother(; m..., method); @test km_error(o, x) < 1e-7
            y = kalman_smoother(; km_to(v -> Float32.(v), m)..., method)
            @test eltype(y.mean) == eltype(y.cov) == eltype(y.cross) == typeof(y.logZ) == Float32
            # against the model as rounded to Float32, in standard deviations; 0.0117 on one of GitHub's processors
            @test km_error(kalman_smoother(; km_to(v -> Float64.(Float32.(v)), m)...), y) < 2e-2
        end
        dev = kalman_smoother(; km_to(JLArray, m)...)
        @test dev.mean isa JLArray && dev.cov isa JLArray && km_error(o, dev) < 1e-7
    end
end

@testset "singular noise, long chains, gradients, refusals" begin
    for seed in 1:8                                         # noise of rank one, and a start known exactly
        m = km_model(Xoshiro(seed), 3, 1, 9; rankQ = 1); seed > 4 && (m = merge(m, (P0 = zeros(3, 3),)))
        # the standard deviations of the state can vanish, so the comparison is absolute
        o = km_oracle(m); for method in (:scan, :sequential)
            x = kalman_smoother(; m..., method)
            @test maximum(abs, x.mean - o.mean) < 1e-6 && maximum(abs, x.cov - o.cov) < 1e-6 && isapprox(x.logZ, o.logZ; rtol = 1e-7)
        end
    end
    # Float32 where the precision form fails (small q), and where the first steps shrink a covariance of condition 1e5 (small q and r)
    for (d, N) in ((2, 1000), (8, 2000)), (q, r) in ((1e-1, 1.0), (1e-3, 1.0), (1e-5, 1.0), (1e-5, 1e-4))
        s = km_to(v -> Float32.(v), km_model(Xoshiro(N), d, 1, N; q, r)); m = km_to(v -> Float64.(v), s); o = kalman_smoother(; m..., method = :sequential)
        @test km_error(o, kalman_smoother(; m..., method = :scan)) < 1e-6
        for method in (:scan, :sequential)
            @test km_error(o, kalman_smoother(; s..., method)) < 1e-2
        end
    end
    # what the refinement is for: the first steps of precise sensors, over 12 models
    errors = map(1:12) do seed
        m32 = km_to(v -> Float32.(v), km_model(Xoshiro(seed), 8, 1, 30; q = 1e-5, r = 1e-4)); exact = kalman_smoother(; km_to(v -> Float64.(v), m32)...)
        [km_error(exact, kalman_smoother(; m32..., method = :scan, refine)) for refine in 0:1]
    end
    @test maximum(first, errors) < 0.03 && maximum(last, errors) < 0.005
    # several precise observations against P0 = I in Float32, down to where rounding the exact means to Float32 alone gives 0.007: accurate without a warning (in covariance form the scan warned in most of these cases and failed in some)
    for seed in 1:4, (d, p) in ((8, 4), (5, 2), (8, 1)), (q, r) in ((1e-4, 1e-4), (1e-6, 1e-4), (1e-6, 1e-6), (1e-8, 1e-6))        # variances
        s = km_to(v -> Float32.(v), km_model(Xoshiro(seed), d, p, 200; q, r)); exact = kalman_smoother(; km_to(v -> Float64.(v), s)...)
        for method in (:sequential, :scan)
            x = @test_logs kalman_smoother(; s..., method); @test eltype(x.cov) == Float32 && km_error(exact, x) < (method === :scan ? 0.05 : 0.02)
        end
    end
    # no noise and a stable A: the covariances fall below the smallest normal number
    A = 0.99 * Matrix(qr(randn(Xoshiro(1), 2, 2)).Q)
    for T in (Float32, Float64), method in (:scan, :sequential)
        x = kalman_smoother(; A = T.(A), Q = zeros(T, 2, 2), H = T[1 0.5], R = T[0.5;;], y = randn(Xoshiro(2), T, 1, 10_000), m0 = zeros(T, 2), P0 = T[1 0; 0 1], method)
        @test all(v -> all(isfinite, v), x) && maximum(abs, x.cov[:, :, end]) < 1e-30
    end
    m = km_model(Xoshiro(1), 2, 1, 6; varying = true); F(b, method) = kalman_smoother(; m..., b = reshape(b, 2, 5), method).logZ
    g = ForwardDiff.gradient(b -> F(b, :scan), vec(m.b)); @test g ≈ ForwardDiff.gradient(b -> F(b, :sequential), vec(m.b))
    h = 1e-5; e = [i == 3 for i in 1:10]; @test g[3] ≈ (F(vec(m.b) + h * e, :scan) - F(vec(m.b) - h * e, :scan)) / 2h rtol = 1e-6
    # the same model through the potentials
    c = km_model(Xoshiro(2), 2, 1, 30); pot = chain_potentials(c.A, c.b, c.Q; c.H, c.R, c.y, c.m0, c.P0); s, k = smooth_chain(pot.J, pot.h, pot.Λ, pot.η), kalman_smoother(; c...)
    @test s.mean ≈ k.mean && s.cov ≈ k.cov && s.cross ≈ k.cross && s.logZ + pot.logc ≈ k.logZ
    @test_throws DimensionMismatch kalman_smoother(; c..., H = zeros(1, 3)); @test_throws ArgumentError kalman_smoother(; c..., method = :fast)
    @test_throws "positive definite" kalman_smoother(; c..., R = zeros(1, 1)); @test_throws "semidefinite" kalman_smoother(; c..., Q = [1.0 2; 2 1]); @test_throws "semidefinite" kalman_smoother(; c..., P0 = [1.0 0; 0 -1])
    @test_throws "positive definite" kalman_smoother(; c..., R = fill(-1e6, 1, 1)); @test_throws "host" kalman_smoother(; km_to(JLArray, c)..., method = :sequential)
end

@testset "a decaying direction with little or no noise (random), $T" for T in (Float32, Float64)
    # x_{k+1} nearly determines nothing about a direction of x_k that shrinks a thousandfold, so a backward gain divides by almost zero: the covariance form was off by more
    # than 1 % in 12 of 40 such models, in Float64 too and without a warning (I51)
    for seed in 1:24
        rng = Xoshiro(seed); d, p, N = rand(rng, 2:4), rand(rng, 1:5), rand(rng, 1:12); r = 10.0^rand(rng, -6:0)
        A = Matrix(qr(randn(rng, d, d)).Q) * Diagonal([0.95; fill(1e-3, d - 1)]) * Matrix(qr(randn(rng, d, d)).Q)'
        G = seed % 3 == 0 ? zeros(d, 1) : 10.0^rand(rng, -3:0) .* rand(rng, -2:2, d, 1)              # Q = GGᵀ of rank one or zero, exact in T
        H = randn(rng, p, d); x = randn(rng, d); y = zeros(p, N); for k in 1:N; y[:, k] = H * x + sqrt(r) * randn(rng, p); x = A * x + G * randn(rng, 1); end
        G = T.(G); m = (; A = T.(A), Q = G * G', b = zeros(T, d), H = T.(H), R = Matrix{T}(r * I, p, p), y = T.(y), m0 = zeros(T, d), P0 = Matrix{T}(I, d, d))
        o = km_oracle(merge(m, (; Q = big.(m.Q))))
        sd = sqrt.(stack(k -> max.(diag(o.cov[:, :, k]), 1e-20), 1:N)); tol = T === Float32 ? 2e-2 : 1e-6
        for (method, on) in ((:scan, identity), (:sequential, identity), (:auto, JLArray))
            x = @test_logs map(v -> v isa Number ? v : Array(v), kalman_smoother(; km_to(on, m)..., method))
            @test maximum(abs, (x.mean - o.mean) ./ sd) < tol
            @test all(k -> maximum(abs, (x.cov[:, :, k] - o.cov[:, :, k]) ./ (sd[:, k] * sd[:, k]')) < tol, 1:N)
            @test all(k -> maximum(abs, (x.cross[:, :, k] - o.cross[:, :, k]) ./ (sd[:, k] * sd[:, k+1]')) < tol, 1:N-1)
            @test x.logZ ≈ o.logZ rtol = tol
        end
    end
end

@testset "the roots of Q, R and P0" begin
    for seed in 1:12                                        # noise of low rank as rounded to Float32, then widened: indefinite by rounding only
        rng = Xoshiro(seed); d = rand(rng, 2:6); g = randn(rng, d, rand(rng, 1:d)); Q = Float64.(Float32.(g * g')); G = Mycelium._kalman_root(Q, false)
        @test G * G' ≈ Q rtol = 1e-6
        @test kalman_smoother(; A = Matrix(0.5I, d, d), Q, H = ones(1, d), R = [1.0;;], y = randn(rng, 1, 5), m0 = zeros(d), P0 = Matrix(1.0I, d, d)) isa NamedTuple
    end
    # what rounding leaves can be a block whose diagonal is far below its other entries: dividing by such a pivot would make a large entry of it
    Q = [1 0 0; 0 1e-12 1e-8; 0 1e-8 1e-12]; G = Mycelium._kalman_root(Q, false)
    @test maximum(abs, G * G' - Q) <= 1e-8
    # derivatives with respect to the noise, through the roots, against differences
    m = km_model(Xoshiro(3), 2, 2, 7)
    F(v, method) = (x = kalman_smoother(; m..., Q = v[1] * m.Q, R = v[2] * m.R, P0 = v[3] * m.P0, A = v[4] * m.A, method); x.logZ + sum(x.mean) + sum(abs2, x.cov) + sum(x.cross))
    v = [1.2, 0.8, 1.5, 0.9]; h = 1e-5
    for method in (:scan, :sequential)
        @test ForwardDiff.gradient(v -> F(v, method), v) ≈ [(F(v + h * (1:4 .== i), method) - F(v - h * (1:4 .== i), method)) / 2h for i in 1:4] rtol = 1e-6
    end
end

# LP-124, 77
@testset "entries of different size in Q, R and P0, $T $method" for T in (Float32, Float64), method in (:scan, :sequential)
    I2 = Matrix{T}(I, 2, 2); base = (A = I2, Q = I2, m0 = zeros(T, 2)); tiny = T(1e-16)
    x = kalman_smoother(; base..., P0 = T[1 0; 0 tiny], H = T[0 1], R = fill(tiny, 1, 1), y = zeros(T, 1, 1), method); @test x.cov[2, 2, 1] ≈ tiny / 2 && x.cov[1, 1, 1] ≈ 1
    x = kalman_smoother(; base..., P0 = I2, H = I2, R = T[1 0; 0 tiny], y = zeros(T, 2, 1), method); @test diag(x.cov[:, :, 1]) ≈ T[1/2, tiny] rtol = 1e-5
    for P0 in (T[1 0; 0 -1e-6], T[1 1e-3; 1e-3 0], T[1 2e-4; 2e-4 1e-8], T[1 NaN; NaN 1])
        @test_throws ArgumentError kalman_smoother(; base..., P0, H = I2, R = I2, y = zeros(T, 2, 1), method)
    end
    @test_throws ArgumentError kalman_smoother(; base..., P0 = I2, H = I2, R = T[1 0; 0 0], y = zeros(T, 2, 1), method)
    # what a difference of matrices leaves of zero is zero
    @test kalman_smoother(; base..., P0 = T[1 -eps(T)/2; -eps(T)/2 -eps(T)], H = I2, R = I2, y = zeros(T, 2, 1), method).cov[2, 2, 1] == 0
end
@testset "roots of matrices whose entries differ by up to 32 orders of magnitude (random)" begin
    for seed in 1:50
        rng = Xoshiro(seed); d = rand(rng, 1:5); B = randn(rng, d, rand(rng, 1:d)); s = 10.0 .^ rand(rng, -16:0, d); M = s .* (B * B') .* s'; M = (M + M') / 2
        G = Mycelium._kalman_root(M, false); @test maximum(abs, (G * G' - M) ./ (s * s')) < 1e-12 * maximum(abs, B * B')
    end
end

# LP-124, 80
@testset "one step, with coefficients that change with the step" begin
    for method in (:scan, :sequential), to in (identity, method === :scan ? JLArray : identity)
        x = kalman_smoother(; A = to(zeros(2, 2, 0)), Q = to(zeros(2, 2, 0)), b = to(zeros(2, 0)), P0 = to(Matrix(1.0I, 2, 2)), H = to(ones(1, 2, 1)), R = to(ones(1, 1, 1)), y = to([3.0;;]), m0 = to(zeros(2)), method)
        @test Array(x.mean) ≈ [1.0; 1.0;;] && Array(x.cov)[:, :, 1] ≈ [2/3 -1/3; -1/3 2/3] && size(x.cross) == (2, 2, 0)
    end
end

# LP-124, 76 and 79
@testset "an observation beyond the resolution of the type" begin
    model(T) = (A = T[1 1; 0 0], Q = zeros(T, 2, 2), P0 = Matrix{T}(I, 2, 2), H = cat(T[1 1], T[1 0]; dims = 3), R = fill(T(1e-16), 1, 1), y = zeros(T, 1, 2), m0 = zeros(T, 2))
    x = @test_logs kalman_smoother(; model(Float32)...); @test x.cov[1, 1, 2] ≈ 5e-17 && isapprox(x.logZ, 15.889656; rtol = 1e-5)
    @test (@test_logs kalman_smoother(; model(Float64)..., method = :scan)).cov[1, 1, 2] ≈ 5e-17
    @test_logs (:warn, r"more precise") kalman_smoother(; model(Float32)..., method = :scan)
    # `cross` is accurate against the product of the two standard deviations, 7e3 here, and not by itself
    slope(; kw...) = only(kalman_smoother(; A = [1f0;;], R = [1f0;;], P0 = [1f8;;], Q = [1f8;;], H = reshape(Float32[0, 1], 1, 1, 2), y = zeros(Float32, 1, 2), m0 = zeros(Float32, 1), kw...).cross)
    @test slope() ≈ 0.5
    @test abs(slope(; method = :scan) - 0.5) < 1e-3 * sqrt(5e7)
end

# LP-124, 78: derivatives with respect to A, H and b where rows of H, or all of A, are zero, against differences of the joint law in BigFloat
@testset "derivatives through rows of zeros (random), $on" for on in (identity, JLArray)
    unpack(θ, m) = (d = m.d; n = d * d; h = m.p * d * m.N; merge(m.fixed, (A = reshape(θ[1:n], d, d), H = reshape(θ[n+1:n+h], m.p, d, m.N), b = θ[n+h+1:n+h+d])))
    entries(x) = vcat(map(v -> v isa Number ? [v] : vec(Array(v)), values(x))...)
    for seed in 1:(on === identity ? 20 : 4)
        rng = Xoshiro(seed); d, p, N = rand(rng, 1:3), rand(rng, 1:2), rand(rng, 1:5); pd(n) = (M = randn(rng, n, n); Matrix(Symmetric(M * M' + 0.3I)))
        m = (; d, p, N, fixed = (Q = seed % 3 == 0 ? zeros(d, d) : pd(d), R = pd(p), P0 = pd(d), y = randn(rng, p, N), m0 = randn(rng, d)))
        A = seed % 4 == 0 ? zeros(d, d) : randn(rng, d, d) ./ 1.5; H = randn(rng, p, d, N); foreach(k -> rand(rng) < 0.6 && (H[:, :, k] .= 0), 1:N)
        θ = vcat(vec(A), vec(H), randn(rng, d)); v = randn(rng, length(θ)); h = big"1e-20"
        exact = (entries(km_oracle(unpack(big.(θ) .+ h .* v, m))) .- entries(km_oracle(unpack(big.(θ) .- h .* v, m)))) ./ 2h
        for method in (on === identity ? (:scan, :sequential) : (:scan,))
            J = ForwardDiff.jacobian(t -> entries(kalman_smoother(; map(on, unpack(t, m))..., method)), θ, ForwardDiff.JacobianConfig(nothing, θ, ForwardDiff.Chunk{3}()))      # three partials at once, in several directions
            @test J * v ≈ exact rtol = 1e-9
        end
    end
    scalar(H; method = :scan) = kalman_smoother(; A = [1.0;;], Q = [1.0;;], R = [1.0;;], P0 = [1.0;;], H = reshape(H, 1, 1, 3), y = [0.0 1 0], m0 = zeros(1), method).mean[1]
    for method in (:scan, :sequential)
        @test_throws "second derivative" ForwardDiff.hessian(H -> scalar(H; method), zeros(3))
        @test_throws "second derivative" ForwardDiff.hessian(t -> scalar([0, t[1]^2, 0]; method), zeros(1))
        @test ForwardDiff.hessian(H -> scalar(H; method), [0.5, 0.2, -1])[1, 2] ≈ ForwardDiff.hessian(H -> scalar(H; method = :sequential), [0.5, 0.2, -1])[2, 1]
    end
end
