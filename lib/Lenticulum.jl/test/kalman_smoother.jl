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
