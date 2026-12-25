# The most probable trajectory of a nonlinear state-space model (I49). Oracles: the stacked objective and its derivatives by ForwardDiff, a dense Gauss–Newton matrix,
# and the Kalman smoother where the model is linear.
using Test, Mycelium, LinearAlgebra, Random, JLArrays, ForwardDiff

tr_pd(rng, n, s) = (B = randn(rng, n, n); Matrix(Symmetric(s * (B * B' / n + 0.3I))))
# random smooth transition and observation, column by column
function tr_model(rng, d, p, N; bend = 0.5, q = 0.05, r = 0.1, T = Float64)
    A, B, H, G = T.(0.9 * Matrix(qr(randn(rng, d, d)).Q)), T.(randn(rng, d, d)), T.(randn(rng, p, d)), T.(randn(rng, p, d)); u, bend = T.(randn(rng, d, N - 1)), T(bend)
    f = X -> A * X .+ bend .* sin.(B * X) .+ u[:, 1:size(X, 2)]; h = X -> H * X .+ bend .* tanh.(G * X)
    Q, R, m0, P0 = tr_pd(rng, d, q), tr_pd(rng, p, r), randn(rng, d), tr_pd(rng, d, 1.0)
    X = zeros(d, N); X[:, 1] = m0 + cholesky(P0).L * randn(rng, d)
    for k in 2:N; X[:, k] = A * X[:, k-1] .+ bend .* sin.(B * X[:, k-1]) .+ u[:, k-1] + cholesky(Q).L * randn(rng, d); end
    y = h(X) + cholesky(R).L * randn(rng, p, N)
    return (; f, h, data = map(v -> T.(v), (; Q, R, y, m0, P0)), truth = T.(X))
end
# all residuals, whitened: their Jacobian J gives the Gauss–Newton matrix JᵀJ
tr_white(m, X) = (c = m.data; N = size(X, 2); w(M, V) = inv(cholesky(Symmetric(M)).L) * V; vcat(vec(w(c.P0, X[:, 1:1] .- c.m0)), vec(w(c.Q, X[:, 2:N] - m.f(X[:, 1:N-1]))), vec(w(c.R, c.y - m.h(X)))))

tr_energy(m, X) = sum(abs2, tr_white(m, X)) / 2

@testset "smooth_trajectory: a stationary point, its covariances and evidence (random)" begin
    for seed in 1:16
        rng = Xoshiro(seed); d, p, N = rand(rng, 1:3), rand(rng, 1:2), rand(rng, 2:12); m = tr_model(rng, d, p, N)
        far = 2randn(rng, d, N)
        for method in (:scan, :sequential)
            s = smooth_trajectory(m.f, m.h; m.data..., start = far, method)
            @test s.report.converged && issorted(s.report.objective; rev = true, by = x -> round(x; sigdigits = 12))
            J = ForwardDiff.jacobian(x -> tr_white(m, reshape(x, d, N)), vec(s.mean)); C = inv(Symmetric(J'J)); at(k) = (k-1)*d+1:k*d
            g = ForwardDiff.gradient(x -> tr_energy(m, reshape(x, d, N)), vec(s.mean))
            @test maximum(abs, (C * g) ./ sqrt.(diag(C))) < 1e-5                     # the remaining step, in standard deviations
            @test s.report.objective[end] ≈ tr_energy(m, s.mean) rtol = 1e-8
            @test all(k -> isapprox(s.cov[:, :, k], C[at(k), at(k)]; rtol = 1e-4), 1:N) && all(k -> isapprox(s.cross[:, :, k], C[at(k), at(k + 1)]; rtol = 1e-4, atol = 1e-8), 1:N-1)
            # log p(y) of the linearised model, by Laplace's formula
            z(M, n) = n * (logdet(Symmetric(M)) + size(M, 1) * log(2π)) / 2
            @test s.logZ ≈ -tr_energy(m, s.mean) - z(m.data.P0, 1) - z(m.data.Q, N - 1) - z(m.data.R, N) + (d * N * log(2π) + logdet(Symmetric(C))) / 2 rtol = 1e-6
        end
    end
end

@testset "linear models, Jacobians, devices, Float32, refusals" begin
    for seed in 1:6
        rng = Xoshiro(seed); d, p, N = rand(rng, 1:3), rand(rng, 1:2), 9; m = tr_model(rng, d, p, N; bend = 0.0)
        s = smooth_trajectory(m.f, m.h; m.data..., start = zeros(d, N)); X0 = zeros(d, N)
        A, H = Mycelium.column_jacobian(m.f, X0[:, 1:N-1]), Mycelium.column_jacobian(m.h, X0)
        k = kalman_smoother(; A, H, b = m.f(X0[:, 1:N-1]), m.data...)
        @test s.report.iterations == 1 && s.mean ≈ k.mean && s.cov ≈ k.cov && s.cross ≈ k.cross && s.logZ ≈ k.logZ
        # Jacobians against ForwardDiff column by column
        m = tr_model(rng, d, p, N); X = randn(rng, d, N); JJ = Mycelium.column_jacobian(m.h, X)
        @test all(k -> JJ[:, :, k] ≈ ForwardDiff.jacobian(x -> vec(m.h(reshape(x, d, 1))), X[:, k]), 1:N)
        @test Mycelium.column_jacobian(X -> ones(2, size(X, 2)), X) == zeros(2, d, N)
        exact = smooth_trajectory(m.f, m.h; m.data..., start = m.truth)
        m32 = tr_model(Xoshiro(100seed), d, p, 40; T = Float32, q = 1e-4); m64 = tr_model(Xoshiro(100seed), d, p, 40; q = 1e-4)
        a, b = smooth_trajectory(m32.f, m32.h; m32.data..., start = m32.truth), smooth_trajectory(m64.f, m64.h; m64.data..., start = m64.truth)
        @test eltype(a.mean) == Float32 && a.report.converged
        @test maximum(abs, (a.mean - b.mean) ./ stack([sqrt.(diag(b.cov[:, :, k])) for k in 1:40])) < 0.02
    end
    # on a device: the functions hold device arrays
    c = JLArray(randn(Xoshiro(1), 2, 11)); f = X -> 0.9 .* X .+ 0.3 .* sin.(X) .+ c[:, 1:size(X, 2)]; h = X -> X[1:1, :] .+ 0.2 .* X[2:2, :] .^ 2
    data = (Q = [0.1 0.0; 0.0 0.1], R = [0.2;;], y = randn(Xoshiro(2), 1, 12), m0 = zeros(2), P0 = [1.0 0.0; 0.0 1.0], start = zeros(2, 12)); ch = Array(c); fh = X -> 0.9 .* X .+ 0.3 .* sin.(X) .+ ch[:, 1:size(X, 2)]
    dev, host = smooth_trajectory(f, h; map(JLArray, data)...), smooth_trajectory(fh, h; data...)
    @test dev.mean isa JLArray && dev.report.converged && Array(dev.mean) ≈ host.mean && Array(dev.cov) ≈ host.cov && dev.logZ ≈ host.logZ
    # the start by an extended Kalman filter: exact filtered means for a linear model, and the steps passed to the functions
    rng = Xoshiro(5); m = tr_model(rng, 3, 2, 8; bend = 0.0); c = (Q = stack([tr_pd(rng, 3, 0.1k) for k in 1:7]), R = stack([tr_pd(rng, 2, 0.1k) for k in 1:8]), m.data.y, m.data.m0, m.data.P0)
    u, v = randn(rng, 3, 7), randn(rng, 2, 8); A, H = randn(rng, 3, 3) / 2, randn(rng, 2, 3); f, h = (X, ks) -> A * X .+ u[:, ks], (X, ks) -> H * X .+ v[:, ks]
    k = kalman_smoother(; A, H, c.Q, c.R, c.m0, c.P0, b = u, y = c.y - v)
    @test Mycelium._extended_filter(Float64, f, h, Mycelium.column_jacobian, c.Q, c.R, c.y, c.m0, c.P0) ≈ k.filtered_mean
    s = smooth_trajectory(f, h; c...); @test s.report.converged && s.mean ≈ k.mean && s.cov ≈ k.cov && s.logZ ≈ k.logZ
    for seed in 1:8                                         # nonlinear: an optimum at least as good as the one near the truth, up to the tolerance
        m = tr_model(Xoshiro(seed), 2, 2, 30; T = seed > 4 ? Float32 : Float64, bend = 0.2); fs, hs = (X, ks) -> size(X, 2) == 29 ? m.f(X) : m.f(hcat(repeat(X, 1, first(ks) - 1), X))[:, end:end], m.h
        a, b = smooth_trajectory(fs, hs; m.data...), smooth_trajectory(fs, hs; m.data..., start = m.truth)
        @test a.report.converged && eltype(a.mean) == eltype(m.data.y) && a.report.objective[end] <= b.report.objective[end] * (1 + 1e-4)
    end
    # Float32 on noise far below P0, where a scan in Float32 alone is wrong by up to several standard deviations
    sds(C) = stack([sqrt.(max.(diag(C[:, :, k]), 0)) for k in axes(C, 3)]); seen = 0
    for seed in 1:12, (d, p) in ((4, 2), (6, 3))
        a, b = tr_model(Xoshiro(seed), d, p, 50; T = Float32, q = 1e-6, r = 1e-6, bend = 0.2), tr_model(Xoshiro(seed), d, p, 50; q = 1e-6, r = 1e-6, bend = 0.2)
        o = smooth_trajectory(b.f, b.h; map(v -> Float64.(v), a.data)..., start = b.truth); o.report.converged || continue
        off(x) = max(maximum(abs, (x.mean - o.mean) ./ sds(o.cov)), maximum(abs, sds(x.cov) ./ sds(o.cov) .- 1))
        for method in (:scan, :sequential)
            x = smooth_trajectory(a.f, a.h; a.data..., start = a.truth, method); seen += 1
            @test x.report.converged && eltype(x.cov) == Float32 && off(x) < 0.02
        end
    end
    @test seen > 30
    @test_throws "give a start for device arrays" smooth_trajectory(f, h; map(JLArray, c)...)
    # a start from which full steps overshoot: every accepted step lowers the objective
    q = X -> 5 .* atan.(3 .* X); bad = (Q = [1e-2;;], R = [1e-2;;], y = fill(1.0, 1, 4), m0 = [3.0], P0 = [100.0;;], start = fill(3.0, 1, 4)); s = smooth_trajectory(X -> X, q; bad...)
    @test s.report.converged && all(diff(s.report.objective) .<= 1e-9) && isapprox(q(s.mean), bad.y; rtol = 1e-2)
    @test smooth_trajectory(X -> X, q; bad..., maxiter = 1).report.converged == false
    @test_throws DimensionMismatch smooth_trajectory(X -> X, q; bad..., start = zeros(1, 3)); @test_throws "f gave size" smooth_trajectory(X -> X[:, 1:1], q; bad...)
end
