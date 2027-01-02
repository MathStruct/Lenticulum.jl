# F56: the twisted sampler on products of relations. A product of Gaussian mixtures with weights 1, and of single Gaussians with any weight, is again a mixture.
#
# factors: (μ, s, w, coords, β). Returns the shares, means and covariances (diagonal) of the product times the evidence.
function mixture_product(factors, d, y, ρ)
    choices = vec(collect(Iterators.product((axes(f.μ, 2) for f in factors)...)))
    out = map(choices) do ks
        Λ, h, l = Float64.(ρ .^ 2), ρ .^ 2 .* y, -sum(ρ .^ 2 .* y .^ 2) / 2
        for (f, k) in zip(factors, ks)
            Λ[f.coords] .+= f.β / f.s^2
            h[f.coords] .+= f.β .* f.μ[:, k] ./ f.s^2
            l += f.β * (log(f.w[k]) - sum(abs2, f.μ[:, k]) / (2f.s^2))
        end
        (l + sum(h .^ 2 ./ Λ .- log.(Λ)) / 2, h ./ Λ, 1 ./ Λ)
    end
    p = exp.(first.(out) .- maximum(first, out))
    return (p ./ sum(p), reduce(hcat, getindex.(out, 2)), reduce(hcat, last.(out)))
end

@testset "F56: the grid and the resampling at their edges" begin
    s = VPSDE(βmin = 0.1f0, βmax = 20.0f0)
    @test_throws "repeat a time" VariationalDiffusion._logsnr_grid(s, nextfloat(s.tmin), s.tmin, 2)
    # two times whose noise level is the same in Float32
    start = nextfloat(s.tmin, 2)
    @test start > s.tmin && log(alpha(s, start) / sigma(s, start)) == log(alpha(s, s.tmin) / sigma(s, s.tmin))
    @test_throws "a noise level" VariationalDiffusion._logsnr_grid(s, start, s.tmin, 1)
    # a uniform draw of 0 must not pick a particle of weight zero, and 1 must not pick one at the end
    rng = Xoshiro(1)
    for logw in ([-Inf, 0.0], [0.0, -Inf], [-Inf, 0.0, 0.0, -Inf]), _ in 1:200
        @test all(i -> isfinite(logw[i]), VariationalDiffusion._systematic(rng, logw))
    end
    @test VariationalDiffusion._systematic_indices([-Inf, 0.0], 0.0) == [2, 2]
end

@testset "F56: the twisted sampler on products, $T" for T in (Float64, Float32)
    s = VPSDE(βmin = T(0.1), βmax = T(20))
    function relation(μ, width, w, s = s)
        mix = GaussianMixtureEps(s, T.(μ); s = T(width), weights = T.(w))
        return (ImplicitDiffusion(NoisePredictor(mix, s), FieldNodes(T[0.01], zeros(T, size(μ, 1), 1), T[1])), LuxCore.setup(Xoshiro(0), mix)...)
    end
    function product(factors, d)
        rs = [relation(f.μ, f.s, f.w) for f in factors]
        return (ProductRelation((r[1] => f.coords for (r, f) in zip(rs, factors))...; weights = [f.β for f in factors], dim = d), Tuple(r[2] for r in rs), Tuple(r[3] for r in rs))
    end
    factor(μ, s, coords, β = 1, w = fill(1 / size(μ, 2), size(μ, 2))) = (; μ, s, w, coords, β)
    function check(factors, d, y, ρ, seed; n = 8000, steps = 200, tol = 0.06)
        p, c, V = mixture_product(factors, d, y, ρ)
        m, ps, st = product(factors, d)
        Z, = implicit_sample(m, T.(y), T.(ρ), ps, st; n, steps, twisted = true, rng = Xoshiro(seed))
        @test eltype(Z) == T
        L = [log(p[k]) - sum((Z[i, j] - c[i, k])^2 / V[i, k] + log(V[i, k]) for i in 1:d) / 2 for k in eachindex(p), j in 1:n]
        R = exp.(L .- maximum(L; dims = 1))
        R ./= sum(R; dims = 1)
        @test sum(abs, vec(mean(R; dims = 2)) .- p) / 2 < tol
        μ = c * p
        C = Diagonal(V * p) + sum(p[k] .* (c[:, k] .- μ) * (c[:, k] .- μ)' for k in eachindex(p))
        @test vec(mean(Z; dims = 2)) ≈ μ atol = 2tol * sqrt(maximum(diag(C)))
        @test cov(Z') ≈ C atol = 3tol * norm(C)
        # the width within the components
        @test sum(R[k, j] * sum((Z[i, j] - c[i, k])^2 / V[i, k] for i in 1:d) for k in eachindex(p), j in 1:n) / (n * d) ≈ 1 atol = 0.15
    end

    @testset "two mixtures on the same variables, evidence $ρ₁, seed $seed" for ρ₁ in (0, 2), seed in 1:2
        rng = Xoshiro(560 + seed)
        a, b = randn(rng, 2, 3), randn(rng, 2, 2)
        w = normalize(0.3 .+ rand(rng, 3), 1)
        check([factor(a, 0.4, 1:2, 1, w), factor(b, 0.5, 1:2)], 2, [0.3, 0], [ρ₁, 0], seed)
    end
    @testset "a chain with a separator, evidence $ρ₁" for ρ₁ in (0, 2)
        # p(x, y) p(y, z) / p(y), with one Gaussian as the separator
        check([factor([-1.0 1; -0.5 0.5], 0.3, 1:2, 1, [0.7, 0.3]), factor([-0.5 0.5; -1 1], 0.3, 2:3), factor([0.0;;], 0.7, 2:2, -1)], 3, [0.4, 0, 0], [ρ₁, 0, 0], 4)
    end
    T == Float64 && @testset "sharp blobs beside a separator, many chains" begin
        # chains at the edge between the blobs have weight rates of 50 to 100; without the cap (`_capped`) a few of them take over, and the shares are anything
        m, ps, st = product([factor([-1.0 1; -1 1], 0.05, 1:2, 1, [0.8, 0.2]), factor([-1.0 1; -2 2], 0.05, 2:3, 1, [0.8, 0.2]), factor([-1.0 1], 0.05, 2:2, -1, [0.8, 0.2])], 3)
        for seed in 1:3
            Z, = implicit_sample(m, zeros(3), zeros(3), ps, st; n = 8000, steps = 200, twisted = true, rng = Xoshiro(seed))
            @test mean(<(0), Z[1, :]) ≈ 0.8 atol = 0.04
            @test all(z -> min(norm(z .- [-1, -1, -2]), norm(z .- [1, 1, 2])) < 0.4, eachcol(Z))
        end
    end
    @testset "a tempered Gaussian, weight $β" for β in (0.5, 2.0)
        check([factor([0.6; -0.3;;], 0.5, 1:2, β), factor([-0.4 0.8; 0.2 0.4], 0.5, 1:2)], 2, [0.0, 0.5], [0, 1.5], 5)
    end
    @testset "a hard clamp" begin
        fs = [factor([-0.4 0.4; -1 1], 0.4, 1:2, 1, [0.6, 0.4]), factor([0.0 0.0; -1 1], 0.6, 1:2)]
        # the clamp as the limit of sharp evidence
        p, c, V = mixture_product(fs, 2, [0.2, 0], [1e4, 0])
        m, ps, st = product(fs, 2)
        Z, = implicit_sample(m, T[0.2, 0], T[Inf, 0], ps, st; n = 8000, steps = 200, twisted = true, rng = Xoshiro(6))
        @test all(==(T(0.2)), Z[1, :])
        @test mean(Z[2, :]) ≈ (c * p)[2] atol = 0.08
        @test std(Z[2, :]) ≈ sqrt(sum(p .* (V[2, :] .+ (c[2, :] .- (c * p)[2]) .^ 2))) rtol = 0.08
    end
    @testset "a product of one relation is that relation" begin
        check([factor([-1.0 1; 0 0.5], 0.3, 1:2, 1, [0.4, 0.6])], 2, [0.3, 0], [2, 0], 8)
    end
    @testset "ten factors on one variable" begin
        # the noise of the reverse process must shrink with the number of factors; with a fixed one the variance was 0.288 here
        ten, one_ = product([factor([0.0;;], 1.0, 1:1) for _ in 1:10], 1), product([factor([0.0;;], 1.0, 1:1, 10)], 1)
        draw((m, ps, st), seed; n) = first(implicit_sample(m, T[0], T[0], ps, st; n, steps = 400, twisted = true, rng = Xoshiro(seed)))
        # ten copies are one with the weight ten, which is ten times cheaper
        @test draw(ten, 1; n = 20) ≈ draw(one_, 1; n = 20) rtol = 0.01
        # one draw scatters by 10 %, so the mean over seeds; it is 0.11 with 400 steps (0.104 with 1600)
        @test mean(std(vec(draw(one_, seed; n = 4000)))^2 for seed in 1:8) ≈ 0.1 rtol = 0.3
        @test_throws "steps, got 100" implicit_sample(ten[1], T[0], T[0], ten[2], ten[3]; n = 4, steps = 100, twisted = true)
        # also where the number of steps that it names is too large for an Int
        huge = product([factor([0.0;;], 1.0, 1:1, 1e30)], 1)
        @test_throws "steps, got 100" implicit_sample(huge[1], T[0], T[0], huge[2], huge[3]; n = 4, steps = 100, twisted = true)
    end
    @testset "refused: a start that is not noise, a law narrower than tmin, a negative start precision" begin
        two(s, μ, width) = (r = relation(fill(μ, 1, 1), width, [1.0], s); (ProductRelation(r[1], r[1]), (r[2], r[2]), (r[3], r[3])))
        sample((m, ps, st); ρ = 0, kw...) = first(implicit_sample(m, T[0], T[ρ], ps, st; n = 2000, steps = 200, twisted = true, rng = Xoshiro(6), kw...))
        @test_throws "away from noise" sample(two(VPSDE(βmin = T(0.1), βmax = T(0.1)), 3.0, 1.0))
        @test_throws "away from noise" sample(two(s, 3.0, 1.0); T = T(0.5))
        @test_throws "smaller tmin" sample(two(s, 0.0, 0.001))
        @test_throws "smaller tmin" sample(two(s, 0.0, 0.001); ρ = 1000)
        # neither the evidence nor a smaller tmin is refused where the draws are right
        @test std(sample(two(s, 0.0, 1.0); ρ = 1000)) ≈ 1e-3 rtol = 0.1
        @test std(sample(two(VPSDE(βmin = T(0.1), βmax = T(20), tmin = T(1e-6)), 0.0, 0.001))) ≈ 1e-3 / sqrt(2) rtol = 0.1
        @test all(==(T(0.3)), first(implicit_sample(two(s, 0.0, 1.0)[1], T[0.3], T[Inf], two(s, 0.0, 1.0)[2:3]...; n = 3, twisted = true)))
        # with every coordinate clamped nothing is sampled, so a start that is not noise does not matter
        far = two(VPSDE(βmin = T(0.1), βmax = T(0.1)), 3.0, 1.0)
        @test first(implicit_sample(far[1], T[0.3], T[Inf], far[2:3]...; n = 3, twisted = true)) == fill(T(0.3), 1, 3)
        p, q = relation([0.0;;], 0.5, [1.0]), relation([0.0;;], 1.0, [1.0])
        nested = ProductRelation(ProductRelation(p[1], p[1]; weights = [0.25, 0.25]), q[1]; weights = [1, -0.75])
        @test_throws "must be positive" sample((nested, ((p[2], p[2]), q[2]), ((p[3], p[3]), q[3])))
    end
    @testset "random widths and weights: refused where the draws would be wrong, right elsewhere" begin
        # centred Gaussians with weights of either sign, and evidence. What is refused must have no law, or draws that are off by the theory below; what is accepted must be right.
        run_(fs, ρ) = ((m, ps, st) = product(fs, 1); first(implicit_sample(m, T[0], T[ρ], ps, st; n = 2000, steps = 200, twisted = true, rng = Xoshiro(3))))
        @test_throws "smaller tmin" run_([factor([0.0;;], 1e-4, 1:1, 0.01), factor([0.0;;], 1.0, 1:1)], 0)
        @test_throws "no normalisable law" run_([factor([0.0;;], 1.0, 1:1), factor([0.0;;], 0.5, 1:1, -0.5)], 0)
        rng, outcomes = Xoshiro(11), Int[]
        a², σ² = alpha(s, s.tmin)^2, sigma(s, s.tmin)^2
        for _ in 1:24
            fs = [factor([0.0;;], exp(-7rand(rng)), 1:1, 0.05 + rand(rng)), factor([0.0;;], 1.0, 1:1), factor([0.0;;], exp(-2rand(rng)), 1:1, -0.5rand(rng))]
            ρ = rand(rng, (0, 0, 5))
            Λ = sum(f.β / f.s^2 for f in fs) + ρ^2
            B, L = sum(f.β for f in fs), sum(f.β * σ² / (a² * f.s^2 + σ²) for f in fs)
            drawn = L * a² / σ² / (1 - L / B)^2 + ρ^2                    # the precision of the denoised estimates of the noised relations
            Z = try run_(fs, ρ) catch e; e isa ArgumentError || rethrow(); nothing end
            if Z === nothing
                @test Λ <= 0 || abs(Λ / drawn - 1) > 0.05
            else
                @test Λ > 0
                @test std(vec(Z)) ≈ 1 / sqrt(max(Λ, 0)) rtol = 0.15
            end
            push!(outcomes, Z === nothing ? (Λ <= 0 ? 1 : 2) : 3)
        end
        @test sort(unique(outcomes)) == [1, 2, 3]                        # all three cases occur
    end
    @testset "nesting changes nothing" begin
        (m, ps, st), (k, qs, tt) = relation([-1.0 1; 0 0.5], 0.3, [0.4, 0.6]), relation([0.0 1; 1 0], 0.5, [0.5, 0.5])
        draw(m, ps, st) = first(implicit_sample(m, T[0.3, 0], T[2, 0], ps, st; n = 50, steps = 60, twisted = true, rng = Xoshiro(7)))
        flat = draw(ProductRelation(m, k, k; weights = [1, 0.5, 0.5]), (ps, qs, qs), (st, tt, tt))
        @test draw(ProductRelation(m, ProductRelation(k, k; weights = [0.5, 0.5])), (ps, (qs, qs)), (st, (tt, tt))) ≈ flat
    end
end
