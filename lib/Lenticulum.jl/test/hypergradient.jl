# L9: how an outer objective depends on hyperparameters through a fit. Oracle: the fit repeated at λ ± h by Newton's method on the free energy, which shares only the inference.
using Test, LuxCore, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, Random, ADTypes, DifferentiationInterface, ForwardDiff

# A mixture of two regressions y = a_k x + c_k + noise
function hy_graph(x, y; freeze = ())
    b = GraphBuilder()
    for i in eachindex(x)
        r(s) = replica_name(s, i)
        variable!(b, r(:x), 1); variable!(b, r(:y), 1); variable!(b, r(:k), 2)
        factor!(b, r(:dx), DataFactor(:x, [x[i]])); connect!(b, r(:dx), :x, r(:x); direction = Emitting())
        factor!(b, r(:dy), DataFactor(:y, [y[i]])); connect!(b, r(:dy), :y, r(:y); direction = Emitting())
        factor!(b, r(:reg), RegimeFactor((y = 1, x = 1), 2, 1; learn_noise = true, output = :y); params = :reg, freeze)
        connect!(b, r(:reg), :y, r(:y)); connect!(b, r(:reg), :x, r(:x)); connect!(b, r(:reg), :k, r(:k))
    end
    return build(b)
end
hy_ps(N, a, c, logw, logσ) = merge(NamedTuple(s => NamedTuple() for i in 1:N for s in (replica_name(:dx, i), replica_name(:dy, i))),
    (reg = (A = (x = reshape(-a, 1, 1, 2),), b = reshape(c, 1, 2), logw = logw, L = reshape(logσ, 1, 1, 2)),))
hy_schedule(g) = SequentialSchedule(all_tasks(g))
function hy_energy(g, ps)
    s = MessageStore(g); for _ in 1:3; sweep!(s, g, hy_schedule(g), ps, NamedTuple()); end
    return first(scalar_free_energy(s, g, ps, NamedTuple()))
end
hy_flat(ps) = [vec(ps.reg.A.x); vec(ps.reg.b); ps.reg.logw; vec(ps.reg.L)]
hy_tree(θ, N) = hy_ps(N, -θ[1:2], θ[3:4], θ[5:6], θ[7:8])
function hy_fit(F, θ, active = eachindex(θ))                                    # Newton with halved steps, minimum-norm along what F does not determine
    for _ in 1:100
        f(u) = (full = Vector{eltype(u)}(θ); full[active] .= u; F(full)); u = θ[active]
        G = ForwardDiff.gradient(f, u); e = eigen(Symmetric(ForwardDiff.hessian(f, u))); keep = abs.(e.values) .> 1e-9 * maximum(abs, e.values)
        d = -e.vectors[:, keep] * ((e.vectors[:, keep]' * G) ./ abs.(e.values[keep])); t = min(1.0, 0.5 / norm(d))                       # a long step can end where one line fits a single point
        while !(f(u + t * d) <= f(u) + 1e-10) && t > 1e-6; t /= 2; end
        θ = copy(θ); θ[active] .+= t * d; norm(d) < 1e-11 && break
    end
    return θ
end
function hy_data(rng, N)
    x = 6 .* rand(rng, N) .- 3; k = rand(rng, 1:2, N)
    return x, [1.2, -0.9][k] .* x .+ [0.1, 0.6][k] .+ [0.3, 0.4][k] .* randn(rng, N)
end

@testset "hypergradient against repeated fits (random)" begin
    for seed in 1:4
        rng = Xoshiro(seed); N = 24; x, y = hy_data(rng, N); xv, yv = hy_data(rng, 10)
        graph(λ) = hy_graph([λ[1]; x[2:end]], [λ[2:4]; y[4:end]]); λ = [x[1]; y[1:3]]              # λ: an input and three of the observations
        # held-out data, one of which also depends on λ, and a penalty of its own
        outer(ps, λ) = hy_energy(hy_graph(xv, [λ[2]; yv[2:end]]), merge(NamedTuple(s => NamedTuple() for i in 1:10 for s in (replica_name(:dx, i), replica_name(:dy, i))), (; ps.reg))) + λ[2]^2
        fit(λ, θ) = hy_fit(θ -> hy_energy(graph(λ), hy_tree(θ, N)), θ)
        θ = fit(λ, [-1.0, 1.0, 0.0, 0.5, 0.0, 0.0, log(0.4), log(0.4)]); sch = hy_schedule(graph(λ)); h = 1e-4
        both(λ) = (t = fit(λ, θ); (t, outer(hy_tree(t, N), λ))); ends = [(both(λ + h * (1:4 .== i)), both(λ - h * (1:4 .== i))) for i in 1:4]
        r = hypergradient(graph, hy_tree(θ, N), λ; outer, schedule = sch, ad = AutoForwardDiff())
        @test r.gradient ≈ [(p[2] - m[2]) / 2h for (p, m) in ends] rtol = 1e-5
        # the response, apart from the constant in the logits
        gauge(R) = (R = copy(R); R[5:6, :] .-= sum(R[5:6, :]; dims = 1) ./ 2; R)
        @test gauge(r.response) ≈ gauge(stack([(p[1] - m[1]) / 2h for (p, m) in ends])) rtol = 1e-5
        @test r.step < 1e-9
        if seed == 1
            @test hypergradient(graph, hy_tree(θ, N), λ; outer, schedule = sch, tol = 1e-4).gradient ≈ r.gradient rtol = 1e-3                 # by differences
            # what the parameters do matters: the direct derivative alone is another number
            direct = ForwardDiff.gradient(λ -> outer(hy_tree(θ, N), λ), λ); @test norm(direct - r.gradient) > 0.05 * norm(r.gradient)
        end
    end
end

@testset "frozen parameters as hyperparameters, and refusals" begin
    rng = Xoshiro(7); N = 24; x, y = hy_data(rng, N); g = hy_graph(x, y; freeze = ((:L,),)); free = 1:6
    held(λ) = (g, hy_ps(N, zeros(2), zeros(2), zeros(2), λ)); outer(ps, λ) = sum(abs2, ps.reg.A.x) + ps.reg.b[1] + sum(ps.reg.L)
    fit(λ, θ) = hy_fit(θ -> hy_energy(g, hy_tree(θ, N)), [θ[free]; λ], free); λ = [log(0.35), log(0.45)]
    θ = fit(λ, [-1.0, 1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]); h = 1e-4; sch = hy_schedule(g); F(λ) = outer(hy_tree(fit(λ, θ), N), λ)
    r = hypergradient(held, hy_tree(θ, N), λ; outer, schedule = sch, ad = AutoForwardDiff())
    @test size(r.response) == (6, 2)
    @test r.gradient ≈ [(F(λ + h * (1:2 .== i)) - F(λ - h * (1:2 .== i))) / 2h for i in 1:2] rtol = 1e-5
    go(ps = hy_tree(θ, N); kw...) = hypergradient(held, ps, λ; outer, schedule = sch, ad = AutoForwardDiff(), kw...)
    @test_throws "not at the minimum" go(hy_tree(θ + [1e-3; zeros(7)], N))
    @test_throws "not a minimum" go(hy_tree([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, λ...], N))                                          # two equal lines: a saddle
    @test_throws "does not determine" go(; outer = (ps, λ) -> ps.reg.logw[1])                                                       # a logit alone has no meaning
    @test_throws "no learned parameters" hypergradient(λ -> hy_graph(x, y; freeze = :all), hy_tree(θ, N), λ; outer, schedule = sch)
    @test_throws "not converged" go(; maxsweeps = 1)
end

@testset "the prior of a latent variable: a closed form" begin
    # y_i = A z_i + b + N(0, R) with z_i ~ N(μ, v): the data determine Aμ + b and √v A, so dA/d log v = −A/2, db/dμ = −A and db/d log v = Aμ/2
    rng = Xoshiro(3); N = 30; Y = [1.5, -0.7] .* randn(rng, 1, N) .+ [0.3, -1.0] .+ 0.4 .* randn(rng, 2, N)
    function graph(λ)
        b = GraphBuilder()
        for i in 1:N
            r(s) = replica_name(s, i); variable!(b, r(:z), 1); variable!(b, r(:y), 2)
            factor!(b, r(:pz), GaussianPrior(:z, [λ[1]], [exp(λ[2]);;])); connect!(b, r(:pz), :z, r(:z))
            factor!(b, r(:rel), GaussianFactor(1 => 2; noise = 0.16, channels = (:z, :y)); params = :rel); connect!(b, r(:rel), :z, r(:z)); connect!(b, r(:rel), :y, r(:y))
            factor!(b, r(:dy), DataFactor(:y, Y[:, i])); connect!(b, r(:dy), :y, r(:y); direction = Emitting())
        end
        return build(b)
    end
    λ = [0.4, log(0.7)]; g = graph(λ); ps, _ = LuxCore.setup(rng, g); tree(θ) = merge(ps, (; rel = (; A = reshape(θ[1:2], 2, 1), b = θ[3:4]))); @test keys(ps.rel) == (:A, :b)
    # the fit in closed form: probabilistic principal components with fixed noise
    m = vec(sum(Y; dims = 2)) / N; e = eigen(Symmetric((Y .- m) * (Y .- m)' / N)); A = sqrt((e.values[2] - 0.16) / exp(λ[2])) * e.vectors[:, 2]; θ = [A; m - A * λ[1]]
    outer(ps, λ) = ps.rel.A[1]^3 + 2ps.rel.b[2] * λ[1]
    r = hypergradient(graph, tree(θ), λ; outer, schedule = hy_schedule(g), ad = AutoForwardDiff())
    R = [zeros(2) -A/2; -A A*λ[1]/2]; @test r.response ≈ R rtol = 1e-8
    @test r.gradient ≈ R' * [3A[1]^2, 0, 0, 2λ[1]] + [2θ[4], 0] rtol = 1e-8
end

@testset "a ring: the message fixed point of a graph with a loop" begin
    # z_{i+1} = a z_i + c + noise around a ring of four, with a prior on each z; F is the Bethe energy, and its minimum over (a, c) depends on the prior means and variance, and on
    # the noise, a frozen parameter, which also reaches it through the messages from one relation to the next
    for seed in 1:3
        rng = Xoshiro(seed); K = 4
        function ring(λ)
            b = GraphBuilder(); z(i) = replica_name(:z, mod1(i, K))
            for i in 1:K; variable!(b, z(i), 1); end
            for i in 1:K
                p = replica_name(:p, i); factor!(b, p, GaussianPrior(:z, [λ[i]], [exp(λ[K+1]);;])); connect!(b, p, :z, z(i))
                r = replica_name(:r, i); factor!(b, r, GaussianFactor(1 => 1; noise = 0.5, learn_noise = true, channels = (:u, :v)); params = :rel, freeze = ((:noise,),))
                connect!(b, r, :u, z(i)); connect!(b, r, :v, z(i + 1))
            end
            return build(b)
        end
        λ = [randn(rng, K); log(0.3); log(2.0)]; g = ring(λ); ps, _ = LuxCore.setup(rng, g); sch = hy_schedule(g)
        tree(θ, λ) = merge(ps, (; rel = (; A = reshape(θ[1:1], 1, 1), b = θ[2:2], noise = map(_ -> λ[K+2:K+2], ps.rel.noise))))
        F(λ) = θ -> (g = ring(λ); s = MessageStore(g); p = tree(θ, λ); for _ in 1:80; sweep!(s, g, sch, p, NamedTuple()); end; first(scalar_free_energy(s, g, p, NamedTuple())))
        outer(ps, λ) = ps.rel.A[1]^2 + 3ps.rel.b[1] * λ[2]; θ = hy_fit(F(λ), [0.1, 0.0]); h = 1e-4; o(λ) = outer(tree(hy_fit(F(λ), θ), λ), λ)
        go(sch) = hypergradient(λ -> (ring(λ), tree(zeros(eltype(λ), 2), λ)), tree(θ, λ), λ; outer, schedule = sch, ad = AutoForwardDiff()).gradient
        G = go(sch); @test G ≈ [(o(λ + h * (1:K+2 .== i)) - o(λ - h * (1:K+2 .== i))) / 2h for i in 1:K+2] rtol = 1e-5
        @test abs(G[K+2]) > 1e-3 * norm(G)
        @test G ≈ go(SequentialSchedule(repeat(all_tasks(g), 50))) rtol = 1e-12                          # the derivatives of the messages have converged too
    end
end

@testset "second derivatives of an entropy at a probability of nearly zero" begin
    # the second derivative of log is −1/p², which overflowed for p < 1e-154: a point some 26 standard deviations from the other line
    for T in (Float64, Float32), l in T[-0.5, -20, -60, -90, -200, -360, -720, -Inf]
        f(t) = LenticulumCore._plogp(exp(l + t)); d1(t) = ForwardDiff.derivative(f, t); d2 = ForwardDiff.derivative(d1, zero(T)); p, L = exp(big(l)), l == -Inf ? big(0.0) : big(l)
        @test f(zero(T)) isa T && d2 isa T
        for (a, b) in ((f(zero(T)), p * L), (d1(zero(T)), p * (L + 1)), (d2, p * (L + 2))); @test abs(a - b) <= 8eps(T) * abs(b) + 1000 * sqrt(floatmin(T)); end
    end
    # the free energy of one point against −log Σ_k w_k N(y; a_k x + c_k, σ_k²), which it equals at the minimum over the beliefs
    for d in (1.0, 5.0, 8.0, 20.0)
        θ = [-1.2, 0.8, 0.1, 0.4, 0.1, -0.2, -1.5, -1.5]; x = d; y = 1.2 * d + 0.3
        nll(θ) = (l = [θ[4+k] - θ[6+k] - (y + θ[k] * x - θ[2+k])^2 * exp(-2θ[6+k]) / 2 for k in 1:2]; m = maximum(l); w = maximum(θ[5:6]);
            -(m + log(sum(exp.(l .- m)))) + w + log(sum(exp.(θ[5:6] .- w))) + log(2pi) / 2)
        g = hy_graph([x], [y]); F(θ) = hy_energy(g, hy_tree(θ, 1))
        @test F(θ) ≈ nll(θ) rtol = 1e-9
        @test ForwardDiff.gradient(F, θ) ≈ ForwardDiff.gradient(nll, θ) rtol = 1e-8
        @test ForwardDiff.hessian(F, θ) ≈ ForwardDiff.hessian(nll, θ) rtol = 1e-8
    end
end
