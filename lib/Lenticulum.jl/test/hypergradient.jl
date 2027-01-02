# L9: how an outer objective depends on hyperparameters through a fit. Oracle: the fit repeated at λ ± h by Newton's method on the free energy, which shares only the inference.
using Test, LuxCore, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, Random, ADTypes, DifferentiationInterface, ForwardDiff, Zygote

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
        # by differences, on every seed: the zero eigenvalue of the logits has another rounding in each, and on each kind of processor (LP-124, 93)
        q = hypergradient(graph, hy_tree(θ, N), λ; outer, schedule = sch, tol = 1e-4)
        @test q.gradient ≈ r.gradient rtol = 1e-5
        @test q.response ≈ r.response rtol = 1e-5
        if seed == 1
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
    # the same by differences (LP-124, 93)
    diff(ps = hy_tree(θ, N); kw...) = go(ps; ad = nothing, tol = 1e-4, kw...)
    @test diff().gradient ≈ r.gradient rtol = 1e-5
    @test_throws "not at the minimum" diff(hy_tree(θ + [1e-2; zeros(7)], N))
    line = [x ones(N)] \ y                                                                                                         # two equal lines; at the slope 0 a difference would leave the graph's domain
    @test_throws "not a minimum" diff(hy_tree([line[1], line[1], line[2], line[2], 0.0, 0.0, λ...], N))
    @test_throws "does not determine" diff(; outer = (ps, λ) -> ps.reg.logw[1])
    @test_throws "not converged" diff(; maxsweeps = 1)
    @test_throws "inaccurate" diff(; ε = 1e-10)                                                                                     # steps in which rounding is all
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

# LP-124, 81 to 87. Relations y = A x + b + N(0, σ²) with A frozen and x, y observed
function hy_line(; x, y, T = Float64, freeze = ((:A,),), detach = false, learn_noise = false, name = :f, b = GraphBuilder())
    n(s) = Symbol(s, name); variable!(b, n(:x), 1); variable!(b, n(:y), 1)
    factor!(b, n(:dx), DataFactor(:x, [x])); connect!(b, n(:dx), :x, n(:x); direction = Emitting(), detach)
    factor!(b, n(:dy), DataFactor(:y, [y])); connect!(b, n(:dy), :y, n(:y); direction = Emitting())
    factor!(b, name, GaussianFactor(1 => 1; noise = T(1), learn_noise, channels = (:x, :y)); freeze); connect!(b, name, :x, n(:x)); connect!(b, name, :y, n(:y))
    return b
end
hy_theta(T, A, b) = (A = T[A;;], b = T[b])
hy_only(ps, g) = merge(NamedTuple(k => NamedTuple() for k in unique(f.params for f in g.factors)), ps)

@testset "LP-124, 81: the parameters in any order" begin
    graph(λ) = build(hy_line(; x = 0.5 * λ[1], y = 2λ[1], name = :f2, b = hy_line(; x = 0.0, y = λ[1], name = :f1))); g = graph([0.7])
    f1, f2 = hy_theta(Float64, 1, 0.7), hy_theta(Float64, 1, 1.05); outer(ps, λ) = ps.f1.b[1] + 10ps.f2.b[1]
    for (ps, R) in ((hy_only((; f1, f2), g), [1, 1.5]), (merge((; f2, f1), hy_only((;), g), (; f2, f1)), [1.5, 1])), ad in (nothing, AutoForwardDiff())
        r = hypergradient(graph, ps, [0.7]; outer, schedule = hy_schedule(g), ad)
        @test r.gradient ≈ [16] rtol = 1e-3
        @test vec(r.response) ≈ R rtol = 1e-3
    end
end

@testset "LP-124, 82: a slope where there is no curvature" begin
    # the point lies on the line, so the free energy falls with log σ for ever
    graph(λ) = build(hy_line(; x = 0.0, y = 0.0, learn_noise = true, freeze = ((:A,), (:b,)))); g = graph([1.0]); ps, _ = LuxCore.setup(Xoshiro(1), g)
    ps = merge(ps, (; f = merge(ps.f, hy_theta(Float64, 1, 0))))
    for ad in (nothing, AutoForwardDiff())
        @test_throws "without curvature" hypergradient(graph, ps, [1.0]; outer = (ps, λ) -> λ[1], schedule = hy_schedule(g), ad)
    end
end

@testset "LP-124, 83: Float32" begin
    graph(λ) = build(hy_line(; x = 0f0, y = λ[1], T = Float32)); g = graph([1f0]); ps = hy_only((; f = hy_theta(Float32, 1, 1)), g); outer(ps, λ) = ps.f.b[1]
    @test_throws "need Float64" hypergradient(graph, ps, [1f0]; outer, schedule = hy_schedule(g))
    r = hypergradient(graph, ps, [1f0]; outer, schedule = hy_schedule(g), ad = AutoForwardDiff()); @test r.gradient ≈ [1] && eltype(r.gradient) === Float32
    # a mixture in Float32, with the free constant of the logits, against Float64
    rng = Xoshiro(2); N = 24; x, y = hy_data(rng, N); θ = hy_fit(θ -> hy_energy(hy_graph(x, y), hy_tree(θ, N)), [-1.0, 1.0, 0.0, 0.5, 0.0, 0.0, log(0.4), log(0.4)])
    function go(T)
        X, Y = T.(x), T.(y); graph(λ) = hy_graph(X, [λ; Y[3:end]])
        return hypergradient(graph, hy_tree(T.(θ), N), Y[1:2]; outer = (ps, λ) -> sum(abs2, ps.reg.A.x) + ps.reg.b[1], schedule = hy_schedule(graph(Y[1:2])), ad = AutoForwardDiff(), tol = 1e-4).gradient
    end
    G = go(Float32); @test eltype(G) === Float32 && isapprox(G, go(Float64); rtol = 1e-3)
end

@testset "LP-124, 84: what stops a derivative" begin
    # b = y − A x: the response to x = λ is −A
    graph(λ) = build(hy_line(; x = λ[1], y = 0.0, detach = true)); g = graph([0.3]); ps = hy_only((; f = hy_theta(Float64, 1, -0.3)), g); outer(ps, λ) = ps.f.b[1]
    @test hypergradient(graph, ps, [0.3]; outer, schedule = hy_schedule(g), ad = AutoForwardDiff()).gradient ≈ [-1]
    @test hypergradient(graph, ps, [0.3]; outer, schedule = hy_schedule(g)).gradient ≈ [-1] rtol = 1e-3
    function through(λ)
        b = GraphBuilder(); foreach(v -> variable!(b, v, 1), (:u, :x, :y))
        factor!(b, :du, DataFactor(:x, [λ[1]])); connect!(b, :du, :x, :u; direction = Emitting())
        factor!(b, :ste, StraightThroughFactor(identity, x -> 2x)); connect!(b, :ste, :x, :u; direction = Absorbing()); connect!(b, :ste, :y, :x; direction = Emitting())
        factor!(b, :dy, DataFactor(:y, [0.0])); connect!(b, :dy, :y, :y; direction = Emitting())
        factor!(b, :f, GaussianFactor(1 => 1; noise = 1.0, channels = (:x, :y)); freeze = ((:A,),)); connect!(b, :f, :x, :x); connect!(b, :f, :y, :y)
        return build(b)
    end
    g = through([0.3])
    @test_throws "StraightThroughFactor" hypergradient(through, hy_only((; f = hy_theta(Float64, 1, -0.3)), g), [0.3]; outer, schedule = hy_schedule(g), ad = AutoForwardDiff())
end

@testset "LP-124, 85: derivatives that converge after the messages" begin
    # a ring of relations z_{i+1} = 0.95 z_i + N(0, 1) and weak priors with the means λ: at λ = 0 and b = 0 all means are zero at once, their derivatives are not
    K = 4; function ring(λ)
        b = GraphBuilder(); z(i) = replica_name(:z, mod1(i, K)); foreach(i -> variable!(b, z(i), 1), 1:K)
        for i in 1:K
            p, r = replica_name(:p, i), replica_name(:r, i)
            factor!(b, p, GaussianPrior(:z, [λ[1] * i], [100.0;;])); connect!(b, p, :z, z(i))
            factor!(b, r, GaussianFactor(1 => 1; noise = 1.0, channels = (:u, :v)); params = :rel, freeze = ((:A,),)); connect!(b, r, :u, z(i)); connect!(b, r, :v, z(i + 1))
        end
        return build(b)
    end
    g = ring([0.0]); tree(b) = hy_only((; rel = (A = [0.95;;], b = [b])), g); sch = SequentialSchedule(all_tasks(g)); outer(ps, λ) = ps.rel.b[1]
    # the exact joint has the same means as a converged loop, and F is quadratic in (b, λ); its minimum over b by Newton with 5000 sweeps
    slope(b, λ) = (h = ring([λ]); s = MessageStore(h); for _ in 1:5000; sweep!(s, h, sch, tree(b), NamedTuple()); end; free_energy_gradient(s, h, tree(b), NamedTuple(); ad = AutoForwardDiff()).rel.b[1])
    want = -(slope(0.0, 1.0) - slope(0.0, 0.0)) / (slope(1.0, 0.0) - slope(0.0, 0.0))
    @test hypergradient(ring, tree(0.0), [0.0]; outer, schedule = sch, ad = AutoForwardDiff()).gradient ≈ [want] rtol = 1e-7
    @test hypergradient(ring, tree(0.0), [0.0]; outer, schedule = sch, ad = AutoForwardDiff(), damping = 0.3, maxsweeps = 5000).gradient ≈ [want] rtol = 1e-7
end

# x ← ρ x + λ, sent by a factor whose input and output are the same variable
struct HyLoop <: LenticulumCore.AbstractLenticulumFactor; ρ::Float64; end
LenticulumCore.channels(::HyLoop) = (LenticulumCore.Channel(:lam, 1), LenticulumCore.Channel(:in, 1), LenticulumCore.Channel(:out, 1))
LenticulumCore.supports_polarity(::HyLoop, p::LenticulumCore.Polarity) = keys(p.assignment) == (:lam, :in, :out) && p.assignment.lam isa LenticulumCore.Observed && p.assignment.out isa LenticulumCore.Unobserved
LenticulumCore.islearnable(::HyLoop) = false
Mycelium.factor_message(f::HyLoop, ::Symbol, pol, inputs, prior, ps, st) =
    (LenticulumCore.DiracBelief(Mycelium.point(inputs[:lam]) .+ (haskey(inputs, :in) ? f.ρ .* Mycelium.point(inputs[:in]) : [0.0])), st)
Mycelium.local_free_energy(::HyLoop, beliefs, ps, st) = (0.0, st)

@testset "LP-124, 85: messages that stand still while their derivatives grow" begin
    function graph(λ)
        b = GraphBuilder(); foreach(v -> variable!(b, v, 1), (:l, :x, :y))
        factor!(b, :dl, DataFactor(:x, [λ[1]])); connect!(b, :dl, :x, :l; direction = Emitting())
        factor!(b, :loop, HyLoop(0.99)); connect!(b, :loop, :lam, :l; direction = Absorbing()); connect!(b, :loop, :in, :x; direction = Absorbing()); connect!(b, :loop, :out, :x; direction = Emitting())
        factor!(b, :dy, DataFactor(:y, [0.0])); connect!(b, :dy, :y, :y; direction = Emitting())
        factor!(b, :f, GaussianFactor(1 => 1; noise = 1.0, channels = (:x, :y)); freeze = ((:A,),)); connect!(b, :f, :x, :x; direction = Absorbing()); connect!(b, :f, :y, :y)
        return build(b)
    end
    g = graph([0.0]); ps = hy_only((; f = hy_theta(Float64, 1, 0)), g); go(; kw...) = hypergradient(graph, ps, [0.0]; outer = (ps, λ) -> ps.f.b[1], schedule = hy_schedule(g), ad = AutoForwardDiff(), kw...)
    @test go(; maxsweeps = 10_000).gradient ≈ [-100] rtol = 1e-10
    @test_throws "derivatives of the messages have not converged" go(; maxsweeps = 100)
end

@testset "LP-124, 86: one scale for all" begin
    # A free along A·0: x = 0, so the data determine b alone, and an outer slope along A of any size has no answer
    graph(λ) = build(hy_line(; x = 0.0, y = λ[1], freeze = ())); g = graph([1.0]); ps = hy_only((; f = hy_theta(Float64, 1, 1)), g); go(outer, ps = ps) = hypergradient(graph, ps, [1.0]; outer, schedule = hy_schedule(g), ad = AutoForwardDiff())
    @test go((ps, λ) -> ps.f.b[1]).gradient ≈ [1]
    @test_throws "does not determine" go((ps, λ) -> ps.f.b[1] + 1e-5 * ps.f.A[1])
    # a large parameter beside a small one that is not at its minimum
    both(λ) = build(hy_line(; x = 0.0, y = λ[1], name = :f2, b = hy_line(; x = 0.0, y = 1e6, name = :f1))); h = both([1.0])
    at(b) = hy_only((f1 = hy_theta(Float64, 1, 1e6), f2 = hy_theta(Float64, 1, b)), h); run(b) = hypergradient(both, at(b), [1.0]; outer = (ps, λ) -> ps.f2.b[1], schedule = hy_schedule(h), ad = AutoForwardDiff())
    @test run(1.0).gradient ≈ [1]
    @test_throws "not at the minimum" run(1.1)
end

@testset "LP-124, 87: p log p at zero" begin
    for T in (Float32, Float64, BigFloat)
        f = LenticulumCore._plogp; want = log(16 * sqrt(floatmin(T)))
        @test f(zero(T)) === zero(T) || f(zero(T)) == 0
        @test ForwardDiff.derivative(f, zero(T)) ≈ want
        @test only(Zygote.gradient(f, zero(T))) ≈ want
        @test only(only(Zygote.gradient(p -> sum(f.(p)), [zero(T)]))) ≈ want
        for p in (nextfloat(zero(T)), floatmin(T), sqrt(floatmin(T)), 16sqrt(floatmin(T)), 17sqrt(floatmin(T))); @test isfinite(ForwardDiff.derivative(t -> ForwardDiff.derivative(f, t), p)); end
    end
    # the entropy of a Poisson variable at a tiny rate: H = λ(1 − log λ) + O(λ²), so with z = log λ all derivatives are of the size of λ
    H(z) = Lenticulum._poisson_entropy(z); d2(z) = ForwardDiff.derivative(t -> ForwardDiff.derivative(H, t), z)
    @test d2(-30.0) ≈ exp(-30) * (30 - 1) rtol = 1e-8
    @test abs(d2(-400.0)) < 1e-150 && abs(d2(-50f0)) < 1f-15
end

@testset "LP-124, 88 to 90: parameters of different curvature, a weak hyperparameter, integers" begin
    # two independent intercepts with the curvatures 1 and 1/v: the second is λ
    for (T, v) in ((Float32, 1f6), (Float64, 1e6), (Float64, 1e9))
        graph(λ) = (b = GraphBuilder(); for (s, y, w) in ((:f1, zero(λ[1]), one(T)), (:f2, λ[1], v))
            n(c) = Symbol(c, s); variable!(b, n(:x), 1); variable!(b, n(:y), 1)
            factor!(b, n(:dx), DataFactor(:x, T[0])); connect!(b, n(:dx), :x, n(:x); direction = Emitting())
            factor!(b, n(:dy), DataFactor(:y, [y])); connect!(b, n(:dy), :y, n(:y); direction = Emitting())
            factor!(b, s, GaussianFactor(1 => 1; noise = w, channels = (:x, :y)); freeze = ((:A,),)); connect!(b, s, :x, n(:x)); connect!(b, s, :y, n(:y))
        end; build(b))
        g = graph(T[1]); ps = hy_only((f1 = hy_theta(T, 1, 0), f2 = hy_theta(T, 1, 1)), g)
        r = hypergradient(graph, ps, T[1]; outer = (ps, λ) -> ps.f1.b[1] + 3ps.f2.b[1], schedule = hy_schedule(g), ad = AutoForwardDiff())
        @test r.response ≈ [0; 1;;] && r.gradient ≈ [3] && eltype(r.gradient) == T
    end
    # the loop x ← 0.99x + λ seen through a coefficient a so small that its column is nothing beside the Hessian
    for (T, a) in ((Float32, 1f-8), (Float64, 1e-12))
        function graph(λ)
            b = GraphBuilder(); foreach(v -> variable!(b, v, 1), (:l, :x, :y))
            factor!(b, :dl, DataFactor(:x, [λ[1]])); connect!(b, :dl, :x, :l; direction = Emitting())
            factor!(b, :loop, HyLoop(0.99)); connect!(b, :loop, :lam, :l; direction = Absorbing()); connect!(b, :loop, :in, :x; direction = Absorbing()); connect!(b, :loop, :out, :x; direction = Emitting())
            factor!(b, :dy, DataFactor(:y, T[0])); connect!(b, :dy, :y, :y; direction = Emitting())
            factor!(b, :f, GaussianFactor(1 => 1; noise = T(1), channels = (:x, :y)); freeze = ((:A,),)); connect!(b, :f, :x, :x; direction = Absorbing()); connect!(b, :f, :y, :y)
            return build(b)
        end
        g = graph(T[0]); ps = hy_only((; f = hy_theta(T, a, 0)), g)
        @test hypergradient(graph, ps, T[0]; outer = (ps, λ) -> ps.f.b[1] / a, schedule = hy_schedule(g), ad = AutoForwardDiff(), maxsweeps = 10_000).gradient ≈ [-100] rtol = 1e-5
    end
    # λ of integers
    line(λ) = build(hy_line(; x = 0.0, y = float(λ[1]))); g = line([1]); ps = hy_only((; f = hy_theta(Float64, 1, 1)), g)
    for ad in (AutoForwardDiff(), nothing); @test hypergradient(line, ps, [1]; outer = (ps, λ) -> ps.f.b[1], schedule = hy_schedule(g), ad).gradient ≈ [1]; end
end

# F = θ'Kθ/2 − x θ₁ with K = [1 1−δ; 1−δ 1], whose eigenvalues are δ and 2 − δ, at an observed x
struct HyQuad <: LenticulumCore.AbstractLenticulumFactor; δ::Float64; end
LenticulumCore.channels(::HyQuad) = (LenticulumCore.Channel(:x, 1),)
LenticulumCore.supports_polarity(::HyQuad, p::LenticulumCore.Polarity) = keys(p.assignment) == (:x,)
LenticulumCore.islearnable(::HyQuad) = true
Mycelium.local_free_energy(f::HyQuad, beliefs, ps, st) = (t = ps.t; ((t[1]^2 + t[2]^2) / 2 + (1 - f.δ) * t[1] * t[2] - only(Mycelium.point(beliefs[:x])) * t[1], st))

@testset "LP-124, 93: small curvatures by differences" begin
    graph(δ) = λ -> (b = GraphBuilder(); variable!(b, :x, 1); factor!(b, :d, DataFactor(:x, [λ[1]])); connect!(b, :d, :x, :x; direction = Emitting());
        factor!(b, :q, HyQuad(δ)); connect!(b, :q, :x, :x; direction = Absorbing()); build(b))
    go(δ, ad, outer = (ps, λ) -> ps.q.t[1]) = (g = graph(δ)([0.0]); hypergradient(graph(δ), hy_only((; q = (; t = [0.0, 0.0])), g), [0.0]; outer, schedule = hy_schedule(g), ad))
    for ad in (nothing, AutoForwardDiff())
        for δ in (1e-3, 1e-4); @test go(δ, ad).gradient ≈ [1 / (δ * (2 - δ))] rtol = 1e-2; end               # no direction is taken for a flat one
        for δ in (-1e-3, -1e-4); @test_throws "not a minimum" go(δ, ad); end                                     # and no saddle for rounding
        @test_throws "does not determine" go(0.0, ad)
        @test_throws "without bound" go(0.0, ad, (ps, λ) -> λ[1])
    end
end

# Any free energy F(t, x) of parameters t at an observed x
struct HyFree{F} <: LenticulumCore.AbstractLenticulumFactor; fn::F; end
LenticulumCore.channels(::HyFree) = (LenticulumCore.Channel(:x, 1),)
LenticulumCore.supports_polarity(::HyFree, p::LenticulumCore.Polarity) = keys(p.assignment) == (:x,)
LenticulumCore.islearnable(::HyFree) = true
Mycelium.local_free_energy(f::HyFree, beliefs, ps, st) = (f.fn(ps.t, only(Mycelium.point(beliefs[:x]))), st)

@testset "review L-006 of PR 268: what the error of the differences does not decide" begin
    graph(F) = λ -> (b = GraphBuilder(); variable!(b, :x, 1); factor!(b, :d, DataFactor(:x, [λ[1]])); connect!(b, :d, :x, :x; direction = Emitting());
        factor!(b, :q, HyFree(F)); connect!(b, :q, :x, :x; direction = Absorbing()); build(b))
    go(F, t, ad = nothing; λ = 0.0, outer = (ps, λ) -> ps.q.t[1]) = (g = graph(F)([λ]); hypergradient(graph(F), hy_only((; q = (; t)), g), [λ]; outer, schedule = hy_schedule(g), ad))
    fd = AutoForwardDiff(); q4 = 1 / (24 * (1e-6)^(4 / 3))                                                       # q4·a t⁴ gives the Hessian by differences an error of about a
    # 1b: a saddle of −0.004 beside an error of 6e-4
    saddle(t, x) = t[1]^2 / 2 - 0.002 * t[2]^2 + 6e-4 * q4 * t[2]^4 - x * t[1]
    @test_throws "not a minimum" go(saddle, [0.0, 0.0], fd)
    @test_throws "too inaccurate" go(saddle, [0.0, 0.0])
    # 2a, 2b: a slope of 0.008 along t₂, which F does not determine, of outer or of F with λ
    flat(t, x) = (t[1] - x)^2 / 2 + 9e-4 * q4 * t[1]^4 + 0 * t[2]; tilted(t, x) = flat(t, x) - 0.008 * x * t[2]; o2(ps, λ) = ps.q.t[1] + 0.008 * ps.q.t[2]
    @test_throws "does not determine" go(flat, [0.0, 0.0], fd; outer = o2)
    @test_throws "without bound" go(tilted, [0.0, 0.0], fd)
    for (F, kw) in ((flat, (; outer = o2)), (tilted, (;))); @test_throws "too inaccurate" go(F, [0.0, 0.0]; kw...); end
    # the same slopes with an exact Hessian, and beside a weak curvature of 0.001, where an error of 3e-6 can turn the free direction by as much
    exact(t, x) = (t[1] - x)^2 / 2 + 0 * t[2]
    @test go(exact, [0.0, 0.0]).gradient ≈ [1]
    @test_throws "does not determine" go(exact, [0.0, 0.0]; outer = o2)
    @test_throws "without bound" go((t, x) -> exact(t, x) - 0.008 * x * t[2], [0.0, 0.0])
    weak(t, x) = (u = (t[1] + t[2]) / sqrt(2); v = (t[1] - t[2]) / sqrt(2); (u - x)^2 / 2 + 0.0005 * (v - x)^2 + 3e-6 * q4 * t[1]^4 + 0 * t[3])
    @test go(weak, [0.0, 0.0, 0.0]).gradient ≈ go(weak, [0.0, 0.0, 0.0], fd).gradient rtol = 1e-2
    @test_throws "does not decide" go(weak, [0.0, 0.0, 0.0]; outer = (ps, λ) -> ps.q.t[1] + 0.005 * ps.q.t[3])
    # 3: the rounding of F has the size of F. A small one is no reason to refuse, and a large one is, by its name
    for c in (1e-7, 1e-12); @test go((t, x) -> c / 2 * (t[1] - x)^2, [0.0]).gradient ≈ [1] rtol = 1e-6; end
    for t in ([0.0], [0.0, 0.0]); @test_throws "too inaccurate" go((t, x) -> 1e12 + sum(abs2, t .- x) / 2, t); end
    @test go((t, x) -> 1e12 + sum(abs2, t .- x) / 2, [0.0], fd).gradient ≈ [1]
end

@testset "LP-134, 8 to 10: a weak tilt, BigFloat, the limit on a slope" begin
    graph(F) = λ -> (b = GraphBuilder(); foreach(i -> variable!(b, Symbol(:x, i), 1), 1:2); foreach(i -> (factor!(b, Symbol(:d, i), DataFactor(:x, [λ[i]])); connect!(b, Symbol(:d, i), :x, Symbol(:x, i); direction = Emitting())), 1:2);
        foreach(i -> (factor!(b, Symbol(:q, i), HyFree((t, x) -> F[i](t, x)); params = :q); connect!(b, Symbol(:q, i), :x, Symbol(:x, i); direction = Absorbing())), 1:2); build(b))
    fd = AutoForwardDiff()
    go(F1, F2; λ = [0.0, 0.0], t = [0.0, 0.0], ad = fd, kw...) = (g = graph((F1, F2))(λ); hypergradient(graph((F1, F2)), hy_only((; q = (; t)), g), λ; outer = (ps, λ) -> ps.q.t[1], schedule = hy_schedule(g), ad, kw...))
    none(t, x) = 0 * t[1] * x; strong(t, x) = 1e6 * (t[1] - x)^2 / 2; tilt(t, x) = 1e-6 * x * t[2]
    # 8: the second λ does nothing but tilt F along t₂, for which F has no minimum. Beside the large curvature of t₁ this passed
    @test_throws "without bound" go(strong, tilt)
    @test go(strong, none).response ≈ [1 0; 0 0]
    # a limit: one λ that also moves t₁, twelve orders of magnitude stronger
    @test_broken try go((t, x) -> strong(t, x) + tilt(t, x), none); false catch e; e isa ArgumentError && occursin("without bound", e.msg) end
    # 9
    big_ = (strong, none); for (λ, t) in ((big.([0.0, 0.0]), big.([0.0, 0.0])), ([0.0, 0.0], big.([0.0, 0.0])), (big.([0.0, 0.0]), [0.0, 0.0]))
        if hasmethod(eigen!, Tuple{Symmetric{BigFloat,Matrix{BigFloat}}}); @test go(big_...; λ, t).response ≈ [1 0; 0 0]           # another file of the suite loads GenericLinearAlgebra
        else; @test_throws "GenericLinearAlgebra" go(big_...; λ, t); end
    end
    # 10: a slope of F itself along t₂ is compared with `tol`, in units of F
    slope(c) = (t, x) -> c * t[2] + 0 * x; unit(t, x) = (t[1] - x)^2 / 2
    @test go(unit, slope(1e-7)).response ≈ [1 0; 0 0]
    @test_throws "without curvature" go(unit, slope(1e-5))
    @test_throws "without curvature" go(unit, slope(1e-7); tol = 1e-8)
end
