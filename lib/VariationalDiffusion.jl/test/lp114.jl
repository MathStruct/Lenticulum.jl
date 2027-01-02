const Q43VD = VariationalDiffusion

@testset "LP-114 (Q43): VD-M5 adjacent VP times" begin
    s = VPSDE(βmin = 0.1f0, βmax = 20f0)
    m = ImplicitDiffusion(NoisePredictor(AnalyticEps(s, 1f0), s),
                          Q43VD.FieldNodes([0.1f0], zeros(Float32, 1, 1), [1f0]))
    B(s, t) = BigFloat(s.βmin) * t + (BigFloat(s.βmax) - BigFloat(s.βmin)) * t^2 / 2
    for (sched, t, u) in ((s, 1f0, prevfloat(1f0)), (s, 0.4f0, prevfloat(0.4f0)),
                          (s, 0.01f0, prevfloat(0.01f0)), (SCHED, 0.92, 0.15))
        model = sched === s ? m : ImplicitDiffusion(PRED, m.nodes)
        _, sd, _ = Q43VD._ancestral_parts(model, ones(typeof(t), 1, 1), t, u, PS, ST)
        bt, bu = B(sched, BigFloat(t)), B(sched, BigFloat(u))
        ref = sqrt(-expm1(bu - bt) * expm1(-bu) / expm1(-bt))
        @test sd ≈ ref rtol = 5eps(typeof(t))
    end
end

struct Q43CountingEps <: LuxCore.AbstractLuxLayer end
(::Q43CountingEps)(inp, ps, st) = (2 .* inp[1], (calls = st.calls + 1,))

@testset "LP-114 (Q43): VD-M8 residual state advances" begin
    s = VPSDE(βmin = 0.1f0, βmax = 20f0)
    t = 0.1f0
    m = ImplicitDiffusion(NoisePredictor(Q43CountingEps(), s),
                          Q43VD.FieldNodes([t], zeros(Float32, 2, 1), [1f0]))
    x, ρ, st = Float32[0.2, 0.3], ones(Float32, 2), (calls = 0,)
    ps = NamedTuple()
    ref = x ./ (1 + 2sigma(s, t))
    for method in (:newton, :trust_region), batched in (false, true)
        solve(maxiters) = if batched
            sols, next = implicit_infer_many(m, reshape(x, :, 1), ρ, ps, st; method, maxiters)
            (only(sols), next)
        else
            implicit_infer(m, x, ρ, ps, st; method, maxiters)
        end
        _, initial = solve(0)
        @test initial.calls == 1
        _, one_step = solve(1)
        @test one_step.calls == (method === :newton ? 3 : 2)
        sol, final = solve(20)
        @test sol.z ≈ ref
        @test final.calls > 1
    end
end

@testset "LP-114 (Q43): VD-M13 primal escape and branch derivative" begin
    μ = [1.0 -1.0 0.0 0.0; 0.0 0.0 1.0 -1.0]
    p = MixtureProx(GaussianMixtureEps(SCHED, μ; s = 0.3); maxiters = 250)
    solve(x) = first(proximal(p, x, 0.0, 0.023, (; μ), NamedTuple()))
    x = zeros(2)
    y = solve(x)
    @test norm(y) ≈ 0.1142319828809616 atol = 2e-9
    @test y == solve(x)
    @test ForwardDiff.value.(solve(ForwardDiff.Dual.(x, [1.0, 0.0]))) ≈ y atol = 2eps() rtol = 0
    @test all(isfinite, ForwardDiff.jacobian(solve, x))
    x = [0.02, 0.002]
    h = 1e-5
    basis = Matrix{Float64}(I, 2, 2)
    oracle = hcat([(solve(x + h * d) - solve(x - h * d)) / (2h) for d in eachcol(basis)]...)
    @test ForwardDiff.jacobian(solve, x) ≈ oracle rtol = 1e-5
end

struct Q43NearSingularRelation <: Q43VD.AbstractImplicitRelation end
Q43VD.prior_jacobian(::Q43NearSingularRelation, z, ps, st; coords = :) = [1.0 0.0; 0.0 eps()]

struct Q43NearSingularProx end
Q43VD.prox_jacobian(::Q43NearSingularProx, w, t, λ, ps, st) = [0.0 0.0; 0.0 1 - eps()]

@testset "LP-114 (Q43): VD-L7-negative proximal precision" begin
    μ = zeros(2, 1)
    p = MixtureProx(GaussianMixtureEps(SCHED, μ; s = 0.25))
    @test_throws ArgumentError prox_infer(p, [0.2, 0.3], [-1.0, 0.0], 0.1, (; μ), NamedTuple())
    sol, _ = prox_infer(p, zeros(2), zeros(2), 0.1, (; μ), NamedTuple())
    @test sol.converged && norm(sol.z) < 1e-8
end

@testset "LP-114 (Q43): VD-L7-conditioning proximal adjoint" begin
    w, ρ, b = zeros(2), zeros(2), ones(2)
    ps = st = NamedTuple()
    sol = Q43VD.ImplicitSolution(w, 0.0, 0, true, true)
    @test_throws ArgumentError Q43VD._adjoint_solve(DenseSolve(), Q43NearSingularRelation(), w, ρ, b, ps, st)
    @test_throws ArgumentError prox_pullback(Q43NearSingularProx(), sol, w, ρ, 0.1, b, ps, st)
end

@testset "LP-114 (Q43): VD-L10 nonnormalizable particle weights" begin
    rng = Xoshiro(1)
    for w in ([-Inf, -Inf], [0.0, NaN])
        @test_throws ArgumentError Q43VD._ess(w)
        @test_throws ArgumentError Q43VD._systematic(rng, w)
    end
    @test Q43VD._ess(log.([1.0, 2.0])) ≈ 9 / 5
    @test Q43VD._ess([-Inf, 0.0]) == 1
    @test Q43VD._systematic(rng, [-Inf, 0.0]) == [2, 2]
end

@testset "LP-114 (Q43): VD-M1 Gaussian mixture scale precision" begin
    s = VPSDE(βmin = 0.1f0, βmax = 20f0)
    μ, x, t = zeros(Float32, 2, 1), Float32[0.2, 0.3], 0.1f0
    for (mix, T) in ((GaussianMixtureEps(s, μ), Float32), (GaussianMixtureEps(s, μ; s = 0.05), Float64))
        y, _ = epsilon(NoisePredictor(mix, s), x, t, (; μ), NamedTuple())
        @test typeof(mix.s) === eltype(y) === T
        @test y ≈ sigma(s, t) .* x ./ (alpha(s, t)^2 * T(0.05)^2 + sigma(s, t)^2) rtol = 5eps(Float32)
    end
end

@testset "LP-114 (Q43): VD-M2 schedule-typed training times" begin
    s = VPSDE(βmin = 0.1f0, βmax = 20f0)
    bp = NoisePredictor(Q43CountingEps(), s; blocks = [[1], [2]])
    draw(u) = s.tmin + (1f0 - s.tmin) * u
    @test sample_time(Xoshiro(4), s) === draw(rand(Xoshiro(4), Float32))
    times = block_times(Xoshiro(4), bp, 3)
    @test eltype(times) === Float32
    @test times == draw.(rand(Xoshiro(4), Float32, 2, 3))
end

function q43_float32_problem()
    s = VPSDE(βmin = 0.1f0, βmax = 20f0)
    μ = zeros(Float32, 2, 1)
    pred = NoisePredictor(GaussianMixtureEps(s, μ; s = 0.05f0), s)
    nodes = Q43VD.FieldNodes([0.1f0], zeros(Float32, 2, 1), [1f0])
    f = DiffusionFactor((x = 1, y = 1), pred; prox = ImplicitProx(nodes; λ = 1f0))
    return f, ImplicitDiffusion(pred, nodes), (; μ), NamedTuple()
end

@testset "LP-114 (Q43): VD-M6-bound Float32 estimate" begin
    f, _, ps, st = q43_float32_problem()
    x, ts = Float32[0.2, 0.3], Float32[0.1, 0.5]
    estimate(x, ts) = first(LenticulumCore.estimate_free_energy_upper_bound(f, x, ps, st;
        times = ts, nsamples = 3, rng = Xoshiro(1)))
    r = estimate(x, ts)
    @test r.value isa Float32
    @test r.standard_error isa Float32
    @test estimate(x, Float64.(ts)).value isa Float64
end

@testset "LP-114 (Q43): VD-M6-precision explicit precision types" begin
    f, _, _, _ = q43_float32_problem()
    channels = (x = Latent(), y = Observed())
    ρ, hard = precision_vector(f, Polarity(channels, (x = 0.35f0, y = Inf32)))
    @test ρ == Float32[0.35, 0] && eltype(ρ) === Float32
    @test hard == [false, true]
    @test eltype(first(precision_vector(f, Polarity(channels, (x = 0.35, y = Inf32))))) === Float64
end

@testset "LP-114 (Q43): VD-M6-pullback factor seed types" begin
    f, _, ps, st = q43_float32_problem()
    p = Polarity((x = Observed(), y = Unobserved()), (x = Inf32, y = 1f0))
    b(seed) = implicit_factor_pullback(f, p, (x = DiracBelief(0f0),), nothing, (y = seed,), ps, st)
    plain = b(1f0)
    @test eltype(plain.inputs.x) === eltype(plain.ps.μ) === Float32
    dual = b(ForwardDiff.Dual(1f0, 1f0))
    @test only(ForwardDiff.partials(dual.ps.μ[2])) ≈ plain.ps.μ[2]
end

@testset "LP-114 (Q43): VD-M6-sample Float32 reverse chain" begin
    _, m, ps, st = q43_float32_problem()
    z = Float32[0.2, 0.3]
    for T in (1f0, 1.0), smc in (false, true)
        X, _ = implicit_sample(m, z, Float32[Inf, 0], ps, st; T, smc, n = 2,
                               steps = 2, rng = Xoshiro(1))
        @test eltype(X) === typeof(T)
        @test all(==(z[1]), X[1, :])
    end
end

@testset "LP-114 (Q43): VD-M6-state typed point assignment" begin
    f, _, _, _ = q43_float32_problem()
    x = 0.2f0
    r = assemble_state(f, (x = DiracBelief(x),), nothing)
    @test r == Float32[x, 0] && eltype(r) === Float32
    d = ForwardDiff.Dual(x, 1f0)
    r = assemble_state(f, (x = DiracBelief(d),), nothing)
    @test isequal(r, [d, zero(d)])
end

@testset "LP-114 (Q43): VD-L4 hard-clamp seed types" begin
    _, m, ps, st = q43_float32_problem()
    x = Float32[0.2, 0.3]
    sol = Q43VD.ImplicitSolution(x, 0f0, 0, true, true)
    for seed in (Float64[1 + 2.0^-30, 2], ForwardDiff.Dual.(x, 1f0))
        b = implicit_pullback(m, sol, x, fill(Inf32, 2), seed, ps, st)
        @test isequal(b.z₀, seed)
        @test eltype(b.z₀) === eltype(seed)
    end
end

@testset "LP-114 (Q43): VD-M7 promoted Krylov arithmetic" begin
    _, m, ps, st = q43_float32_problem()
    s, t = m.predictor.schedule, only(m.nodes.t)
    x, ρ = Float32[0.2, 0.3], ones(Float32, 2)
    op = Q43VD._free_operators(m, x, ρ, ps, st)
    w = Float64[1 + 2.0^-30, 1]
    result = op.J(w)
    @test eltype(result) === Float64
    @test (result .- w) != (op.J(ones(2)) .- 1)
    g = Float64(sigma(s, t))^2 / (Float64(alpha(s, t))^2 * Float64(m.predictor.model.s)^2 +
                                  Float64(sigma(s, t))^2)
    @test result ≈ (1 + g) .* w rtol = 5eps(Float32)
    dual = op.J(ForwardDiff.Dual.(x, 1f0))
    @test all(d -> only(ForwardDiff.partials(d)) ≈ 1 + g, dual)
    ls = KrylovSolve(lanczos = 2, probes = 2)
    smallest = Q43VD._lambda_min(op.S, op.n, ls, op.T)
    logdet = Q43VD._logdet(op.S, op.n, ls, op.T)
    @test smallest isa Float32
    @test smallest ≈ 1 + g rtol = 5eps(Float32)
    @test logdet isa Float32
    @test logdet ≈ 2log1p(g) rtol = 5eps(Float32)
end

struct Q43ScaleEps <: LuxCore.AbstractLuxLayer end
(::Q43ScaleEps)(inp, ps, st) = (ps.a .* inp[1], st)

@testset "LP-114 (Q43): VD-M12 parameter seed preparation" begin
    s = VPSDE(βmin = 0.1f0, βmax = 20f0)
    x, t, ps, st = Float32[0.2, 0.3], 0.1f0, (a = 1f0,), NamedTuple()
    for ad in (AutoZygote(), AutoForwardDiff(), AutoEnzyme())
        pred = NoisePredictor(Q43ScaleEps(), s; ad)
        for w in (view(Float32[0, 1, 2, 0], 2:3), Float64[1, 2])
            @test epsilon_vjp_params(pred, x, t, ps, st, w).a === 0.8f0
        end
    end
end

struct Q43CubicEps <: LuxCore.AbstractLuxLayer end
(::Q43CubicEps)(inp, ps, st) = (inp[1].^3, st)

@testset "LP-114 (Q43): VD-M15 typed finite differences" begin
    s = VPSDE(βmin = 0.1f0, βmax = 20f0)
    pred = NoisePredictor(Q43CubicEps(), s; input = (x, t) -> (Float32.(x), t))
    X = reshape(Float32[1.1], 1, 1)
    y = only(Q43VD._fd_jvp_input(pred, X, 0.1f0, NamedTuple(), NamedTuple(), ones(Float32, 1, 1)))
    ref = 3Float64(only(X))^2
    @test y isa Float32
    @test y ≈ ref rtol = 5e-5
    p64 = NoisePredictor(Q43CubicEps(), SCHED)
    @test only(epsilon_jacobian(p64, [1.1], 0.1, NamedTuple(), NamedTuple())) ≈ 3 * 1.1^2 rtol = 1e-9
end

@testset "LP-114 (Q43): VD-L1 Gaussian reference sample count and type" begin
    x = reshape(Float32[0.2, 0.3], 2, 1)
    @test_throws r"at least two samples" GaussianReference(x)
    @test GaussianReference(hcat(x, x)).v == fill(1f-4, 2)
    @test eltype(GaussianReference(hcat(x, x)).v) === Float32
    @test eltype(GaussianReference(hcat(x, x); floor = 1e-4).v) === Float64
end

@testset "LP-114 (Q43): VD-L2 round-trip distance sentinels" begin
    _, m, ps, st = q43_float32_problem()
    x = Float32[0.2, 0.3]
    sol = Q43VD.ImplicitSolution(x, 0f0, 0, true, true)
    @test first(round_trip(m, sol, x, zero(x), ps, st)).distance === 0f0
    @test first(round_trip(m, sol, x, Float32[Inf, 0], ps, st; maxiters = 0)).distance === Inf32
end

@testset "LP-114 (Q43): VD-M11-device RED-Diff clamp" begin
    JLArrays.allowscalar(false)
    x = JLArray(Float32[1, 2])
    Q43VD._project!(x, (Bool[true, false], Float32[3, NaN]))
    @test Array(x) == Float32[3, 2]
end

@testset "LP-114 (Q43): VD-M11-int RED-Diff initial iterate" begin
    _, m, ps, st = q43_float32_problem()
    cfg = REDDiff(steps = 1, λ = 0.0)
    x, _ = reddiff_solve(m.predictor, cfg, [1, 2], zero, nothing, ps, st; rng = Xoshiro(1))
    @test x == [1, 2]
    @test eltype(x) === Float64
end

struct Q43ModeEps <: LuxCore.AbstractLuxLayer end
(::Q43ModeEps)(inp, ps, st) = (2 .* inp[1], st)

function Q43VD.epsilon_jvp_input(p::NoisePredictor{Q43ModeEps}, x, t, ps, st, v)
    push!(st.routes, :jvp)
    return invoke(epsilon_jvp_input, Tuple{NoisePredictor,Any,Any,Any,Any,Any}, p, x, t, ps, st, v)
end
function Q43VD.epsilon_vjp_input(p::NoisePredictor{Q43ModeEps}, x, t, ps, st, v)
    push!(st.routes, :vjp)
    return invoke(epsilon_vjp_input, Tuple{NoisePredictor,Any,Any,Any,Any,Any}, p, x, t, ps, st, v)
end

@testset "LP-114 (Q43): VD-M9 batched Jacobian mode" begin
    s, t = SCHED, 0.1
    nodes = Q43VD.FieldNodes([t], zeros(2, 1), [1.0])
    for (ad, route) in ((AutoForwardDiff(), :jvp), (AutoZygote(), :vjp))
        m = ImplicitDiffusion(NoisePredictor(Q43ModeEps(), s; ad), nodes; batched = true)
        st = (routes = Symbol[],)
        J = Q43VD._jacobian_many(m, [0.2 0.5; 0.3 0.6], trues(2), NamedTuple(), st)
        oracle = 2sigma(s, t) * Matrix{Float64}(I, 2, 2)
        @test all(J[:, :, j] ≈ oracle for j in 1:2)
        @test st.routes == [route]
    end
end

struct Q43ColumnEnergy <: LuxCore.AbstractLuxLayer end
function (::Q43ColumnEnergy)(inp, ps, st)
    X = inp[1]
    push!(st.energy_widths, size(X, 2))
    return (sum(abs2, X; dims = 1) ./ 2, st)
end
function Q43VD.epsilon(p::NoisePredictor{<:EnergyNetwork{Q43ColumnEnergy}}, X, t, ps, st)
    return (sigma(p.schedule, t) .* X, st)
end
function Q43VD.epsilon_jvp_input(p::NoisePredictor{<:EnergyNetwork{Q43ColumnEnergy}}, X, t, ps, st, V)
    push!(st.jacobian_widths, size(X, 2))
    return sigma(p.schedule, t) .* V
end

@testset "LP-114 (Q43): VD-M10 score retained roots only" begin
    t = 0.1
    nodes = Q43VD.FieldNodes([t], zeros(1, 1), [1.0])
    m = ImplicitDiffusion(NoisePredictor(EnergyNetwork(Q43ColumnEnergy()), SCHED), nodes; batched = true)
    st = (energy_widths = Int[], jacobian_widths = Int[])
    classes = reshape([-1.0, 0.0, 1.0], 1, :)
    answers, _ = implicit_classify(m, zeros(1, 1), zeros(1), NamedTuple(), st;
                                  label = [1], classes, method = :newton)
    mix = only(answers).mixture
    @test length(mix.components) == 1
    @test belief_mean(only(mix.components)) ≈ [0.0] atol = 1e-12
    @test only(belief_cov(only(mix.components))) ≈ inv(sigma(SCHED, t)^2)
    @test st.energy_widths == [1]
    @test last(st.jacobian_widths) == 1
end

struct Q43DiagnosticDistance <: Q43VD.AbstractImplicitRelation
    distance::Float64
end
Q43VD.prior_jacobian(::Q43DiagnosticDistance, z, ps, st; coords = :) = Matrix{Float64}(I, length(z), length(z))[coords, coords]
Q43VD.round_trip(m::Q43DiagnosticDistance, sol::Q43VD.ImplicitSolution, z, ρ, ps, st; kwargs...) = ((distance = m.distance,), st)
Q43VD.ridge_residual(m::Q43DiagnosticDistance, sol::Q43VD.ImplicitSolution, ρ, ps, st) = ((distance = m.distance,), st)

@testset "LP-114 (Q43): VD-L3 nonfinite diagnostic distances" begin
    z = zeros(2)
    sol = Q43VD.ImplicitSolution(z, 0.0, 0, true, true)
    for d in (NaN, -Inf, Inf, 0.0)
        m = Q43DiagnosticDistance(d)
        report, _ = query_report(m, z, z, NamedTuple(), NamedTuple(); solution = sol, starts = ())
        @test (:round_trip in report.flags) == !isfinite(d)
        @test (:off_ridge in report.flags) == !isfinite(d)
    end
end

@testset "LP-114 (Q43): VD-L5-held clamp-level interval" begin
    s = VPSDE(βmin = 0.1f0, βmax = 20f0)
    pred = NoisePredictor(Q43CountingEps(), s; blocks = [[1], [2]])
    m = ImplicitDiffusion(pred, Q43VD.FieldNodes([0.1f0], zeros(Float32, 2, 1), [1f0]))
    x, ρ = Float32[0.2, 0.3], Float32[Inf, 0]
    sample(level) = implicit_sample(m, x, ρ, NamedTuple(), (calls = 0,); clamp_level = level,
                                    steps = 1, rng = Xoshiro(1))
    for level in (-0.1f0, nextfloat(1f0), NaN32)
        @test_throws r"clamp_level.*\[0, 1\]" sample(level)
    end
    for level in (0f0, 1f0)
        @test first(sample(level))[1] === x[1]
    end
end

@testset "LP-114 (Q43): VD-L5-kde minimum sample count" begin
    @test_throws r"at least two columns" kde_bandwidth(zeros(2, 1))
end
@testset "LP-114 (Q43): VD-L5-krylov positive Lanczos steps" begin
    @test_throws r"lanczos.*positive" KrylovSolve(lanczos = 0)
end
@testset "LP-114 (Q43): VD-L5-online positive budget" begin
    @test_throws r"budget.*positive" OnlineKDE(2; bandwidth = 0.1, budget = 0)
end
@testset "LP-114 (Q43): VD-L5-product empty coordinate map" begin
    _, m, _, _ = q43_float32_problem()
    @test_throws r"coordinates.*empty" ProductRelation(m => Int[])
end
@testset "LP-114 (Q43): VD-L5-prox-lambda finite positive regularisation" begin
    μ = zeros(2, 1)
    p = MixtureProx(GaussianMixtureEps(SCHED, μ))
    for λ in (0.0, -0.1, Inf, NaN)
        @test_throws r"λ.*finite and positive" prox_infer(p, zeros(2), ones(2), 0.1, (; μ), NamedTuple(); λ, maxiters = 0)
    end
end

struct Q43Float32OnlyEps <: LuxCore.AbstractLuxLayer end
function (::Q43Float32OnlyEps)(inp, ps, st)
    eltype(inp[1]) === Float32 || error("expected a Float32 point")
    return (zero(inp[1]), st)
end

@testset "LP-114 (Q43): VD-L6-calibration use reference arithmetic" begin
    _, base, ps, st = q43_float32_problem()
    s = base.predictor.schedule
    m = ImplicitDiffusion(NoisePredictor(Q43Float32OnlyEps(), s), base.nodes)
    data = Float32[0.2 0.3; 0.3 0.4]
    cal = Float64[0.3; 0.5;;]
    t = 0.1f0
    ref = coverage_reference(m, data, ps, st; t, calibration = cal, rng = Xoshiro(1))
    oracle = (sigma(s, t) / alpha(s, t))^2 * sum(abs2, ref.ξ) / size(ref.ξ, 2)
    @test only(ref.reconstruction) ≈ oracle rtol = 5eps(Float32)
    @test only(ref.reconstruction) == coverage(ref, vec(cal)).reconstruction
end

@testset "LP-114 (Q43): VD-L6-nearest dimensions and leave-one-out" begin
    X = Float32[0.2; 0.3;;]
    scale = ones(Float32, 2)
    @test_throws ArgumentError Q43VD._nearest(X, scale, vec(X), 1)
    @test_throws DimensionMismatch Q43VD._nearest(X, scale, Float32[0.2, 0.3, 10], 0)
    @test Q43VD._nearest(X, scale, Float32[0.2, 0.8], 0) ≈ 0.5f0
end

struct Q43MixedAdjoint <: Q43VD.AbstractImplicitRelation end
Q43VD.prior_field(::Q43MixedAdjoint, z, ps, st) = (eltype(z)(0.75) .* z, st)
Q43VD.prior_jacobian(::Q43MixedAdjoint, z, ps, st; coords = :) =
    Matrix(Diagonal(fill(eltype(z)(0.75), length(z))))[coords, coords]
Q43VD._params_cotangent(::Q43MixedAdjoint, z, λ, ps, st) = ps

@testset "LP-114 (Q43) review: R1 adjoint precision type" begin
    function pullback(x, ρ)
        sol = Q43VD.ImplicitSolution(x, zero(eltype(x)), 0, true, true)
        return implicit_pullback(Q43MixedAdjoint(), sol, zero(x), ρ, ones(eltype(x), 2), (;), (;))
    end
    x = Float32[0.25, 0.5]
    ρ = ones(2)
    oracle(r) = r^2 / (0.75 + r^2)
    ref = pullback(Float64.(x), ρ)
    @test ref.z₀ ≈ oracle.(ρ)
    b = pullback(x, ρ)
    @test b.z₀ == ref.z₀
    @test b.ρ == ref.ρ
    @test eltype(b.z₀) === Float64
    @test ForwardDiff.derivative(r -> first(pullback(x, [r, one(r)]).z₀), 1.0) ≈
          ForwardDiff.derivative(oracle, 1.0)
end

@testset "LP-114 (Q43) review: R2 proximal conditioning with a dual seed" begin
    w, ρ = zeros(2), zeros(2)
    sol = Q43VD.ImplicitSolution(w, 0.0, 0, true, true)
    b = ForwardDiff.Dual.(ones(2), 1.0)
    # Two checks: `@test_throws Type "message" expr` needs Julia 1.13.
    @test_throws ArgumentError prox_pullback(Q43NearSingularProx(), sol, w, ρ, 0.1, b, (;), (;))
    @test_throws "singular or nearly so" prox_pullback(Q43NearSingularProx(), sol, w, ρ, 0.1, b, (;), (;))
end

struct Q43SamplingRNG <: AbstractRNG
    rng::Xoshiro
    uniforms::Vector{DataType}
end
Random.randn(r::Q43SamplingRNG, ::Type{T}, d::Int, n::Int) where {T<:AbstractFloat} = randn(r.rng, T, d, n)
Random.rand(r::Q43SamplingRNG) = rand(r, Float64)
function Random.rand(r::Q43SamplingRNG, ::Type{T}) where {T<:AbstractFloat}
    push!(r.uniforms, T)
    return rand(r.rng, T)
end

@testset "LP-114 (Q43) review: R3 Float32 SMC log weights" begin
    _, m, ps, st = q43_float32_problem()
    rng = Q43SamplingRNG(Xoshiro(2), DataType[])
    Z, _ = implicit_sample(m, Float32[0.3, 0], Float32[Inf, 0], ps, st; n = 4, steps = 5, smc = true, rng)
    @test eltype(Z) === Float32
    # Systematic resampling draws its offset in the log-weight type, including the final resample.
    @test !isempty(rng.uniforms) && all(==(Float32), rng.uniforms)
end

struct Q43CountingEnergy <: LuxCore.AbstractLuxLayer end
function (::Q43CountingEnergy)(inp, ps, st)
    X = inp[1]
    return (sum(abs2, X; dims = 1) ./ 2, (calls = st.calls + 1,))
end

@testset "LP-114 (Q43) review: R5 energetic trust-region state" begin
    t = 0.1
    nodes = Q43VD.FieldNodes([t], zeros(1, 1), [1.0])
    pred = NoisePredictor(EnergyNetwork(Q43CountingEnergy()), SCHED; ad = AutoForwardDiff())
    m = ImplicitDiffusion(pred, nodes; λ = 1.0, batched = true)
    x, ρ, st = [0.2], [1.0], (calls = 0,)
    for many in (false, true)
        solve(maxiters) = many ?
            implicit_infer_many(m, reshape(x, :, 1), ρ, (;), st; method = :trust_region, maxiters, radius = 1.0) :
            implicit_infer(m, x, ρ, (;), st; method = :trust_region, maxiters, radius = 1.0)
        _, initial = solve(0)
        sol, next = solve(1)
        result = many ? only(sol) : sol
        @test initial.calls == 1
        @test next.calls == 2
        @test result.z ≈ x ./ (1 + sigma(SCHED, t)^2)
    end
end

struct Q43ScaledProx end
Q43VD.proximal(::Q43ScaledProx, v, t, λ, ps, st) = (λ .* v, st)

struct Q43ScaledEps <: LuxCore.AbstractLuxLayer end
(::Q43ScaledEps)(inp, ps, st) = (ps.scale .* inp[1], st)

@testset "LP-114 (Q43) review: R6 Jacobian difference types" begin
    s = VPSDE(βmin = 0.1f0, βmax = 20f0)
    p = NoisePredictor(Q43ScaledEps(), s)
    v, t = zeros(Float32, 2), 0.1f0
    λ = 1.0 + 2.0^-30
    function jacobians(v, t, scale)
        X = hcat(v, v)
        return (Q43VD.prox_jacobian(Q43ScaledProx(), v, t, scale, (;), (;)),
                Q43VD.epsilon_jacobian(p, v, t, (; scale), (;)),
                Q43VD.epsilon_jacobian_block(p, X, t, (; scale), (;), [1, 2], fill(eltype(v)(0.5), 2)))
    end
    # Compare against both Float64 finite differences and the exact linear map.
    for (J, J64) in zip(jacobians(v, t, λ), jacobians(Float64.(v), Float64(t), λ))
        @test eltype(J) === Float64
        @test J ≈ J64 rtol = 4eps(Float64)
        @test J ≈ λ .* Matrix{Float64}(I, 2, 2) rtol = 4eps(Float64)
    end
    for J in jacobians(v, t, ForwardDiff.Dual(λ, 1.0))
        @test map(x -> only(ForwardDiff.partials(x)), J) ≈ Matrix{Float64}(I, 2, 2)
    end
end

struct Q43TraceDraws <: LuxCore.AbstractLuxLayer end
(::Q43TraceDraws)(inp, ps, st) = (zero(inp[1]), (types = (st.types..., eltype(inp[1])),))

@testset "LP-114 (Q43) review: R7 guided draws start in the promoted type" begin
    function sample(::Type{T}; guidance = 0.25, kwargs...) where {T}
        s = VPSDE(βmin = T(0.125), βmax = T(16), tmin = T(0.125))
        pred = NoisePredictor(Q43TraceDraws(), s; blocks = [[1], [2]])
        m = ImplicitDiffusion(pred, Q43VD.FieldNodes(T[0.25], zeros(T, 2, 1), T[1]); batched = true)
        return implicit_sample(m, T[0.25, 0], T[Inf, 0], (;), (types = (),);
                               clamp_level = T(0.25), guidance, n = 3, steps = 4, rng = Xoshiro(3), kwargs...)
    end
    Z, st = sample(Float32)
    @test length(st.types) == 10 && all(==(Float64), st.types)
    @test eltype(Z) === Float64
    @test Z == first(sample(Float64))
    Z, st = sample(Float32; guidance = 0.0)
    @test all(==(Float32), st.types) && eltype(Z) === Float32
end

@testset "LP-114 (Q43) review: R8 empty factor precisions" begin
    @test_throws ArgumentError DiffusionFactor((;), PRED)
    f = DiffusionFactor((;), PRED, REDDiff())
    ρ, hard = precision_vector(f, Polarity((;)))
    @test eltype(ρ) === Float64 && isempty(ρ)
    @test hard == falses(0)
end

@testset "LP-114 (Q43) review: O1 abstract precision vectors" begin
    _, m, ps, st = q43_float32_problem()
    x = Float64[0.3, 0]
    sample(ρ) = first(implicit_sample(m, x, ρ, ps, st; n = 4, steps = 5, rng = Xoshiro(2)))
    @test sample(Any[Inf, 0.0]) == sample([Inf, 0.0])
    @test Q43VD._free_operators(m, x, Any[Inf, 0.0], ps, st).J([1.0]) ==
          Q43VD._free_operators(m, x, [Inf, 0.0], ps, st).J([1.0])
end
