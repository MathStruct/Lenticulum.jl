# LP-114: the Gemini Neon review's medium and low findings in ImplicitSolvers
# (IS-M1 to IS-M4, IS-L1 to IS-L3), each reproduced from the probing pass of 2026-12-06
# (`Lenticulum.jl-Review-2026-12-06/q35/A/solvers.jl`).

using Krylov: Krylov   # the IS-M3 nested-dual correction cache uses the KrylovJL backend

# The probe's one-column trust-region problem, with the model Hessian as a 1×1 matrix.
const LP114_PROBLEM = (residual = (U, c) -> U .- 1,
                       scale = (U, c) -> ones(length(c)),
                       stable = (U, c) -> trues(length(c)),
                       merit = (U, R, c) -> vec(sum(abs2, R; dims = 1)) / 2,
                       model = (U, R, c) -> [([R[1, i]], ones(1, 1)) for i in eachindex(c)])

# (final point, report) of a one-column solve.
function lp114_columns(p; maxiters = 3)
    U, reports, _ = solve_columns(p, zeros(1, 1), TrustRegion(radius = 1.0, cg_maxiters = 3);
                                  tol = Tolerance(), maxiters)
    return only(U), only(reports)
end

@testset "LP-114 IS-M2 radius validation" begin
    for r in (NaN, Inf, 0.0, -1.0)
        @test_throws ArgumentError TrustRegion(radius = r)
    end
    @test TrustRegion(radius = 1.0).radius == 1.0
    @test TrustRegion().radius === nothing
end

@testset "LP-114 IS-M2 nonfinite curvature" begin
    calls = Ref(0)
    h = v -> (calls[] += 1; fill(NaN, length(v)))
    # Steihaug CG stops at the first nonfinite curvature; with no step accumulated it returns
    # a NaN step, which the driver rejects (review of Q40, finding 3).
    p = ImplicitSolvers._tr_step(TrustRegion(cg_maxiters = 3), [1.0], h, 1.0)
    @test all(isnan, p)
    @test calls[] == 1
    # A failure after a first finite iteration returns that iteration's finite step.
    h2 = v -> (calls[] += 1; calls[] > 2 ? fill(NaN, length(v)) : 2 .* v)
    calls[] = 0
    p2 = ImplicitSolvers._tr_step(TrustRegion(cg_maxiters = 3), [1.0, 1.0], h2, 10.0)
    @test all(isfinite, p2) && calls[] <= 3
    # The driver treats the failed model as a rejected step: it shrinks the previous radius
    # and never stores a nonfinite one.
    Δ = [1.0]
    nonfinite = [false]
    prob = merge(LP114_PROBLEM, (model = (U, R, c) -> [([1.0], h)],))
    ImplicitSolvers._trust_columns!(zeros(1, 1), fill(-1.0, 1, 1), [0.5], Δ, nonfinite, [1.0],
                                    [1], [1], prob, TrustRegion(cg_maxiters = 3), eps(), Float64)
    @test all(isfinite, Δ)
    @test nonfinite == [true]
end

@testset "LP-114 IS-M2 nonfinite merit" begin
    calls = Float64[]
    p = merge(LP114_PROBLEM,
              (merit = (U, R, c) -> (push!(calls, only(U)); [only(U) == 1 ? NaN : only(R)^2 / 2]),))
    u, report = lp114_columns(p)
    trials = calls[2:end]                       # the merit's trial points after the initial one
    @test length(unique(trials)) == length(trials)   # no trial is repeated
    @test report.reason in (:nonfinite, :maxiters, :stalled)
    @test all(isfinite, u) && u != 0.0           # the solve backed away and made progress
    # A merit that is nonfinite at every trial reports :nonfinite within the budget.
    q = merge(LP114_PROBLEM, (merit = (U, R, c) -> [NaN],))
    _, stuck = lp114_columns(q)
    @test stuck.reason === :nonfinite
    _, done = lp114_columns(LP114_PROBLEM)      # an ordinary merit still converges
    @test done.reason === :converged && only(done.residual) == 0
end

@testset "LP-114 IS-M2 trial column norms" begin
    calls = Float64[]
    p = merge(LP114_PROBLEM,
              (residual_norms = R -> (push!(calls, only(R)); vec(abs.(R))),))
    u, report = lp114_columns(p; maxiters = 1)
    @test calls == [-1.0, -1.0, 0.0, 0.0]        # the trial point's norm went through the callback
    @test u == 1.0 && report.reason === :converged
end

@testset "LP-114 IS-M3 nested-dual nonfinite report" begin
    ext = Base.get_extension(ImplicitSolvers, :ImplicitSolversForwardDiffExt)
    I = ForwardDiff.Dual{:inner}
    O = ForwardDiff.Dual{:outer}
    b = [O(I(1.0, Inf), I(0.0, 0.0))]
    x = [O(I(1.0, 0.0), I(0.0, 0.0))]
    a = ones(1, 1)
    r = b .- x
    cache = init(LinearSystem(a, b), KrylovJL(:gmres))
    rep = ImplicitSolvers._report(:converged, 0, 0.0, 1)
    strip = ext._stripper(eltype(b))
    _, inner = ext._refine(cache.correction.solve.A, strip.(b), strip.(x), strip.(x), strip.(r),
                           rep, Tolerance(), cache.correction.solve.correction, eltype(strip.(x)))
    _, outer = ext._refine(a, b, x, copy(x), r, rep, Tolerance(), cache.correction, eltype(b))
    @test inner.reason === :nonfinite
    @test outer.reason === :nonfinite          # propagated although the inner nfe did not grow
end

@testset "LP-114 IS-L1 singular dense solve returns zeros" begin
    x, report = linsolve([1 1; 1 1], [1, 2], DenseSolve(); u0 = [3.0, 4.0])
    @test x == zeros(2)                          # the documented failure vector
    @test report.reason === :stalled
    @test report.iterations == 0
    @test report.residual ≈ norm([1, 2])         # the report's residual is against the zeros
    x0, r0 = linsolve([1 1; 1 1], [1, 2], DenseSolve())
    @test x0 == zeros(2) && r0.reason === :stalled && r0.residual ≈ norm([1, 2])
end

@testset "LP-114 IS-L3 boundary intersection" begin
    p = [prevfloat(1.0), 0.0]
    d = [1e10, 0.0]
    τ = ImplicitSolvers._to_boundary(p, d, 1.0)
    oracle = Float64((1 - big(p[1])) / big(d[1]))
    @test τ ≈ oracle rtol = 1e-12               # the probe's near-boundary case
    @test norm(p .+ τ .* d) ≈ 1.0
    # The zero-step case, and random instances against the BigFloat root in both float types.
    @test ImplicitSolvers._to_boundary(zeros(2), [3.0, 4.0], 1.0) ≈ 0.2
    @test ImplicitSolvers._to_boundary([0.5, 0.0], zeros(2), 1.0) == 0.0
    rng = MersenneTwister(114)
    for T in (Float32, Float64), _ in 1:100
        pv = T.(randn(rng, 2))
        pv ./= T(2) * norm(pv)                   # ‖p‖ = 1/2 < 1
        dv = T.(randn(rng, 2))
        dv ./= norm(dv)
        bigp, bigd = big.(pv), big.(dv)
        a, b, c = dot(bigd, bigd), 2 * dot(bigp, bigd), dot(bigp, bigp) - 1
        oracle = (-b + sqrt(b^2 - 4a * c)) / (2a)
        τ = ImplicitSolvers._to_boundary(pv, dv, T(1))
        @test τ ≈ T(oracle) rtol = (T === Float64 ? 1e-12 : 1e-5)
        @test norm(pv .+ τ .* dv) ≈ 1 atol = (T === Float64 ? 1e-12 : 1e-5)
    end
end

@testset "LP-114 IS-M4 in-place buffers in the requested type" begin
    types = Tuple[]
    f!(r, u) = (push!(types, (typeof(r), typeof(u))); r .= u .- 1)
    u, report = solve!(init(RootEquation(InPlace(f!), Float32[0, 0]), Picard(); eltype = Float64))
    @test u ≈ [1.0, 1.0]
    @test report.reason === :converged
    @test all(t -> t == (Vector{Float64}, Vector{Float64}), types)  # both buffers Float64
    @test types[1] == (Vector{Float64}, Vector{Float64})            # the first callback included
end

@testset "LP-114 IS-M1 dual preconditioner working type" begin
    A = [4.0 1.0; 1.0 3.0]
    b = [1.0, 2.0]
    for make in (t -> [t 0.0; 0.0 1.0], t -> t * I)
        d = ForwardDiff.derivative(t -> first(first(linsolve(A, b, GMRES(); left = make(t)))), 0.25)
        @test abs(d) < 1e-8       # the exact solution is independent of the preconditioner
    end
    # A plain preconditioner keeps the working type and the solution.
    x, report = linsolve(A, b, GMRES(); left = [2.0 0.0; 0.0 2.0])
    @test report.reason === :converged
    @test x ≈ A \ b
end

@testset "LP-114 IS-L2 finite differences reject complex inputs" begin
    @test_throws ArgumentError ImplicitSolvers.fd_jacobian(identity, ComplexF64[1 + 2im])
    @test ImplicitSolvers.fd_jacobian(identity, [1.0, 2.0]) ≈ [1.0 0.0; 0.0 1.0]
    @test ImplicitSolvers.fd_jacobian(x -> [x[1]^2], [2.0]) ≈ reshape([4.0], 1, 1)
end

# Review of Q40 (Gemini), findings 1 and 3: a nonfinite step reports :nonfinite, whether the
# exact step or Steihaug CG produced it, and the radius stays finite.
@testset "LP-114 IS-M2 nonfinite steps report :nonfinite" begin
    exact = merge(LP114_PROBLEM, (model = (U, R, c) -> [([NaN], ones(1, 1))],))
    h0 = v -> all(iszero, v) ? zero(v) : fill(NaN, length(v))
    cg = merge(LP114_PROBLEM, (model = (U, R, c) -> [([R[1, i]], h0) for i in eachindex(c)],))
    for p in (exact, cg), maxiters in (3, 200)
        U, reports, _ = solve_columns(p, zeros(1, 1), TrustRegion(radius = 1.0, cg_maxiters = 3);
                                      tol = Tolerance(), maxiters)
        @test only(reports).reason === :nonfinite
        @test only(U) == 0.0                     # no nonfinite trial was accepted
    end
end
