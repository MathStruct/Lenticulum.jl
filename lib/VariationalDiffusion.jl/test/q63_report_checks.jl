# Q63: structured property checks on `QueryReport` (`src/report.jl`) and migration from `trusted`.
# Tests every required scenario of LP-127 #4 and Backlog Q63:
#   - missing coverage reference -> :coverage is :unknown
#   - unset round_trip_tol / ridge_tol -> :round_trip / :ridge are :unknown on finite distances,
#     and :violated on nonfinite distances
#   - KrylovSolve without cond₁ or full Jacobian -> :conditioning and :ridge are :unknown
#   - multiple valid roots -> :unique is :inapplicable unless require_unique = true, then :violated
#   - nstarts = 0, rank == 0 custom starts, all-clamped, all-soft, non-energy, caller solution
#   - explicit contrast between legacy `trusted(r)` and `all_verified(r)` / `has_violations(r)`.
using Test, VariationalDiffusion, LenticulumCore, LuxCore, LinearAlgebra, Random
import ADTypes, DifferentiationInterface, ForwardDiff

struct _Q63LinearNoEnergy{S} <: LuxCore.AbstractLuxLayer
    schedule::S
    v0::Float64
end
LuxCore.initialparameters(::AbstractRNG, ::_Q63LinearNoEnergy) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::_Q63LinearNoEnergy) = NamedTuple()
function (l::_Q63LinearNoEnergy)(inp, ps, st)
    x, t = inp
    return (sigma(l.schedule, t) .* x ./ marginal_variance(l.schedule, t, l.v0), st)
end

struct _Q63CircleEnergy <: LuxCore.AbstractLuxLayer end
LuxCore.initialparameters(::AbstractRNG, ::_Q63CircleEnergy) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::_Q63CircleEnergy) = NamedTuple()
(::_Q63CircleEnergy)(inp, ps, st) = (0.5 * (sum(abs2, first(inp)) - 1.0)^2, st)

@testset "Q63: QueryReport property checks and migration from trusted" begin
    sched = VPSDE(βmin = 0.1, βmax = 20.0, tmin = 0.001)
    # Single isotropic Gaussian (unique root)
    v0 = 0.5
    G = NoisePredictor(GaussianMixtureEps(sched, zeros(2, 1); s = sqrt(v0)), sched)
    pg, sg = LuxCore.setup(Xoshiro(0), G)
    mg = ImplicitDiffusion(G, field_nodes(Xoshiro(2), 2; samples = 3); λ = 0.7)
    ρ, z₀ = [Inf, 2.0], [0.3, 1.0]

    # Ring (two symmetric valid roots for y given x = 0.6)
    n_ring = 24
    θ = range(0, 2π; length = n_ring + 1)[1:end-1]
    ring_μ = vcat(cos.(θ)', sin.(θ)')
    ring_pred = NoisePredictor(GaussianMixtureEps(sched, ring_μ; s = 0.12), sched)
    rps, rst = LuxCore.setup(Xoshiro(0), ring_pred)
    m_ring = ImplicitDiffusion(ring_pred, field_nodes(Xoshiro(1), 2; samples = 8))
    hard_x = [Inf, 0.0]

    # Coverage references
    g_data = sqrt(v0) .* randn(Xoshiro(10), 2, 400)
    g_cal = sqrt(v0) .* randn(Xoshiro(11), 2, 120)
    g_ref = coverage_reference(mg, g_data, pg, sg; calibration = g_cal)

    ring_draw(rng, N) = ring_μ[:, rand(rng, 1:n_ring, N)] .+ 0.05 .* randn(rng, 2, N)
    ring_ref = coverage_reference(m_ring, ring_draw(Xoshiro(12), 800), rps, rst;
                                  calibration = ring_draw(Xoshiro(13), 200))

    @testset "missing reference and unset thresholds stay :unknown (even when trusted is true)" begin
        r, _ = query_report(mg, z₀, ρ, pg, sg; tol = 1e-12, nstarts = 4)
        @test trusted(r) && isempty(r.flags)
        @test !all_verified(r)
        @test !has_violations(r)
        @test property_status(r, :converged) === :verified
        @test property_status(r, :stable) === :verified
        @test property_status(r, :unique) === :inapplicable
        @test property_status(r, :lowest_energy) === :verified
        @test property_status(r, :conditioning) === :verified
        @test property_status(r, :round_trip) === :unknown
        @test property_status(r, :ridge) === :unknown
        @test property_status(r, :coverage) === :unknown
        @test property_status(r, :not_a_real_property) === :unknown
        @test Set(properties_with_status(r, :unknown)) == Set([:round_trip, :ridge, :coverage])
        @test all_verified(r, (:converged, :stable, :conditioning, :lowest_energy))
        @test !all_verified(r, (:converged, :coverage))
        @test !all_verified(r, (:converged, :round_trip))
        @test !all_verified(r, (:converged, :ridge))

        # Check metadata: method, tolerance, evidence, assumptions, reason
        c_cov = property_check(r, :coverage)
        @test c_cov.method === :none && c_cov.tolerance === nothing && c_cov.evidence === :none
        @test occursin("CoverageReference", c_cov.reason) && !isempty(c_cov.assumptions)

        c_rt = property_check(r, :round_trip)
        @test c_rt.method === :round_trip && c_rt.tolerance === nothing && c_rt.evidence === :reversed_query
        @test occursin("round_trip_tol", c_rt.reason)

        c_rr = property_check(r, :ridge)
        @test c_rr.method === :ridge_residual && c_rr.tolerance === nothing && c_rr.evidence === :full_jacobian
        @test occursin("ridge_tol", c_rr.reason)

        c_conv = property_check(r, :converged)
        @test c_conv.method === :implicit_infer && c_conv.tolerance === 1e-12 && c_conv.evidence === :solver_residual

        c_cond = property_check(r, :conditioning)
        @test c_cond.method === :scaled_cond1_dense_jacobian && c_cond.tolerance === 1e-2 && c_cond.evidence === :dense_jacobian

        # Providing reference and thresholds makes every applicable property :verified
        rf, _ = query_report(mg, z₀, ρ, pg, sg; tol = 1e-12, nstarts = 4,
                             round_trip_tol = 0.5, ridge_tol = 1.0, reference = g_ref)
        @test all_verified(rf)
        @test !has_violations(rf)
        @test isempty(properties_with_status(rf, :unknown))
        @test property_status(rf, :round_trip) === :verified
        @test property_check(rf, :round_trip).tolerance === 0.5
        @test property_status(rf, :ridge) === :verified
        @test property_check(rf, :ridge).tolerance === 1.0
        @test property_status(rf, :coverage) === :verified
        @test property_check(rf, :coverage).tolerance === 0.05
        @test property_check(rf, :coverage).evidence === :coverage_reference
    end

    @testset "KrylovSolve leaves conditioning and ridge :unknown (even when trusted is true)" begin
        rk, _ = query_report(mg, z₀, ρ, pg, sg; linsolve = KrylovSolve(), nstarts = 2,
                             round_trip_tol = 0.5, reference = g_ref)
        @test rk.conditioning.cond === nothing && rk.ridge === nothing
        @test trusted(rk)                                      # legacy blind spot: no flags
        @test !all_verified(rk)                                # Q63: conditioning & ridge are :unknown
        @test !has_violations(rk)
        @test property_status(rk, :conditioning) === :unknown
        @test property_status(rk, :ridge) === :unknown
        @test property_status(rk, :converged) === :verified
        @test property_status(rk, :stable) === :verified
        @test property_check(rk, :stable).method === :lanczos_sym_jacobian
        @test property_check(rk, :conditioning).method === :none
        @test property_check(rk, :conditioning).evidence === :none
        @test occursin("KrylovSolve", property_check(rk, :conditioning).reason)
        @test property_check(rk, :ridge).method === :none
        @test occursin("KrylovSolve", property_check(rk, :ridge).reason)
        @test all_verified(rk, (:converged, :stable, :round_trip, :coverage))
        @test !all_verified(rk, (:converged, :stable, :conditioning))
        @test !all_verified(rk, (:converged, :stable, :ridge))
    end

    @testset "multiple valid roots violate :unique only when require_unique = true" begin
        # On the ring at x = 0.6: two symmetric valid roots
        rm, _ = query_report(m_ring, [0.6, 0.5], hard_x, rps, rst;
                             round_trip_tol = 0.05, ridge_tol = 0.05, reference = ring_ref, nstarts = 8)
        @test length(rm.roots) == 2
        @test !trusted(rm) && rm.flags == [:other_roots]       # legacy flags multiple roots
        @test property_status(rm, :unique) === :inapplicable   # Q63: uniqueness not required
        @test !has_violations(rm)
        @test all_verified(rm)                                 # every applicable check verified!
        @test !all_verified(rm, (:converged, :stable, :unique))
        @test all_verified(rm, (:converged, :stable, :unique); allow_inapplicable = true)

        # Requiring uniqueness flips :unique to :violated
        ru, _ = query_report(m_ring, [0.6, 0.5], hard_x, rps, rst;
                             round_trip_tol = 0.05, ridge_tol = 0.05, reference = ring_ref,
                             nstarts = 8, require_unique = true)
        @test length(ru.roots) == 2
        @test property_status(ru, :unique) === :violated
        @test has_violations(ru)
        @test properties_with_status(ru, :violated) == [:unique]
        @test !all_verified(ru)
        @test !all_verified(ru, (:converged, :stable, :unique))

        # Single Gaussian with require_unique = true: nstarts = 4 verifies (with multistart assumption);
        # nstarts = 0 leaves :unique and :lowest_energy :unknown (no other starts searched)
        rg1, _ = query_report(mg, z₀, ρ, pg, sg; nstarts = 4, require_unique = true,
                              round_trip_tol = 0.5, ridge_tol = 1.0, reference = g_ref)
        @test property_status(rg1, :unique) === :verified
        @test occursin("does not prove global uniqueness", property_check(rg1, :unique).assumptions)
        @test all_verified(rg1)

        rg0, _ = query_report(mg, z₀, ρ, pg, sg; nstarts = 0, require_unique = true)
        @test property_status(rg0, :unique) === :unknown
        @test property_status(rg0, :lowest_energy) === :unknown
        @test property_check(rg0, :unique).method === :none

        # Custom starts excluding sol.z: length(roots) == 1 and rank == 0 still witnesses a 2nd root!
        W = NoisePredictor(GaussianMixtureEps(sched, [0.0 0.0; -1.0 1.0]; s = 0.3, weights = [0.8, 0.2]), sched)
        pw, sw = LuxCore.setup(Xoshiro(0), W)
        mw = ImplicitDiffusion(W, field_nodes(Xoshiro(1), 2; samples = 8))
        r0, _ = query_report(mw, [0.0, 0.0], hard_x, pw, sw; z_init = [0.0, 0.9],
                             starts = [[0.0, -0.9]], require_unique = true)
        @test r0.rank == 0 && length(r0.roots) == 1
        @test property_status(r0, :unique) === :violated
        @test property_status(r0, :lowest_energy) === :violated
    end

    @testset "edge cases: nonfinite distances, clamps, non-energy, caller solution, display" begin
        # Nonfinite round_trip and ridge distances are :violated even when tolerances are unset;
        # at the ring center [0,0], the saddle has λ_min < 0 so caller's stable=true is caught as :violated!
        c_center = ImplicitSolution([0.0, 0.0], 0.0, 0, true, true)
        r_inf, _ = query_report(m_ring, [0.0, 0.0], [0.0, Inf], rps, rst;
                                solution = c_center, nstarts = 1, maxiters = 5)
        @test property_status(r_inf, :converged) === :verified
        @test property_status(r_inf, :stable) === :violated
        @test property_status(r_inf, :round_trip) === :violated
        @test property_status(r_inf, :ridge) === :violated
        @test property_check(r_inf, :converged).method === :residual_check
        @test property_check(r_inf, :converged).evidence === :solver_residual

        # Unconverged / unstable caller solution marks round_trip and ridge :unknown (skipped prerequisite)
        bad = ImplicitSolution([0.3, 5.0], 1.0, 200, false, false)
        rb, _ = query_report(mg, z₀, ρ, pg, sg; solution = bad, nstarts = 2, require_unique = true)
        @test property_status(rb, :converged) === :violated
        @test property_status(rb, :stable) === :violated
        @test property_status(rb, :round_trip) === :unknown
        @test property_status(rb, :ridge) === :unknown
        @test property_status(rb, :unique) === :unknown
        @test !all_verified(rb, (:round_trip, :ridge); allow_inapplicable = true)
        @test has_violations(rb)

        # Pure soft evidence (no hard clamps): :round_trip is :inapplicable (distance to origin ≈ 1.04)
        r_soft, _ = query_report(mg, [0.3, 1.0], [1.0, 2.0], pg, sg; nstarts = 2,
                                 round_trip_tol = 0.5, ridge_tol = 1.5, reference = g_ref)
        @test property_status(r_soft, :round_trip) === :inapplicable
        @test property_status(r_soft, :ridge) === :verified
        @test all_verified(r_soft)

        # All coordinates hard-clamped (no free coordinates): conditioning, ridge, lowest_energy :inapplicable;
        # unique is :verified when require_unique = true
        r_clamped, _ = query_report(mg, [0.0, 0.0], [Inf, Inf], pg, sg; nstarts = 0,
                                    require_unique = true, round_trip_tol = 0.5, reference = g_ref)
        @test property_status(r_clamped, :conditioning) === :inapplicable
        @test property_status(r_clamped, :ridge) === :inapplicable
        @test property_status(r_clamped, :lowest_energy) === :inapplicable
        @test property_status(r_clamped, :unique) === :verified
        @test property_check(r_clamped, :unique).method === :all_clamped
        @test all_verified(r_clamped)

        # Non-energy predictor: :lowest_energy is :inapplicable
        p_no_e = NoisePredictor(_Q63LinearNoEnergy(sched, v0), sched)
        m_no_e = ImplicitDiffusion(p_no_e, field_nodes(Xoshiro(2), 2; samples = 3); λ = 0.7)
        rne, _ = query_report(m_no_e, z₀, ρ, NamedTuple(), NamedTuple(); nstarts = 2)
        @test property_status(rne, :lowest_energy) === :inapplicable
        @test property_check(rne, :lowest_energy).method === :none

        # Off-ring coverage violation
        r_off, _ = query_report(m_ring, [1.3, 0.0], hard_x, rps, rst;
                                round_trip_tol = 0.05, ridge_tol = 0.05, reference = ring_ref, nstarts = 2)
        @test property_status(r_off, :round_trip) === :violated
        @test property_status(r_off, :ridge) === :violated
        @test property_status(r_off, :coverage) === :violated
        @test Set(properties_with_status(r_off, :violated)) == Set([:round_trip, :ridge, :coverage])

        # Every PropertyCheck carries non-empty assumptions & reason, and text/plain prints checks
        for c in property_checks(r_off)
            @test !isempty(c.assumptions) && !isempty(c.reason)
        end
        txt = sprint(show, MIME"text/plain"(), r_off)
        @test occursin("checks:", txt) && occursin("coverage: violated", txt)

        # 10-argument compatibility constructor produces empty checks -> all_verified == false
        r10 = QueryReport(r_off.solution, r_off.converged, r_off.stable, r_off.roots, r_off.rank,
                          r_off.conditioning, r_off.round_trip, r_off.ridge, r_off.coverage, r_off.flags)
        @test isempty(property_checks(r10)) && !all_verified(r10)
        @test property_status(r10, :converged) === :unknown
    end

    @testset "LP-128 review regressions: tolerances, caller checks, starts, Krylov, generators, coverage" begin
        # Invalid tolerances and alpha throw ArgumentError
        @test_throws ArgumentError query_report(mg, z₀, ρ, pg, sg; reference = g_ref, alpha = NaN)
        @test_throws ArgumentError query_report(mg, z₀, ρ, pg, sg; reference = g_ref, alpha = 0.0)
        @test_throws ArgumentError query_report(mg, z₀, ρ, pg, sg; reference = g_ref, alpha = 1.0)
        @test_throws ArgumentError query_report(mg, z₀, ρ, pg, sg; unique_tol = Inf)
        @test_throws ArgumentError query_report(mg, z₀, ρ, pg, sg; unique_tol = NaN)
        @test_throws ArgumentError query_report(mg, z₀, ρ, pg, sg; unique_tol = -1e-3)
        @test_throws ArgumentError query_report(mg, z₀, ρ, pg, sg; round_trip_tol = NaN)
        @test_throws ArgumentError query_report(mg, z₀, ρ, pg, sg; round_trip_tol = -0.1)
        @test_throws ArgumentError query_report(mg, z₀, ρ, pg, sg; round_trip_tol = Inf)
        @test_throws ArgumentError query_report(mg, z₀, ρ, pg, sg; ridge_tol = NaN)
        @test_throws ArgumentError query_report(mg, z₀, ρ, pg, sg; ridge_tol = -0.1)

        # Dual tolerances work without MethodError
        d_rt = ForwardDiff.Dual(0.5, 1.0)
        d_rr = ForwardDiff.Dual(1.0, 1.0)
        d_ut = ForwardDiff.Dual(1e-3, 1.0)
        d_al = ForwardDiff.Dual(0.05, 1.0)
        r_dual, _ = query_report(mg, z₀, ρ, pg, sg; nstarts = 2, unique_tol = d_ut,
                                 round_trip_tol = d_rt, ridge_tol = d_rr, reference = g_ref, alpha = d_al)
        @test all_verified(r_dual)
        @test property_check(r_dual, :round_trip).tolerance === 0.5
        @test property_check(r_dual, :coverage).tolerance === 0.05

        # Contradictory caller solutions (NaN residual, false non-root claimed converged)
        sol_nan = ImplicitSolution(z₀, NaN, 0, true, true)
        r_snan, _ = query_report(mg, z₀, ρ, pg, sg; solution = sol_nan, nstarts = 2)
        @test property_status(r_snan, :converged) === :unknown
        sol_fake = ImplicitSolution([0.3, 5.0], 0.0, 0, true, true)
        r_sfake, _ = query_report(mg, z₀, ρ, pg, sg; solution = sol_fake, nstarts = 2)
        @test property_status(r_sfake, :converged) === :violated
        # Hard-clamped caller solution violating clamps (all-clamped and partially clamped)
        sol_bad_clamp = ImplicitSolution([9.0, 9.0], 0.0, 0, true, true)
        r_bc1, _ = query_report(mg, z₀, [Inf, Inf], pg, sg; solution = sol_bad_clamp, nstarts = 2, require_unique = true)
        @test property_status(r_bc1, :converged) === :violated
        @test property_status(r_bc1, :stable) === :unknown
        @test property_status(r_bc1, :unique) === :violated
        sol_good = first(implicit_infer(mg, z₀, ρ, pg, sg; tol = 1e-12))
        sol_bad_partial = ImplicitSolution([9.0, sol_good.z[2]], 0.0, 0, true, true)
        r_bc2, _ = query_report(mg, z₀, ρ, pg, sg; solution = sol_bad_partial, nstarts = 2)
        @test property_status(r_bc2, :converged) === :violated
        # Mixed-scale clamp violation: a huge unrelated coordinate (1e12) must not mask error 8.7
        sol_mixed = ImplicitSolution([9.0, 1e12], 0.0, 0, true, true)
        r_bc3, _ = query_report(mg, [0.3, 1e12], [Inf, Inf], pg, sg; solution = sol_mixed, nstarts = 2, require_unique = true)
        @test property_status(r_bc3, :converged) === :violated
        @test property_status(r_bc3, :stable) === :unknown
        @test property_status(r_bc3, :unique) === :violated

        # Duplicate starts, spread = 0, and non-converging starts stay :unknown
        r_dup, _ = query_report(mg, z₀, ρ, pg, sg; starts = [z₀, z₀], require_unique = true)
        @test property_status(r_dup, :unique) === :unknown
        @test property_status(r_dup, :lowest_energy) === :unknown
        r_sp0, _ = query_report(mg, z₀, ρ, pg, sg; nstarts = 4, spread = 0.0, require_unique = true)
        @test property_status(r_sp0, :unique) === :unknown
        @test property_status(r_sp0, :lowest_energy) === :unknown
        # Unconverged answer at a root position cannot verify :lowest_energy
        sol_unconv = ImplicitSolution(first(implicit_infer(mg, z₀, ρ, pg, sg; tol = 1e-12)).z, 1.0, 1, false, true)
        r_uc, _ = query_report(mg, z₀, ρ, pg, sg; solution = sol_unconv, nstarts = 2)
        @test property_status(r_uc, :lowest_energy) === :unknown

        # Filtered iterator without length works for starts
        r_it, _ = query_report(mg, z₀, ρ, pg, sg; starts = Iterators.filter(_ -> true, [z₀, [0.3, -1.0]]),
                               require_unique = true)
        @test property_status(r_it, :unique) === :verified

        # Underpowered conformal calibration set (ncal = 10, 3 scores => min_p = 3/11 > 0.05) -> :unknown
        g_ref_small = coverage_reference(mg, g_data, pg, sg; calibration = g_cal[:, 1:10])
        r_small, _ = query_report(mg, z₀, ρ, pg, sg; nstarts = 2, reference = g_ref_small, alpha = 0.05)
        @test property_status(r_small, :coverage) === :unknown
        @test occursin("minimum possible p", property_check(r_small, :coverage).reason)

        # KrylovSolve with nfree > lanczos leaves positive λ_min :stable as :unknown
        r_k_low, _ = query_report(mg, [0.3, 1.0], [1.0, 2.0], pg, sg;
                                  linsolve = KrylovSolve(; lanczos = 1), nstarts = 2)
        @test property_status(r_k_low, :stable) === :unknown
        @test occursin("Lanczos upper bound", property_check(r_k_low, :stable).reason)

        # Symmetry generators on exact O(2)-symmetric circle energy: match rank modulo orbit;
        # conditioning, ridge, single-orbit unique -> :unknown
        G_rot = [0.0 -1.0; 1.0 0.0]
        p_o2 = NoisePredictor(EnergyNetwork(_Q63CircleEnergy()), sched; ad = ADTypes.AutoForwardDiff())
        m_o2 = ImplicitDiffusion(p_o2, noisefree_nodes(2, 0.02))
        r_gen, _ = query_report(m_o2, [1.0, 0.0], [0.0, 0.0], NamedTuple(), NamedTuple();
                                starts = [[1.0, 0.0], [0.0, 1.0]], generators = (G_rot,),
                                require_unique = true)
        @test r_gen.rank == 1
        @test property_status(r_gen, :stable) === :verified
        @test property_check(r_gen, :stable).method === :across_orbit_curvature
        @test property_status(r_gen, :unique) === :unknown
        @test property_status(r_gen, :conditioning) === :unknown
        @test property_status(r_gen, :ridge) === :unknown

        # Nonfinite energy comparison returns :nonfinite -> :lowest_energy is :unknown (not :verified)
        sol_nan_e = ImplicitSolution([0.3, NaN], 0.0, 0, true, true)
        @test VariationalDiffusion._energy_comparison(mg, sol_nan_e, r_dual.roots, z₀, ρ, pg, sg) === :nonfinite
        r_nane, _ = query_report(mg, z₀, ρ, pg, sg; solution = sol_nan_e, nstarts = 2)
        @test property_status(r_nane, :lowest_energy) === :unknown
    end
end
