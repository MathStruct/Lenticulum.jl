module VariationalDiffusionJET

using Test, JET, VariationalDiffusion
using VariationalDiffusion: ImplicitSolvers, _cg, _lambda_min, _logdet, _linear_tolerance, _shared_solver
using LenticulumCore: LenticulumCore, DiracBelief, estimate_free_energy_upper_bound, free_energy_upper_bound, Gaussian, MixtureBelief, Observed, Unobserved, Polarity, assemble
using Mycelium: Mycelium, factor_message
using Random: Xoshiro
using LuxCore: LuxCore
using ADTypes: AutoForwardDiff
import DifferentiationInterface, ForwardDiff
using LinearAlgebra: I

const OWN = (VariationalDiffusion, ImplicitSolvers, LenticulumCore, Mycelium)

# Scalar quadratic energy with a Gaussian reference, evaluated through the Lux layer interface.
struct QuadraticEnergy <: LuxCore.AbstractLuxLayer end
(::QuadraticEnergy)(input, ps, st) = (sum(abs2, first(input)) / 2, st)

struct LinearProx <: LuxCore.AbstractLuxLayer end
(::LinearProx)(input, ps, st) = (first(input) ./ (1 + last(input)), st)

@testset "Q3 JET: VariationalDiffusion" begin
    for T in (Float64, Float32)
        s = VPSDE(βmin=T(0.1), βmax=T(20), tmin=T(0.001))
        t, x, dx = T(0.02), T[0.3, 1.0], T[0.0, 1.0]
        centers = T[0 0.5; -0.5 1]
        mix = GaussianMixtureEps(s, centers; s=T(0.2))
        p = NoisePredictor(mix, s)
        ps, st = LuxCore.setup(Xoshiro(36), p)
        rng = Xoshiro(37)
        @test_opt target_modules = OWN beta(s, t)
        @test_opt target_modules = OWN integrated_beta(s, t)
        @test_opt target_modules = OWN alpha(s, t)
        @test_opt target_modules = OWN sigma(s, t)
        @test_opt target_modules = OWN snr(s, t)
        @test_opt target_modules = OWN drift(s, x, t)
        @test_opt target_modules = OWN diffusion(s, t)
        @test_opt target_modules = OWN perturb(s, x, t, dx)
        @test_opt target_modules = OWN sample_time(rng, s)
        @test_opt target_modules = OWN marginal_variance(s, t, T(0.5))
        @test_opt target_modules = OWN nblocks(p)
        @test_opt target_modules = OWN noise_schedule(p)
        @test_opt target_modules = OWN epsilon(p, x, t, ps, st)
        @test_opt target_modules = OWN score(p, x, t, ps, st)
        @test_opt target_modules = OWN denoise(p, x, t, ps, st)
        @test_opt target_modules = OWN denoising_loss(p, x, t, dx, ps, st)
        @test_opt target_modules = OWN mixture_logdensity(mix, x, t, ps)
        @test_opt target_modules = OWN epsilon_jacobian(p, x, t, ps, st)
        @test_opt target_modules = OWN epsilon_vjp_params(p, x, t, ps, st, dx)
        @test_opt target_modules = OWN epsilon_vjp_input(p, x, t, ps, st, dx)
        @test_opt target_modules = OWN epsilon_jvp_input(p, x, t, ps, st, dx)
        X = hcat(x, dx)
        @test_opt target_modules = OWN epsilon_jacobian_block(p, X, t, ps, st, [1, 2], T[0.5, 0.5])

        energy_model = EnergyNetwork(QuadraticEnergy(); reference=(zeros(T, 2), ones(T, 2)))
        ep = NoisePredictor(energy_model, s; ad=AutoForwardDiff())
        @test_opt target_modules = OWN energy(ep, x, t, (;), (;))
        # The energy gradient returned by the DI backend is abstract in JET. Its reshape, reference
        # correction, score scaling and division dispatch (energy_network.jl:140–141,
        # predictor.jl:216).
        @test length(JET.get_reports((@report_opt target_modules = OWN score(ep, x, t, (;), (;))))) <= 8
        # The DI Hessian is inferred as Any. Adding the reference diagonal, converting the Hessian
        # to an array and scaling its rows dispatch (energy_network.jl:149–151).
        @test length(JET.get_reports((@report_opt target_modules = OWN epsilon_jacobian(ep, x, t, (;), (;))))) <= 4
        nodes = FieldNodes(T[t], zeros(T, 2, 1), T[1])
        em = ImplicitDiffusion(ep, nodes; λ=one(T))
        @test_opt target_modules = OWN implicit_energy(em, x, (;), (;))

        cfg = REDDiff(; λ=T(0.2), steps=2, samples=2, rng)
        @test_opt target_modules = OWN reddiff_weight(cfg, s, t)
        @test_opt target_modules = OWN regulariser_gradient(p, x, cfg, ps, st)
        # VD-M14 (LP-113): this call passed `hard` as a mask alone and inferred Union{}, so JET checked
        # nothing. With (mask, values) it reports the iterate's type changing in the loop (a step in the
        # configuration's or the gradient's type); forcing the type back with `oftype` broke ForwardDiff
        # through the solver, so the reports are a budget. Julia 1.13.1: 27.
        @test length(JET.get_reports((@report_opt target_modules = OWN reddiff_solve(p, cfg, x, zero, (Bool[true, false], x), ps, st)))) <= 27
        @test_opt target_modules = OWN calibrate_lambda(s, T(0.5); nodes=8)
        kde = OnlineKDE(2; bandwidth=T(0.2))
        @test_opt target_modules = OWN observe!(kde, x)
        @test_opt target_modules = OWN kde_predictor(s, centers; bandwidth=T(0.2))

        m = ImplicitDiffusion(p, nodes; λ=one(T))
        ρ = T[Inf, 2]
        tol = T(1e-5)
        @test_opt target_modules = OWN field_nodes(rng, 2; levels=(t,), samples=2)
        @test_opt target_modules = OWN noisefree_nodes(2, t)
        @test_opt target_modules = OWN conditional_levels(p, ρ)
        @test_opt target_modules = OWN default_tolerance(m, x, ps)        # 6 before Q25's fold over the parameter tree
        @test_opt target_modules = OWN prior_field(m, x, ps, st)
        @test_opt target_modules = OWN prior_jacobian(m, x, ps, st)
        @test_opt target_modules = OWN prior_vjp(m, x, dx, ps, st)
        @test_opt target_modules = OWN prior_jvp(m, x, dx, ps, st)
        @test_opt target_modules = OWN implicit_residual(m, x, x, ρ, ps, st)
        @test_opt target_modules = OWN implicit_energy(m, x, ps, st)
        k = KrylovSolve(; restart=2, lanczos=2, probes=2)
        # The column driver returns `Vector{SolverReport}` (an abstract element type), so building the
        # solution from its residual dispatches (implicit.jl:498). 19 before Q25 (the boxed st and z, the tolerance's type).
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_infer(m, x, ρ, ps, st; tol)))) <= 1
        # The result as in the dense path (implicit.jl:498). Without the boxes (Q25; 20 before) JET
        # reaches the column driver: the Krylov model is inferred abstractly, so the trust-region
        # steps on it dispatch, and the Newton column update on an abstract solve vector
        # (ImplicitSolvers/descent.jl, `_solve_columns!` and `_trust_columns!`). Float64 21, Float32 29, on
        # Julia 1.13.1 and 1.12.7; 12 and 13 on 1.13.1 since Q40 put the per-column trial judgement behind
        # a function barrier (`_judge_trial!`; Q40's checks had raised them to 28 and 35 first).
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_infer(m, x, ρ, ps, st; tol, linsolve=k)))) <= (T === Float64 ? 12 : 13)
        # The solutions built from the abstract reports (many.jl:188). 16 (Float32 22) before Q25,
        # when the Newton system's `J` was the trust region's boxed `J`.
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_infer_many(m, X, ρ, ps, st; tol)))) <= 1
        sol, _ = implicit_infer(m, x, ρ, ps, st; tol)
        # The Krylov linear init passes an abstract eltype to _init_linear. Abstract adjoint vector
        # types carry into the pullback's signed and masked broadcasts
        # (ImplicitSolvers/linsolve.jl:223, implicit.jl:609–618).
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_pullback(m, sol, x, ρ, dx, ps, st; linsolve=k)))) <= 9
        # L36. Each adjoint solve starts an abstract linear cache (ImplicitSolvers/linsolve.jl, `_init_linear`), as in the dense pullback below the policies.
        quadratic(z) = (z[2]^2 / 2, T[0, z[2]])
        for (policy, at, budget) in ((BranchDerivative(), sol, 1), (BranchDerivative(select = :lowest_loss), [sol], 1), (UnrolledDerivative(3), x, 0),
                                     (ExpectationDerivative(), [sol], 1), (ObservableDerivative((zeros(T, 2, 2),)), sol, 1))
            @test length(JET.get_reports((@report_opt target_modules = OWN implicit_gradient(policy, m, quadratic, at, x, ρ, ps, st)))) <= budget
        end
        @test_opt target_modules = OWN implicit_laplace(m, sol, ρ, ps, st)
        @test_opt target_modules = OWN laplace_belief(m, sol, ρ, ps, st)
        @test_opt target_modules = OWN ridge_residual(m, x, ps, st; codim=1)
        # The abstract solution (implicit.jl:498) carries to the roots' collection and ordering
        # (answers.jl:43–44). 9 before Q25.
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_roots(m, x, ρ, ps, st; nstarts=2, tol)))) <= 3
        # As implicit_roots, and the mixture built from the abstract roots (answers.jl:313). 19 before Q25.
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_mixture(m, x, ρ, ps, st; nstarts=2, tol)))) <= 4
        # As implicit_roots (3). The report captures the reassigned `sol`, and the abstract roots and
        # conditioning values reach its stability flags and constructor (report.jl:95–118). 40 before Q25.
        @test length(JET.get_reports((@report_opt target_modules = OWN query_report(m, x, ρ, ps, st; solution=sol, nstarts=2)))) <= 20

        @test_opt target_modules = OWN _shared_solver(k)
        @test_opt target_modules = OWN _linear_tolerance(k)
        M = T[4 1; 1 3]
        action = v -> M * v
        @test_opt target_modules = OWN _cg(action, x)
        @test_opt target_modules = OWN _lambda_min(action, 2, k)
        @test_opt target_modules = OWN _logdet(action, 2, k)

        prox = MixtureProx(mix)
        λ = T(0.01)
        @test_opt target_modules = OWN proximal(prox, x, t, λ, ps, st)
        @test_opt target_modules = OWN prox_jacobian(prox, x, t, λ, ps, st)
        @test_opt target_modules = OWN prox_vjp_input(prox, x, t, λ, ps, st, dx)
        @test_opt target_modules = OWN prox_vjp_params(prox, x, t, λ, ps, st, dx)
        @test_opt target_modules = OWN prox_infer(prox, x, ρ, t, ps, st; λ, tol)
        # Float32 had 27 reports on 1.13.1 while the time grid was Float64 (Q24)
        @test_opt target_modules = OWN proxdm_sample(prox, s, x, ps, st; steps=20, rng)
        @test_opt target_modules = OWN proxdm_sample(Float32, prox, s, x, ps, st; steps=20, rng)

        f = DiffusionFactor((x=1, y=1), p; prox=ImplicitProx(nodes; λ))
        pol = Polarity((x=Observed(), y=Unobserved()), (x=T(Inf), y=zero(T)))
        inputs, prior = (x=DiracBelief(x[1:1]),), DiracBelief(x[2:2])
        @test_opt target_modules = OWN statedim(f)
        # 5, 6 and 10 reports before Q25, from the running offsets the range closures captured
        @test_opt target_modules = OWN blockranges(f)
        @test_opt target_modules = OWN precision_vector(f, pol)
        @test_opt target_modules = OWN assemble_state(f, inputs, prior, pol)
        @test_opt target_modules = OWN assemble(f, pol, ps, st)
        # The column driver returns `Vector{SolverReport}` (an abstract element type), so building the
        # solution from its residual dispatches (implicit.jl:498). 30 before Q25.
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_solution(f, pol, inputs, prior, ps, st)))) <= 1
        # The abstract solution and roots as in implicit_mixture (4). JET also sees every branch of the
        # implicit message: the captured D and the abstract mixtures and Gaussian precision algebra
        # (implicit_factor.jl:130–154). 60 before Q25.
        @test length(JET.get_reports((@report_opt target_modules = OWN factor_message(f, :y, pol, inputs, prior, ps, st)))) <= 21
        # The abstract solution (implicit.jl:498), the linear init's keyword path
        # (ImplicitSolvers/linsolve.jl:213) and the adjoint's blocks (implicit_factor.jl:102). 38 before Q25.
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_factor_pullback(f, pol, inputs, prior, (y=dx[2:2],), ps, st)))) <= 3

        @test_opt target_modules = OWN denoising_gradient(p, x, t, dx, ps, st)
        @test_opt target_modules = OWN block_times(rng, p, 2)
        # JET reaches its recursion limit in the held-out score closure and dispatches on the
        # resulting abstract vector to pick and index the best bandwidth (kernel.jl:46–51).
        @test length(JET.get_reports((@report_opt target_modules = OWN kde_bandwidth(centers; candidates=T[0.1, 0.2], rng)))) <= 3
        @test_opt target_modules = OWN density_lambda(s, nodes)
        # The abstract solution of the reverse query, as implicit_infer. 24 before Q25.
        @test length(JET.get_reports((@report_opt target_modules = OWN round_trip(m, sol, x, ρ, ps, st; tol)))) <= 1
        @test_opt target_modules = OWN implicit_sample(m, x, ρ, ps, st; n=1, steps=2, rng)
        @test_opt target_modules = OWN implicit_sample(m, x, T[1, 0], ps, st; n=2, steps=2, twisted=true, rng)
        @test_opt target_modules = OWN implicit_sample(m, x, T[Inf, 1], ps, st; n=2, steps=2, twisted=true, rng)
        @test_opt target_modules = OWN implicit_sample(m, x, T[1, 0], ps, st; n=2, steps=2, twisted=true, rng, likelihood=(Z, v) -> (-vec(sum(abs2, Z; dims=1)), -2 .* Z))
        @test_opt target_modules = OWN implicit_sample(m, x, T[1, 0], ps, st; n=2, steps=2, twisted=true, rng, likelihood=(Z, v) -> -vec(sum(abs2, Z; dims=1)))

        units = (epsilon=T(0.1), energy=T(0.1), derivative=T(0.2))
        @test_opt target_modules = OWN pass_costs(p, X, t, ps, st; reps=1)
        @test_opt target_modules = OWN root_cost(m, 1, units; iterations=2)
        @test_opt target_modules = OWN classifier_cost(2, 2, units)
        @test_opt target_modules = OWN break_even_classes(m, 1, units; iterations=2, draws=2)

        g = Gaussian(x, Matrix{T}(I, 2, 2))
        mixture = MixtureBelief([g])
        @test_opt target_modules = OWN code_posterior(g, centers, T(0.2))
        @test_opt target_modules = OWN categorical_answer(mixture, centers)
        # The two scalar search objectives capture and reassign lτ and lκ and JET sees abstract
        # objective/search results at the bounds checks and return (answers.jl:410–430).
        @test length(JET.get_reports((@report_opt target_modules = OWN calibrate_temperature([mixture], centers, [1]; rounds=1)))) <= 9
        # The abstract mixture as in implicit_mixture (4) reaches categorical_answer
        # (answers.jl:478–479). Julia 1.13.1: 6, Julia 1.12.7: 5; 23 before Q25.
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_classify(m, x, ρ, ps, st; label=2:2, classes=centers[2:2,:], nstarts=2)))) <= 6
        reference = coverage_reference(m, centers, ps, st; t, draws=1, ncal=2, rng)
        @test_opt target_modules = OWN coverage_reference(m, centers, ps, st; t, draws=1, ncal=2, rng)   # 15 before Q25 (the boxed C and idx)
        @test_opt target_modules = OWN coverage(reference, x)
        report = first(query_report(m, x, ρ, ps, st; solution=sol, nstarts=2))
        @test_opt target_modules = OWN trusted(report)
        @test_opt target_modules = OWN property_checks(report)
        @test_opt target_modules = OWN property_check(report, :conditioning)
        @test_opt target_modules = OWN property_status(report, :coverage)
        @test_opt target_modules = OWN all_verified(report)
        @test_opt target_modules = OWN all_verified(report, (:converged, :stable))
        @test_opt target_modules = OWN has_violations(report)
        @test_opt target_modules = OWN properties_with_status(report, :unknown)

        psol, _ = prox_infer(prox, x, ρ, t, ps, st; λ, tol)
        # The linear solver's working type is inferred as DataType, and the resulting abstract
        # solve vector reaches the pullback's coordinate and parameter updates
        # (ImplicitSolvers/linsolve.jl:223, proxdm.jl:416–426). Julia 1.13.1: 7, Julia 1.12.7: 1.
        @test length(JET.get_reports((@report_opt target_modules = OWN prox_pullback(prox, psol, x, ρ, t, dx, ps, st; λ)))) <= 7
        net = ProxNetwork(LinearProx(), s)
        @test_opt target_modules = OWN proximal(net, x, t, λ, (;), (;))
        @test_opt target_modules = OWN proximal_matching_loss(net, x, t, λ, dx, T(0.1), (;), (;))   # VD-M14: ζ is a scalar
        product = ProductRelation(m, m; weights=T[1, 2])
        @test_opt target_modules = OWN prior_field(product, x, (ps, ps), (st, st))
        # The component map captures and accumulates U, boxing both the running energy and its
        # addition (product.jl:168–173).
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_energy(product, x, (ps, ps), (st, st))))) <= 3
    end
    # The diffusion ELBO of test/bound.jl (LP-105 finding 2): zero reports on 1.13.1 and
    # 1.12.7, with JET 0.13.5 and 0.12.3.
    sched = VPSDE(βmin = 0.3, βmax = 3.0)
    f = DiffusionFactor((x = 2,), NoisePredictor(GaussianMixtureEps(sched, zeros(2, 1); s = 1.0), sched))
    ps, st = LuxCore.setup(Xoshiro(9002), f)
    times, x, rng = [0.1, 0.3, 0.6, 1.0], [0.4, -0.7], Xoshiro(9002)
    @test_opt target_modules = OWN free_energy_upper_bound(f, x, ps, st; times)
    @test_opt target_modules = OWN estimate_free_energy_upper_bound(f, x, ps, st; times, nsamples = 16, rng)
end

end
