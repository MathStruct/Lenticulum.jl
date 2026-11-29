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
        @test_opt target_modules = OWN reddiff_solve(p, cfg, x, zero, Bool[true, false], ps, st)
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
        # Parameter-tree precision selection builds an abstract vector of candidates, then
        # dispatches on the resulting type for eps and tolerance arithmetic (implicit.jl:377–389).
        @test length(JET.get_reports((@report_opt target_modules = OWN default_tolerance(m, x, ps)))) <= 6
        @test_opt target_modules = OWN prior_field(m, x, ps, st)
        @test_opt target_modules = OWN prior_jacobian(m, x, ps, st)
        @test_opt target_modules = OWN prior_vjp(m, x, dx, ps, st)
        @test_opt target_modules = OWN prior_jvp(m, x, dx, ps, st)
        @test_opt target_modules = OWN implicit_residual(m, x, x, ρ, ps, st)
        @test_opt target_modules = OWN implicit_energy(m, x, ps, st)
        k = KrylovSolve(; restart=2, lanczos=2, probes=2)
        # Precision selection erases the type used for eps. The single-column closures capture
        # reassigned st and z, which erases the free coordinates, column solve arguments and result
        # (implicit.jl:380–389,446–492).
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_infer(m, x, ρ, ps, st; tol)))) <= 19
        # The tolerance and boxed st/z affect the column solve and result as in the dense path. The
        # Krylov Lanczos call also receives an abstract operator closure
        # (implicit.jl:380–389,446–492, krylov.jl:173).
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_infer(m, x, ρ, ps, st; tol, linsolve=k)))) <= 20
        # Precision selection loses the tolerance type. The batched callbacks capture reassigned J
        # and produce abstract model and stability vectors for the column driver
        # (implicit.jl:380–389, many.jl:129,155–188, ImplicitSolvers/descent.jl:177–186). Float64,
        # Julia 1.13.1: 16, Julia 1.12.7: 14. Float32, Julia 1.13.1: 22, Julia 1.12.7: 14.
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_infer_many(m, X, ρ, ps, st; tol)))) <= (T === Float64 ? 16 : 22)
        sol, _ = implicit_infer(m, x, ρ, ps, st; tol)
        # The Krylov linear init passes an abstract eltype to _init_linear. Abstract adjoint vector
        # types carry into the pullback's signed and masked broadcasts
        # (ImplicitSolvers/linsolve.jl:223, implicit.jl:609–618).
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_pullback(m, sol, x, ρ, dx, ps, st; linsolve=k)))) <= 9
        @test_opt target_modules = OWN implicit_laplace(m, sol, ρ, ps, st)
        @test_opt target_modules = OWN laplace_belief(m, sol, ρ, ps, st)
        @test_opt target_modules = OWN ridge_residual(m, x, ps, st; codim=1)
        # The tolerance path loses the element type and st is captured and reassigned across
        # starts. Abstract solutions carry to root ordering (implicit.jl:380–389,
        # answers.jl:33–50).
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_roots(m, x, ρ, ps, st; nstarts=2, tol)))) <= 9
        # The multi-start driver boxes st and loses the tolerance and solution types, propagating
        # to covariance and weight collection and mixture construction (implicit.jl:380–389,
        # answers.jl:33–50,308–318).
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_mixture(m, x, ρ, ps, st; nstarts=2, tol)))) <= 19
        # The query driver retains the default-tolerance and boxed-state inference path. Captured
        # sol and abstract root/conditioning values propagate to the report's stability flags and
        # constructor (implicit.jl:377–492, report.jl:95–118).
        @test length(JET.get_reports((@report_opt target_modules = OWN query_report(m, x, ρ, ps, st; solution=sol, nstarts=2)))) <= 40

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
        # The fixed-point closure captures reassigned st and u. The abstract proximal result
        # dispatches in the free-coordinate update, residual norm and solution construction
        # (proxdm.jl:232–250).
        @test length(JET.get_reports((@report_opt target_modules = OWN prox_infer(prox, x, ρ, t, ps, st; λ, tol)))) <= 13
        if T === Float32
            # A Float32 x with this Float64 schedule: x starts Float32 and becomes Float64 at the first
            # proximal step (the schedule's γ and the Float64 time grid, proxdm.jl:179–198), so x and
            # score are not inferred in the loop. Under Q4's rule the working type is Float64 here;
            # promoting x to it before the loop is Q24's open part. Julia 1.13.1: 27, 1.12.7: 24.
            @test length(JET.get_reports((@report_opt target_modules = OWN proxdm_sample(prox, s, x, ps, st; steps=20, rng)))) <= 27
        else
            @test_opt target_modules = OWN proxdm_sample(prox, s, x, ps, st; steps=20, rng)
        end

        f = DiffusionFactor((x=1, y=1), p; prox=ImplicitProx(nodes; λ))
        pol = Polarity((x=Observed(), y=Unobserved()), (x=T(Inf), y=zero(T)))
        inputs, prior = (x=DiracBelief(x[1:1]),), DiracBelief(x[2:2])
        @test_opt target_modules = OWN statedim(f)
        # The range-building closure captures and mutates the running offset o, making its
        # additions and range construction dynamic (factor.jl:79–82).
        @test length(JET.get_reports((@report_opt target_modules = OWN blockranges(f)))) <= 5
        # The captured offset o erases the range type, so assigning the per-channel precision
        # dispatches (factor.jl:79–82,190).
        @test length(JET.get_reports((@report_opt target_modules = OWN precision_vector(f, pol)))) <= 6
        # The range closure and prior-range closure capture o and offset. This erases range and
        # gathered prior types at the dimension check and assignment (factor.jl:79–82,226–242).
        @test length(JET.get_reports((@report_opt target_modules = OWN assemble_state(f, inputs, prior, pol)))) <= 10
        @test_opt target_modules = OWN assemble(f, pol, ps, st)
        # The initial coordinates use boxed block and prior offsets. Abstract tolerance selection
        # and the st/z captures in the single-query driver reach the solve and solution constructor
        # (factor.jl:79–82,226–242, implicit.jl:380–492).
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_solution(f, pol, inputs, prior, ps, st)))) <= 30
        # Boxed block and prior offsets and the implicit driver erase coordinates and solution
        # types. JET also sees all implicit message branches, including the captured D and abstract
        # mixtures and Gaussian precision algebra (factor.jl:79–82,226–242,386,
        # implicit.jl:377–492, implicit_factor.jl:130–154).
        @test length(JET.get_reports((@report_opt target_modules = OWN factor_message(f, :y, pol, inputs, prior, ps, st)))) <= 60
        # Erased block/prior offsets and the captured state in the root solve propagate to the
        # adjoint's mask assignment and cotangent extraction (factor.jl:79–82,190,226–242,
        # implicit.jl:380–492, implicit_factor.jl:100–113).
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_factor_pullback(f, pol, inputs, prior, (y=dx[2:2],), ps, st)))) <= 38

        @test_opt target_modules = OWN denoising_gradient(p, x, t, dx, ps, st)
        @test_opt target_modules = OWN block_times(rng, p, 2)
        # JET reaches its recursion limit in the held-out score closure and dispatches on the
        # resulting abstract vector to pick and index the best bandwidth (kernel.jl:46–51).
        @test length(JET.get_reports((@report_opt target_modules = OWN kde_bandwidth(centers; candidates=T[0.1, 0.2], rng)))) <= 3
        @test_opt target_modules = OWN density_lambda(s, nodes)
        # The reverse query passes through the same precision-selection and boxed state path as
        # implicit_infer. JET loses the returned solution type when computing the error norm
        # (implicit.jl:380–492, answers.jl:86–87).
        @test length(JET.get_reports((@report_opt target_modules = OWN round_trip(m, sol, x, ρ, ps, st; tol)))) <= 24
        @test_opt target_modules = OWN implicit_sample(m, x, ρ, ps, st; n=1, steps=2, rng)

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
        # Multi-start inference erases tolerance and solution types and boxes st, then the abstract
        # mixture reaches categorical_answer. Runtime slice arithmetic also dispatches
        # (implicit.jl:377–389, answers.jl:33–50,308–318,467–468). Julia 1.13.1: 23, Julia 1.12.7:
        # 22.
        @test length(JET.get_reports((@report_opt target_modules = OWN implicit_classify(m, x, ρ, ps, st; label=2:2, classes=centers[2:2,:], nstarts=2)))) <= 23
        reference = coverage_reference(m, centers, ps, st; t, draws=1, ncal=2, rng)
        # The calibration comprehensions capture reassigned C and idx, erasing the estimate's type
        # in the batched/noise, distance and score loop (coverage.jl:61,75–83).
        @test length(JET.get_reports((@report_opt target_modules = OWN coverage_reference(m, centers, ps, st; t, draws=1, ncal=2, rng)))) <= 15
        @test_opt target_modules = OWN coverage(reference, x)
        report = first(query_report(m, x, ρ, ps, st; solution=sol, nstarts=2))
        @test_opt target_modules = OWN trusted(report)

        psol, _ = prox_infer(prox, x, ρ, t, ps, st; λ, tol)
        # The linear solver's working type is inferred as DataType, and the resulting abstract
        # solve vector reaches the pullback's coordinate and parameter updates
        # (ImplicitSolvers/linsolve.jl:223, proxdm.jl:390–400). Julia 1.13.1: 7, Julia 1.12.7: 1.
        @test length(JET.get_reports((@report_opt target_modules = OWN prox_pullback(prox, psol, x, ρ, t, dx, ps, st; λ)))) <= 7
        net = ProxNetwork(LinearProx(), s)
        @test_opt target_modules = OWN proximal(net, x, t, λ, (;), (;))
        @test_opt target_modules = OWN proximal_matching_loss(net, x, t, λ, dx, dx, (;), (;))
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
