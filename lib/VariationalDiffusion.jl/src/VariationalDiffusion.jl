"""
    VariationalDiffusion

A diffusion model as a **statistical game**: the third of the three
`Implicit Learners.md` families, and the only one whose Bayesian inversion is neither exact
nor a root-find but a *proximal solve*.

## The chain

1. `schedule.jl` — the **VP-SDE** of Song et al. 2021 (arXiv:2011.13456), presented through
   its perturbation kernel ``p_{0t}(x_t\\mid x_0) = \\mathcal{N}(\\alpha_t x_0, \\sigma_t^2 I)``
   with ``\\alpha_t^2 + \\sigma_t^2 = 1``.
2. `predictor.jl` — [`NoisePredictor`](@ref) wraps any **Lux model** as
   ``\\varepsilon_\\theta(x,t)`` and derives from it the score ``-\\varepsilon_\\theta/\\sigma_t``
   and Tweedie's denoiser ``(x - \\sigma_t\\varepsilon_\\theta)/\\alpha_t``.
3. `reddiff.jl` — [`REDDiff`](@ref), the proximal operator of Mardani et al. 2023
   (arXiv:2305.04391): variational inference with a point-mass posterior, whose regulariser
   gradient is ``\\mathbb{E}_{t,\\varepsilon}[\\lambda_t(\\varepsilon_\\theta(x_t,t)-\\varepsilon)]``
   under a stop-gradient.
4. `factor.jl` — [`DiffusionFactor`](@ref), where `ImplicitREDDiff.md`'s selection matrices
   ``P_{in} + P_{out} + P_{latent} = \\mathrm{Id}`` become a `LenticulumCore.Polarity` and

   ```math
   E(x_0, x) = \\underbrace{\\mathbb{E}_{t,\\varepsilon}\\bigl[\\omega(t)\\|\\varepsilon_\\theta(\\alpha_t x + \\sigma_t\\varepsilon,t)-\\varepsilon\\|^2\\bigr]}_{\\text{denoising surrogate}}
   \\;+\\; \\underbrace{\\tfrac12\\|P(x_0-x)\\|^2}_{\\text{energy } \\mathbf{l}^c}
   ```

## Two things worth knowing before reading the code

**No automatic differentiation anywhere.** RED-Diff's stop-gradient means the denoiser's
Jacobian is never formed, and the clamp's gradient is ``P^2(x-x_0)`` in closed form. So the
entire RED-Diff inversion is forward passes plus arithmetic. The solver code for implicit
and proximal inference uses `ImplicitSolvers`. The model wrapper only needs `LuxCore`'s
`AbstractLuxLayer` interface.

**The inversion returns a `DiracBelief`,** because RED-Diff's variational family is
``\\mathcal{N}(\\mu,\\sigma^2 I)`` with ``\\sigma\\to 0``. That is the paper's own choice, not
a simplification made here, and it has consequences on a graph — see `factor.md` §5.

Concept notes are in `vault/Families/Diffusion/`; per-file implementation notes sit next to
each source file, per `vault/Start Here.md`.
"""
module VariationalDiffusion

import ImplicitSolvers
using LinearAlgebra: LinearAlgebra, I, norm, dot, Diagonal, Symmetric, isposdef, eigen
using Random: Random, AbstractRNG
using LuxCore: LuxCore
using LenticulumCore: LenticulumCore, PropertyCheck, property_checks, property_check,
    property_status, all_verified, has_violations, properties_with_status, _show_check_line
using Mycelium: Mycelium

include("schedule.jl")
include("predictor.jl")
include("reddiff.jl")
include("analytic.jl")
include("kernel.jl")
include("krylov.jl")
include("implicit.jl")
include("orbits.jl")
include("energy_network.jl")
include("answers.jl")
include("sampler.jl")
include("coverage.jl")
include("many.jl")
include("cost.jl")
include("product.jl")
include("derivatives.jl")
include("twisted.jl")
include("report.jl")
include("proxdm.jl")
include("factor.jl")
include("bound.jl")
include("implicit_factor.jl")
include("proxdm_factor.jl")

# --- Schedules -------------------------------------------------------------
export AbstractNoiseSchedule, VPSDE
export beta, integrated_beta, alpha, sigma, snr, drift, diffusion
export perturb, sample_time, marginal_variance

# --- The noise predictor ---------------------------------------------------
export NoisePredictor, DeviceTransfer, NoiseBlocks, nblocks, noise_schedule, epsilon, score, denoise, denoising_loss

# --- RED-Diff --------------------------------------------------------------
export REDDiff, reddiff_weight, regulariser_gradient, reddiff_solve, calibrate_lambda

# --- The factor ------------------------------------------------------------
export DiffusionFactor, DiffusionModel
export statedim, blockranges, precision_vector, assemble_state

# --- Closed-form predictors (oracles) ----------------------------------------
export GaussianMixtureEps, mixture_logdensity, epsilon_jacobian, epsilon_vjp_params
export epsilon_jacobian_block, epsilon_vjp_input, epsilon_jvp_input
export kde_predictor, kde_bandwidth, OnlineKDE, observe!

# --- Implicit inference and its backward pass -----------------------------
export FieldNodes, field_nodes, noisefree_nodes, ImplicitDiffusion, ImplicitSolution, conditional_levels
export prior_field, prior_jacobian, prior_vjp, prior_jvp, implicit_residual, implicit_infer, implicit_pullback, default_tolerance
export AbstractLinearSolve, DenseSolve, KrylovSolve
export orbit_tangents
export implicit_gradient, DerivativePolicy, BranchDerivative, UnrolledDerivative, ExpectationDerivative, ObservableDerivative
export ImplicitProx, implicit_solution, implicit_factor_pullback

# --- Proximal diffusion models (ProxDM) ----------------------------------------
export EnergyNetwork, GaussianReference, energy, implicit_energy, denoising_gradient, block_times
export implicit_roots, round_trip, ridge_residual, implicit_laplace, density_lambda, laplace_belief, implicit_mixture, implicit_sample
export categorical_answer, code_posterior, calibrate_temperature, implicit_classify, implicit_infer_many
export pass_costs, root_cost, classifier_cost, break_even_classes
export CoverageReference, coverage_reference, coverage
export QueryReport, query_report, trusted
export PropertyCheck, property_checks, property_check, property_status, all_verified, has_violations, properties_with_status
export AbstractImplicitRelation, ProductRelation
export AbstractProximalPredictor, proximal, ProxNetwork, MixtureProx
export proxdm_sample, prox_infer, proximal_matching_loss
export prox_pullback, prox_vjp_input, prox_vjp_params, prox_jacobian, ProxDM

"""
    clear_reactant_cache!()

Release cached strong references to compiled Reactant programs and their
predictors after loading Reactant. Calls already using an entry may finish.
"""
function clear_reactant_cache! end
export clear_reactant_cache!

end # module
