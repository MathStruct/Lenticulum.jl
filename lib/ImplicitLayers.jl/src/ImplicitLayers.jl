"""
    ImplicitLayers

SciML's implicit layers — deep equilibrium networks and neural ODEs — as Lenticulum factors.
The **equilibrium** family of `Implicit Learners.md`, alongside `VariationalDiffusion.jl`'s
diffusion family.

## The thesis

`DeepEquilibriumNetworks.jl` and `DiffEqFlux.jl` both hand you an `AbstractLuxLayer`: a
function ``x \\mapsto y`` whose direction is fixed when you construct it. But both are built
*out of* a relation —

```math
\\text{DEQ:}\\quad z = g_\\theta(z,x)
\\qquad\\qquad
\\text{NeuralODE:}\\quad \\frac{dz}{dt} = f_\\theta(z,t)
```

— and the layer is that relation with one direction chosen and the solve sealed inside. So
there are two ways to wrap them, and the difference is the whole point of this package:

| wrapper | what you give it | polarities | what you get |
|---|---|---|---|
| [`LuxFactor`](@ref) | the assembled `DeepEquilibriumNetwork` / `NeuralODE` | **1** | graph membership; a Lux layer with extra steps |
| [`DEQFactor`](@ref) | the *cell* ``g_\\theta`` | **2** (if square) | the relation; solvable for either channel |
| [`NeuralODEFactor`](@ref) | the *dynamics* ``f_\\theta`` | **2**, always | both endpoint integrations; exactness depends on method |

`LuxFactor` works today on anything in the SciML ecosystem and asks nothing of it. The other
two need the inner network rather than the assembled layer, and give back the bidirectionality
the rest of the project is about.

## The files

| file | note | supplies |
|---|---|---|
| `solve.jl` | [[solve]] | Picard, dense/limited Broyden, `SolveReport`, preconditioned IFT |
| `deq.jl` | [[deq]] | `DEQFactor` — both solve polarities, first-order AD and dense HVP |
| `flow.jl` | [[flow]] | fixed-step RK, forwards **and backwards**, CNF divergence |
| `neuralode.jl` | [[neuralode]] | `NeuralODEFactor` — the flow relation |
| `luxfactor.jl` | [[luxfactor]] | `LuxFactor` — any Lux layer, one polarity |

Concept notes: [[The Equilibrium Family]], [[DEQ as a Relation]],
[[NeuralODE as an Invertible Factor]].

## Two properties worth knowing up front

**No hard SciML dependency.** Built-in root solvers and Euler/RK4 work without SciML.
Optional [`SciMLIntegrator`](@ref) uses `OrdinaryDiffEqCore`/`SciMLBase` and solver subpackages
such as `OrdinaryDiffEqTsit5` and `OrdinaryDiffEqSDIRK`. Explicit time reversal only
approximates the inverse of the numerical forward map; symmetric fixed-step methods on
matching grids can invert it up to nonlinear-solve tolerance. See [`inversion_kind`](@ref).
Optional DI derivatives accept a user-selected ADTypes backend. DEQ solves have IFT
rules in weak ChainRulesCore, ForwardDiff, EnzymeCore and Mooncake extensions.
Euler/RK4 endpoint flows use functional state threading with ForwardDiff, Zygote and
Mooncake, plus Enzyme with runtime activity enabled, for example
`AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))` (or Forward).
Plain `AutoEnzyme()` remains supported for DEQ and scored LuxFactor paths. Loading
SciMLSensitivity enables SciML endpoint derivatives with ForwardDiff/Zygote/Mooncake
and recursively empty Lux state. `DEQFactor(...; ift=KrylovIFT())` opts into
matrix-free first-order solves by ImplicitSolvers' GMRES (load DifferentiationInterface). Base derivative tools use
finite differences and remain small-system tools; see `solve.md` §4.

**Every inversion returns a `DiracBelief`.** A root-find and an ODE solve both produce a
*point*. `GaussianBelief` is now in `LenticulumCore`, so a Gaussian answer (a covariance pushed
through `deq_sensitivity`) is possible but not built yet. See [[The Equilibrium Family]] §5.
"""
module ImplicitLayers

using LinearAlgebra: LinearAlgebra, I, dot, lu, SingularException
using ImplicitSolvers: ImplicitSolvers, AbstractRootSolver, Picard, Broyden, LimitedBroyden,
    Tolerance, DenseSolve, adjoint_solve, fd_jacobian
import ImplicitSolvers: solve_root
using CommonSolve: CommonSolve   # init, solve! (ImplicitSolvers does not re-export them, C1)
using Random: Random, AbstractRNG
using LuxCore: LuxCore
using LenticulumCore: LenticulumCore
using Mycelium: Mycelium
using MyceliumLearning: MyceliumLearning     # the coupled replay of a DEQ (ext/ImplicitLayersDifferentiationInterfaceExt.jl)

# --- Shared belief helpers -------------------------------------------------
# Reading a *point* out of an incoming message. Every factor here needs it, and none of them
# needs anything else from a belief, because every solver in this package takes a point and
# returns a point. That narrowness is itself the finding recorded in
# `The Equilibrium Family.md` §5.
_get(inputs, k) = (inputs isa NamedTuple && haskey(inputs, k)) ? getfield(inputs, k) : nothing
_point(::Nothing) = nothing
_point(::LenticulumCore.TrivialBelief) = nothing
_point(b::LenticulumCore.DiracBelief) = _vec(b.value)
_point(::LenticulumCore.SampleBelief) = nothing   # a particle set has no single point
_point(b) = hasproperty(b, :η) ? _canonical_mean(b) : nothing
# Only the failures that mean "this belief has no mean" fall back to `nothing`: an
# improper belief's ArgumentError and a missing `belief_mean` method. Anything else
# — an unrelated error inside a caller's `belief_mean` — propagates (IL-L1-catch).
function _canonical_mean(b)
    try
        return LenticulumCore.belief_mean(b)
    catch err
        if err isa ArgumentError
            return nothing
        elseif err isa MethodError && err.f === LenticulumCore.belief_mean
            return nothing
        end
        rethrow()
    end
end
_vec(v::AbstractVector) = float.(v)
_vec(v::Real) = [float(v)]

include("solve.jl")
include("deq.jl")
include("flow.jl")
include("neuralode.jl")
include("point_game.jl")
include("luxfactor.jl")

# --- Solvers ---------------------------------------------------------------
export SolveReport, AbstractRootSolver, PicardSolver, BroydenSolver, LimitedBroydenSolver
export DenseIFT, KrylovIFT, JacobiIFT, BroydenIFT
export solve_root, fd_jacobian, ift_sensitivity

# --- DEQ -------------------------------------------------------------------
export DEQFactor, DEQModel, default_cell_input
export cell_value, solve_state, solve_input, deq_sensitivity, deq_hvp, solve_input_hvp
export inchannel, statechannel, indim, statedim

# --- Flows -----------------------------------------------------------------
export AbstractIntegrator, EulerIntegrator, RK4Integrator, SciMLIntegrator, nsteps
export isreversible, inversion_kind
export integrate, integrate_with_divergence

# --- NeuralODE -------------------------------------------------------------
export NeuralODEFactor, NeuralODEModel, default_dynamics_input
export vectorfield, flow_forward, flow_reverse, flow_logdet
export startchannel, endchannel

# --- Any Lux layer ---------------------------------------------------------
export LuxFactor, LuxModel, apply_layer

# `residual` is extended for both factor types; exported once.
export residual

end # module
