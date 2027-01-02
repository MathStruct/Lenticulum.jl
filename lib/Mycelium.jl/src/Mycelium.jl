"""
    Mycelium

Factor graphs and message passing for Lenticulum.jl.

`LenticulumCore` says what a **factor** is (a parameterized statistical game); `Mycelium`
says how factors are **wired** and in what **order** they talk. It is the layer that has no
counterpart in Lux, because in Lux the wiring is a DAG and the order is implied by it.

## The design in five sentences

1. The graph is **bipartite**: variables are wires, factors are nodes. Everything with
   content is a factor — data, priors, losses and optimisers included, following AutoBayes
   Remark 24. See `factors.jl`.
2. Edges are **directed**, and carry one of `Emitting`, `Absorbing`, `Bidirectional`. A
   bidirectional edge is exactly what "implicit" means.
3. A **factor → variable message is an inversion** ``c'_\\pi``: the target channel becomes
   `Unobserved()`, the channels with incoming messages become `Observed()`, the rest
   `Latent()`, and `assemble` + `invert` do the rest. See `polarity_resolution.jl`.
4. **Scheduling** is the whole problem. On a tree, two sweeps are exact; off a tree you are
   running loopy BP and nothing is guaranteed. See `schedules.jl`.
5. The **free energy** of a graph is the Bethe form: energies add, entropies get a counting
   correction ``(1-d_v)``. That is the same energy/entropy asymmetry AutoBayes identifies,
   one level up. See `free_energy.jl`.

## Two acyclicity notions, not one

| predicate | about | decides |
|---|---|---|
| `istree(g)` | the **undirected** bipartite graph | whether message passing is **exact** |
| `isdag(g)` | the **directed** multigraph | whether the graph is **Lux-compatible** |

They are independent, and confusing them is the commonest way to be wrong about a factor
graph.

Concept notes are in `vault/Factor Graphs/`; per-file implementation notes sit next to each
source file.
"""
module Mycelium

import Adapt

import CommonSolve: init, solve, solve!, step!

using OhMyThreads: DynamicScheduler, Scheduler, SerialScheduler, tforeach
using Random: Random, AbstractRNG
using LuxCore: LuxCore
using LenticulumCore: LenticulumCore, AbstractGradientCoupling, DiagonalCoupling,
    GaussianBelief, PropertyCheck, property_checks, property_check, property_status,
    all_verified, has_violations, properties_with_status, _show_check_line,
    dimension, isproper
using LinearAlgebra: LinearAlgebra, logdet

using LenticulumCore: _first_device, _isimpossible, _device_leaf, _on_device, _matrix, _vector, _entry, _only_entry,
    _host_spectral, _symmetric_cholesky, _cholesky_pivots, _device_diag, _zeros_like, _host_values

include("graph.jl")
include("polarity_resolution.jl")
include("blocks.jl")
include("messages.jl")
include("schedules.jl")
include("rounding.jl")
include("passing.jl")
include("plates.jl")
include("anderson.jl")
include("spectrum.jl")
include("free_energy.jl")
include("graph_batch.jl")
include("factors.jl")
include("exposure.jl")
include("gaussian.jl")
include("sampling.jl")
include("cluster.jl")
include("cluster_batch.jl")
include("overlay.jl")
include("edits.jl")
include("incremental.jl")
include("chain.jl")
include("kalman.jl")
include("trajectory.jl")
include("grouped.jl")
include("provenance.jl")
include("budgeted.jl")

# --- Graph -----------------------------------------------------------------
export FactorGraph, GraphBuilder, VariableNode, FactorNode, Edge
export AbstractMessageRule, BeliefPropagation, MeanField, ExpectationPropagationRule, MixtureReduction
export ep_message, ep_project, ep_divide, ep_block, mixture_message, reduce_message, reduce_mixture
export OverlayFactor
export cluster, as_cluster, ClusterFactor, ClusterForm, TableFactor, FrozenClusterBeliefs, cluster_form, cluster_switch, cluster_parameters, cluster_marginal, overlap_groups, FrozenClusterBelief
export remove_factor!, remove_variable!, disconnect!, replace_factor!, transfer, first_replicas
export IncrementalInference, IncrementalReport, edit!
export variable!, factor!, connect!, build, validate, validate_parameters
export EdgeDirection, Bidirectional, Emitting, Absorbing, emits, absorbs
export nvariables, nfactors, nedges, variable, factornode
export edges_of_factor, edges_of_variable, variable_degree, factor_degree, channels_of
export euler_characteristic, isconnected, istree, isdag, topological_order, leaves
export learnable_factors, parameter_key, parameter_keys, tied_factors
export Plate, PlateBuilder, plate!, plates, replica_name, PlateSchedule, plate_schedule, as_plate, graph_batch, batch_parameters, replica_free_energies

# --- Polarity --------------------------------------------------------------
export PolarityError, resolve_polarity, check_legal, can_emit, can_absorb
export legal_targets, legal_sources

# --- Messages --------------------------------------------------------------
export Message, MessageStore, reset!, pin!, unpin!, combine, combine_with_overlap, belief_logdensity, belief_distance, relative_residual
export marginal, excluded_marginal, damp, can_damp, exact_messages, repeatable_messages, message_uses_cavity
export has_to_variable, has_to_factor
export BeliefBlock, TrivialBlock, PointBlock, GaussianBlock, CategoricalBlock, MixtureBlock, ComponentMixtureBlock, VectorBlock, belief_block, replica, replicas, nreplicas

# --- Schedules -------------------------------------------------------------
export AbstractSchedule, MessageTask, tasks, all_tasks, islegal
export ChainSchedule, chain_schedule, smooth_chain, chain_potentials, kalman_smoother, smooth_trajectory, TrajectoryReport
export SequentialSchedule, FloodingSchedule, TreeSchedule, ForwardBackwardSchedule,
    ResidualSchedule
export flooding_schedule, tree_schedule, GroupedSchedule, grouped_schedule, linear_relation, spanning_tree_schedule, AndersonSchedule, anderson_restarts, sweep_spectrum, SweepSpectrum, forward_backward_schedule, HybridSchedule, hybrid_schedule

# --- Passing ---------------------------------------------------------------
export factor_message, factor_messages, mean_field_message, mean_field_energy, available_channels, step!, sweep!, propagate!, infer!
export ConvergenceReport
export PropertyCheck, property_checks, property_check, property_status, all_verified, has_violations, properties_with_status
export Provenance, declared_provenance, check_composition, CompositionReport   # declared before wiring (I56)
export InferenceBudget, InferenceMethod, InferenceAnswer, InferenceRefusal, inference_methods, budgeted_infer, isrefused   # I55
# The problem/cache form of inference (Q11c, C8). `init`, `solve` and `solve!` are CommonSolve's
# verbs and are not re-exported: user code defines its own `solve` (`examples/regime_lines.jl`), and
# a re-export would refuse that definition. Callers write `using CommonSolve: init, solve!` (or
# `using Mycelium: init, solve!`). `step!` was exported before and is now CommonSolve's function.
export reinit!, marginals, InferenceProblem, InferenceCache

# --- Sampling --------------------------------------------------------------
export sample_belief, GibbsSampler, GibbsState, gibbs_init, gibbs_sweep!, gibbs_points
export factor_residual_moments, AbstractSampleFilter, WindowFilter, DecayFilter
export SampleBuffer, record!, advance!, sample_weights, energy_moments, free_energy_mean
export residual_moments

# --- Free energy -----------------------------------------------------------
export counting_number, bp_degree, counting_numbers, total_counting_number, variable_entropy
export factor_free_energies, variable_corrections, messages_into, variable_free_energy
export bethe_free_energy, chain_free_energy   # scalar_free_energy extends LenticulumCore's

# --- Factors ---------------------------------------------------------------
export learns_unnormalised, local_free_energy, local_free_energies, factor_beliefs, belief_free_energies, marginals_into, uses_cavity, issink, point, factor_belief, belief_free_energy
export DataFactor, InputFactor, with_data, PriorFactor, LossFactor, RelayFactor, OptimiserFactor
export ExposedFactor, expose, supports_parameter_polarity, parameter_message, parameter_free_energy
export AbstractUpdateRule, GradientDescent, Momentum, Nesterov
export rule_get, rule_put, optimiser_step

end # module
