"""
    MyceliumLearning

Learning on a `Mycelium` factor graph: what changes the parameters, as opposed to what infers
the beliefs.

| file | what |
|---|---|
| `gradient.jl` | `free_energy_gradient` of a graph (the envelope gradient at fixed factor beliefs, LP-020) and `parameter_step` |
| `gradient_couplings.jl` | per-edge couplings: replay of a finite schedule, score estimates, `StraightThroughFactor` |
| `graph_adjoint.jl` | the implicit adjoint of a converged message fixed point |
| `gradient_semantics.jl` | `gradient_semantics`: which of these derivatives a call returns |
| `em.jl` | closed-form M-steps from cluster beliefs: `em_step`, `fit_em`, the `m_step` hook |
| `collapsed_em.jl` | `collapsed_em_step`: the M-step with intermediate variables integrated out |
| `edge_diagnostics.jl` | what each edge of a fitted structure is worth: usage, gain, value, stability |
| `edge_gates.jl` | whether each candidate edge exists: spike-and-slab gates from one Gaussian inference |
| `structure_search.jl` | a beam search over structures, for any moves, fit and score |
| `hypergradient.jl` | `hypergradient`: how an outer objective depends on hyperparameters through a fit |
| `sample_gradient.jl` | the gradient averaged over the samples of a `SampleBuffer` |
| `energy_discrepancy.jl` | `energy_discrepancy`: a loss for one learned energy that is no normalised density of its data |
| `energy_level.jl` | `energy_level`: the constant that makes an energy a normalised density, with its standard error |

Inference (graphs, messages, schedules, plates, cluster nodes, the free energy itself) is in
`Mycelium`, which does not depend on this package. A factor type opts in to learning by
implementing `Mycelium.factor_belief` and `Mycelium.belief_free_energy` (for the gradient)
and `MyceliumLearning.m_step` (for EM).
"""
module MyceliumLearning

import Adapt

import CommonSolve: init, solve, solve!
import ImplicitSolvers
using Random: Random, AbstractRNG
using LuxCore: LuxCore
using LinearAlgebra: LinearAlgebra
using LenticulumCore: LenticulumCore, DiagonalCoupling, GaussianBelief
using Mycelium: Mycelium

# The names of Mycelium this package uses or adds methods to. Generated from the sources; add a
# name here when a new one is needed.
import Mycelium:
    Absorbing, AbstractMessageStore, BeliefPropagation, ClusterFactor, ClusterForm,
    FactorGraph, FloodingSchedule, ForwardBackwardSchedule, FrozenClusterBelief,
    FrozenClusterBeliefs, GibbsSampler, GradientDescent, InputFactor, MeanField, Message, MessageStore,
    MessageTask, ResidualSchedule, SampleBuffer, SequentialSchedule, TreeSchedule, _EnergyRow,
    _active_indices, _beliefs_scalar, _check_energy_edges, _check_parameter_keys, _energy_rows,
    _factor_nodes, _factor_parameters, _gather_active, _indexed, _inputs, _key_groups, _key_node,
    _mask_gradient, _polarity, _row_messages, _stored, _subtree, _switch_columns, _variable_nodes,
    _node_weight, _node_weights, _Observation, _only_data, _variable_term, _weigh_terms, _without_factors,
    all_tasks, as_cluster, available_channels, belief_distance, belief_free_energy,
    belief_logdensity, can_absorb, can_emit, check_legal, cluster_form, damp, emits,
    excluded_marginal, first_replicas, factor_belief, factor_beliefs, factor_free_energies, factor_message,
    factornode, has_to_variable, islegal, issink, learns_unnormalised, local_free_energy, marginal, marginals_into,
    mean_field_energy, messages_into, nedges, parameter_keys, pin!, point, propagate!, reinit!, reset!,
    replica_free_energies, resolve_polarity, rule_get, rule_put, sample_weights,
    step!, sweep!, tasks, transfer, uses_cavity, with_data

include("gradient.jl")
include("gradient_couplings.jl")
include("graph_adjoint.jl")
include("gradient_semantics.jl")
include("sample_gradient.jl")
include("em.jl")
include("collapsed_em.jl")
include("structure_scores.jl")
include("edge_diagnostics.jl")
include("edge_gates.jl")
include("structure_search.jl")
include("train.jl")
include("hypergradient.jl")
include("energy_discrepancy.jl")
include("energy_level.jl")
include("portable.jl")

export laplace_evidence, LaplaceEvidence, predictive_free_energy
export edge_gates, EdgeGates, fit_edge_gates, GateFit, gated_marginals
export structure_search, StructureSearch, subset_moves
export edge_diagnostics, EdgeCandidate, EdgeDiagnostics, without_edge
export train!, check_rule
export hypergradient
export energy_discrepancy, perturbed_points, GaussianPerturbation, LabelPerturbation
export energy_level
export gradient_semantics, GradientSemantics
export parameter_step, GradientEstimate, StraightThroughFactor, sample_gradient
export collapsed_em_step, offset_parameters, learns_offsets, learns_only_offsets
export em_step, em_step!, RunningStatistics, fit_em, m_step, m_step_signature, moment_statistics, MomentStats
# The problem/cache form of EM (Q11c, C9). The verbs are CommonSolve's and are not re-exported
# (see Mycelium.jl); `step!` and `reinit!` are exported by Mycelium.
export EMProblem, EM, EMCache

end # module
