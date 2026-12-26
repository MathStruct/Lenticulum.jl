#overview

> What the cloud session "Lenticulum Lean" does next, what it finished, and what it asks. The session keeps this note itself. The rules
> are in `AGENTS.md`, "The cloud sessions". Its field: the theorems of the vault in Lean.

> Sources: original to this repository; [[Feature Backlog]], [[Status]], `AGENTS.md`

**Sections of the backlog:** [[Backlog V Formal Verification]].

## Next, in this order

0. No new task is started for now, on request of the session "Lenticulum Arch" (2026-12-26). Until the user says otherwise the session only corrects its open pull requests.
1. After V114: damping while the precisions still change, and a better constant than 1/1350 in the rate ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]).
   After V103: whether the full covariances of random covers are bounded in the mean with probability tending to one ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]). With a margin this needs a theorem like that of Bordenave and Collins, which is far from Mathlib.
2. New rows for derivations without Lean proofs, found by a search for notes without a Lean pointer.
3. Every labelled theorem, proposition and lemma of the vault has a row in the table (compared on 2026-12-24).
4. Look for theorems of the vault without a row in [[Formal Verification in Lean]]. Add a row to the backlog for each one worth proving, with the most used first, and go on with those. Theorems that a solver or a certificate in the library relies on come before the others.

A row that turns out to be too large is split: do the first part, and write the rest as a row of its own.

## Done, not yet moved to the done note

- **V114** (2026-12-26, branch `claude/lean-v114`, on top of `claude/lean-v113`, not reviewed): how fast the damped sweeps converge under the condition of V113
  ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean (`lean/Lenticulum/DampingRate.lean`) and in `bench/bp_damping_vector.jl`. Parts of the proofs in `DampingEdge.lean` and `DampingVector.lean` are lemmas of their own now
  (`coordinates`, `from_edges`), and `edge_graph` takes the inequality for one edge as an assumption (`EdgeBound`); the other statements are the same. For a reviewer, definitions and statements only: `damping_rate`, `gap`, `near`, `EdgeBound`,
  `from_edges`, `coordinates`, `powers_rate`, and the paragraph "How fast the damped sweeps converge" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build, the script in full and at smoke size. Not checked: the
  Julia suites were not run (no package changed), the API docs were not built, and no other model family has read the statements.
- **V113** (2026-12-25, branch `claude/lean-v113`, on top of `claude/lean-v112`, not reviewed): the condition for damping and the damping 1/15 for variables with several components, on graphs with any edges
  ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean (`lean/Lenticulum/DampingVector.lean`, `DampingEdge.lean`, `DampingNumbers.lean`) and `bench/bp_damping_vector.jl`. For a reviewer, definitions and statements only: `ones`,
  `around`, `mixed`, `damping_vector`, `eigen_zero`, `eigen_three`, `edge`, `rf`, `len2`, and the paragraph "The condition for variables with several components" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build,
  the new script in full and at smoke size. The Julia suites were not run (no package changed); the API docs were not built.
- **V112** (2026-12-25, branch `claude/lean-v112`, on top of `claude/lean-v111`, not reviewed): under the condition of V111 every damping up to 1/15 is enough
  ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean (`lean/Lenticulum/DampingSize.lean`; parts of the proofs in `DampingCondition.lean` are lemmas of their own now, its statements are the same) and in `bench/bp_damping_condition.jl`.
  For a reviewer, definitions and statements only: `damping_size`, `eigen_le`, `eigen_disc`, `pair_size`, `no_eigen`, `fixed_point`, and the paragraph "How much damping is enough" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the
  vault build, the script in full and at smoke size. The Julia suites were not run (no package changed); the API docs were not built.
- **V111** (2026-12-25, branch `claude/lean-v111`, on top of `claude/lean-v110`, not reviewed): a condition on the joint precision alone under which damped Gaussian belief propagation converges
  ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean (`lean/Lenticulum/DampingCondition.lean`) and `bench/bp_damping_condition.jl`. For a reviewer, definitions and statements only: `mix`, `pair_bound`, `eigen_re`, `damping`, `mix_dominant`,
  `pos_of_mix`, `mix_four`, and the paragraph "A condition on $J$ for damping" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build, the new script in full and at smoke size. The Julia suites were not run (no package
  changed); the API docs were not built.
- **V110** (2026-12-25, branch `claude/lean-v110`, on top of `claude/lean-v109`, not reviewed): when the means of Gaussian belief propagation converge, and two models with a positive definite joint precision where they do not
  ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean (`lean/Lenticulum/MeanConvergence.lean`) and `bench/bp_means_diverge.jl`. For a reviewer, definitions and statements only: `homog`, `damp`, `means_iff`, `damped_iff`, `own`,
  `coupling`, `whole_pair`, `precisions_converge`, `four`, `ten`, and the paragraph "When the means converge" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build, the new script in full and at smoke size. The Julia
  suites were not run (no package changed); the API docs were not built.
- **V109** (2026-12-25, branch `claude/lean-v109`, on top of `claude/lean-v108`, not reviewed): the Fisher metric for parameters in the linear maps of a Gaussian factor graph, and how it compares with the Gauss–Newton metric
  ([[RQ-005 A Chain Rule for the Fisher Metric on Factor Graphs]]), in Lean (`lean/Lenticulum/FisherMaps.lean`). For a reviewer, definitions and statements only: `seenCov`, `entry`, `moved`, `pushed`, `source`, `difference`, `gauss`,
  `canonical_fisher`, `model_fisher`, `metric_local`, `loopy_seen`, `loopy_columns`, `le_twice`, `sharp`, `gauge`, `unfitted`, and the paragraph "Parameters in the linear maps" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the
  vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V108** (2026-12-25, branch `claude/lean-v108`, on top of `claude/lean-v107`, not reviewed): the Fisher metric for parameters in the precisions of a linear Gaussian factor graph
  ([[RQ-005 A Chain Rule for the Fisher Metric on Factor Graphs]]), in Lean (`lean/Lenticulum/FisherPrecision.lean`, `lean/Lenticulum/GaussianMoments.lean`). For a reviewer, definitions and statements only: `Der`, `logDensity`, `score`, `fisher`,
  `spread`, `model_fisher`, `loopy_spread`, `local_le`, `spread_exact`, `loop_spread`, `lin`, `quad`, `wick_four`, `quad_quad`, and the paragraph "Parameters in the precisions" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the
  vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V107** (2026-12-25, branch `claude/lean-v107`, on top of `claude/lean-v106`, not reviewed): the exact Fisher metric times a vector from loopy Gaussian belief propagation, with hidden variables
  ([[RQ-005 A Chain Rule for the Fisher Metric on Factor Graphs]]), in Lean (`lean/Lenticulum/FisherLoopy.lean`). For a reviewer, definitions and statements only: `Hidden`, `cutS`, `cutR`, `pot`, `cutPot`, `estimate`, `loopy_metric`, `loopy_exists`,
  `loopy_small`, `upper_clamp`, `potential_exists`, and the paragraph "The exact metric from loopy propagation" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API
  docs were not built.
- **V106** (2026-12-25, branch `claude/lean-v106`, on top of `claude/lean-v105`, not reviewed): a chain rule for the Fisher metric on Gaussian trees with hidden variables
  ([[RQ-005 A Chain Rule for the Fisher Metric on Factor Graphs]]), in Lean (`lean/Lenticulum/FisherTree.lean`). For a reviewer, definitions and statements only: `look`, `inner`, `pad`, `Follows`, `block`, `along`, `left_clamp`, `seen_eq`,
  `metric_mulVec`, `separator`, `tree_cov`, `cov_zero`, `tree_entry`, `prec_follows`, and the paragraph "A chain rule on Gaussian trees, with hidden variables" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build.
  No Julia suite (no Julia code changed); the API docs were not built.
- **V105** (2026-12-25, branch `claude/lean-v105`, on top of `claude/lean-v104`, not reviewed): the Fisher metric of linear Gaussian factor graphs ([[RQ-005 A Chain Rule for the Fisher Metric on Factor Graphs]]), in Lean
  (`lean/Lenticulum/FisherGaussian.lean`). For a reviewer, definitions and statements only: `logDensity`, `score`, `fisher`, `prec`, `mid`, `rest`, `localMetric`, `fullMetric`, `seenMetric`, `loop`, `loss`, `descent`, `step`, `gaussian_fisher`,
  `model_fisher`, `rest_rank`, `local_sub_full`, `loop_rest`, `full_sub_seen`, `local_sub_seen`, `step_loss`, `steps_gradient`, `one_step`, and the paragraphs "Linear Gaussian graphs" and "An experiment on a small loop" of the note. Checks:
  `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V104** (2026-12-25, branch `claude/lean-v104`, on top of `claude/lean-v103` for the notes only, not reviewed): the Fisher metric of trees, of loops of any length and with hidden variables
  ([[RQ-005 A Chain Rule for the Fisher Metric on Factor Graphs]]), in Lean (`lean/Lenticulum/FisherHidden.lean`). For a reviewer, definitions and statements only: `Forest`, `cycle`, `around`, `evidence`, `observedScore`, `observed`, `givenCov`, `path`, `ends`,
  `forest_metric`, `loop_offdiag`, `loop_diag`, `loop_split`, `loop_error_offdiag`, `loop_error_diag`, `observed_eq`, `observed_le`, `ends_metric`, and the paragraphs "Trees and longer loops" and "Hidden variables" of the note. Checks: `lake build`, the axiom
  check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V103** (2026-12-25, branch `claude/lean-v103`, on top of `claude/lean-v102`, not reviewed): random covers, with independent uniform permutations on the edges ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean (`lean/Lenticulum/RandomWalks.lean`,
  `lean/Lenticulum/RandomCovers.lean`). For a reviewer, definitions and statements only: `pos`, `share`, `meanTrace`, `mean_trace`, `share_trace`, `typical`, `Bounded`, `random_few_low`, `random_cut_margin`, `random_few_small`, `random_cut`, `random_bounded`,
  and the paragraph "Random covers" of the note. In `NoMargin.lean` four statements became stronger: `few_small`, `cut_tendsto`, `graph_few_small` and `graph_cut_tendsto` give one bound for all covers. Checks: `lake build`, the axiom check, `check_notes.py`,
  the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V102** (2026-12-25, branch `claude/lean-v102`, on top of `claude/lean-v101`, not reviewed): the limit of covers for every model with a fixed point of Gaussian belief propagation, without a margin and without a condition on the words
  ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean (`lean/Lenticulum/NoMargin.lean`). For a reviewer, definitions and statements only: `Largest`, `Approached`, `exists_largest`, `graph_few_small`, `graph_cut_tendsto`, `graph_tail_limit`,
  `graph_limit_largest`, and the paragraph "The limit without a margin" of the note. A part of the proof of `squares_of_margin` became a lemma (`least_of_margin` in `Margin.lean`). Checks: `lake build`, the axiom check, `check_notes.py`, the vault build.
  No Julia suite (no Julia code changed); the API docs were not built.
- **V101** (2026-12-25, branch `claude/lean-v101`, on top of `claude/lean-v100`, not reviewed): with a margin and vanishing word traces, covers have few eigenvalues below the margin, and without these the limit always holds
  ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean (`lean/Lenticulum/CoverSpectrum.lean`). For a reviewer, definitions and statements only: `apply`, `low`, `cut`, `lowSum`, `graph_few_low`, `graph_cut_limit`, `graph_low_limit`,
  `graph_gap_limit`, and the paragraph "Which covers have the limit" of the note. A part of the proof of `cover_limit` became a lemma (`exists_approx` in `CoverLimit.lean`). Checks: `lake build`, the axiom check, `check_notes.py`, the vault build.
  No Julia suite (no Julia code changed); the API docs were not built.
- **V100** (2026-12-25, branch `claude/lean-v100`, on top of `claude/lean-v99`, not reviewed): a model has a margin if and only if the squares of the words can be summed at one of its fixed points
  ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean (`lean/Lenticulum/Margin.lean`). For a reviewer, definitions and statements only: `squares_iff_margin`, `graph_largest`, `squares_unique`, `margin_limit`, and the paragraph "A margin is the
  same as summable squares" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V99** (2026-12-25, branch `claude/lean-v99`, on top of `claude/lean-v98`, not reviewed): the covariance of Gaussian belief propagation as the limit of exact ones on covers, without absolute convergence ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]),
  in Lean (`lean/Lenticulum/CoverLimit.lean`). For a reviewer, definitions and statements only: `Squares`, `Vanishing`, `sq`, `cover_limit`, `graph_limit`, `graph_limit_of_le`, `squares_of_weights`, `regular_limit`, and the paragraph "The limit of
  covers without absolute convergence" of the note. Two parts of existing proofs became lemmas (`step_block` in `SmallBounds.lean`, `regular_fixed` in `RegularGraphs.lean`). Checks: `lake build`, the axiom check, `check_notes.py`, the vault build.
  No Julia suite (no Julia code changed); the API docs were not built.
- **V98** (2026-12-25, branch `claude/lean-v98`, on top of `claude/lean-v97`, not reviewed): exactly when Gaussian belief propagation has a fixed point with positive precisions ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean
  (`lean/Lenticulum/GraphTrees.lean`, `lean/Lenticulum/RegularGraphs.lean`). For a reviewer, definitions and statements only: `Steps`, `Below`, `coup`, `coupAt`, `link`, `below`, `tree`, `root_variance`, `fixed_iff_trees`, `fixed_phase`,
  `regular_fixed_iff`, `fixed_not_posDef`, `posDef_not_fixed`, and the paragraph "Exactly when there is a fixed point" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code
  changed); the API docs were not built.
- **V97** (2026-12-25, branch `claude/lean-v97`, on top of `claude/lean-v96`, not reviewed): how fast Gaussian belief propagation converges for small couplings, and how far its covariances are from the exact ones
  ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean (`lean/Lenticulum/SmallBounds.lean`). For a reviewer, definitions and statements only: `Ratio`, `covariance_error`, `precision_speed`, `mean_speed`,
  `small_bounds`, and the paragraph "The speed, and the size of the error" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V96** (2026-12-25, branch `claude/lean-v96`, on top of `claude/lean-v95`, not reviewed): the means of Gaussian belief propagation on a graph ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean
  (`lean/Lenticulum/GraphMeans.lean`, `lean/Lenticulum/SmallMeans.lean`). For a reviewer, definitions and statements only: `Potentials`, `loadPot`, `nextPot`, `mean`, `whole`, `edge_exact`,
  `exact_means`, `exists_weights`, `size`, `step_size`, `both`, `small_means`, and the paragraph "The means" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia
  suite (no Julia code changed); the API docs were not built.
- **V95** (2026-12-25, branch `claude/lean-v95`, on top of `claude/lean-v94`, not reviewed): when Gaussian belief propagation on a graph has a fixed point, and small couplings
  ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean (`lean/Lenticulum/GraphExistence.lean`, `lean/Lenticulum/SmallCouplings.lean`). For a reviewer, definitions and statements only:
  `Messages`, `load`, `atStart`, `atEnd`, `next`, `Upper`, `messages_converge`, `fixed_of_messages`, `exists_fixed_iff`, `upper_of_pairs`, `Dominant`, `Cavity`, `small_couplings`, `small_covers`,
  `beliefs_unique`, `complete_dominant`, and the paragraphs from "When a graph has a fixed point" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no
  Julia code changed); the API docs were not built.
- **V94** (2026-12-25, branch `claude/lean-v94`, on top of `claude/lean-v93`, not reviewed): the sum over words for Gaussian belief propagation on graphs ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean
  (`lean/Lenticulum/GraphWords.lean`; in `LoopWords.lean` the hypothesis `Small` is replaced by the weaker `Summing`). For a reviewer, definitions and statements only: `Summing`, `Contracting`, `inc`,
  `join`, `GraphFixed`, `with'`, `joint`, `steps`, `step_along`, `step_against`, `GraphFixed.bouquet`, `Walk`, `walk_of_ne_zero`, `graph_formula`, `graph_error`, `exact_of_no_walk`, `graph_tendsto`,
  `graph_covers`, `complete_example`, and the paragraph "Graphs" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs
  were not built.
- **V93** (2026-12-25, branch `claude/lean-v93`, not reviewed): Gaussian belief propagation with several loops and small couplings as a sum over words ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean
  (`lean/Lenticulum/LoopWords.lean`). For a reviewer, definitions and statements only: `along`, `mul_words`, `turn`, `twisted`, `Small`, `average`, `twisted_inverse`, `trace_formula`, `tendsto_belief`,
  `exists_group`, `exists_covers`, `small_example`, and the paragraph "Several loops with small couplings" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia
  suite (no Julia code changed); the API docs were not built.
- **V92** (2026-12-25, branch `claude/lean-v92`, not reviewed): Gaussian belief propagation with several loops ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean
  (`lean/Lenticulum/SeveralLoops.lean`). For a reviewer, definitions and statements only: `Bouquet`, `others`, `one_loop_at_a_time`, `average_scalar`, `lt_average_phases`, `message_unitary`, `four`,
  `fixed_without_model`, and the paragraph "Several loops" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not
  built.
- **V91** (2026-12-25, branch `claude/lean-v91`, not reviewed): when Gaussian belief propagation on a loop of vector variables has a fixed point, and that it converges
  ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean (`lean/Lenticulum/VectorLoopFixed.lean`). For a reviewer, definitions and statements only: `step`, `chain`, `poly`, `twist`, `average_chain`,
  `exists_fixed_iff`, `fixed_unique`, `leftward_tendsto`, `rightward_tendsto`, and the paragraph "When it works at all" of the note. Also a missing hypothesis added in [[Energies on Embeddings]] §1. Checks:
  `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V90** (2026-12-25, branch `claude/lean-v90`, on top of `claude/lean-v61`, not reviewed): the covariances of Gaussian belief propagation on a loop of vector variables
  ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean (`lean/Lenticulum/VectorLoop.lean`). For a reviewer, definitions and statements only: `ports`, `Good`, `energies`, `exact`, `leftward`,
  `rightward`, `Fixed`, `transport`, `shift`, `twisted_inv`, `covariance_eq_average`, `covariance_error`, `exact_though_coupled`, and the new part of the note, also whether the formula is known. Checks:
  `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V61** (2026-12-25, branch `claude/lean-v61`, not reviewed): when an energy on an embedding is a density on the data, in Lean (`lean/Lenticulum/LatentDensity.lean`) and in the new note
  [[Energies on Embeddings]]. For a reviewer, definitions and statements only: `boltz`, `vol`, `tracked_mass`, `tracked_law`, `untracked_law`, `untracked_iff`, `conditional_mass`, `sheets_mass`,
  `mass_top_of_bounded`, `mass_top_of_nuisance`, `reference_mass`, `reference_fibres`, and the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code
  changed); the API docs were not built.
- **V89** (2026-12-25, branch `claude/lean-v89`, on top of `claude/lean-v88`, not reviewed): scalar Gaussian messages from factors with their own noise times
  ([[RQ-019 Calibrating Local Diffusion Clocks]]), in Lean (`lean/Lenticulum/LocalClocks.lean`). For a reviewer, definitions and statements only: `smooth`, `clean`, `clean_sum`, `smooth_add_lt`,
  `smoothed_mean_iff`, `clean_error_le`, `posterior_count`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V88** (2026-12-25, branch `claude/lean-v88`, on top of `claude/lean-v87`, not reviewed): what a small projected residual says about the possible gain of a player
  ([[RQ-016 Choosing Solvers for Owned Objectives]]), in Lean (`lean/Lenticulum/ResidualCertificate.lean`). For a reviewer, definitions and statements only: `residual`, `improvement_le`, `improvement_ge`,
  `nash_of_residuals`, `nonconvex_example`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V87** (2026-12-25, branch `claude/lean-v87`, on top of `claude/lean-v86`, not reviewed): which finite relations lift functorially to stochastic matrices
  ([[RQ-014 From Relations to Statistical Games]]), in Lean (`lean/Lenticulum/UniformLift.lean`). For a reviewer, definitions and statements only: `Lift`, `uniform`, `Affine`, `no_functorial_lift`,
  `no_lift_maps_affine`, `uniform_affine_comp`, `uniform_not_comp`, and the new paragraph "No class contains both" of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No
  Julia suite (no Julia code changed); the API docs were not built.
- **V86** (2026-12-25, branch `claude/lean-v86`, on top of `claude/lean-v85`, not reviewed): the variances of Gaussian belief propagation on a single loop
  ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]), in Lean (`lean/Lenticulum/LoopVariance.lean`). For a reviewer, definitions and statements only: `ports`, `Good`, `energies`, `exact`, `leftward`,
  `rightward`, `Fixed`, `holonomy`, `precision_sq`, `exists_fixed`, `compare`, and the new part of the note, also whether the formula is known. Checks: `lake build`, the axiom check, `check_notes.py`, the
  vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V85** (2026-12-25, branch `claude/lean-v85`, on top of `claude/lean-v84`, not reviewed): the Fisher metric of the smallest loop and of a chain
  ([[RQ-005 A Chain Rule for the Fisher Metric on Factor Graphs]]), in Lean (`lean/Lenticulum/FisherLoop.lean`). For a reviewer, definitions and statements only: `fisher`, `score`, `fisher_eq_cov`,
  `triangle_offdiag`, `triangle_diagonal_iff`, `chain_fields`, `chain_marginals`, `preconditioned_fixed_iff`, and the three new items of the note. Checks: `lake build`, the axiom check, `check_notes.py`, the
  vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V84** (2026-12-25, branch `claude/lean-v84`, on top of `claude/lean-v83`, not reviewed): the facts behind the tables of [[Energies and Entropies]], in Lean (`lean/Lenticulum/FreeEnergyFacts.lean`). For
  a reviewer, definitions and statements only: `freeEnergy`, `gibbs`, `freeEnergy_eq_iff`, `freeEnergy_min_tendsto`, `predictive_cancels`, `copy_divergence`, `copy_divergence_top`. Checks: `lake build`, the
  axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V83** (2026-12-25, branch `claude/lean-v83`, on top of `claude/lean-v82`, not reviewed): the four open points of the review of V74 (LP-117, rows 150–153). For a reviewer: `compose_tensor`,
  `merge_assoc`, `integral_gaussian_sq_eq_one_iff`, `potential_eq_indicator_iff`, and §§2, 4, 5 and 7 of [[Acausal Composition is a Hypergraph Category]]. Checks: `lake build`, the axiom check,
  `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V82** (2026-12-25, branch `claude/lean-v82`, on top of `claude/lean-v81`, not reviewed): operations on beliefs as messages of factors ([[Belief Algebra]] §§1–2), in Lean
  (`lean/Lenticulum/BeliefOperations.lean`). For a reviewer, definitions and statements only: `toSum`, `toSummand`, `fuse`, `gateOut`, `implyTo`, `implyFrom`, `evidence_eq`, `toSummand_eq`,
  `gaussian_round_trip`, `fuse_mixture`, `sum_eq_max`, `max_ne_sum`. The note now says that the backward message of an addition is not an inverse. Checks: `lake build`, the axiom check, `check_notes.py`, the
  vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V81** (2026-12-25, branch `claude/lean-v81`, on top of `claude/lean-v80` with `origin/master` merged in, not reviewed): the evidence bound of a chain splits into its steps
  ([[Composing Stochastic Factors]] §2, the diffusion reading), in Lean (`lean/Lenticulum/ChainBound.lean`). For a reviewer, definitions and statements only: `Path`, `last`, `pathLaw`, `stateLaw`,
  `klDiv_path`, `klDiv_end_le`, `klDiv_path_le_of_steps`, `klDiv_path_eq_zero_iff`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API
  docs were not built.
- **V80** (2026-12-25, branch `claude/lean-v80`, on top of `claude/lean-v79`, not reviewed): what measurements add to a factor graph and what they do not ([[Composing Stochastic Factors]] §2), in Lean
  (`lean/Lenticulum/BornJoint.lean`). For a reviewer, definitions and statements only: `quad`, `zeroSet`, `born_marginal`, `rank_one_zero`, `cover_circle`, `product_not_circle`, `amplitude_circle`. Checks:
  `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V79** (2026-12-25, branch `claude/lean-v79`, on top of `claude/lean-v78`, not reviewed): the examples of RQ-012, RQ-022, RQ-023 and RQ-024 on edits and symmetry, in Lean
  (`lean/Lenticulum/OrbitCollapse.lean`). For a reviewer, definitions and statements only: `energy`, `IsMin`, `isMin_iff`, `readout_not_differentiable`, `tilted_direction`, `tilted_unique`, `sum_kernel`,
  `tangent_sensor`, `dist_fixed_le`, `stale_kernel`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V78** (2026-12-25, branch `claude/lean-v78`, on top of `claude/lean-v77`, not reviewed): local bounds for the entropic risk and the CVaR of a sum of dependent energies
  ([[RQ-007 Risk Scalarisations and Local Decomposition]]), in Lean (`lean/Lenticulum/RiskBounds.lean`). For a reviewer, definitions and statements only: `risk`, `cvar`, `risk_sum_le`, `cvar_sum_le`, `cvar_le_risk`. Checks: `lake build`, the axiom
  check, `check_notes.py`, the vault build, and the bounds on 300 random four-cycles by a Python script that is not in the repository. No Julia suite (no Julia code changed); the API docs were not built.
- **V77** (2026-12-25, branch `claude/lean-v77`, on top of `claude/lean-v76`, not reviewed): the cycle test for weighted potential games, also for matrix-valued blocks ([[RQ-013 Potential Games Under Wiring]]), in
  Lean (`lean/Lenticulum/PotentialWeights.lean`). It answers one of the questions there for scalar weights; not searched for in the literature. For a reviewer, definitions and statements only: `walkProd`,
  `exists_weights_iff`, `exists_block_weights_iff`, `exists_potential_iff`, `game_potential_iff`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the
  API docs were not built.
- **V76** (2026-12-25, branch `claude/lean-v76`, on top of `claude/lean-v75`, not reviewed): certificates for the gradient after a graph edit ([[RQ-011 Local Gradients After Graph Edits]]) and what unrolled and
  implicit gradients have in common ([[Backward Signatures]] §3.3), in Lean (`lean/Lenticulum/AdjointCertificates.lean`). New in the notes: the local certificate needs no spectral radius, and unrolling at the fixed
  point is the truncated adjoint sweep. For a reviewer, definitions and statements only: `residual`, `sweep`, `adjoint_error`, `gradient_error`, `block_certificate`, `block_error`, `sweep_exact`, `unrolled_eq`.
  Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built. To do after #132 is merged: the review points on V74, and the last
  column of its rows in LP-117.
- **V75** (2026-12-25, branch `claude/lean-v75`, on top of `claude/lean-v74`): the corrections from the reviews of V71–V73. For two sites and two thresholds of at least 2, chip firing with a switch by the total
  is confluent exactly if `m ≤ t + 1` (`pair_confluent_iff`, new and not reviewed); `steady_pair` no longer needs its second inequality. Corrected statements in [[Composing Optimisers]] (which modifiers add fixed
  points, when relaxation and momentum help) and [[The Regulariser and the Loss]] (hypergradient with beliefs, MAP against type-II maximum likelihood, kinks, condition (O)). Checks: `lake build`, the axiom check,
  `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V74** (2026-12-25, branch `claude/lean-v74`, on top of `claude/lean-v73`, not reviewed): linear relations as a hypergraph category ([[Acausal Composition is a Hypergraph Category]] §2–§5), in Lean
  (`lean/Lenticulum/SpiderRelations.lean`). For a reviewer, definitions and statements only: `wire`, `converse`, `tensor`, `copy`, `merge`, `delete`, `unit`, `wiring`, `spider`, `add`, `map_iff`,
  `merge_normalised_iff`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V73** (2026-12-25, branch `claude/lean-v73`, on top of `claude/lean-v72`, not reviewed): why a learned loss must be anchored ([[The Regulariser and the Loss]] §3–§5), in Lean
  (`lean/Lenticulum/LearnedLoss.lean`). **Corrected in the note:** the evidence does not always have an interior optimum for the precision of a prior. If the data do not exceed the noise, the best precision is
  infinite; this concerns row L8. For a reviewer, definitions and statements only: `fitEnergy`, `IsBest`, `hasDerivAt_value`, `priorEnergy`, `evidenceEnergy`, `evidence_interior`, `evidence_boundary`,
  `hypergradient`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build, and the best precision on a grid in four cases. No Julia suite (no Julia code changed); the API docs were not built.
- **V72** (2026-12-25, branch `claude/lean-v72`, on top of `claude/lean-v71`, `origin/master` with #122 merged in, not reviewed): modifiers of a fixed-point map ([[Composing Optimisers]] §2–§4), in Lean
  (`lean/Lenticulum/ComposingModifiers.lean`). New in the note: the exact region of stability of heavy ball, an ellipse, and the largest stable momentum on the divider. For a reviewer, definitions and
  statements only: `relax`, `heavyBall`, `IsRoot`, `heavyBall_mode`, `heavyBall_stable_iff`, `relax_stable_iff`, `card_nonzero_eigenvalues`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault
  build, and the ellipse against the roots at 292 820 points by a Python script that is not in the repository. No Julia suite (no Julia code changed); the API docs were not built.
- **V71** (2026-12-25, branch `claude/lean-v71`, on top of `claude/lean-v70`, not reviewed): a sufficient condition for confluence of chip firing with a rule that depends on the configuration
  ([[RQ-029 Confluence Under Switching]]), in Lean (`lean/Lenticulum/ChipFiring.lean`). The condition is new in this vault; not searched for in the literature. For a reviewer, definitions and statements only:
  `Rule`, `Legal`, `fire`, `Run`, `Steady`, `confluent`, `steady_pair`, `least_action`, the three theorems on T13. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build, and all orders of 192
  rules on two sites by a small Python script that is not in the repository. No Julia suite (no Julia code changed); the API docs were not built.
- **V70** (2026-12-25, branch `claude/lean-v70`, on top of `claude/lean-v69`, not reviewed): overlays, switches and their tropical limit ([[RQ-008 Overlays, Mixtures and Tropical Limits]], items 1–3), in Lean
  (`lean/Lenticulum/OverlayTropical.lean`). For a reviewer, definitions and statements only: `logSumExp`, `affine`, `switchEnergy`, `tropical`, `switchEnergy_eq`, `logSumExp_bounds`,
  `tendsto_switchEnergy`, `softPair_not_convex`, `overlay_switch_law`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were
  not built.
- **V69** (2026-12-25, branch `claude/lean-v69`, on top of `claude/lean-v68` and `master`, not reviewed): one noise level without noise is a fixed point of the denoiser ([[Deterministic Relaxation]] §2, §3), in
  Lean (`lean/Lenticulum/DenoiserFixedPoint.lean`). For a reviewer, definitions and statements only: `denoiser`, `layer`, `nodeField_antithetic`, `isAnswer_iff_fixed`, `isAnswer_iff_anchored`,
  `hasFDerivAt_layer`, `fixed_iff_score`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V68** (2026-12-25, branch `claude/lean-v68`, on top of `claude/lean-v67`, not reviewed): Gaussian beliefs in canonical form ([[Gaussian Belief]]), in Lean (`lean/Lenticulum/CanonicalGaussian.lean`).
  For a reviewer, definitions and statements only: `canonical`, `canonical_mul`, `log_integral_canonical`, `canonical_finite_iff`, `sharp_belief_dominates`, and in `SquareRootFactors.lean` the new
  `lintegral_eq_top_of_shift`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V67** (2026-12-25, branch `claude/lean-v67`, on top of `claude/lean-v66`, not reviewed): what flattening a chain of relations costs ([[Depth in Implicit Learning]] §3, §4, [[Composition is Elimination]]),
  in Lean (`lean/Lenticulum/Flattening.lean`). For a reviewer, definitions and statements only: `compose`, `PowerChain`, `flat_degree`, `flat_degree_attained`, `projection_hyperbola`, `projection_square`.
  Reviewed; the notes were corrected after it: $d^L$ holds for the chain of powers and not for all chains, the rank bound is one for maps, and the counts of roots and the elimination ideal depend on the field.
  Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V66** (2026-12-25, branch `claude/lean-v66`, on top of `claude/lean-v65`, not reviewed): exchanging beliefs between frozen models ([[Exchanging Beliefs Between Frozen Models]] §2, §3), in Lean
  (`lean/Lenticulum/BeliefExchange.lean`). For a reviewer, definitions and statements only: `posterior`, `predictive`, `mix`, `em`, `predictive_eq`, `fused_eq`, `fused_own_priors`, `em_monotone`,
  `em_fixed_max`, `em_product`, `table_injective`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V65** (2026-12-25, branch `claude/lean-v65`, on top of `claude/lean-v64`, not reviewed): when a learned relation collapses ([[Why Learned Relations Do Not Collapse]] §1–§3), in Lean
  (`lean/Lenticulum/RelationCollapse.lean`). Corrected: the note, `deq.md` and a test comment said that the gradient in $W$ of a DEQ with an observed state points to the identity cell. The measured gradient is
  +0.62, so descent in that coordinate first moves away; the whole line to the identity cell does go down (`toward_identity`). For a reviewer, definitions and statements only: `residualEnergy`,
  `constraintLoss`, `cellLoss`, `scale_noise`, `normalised_conditional`, `crossEntropy_ge`, `hasDerivAt_loglinear`, `toward_identity`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build.
  No Julia suite (one test comment changed); the API docs were not built.
- **V64** (2026-12-25, branch `claude/lean-v64`, on top of `claude/lean-v63`, not reviewed): unique readouts, the control with two variables and the gradient at a singular Jacobian
  ([[Latent Variables and Identifiable Answers]] §1–§3), in Lean (`lean/Lenticulum/LatentAnswers.lean`). For a reviewer, definitions and statements only: `IsLeastSquares`, `control`, `layers_bijective`,
  `readout_unique_iff`, `control_ridge`, `control_mass`, `quartic_mass`, `tangent_loss_const_iff`, `hasDerivAt_loss_branch`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build.
  No Julia suite (no Julia code changed); the API docs were not built.
- **V63** (2026-12-25, branch `claude/lean-v63`, on top of `claude/lean-v60`, not reviewed): the gradient of the log evidence of a Gaussian branch ([[Square-Root Factors and Gaussian Branches]] §4), in Lean
  (`lean/Lenticulum/GaussianEvidence.lean`). It agrees with `log_evidence_adjoint` of `RowQR`, by reading the code. For a reviewer, definitions and statements only: `mat`, `exists_qr`, `log_evidence_eq`,
  `hasDerivAt_log_evidence`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V60** (2026-12-25, branch `claude/lean-v60`, on top of `claude/lean-v62` and `master`, not reviewed): the switching Gaussian chain of F31 ([[Square-Root Factors and Gaussian Branches]] §6), in Lean
  (`lean/Lenticulum/SwitchingChain.lean`). For a reviewer, definitions and statements only: `latentEnergy`, `IsMean`, `coupling`, `offset`, `offsets`, `switch_law`, `switch_law_pairs`, `categorical_chain`. Checks:
  `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V62** (2026-12-25, branch `claude/lean-v62`, on top of `claude/lean-v59`, not reviewed): Gaussian branches through a QR factorisation ([[Square-Root Factors and Gaussian Branches]] §1–§4), in Lean
  (`lean/Lenticulum/SquareRootFactors.lean`). No theorem of that note was in Lean before. For a reviewer, definitions and statements only: `coords`, `residual`, `qrSolve`, `branchEnergy`, `smallMatrix`,
  `precision`, `lsq`, `qr_solve_unique`, `integral_branch`, `integral_branch_div`, `lintegral_branch_eq_top`, `map_sample`, `covariance_sample`, `lowRank_inv`, `lowRank_det`, `hasDerivAt_loss_lsq`. Checks:
  `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V59** (2026-12-25, branch `claude/lean-v59`, on top of `claude/lean-v58` and `master`, not reviewed): what a shared curvature costs ([[Universal Approximation by Switching Quadratics]] §6, from F30), in Lean
  (`lean/Lenticulum/SharedCurvature.lean`). The proof of the number of branches now uses a ball around the smallest value; before, it used a bound on the volume of a set of given diameter, which is a theorem of
  its own. For a reviewer, definitions and statements only: `bestOffset`, `bestGap`, `tilt`, `ConcaveGap`, `best_offsets`, `error_limit_iff`, `gap_soft`, `quartic_not_attained`, `volume_le_branches`,
  `sphere_branches`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V58** (2026-12-25, branch `claude/lean-v58`, on top of `claude/lean-v57`, not reviewed): the quartic coefficient of two equal parabolas joined by a soft switch ([[Curvature of Soft Switches]]), in Lean
  (`lean/Lenticulum/SoftSwitch.lean`: `tendsto_softPair_quartic`, `tendsto_log_cosh`). Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed);
  the API docs were not built.
- **V57** (2026-12-24, branch `claude/lean-v57`, on top of `claude/lean-v56`, not reviewed): pruning a mixture moves its mean by the dropped weight times the distance between the means of the two parts, so by
  any amount ([[Mixture Belief]]), in Lean (`lean/Lenticulum/MixtureReduction.lean`: `integral_prune_sub`, `exists_prune_mean`). Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No
  Julia suite (no Julia code changed); the API docs were not built.
- **V56** (2026-12-24, branch `claude/lean-v56`, on top of `claude/integrate-v53`, not reviewed): the converged beliefs of a graph with mean-field nodes depend smoothly on the parameters
  ([[L-SPEC-005 The Hybrid Free Energy]] §3), in Lean (`lean/Lenticulum/HybridImplicit.lean`), for finite discrete variables. For a reviewer, definitions and statements only: `hybridSlope`, `scopeFieldDeriv`,
  `hybridHessian`, `HybridNondegenerate`, `hybridGradient`, `hasDerivAt_hybridSlope`, `exists_hybrid_family`, `hasFDerivAt_hybridFreeEnergy`, `contDiffAt_of_continuousAt`. Checks: `lake build`, the
  axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built. Not covered: Gaussian variables, and a test for the condition like the
  eigenvalue 1 of the linearised sweep (`BetheSpectrum.lean`), which is only for belief propagation.
- **V55** (2026-12-24, branch `claude/lean-v55`, on top of `claude/lean-v54`, not reviewed): appended factors and linear readouts ([[RQ-021 Observable Stability with Latent Variables]]) in Lean
  (`lean/Lenticulum/LinearReadout.lean`). For a reviewer, definitions and statements only: `IsReadoutMap`, `appendRows`, `exists_isReadoutMap_iff`, `IsReadoutMap.unique`, `IsReadoutMap.norm_le`,
  `IsReadoutMap.eq_of_isMin`, `append_determined`, `append_gain_le`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs
  were not built.
- **V54** (2026-12-24, branch `claude/lean-v54`, on top of `claude/lean-v53`, not reviewed): the reverse kernels of independent block noise for any law of the data, in Lean
  (`lean/Lenticulum/BlockReverse.lean`): they invert the diffusion, compose at every state, and may be chosen with feedback ([[Relation and Clock Experiments]] §8, part 2). For a reviewer,
  definitions and statements only: `Step`, `noiseVar`, `noisyWeight`, `cleanWeight`, `bridgeVar`, `likelihood`, `evidence`, `posterior`, `bridge`, `reverse`, `diffusion`, `reverse_exact`,
  `reverse_comp_apply`, `block_feedback`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V53** (2026-12-24, branch `claude/lean-v53`, on top of `claude/lean-v50`, not reviewed): schedules that look at the sample ([[Relation and Clock Experiments]] §8) in Lean
  (`lean/Lenticulum/FeedbackSchedules.lean`, `GaussianFeedback.lean`): invariant kernels chosen by weights that do not see their own block, the law when only updates are counted, exact reverse steps
  and ancestral steps with clocks chosen from the past. Exact steps for a law that is not Gaussian are V54. For a reviewer, definitions and statements only: `feedbackKernel`, `updateKernel`, `IsRun`,
  `exactKernel`, `ancestralKernel`, `invariant_feedbackKernel`, `invariant_updateKernel`, `IsRun.integral_eq`, `IsRun.condExp_eq`, `IsRun.law_end`, `exact_feedback`, `ancestral_feedback`.
  Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V50** (2026-12-24, branch `claude/lean-v50`, on top of `claude/lean-v51`, not reviewed): ancestral steps with an exact denoiser ([[Relation and Clock Experiments]] §6) in Lean
  (`lean/Lenticulum/AncestralSteps.lean`): on every path of the clocks the exact mean of the end given the start, and at most the exact covariance. New on the way: Bayes' rule and composition for
  affine Gaussian kernels with matrices, and that exact reverse steps do not see the path. For a reviewer, definitions and statements only: `affineGaussian`, `noisyLaw`, `diffuse`, `denoised`,
  `denoiseCov`, `bridgeNoisy`, `bridgeClean`, `bridgeCov`, `stepGain`, `stepShift`, `exactCov`, `ancestralStep`, `exactStep`, `IsStep`, `ancestralChain`, `gaussian_bayes`, `affineGaussian_comp`,
  `denoise_exact`, `bridge_exact`, `exactStep_exact`, `exactStep_comp`, `ancestral_chain`. A second comparison of the vault's statements with the table found one without a row, now V53.
  Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V51** (2026-12-24, branch `claude/lean-v51`, on top of `claude/lean-v49`, not reviewed): the gaps between the two orders of two directional steps ([[Relation and Clock Experiments]] §7) in Lean
  (`lean/Lenticulum/StepOrder.lean`). The proof in the note had $p^2(2-p)$ where $p^3(2-p)$ is right; corrected, the proposition and its numbers were right. For a reviewer, definitions and
  statements only: `stepMatrix`, `stepCov`, `lineProj`, `stepStrength`, `mean_gap`, `cov_gap`, `norm_commutator_apply`, `cov_gap_lines`, `frobenius_lines`, `tendsto_mean_gap`,
  `tendsto_cov_gap`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V49** (2026-12-24, branch `claude/lean-v49`, on top of `claude/lean-v52`, not reviewed): two propositions of [[Relation and Clock Experiments]] in Lean
  (`lean/Lenticulum/ApproximateContact.lean`): what two approximate relations accept near a point of contact, and the thresholds for a model of a truncated relation. For a reviewer, statements only:
  `abs_sub_le_of_contact`, `abs_sub_le_of_common`, `exists_common_point`, `no_common_point`, `accepted_truncated`, `accepted_of_subset`. Checks: `lake build`, the axiom check, `check_notes.py`,
  the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V52** (2026-12-24, branch `claude/lean-v52`, on top of `claude/lean-v48`, not reviewed): the free energy of a graph with mean-field nodes as the code computes it, eq. (17) of Riegler et al.
  (2013), for finite discrete variables, in Lean (`lean/Lenticulum/HybridFreeEnergy.lean`, `HybridStationary.lean`): on a forest it is a divergence minus $\log Z$ if no mean-field node has two
  variables in the same tree, and on any graph its positive stationary points are the fixed points of the hybrid message passing (their Theorem 2). For a reviewer, definitions and statements
  only: `withUnary`, `unaryTables`, `withNode`, `junctionLaw`, `productBelief`, `hybridFreeEnergy`, `hybridWeight`, `marginals_junctionLaw`, `hybridFreeEnergy_eq`, `neg_log_le_hybridFreeEnergy`,
  `scopeField`, `nodeMessage`, `IsHybridStationary`, `isHybridStationary_iff_exists_isFixedPoint`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no
  Julia code changed); the API docs were not built.
- **V48** (2026-12-24, branch `claude/lean-v48`, on top of `claude/lean-v47`, not reviewed): mean-field nodes in Lean (`lean/Lenticulum/MeanFieldNodes.lean`): the free energy of a product
  belief is a divergence minus $\log Z$, the update of one block is the best one with the others fixed, and the message of a linear-Gaussian factor needs only means.
  [[L-SPEC-005 The Hybrid Free Energy]] has a new section "What is proved". The step from the marginals of a cluster to its joint law, and Theorem 2 of Riegler et al., are V52. For a
  reviewer, definitions and statements only: `meanFieldEnergy`, `coordField`, `bestBlock`, `meanFieldEnergy_eq`, `meanFieldEnergy_eq_neg_log_iff`, `meanFieldEnergy_update_le`, `coordField_sum`,
  `coordField_const`, `coordField_linear`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V47** (2026-12-24, branch `claude/lean-v47`, on top of `claude/integrate-v46`, not reviewed): what `reduce_mixture` and `moment_match` promise, in Lean
  (`lean/Lenticulum/MixtureReduction.lean`): Runnalls' bound for any groups of components, it adds up over successive merges, the moments stay, the projection onto Gaussians is the closest one, and
  pruning changes no probability by more than the dropped mass. [[Mixture Belief]] has a new section with the propositions; that the costs add up is new there, please check the wording. The
  rows V48 to V51 were new. For a reviewer, definitions and statements only: `HasMoments`, `gaussianMix`, `IsMerge`, `mergeCost`, `pairMean`, `pairCov`, `mergeInto`, `klDiv_add_le`,
  `toReal_klDiv_gaussian`, `klDiv_eq_add_of_hasMoments`, `klDiv_merge_le`, `klDiv_merge_pair_le`, `IsMerge.comp`, `abs_prune_sub_le`. Checks: `lake build`, the axiom check, `check_notes.py`,
  the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V46** (2026-12-24, branch `claude/lean-v46`, on top of `claude/lean-v45`, not reviewed): the proposed answer to
  [[RQ-002 Shift Deconvolution with Three or More Noise Draws]] has no gap and is proved in Lean (`lean/Lenticulum/ShiftSymbol.lean`, `ExponentialIntegral.lean`,
  `ShiftDeconvolution.lean`): for a fixed smooth target the equation has solutions whose derivatives stay bounded as the shifts shrink. The note's status changed from open to answered for that
  case; please check the wording, and the new remark that a nonzero sum of the weights is needed. For a reviewer, definitions and statements only: `circleRadius`, `shiftSymbol`, `shiftCoeff`,
  `exists_radius`, `contDiff_exp_integral`, `waveForm`, `GoodRadius`, `shiftSolution`, `exists_shift_solution`, `exists_shift_solution_of_smooth`. Checks: `lake build`, the axiom check,
  `check_notes.py`, the vault build. No Julia suite (no Julia code changed); the API docs were not built.
- **V45** (2026-12-24, branch `claude/lean-v45`, not reviewed): the bound on conditional laws without the factor 2, in Lean (`lean/Lenticulum/ConditionalVariation.lean`): the
  error is at most $\delta/\max(p(A),q(A))$, this is attained for every $\delta\le m\le1$ with $m>0$, and the integrals of a function with values in an interval of length $D$ differ by $D$
  times that ([[Relation and Clock Experiments]] §4). `cond_real_sub_le` now says $\delta/m$. For a reviewer, statements only: `cond_real_sub_le_max`, `cond_real_sub_le`,
  `threePoint`, `cond_bound_attained`, `integral_sub_le`, `integral_cond_sub_le`. Checks: `lake build`, the axiom check, `check_notes.py`, the vault build. No Julia suite (no Julia code
  changed); the API docs were not built.

## For a GPU

Nothing yet.

## Questions

- **Merging** (2026-12-24): this session's permission mode refuses the merge into `master`. Its pull requests stay open until the orchestrator or Daniel merges them.
