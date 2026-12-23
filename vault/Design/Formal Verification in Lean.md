#design #theorem

> The vault's own theorems, stated and proved in Lean 4 with Mathlib in `lean/`. Lean checks the
> mathematics over $\mathbb R$; it says nothing about the Julia code, whose link to a theorem is a
> reading, recorded here, and the numerical test that goes with it. This note says which statement of
> the vault each Lean theorem is, and where the two differ. What is still to be proved is in
> [[Backlog V Formal Verification]].

> Sources: original to this repository; code: `lean/Lenticulum/BetheTree.lean`, `lean/Lenticulum/CountingNumbers.lean`, `lean/Lenticulum/MultivariateGame.lean`, `lean/Lenticulum/ImplicitDiffusion.lean`, `lean/Lenticulum/Persistence.lean`, `lean/Lenticulum/StatisticalGame.lean`, `lean/Lenticulum/DiffusionGame.lean`, `lean/Lenticulum/PersistenceUniform.lean`, `lean/Lenticulum/ShiftInversion.lean`, `lean/Lenticulum/UniversalApproximation.lean`, `lean/Lenticulum/RegularTargets.lean`, `lean/Lenticulum/Tweedie.lean`, `lean/Lenticulum/VariationalGame.lean`, `lean/Lenticulum/GaussianInversion.lean`, `lean/Lenticulum/GaussianGame.lean`, `lean/Lenticulum/ImplicitAdjoint.lean`, `lean/Lenticulum/LogConcave.lean`, `lean/Lenticulum/ConvexPotential.lean`, `lean/Lenticulum/LocalGradients.lean`, `lean/Lenticulum/BeliefPropagation.lean`, `lean/Lenticulum/GaussianSites.lean`, `lean/Lenticulum/SwitchingFactors.lean`, `lean/Lenticulum/GaussianPropagation.lean`, `lean/Lenticulum/MinSum.lean`, `lean/Lenticulum/ScheduledPropagation.lean`, `lean/Lenticulum/UninformativeStart.lean`, `lean/Lenticulum/VectorPropagation.lean`, `lean/Lenticulum/MinSumFixed.lean`, `lean/Lenticulum/DampingFails.lean`, `lean/Lenticulum/VectorStart.lean`, `lean/Lenticulum/BinaryGame.lean`; tests: `lean/AxiomCheck.lean`, `.github/workflows/Lean.yml`
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## What is proved

| vault statement | Lean | what differs from the vault | Julia, and its numerical test |
|---|---|---|---|
| [[Bethe Free Energy]]: the counting numbers add up to $\lvert F\rvert + \lvert V\rvert - \lvert E\rvert$ | `sum_countingNumber_eq_eulerCharacteristic` | belief-propagation nodes only | `total_counting_number`, `euler_characteristic`; asserted in Mycelium's suite |
| the same, "Why it is exact on a tree": the junction-tree factorisation | `junction_tree`, `junction_tree_mul` | **finite discrete variables**; any graph without cycles, connected or not; potentials $\ge 0$, not only positive; written with the exponent $1 - d_v$ on $b_v$, which also covers a variable in no factor; a scope is a set, so no factor meets a variable twice | none |
| the same: the Bethe free energy is $-\log Z$ | `betheFreeEnergy_eq_neg_log` | the same setting, $Z \ne 0$; the beliefs are the exact marginals by definition, **not the output of message passing** (V15); no clamped, Gaussian or mean-field variables | `bethe_free_energy`; Lenticulum's suite, "the chain is exact at every length", and `gaussian_oracle.jl`, both for Gaussian graphs |
| [[Scalar and Multivariate Energy]] §3–§4: the game, its composition | `BayesianLens`, `Game`, `Game.comp` | energies in a Banach space; the cone is a separate property, kept by composition (`Game.comp_mem_cone`, for a closed convex set containing 0); models and inversions are Markov kernels; $\sigma$ is any function. Identity games and associativity are not proved (V18) | `ComposedFactor`, `compose_energy`, `compose_entropy` |
| the same, §4: the chain rule for games | `Game.loss_comp` | the energies and the upstream entropy integrable | `compose_free_energy` |
| the same, §5, for games, with AutoBayes' Theorem 23 as the linear case | `Game.scalarLoss_comp_of_linear`, `Game.scalarLoss_comp_le_of_convex` | $\sigma_c$ continuous; integrability a hypothesis | `scalar_free_energy`, `chain_rule_defect` |
| AutoBayes, Theorem 13: exact inversions compose | `BayesianLens.IsExact.comp`, `BayesianLens.push_comp` | exactness is equality of the two joint laws, for every prior; no densities | none |
| [[The Implicit Diffusion Factor as a Statistical Game]] §2: the learner is the composite of a prior and a clamp game | `diffusionGame`, `scalarLoss_diffusionGame` | entropy 0, a choice (Daniel, 2026-12-22; the version with Shannon's entropy is `learnerGame` below); the prior law and the observation kernel are parameters, not tied to $\Phi$ and the clamp; a hard clamp is a condition on the inversion's support | `implicit_energy` |
| the same: its inversion is the proximal inference | `scalarLoss_prox_le`, `inv_eq_dirac_of_scalarLoss_le` | **convex $\Phi$**: the answer's Dirac law has the least loss of all inversions that respect the evidence, and is the only one that does if every free $\rho_i \ne 0$; that the answer exists and depends measurably on $z_0$ is a hypothesis | `implicit_infer` |
| the same: the entropy of a Dirac inversion is $-\infty$ | `klDiv_dirac_eq_top` | relative entropy to any measure without atoms | none |
| the same, §2: the decomposition of the relative entropy into likelihood energy, prior energy and entropy | `variationalGame`, `scalarLoss_variationalGame`, `neg_log_evidence_le_scalarLoss`, `scalarLoss_eq_neg_log_evidence_iff` | for any prior and observation with positive densities, relative to any σ-finite measure; the inversion has a density, and the three log-densities are integrable under it; `bayesPosterior` is shown to be Bayes' rule (`compProd_eq_swap_bayesPosterior`) | `scalar_free_energy` |
| the same, §2 and §6 item 1: the learner's loss is a variational free energy | `learnerGame`, `scalarLoss_learnerGame`, `neg_log_evidence_le_learnerGame`, `scalarLoss_learnerPosterior`, `learner_bayes` | **one noise-free node** at $\lambda = \alpha^2/\sigma^2$, where $\Phi$ is the negative log-density of the data law smoothed at $\sigma/\alpha$ (`nodePotential_eq_levelPotential`); **soft inputs only**: a coordinate with $\rho_i = 0$ is not observed, and $\rho_i = \infty$ is not covered; the inversion has a density, second moments and an integrable log-density (`hac`, `h2`, `hH`); any data law, with second moments only for the bound being attained | `implicit_energy`, `density_lambda`; no test of the bound |
| the same, §6 item 1: the Gaussian inversion | `gaussianInversion`, `scalarLoss_gaussianInversion_eq`, `scalarLoss_gaussianInversion`; `shannonEntropy_affine` for the entropy | $\mathcal N(m, AA^\top)$ with $\det A \ne 0$, $m$ and $A$ measurable in the evidence; every integrability hypothesis is discharged. That the Laplace covariance $J_{FF}^{-1}$ is a good choice is not proved | `laplace_belief` |
| the same chain rule, for fixed laws | `multivariate_chain_rule` | used by `Game.loss_comp`; the prior and the observation are fixed, and the inversions are given as a law on $(y, b)$ and a kernel $y \mapsto (x, a)$, not built from a game; energies in Banach spaces, without the cones $K_c$; convergence of the integrals is a hypothesis, which the note does not state | `compose_free_energy` |
| [[Scalar and Multivariate Energy]] §5: linear and convex scalarisations | `scalarise_average_of_linear`, `scalarise_average_le_of_convex` | $\sigma_c$ continuous; integrability a hypothesis | `chain_rule_defect` |
| the same, §5: the gap of $\tfrac12\lVert\cdot\rVert^2$ is a variance | `jensenGap_sq_norm` | the variance is written $\mathbb E\lVert \mathbf F - \mathbb E\mathbf F\rVert^2$, not as the trace of a covariance; $\mathbf F$ square integrable, in any Hilbert space | `chain_rule_defect` |
| [[Implicit Diffusion Learners]] §3: the stop-gradient field is conservative | `hasGradientAt_nodePotential` | fixed finite nodes, the form the code evaluates, with the linear term inside the potential; Tweedie's formula is a hypothesis here and a theorem in the next rows; the form with $\mathbb E_{t,\varepsilon}$ is not proved | `field_nodes`; VariationalDiffusion's suite, "the deterministic field is the gradient of a smoothed log-density" |
| the same, with an optimal predictor | `hasGradientAt_nodePotential_of_isOptimal` | no hypothesis on scores: the data law is **any** probability measure on a finite-dimensional space, without density or moments; the predictor is continuous (as a network is) and has the least denoising loss (`noiseLoss`) at every node's level, not only on average over levels; $\sigma_k > 0$, $\alpha_k \ne 0$; fixed finite nodes | `field_nodes`; the same test |
| the same, proof, first step: Tweedie's formula | `hasGradientAt_log_noisedDensity`, `posteriorNoise_eq_neg_smul_gradient` | at **every** $x$, not almost every; $p_t$ and the posterior mean are explicit integrals over the data law (`noisedDensity`, `posteriorNoise`), shown to be the density of $\alpha y + \sigma\varepsilon$ (`map_noised`) and the conditional expectation of $\varepsilon$ given it (`posteriorNoise_ae_eq_condExp`) | `denoise`, `analytic.jl`; VariationalDiffusion's suite |
| [[Backpropagation through Implicit Inference]] §2: the adjoint gives the derivative of the answer in the targets, the hard inputs, the precisions and the parameters | `hasFDerivAt_loss`, `hasFDerivAt_loss_nodeField`; `existsUnique_adjointState` for the adjoint equation, `exists_branch` for the answer near the query | an **exact** root with $J_{FF}$ invertible (a stable answer has that: `Nondegenerate.of_stable`), the field strictly differentiable there ($C^1$ is enough), an exact adjoint solve; holds for every choice of answers that is continuous at the query, so not across a jump to another basin. The error from a tolerance, in the root or the solve, is not bounded | `implicit_pullback`; VariationalDiffusion's suite compares it with finite differences |
| the same: the optimal noise predictor is the posterior mean | `isOptimalPredictor_posteriorNoise`, `IsOptimalPredictor.ae_eq`, `IsOptimalPredictor.eq_of_continuous` | among all measurable predictors; unique up to Lebesgue-null sets, and everywhere if continuous | none |
| the same, §4: a minimiser over the clamped set is an answer | `isAnswer_of_isMinOn` | finite precisions; a hard input is a clamped coordinate | `implicit_infer` |
| the same, §4: inference is a proximal point | `isMinOn_of_isAnswer`, `isAnswer_unique` | **for convex $\Phi$ only**; there an answer is a global minimiser, and the only one if every free coordinate has $\rho_i \ne 0$ | `implicit_infer` |
| the same, §4: when $\Phi$ is convex | `convexOn_nodePotential`, `isMinOn_of_isOptimal`, `isAnswer_unique_of_isOptimal` | **log-concave data law** (`IsLogConcave`, Borell's definition by sets, so laws on an affine subspace are included), a continuous optimal predictor, finite nodes with nonnegative weights. Sufficient, not necessary: the circle's law is not log-concave, but $\Phi$ is convex for it at large smoothing | `implicit_infer`; no test of convexity |
| the same, §4–§5: a stable answer is a strict local minimiser | `lt_queryEnergy_of_stable` | any potential whose gradient is differentiable at the answer; among the clamped points near it | `implicit_infer`'s `stable` |
| the inequality behind the convexity (Prékopa–Leindler, Brunn–Minkowski), not in Mathlib | `IsLogConcave.prekopaLeindler`, `isLogConcave_volume`, `isLogConcave_exp_neg`, `IsLogConcave.map`, `IsLogConcave.prod` | measurable functions with values in $[0, \infty]$; the density $e^{-V}$ on a convex set for a convex $V$ covers uniform and Gaussian laws | none |
| [[Loopy Message Passing]], "Local convergence": eigenvalues below $q < 1$ give the rate $q$; on a tree all are $0$ | `linear_rate`, `eigenvaluesBelow_of_acyclic` | a differentiable map on finitely many real messages with a given fixed point; that a factor's message map is differentiable is assumed | `bench/bp_spectrum.jl` measures the rate on the divider |
| the same note, damping: the spectrum of the damped sweep, and when some damping makes a fixed point stable | `mem_eigenvalues_dampedJacobian`, `eigenvaluesBelow_dampedSweep`, `exists_oneSided_damping_iff`, `exists_uniform_damping_iff`, `exists_damping_linear_rate` | the flooding sweep's two blocks, one weight for all factor messages; the limit is local | the measured rates at damping 0.5 and 0.8 there |
| the same note, weak couplings (Mooij & Kappen 2007) | `flood_converges`; `flood_converges_of_two_neighbours` for a single loop | pairwise models with $\pm 1$ variables, for symmetric $J$ with a zero diagonal; `flood` is the sweep on dense matrices of half log-odds, not Mycelium's store | none |
| the same note, sequential sweeps: the radius is flooding's squared | `mem_eigenvalues_sequentialJacobian`, `eigenvaluesBelow_sequential_iff` | the order "all factor messages, then all variable messages"; linearised | `bench/bp_spectrum.jl` measures $\rho^2$ |
| the same note, "Gaussian graphs" | `converges_of_pairwise`, `converges_of_walkSummable`, `IsPairwise.walkSummable`; `exists_precision_limit` for the precisions alone | **scalar** variables, factors on at most two and one for each pair; one step is two flooding sweeps; messages without the factor's own share of the diagonal; walk-summable is defined by the comparison matrix, its equivalence with the spectral radius of $\lvert R\rvert$ is cited | none; a scratch run on 150 random loopy graphs agrees |
| the same note, "Vector variables and wide factors" | `precisions_converge`, `exact_of_fixed`, `means_diverge` | messages are functions defined by an infimum, `step`; that it equals the elimination of the other variables, with linear terms and constants, is `VectorPropagation.step_quad`, for `quadGraph` with proper priors and nonnegative factors, where `Proper` holds (`HasPriors.proper`, `exists_dominates`); that this is the Gaussian marginal is not stated with integrals; `exact_of_fixed` is stated with gradients; `exact_of_step_fixed` derives them from a fixed point of `step`, for differentiable messages and attained infima (`exists_isMinOn_cost`), and still asks for monotone gradients of the factors and strictly monotone ones of the cavities; `precisions_converge` is for the homogeneous quadratic parts; `step_quad` says that linear terms leave the precisions alone, and `triples` is not written as a `quadGraph` | none; scratch runs on 60 random graphs and on the counterexample agree |
| the same note, "When the means converge" | `means_converge`, `means_converge_of_posDef`, `existsUnique_mean`, `posDef_of_factors`, `pair_factor` | **scalar** variables, factors of any width; each message renewed once at least in every $N$ steps; all messages of a step from the state before it; no damping, no stale reads; the start (`Start`) has nonnegative precisions without the factor's own share, and no linear term where a factor has no coupling; the uninformative start is the next row | none; a scratch run on 60 random graphs in random sequential order agrees |
| the same note, "With proper priors the start does not matter" | `means_converge_of_priors`, `means_converge_of_staysNonneg`; `step_quad` ties the messages to `MinSum.step` | as in the row above, and proper priors and factors with a nonnegative quadratic form (`HasPriors`); every start with nonnegative physical precisions (`Physical`), any linear terms; the rate holds from a step `n₀` on; a bound is in the row "Uninformative start, vectors" | none; a scratch run on 50 random graphs in random sequential order, from flat and from random messages, agrees |
| the same note, "Vector variables" | `VectorPropagation.means_converge`, `means_converge_of_posDef` | variables in Euclidean spaces of finite dimension; operator norms of the blocks and a lower bound `l` of each diagonal block; schedules as for scalars; the start has at least the own share, and exactly it where a factor has no coupling (`Start`) | none; a scratch run on 25 random graphs agrees |
| the same note, "Uninformative start, vectors": any start with proper priors, how many sweeps it takes, one exact mean | `VectorPropagation.means_converge_from`, `means_converge_of_gain`, `means_converge_of_margin`, `means_converge_of_priors`, `sweep_margin`, `sweep_margin_of_gain`, `MinSum.step_concave`, `MinSum.iterate_gain`, `step_quad`, `existsUnique_isMean` | as in the row above, and proper priors and nonnegative factors (`HasPriors`, with symmetric blocks); every start with symmetric nonnegative physical precisions; the bounds are the conditions `hn` on `n`, far from sharp with weak priors, and `hr` on `m'`, whose `θ` is computed from `k` sweeps; both are sufficient only; scalars are the case `E v = ℝ` | none; scratch runs on 30 random graphs with weak priors agree |
| the same note, "Outside it, damping can fail altogether" | `roundTrip_unbounded`, `flooding_unbounded`, `message_state` | one graph of three variables and three factors, all exact means zero; starts with the converged precisions; `flooding` models the damping of `Mycelium` on the messages from factors to variables, not its code | none; a scratch run agrees, also from uninformative messages |
| [[RQ-003 When Local Gradients Are Exact]]: exact inversions make **frozen** local gradients exact; Definition 29 of AutoBayes is another operator, for which this fails | `hasFDerivAt_loss_of_exact`, `hasFDerivAt_loss_of_eventually_exact`; `hasFDerivAt_neg_log_evidence` for Fisher's identity; `localGradient` is Definition 29, and `localGradient_eq_of_exact`, `hasFDerivAt_neg_log_evidence_localGradient_iff` say what it adds and when it is exact; `binary_composite`, `binary_frozen`, `binary_downstream` for the counterexample, written out as functions, and `binaryGames_exact`, `binaryGames_localGradient`, `binaryGames_not_gradient` for it as two games | two composed **finite discrete** games with positive probabilities and differentiable models, the prior fixed; exactness is needed at the one parameter only, for the prior at hand, if the inversions are differentiable there | the default driver's fixed-belief gradient; `lib/Lenticulum.jl/test/lp021.jl` compares it with differences on a Gaussian tree, not on a discrete one |
| the same, for approximate inversions: what the frozen local gradient drops | `hasFDerivAt_loss` | the exact formula $\sum_w (\log q_w - \log p_w)\, dq_w$; no bound on the distance of the fixed points | none |
| [[Switching Constraint Factors#^prop-linear-gaussian\|Switching Constraint Factors]], §1: linear-Gaussian graphs stay Gaussian | `isGaussian_graph`, `isGaussian_marginal`, `isGaussian_section`, `isGaussian_tilt`; `lintegral_site_ne_top_iff` for when a site is normalisable | potentials are exponentials of any quadratic polynomial; exact constraints and clamped variables enter as an affine subspace; the prior may be degenerate; for a degenerate joint a conditional is a clamped graph, not a disintegration | `lib/Lenticulum.jl/test/switching_constraint.jl` tests messages, not this |
| the same, §1: which potentials keep the messages in the family | `isSiteSum_message`, `isSiteSum_forall_message_iff`; `exists_marginal_site` | the message on the other channels is one proper Gaussian on all of them together; "only if" for a single continuous channel | none |
| the same, §4: the local free energy, and when it is a divergence | `freeEnergy_switching`, `mixedEntropy_eq`, `freeEnergy_eq_kl`, `neg_log_le_freeEnergy`, `switching_normalisable_iff` | positive weights; any belief with second moments **and integrable $\rho_k \log \rho_k$**, Gaussian or not; `freeEnergy_eq_kl` needs $Z_f$ to be the mass of $f$, and `freeEnergy_eq_shift` is the bare identity; the entropy $H(x \mid k)$ is an integral, its Gaussian value is `shannonEntropy_affine`; divergences are integrals of densities | the Bethe free energy in `lib/Lenticulum.jl/test/switching_constraint.jl` |
| the same, §5: composition gives finite mixtures, and the converse | `isGaussianMixture_graph`, `gaussianMixture_eq_switching` | any weights and discrete factors on the outcomes; finite, nonzero total mass; the converse for nonsingular covariances | none |
| [[Universal Approximation for Implicit Diffusion Learners]], [[Universal Approximation for Implicit Diffusion Learners#^lem-persistence\|Lemma 1]], in full | `persistence_of_answers`, with `exists_conditioned` and `exists_uniform_conditioned` for the constant $\mu$ | stronger: the residuals need to be close on $Q \times Y$ only, not on a neighbourhood $W$, and the perturbed one only differentiable in $y$; $Q$ is a compact space, and $\mu$ is any common lower bound of the conditioning, stated through $\lvert Jx\rvert$ and $\langle x, Jx\rangle$ instead of singular values and eigenvalues | none |
| the same, steps 1 and 2, for one answer | `newtonMap_contracts`, `existsUnique_zero_near` | one query and one answer; the constants $\mu$, $r_0$, $\delta$ are given | none |
| the same, step 3 | `stable_of_near`, `unstable_of_near` | the note's appeal to Weyl's inequality is replaced by a bound on $\langle x, Jx\rangle$ | the flag `stable` |
| the same, [[Universal Approximation for Implicit Diffusion Learners#^lem-shifts\|Lemma 2]] | `exists_shift_inverse` | same statement; the proof takes the shift farthest from the origin as the direction $v$ | none |
| the same, [[Universal Approximation for Implicit Diffusion Learners#^prop-realisation\|Proposition 3]] | `exists_node_realisation`, `exists_energy_realisation`, `exists_field_realisation` | $C^k$ with $k \le \infty$; $E$ is $C^k$ jointly in $u$ and the level (or its time features), as Theorem 4 needs; equality on a neighbourhood of $K$ | `field_nodes` |
| the same, [[Universal Approximation for Implicit Diffusion Learners#^thm-answers\|Theorem 4]], universal approximation of answers | `exists_energy_network_of_pinkus`, `exists_field_network_of_pinkus`; for any dense class of networks `exists_energy_network`, `exists_field_network` | **Pinkus' density theorem is the hypothesis `PinkusDensity`**; a query is a compact family of residuals on a subspace (`Query`), and the library's queries are the case `coordQuery`, whose answers are those of `IsAnswer`; the schedule needs only $\alpha^\ast \ne 0$ and positive weights $c_k$, not $\alpha_k \le 1$; the Hausdorff form is not stated | `implicit_infer`, `field_nodes` |
| the same, §5 item 1, functions | `regular_functionEnergy`, `universal_approximation_function` | $f$ is $C^2$ on the whole space, not on $D$ only; the closeness of the derivatives $\partial_x y$ is not proved; the network statement assumes `PinkusDensity` | none |
| the same, §5 item 2, scalar branches | `regular_branchEnergy`, `universal_approximation_branches` | the branches only have to be distinct at every $x \in D$, not ordered; no count of the maxima; the network statement assumes `PinkusDensity` | none |
| the same, §5 item 3, the circle | `regular_circle_right`, `regular_circle_left`, `universal_approximation_circle` | any compact $D \subset (-1, 1)$, one network for both directions; the bound $\mu \sim \kappa$ is not proved; the network statement assumes `PinkusDensity` | none |

## "A statistical game whose inversion is a proximal operator"

The sentence of [[The Diffusion Family]] now has a precise form (`diffusionGame`, `scalarLoss_prox_le`,
`inv_eq_dirac_of_scalarLoss_le`), and limits:

- **"Is a statistical game" is weak by itself.** Definition 20 of AutoBayes ties neither the energy nor the
  entropy nor the inversion to the model, so almost anything is a game. The content is in the second half.
- **"Whose inversion is a proximal operator" holds for a convex potential and entropy 0.** There the
  proximal point is the optimal inversion, among random ones too. With an entropy such as Shannon's a
  Dirac inversion has infinite loss, and the optimal inversion is a spread-out posterior instead: for
  Shannon's entropy, one noise level and soft inputs it is the exact posterior, and nothing else
  (`neg_log_evidence_le_learnerGame`). So the two choices of entropy give two games with different optimal
  inversions, and only the second one's loss bounds the evidence. The bound is for inversions with a density, second moments and a finite
  entropy, and the posterior attains it if the data law has second moments. That a Dirac has infinite loss is the convention of the
  extended-real divergence; the Lean definition `shannonEntropy` returns $0$ there.
- **Not for a non-convex one.** On the circle a query can have two stable answers
  ([[Implicit Diffusion Learners]] §6): every minimiser is an answer (`isAnswer_of_isMinOn`), but not the
  other way round. A stable answer is a strict local minimiser (`lt_queryEnergy_of_stable`), no more.
- **So the slogan is literally true for log-concave data**: Gaussian smoothing keeps the data law
  log-concave, so $\Phi$ is convex at every choice of nodes (`convexOn_nodePotential`). Relations with
  several answers to a query, the ones this package is for, are outside this class.

## What a proof here does and does not give

- **Lean's kernel checks the proof, not the reading.** Whether the Lean statement says what the note
  says is judged by a person; the third column is that judgement written down.
- **No Julia code is verified.** The theorems are over $\mathbb R$; the code runs in floating point,
  stops at tolerances, and calls LAPACK and AD. There is no route from Julia source to a Lean proof
  that we know of. What connects them is the last column: a test that checks, on instances, the
  identity the theorem states. A verified reference implementation of a discrete case to test
  against is proposed as V15.
- **Hypotheses are named.** A theorem that needs an unproved result takes it as a hypothesis in its
  statement; it is never an `axiom` or a `sorry`. `lean/AxiomCheck.lean` fails if a theorem of the
  library uses anything beyond Lean's three standard axioms.

## Conventions

- **A review reads the definitions and the statements, not the proofs** (Daniel, 2026-12-23). Lean checks
  the proofs. A reviewer asks whether each `def`, and the hypotheses and conclusion of each theorem in the
  table, say what the note says, and whether the hypotheses can be met at all.
- One file per vault note or section. Its header names the note, the statement and the Julia code.
- A theorem enters the table above in the commit that proves it. A statement of the vault that turns
  out wrong, or short of a hypothesis, while being formalised is corrected in its note.
- An open question ([[Research Questions]]) is formalised once it has an answer; until then its
  statement alone can be a definition of type `Prop`, not a theorem with `sorry`.
- Lean's version is `lean/lean-toolchain` and Mathlib's the matching tag in `lean/lakefile.toml`; they
  are raised together.

## Running it

With [elan](https://github.com/leanprover/elan), or in the repository's Nix shell (`nix develop`), which
has it:

```sh
cd lean
lake exe cache get               # Mathlib, prebuilt; about 8 GB on disk
lake build
lake env lean AxiomCheck.lean
```

## Related work

[FormalizeSampling](https://github.com/hendrydong/FormalizeSampling) proves discrete-time convergence
bounds of DDPM-type samplers in Lean, and Tweedie's formula among their lemmas. It is about the
accuracy of samplers, and this library about inference in a learned relation. Its licence (Apache 2.0)
would allow reuse. Its `postMean_ae_eq_tweedie` was not used for V2: it is on Lean 4.35, holds for almost
every point, and is stated for the steps of its own time grid. Only the statement was read, not the library.

Related: [[Backlog V Formal Verification]], [[L-ADR-0011 Lean for the vault's theorems]],
[[Research Questions]], [[Engineering Standard]]
