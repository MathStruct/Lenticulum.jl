#overview

> Section V of the [[Feature Backlog]]: the vault's theorems in Lean, and the theory they still need. What is
> proved, and how it differs from the notes, is in [[Formal Verification in Lean]]. Open rows only; a row
> that is done moves to [[Backlog Done 2026-12]] with its id. Status, priority, ids and the column *needs*
> are explained in [[Feature Backlog]], which also holds the dependency graph.

> Sources: original to this repository; the sources of each row are in its *source* column.

The rows before the production section were asked for by Daniel on 2026-12-22 ("a lot of theory that is yet to be formalized. And also
quite some theoretical problems to be solved"); *source* names the note that holds the statement. The
judgements of difficulty are expectations, not measurements.

## The diffusion learner

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|

## Games and factor graphs

The rows V47 to V54, found by comparing the statements of the vault with the table of [[Formal Verification in Lean]] (2026-12-24), are done, and so is V55, which came with L27. V56 to V58 are gaps that the notes themselves name (Daniel: "Add all three"); V56, the smooth dependence of converged beliefs with mean-field nodes, V57, pruned mixtures, and V58, the quartic coefficient of the soft switch, are done. V59, the cost of a shared curvature, came with F30 and is done. V60, the switching chain, V62, Gaussian branches through a QR factorisation, V63, the gradient of their log evidence, V64, unique readouts and the gradient at a singular Jacobian, V65, when a learned relation collapses, V66, exchanging beliefs between frozen models, V67, what flattening a chain of relations costs, V68, Gaussian beliefs in canonical form, V69, one noise level as a fixed point of the denoiser, V70, overlays and their tropical limit, V71, confluence of chip firing with a switching rule, V72, modifiers of a fixed-point map, V73, learned losses and regularisers, and V74, linear relations as a hypergraph category, are done, V75 sharpened V71 to an exact condition, V76, certificates for the gradient after an edit, V77, weights of potential games, V78, local bounds for risks, V79, edits of a circle of minima, V80, the Born joint, V81, the bound of a diffusion chain, V82, operations on beliefs, V83, the open points of V74, V84, energies and entropies, V85, the Fisher metric of a loop, V86, the variances on a loop, V87, lifts of finite relations, V88, certificates from residuals, V89, messages with local clocks, V90, a loop of vector variables, V91, when its fixed point exists, V92, several loops, V93, a sum over words for small couplings, V94, the same on graphs, V95, existence and convergence there, V96, the means, V97, bounds for the speed and the error, V98, exactly when there is a fixed point, V99, the limit of covers without absolute convergence, V100, a margin is the same as summable squares, V101, few small eigenvalues on covers, V102, the limit of covers without a margin, V103, random covers, V104, the Fisher metric of trees, longer loops and hidden variables, V105, the Fisher metric of linear Gaussian graphs, V106, a chain rule for it on trees with hidden variables, V107, the exact metric from loopy propagation, V108, parameters in the precisions, V109, parameters in the linear maps, V110, when the means of Gaussian belief propagation converge, V111, a condition on the joint precision for damping, V112, how much damping is enough, V113, the same for variables with several components, V114, how fast the damped sweeps converge, V115, damping while the precisions still change, V116, how fast these sweeps converge, V117, a better constant in the rate, V118, updates of one message at a time, V119, a number for their damping, V120, a damping of fixed size for small couplings, V121, a much smaller one for couplings up to 7/20, V122, the damping 1/500 for couplings up to 1/4, V123, the damping 1/2500 for couplings up to 7/20, and V124, a better estimate of one round, which makes these numbers 1/160 and 1/750, are done; V61, energies on embeddings, is done too ([[Energies on Embeddings]]).

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|

## The theory of PR 55

Proposed on 2026-12-24 after reading the notes that came with PR 55 (Daniel: "Do that!"). The Morse–Bott lemma ([[Morse-Bott Critical Manifolds]]) is done (V43), and so is the
answer in [[RQ-004 Is the Bethe Criterion Consistent for Structure Learning|RQ-004]] (V44). The answer in [[RQ-002 Shift Deconvolution with Three or More Noise Draws|RQ-002]] is proved too (V46).

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|

## Latent energies and joint embeddings

Asked for by Daniel on 2026-12-24 (a discussion of JEPAs, in Vibe): what must hold before an energy on a learned embedding defines a distribution on data.

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|

## The link to the code

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|

## Production readiness and composition

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| V125 | **Shared priors.** State a gluing rule for two joint laws with a common marginal, including zero mass and absolute continuity. Prove the finite case, exhibit incompatible marginals and state what extra assumptions overlapping interfaces and cycles need. [[Gluing Models with a Shared Prior]]: the finite case is in Lean, general measures and trees of models only in the note. | done, not reviewed | — | high | [[LP-127 Production readiness and compositional learning]] | Defines when a posterior can supply a likelihood. |
| V126 | **Observable error under composition.** Extend RQ-010 and RQ-017. Separate model, inference and solver errors, prove a local gain bound under transversality and test its failure at contact of order k. Give a sparse estimator or state when the gain is unknown. | proposed | — | high | [[LP-127 Production readiness and compositional learning]] | Small local errors can remove a branch. |
| V127 | **Rare evidence.** Extend F22 and RQ-018 to shrinking neighbourhoods with explicit coverage and regularity. Separate smoothing bias from conditional Wasserstein error and give a counterexample without coverage. | proposed | — | high | [[LP-127 Production readiness and compositional learning]] | A joint error bound loses strength on rare queries. |
| V128 | **Approximation after elimination.** For a restricted graph class, bound marginal error from component merging and loop approximation separately. Compare exact elimination, adaptive clusters and loop corrections. Give counterexamples to inferring accuracy from local consistency. | proposed | — | high | [[LP-127 Production readiness and compositional learning]] | A fixed point can have incorrect marginals. |
| V129 | **Observable derivatives.** Extend L27 and RQ-021 to nonlinear constant-rank residuals. Specify compatibility of parameter perturbations and invariance along fibres. Give a rank-change counterexample and delimit valid gradients under RQ-024. [[Observable Derivatives at Constant Rank]]: in Lean for finite-dimensional hidden states; a criterion for a gradient that continues across a change of rank stays open. | done, not reviewed | — | high | [[LP-127 Production readiness and compositional learning]] | Nonunique hidden states may still give a unique observable derivative. |
| V130 | **Identify geometry and mass.** Characterise the freedom in residual scaling, transverse precision and tangential density. Derive the volume correction at regular level sets and test invariance under reparametrisation. State where singular crossings invalidate it. | proposed | — | high | [[LP-127 Production readiness and compositional learning]] | A ridge, a zero set and a support encode different objects. |
