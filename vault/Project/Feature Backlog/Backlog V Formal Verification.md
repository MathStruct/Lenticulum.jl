#overview

> Section V of the [[Feature Backlog]]: the vault's theorems in Lean, and the theory they still need. What is
> proved, and how it differs from the notes, is in [[Formal Verification in Lean]]. Open rows only; a row
> that is done moves to [[Backlog Done 2026-12]] with its id. Status, priority, ids and the column *needs*
> are explained in [[Feature Backlog]], which also holds the dependency graph.

> Sources: original to this repository; the sources of each row are in its *source* column.

All rows were asked for by Daniel on 2026-12-22 ("a lot of theory that is yet to be formalized. And also
quite some theoretical problems to be solved"); *source* names the note that holds the statement. The
judgements of difficulty are expectations, not measurements.

## The diffusion learner

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| V2 | Tweedie's formula for a probability law on $\mathbb R^n$ smoothed by a Gaussian, and that the posterior mean of the noise is the optimal predictor, so that the hypothesis `hε` of `hasGradientAt_nodePotential` becomes a theorem. First look at FormalizeSampling's `Diffusion.postMean_ae_eq_tweedie` (licence, Mathlib version, almost everywhere against everywhere) | proposed | — | medium | [[Implicit Diffusion Learners]] §3 | the one hypothesis between the proved identity and the note's theorem |
| V3 | The conservative field with the expectation over $(t, \varepsilon)$ in place of finite nodes: differentiation under the integral, with the integrability it needs | proposed | V2 | low | [[Implicit Diffusion Learners]] §3 | the note says averaging "commutes with $\nabla_z$" without a condition; the code uses finite nodes |
| V4 | The other half of "inference is a proximal point": a stable answer is a strict local minimiser (the second-order condition), and $\Phi$ is convex when the data law is log-concave (Gaussian smoothing keeps log-concavity, through Prékopa–Leindler, which may have to be proved first) | proposed | — | medium | [[Implicit Diffusion Learners]] §4–§5 | says for which data the slogan of [[The Diffusion Family]] is literally true |
| V5 | Lemma 1 in full: the constants $\mu$, $r_0$, $\delta_0$ uniform over the compact query set, and step 4 (no other zeros), on top of `existsUnique_zero_near` | proposed | — | medium | [[Universal Approximation for Implicit Diffusion Learners]] §2 | the vault's most original proof, corrected twice by reviews |
| V6 | Lemma 2 and Proposition 3: a finite sum of shifts can be inverted, so the node sum realises any target on a compact set | proposed | — | medium | [[Universal Approximation for Implicit Diffusion Learners]] §3 | elementary; its recursion is also the starting point of [[RQ-002 Shift Deconvolution with Three or More Noise Draws]] |
| V7 | Theorem 4, universal approximation of answers, with the density of one-hidden-layer networks in $C^m$ (Pinkus 1999, Theorem 4.1) as a hypothesis | proposed | V5, V6 | medium | [[Universal Approximation for Implicit Diffusion Learners]] §4 | the main expressiveness claim of path B |
| V8 | The density theorem itself, which would make V7 unconditional. Check first whether Mathlib or another library has it by then | proposed | V7 | low | Pinkus 1999, Theorem 4.1 | a large piece of general approximation theory, useful beyond this repository |
| V16 | The two denoisers told apart: the posterior mean is the proximal operator of *some* penalty (Gribonval 2011; not in `refs.bib`, statement to be checked), which in general is not the negative log-prior, whose proximal operator is the MAP denoiser | proposed | V2 | low | [[ProxDM and Proximal Alternatives]] §4 | the two readings of "a diffusion model's inversion is a proximal operator" are easily confused |
| V14 | The adjoint of implicit inference: the derivative of a stable answer in the parameters and the evidence, from Mathlib's implicit function theorem | proposed | — | medium | [[Backpropagation through Implicit Inference]] §2–§3 | `implicit_pullback` implements this formula |

## Games and factor graphs

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| V18 | What V9 left open: identity games and associativity up to the regrouping of latent and energy spaces (AutoBayes, Remark 24), and the parallel composition (Definition 25) | proposed | — | low | [[Scalar and Multivariate Energy]] §4, §7; [[Formal Verification in Lean]] | the notes speak of functors and lax functors; without these laws there is no category |
| V19 | The learner's game with its parts tied together: the clamp's energy as minus the log-density of a Gaussian observation, $\Phi$ as the potential of the prior law at one noise level, and a Gaussian inversion $\mathcal N(\mu, \Sigma)$ with its Shannon entropy, so that the loss is a variational free energy | proposed | V2 | medium | [[The Implicit Diffusion Factor as a Statistical Game]] §2, §6 item 1 | with entropy 0 the loss is not a bound on the evidence |
| V10 | The Bethe free energy is exact on a tree, for finite discrete variables: the junction-tree factorisation, and the free energy equal to $-\log Z$ | proposed | — | medium | [[Bethe Free Energy]], "Why it is exact on a tree" | the basis of every exactness claim of path A; the discrete case needs no measure theory |
| V11 | On a loopy graph, fixed points of belief propagation with positive messages are the interior stationary points of the Bethe free energy (Yedidia, Freeman & Weiss 2005), finite discrete case | proposed | V10 | low | [[Bethe Free Energy]], "On a loopy graph" | used, by citation, for the envelope gradient |
| V12 | Local convergence of belief propagation: near a fixed point where the linearised sweep has spectral radius below 1, the sweep converges at a linear rate, and what damping does to the radius. **The vault has no such statement yet**: write it first, for the flooding sweep in natural parameters; the general fact about iterations is standard, the content is when the condition holds. `bench/bp_spectrum.jl` measures the spectrum on the divider | proposed | — | medium | Daniel ("a local convergence result for optimizing them with Bethe free energy"); [[Loopy Message Passing]], [[Composing Optimisers]] §4 | today convergence is only observed at run time |
| V13 | Switching factors: Propositions 1, 3 and 4 and Lemma 2 (linear-Gaussian graphs stay Gaussian; the local free energy; composition gives exactly the finite mixtures) | proposed | — | medium | [[Switching Constraint Factors]] §1, §4, §5 | the expressiveness claims of path C; degenerate Gaussians need care |
| V17 | Exact inversions make local gradients exact, for finite discrete games: the case [[RQ-003 When Local Gradients Are Exact]] expects "to be proved" (envelope theorem and Fisher's identity), on `Game` of `lean/Lenticulum/StatisticalGame.lean` | proposed | — | medium | [[RQ-003 When Local Gradients Are Exact]] | the one part of a research question whose proof is already sketched; it decides when `DiagonalCoupling` can stay the default |

## The link to the code

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| V15 | An executable reference in Lean: sum-product on discrete trees over $\mathbb Q$, proved to give the marginals and $Z$, run on random trees to write cases that Mycelium's suite reads and compares with | proposed | V10 | low | [[Formal Verification in Lean]], "What a proof here does and does not give" | the nearest thing to verifying the Julia code: an oracle that is itself proved. The suites already compare with enumeration, so its gain is to be weighed first |
