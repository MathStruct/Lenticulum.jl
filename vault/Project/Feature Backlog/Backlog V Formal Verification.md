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
| V3 | The conservative field with the expectation over $(t, \varepsilon)$ in place of finite nodes: differentiation under the integral, with the integrability it needs | proposed | — | low | [[Implicit Diffusion Learners]] §3 | the note says averaging "commutes with $\nabla_z$" without a condition; the code uses finite nodes |
| V4 | The other half of "inference is a proximal point": a stable answer is a strict local minimiser (the second-order condition), and $\Phi$ is convex when the data law is log-concave (Gaussian smoothing keeps log-concavity, through Prékopa–Leindler, which may have to be proved first) | proposed | — | medium | [[Implicit Diffusion Learners]] §4–§5 | says for which data the slogan of [[The Diffusion Family]] is literally true |
| V8 | The density theorem itself, `PinkusDensity` in `lean/Lenticulum/UniversalApproximation.lean`, which would make the proved Theorem 4 (V7, done) unconditional. Check first whether Mathlib or another library has it by then | proposed | — | low | Pinkus 1999, Theorem 4.1 | a large piece of general approximation theory, useful beyond this repository |
| V21 | What V20 left of §5: chains and products of learners (item 4, "the errors add"), the derivative of the answer in the query (item 1), and the rate $\mu \sim \kappa$ near the circle's branch points (item 3) | proposed | — | low | [[Universal Approximation for Implicit Diffusion Learners]] §5 | item 4 is what `examples/chain.jl` relies on |
| V16 | The two denoisers told apart: the posterior mean is the proximal operator of *some* penalty (Gribonval 2011; not in `refs.bib`, statement to be checked), which in general is not the negative log-prior, whose proximal operator is the MAP denoiser | proposed | — | low | [[ProxDM and Proximal Alternatives]] §4 | the two readings of "a diffusion model's inversion is a proximal operator" are easily confused |
| V24 | What V14 left open: the error of the adjoint gradient when the root and the linear solve have a tolerance (the bounds of Pedregosa 2016 and Grazzi et al. 2020), and when the backward pass uses another Jacobian (§6 and §9 of the note) | proposed | — | low | [[Backpropagation through Implicit Inference]] §6, §9 | the code's roots and Krylov solves have tolerances |

## Games and factor graphs

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| V18 | What V9 left open: identity games and associativity up to the regrouping of latent and energy spaces (AutoBayes, Remark 24), and the parallel composition (Definition 25) | proposed | — | low | [[Scalar and Multivariate Energy]] §4, §7; [[Formal Verification in Lean]] | the notes speak of functors and lax functors; without these laws there is no category |
| V23 | What V19 left open: several nodes, where $\Phi$ is a weighted average of negative log-densities and $e^{-\Phi}$ has to be normalised (and shown integrable) before the loss bounds an evidence; hard inputs, as an observation with an atom or a conditional law; and the stationarity of the Gaussian loss in $(m, A)$, to be compared with the Laplace covariance $J_{FF}^{-1}$ of `laplace_belief`. (V22 is a row on `dev`) | proposed | — | low | [[The Implicit Diffusion Factor as a Statistical Game]] §6 item 1; [[Formal Verification in Lean]] | the code uses several nodes and hard inputs |
| V11 | On a loopy graph, fixed points of belief propagation with positive messages are the interior stationary points of the Bethe free energy (Yedidia, Freeman & Weiss 2005), finite discrete case | proposed | — | low | [[Bethe Free Energy]], "On a loopy graph" | used, by citation, for the envelope gradient |
| V12 | Local convergence of belief propagation: near a fixed point where the linearised sweep has spectral radius below 1, the sweep converges at a linear rate, and what damping does to the radius. **The vault has no such statement yet**: write it first, for the flooding sweep in natural parameters; the general fact about iterations is standard, the content is when the condition holds. `bench/bp_spectrum.jl` measures the spectrum on the divider | proposed | — | medium | Daniel ("a local convergence result for optimizing them with Bethe free energy"); [[Loopy Message Passing]], [[Composing Optimisers]] §4 | today convergence is only observed at run time |
| V13 | Switching factors: Propositions 1, 3 and 4 and Lemma 2 (linear-Gaussian graphs stay Gaussian; the local free energy; composition gives exactly the finite mixtures) | proposed | — | medium | [[Switching Constraint Factors]] §1, §4, §5 | the expressiveness claims of path C; degenerate Gaussians need care |
| V17 | Exact inversions make local gradients exact, for finite discrete games: the case [[RQ-003 When Local Gradients Are Exact]] expects "to be proved" (envelope theorem and Fisher's identity), on `Game` of `lean/Lenticulum/StatisticalGame.lean` | proposed | — | medium | [[RQ-003 When Local Gradients Are Exact]] | the one part of a research question whose proof is already sketched; it decides when `DiagonalCoupling` can stay the default |

## The link to the code

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| V15 | An executable reference in Lean: sum-product on discrete trees over $\mathbb Q$, proved to give the marginals and $Z$, run on random trees to write cases that Mycelium's suite reads and compares with | proposed | — | low | [[Formal Verification in Lean]], "What a proof here does and does not give" | the nearest thing to verifying the Julia code: an oracle that is itself proved. The suites already compare with enumeration, so its gain is to be weighed first. V10 (done) takes the exact marginals as given: that the messages compute them is part of this row |
