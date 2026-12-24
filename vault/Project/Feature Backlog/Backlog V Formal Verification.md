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
| V8 | The density theorem itself, `PinkusDensity` in `lean/Lenticulum/UniversalApproximation.lean`, which would make the proved Theorem 4 (V7, done) unconditional. Check first whether Mathlib or another library has it by then | proposed | — | low | Pinkus 1999, Theorem 4.1 | a large piece of general approximation theory, useful beyond this repository |
| V21 | What V20 left of §5: chains and products of learners (item 4, "the errors add"), the derivative of the answer in the query (item 1), and the rate $\mu \sim \kappa$ near the circle's branch points (item 3) | proposed | — | low | [[Universal Approximation for Implicit Diffusion Learners]] §5 | item 4 is what `examples/chain.jl` relies on |

## Games and factor graphs

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| V34 | What V18 left open: regrouping is preserved by composition on either side (whiskering), the coherence laws of a bicategory (pentagon, triangle), the interchange law for games (V18 has it for the lenses), and the mutual information as the measure of the lax tensor (AutoBayes, the remark after the parallel composition of games) | proposed | — | low | [[Scalar and Multivariate Energy]] §4 | V18 has the unit and associativity laws, but not yet a bicategory |
| V23 | What V19 left open: several nodes, where $\Phi$ is a weighted average of negative log-densities and $e^{-\Phi}$ has to be normalised (and shown integrable) before the loss bounds an evidence; hard inputs, as an observation with an atom or a conditional law; and the stationarity of the Gaussian loss in $(m, A)$, to be compared with the Laplace covariance $J_{FF}^{-1}$ of `laplace_belief`. | proposed | — | low | [[The Implicit Diffusion Factor as a Statistical Game]] §6 item 1; [[Formal Verification in Lean]] | the code uses several nodes and hard inputs |
| V33 | What V32 left open: existence of a fixed point when potentials have zeros, finite discrete case (the relation between nondegeneracy and the eigenvalues of the sweep is done) | proposed | — | low | [[Bethe Free Energy]], "On a loopy graph" | tables with zeros can have no fixed point with positive messages |
| V22 | **Composition lemmas in Lean.** For finite real blocks prove the stacked quadratic kernel is the intersection of the pulled-back kernels. Then derive weighted maximum-norm contraction from a positive gain witness and the residual bound on a complete invariant domain. Check the three-variable anchor example and nilpotent pair. Record hypotheses and axiom checks in [[Formal Verification in Lean]]. | proposed | — | medium | [[RQ-010 Composing Solver Guarantees\|RQ-010]] | verifies the rules behind I39 and I41 |

## The theory of PR 55

Proposed on 2026-12-24 after reading the notes that came with PR 55 (Daniel: "Do that!"). Not a row yet: the Morse–Bott lemma ([[Morse-Bott Critical Manifolds]]), which none of these
needs, and the proposed answers in [[RQ-002 Shift Deconvolution with Three or More Noise Draws|RQ-002]] and [[RQ-004 Is the Bethe Criterion Consistent for Structure Learning|RQ-004]], whose arguments are to be read closely first.

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| V35 | One sublevel set for several polarities: the inclusions and the fibre bound $2\epsilon + \omega_P(2\epsilon)$, under the density hypothesis; fibres vary continuously exactly when the projection is open; convergence of an intersection of outer approximations, and the counterexamples | proposed | — | medium | [[Uniform Approximation of Compact Relations]] §2–§4 | the note's main theorem, and the claim about composition that a graph of learned relations relies on |
| V37 | Switching quadratics are dense in $C(K)$ with a hard minimum, and with a soft one at any fixed temperature; a fixed bound on the curvature excludes steeper targets; convex overlays stay convex | proposed | — | medium | [[Universal Approximation by Switching Quadratics]] §2–§4 | the expressiveness claim of path C; the second proof uses convolution with a Gaussian, the first is elementary |
| V38 | The gradient of an invariant readout, $\nabla_\theta L - B^\top H^\dagger \nabla_h L$: first the bordered system and its error bound, then the $C^1$ continuation of the orbit | proposed | — | medium | [[Implicit Differentiation Modulo Latent Symmetries]] §1–§2 | extends V14 and V24 to a singular Hessian; the continuation needs a chart of the group action, or the assumption that infinitesimal generators span the kernel |
| V39 | Sets of orbits by an invariant approximant, and persistence of a minimum orbit under a $C^2$-small invariant change | proposed | V38 | low | [[Universal Approximation Modulo Latent Symmetries]] §2–§4 | $C^2$ density of polynomials would be a hypothesis first |
| V40 | Block clocks: the forward kernels compose and commute, the product of diffused experts is not the diffused product, and the gap between two orders of overlapping generators | proposed | — | low | [[Local Clocks for Diffusion Factors]] §2–§4 | short; keeps claims about schedules honest |
| V41 | Small results: equality for every two-point law forces an affine scalarisation; the projected step of a strongly monotone Lipschitz field contracts; the conditional total variation bound $2\delta/m$ | proposed | — | low | [[RQ-015 Scalarisation Under Composition]]; [[Objectives and Owners in Statistical Games]] §4; [[Uniform Approximation of Compact Relations]] §5 | three independent facts that the notes use |

## The link to the code

| id | feature | status | needs | priority | source | why |
|---|---|---|---|---|---|---|
| V15 | An executable reference in Lean: sum-product on discrete trees over $\mathbb Q$, proved to give the marginals and $Z$, run on random trees to write cases that Mycelium's suite reads and compares with | proposed | — | low | [[Formal Verification in Lean]], "What a proof here does and does not give" | the nearest thing to verifying the Julia code: an oracle that is itself proved. The suites already compare with enumeration, so its gain is to be weighed first. The mathematics is done: on a graph without cycles belief propagation gives the marginals (`lean/Lenticulum/BetheTreeFixed.lean`, for real potentials $> 0$). Left: the program over $\mathbb Q$, its equality with that statement, and the reader in Mycelium's suite |
