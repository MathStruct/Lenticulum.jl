#theorem #algorithm

> The free energy of a factor graph: local free energies of the factors plus a counting
> correction at the variables. On a tree, at exact beliefs, it is $-\log p$ of the data. On a
> loopy graph it is the Bethe approximation, whose stationary points are the fixed points of
> belief propagation.

> Sources: Yedidia, Freeman & Weiss, *Constructing Free-Energy Approximations and Generalized Belief Propagation Algorithms*, IEEE Trans. Inf. Theory 51(7), 2005 (the Bethe free energy and its stationary points); Riegler, Kirkelund, Manchon, Badiu & Fleury, IEEE Trans. Inf. Theory 59(1), 2013, eq. (17) (the merged free energy with mean-field nodes); code: `lib/Mycelium.jl/src/free_energy.jl`, tests: `test/runtests.jl` ("the chain is exact at every length"), `lib/Lenticulum.jl/test/gaussian_oracle.jl`, `lib/Lenticulum.jl/test/lp020.jl`
>
> Bibliography: [[Bibliography#^yedidia2005bethe|Yedidia et al. 2005]] · [[Bibliography#^riegler2013merging|Riegler et al. 2013]]
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## The formula

Each factor $f$ has a belief $b_f \propto f\,\prod_{i \in f}\mu_{i\to f}$ over its own variables and
a local free energy

$$
F_f \;=\; \mathbb E_{b_f}[-\log f] \;-\; H(b_f).
$$

Each variable $v$ has a marginal $b_v$ and the term $F_v = -H(b_v)$. With counting numbers
$\kappa_f = 1$ and $\kappa_v = 1 - d_v$, where $d_v$ counts the factors at $v$,

$$
F_{\text{Bethe}} \;=\; \sum_f F_f \;+\; \sum_v (1 - d_v)\,F_v
\;=\; \sum_f \mathbb E_{b_f}[-\log f] \;-\; \Bigl(\sum_f H(b_f) - \sum_v (d_v - 1)\,H(b_v)\Bigr).
$$

Energies add. Entropies add with a correction: a variable of degree $d_v$ appears in $d_v$
factor beliefs, so its entropy is counted $d_v$ times and $d_v - 1$ copies are removed.

The factor belief is built from the messages *into* the factor, not from the variables'
marginals. Using the marginals would multiply the factor's own outgoing message in again
(`messages_into`, `free_energy.md` §7).

## Why it is exact on a tree

On a tree with exact beliefs the joint factorises as

$$
p(x) \;=\; \frac{\prod_f b_f(x_f)}{\prod_v b_v(x_v)^{d_v - 1}},
$$

the junction-tree factorisation (for every variable in at least one factor, and where no $b_v(x_v)$ is 0;
with the exponent $1 - d_v$ on the variables it holds in general). Substituting it into $\mathbb E_p[-\log \prod_f f] - H(p)$ gives
the formula above, and that quantity is $-\log Z$. AutoBayes' chain rule (Theorem 23), folded
along any elimination order of the tree, telescopes to the same sum: the chain rule and the
Bethe form are one computation written in two orders. `chain_free_energy` is the first,
`bethe_free_energy` the second; the second has no order in it and is the one to report.

For finite discrete variables both steps are proved in Lean, for any factor graph without cycles, connected
or not, and with potentials that may be 0 (`junction_tree` and `betheFreeEnergy_eq_neg_log` in
`lean/Lenticulum/BetheTree.lean`; [[Formal Verification in Lean]]). The beliefs there are the exact marginals
by definition.

**The messages compute them.** For finite discrete variables, potentials $> 0$ and a graph without cycles,
also in Lean (`lean/Lenticulum/BetheTreeFixed.lean`):

- the beliefs of every fixed point with positive messages are the exact marginals
  (`beliefs_eq_marginals`), so its Bethe free energy is $-\log Z$;
- flooding from any positive messages is at a fixed point after at most $2|E|$ sweeps
  (`floodSweep_eq_marginals`). The bound is crude: the longest chain of messages that depend on each other is
  enough.

The first part compares two stationary points of $F_{\text{Bethe}}$. With $J_f$ and $J_v$ the symmetric
divergences of their beliefs, $\sum_f J_f + \sum_v (1 - d_v) J_v = 0$; a marginal is closer than its table,
$J_v \le J_f$, and on a graph without cycles the sum is then at least each single $J$
(`le_countingSum`). So all are 0. On a loopy graph the last step fails, and there can be several fixed points.

The total counting number is the Euler characteristic of the graph,

$$
\sum_f 1 + \sum_v (1 - d_v) \;=\; |F| + |V| - |E| ,
$$

which is 1 for a connected tree and $1 - L$ with $L$ independent loops. It counts loops; it
does not measure the error of the approximation, which depends on the potentials
([[Finding a Factor Graph]] measures it for Gaussian couplings). The suite asserts
`total_counting_number(g) == euler_characteristic(g)` for graphs of belief-propagation nodes.

## What "exact" requires

Exactness on a tree holds when **every message is in a family its receiver takes exactly**.

| situation | exact? |
|---|---|
| Gaussian, Dirac and categorical messages between the Gaussian, constraint and table factors | yes (`lib/Lenticulum.jl/test/gaussian_oracle.jl`: random trees against the dense joint, means, covariances, free energy and gradient) |
| a rank-deficient (flat) Gaussian message, e.g. from a partial observation | yes since 2026-11-10; before, `GaussianFactor` threw or returned wrong marginals ([[LP-024 Findings of the review of 2026-11-09]]) |
| a mixture message from a switching factor into a Gaussian or constraint factor | **no**: the receiver collapses the mixture to its moments. The fixed point is then one of assumed-density filtering and is not a stationary point of this free energy |
| the same graph with the switch and the variables its mixture reaches in one cluster node | yes ([[cluster]]; `lib/Lenticulum.jl/test/cluster.jl` against enumeration) |
| `NonlinearFactor` | no: its messages and its free energy are those of a local linear model ([[nonlinear]]) |
| `MixtureReduction` nodes | no free energy is defined; refused |

`propagate!` checks this table at run time (P13): after the one sweep of a tree schedule it sets
`report.exact` only when every node that sends a message declares exact messages, none is a
`MixtureReduction` node, and no factor received a mixture on one edge while sending on another;
otherwise its `reason` names each of these (`lib/Mycelium.jl/src/passing.md`, "Exactness checked
at run time"; tests `lib/Lenticulum.jl/test/exact_report.jl`). It is cautious in one case: a
`MixtureReduction` budget that no message exceeds is exact, and is reported as not exact.

## On a loopy graph

The same formula is the Bethe approximation. Fixed points of loopy belief propagation are its
stationary points (Yedidia, Freeman & Weiss), not necessarily minima, and belief propagation
need not converge ([[Loopy Message Passing]], [[Composing Optimisers]]). For Gaussian graphs
the means at a fixed point are exact and the variances are not (Weiss & Freeman 2001;
`test/runtests.jl`, "acausal and loopy").

For finite discrete variables this is proved in Lean, for any factor graph with potentials $> 0$
(`isStationary_iff_exists_isFixedPoint` in `lean/Lenticulum/BetheStationary.lean`). Call beliefs
*locally consistent* when each sums to 1 and $\sum_{x_f \setminus x_v} b_f(x_f) = b_v(x_v)$ for every
variable $v$ of every factor $f$. They need not be the marginals of any joint law.

- Positive, locally consistent beliefs are a stationary point of $F_{\text{Bethe}}$ among the locally
  consistent ones if and only if they are the beliefs of a fixed point of belief propagation with positive
  messages.
- The beliefs determine that fixed point up to a constant factor on each message (`IsFixedPoint.unique`).

The logarithms of the messages $\mu_{v \to f}$ are the Lagrange multipliers of the consistency equations.
"Stationary" is meant within those equations: the derivative in other directions need not vanish.

**Such a fixed point always exists** (`exists_isFixedPoint` in `lean/Lenticulum/BetheExistence.lean`, same
setting). $F_{\text{Bethe}}$ has a global minimum among the locally consistent beliefs, which form a compact
set, and every global minimum has positive beliefs (`pos_of_isMinOn`), so it is a fixed point. The reason
for the positivity: if $b_v(t) = 0$, move a fraction $r$ of the mass of $v$ to the value $t$ in all factors of
$v$. That changes the free energy by $r \log r$ in each of the $d_v$ factors and by $(1 - d_v)\, r \log r$ at
the variable, up to terms of order $r$; the sum is $r \log r < 0$. Whether a sweep reaches a fixed point, and
which one, is a different question: there can be several, and not all are minima.

**Potentials with zeros** (tables that forbid a combination). The equivalence holds for factor beliefs that
are positive exactly where the potential is and variable beliefs that are positive everywhere, if no potential is 0
throughout (`isStationary_iff_exists_isFixedPoint_of_nonneg`). A value that is forbidden outright is not covered: the potential
$(1, 0)$ on one variable has the stationary belief $(1, 0)$, but no fixed point with positive messages. Then the
messages need not be unique: two factors that both force $x = y$ determine only the product of their
messages.

**With zeros there may be no positive fixed point** (`lean/Lenticulum/BetheNoFixed.lean`). Take two binary variables and two factors that both force $x = y$; one has the
values $1, 2$ at $x = y = 0, 1$, the other $1, 1$. The uniform law on $x = y$ is locally consistent and positive wherever the potentials are. But around the loop the
odds of every message are doubled, so no positive messages reproduce themselves: the sweep pushes the belief to $x = y = 1$ for ever. (All messages equal to $(0, 1)$, the limit, do reproduce themselves, but forbid the value 0.) By the equivalence above
there is no stationary point with this support either. So existence is a theorem for positive potentials only. Gaussian variables are not covered.

## The gradient

At a fixed point the beliefs are stationary, so the derivative of $F_{\text{Bethe}}$ in the
parameters is the sum of the factors' partial derivatives at fixed beliefs (the envelope
theorem):

$$
\frac{dF_{\text{Bethe}}}{d\theta} \;=\; \sum_f \partial_\theta F_f(b_f, \theta).
$$

`free_energy_gradient` computes this (`factor_belief`, `belief_free_energy`;
[[LP-020 The fixed-message parameter gradient is not the free-energy gradient]]). The step needs beliefs
that depend differentiably on $\theta$ and stay locally consistent. For finite discrete variables it is then
proved in Lean (`hasDerivAt_betheFreeEnergy_of_isStationary` in `lean/Lenticulum/BetheStationary.lean`), on
loopy graphs too, where it is the gradient of $F_{\text{Bethe}}$ and not of $-\log Z$. With positive
potentials, strictly differentiable at $\theta_0$, and a fixed point there at which the second derivative of
$F_{\text{Bethe}}$ along the locally consistent directions is nondegenerate, there is a family of fixed points for the
$\theta$ near $\theta_0$ that passes through it and is differentiable **at** $\theta_0$ (`exists_stationary_family`,
`exists_hasDerivAt_betheFreeEnergy` in `lean/Lenticulum/BetheImplicit.lean`). Where it is degenerate, fixed
points can merge or vanish, and the gradient need not exist. If the potentials are $C^k$ in any number of parameters, $k\ge1$, so is
the family, it is the only one near the fixed point, and the gradient holds at all nearby parameters, also with mean-field nodes
(`exists_hybrid_family`, `contDiffAt_of_continuousAt` in `lean/Lenticulum/HybridImplicit.lean`; [[L-SPEC-005 The Hybrid Free Energy]]).

**The sweep shows when this happens** (`not_betheNondegenerate_iff` in `lean/Lenticulum/BetheSpectrum.lean`, same
setting). At a fixed point the second derivative is degenerate exactly when the linearised flooding sweep has the eigenvalue 1, with
messages counted up to a constant factor, as normalised sweeps do. So a fixed point at which sweeps converge
at a linear rate ([[Loopy Message Passing]], "Local convergence") is nondegenerate and has the gradient above, and an
eigenvalue of `bench/bp_spectrum.jl` close to 1 is a warning for the gradient as well as for the rate. An
eigenvalue below $-1$ makes sweeps diverge and by itself says nothing about the gradient: 1 can be an eigenvalue at the same fixed point,
so that still has to be checked. Damping does not move the
eigenvalue 1. The linearised sweep takes conditional means: with the messages in logarithms,

$$
\delta\mu_{f \to v}(t) = \sum_{w \in f,\, w \ne v} \mathbb E_{b_f}\bigl[\delta\mu_{w \to f}(x_w) \mid x_v = t\bigr], \qquad
\delta\mu_{v \to f}(t) = \sum_{g \ni v,\, g \ne f} \delta\mu_{g \to v}(t) .
$$

The Lean theorem speaks of this operator at any positive, locally consistent beliefs. It is the linearised sweep only at messages that give
these beliefs. Example: all potentials 1 on the six pairs of four binary variables, uniform variable beliefs, and pair tables with $\tfrac38$ on the diagonal and
$\tfrac18$ off it. The operator has the eigenvalue 1, but with these potentials no messages give these beliefs, and the sweep itself is constant up to factors.

Example: four binary variables, all six pairs coupled by $e^{J x_u x_v}$, no field. At the fixed point with uniform beliefs of the single variables both
happen at $\tanh J = \tfrac12$ (checked numerically).

On a tree
where the table above says "yes" it is the gradient of $-\log p$. Where the table says "no"
the beliefs are not stationary points of the reported free energy and the envelope argument
does not apply; `fit_em` then need not descend.

## Other node rules

- **Mean-field nodes** contribute an average energy $\mathbb E_{\prod_i q_i}[-\log f]$ and no
  entropy, and the variable counting numbers count belief-propagation neighbours only:
  $\kappa_v = 1 - |N_{\mathrm{BP}}(v)|$ (Riegler et al., eq. 17;
  [[L-SPEC-005 The Hybrid Free Energy]]). The total is then no longer the Euler characteristic.
- **Expectation-propagation nodes** are counted like belief-propagation nodes
  ([[L-SPEC-008 Expectation Propagation and Mixture Reduction]]).
- **`RelayFactor`** (an equality between two variables) has zero energy and the entropy of the
  pooled belief, $F = -H(q)$: without it the relayed variable's extra degree is uncounted
  ([[LP-019 Defects found in the review of the core packages]]).

## Entropy conventions

`variable_entropy` is the differential entropy relative to Lebesgue measure for a Gaussian,
the Shannon entropy for a categorical, and 0 for a `DiracBelief`
([[LP-006 Gaussian entropies are relative to Lebesgue measure]]). The value 0 for a point is
the convention for a clamped variable: the factor beliefs then range over the other variables
only, and the sum is $-\log p$ of the clamped values (checked in `lib/Lenticulum.jl/test/gaussian_oracle.jl`).

The same convention extends to beliefs that a relation fixes in some directions only
(`ExtendedGaussian`s with hard directions, from a `HardConstraintFactor`): each entropy is taken
relative to Lebesgue measure on the belief's own support (`support_entropy`), and a point gets 0
as before. The relation's own term is the finite limit of the noisy relation's,
$\tfrac12\log\det\tilde G\tilde G^\top - H_R(b_f)$. With these the sum is $-\log Z$ on trees
(`lib/Lenticulum.jl/test/hard_free_energy.jl`; [[hard_constraint]] "Free energy").

Two consequences:

- Free energies are comparable across graphs only when the same variables are clamped. A
  variable clamped in one graph and given a narrow Gaussian in another differs by an amount
  that grows without bound as the Gaussian narrows. Structure searches that compare free
  energies of graphs with data must keep the data clamped in every candidate. The score of [[Finding a Factor Graph]] and
  [[RQ-004 Is the Bethe Criterion Consistent for Structure Learning]] is built differently: the free energy of the graph with *nothing*
  clamped, in every candidate, is its log normaliser, and the energy of the data is added.
- Factors that pass points on unclamped variables (`message = :point` of the diffusion factor)
  run at zero temperature inside a formula written for temperature one: the entropy term
  vanishes and what remains is the energy of [[Energy-Based Factor Graphs]] §3.2.

## The grading

`factor_free_energies` returns the per-factor terms keyed by factor name, and each factor's
own scalarisation is applied to its own term ([[Scalar and Multivariate Energy]]). The
Gaussian family grades each term as `(fit, complexity, negentropy)`.

Related: [[Loopy Message Passing]], [[free_energy]], [[Energy-Based Factor Graphs]],
[[Finding a Factor Graph]], [[The Linear Gaussian Chain]]
