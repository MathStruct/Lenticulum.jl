#design

> **Status: draft (2026-11-02, Claude), implemented as described.** Related: [[Extending Mycelium]] §1, [[L-ADR-0009 Factor nodes carry a message rule]], [[LP-020 The fixed-message parameter gradient is not the free-energy gradient]], [[Bethe Free Energy]]. Code: `lib/Mycelium.jl/src/free_energy.jl` (`counting_number`, `bp_degree`, `marginals_into`, `factor_free_energies`, `free_energy_gradient`), `passing.jl` (`mean_field_energy`), `lib/Lenticulum.jl/src/constraint.jl` and `lib/Lenticulum.jl/src/switching.jl` (the methods).

> Sources: Riegler, Kirkelund, Manchon, Badiu & Fleury, *Merging Belief Propagation and the Mean Field Approximation: A Free Energy Approach*, IEEE Trans. Inf. Theory 59(1), 2013 (arXiv:1112.0467v3): §III, the regions and counting numbers (16), the free energy (17), Theorem 2 (stationary points are the fixed points of the message passing (21)–(22)). code: `lib/Mycelium.jl/src/free_energy.jl`, `lib/Mycelium.jl/src/passing.jl`, `lib/Lenticulum.jl/src/constraint.jl`, `lib/Lenticulum.jl/src/switching.jl`; tests: `lib/Lenticulum.jl/test/mean_field_free_energy.jl`, `lib/Mycelium.jl/test/message_rules.jl`
>
> Bibliography: [[Bibliography#^riegler2013merging|Riegler et al. 2013]]
>
> Theory (CT-ML wiki): [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## Scope

The free energy of a graph whose factor nodes use belief propagation or mean field, and its
parameter gradient. It replaces the refusal of [[L-ADR-0009 Factor nodes carry a message rule]] for
`MeanField()` nodes. Other rules (expectation propagation, reduction; [[Extending Mycelium]] §4)
are not covered and are still refused.

## The contract

**§1. The free energy.** With $A_{BP}$ and $A_{MF}$ the nodes on each rule, and $N_{BP}(i)$ the
belief-propagation neighbours of variable $i$, the graph free energy is eq. (17) of Riegler et al.:

$$
F_{BP,MF} = \sum_{a \in A_{BP}} \sum_{x_a} b_a \ln\frac{b_a}{f_a}
 - \sum_{a \in A_{MF}} \mathbb E_{\prod_{i \in N(a)} b_i}[\ln f_a]
 - \sum_i \bigl(|N_{BP}(i)| - 1\bigr) \sum_{x_i} b_i \ln b_i .
$$

- A belief-propagation node contributes `local_free_energy` at its incoming (cavity) messages, as
  before.
- A mean-field node contributes `mean_field_energy(factor, marginals, ps, st)`, the average energy
  under the product of its variables' **marginals** (`marginals_into`), with no entropy: its
  `negentropy` component is zero.
- `counting_number(g, v) = 1 - bp_degree(g, v)`. With every node on belief propagation this is
  the Bethe counting number, and nothing changes.

**§2. The hook.** `Mycelium.mean_field_energy` has no generic method; a factor with a
`mean_field_message` should add one, graded like its `local_free_energy`. Lenticulum provides it
for `LinearConstraintFactor` and `SwitchingConstraintFactor`: the factor free energy at the product
of the marginals as a frozen belief (means stacked, covariances block diagonal, entropy dropped). A
Gaussian-mixture marginal enters by its moments, which is exact because both energies are quadratic
in each continuous channel. A marginal that is not a point or a proper distribution is refused.

**§3. The gradient.** `free_energy_gradient` (and so `parameter_step`) differentiates each
belief-propagation node's `belief_free_energy` at its frozen belief (LP-020) and each mean-field
node's `mean_field_energy` at the fixed marginals. By Theorem 2 a fixed point of the hybrid
message passing is a stationary point of §1, so this is the derivative of the converged free
energy (the envelope theorem) wherever the converged beliefs depend differentiably on the parameters
(for discrete variables they do near a nondegenerate fixed point, if they are continuous there, see "What is proved").
Where the iteration switches between two fixed points it is the derivative along the current one: for a
switch $k=\pm1$ with the logit $hk$ and $x\mid k\sim\mathcal N(\sqrt2k,1)$ on mean field, the lower of the two solutions has slopes $\pm0.9575$ at $h=0$.

**§4. What still refuses.** Non-diagonal couplings and `adjoint = :implicit` (they differentiate
through inference, written for belief propagation), and the sample buffer's residual moments
(read from cavity messages), throw for a graph with a mean-field node. Any rule other than the two
throws everywhere.

## Checked by

`lib/Lenticulum.jl/test/mean_field_free_energy.jl`:

- counting numbers count belief-propagation neighbours only;
- naive mean field over $(u, v)$ with $y = u + v + c + \varepsilon$: the converged free energy equals
  the closed form at the hand-iterated fixed point to $10^{-10}$; it exceeds $-\log p(y)$ (by 0.31
  here), while the same graph on belief propagation is exact; each coordinate update decreases it;
  the mean-field node's negentropy is zero;
- the gradient at the fixed point matches central differences of the converged free energy to
  $10^{-6}$, with reference differences, ForwardDiff and Zygote;
- both average energies against Monte Carlo ($2 \cdot 10^5$ samples, within 5 standard errors),
  including a categorical outcome for the switching factor;
- a mean-field node at two variables of one belief-propagation cluster: the free energy is *below* $-\log Z$, by 0.179;
- a mean-field sum of two overlapping switches (each switch on belief propagation): the free
  energy is above the exact $-\log p(x)$ by 0.0233, against a KL of 0.0215 from the converged
  factorised posterior over the outcomes to the exact one (the rest is the switches' width
  $\eta = 10^{-3}$); the gradient matches central differences to $10^{-5}$ with all three backends;
  `adjoint = :implicit` refuses.

The all-belief-propagation case is checked by every existing free-energy test, unchanged.

## What is proved

In Lean (`lean/Lenticulum/MeanFieldNodes.lean`, [[Formal Verification in Lean]]), for finitely many blocks $j$ with values in any measurable spaces, reference measures $\nu_j$, a joint
potential $f$ with $0<Z=\int f\,d\nu<\infty$ and a belief $q=\prod_jq_j$, where a block is one variable or all variables of one belief-propagation cluster:

- **A bound.** $F(q)=\sum_j\int\log\frac{dq_j}{d\nu_j}\,dq_j-\mathbb E_q\log f=\operatorname{KL}(q\,\|\,f/Z)-\log Z\ge-\log Z$, with equality only for $q=f/Z$ (`meanFieldEnergy_eq`,
  `neg_log_le_meanFieldEnergy`).
- **The update.** With the other blocks fixed, $q_j^*\propto\exp\mathbb E_{q_{-j}}[\log f\mid x_j]$ has the least free energy, and no other law has it (`meanFieldEnergy_update_le`). So an update never
  raises $F$. It is a product of one message for each factor (`coordField_sum`). For a cluster these are its own potentials times the messages of the mean-field nodes, and belief propagation on
  the tree computes the marginals of that law.
- **Linear-Gaussian factors.** The message is the density at the means of the other inputs, times a constant (`coordField_linear`), as in [[Switching Constraint Factors]] §6.

The hypotheses in Lean: σ-finite reference measures, a strictly positive potential, and laws $q_j$ with densities; the entropies and averages have to be finite, for the update also under the *updated* belief. That does not
follow from finiteness at the current one: for one block on $n\ge1$ with $\nu(n)=e^{-n}$ and $\log f(n)=n-2\log n$, the best law has mass proportional to $n^{-2}$ and infinite averages. For **finite discrete variables**, positive potentials and positive, locally consistent beliefs, eq. (17) itself is covered
(`lean/Lenticulum/HybridFreeEnergy.lean`, `HybridStationary.lean`):

- **Marginals.** If the belief-propagation nodes form a forest, the beliefs are the marginals of one law, $\prod_ab_a\prod_ib_i^{1-|N_{BP}(i)|}$ (`marginals_junctionLaw`).
- **The bound for eq. (17).** If in addition no mean-field node has two variables in the same tree, $F_{BP,MF}$ is $\operatorname{KL}(q\,\|\,f/Z)-\log Z$ for that law $q$, so at least $-\log Z$
  (`hybridFreeEnergy_eq`, `neg_log_le_hybridFreeEnergy`). With two variables in the same tree the average in eq. (17) is not the one under $q$, and **the bound can fail**:
  for two binary variables with the belief-propagation factor $(9,1,1,9)$ and the mean-field factor $(1,9,9,1)$ the uniform messages are a fixed point with $F_{BP,MF}=-4.094<-\log Z=-3.584$.
- **Theorem 2**, on any graph, with or without cycles: the positive stationary points of eq. (17) are the fixed points of the hybrid message passing (`isHybridStationary_iff_exists_isFixedPoint`).
  A mean-field node sends $\exp\mathbb E[\log f_a\mid x_i]$, and belief propagation treats the product of these messages as one more factor on $x_i$. This is what §3 relies on.
- **The gradient of §3**, for positive potentials that are $C^k$ in the parameters, $k\ge1$ (`lean/Lenticulum/HybridImplicit.lean`). Let the second derivative of $F_{BP,MF}$ along the locally consistent directions
  have no kernel at a positive stationary point. Then the point continues to a $C^k$ family of stationary points, the only ones near it (`exists_hybrid_family`). So converged beliefs that are continuous in the parameters
  there are $C^k$, and at all nearby parameters the derivative of their free energy is that of the potentials at fixed beliefs (`contDiffAt_of_continuousAt`).
- **The condition can fail.** For two binary variables $\pm1$ joined by one mean-field node $Jx_1x_2$ the free energy in the means is $-Jm_1m_2-H(m_1)-H(m_2)$. At $m=0$ its second derivative has the diagonal 1 and the entry $-J$ beside it, so it
  is degenerate at $J=1$. There the solution $m=0$ splits into three: at $J=1.05$ the other two are $m\approx\pm0.371$, and the iteration ends at one of them from equal means that are not zero; from $m=0$ it stays there. (By hand and on a computer, not in Lean.)

## Open

- A mean-field node whose neighbours have **improper** marginals: refused, not integrated.
- Mixture marginals at a variable with two or more belief-propagation neighbours still have no
  entropy in closed form ([[Extending Mycelium]], the cluster nodes of §5).
- Monotone descent along a schedule is checked for naive mean field only; for the hybrid it holds
  for coordinate updates of the mean-field marginals, not for every belief-propagation message.
