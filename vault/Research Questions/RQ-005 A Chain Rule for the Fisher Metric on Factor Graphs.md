#open-problem

> **Status: open (2026-10-24).** Area: information geometry, message passing · Prerequisites: Fisher metric, belief propagation · Related: [[Scalar and Multivariate Energy]] §6, [[LP-002 The Jacobian side is not implemented]], the CT-ML wiki's [Information Geometry of Probabilistic Programs](https://mathstruct.org/CategoryTheory-ML-Wiki/Information-Geometry-of-Probabilistic-Programs) and [Natural Gradient](https://mathstruct.org/CategoryTheory-ML-Wiki/Natural-Gradient).
>
> Sources: Karwowski, Nielsen & Staton, *Compositional Information Geometry of Probabilistic Programs*, arXiv:2610.17886, 2026 (Proposition 8, Theorem 2, Example 1); Martens, *New Insights and Perspectives on the Natural Gradient Method*, JMLR 21, 2020 (§9.2); Welling & Teh, *Linear Response Algorithms for Approximate Inference in Graphical Models*, Neural Computation 16, 2004; the question is original to this vault.
>
> Bibliography: [[Bibliography#^karwowski2026compositional|Karwowski et al. 2026]] · [[Bibliography#^martens2020natural|Martens 2020]] · [[Bibliography#^welling2004linear|Welling & Teh 2004]]

## Question

For probabilistic programs, Karwowski, Nielsen & Staton prove a chain rule for the Fisher
metric of a composite: $g^{G\circ F} = g^F + F^\sharp g^G$, the local metric plus the downstream metric
pulled back (arXiv:2610.17886, Proposition 8(7)). **Is there a local formula of this kind for the
Fisher metric in the parameters of a factor graph with loops, computed from the messages, and does
natural-gradient descent with it converge to the same points as with the exact metric?**

## Setting

A factor graph with parameterized factors $\psi_a(z_a; \theta_a)$, data clamped on some variables,
and the model evidence $p(\text{data} \mid \theta)$. The exact Fisher metric is
$I(\theta) = \mathbb E[\nabla_\theta \log p \,\nabla_\theta \log p^\top]$. A *local* metric is one assembled
from per-factor quantities evaluated at the current messages, e.g. per-factor Gauss–Newton blocks
$J_a^\top Q_a^{-1} J_a$ plus coupling blocks.

## What is known

- For first-order probabilistic programs, composed sequentially and in parallel, the chain rule
  above holds exactly for the presentation-level metric of Karwowski et al., which is lax monoidal
  and depends on how the model is presented (their Theorem 2 and Example 1). Whether it carries over
  to an undirected factor graph, even a tree, is part of the question.
- For a single Gaussian factor with mean $f(\theta)$ the Fisher metric is the Gauss–Newton matrix
  $J^\top Q^{-1} J$ (Martens, §9.2); Lenticulum keeps $J$ available for this (`energy_jacobian`, by
  finite differences for now).
- **The smallest loop** (2026-12-25, not reviewed). Take finite variables that are all observed, and factors $e^{\theta_a\varphi_a(x)}$. The Fisher metric is then the covariance of the $\varphi_a$. For three spins
  with a coupling $J_a$ on each pair, $\varphi_a=\pm1$ the product of the two spins, and $t_a=\tanh J_a$,

  $$
  g_{12}=\frac{t_3(1-t_1^2)(1-t_2^2)}{(1+t_1t_2t_3)^2},\qquad
  g_{11}=\frac{(1-t_1^2)(1-t_2^2t_3^2)}{(1+t_1t_2t_3)^2}.
  $$

  Without the third coupling the metric is diagonal with the entries $1-t_a^2$, the variance of $\varphi_a$ under the edge belief $\propto 1+t_a\varphi_a$ that uniform messages give. That is a local formula, and it is
  exact on the chain. The loop adds an entry between two couplings, and the entry vanishes only for $t_3=0$.
- **The beliefs of two factors do not determine their entry, on a tree already.** On a chain of three spins without fields, the entry between the parameters of a field at the first and at the last spin is
  $t_1t_2$, while both end spins are uniform for all couplings. So the metric is no sum of blocks per factor, and an exact formula needs what lies between the two factors. A formula that passes messages along the
  path is not excluded.
- **The points of convergence.** A step $\theta-\eta M(\theta)g(\theta)$ with $\eta\ne0$ and an injective $M(\theta)$ has the same fixed points as the gradient step. So an inexact metric changes the path and the
  stability, not the fixed points; an inexact gradient, as from loopy propagation, can change them.

  In Lean (`lean/Lenticulum/FisherLoop.lean`): `fisher_eq_cov`, `triangle_offdiag`, `triangle_diag`, `triangle_diagonal_iff`, `chain_metric`, `chain_fields`, `chain_marginals`, `preconditioned_fixed_iff`. The two
  entries agree with enumeration for 2000 random couplings, to $2\cdot10^{-15}$. Longer loops and hidden variables follow; Gaussian graphs are not covered.

**Trees and longer loops** (2026-12-25, not reviewed). Spins, all observed, one coupling $J_a$ on each edge, no fields, $t_a=\tanh J_a$.

- **On every tree the local metric is exact**: diagonal, with the entries $1-t_a^2$ (`forest_metric`; several trees side by side are allowed).
- **On a loop of $m$ spins**, with $P=\prod_c t_c$ over all its couplings,

  $$
  g_{ab}=\frac{\prod_{c\ne a,b}t_c\,(1-t_a^2)(1-t_b^2)}{(1+P)^2}\quad(a\ne b),\qquad
  g_{aa}=\frac{(1-t_a^2)\left(1-\prod_{c\ne a}t_c^2\right)}{(1+P)^2}
  $$

  (`loop_offdiag`, `loop_diag`). If no coupling is zero, this is a diagonal matrix plus a multiple of $u_au_b$ with $u_a=(1-t_a^2)/t_a$, and the other couplings enter only through $P$ (`loop_split`). So each entry follows from
  the couplings at $a$ and $b$ and from one number that is passed around the loop.
- **The error of the local metric falls exponentially with the length.** If $|t_a|\le\rho<1$, the entries that it leaves out are at most $\rho^{m-2}/(1-\rho^m)^2$ (`loop_error_offdiag`), and its diagonal entries have a relative error of at most
  $4\rho^{m-1}/(1-\rho^m)^2$ (`loop_error_diag`). With all $t_a=\tfrac12$ the entries left out are $0.22$ for three spins, $0.066$ for five and $0.0022$ for ten.

**Hidden variables** (2026-12-25, not reviewed). Finite variables, factors $e^{\theta_a\varphi_a(x)}$, and an observation $y=o(x)$, for example some of the variables.

- **The metric of the evidence** is the metric of all variables minus the mean over $y$ of the covariance of the $\varphi_a$ given $y$ (`observed_eq`), so it is never larger (`observed_le`). The score is
  $\mathbb E[\varphi_a\mid y]-\mathbb E[\varphi_a]$ (`observedScore_eq`): what propagation with and without the data gives, on a tree exactly.
- **With hidden variables the metric is not local, on a tree already.** Take a chain that is observed only at its two ends. Then

  $$
  g_{ab}=\frac{w_aw_b}{1-P^2},\qquad w_a=(1-t_a^2)\prod_{c\ne a}t_c
  $$

  (`ends_metric`). The matrix has rank at most one, so for two or more couplings it has no inverse (`ends_singular`). The data see the product $P$ only. The diagonal local metric $1-t_a^2$ is invertible here, and it is not close to the exact one.
  A natural-gradient step with the exact metric then needs a further choice, such as a pseudoinverse or damping.

In Lean (`lean/Lenticulum/FisherHidden.lean`). By enumeration the formulas for the loop, for the evidence and for the chain agree to $2\cdot10^{-14}$ in 400 random models with up to eight spins, and that for trees to $2\cdot10^{-15}$ in 500; the two bounds
held in 500 random loops of two to eight spins (the scripts are not in the repository). Not covered: loops with fields, graphs with several loops, a chain rule for hidden variables on trees, and Gaussian graphs.

## What would count as an answer

A formula for a local metric on loopy graphs with its error relative to the exact metric (for
example in terms of the Bethe approximation error), or a proof that no local metric can be exact;
and an experiment on a small loopy linear-Gaussian graph where the exact metric is computable.

## Why it matters here

AutoBayes intends parameterized games to be trained by Fisher-metric descent. A local metric is what
would make that tractable on graphs, and it is the main payoff of keeping energies as vectors.

## Leads

The Bethe Hessian; linear response for belief propagation (Welling & Teh); the presentation
dependence found by Karwowski et al., which suggests the answer depends on how factors are grouped.
