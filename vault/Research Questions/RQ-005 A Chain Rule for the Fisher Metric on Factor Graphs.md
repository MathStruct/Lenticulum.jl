#open-problem

> **Status: open (2026-10-24).** Area: information geometry, message passing · Prerequisites: Fisher metric, belief propagation · Related: [[Scalar and Multivariate Energy]] §6, [[LP-002 The Jacobian side is not implemented]], the CT-ML wiki's [Information Geometry of Probabilistic Programs](https://mathstruct.org/CategoryTheory-ML-Wiki/Information-Geometry-of-Probabilistic-Programs) and [Natural Gradient](https://mathstruct.org/CategoryTheory-ML-Wiki/Natural-Gradient).
>
> Sources: Karwowski, Nielsen & Staton, *Compositional Information Geometry of Probabilistic Programs*, arXiv:2610.17886, 2026 (Proposition 8, Theorem 2, Example 1); Martens, *New Insights and Perspectives on the Natural Gradient Method*, JMLR 21, 2020 (§9.2); Welling & Teh, *Linear Response Algorithms for Approximate Inference in Graphical Models*, Neural Computation 16, 2004; Orchard & Woodbury, *A Missing Information Principle*, 1972, and Louis, J. R. Stat. Soc. B 44, 1982 (hidden variables; not read in full); Besson & Abramovich, arXiv:1306.6415, 2013 (the Slepian–Bangs formula); the question is original to this vault.
>
> Bibliography: [[Bibliography#^karwowski2026compositional|Karwowski et al. 2026]] · [[Bibliography#^martens2020natural|Martens 2020]] · [[Bibliography#^welling2004linear|Welling & Teh 2004]] · [[Bibliography#^orchard1972missing|Orchard & Woodbury 1972]] · [[Bibliography#^louis1982observed|Louis 1982]] · [[Bibliography#^besson2013fisher|Besson & Abramovich 2013]] · [[Bibliography#^weiss2001gaussian|Weiss & Freeman 2001]]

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

- **The metric of the evidence** is the metric of all variables minus the mean over $y$ of the covariance of the $\varphi_a$ given $y$ (`observed_eq`), so it is never larger (`observed_le`). This is the *missing information principle* of Orchard and Woodbury (1972); Louis (1982) has the version for one observation. The score is
  $\mathbb E[\varphi_a\mid y]-\mathbb E[\varphi_a]$ (`observedScore_eq`): what propagation with and without the data gives, on a tree exactly.
- **With hidden variables the metric is not local, on a tree already.** Take a chain that is observed only at its two ends. Then

  $$
  g_{ab}=\frac{w_aw_b}{1-P^2},\qquad w_a=(1-t_a^2)\prod_{c\ne a}t_c
  $$

  (`ends_metric`). By this formula the matrix has rank at most one, so for two or more couplings it has no inverse. In Lean, `ends_singular` states only that the principal minors of two couplings vanish, which alone would not give this. The data see the product $P$ only. The diagonal local metric $1-t_a^2$ is invertible here, and it is not close to the exact one.
  A natural-gradient step with the exact metric then needs a further choice, such as a pseudoinverse or damping.

In Lean (`lean/Lenticulum/FisherHidden.lean`). By enumeration the formulas for the loop, for the evidence and for the chain agree to $2\cdot10^{-14}$ in 400 random models with up to eight spins, and that for trees to $2\cdot10^{-15}$ in 500; the two bounds
held in 500 random loops of two to eight spins (the scripts are not in the repository). Not covered: loops with fields, graphs of spins with several loops, and a chain rule for hidden spins. Gaussian graphs follow.

**Linear Gaussian graphs** (2026-12-25, not reviewed). Write all residuals of the graph as one vector $Ax-f(\theta)$ with the precision $W$, one block per factor, and let $A$ be injective. Then $x$ has the precision $\Lambda=A^\top WA$ and the
mean $\Lambda^{-1}A^\top Wf(\theta)$. Let $J$ be the derivative of $f$. The parameters are in the offsets only; $A$ and $W$ are fixed. The *local* metric is $J^\top WJ$, one Gauss–Newton block per factor.

- **All observed: the error of the local metric counts the loops.** The local metric minus the exact one is $J^\top EJ$ with $E=W-WA\Lambda^{-1}A^\top W$ (`local_sub_full`). $E$ is positive semidefinite, and its rank is the number of residuals minus the
  number of variables (`rest_rank`). So with as many residuals as variables, as in a directed model or an anchored tree of differences, the local metric is exact (`local_exact`). In a connected graph of scalar differences with one anchor the
  rank is the number of independent loops.
- **One loop.** For the differences around a loop, with variances $q_c$, the error between any two edges is $J_aJ_b/\sum_cq_c$ (`loop_rest`). Relative to the local entry $J_a^2/q_a$ this is $q_a/\sum_cq_c$, so with equal variances it falls like one over the
  length of the loop. For the spins above it falls exponentially.
- **Hidden variables.** If $y=Hx$ is observed, with independent rows of $H$ (no observed value follows from the others), the metric of the evidence (`model_fisher`, from the definition with the density) loses $B^\top CB$, with $B=A^\top WJ$ and $C$ the covariance of $x$ given $y$ (`full_sub_seen`). So it is
  $B^\top(\Lambda^{-1}-C)B$. The block of one factor needs only the covariances of its own variables without and with the data, and propagation gives both on a tree. The blocks between two factors need the covariances between their variables.
- **The local metric is never smaller than the exact one**, with hidden variables or without (`local_sub_seen`). This is for parameters in the offsets; for parameters in the precisions it is false in general, see below.
- **Convergence.** For a linear $f$, a step of size one with the local metric never raises the loss (`step_loss`), and the gradient goes to zero (`steps_gradient`); this needs an invertible $J^\top WJ$. If the parameters are the offsets themselves,
  one step reaches the data, for any number of loops and with hidden variables (`one_step`). So both metrics reach points with the same loss and the same prediction. They need not reach the same parameters: if the data leave some
  directions free, the end point in these depends on the metric.

In Lean (`lean/Lenticulum/FisherGaussian.lean`). In 500 random graphs the rank, the error on one loop and the order of the metrics agree with the statements.

**An experiment on a small loop** (2026-12-25, script not in the repository). Six scalar variables on a loop of differences with one anchor, variances between 0.3 and 2, every second variable observed, 40 random cases for each row, steps of size
one until the gradient is below $10^{-9}$, and at most 2000 steps. The exact metric is inverted with a pseudoinverse.

| Parameters | steps, exact metric | steps, local metric | loss at the end | distance of the parameters at the end |
|---|---|---|---|---|
| one offset per residual | 1 | 1 | the same | 0.06 to 2 |
| two parameters, shared by all residuals | 1 | 26 to 2000 (the limit, in 2 cases), median 137.5 | the same, to $6\cdot10^{-12}$ | at most $10^{-5}$ |
| $f_a(\theta)=\theta_a+\tfrac12\sin\theta_a$ | 3 to 5 | 3 to 5 | the same | 0.03 to 2.9 |

With $f_a=\sinh\theta_a$ the steps with the local metric diverged in 2 of 40 cases, and those with the exact metric in none. So the statements for a linear $f$ do not carry over to every nonlinear one.

Parameters in $W$ and in $A$ follow below. Not covered for Gaussian graphs: the error when loopy propagation supplies the covariances (for these see [[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]).

**A chain rule on Gaussian trees, with hidden variables** (2026-12-25, not reviewed). The setting is that of "Linear Gaussian graphs". Some components of $x$ are observed exactly, the others are hidden. A variable may have several
components, and the factors join at most two variables, so that the graph of the variables can be a tree.

- **The metric needs two covariances.** It is $B^\top(\Sigma-C)B$ with $B=A^\top WJ$, which is local, $\Sigma=\Lambda^{-1}$, and $C$ the inverse of the hidden block of $\Lambda$, with zeros for the observed components (`left_clamp`, `seen_eq`). So $\Sigma$
  belongs to propagation without the data and $C$ to propagation with the data clamped. Neither depends on the values of the data.
- **The chain rule.** On a tree, for the path $i=k_0,k_1,\dots,k_m=j$,

  $$
  \Sigma_{ij}=\Sigma_{k_0k_1}\,\Sigma_{k_1k_1}^{-1}\,\Sigma_{k_1k_2}\,\Sigma_{k_2k_2}^{-1}\cdots\Sigma_{k_{m-1}k_m}
  $$

  (`tree_cov`), and the same for $C$ (`tree_entry`). If an inner variable of the path is fully observed, the product for $C$ is zero. If it is observed in part, its block $C_{kk}$, with zeros for the observed components, has no inverse. The product then runs over the hidden components only, and this is how `tree_entry` states it. Every matrix in it is a covariance of one variable or of two neighbours, so the beliefs give it. The metric between two
  factors is thus pulled back one variable at a time, by the regression matrices $\Sigma_{ik}\Sigma_{kk}^{-1}$. In place of the one sum of the chain rule of Karwowski et al. it is the difference of two such products. This holds for any separator, on
  any graph (`separator`), if the covariances inside the separator are known.
- **The metric times a vector needs no path and no tree.** $g\,c=B^\top(\mu-\nu)$, where $\mu$ is the mean for the potential $Bc$ without data and $\nu$ the mean for the same potential with the observed components clamped to zero (`metric_mulVec`). These are
  two runs of propagation. On a graph with loops the means of Gaussian propagation are exact at every fixed point with positive beliefs (Weiss and Freeman 2001; `exact_means` in `lean/Lenticulum/GraphMeans.lean`), although the variances are not. So wherever both runs converge
  to such points, the exact metric times a vector follows from messages, with loops too. A natural-gradient step then needs no stored metric: conjugate gradients solve $g\,d=-\nabla$ from such products. The next paragraph states this as one theorem.

In Lean (`lean/Lenticulum/FisherTree.lean`). In 500 random trees with up to seven variables of one to three components the products and the metric agree with the inverse matrices. On 60 random graphs with six variables and eight edges, two of the variables
observed, the metric times a vector from loopy propagation agrees with the exact one to $4\cdot10^{-13}$ (relative), while its variances are wrong by up to 18 percent (scripts not in the repository).

Not covered: such a chain rule for discrete hidden variables. For one observation the score and the conditional covariance come from messages on a tree. The metric also needs the mean over all observations, and for this no message formula is known here.

**The exact metric from loopy propagation** (2026-12-25, not reviewed). The setting is again that of "Linear Gaussian graphs", with some components observed exactly and the others hidden. The precision $\Lambda=A^\top WA$ is that of a graph whose edges
join two variables each, with any number of loops. For a vector $c$, propagation runs twice with the potential $Bc$, $B=A^\top WJ$, which each factor computes from its own parameters: once on the whole graph, and once with the observed components
clamped to zero. The estimate for $g\,c$ is $B^\top(\mu-\nu)$, with the means $\mu$ and $\nu$ of the two runs.

- **At fixed points the estimate is exact**, with any number of loops, although the variances of propagation are wrong there. Both fixed points need nonnegative messages and positive beliefs (`loopy_metric`).
- **One fixed point is enough.** If propagation without the data has a fixed point with positive precisions, the precision messages converge from zero in both runs, and the potentials then have exactly one fixed point in each run (`loopy_exists`). Clamping
  keeps the certificate for this (`upper_clamp`). [[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]] says when there is such a fixed point. One case is a joint precision that is a sum of positive semidefinite terms of the edges and positive
  definite terms of the variables, under the conditions of `upper_of_pairs`.
- **For small couplings the estimates converge** to $g\,c$ from every start of the potentials (`loopy_small`). Without small couplings the fixed point of the potentials exists and is unique, but the potentials can diverge, for some
  models with every damping ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]], "When the means converge").

In Lean (`lean/Lenticulum/FisherLoopy.lean`). On 60 random graphs with four variables of one or two components and two independent loops, with random components observed, both runs converged, and the estimate was exact to $4\cdot10^{-12}$ (relative; the
script is not in the repository).

**What this answers.** For linear Gaussian graphs with parameters in the offsets of the residuals, the exact metric can be computed from messages, with loops and hidden variables, as a map on vectors and not as a sum of blocks of the factors. A natural-gradient
step takes several such products, one for each step of a conjugate-gradient solver; this solver was not tried here. Parameters in $W$ and in $A$ follow. Open are discrete variables beyond the cases above. For larger couplings the potentials need not converge.

**Parameters in the precisions** (2026-12-25, not reviewed). Now the precision $W$ of the residuals depends on the parameters too, and $A$ stays fixed. A parameter $a$ moves $W$ by the symmetric matrix $W_a$ and the offsets $f$ by $f_a$. Let $H$ pick the
observed components, $\Lambda=A^\top WA$, and $\mu$ the mean of the variables without the data. The *visible covariance* of the residuals is
$$Q=A\Lambda^{-1}H^\top(H\Lambda^{-1}H^\top)^{-1}H\Lambda^{-1}A^\top ,$$
the covariance of $Ax$ without the data minus the one with the data.

- **The metric.** With $u_a=W_a(f-A\mu)+Wf_a$,
$$g_{ab}=\tfrac12\operatorname{tr}(W_a\,Q\,W_b\,Q)+u_a^\top Q\,u_b .$$
  This follows from the definition as the mean of a product of two scores (`model_fisher`). For a Gaussian whose mean and covariance depend on the parameters the formula is known as the Slepian–Bangs formula (Slepian 1954, Bangs 1971, both as cited by Besson and Abramovich 2013); here it is written in the terms of the graph. It uses the fourth moments of a Gaussian vector (`GaussianMoments.lean`, `quad_quad`). For precisions that are one number per factor the first term contains only the
  squares of the entries of $Q$.
- **Messages give it exactly**, with any number of loops. Each column of $Q$ is a metric for offsets, so two runs of propagation give it at their fixed points (`loopy_spread`), under the hypotheses of `loopy_metric`. This costs two runs of the potentials for
  each component of the residuals; the precision messages are the same for all of them. The variances of loopy propagation are not used, and they would be wrong.
- **The trace term of the local metric is never smaller.** A factor whose residual were observed itself would have $W^{-1}$ in place of $Q$. For every direction $X$ of the precision, $\operatorname{tr}(XQXQ)\le\operatorname{tr}(XW^{-1}XW^{-1})$ (`local_le`).
  *For the whole metric this is false*, because of the second term $u_a^\top Qu_a$, unless the mean residuals $f-A\mu$ are zero. Take one observed variable with the residuals $x-r$ and $x+r$, both of precision one, and the first precision as the parameter. The exact metric is
  $\tfrac18+\tfrac12r^2$, which is $2.125$ for $r=2$, and the local one is $\tfrac12$.
- **It is exact without redundancy**: if everything is observed and there are as many residuals as variables, $Q=W^{-1}$ (`spread_exact`). For one loop of differences with variances $q_r$, anchored at one variable, $Q$ differs from $W^{-1}$ by $q_rq_s/\sum q$
  for two residuals of the loop (`loop_spread`), the same rank-one correction as for the offsets.

In Lean (`lean/Lenticulum/FisherPrecision.lean`, `lean/Lenticulum/GaussianMoments.lean`). On 300 random graphs with up to five variables the formula agreed with finite differences of the mean and the precision of the observation to $3\cdot10^{-7}$ (relative; the
script is not in the repository). Parameters in $A$ follow.

**Parameters in the linear maps** (2026-12-25, not reviewed). Now $A$, $W$ and $f$ all depend on the parameters. A parameter $a$ moves them by $A_a$, $W_a$ and $f_a$. Let
$$D=\Lambda^{-1}H^\top(H\Lambda^{-1}H^\top)^{-1}H\Lambda^{-1}$$
be the visible covariance of the variables: the covariance without the data minus the one with the data. Then $Q=ADA^\top$ in the paragraph above.

- **The metric.** Let $M_a=A_a^\top WA+A^\top W_aA+A^\top WA_a$ be the change of the joint precision, and
  $b_a=A_a^\top W(f-A\mu)+A^\top\bigl(W_a(f-A\mu)+W(f_a-A_a\mu)\bigr)$ the change of the potential $A^\top Wf$ minus $M_a\mu$. Then
$$g_{ab}=\tfrac12\operatorname{tr}(M_a\,D\,M_b\,D)+b_a^\top D\,b_b ,$$
  from the definition (`model_fisher`). It holds for every way in which the joint precision and the potential depend on the parameters (`canonical_fisher`).
- **It is a sum over pairs of factors.** A parameter of one factor changes $M$ and $b$ only at the variables of this factor. So the entry for two parameters needs only the entries of $D$ between the variables of their two factors (`metric_local`), and the
  block of one factor needs only the beliefs of its own variables without and with the data.
- **Messages give it exactly**, with any number of loops: two runs of propagation give $D$ times a vector at their fixed points (`loopy_seen`), and one pair of runs for each component of the variables gives $D$ (`loopy_columns`). The hypotheses are those of
  `loopy_metric`.
- **The Gauss–Newton metric is no substitute here.** It is the mean of the square of the derivative $A_ax-f_a$ of the residuals, weighted by $W$ (`gauss`). For offsets it is the local metric and never smaller than the exact one. For the maps:
  - If the mean residuals $f-A\mu$ are zero, the exact metric is at most twice the Gauss–Newton metric in every direction of the maps and offsets, with and without hidden variables (`le_twice`). One residual $ax$ of one variable reaches the factor two (`sharp`).
  - Without this condition there is no such bound. For the residuals $ax-r$ and $x+r$ at $a=1$ the exact metric is $\tfrac12+\tfrac12r^2$ and the Gauss–Newton metric $\tfrac12$ (`unfitted`).
  - There is no bound from below. A rotation of the residuals does not change the model, so the exact metric is zero in this direction, and the Gauss–Newton metric is not (`gauge`).

In Lean (`lean/Lenticulum/FisherMaps.lean`). On random graphs with up to five variables the formula agreed with finite differences to $4\cdot10^{-8}$ (relative), and the largest ratio of the two metrics with zero mean residuals was 1.998 (the script is not in
the repository). The model is the normalized one: its partition function depends on $A$ and $W$, and the factor two comes from it. The potentials need not converge without small couplings:
[[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]], "When the means converge", has the condition and two examples.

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
