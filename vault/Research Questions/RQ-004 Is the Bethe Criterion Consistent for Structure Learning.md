#open-problem

> **Status: open (2026-10-24).** Area: statistics, graphical models · Prerequisites: Gaussian graphical models, Bethe free energy, model selection · Related: [[Dynamic Graphs]] §4, [[Bethe Free Energy]], [[LP-010 Where the graph of a problem comes from]].
>
> Sources: Yedidia, Freeman & Weiss, *Constructing Free-Energy Approximations and Generalized Belief Propagation Algorithms*, IEEE Trans. Inf. Theory 2005; Malioutov, Johnson & Willsky, *Walk-Sums and Belief Propagation in Gaussian Graphical Models*, JMLR 7, 2006; the question is original to this vault.
>
> Bibliography: [[Bibliography#^yedidia2005bethe|Yedidia et al. 2005]] · [[Bibliography#^malioutov2006walksums|Malioutov et al. 2006]]

## Question

Lenticulum's design adds a factor to a graph when doing so lowers the Bethe free energy of the
data ([[Dynamic Graphs]] §4). Used repeatedly, that is a score-based structure-learning method.
**Is it consistent: with enough data, does it recover the true graph?**

## Setting

Data $z_1, \dots, z_N$ i.i.d. from a Gaussian graphical model on $n$ variables with graph $G^\ast$.
A candidate graph $G$ is scored by the scalar Bethe free energy $F_{\mathrm{Bethe}}(G)$ of the data
after message passing, with the factor parameters fitted (by maximum likelihood, or integrated out
under a prior). The greedy procedure adds the edge (factor) whose addition lowers the score most,
while any addition lowers it.

## What is known

- On a tree with exact messages, the Bethe free energy is the variational free energy, and with
  parameters integrated out it is the negative log marginal likelihood; Bayesian model selection by
  marginal likelihood is consistent for Gaussian graphical models under standard conditions.
- On a loopy graph the Bethe free energy is an approximation, and loopy Gaussian belief propagation
  can underestimate variances. Whether the approximation error can change the ranking of graphs as
  $N \to \infty$ is not known here.
- With parameters fitted rather than integrated out, the score has no complexity penalty and always
  prefers the complete graph; a penalty (BIC-like) or a parameter prior is needed.

## What would count as an answer

A consistency theorem for the loopy case, under conditions (walk-summability, bounded degree), or
a counterexample in which the Bethe score prefers a wrong graph for all large $N$; and a simulation
protocol comparing it with the graphical lasso and with BIC on known graphs.

## Why it matters here

It decides whether the Bethe criterion can be the structure-learning step of
[[LP-010 Where the graph of a problem comes from]], and which complexity term it needs.

## Leads

Asymptotics of the Bethe approximation for walk-summable Gaussian models; the relation between
Bethe free energy and pseudo-likelihood; existing results on Bethe-based model selection in
discrete models.

## A triangle that loses to a path (proposed counterexample, 2026-12-22)

Specify the score first. Fit each centred Gaussian by exact maximum likelihood.
For each observation use the negative log likelihood with **only** $\log Z$ replaced
by the stationary pairwise Gaussian Bethe log partition. Allow an $o(N)$ penalty
on the total. For this version even population ranking can fail on a walk-summable
triangle. This argument concerns complete observations and a separate partition
calculation. Refit by a Bethe objective, change the factorisation or integrate out
parameters and the argument needs revisiting.

Take $a=1/2$ and let

$$
S_0=\begin{pmatrix}1&a&a^2\\a&1&a\\a^2&a&1\end{pmatrix},
\qquad J_t=S_0^{-1}+t(e_1e_3^\top+e_3e_1^\top).
$$

Draw from $p_t=\mathcal N(0,J_t^{-1})$ for small fixed $t>0$. The precision remains
strictly diagonally dominant with positive diagonal, hence walk-summable. Compare
the true triangle with the path $1,2,3$. Use unary diagonal potentials and one
$\exp(-J_{ij}x_i x_j)$ per edge.

Write $D(t)=\log Z_B(J_t)-\log Z(J_t)$. At zero the added edge is constant.
Its pair belief is the product of its node beliefs, so the extra pair entropy
cancels the extra two node entropies. The path is exact and $D(0)=0$.
The fixed point continues smoothly near zero. Indeed the directed precision
updates are

$$
m_{i\to j}=-J_{ij}^2\Big/\left(J_{ii}+\sum_{\ell\in N(i)\setminus\{j\}}m_{\ell\to i}\right).
$$

At zero the two updates on the added edge have zero derivative in every message.
The remaining nonbacktracking dependencies on the path cannot cycle. Hence the
update Jacobian is nilpotent, the fixed point equation has invertible derivative
and the positive cavity precisions persist locally. The same holds for nearby
fitted precisions.

Differentiate the stationary Bethe value. Belief derivatives cancel by stationarity
under the fixed marginal constraints. The explicit derivative is minus the edge
belief's expectation of $X_1 X_3$, zero at $t=0$ by independence and centring.
The exact derivative is $-S_{0,13}=-a^2$. Therefore $D(t)=a^2t+O(t^2)$.

The population path fit $q_t$ uses the true adjacent pair marginals divided by
the middle marginal. Its exact loss above the truth is the conditional mutual
information. The conditional correlation of the ends given the middle is
$-t(1-a^2)$ by the endpoint precision block, so

$$
D_{\mathrm{KL}}(p_t\Vert q_t)=-\tfrac12\log(1-t^2(1-a^2)^2)=O(t^2).
$$

The triangle's approximate loss exceeds the path's by $D(t)-D_{\mathrm{KL}}(p_t\Vert q_t)>0$
for small positive $t$. Sample covariances converge almost surely, both exact fits
are continuous there and so are the scores per observation. Thus the wrong ordering
persists eventually almost surely, even with BIC. This is a ranking counterexample,
independent of how a greedy search reaches the candidates.

For a numerical check at $t=0.01$, initialise messages at zero and iterate 50 times.
Form each pair covariance by inverting its two cavity precisions with off-diagonal
$J_{ij}$. Evaluate the sum of pair entropies minus the sum of node entropies minus
expected quadratic energy, and subtract the exact log partition. This gives
$D(t)\approx0.00249713$ against a path KL of $0.00002813$ nats per observation
(Float64 scratch calculation). For structure edits, compare with exact Gaussian
log determinants on small candidate graphs before trusting an approximate ranking.
