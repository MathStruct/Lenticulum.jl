#open-problem

> **Status: answered in the negative for complete Gaussian data and two scores (2026-12-24): exact maximum-likelihood fits scored with the pairwise Bethe partition, and beliefs matched to the data. The comparisons of a triangle with a path are proved in Lean and reviewed; the step to the greedy search is an argument in this note, and a run. Open for parameters that are integrated out, for hidden variables and for other terms in place of the Bethe partition.** Area: statistics, graphical models · Prerequisites: Gaussian graphical models, Bethe free energy, model selection · Related: [[Dynamic Graphs]] §4, [[Bethe Free Energy]], [[LP-010 Where the graph of a problem comes from]].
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
  can get the variances wrong. The approximation error can change the ranking of graphs for all large
  $N$: the counterexamples below.
- With parameters fitted by maximum likelihood, the **exact** score has no complexity penalty, and
  no graph scores better than the complete one; a penalty (BIC-like) or a parameter prior is needed. The Bethe score at the
  same fits does not always prefer it, and a BIC-like penalty does not repair it (the last two sections).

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

## A triangle with equal couplings (proved, 2026-12-24)

The same failure without a small parameter, proved in Lean ([[Formal Verification in Lean]]). Let the true precision matrix be

$$
J=I+\tfrac23\mathbf 1\mathbf 1^\top,\qquad\text{diagonal } \tfrac53,\ \text{couplings } \tfrac23,
$$

which is strictly diagonally dominant, hence walk-summable. The score is the one of the section above: the exact maximum-likelihood fit $\theta$, and
$\tfrac12\operatorname{tr}(\theta S)+\log Z_B(\theta)$ per observation.

**The Bethe value is well defined.** Let $v_i$ be the node variances of stationary beliefs and $h(y)=\tfrac12(\sqrt{1+4y}-1)$. Stationarity in the covariance of the edge
$ij$ gives that covariance as a function of $v_i$ and $v_j$, and what remains is

$$
J_{ii}v_i=1+\sum_{j\ne i}h(J_{ij}^2v_iv_j).
$$

The right side increases with $v$. For $k>1$ one has $1+2h(k^2y)<k(1+2h(y))$, so on the triangle, where every node has two edges, multiplying $v$ by $k$
multiplies the right side by less than $k$. Two solutions $v$, $w$ therefore agree: at the node with the largest ratio $k=v_i/w_i$, $k>1$ would give
$J_{ii}v_i<kJ_{ii}w_i=J_{ii}v_i$. The same inequality makes $kv$ an upper and $v/k$ a lower solution, strictly, so both
remain so for nearby $J$, and a solution lies between them. So the triangle has **at most one stationary point for every precision matrix**, and it persists
and moves continuously.

**The numbers.** At $J$ the stationary variances are $1$ and the covariances $-\tfrac12$; the true ones are $\tfrac79$ and $-\tfrac29$. On the path the Bethe value is
exact. The path's score minus the triangle's is

$$
\tfrac12\log\tfrac{25}{63}-\tfrac32\log\tfrac34=-\tfrac12\log\tfrac{1701}{1600}\approx-0.0306
$$

nats per observation, in favour of the path. The exact score has the difference $\tfrac12\log\tfrac{25}{21}\approx0.0872$, in favour of the triangle.

**Samples.** The second moments converge almost surely and both scores are continuous there. So for every extra penalty of the triangle of size $o(N)$, BIC included,
almost surely the Bethe score prefers the path for all large $N$, while the exact score prefers the triangle (`bethe_score_inconsistent`).
In a simulation (`bench/bethe_ranking.jl`, 2000 data sets each, BIC penalty) the Bethe score preferred the path in 84.4 %, 98.5 % and 100 % of the cases at $N=100$, $1000$, $10000$; at
$N=100$ the messages had no fixed point in 5.2 %, which are not in the 84.4 %. The exact score preferred it in 2.3 %, 0 % and 0 %.

**The greedy procedure** ends at a wrong graph too. On a forest the score is exact, so from the empty graph the first and the second edge each lower the
population score by the mutual information of their ends, $-\tfrac12\log(1-\tfrac4{49})\approx0.0426$; all three edges are alike. The third raises it by
$0.0306$, so the procedure stops at one of the three paths. (This paragraph is not in Lean.) The search of this repository, `lib/Lenticulum.jl/examples/gaussian_structure_search.jl`, uses this score with BIC. At
the true second moments and $N=10000$ it stops at two edges (`bench/bethe_ranking.jl`).

## Matching the beliefs fails in the other direction (proved, 2026-12-24)

One could fit the parameters with the Bethe partition as well. The stationary condition of that objective is that the Bethe beliefs have the second moments $S$ of the
data. Such parameters exist for both graphs and every positive definite $S$, and the score is then minus the Bethe functional's entropy at $S$. The entropies
of the edges $12$ and $23$ are the same in both graphs, and what is left is

$$
\text{score of the triangle}-\text{score of the path}=\tfrac12\log(1-\rho_{13}^2)=-I(X_1;X_3).
$$

So an edge is worth the **marginal** mutual information of its ends, not the conditional one. If the path is the true graph with nonzero
couplings, its ends are correlated, and the triangle wins by a constant per observation, which no $o(N)$ penalty outweighs. This score adds edges that are not
there; the score above leaves out edges that are. In Lean: `exists_matched` and `matched_score_lt`, for given second moments. Not in Lean, and not claimed
here: that the matched parameters minimise the Bethe objective globally.

## What this leaves

- Use exact Gaussian log determinants to choose a graph, where the graph is small enough; for the Bethe score this answers the question of §Question with no,
  for exact fits and for matched beliefs. That a fit by the Bethe objective ends at matched beliefs is not shown.
- Open: parameters integrated out under a prior; hidden variables; conditions under which the ranking is right (a bound on the absolute error of the Bethe
  partition by the gap is enough, not necessary, since an error may have the helpful sign, as in the example with small $t<0$. Weak couplings alone do not suffice: for small $t>0$ the error is of order $t$ and the gap of order $t^2$); tree-reweighted
  and other counting numbers; the comparison with the graphical lasso.
