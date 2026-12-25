#design #derivation #example

> Two frozen models can share evidence through a learned joint table over their private
> states. One table answers both directions. A small experiment separates what paired
> observations identify from what no amount of unpaired data can establish.

> Sources: original to this vault (F18). Independent reference calculation in `tools/frozen_bridge.py`. See [[Messages are Inversions]], [[Open Models and Latent Channels]] and [[Open Problems in Implicit Diffusion Learning]] T10.
>
> Theory (CT-ML wiki): [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## 1. What can be learned after training?

A parser has two private states for a span. A second model has three for the entity
mentioned there. Neither exposes a common embedding. We have paired observations
of spans and entities. What should the parser tell the entity model when a span is
ambiguous?

Let $i,j$ be the private states and $x,y$ their observations. Freeze the two emission
tables $A_{ix}=p(x\mid i)$ and $B_{jy}=p(y\mid j)$. Assume that all dependence between
the views passes through the pair of states. Learn only $C_{ij}=p(i,j)$, a nonnegative
table summing to one. The claim to test on held-out pairs is

$$
p(x,y)=\sum_{ij} A_{ix} C_{ij} B_{jy}=(A^\top C B)_{xy}.
$$

The sizes and labels can differ. The states need only carry information useful for
predicting the other view. If the parser has already discarded every distinction
relevant to the entity, this interface cannot reconstruct it.

## 2. Passing a belief once

Write $\pi_i=\sum_j C_{ij}$ and $\rho_j=\sum_i C_{ij}$. Given the parser posterior
$q_i=p(i\mid x)$ under $\pi$, the predictive belief on the other side is

$$
r_j=p(j\mid x)=\sum_i C_{ij}\frac{q_i}{\pi_i}.
$$

Reverse the direction by transposing $C$ and swapping the priors. If the recipient
already has a posterior $s_j=p(j\mid y)$ under $\rho$, the fused answer is

$$
p(j\mid x,y)\propto s_j\frac{r_j}{\rho_j}.
$$

Thus a posterior and a factor message have different uses. With a shared binary state,
prior $(0.9,0.1)$ and two uninformative observations, multiplying posteriors gives
$(81/82,1/82)$. The corrected result stays at the prior. If both local priors are
already present in the graph, insert the factor $C_{ij}/(\pi_i\rho_j)$.

If the frozen models actually use different known training priors $a,b$, divide their
local posteriors by **those** priors to recover relative likelihoods. The coupled
posterior is proportional to $C_{ij}(q_i/a_i)(s_j/b_j)$. This requires stable class
conditionals and support wherever the coupling places mass. Restrict zero-prior states
explicitly. An impossible observation has no normalised answer.

Exclude the recipient's earlier message when computing a reply. This avoids immediate
echo. Shared observations or other paths through a loop still require an explicit
dependence model. Two copies of the same observation do not constitute independent
evidence.

## 3. Estimating the table

With paired hidden labels, normalise their counts. With only paired observations,
start from a positive table. For each pair compute responsibilities and then average
over the $N$ pairs,

$$
R_{ij}(x,y)=\frac{C_{ij}A_{ix}B_{jy}}{(A^\top C B)_{xy}},
\qquad C^{\mathrm{new}}_{ij}=\frac1N\sum_{n=1}^N R_{ij}(x_n,y_n).
$$

This is expectation maximisation. The observed log likelihood is concave in the
table since it sums logs of positive linear forms. With known full-row-rank emission
tables the population map is injective by left and right inversion. Poor conditioning
can still make learning slow. Duplicated rows can make some splits unidentifiable.
Averaging the outer products of two independent local posteriors generally performs
only the first update from a product prior.

If only calibrated posteriors are exposed, substitute $q_i/a_i$ and $s_j/b_j$ for
the emissions in the responsibilities. The pair-specific constants cancel. Predicting
raw observations still needs a decoder or a separate evaluation task.

### What unpaired training cannot determine

For uniform binary states, both $C=I/2$ and the table with the two columns swapped
have identical marginals. They give opposite answers to a point query. No comparison
of those marginals distinguishes the two worlds. A single noiseless paired state
suffices if these are the only two candidates. In general request paired examples,
shared anchors or an independently justified structural restriction.

In Lean (`lean/Lenticulum/BeliefExchange.lean`): the predictive belief and both fusion formulas of §2 (`predictive_eq`, `fused_eq`, `fused_own_priors`), and of this section that an update never lowers the
likelihood (`em_monotone`), that a positive table it does not change is a global maximum (`em_fixed_max`), the first update from a product prior (`em_product`), injectivity (`table_injective`) and the two
tables with equal marginals (`unpaired`). Not in Lean: that the updates converge.

## 4. A reproducible check

Run `python3 tools/frozen_bridge.py` from the repository root with Python 3.10 or
later. The script uses fixed synthetic channels in place of trained models. Their
rows sum to one. It generates observations using a hidden reference table,

$$
A=\begin{pmatrix}.9&.1\\.2&.8\end{pmatrix},\quad
B=\begin{pmatrix}.1&.1&.8\\.8&.1&.1\\.1&.8&.1\end{pmatrix},\quad
C_*=\begin{pmatrix}.04&.30&.06\\.35&.02&.23\end{pmatrix}.
$$

Only the paired observation counts and frozen channels enter the fit. Compare each
predicted conditional with the exact population conditional in total variation
(half the sum of absolute differences). Take the worst observation in either direction.

| calibration | worst conditional error |
|---|---:|
| product of true marginal priors | 0.26000 |
| 100 sampled pairs | 0.13232 |
| 1,000 sampled pairs | 0.04697 |
| 10,000 sampled pairs | 0.01238 |
| exact population proportions | below $10^{-8}$ |

The sampled rows are medians over seeds 0 through 4 after 500 updates. The last row
uses exact proportions represented by integer counts. The script also checks fusion,
private label permutations, loss of pairing, duplicated states, neutral evidence
and impossible evidence. This verifies the table calculation. It leaves the quality
of real learned states untested.

## 5. F18 on independently trained models

1. Split by underlying entity before generating views. Train the two models separately
   on disjoint data with private labels. Save parameters, priors and preprocessing,
   disable state updates, and compare parameter checksums before and after calibration.
2. Reserve paired observations for fitting $C$, a validation set for capacity and a
   separate test set. Sweep the pair budget. Compare independent priors, a hard
   assignment when dimensions agree, the full table and a low-rank nonnegative table.
3. Test both directions and joint evidence. Report held-out log loss, calibration,
   worst conditional TV when known, and gain over using only the recipient. Shuffle
   pairings and permute state labels separately. The former should destroy the gain
   on the synthetic source and the latter should preserve it after consistent relabelling.
4. Insert and remove the factor. Check that removing it and clearing dependent messages
   restores both standalone answers. Repeat the same query without new evidence.
   Increasing certainty on a two-node tree is a failure.
5. For a continuous control, estimate a joint Gaussian on paired private states.
   With centred states, $L=\Sigma_{ji}\Sigma_{ii}^{-1}$ and residual covariance
   $R=\Sigma_{jj}-L\Sigma_{ij}$, a source belief $\mathcal N(m,S)$ induces
   $\mathcal N(Lm,R+LSL^\top)$ under that Gaussian conditional. Test on a rotated
   latent space, then a two-branch relation where a Gaussian loses the ambiguity.

For large categorical interfaces, a factorisation $C_{ij}=\sum_k w_k U_{ki}V_{kj}$
with probability rows and mixture weights introduces a learned common variable.
Its required state count is itself an experiment. A collapsed one-state solution
is the independence baseline.

Related: [[Small Adversarial Cases for Relational Models]], [[Backlog F Families]]
