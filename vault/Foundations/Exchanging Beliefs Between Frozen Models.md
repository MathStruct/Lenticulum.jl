#design #derivation #example

> Two frozen models can share evidence through a learned joint table over their private
> states. One table answers both directions. A small experiment separates what paired
> observations identify from what no amount of unpaired data can establish. Learned nonlinear models
> keep about 70 % of the possible gain, and the errors of their encoders cost more than a prior that is counted twice (§8).

> Sources: original to this vault (F18). Independent reference calculation in `tools/frozen_bridge.py`; the experiment of §6 is `bench/frozen_models.jl`, that of §7 `bench/frozen_gaussians.jl`, that of §8 `bench/frozen_nonlinear.jl`. See [[Messages are Inversions]], [[Open Models and Latent Channels]] and [[Open Problems in Implicit Diffusion Learning]] T10.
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

This needs $p(x,y)>0$. With zeros in $C$ both observations can be possible alone and impossible together; then every weight is 0 and there is no posterior.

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

## 6. Measured on models trained apart (F18)

`bench/frozen_models.jl` (2026-12-25), standard library only. The world is still synthetic: an entity has a hidden pair of classes, 3 and 4 of them, with a fixed joint table. View $x$ has four symbols that depend on the first class, view $y$ four that depend on the second. Model A is a latent class model fitted by EM to 20000 views $x$, model B to 20000 views $y$ of other entities, each with its own labels. The entities of A come with **another mixture of classes** than the pairs, so its training prior is wrong for them. Then both are frozen, and only the table is fitted. All views can be listed, so the errors below are exact. The values are medians over 12 worlds, on Julia 1.12.7; the random draws, and with them the small numbers for few pairs, can differ between versions.

Gain in log loss over the best answer that ignores the other view, in bits, for $x\to y$ and $y\to x$. The best possible is 0.297 both ways.

| pairs | full table | rank 2 | hard matching | independent | shuffled pairs |
|---|---|---|---|---|---|
| 10 | 0.006, −0.080 | −0.006, −0.086 | −1.444, −0.192 | −0.031, −0.100 | −0.052, −0.113 |
| 30 | 0.150, 0.134 | 0.049, 0.034 | −0.801, −0.078 | −0.041, −0.038 | −0.007, −0.112 |
| 100 | 0.246, 0.247 | 0.134, 0.129 | −0.306, 0.059 | −0.014, −0.013 | −0.005, −0.039 |
| 1000 | 0.290, 0.291 | 0.177, 0.178 | −0.293, 0.071 | −0.004, −0.003 | 0.003, 0.009 |
| 10000 | 0.293, 0.294 | 0.189, 0.189 | −0.280, 0.072 | −0.003, −0.002 | −0.001, 0.000 |

- **One table serves both directions.** With 100 pairs it has about five sixths of the possible gain. With 10000 the mean total variation of $p(y\mid x)$ is 0.031, and that of the worst view 0.090. The full table and the one of rank 2 are pulled towards the product of the priors by pseudo counts, whose number is chosen on a quarter of the pairs, for both alike.
- **Hard matching** sends each state of the sender to the one it meets most often. It loses in the direction where one class goes with two on the other side, however many pairs there are. Its calibration error with 10000 pairs is 0.057 and 0.058 in the two directions, that of the full table 0.005 in both.
- **Rank 2** is too small for a table of rank 3.
- **Shuffling the pairs removes the gain.**
- **States of the sender** (10000 pairs): with 6 states instead of 3 nothing is lost (0.292, 0.291). With 2 states the gain falls to 0.178 and 0.052, with one it is gone (−0.003, −0.558). The large loss backwards is that of the frozen decoder of A, which describes the mixture it was trained on.

**Both views at once.** Predict the first symbol of $y$ from $x$ and the other three symbols of $y$. Mean log loss above the exact conditional, in bits (median, smallest and largest of the 12 worlds):

| belief | excess |
|---|---|
| recipient alone | 0.0408 (0.0143 to 0.0611) |
| sender alone | 0.1575 (0.0813 to 0.2169) |
| fused as in §2 | 0.0014 (0.0009 to 0.0020) |
| fused, posterior of A used as if its training prior were right | 0.0038 (0.0012 to 0.0103) |
| fused, the prior of B counted twice | 0.0027 (0.0018 to 0.0042) |
| fused, the message counted twice | 0.0233 (0.0077 to 0.0335) |

So fusing pays, and each of the errors of §2 costs something. The two mistakes with a prior are small here because these priors are not far from uniform.

**Checks.** Relabelled private states change no answer beyond $10^{-16}$. The parameters have the same checksum before and after. For the exchange the messages are stored, as in a graph, and each is computed without what came from its recipient. After 1 and after 51 exchanges both beliefs agree with the joint of the two states to $2\cdot10^{-16}$. When the table is deleted and the messages are cleared, both return to the models alone. If the messages were left, at least one belief would be off by 0.021 or more. If instead the two beliefs are multiplied back and forth, the entropy of the belief of B falls from 0.877 bits to 0.000 after 20 rounds without any new evidence.

**Not covered.** Learned states of real models, views that depend on each other beyond the two classes, and a model that is wrong about its own view. The continuous control of §5, item 5, is in §7.

## 7. Continuous private states (F45)

An entity has states $s,t\in\mathbb R^2$, view $x\in\mathbb R^6$ is linear in $s$ plus noise, and view $y\in\mathbb R^6$ is linear in $t$ plus noise. The relation has two branches of equal probability:

$$
t = cQs+\sqrt{1-c^2}\,e\quad\text{or}\quad t=cQR_\theta s+\sqrt{1-c^2}\,e,\qquad c=0.95,
$$

with $Q$ orthogonal, $R_\theta$ the rotation by $\theta$ and $e$ standard normal. For every $\theta$ both $s$ and $t$ are standard normal, so each view alone is exactly Gaussian. Neither model can notice the branches, only the relation can.

> [!proposition] the best Gaussian relation
> The cross-covariance of $t$ and $s$ is $\frac c2Q(I+R_\theta)$, which is $c\cos\frac\theta2$ times an orthogonal matrix. If $x$ and $y$ have Gaussian marginals, the best prediction of $y$ by a Gaussian with a linear mean gains
> $$-\tfrac12\log\det(I-\Gamma^\top\Gamma)$$
> over the marginal of $y$ in expected log loss, where $\Gamma$ is the correlation matrix of the whitened views. At $\theta=180°$ this is 0.
>
> > [!proof]
> > $I+R_\theta=2\cos\frac\theta2\,R_{\theta/2}$. The expected log loss of a Gaussian with a linear mean depends on the first two moments of $(x,y)$ only. So the best one is the regression, with the residual covariance $\Sigma_{y\mid x}$, and its loss exceeds the entropy term $\frac12\log\det(2\pi e\Sigma_y)$ of the marginal by $\frac12\log\det\Sigma_{y\mid x}-\frac12\log\det\Sigma_y=\frac12\log\det(I-\Gamma^\top\Gamma)\le0$. $\square$

^prop-gaussian-relation

So the test for a relation between frozen models must not be the correlation of their states. At $\theta=180°$ it is zero, although $s$ determines $t$ up to a sign and little noise.

**Measured.** `bench/frozen_gaussians.jl`, 2026-12-25, Julia 1.12.7, standard library only. Both models are probabilistic PCA fitted to 20000 views of other entities, with a random rotation of the private states; the entities of A spread wider and are off centre. Then a mixture of $K$ Gaussians over both states is fitted by EM, each pair weighted by the likelihoods that the two models show. Gain in bits over the marginal of $y$, on 20000 fresh pairs, with 10000 pairs for the fit. Medians over 12 worlds, and in brackets the median part of the best possible gain:

| $\theta$ | best possible | one Gaussian, by the proposition | $K=1$ | $K=2$ | $K=4$ |
|---|---|---|---|---|---|
| 0° | 0.739 | 0.741 | 0.736 (0.99) | 0.733 (0.99) | 0.734 (0.99) |
| 45° | 0.588 | 0.583 | 0.574 (0.97) | 0.581 (0.99) | 0.579 (0.98) |
| 90° | 0.383 | 0.304 | 0.298 (0.73) | 0.376 (0.98) | 0.374 (0.98) |
| 135° | 0.325 | 0.080 | 0.076 (0.26) | 0.317 (0.97) | 0.317 (0.97) |
| 180° | 0.276 | 0 | −0.001 (0.00) | 0.269 (0.97) | 0.268 (0.97) |

- **With one branch a Gaussian is enough,** although the private states of B are rotated against those of A.
- **With two branches it loses what separates them,** gradually and in the end everything. Two components recover nearly all of it.

By the number of pairs:

| pairs | $\theta=0°$: $K=1$ | $K=2$ | $\theta=180°$: $K=1$ | $K=2$ | $K=2$, shuffled pairs |
|---|---|---|---|---|---|
| 30 | 0.420 | 0.371 | −0.109 | −0.037 | −0.067 |
| 100 | 0.588 | 0.568 | −0.056 | 0.043 | −0.043 |
| 300 | 0.663 | 0.651 | −0.021 | 0.141 | −0.021 |
| 1000 | 0.712 | 0.712 | −0.008 | 0.232 | −0.003 |
| 10000 | 0.735 | 0.734 | −0.001 | 0.269 | 0.002 |

- **Two branches cost pairs.** With one branch 100 pairs give about 80 % of the gain, with opposite ones 1000 are needed for that.
- **A second component that is not needed costs little,** 0.05 bits with 30 pairs and nothing with 1000.
- **Both mistakes of §2 cost something.** With 10000 pairs, $\theta=0°$ and $K=2$: posterior of A used as if it were the likelihood, 0.711 instead of 0.734; posterior means taken for the states, 0.623.

**Checks.** The messages agree with the conditional computed from the joint density of both views under the frozen decoders to $2\cdot10^{-14}$. A rotated private space of B, with the relation fitted again, changes no prediction beyond $10^{-13}$. The closed form lies within two standard errors of the average over fresh pairs in all 12 worlds.

**Not covered.** The direction from $y$ to $x$, states of more than two dimensions, the choice of $K$ from data, and models that are wrong about their own view. Learned nonlinear models are in §8.

## 8. Frozen nonlinear models (F64)

Sections 6 and 7 used models that fit their own view exactly and, in §7, linear ones. Here both views are nonlinear, the models are networks with encoders, and the relation is not Gaussian. Does evidence pass from one frozen model to the other, in both directions, and does it pay beside evidence that the recipient has itself?

**The world.** States $s,t\in\mathbb R^2$ with $s\sim\mathcal N(0,I)$ and $t=cR(\omega|s|)s+\sqrt{1-c^2}\,e$, $c=0.95$, $\omega=60°$ per unit: a swirl. It keeps $t$ standard normal, because a rotation by an angle that depends on $|s|$ only preserves the normal law. So neither view alone shows it. View $x\in\mathbb R^6$ is a random network with eight tanh units of $s$ plus noise, $y$ one of $t$. The exact answers are integrals over a grid of $s$ and $t$; on a finer grid no best possible gain below changes by more than $5\cdot10^{-5}$ bits (1000 pairs of each world).

**The models.** Each has a code in $\mathbb R^2$ with the prior $a=\mathcal N(0,I)$ on a grid of nodes, a decoder network fitted by maximum likelihood to 10000 views of its own, and an encoder network that shows a Gaussian posterior from the whole view or half of it. They see no pairs. The entities of A come from the population of the pairs ("none"), from a wider one off centre ("wide", the main case), or from a narrower one ("narrow"). Then both are frozen. The bridge is a mixture of up to 8 Gaussians over both codes, fitted by EM on $N$ pairs.

**The questions.** $y$ from $x$, $x$ from $y$; and with held-out evidence the second half of $y$ from $x$ and the first half, and the reverse. The gain is in bits over the exact answer that ignores the other view. The best possible gain minus the gain is, up to the sampling error of 4000 fresh pairs, the Kullback-Leibler divergence from the exact answer.

**Criteria, written before the runs** on eight new worlds (11 to 18). The sizes were chosen on other worlds. "Mostly" means in at least 7 of 8 worlds, for each of the questions concerned.

1. *Transfer.* With 1000 pairs the frozen composition has at least half of the best possible gain in both directions, in the median, and a positive one mostly.
2. *Held-out evidence.* With 1000 pairs the fused answer is mostly better than the recipient alone and than the sender alone.
3. *The prior.* The own prior divided out is mostly better than the naive product. With the shift it is mostly better than dividing by the prior of the bridge, and without a shift the two differ by less than 0.02 bits in the median.
4. *Shuffled pairs* leave no gain: at most 0.02 bits in the median.
5. *Rotation.* After turned codes and a new fit, no gain changes by more than it does from another start of EM alone, in the median, and the old bridge loses its gain.
6. *Joint retraining.* No prediction. To be reported: for which number of pairs it is better.
7. *`check_composition`* reports the naive product as violated in every world, and nothing as violated in the right composition.

**Measured** (`bench/frozen_nonlinear.jl`, 2027-01-02, Julia 1.13.4, 12 to 15 minutes on 4 threads; the single worlds are in `bench/data/frozen_nonlinear/runs.csv`). Gain in bits, medians over the eight worlds; A was trained on the wide population. "Without encoders" uses the exact posterior under the frozen decoder in place of the encoder's Gaussian one, so it shows what the exchange loses apart from the encoders. It has a bridge of its own, fitted with these posteriors.

| 1000 pairs | $y$ from $x$ | $x$ from $y$ | $y_2$ from $x,y_1$ | $x_2$ from $y,x_1$ |
|---|---|---|---|---|
| known joint (the best possible) | 1.102 | 1.102 | 0.362 | 0.279 |
| **frozen, bridge** | 0.773 | 0.806 | 0.127 | 0.055 |
| naive product | 0.719 | 0.743 | −0.022 | 0.015 |
| divided by the prior of the bridge | 0.796 | 0.807 | 0.180 | 0.005 |
| bridge of one Gaussian | 0.624 | 0.613 | 0.078 | 0.023 |
| shuffled pairs | −0.045 | −0.114 | −0.083 | −0.158 |
| recipient alone | – | – | −0.060 | −0.222 |
| sender alone | – | – | −0.589 | −0.518 |
| **frozen, without encoders** | 0.918 | 0.884 | 0.249 | 0.179 |
| naive product, without encoders | 0.865 | 0.827 | 0.139 | 0.133 |
| divided by the prior of the bridge, without encoders | 0.923 | 0.880 | 0.250 | 0.121 |
| retrained jointly (no encoders) | 0.920 | 0.897 | 0.254 | 0.175 |
| joint model from the pairs alone (no encoders) | 0.882 | 0.875 | 0.227 | 0.154 |

$y$ from $x$ by the number of pairs (the best possible is 1.102):

| pairs | frozen | frozen, without encoders | retrained jointly | the pairs alone |
|---|---|---|---|---|
| 30 | 0.394 | 0.477 | 0.477 | far below 0 |
| 100 | 0.611 | 0.723 | 0.695 | −5.501 |
| 300 | 0.675 | 0.815 | 0.815 | 0.204 |
| 1000 | 0.773 | 0.918 | 0.920 | 0.882 |
| 2000 | 0.807 | 0.959 | 0.987 | 0.960 |

**The criteria.**

1. *Transfer: met.* 70 % and 73 % of the best possible gain. It is positive in 8 and 7 of 8 worlds. In the exception (−0.03) the encoder of A is the one with the largest error of all.
2. *Held-out evidence: met.* Better than the recipient alone in 7 and 7 worlds, than the sender alone in 8 and 8. But of what was possible only 35 % and 20 % is reached, without encoders 69 % and 64 %.
3. *The prior: met in part.*
   - The naive product loses in all 8 worlds, for every question and population, if the posteriors are exact. With encoders it does too for the populations "none" and "narrow". For "wide" it loses in 7, 8, 8 and 5, so the criterion fails for the fourth question.
   - Own prior against that of the bridge, with the shift: **not met.** With encoders the own prior is better in only 1, 1, 0 and 6 worlds. With exact posteriors it is in 4, 8, 5 and 8. The one large effect is where theory puts it, in the fourth question, where the shifted model A uses half of its own view: 0.179 against 0.121, and for "narrow" 0.135 against 0.053. With the whole view of A, $y$ from $x$, the difference is 0.005 for "wide", in favour of the wrong prior, and 0.042 for "narrow". A whole view gives sharper evidence, on which a prior has less influence.
   - Without a shift the two differ by at most 0.005 bits with exact posteriors. With encoders by 0.034 and 0.024 for held-out evidence, in favour of the wrong prior, so not met there.
4. *Shuffled pairs: met.* They even cost something against ignoring the other view.
5. *Rotation: not met as written.* The largest change of the four gains is 0.027 bits in the median after turning and fitting again, and 0.017 from another start of EM alone; at most 0.14 and 0.53. So the two are of one size, and the rotation is not invisible. The old bridge with turned codes loses most of the gain (medians 0.198 and −0.392), not all in every world.
6. *Joint retraining.* Against the frozen models *without* encoders, where it starts, it never helps up to 300 pairs, and hurts in 2 worlds with 30 and in 1 with 100. With 1000 pairs it is mixed. With 2000 it is better in 7, 7, 4 and 7 worlds, by 0.01 to 0.05 bits. A joint model from the pairs alone is useless up to 100 pairs, still behind with 1000, and equal to the frozen one with 2000. It is not regularised, so its numbers for few pairs say little. Against the composition *with* encoders both are ahead with 1000 pairs, joint retraining by 0.15, 0.09, 0.13 and 0.12 bits in the median. That compares exact posteriors with encoders as well, so it is mostly the cost of the encoders.
7. *`check_composition`: met.* See below.

- **The encoders cost about as much as everything else together for held-out evidence,** and less than that with a whole view. Their Gaussian posteriors are 0.1 to 0.7 bits from the posteriors of their own models. That costs 0.08 to 0.15 bits here, for fitting the bridge and answering with them together, and with a whole view more than the naive product does (0.05 and 0.06, without encoders).
- **Dividing by the wrong prior can help** if the posterior is wrong already. That it compensates errors of the encoders is a conjecture; nothing here tests it.
- **The mistake cannot be learned away.** If the bridge is fitted with the undivided posteriors too, the naive product gets worse for $y$ from $x$, 0.544, and is not better than the right composition for any question in the median.

**What the check finds.** The composition as a graph has two stored messages and a table, and `infer!` gives the same beliefs as the script (total variation below $10^{-15}$). On the 24 compositions with 1000 pairs, all with the same answer:

| composition | `violated` |
|---|---|
| divided by the own prior | nothing |
| naive product | `prior_counted_once` |
| naive product, no target given | `priors_agree` |
| naive product, the prior of the posteriors not declared | nothing; `prior_counted_once` is `unknown` |
| divided by the prior of the bridge, declared as it is | `prior_counted_once` |
| the same, declared as a likelihood | nothing, and `stable_conditionals` is `inapplicable` |
| codes of A turned, old bridge, with another name for the coordinates | `coordinates` |

So it finds the naive product whenever the meaning and the priors are declared, before anything is run. It does not see a false declaration, and the last but one row then looks better than the right composition, whose `stable_conditionals` stays `unknown`. It does not say how much a violation costs either: without a shift, dividing by the prior of the bridge is a violation that costs 0.005 bits. It says nothing about the errors of the encoders, which cost more than that. In every composition `conditional_independence` is `unknown`.

**A correction on the way.** In the first two full runs, retraining chose its number of steps on pairs that its starting bridge had been fitted on, and so stopped at once in nearly every world. The third run, reported here, fits that bridge without them. A fourth, with more checks, gave the same numbers. Those of the frozen compositions were the same in all four runs. The errors of the encoders and the single worlds were added to the output after the first run.

**Not covered.** Real data, codes of more than two dimensions, encoders that show more than a Gaussian, a bridge that is not a mixture, a shift of B, and a shift to a population that the training never reached. Retraining of the encoders: the jointly trained models were used with exact posteriors only. One training run for each world, so the spread includes the luck of the training.

Related: [[Gluing Models with a Shared Prior]], [[Small Adversarial Cases for Relational Models]], [[Backlog F Families]]
