#theorem #algorithm #counterexample

> How wrong are the marginals if a loop is cut, or if messages are merged during an elimination? Each of the two has a bound of its own, computed from the approximate run, and the
> two add up. That the messages have converged says nothing about the error: a loop of three variables converges from every start to the belief $1/92$ where the probability is $0.43$.

> Sources: the bounds and the examples are worked out here. The view of a fixed point as an exact law of a tree is Wainwright, Jaakkola & Willsky, *Tree-Based Reparameterization Framework for Analysis of Sum-Product and Related Algorithms*, IEEE TIT 49(5), 2003. The expansion over loops follows the idea of Chertkov & Chernyak, *Loop Calculus in Statistical Physics and Information Science*, 2006, with a cut set in place of their sum over generalised loops. Projecting the message after every step of a filter is Boyen & Koller, *Tractable Inference for Complex Stochastic Processes*, UAI 1998; they bound the expected error by the mixing of the process, which is not used here. The cost of a merge is Runnalls (2007), [[Mixture Belief#^prop-merge|Mixture Belief]]. These papers were not searched for the bounds below, so nothing here is claimed to be new.
>
> Bibliography: [[Bibliography#^wainwright2003trp|Wainwright et al. 2003]] · [[Bibliography#^chertkov2006loop|Chertkov & Chernyak 2006]] · [[Bibliography#^boyen1998tractable|Boyen & Koller 1998]]
>
> code: `bench/elimination_error.jl`, `lean/Lenticulum/EliminationError.lean`
>
> Theory (CT-ML wiki): [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

Four kinds of statement are kept apart: **proved in Lean** (§1 to §4, each with its name), **hand argument** (§5), **measured** (§6), **expectation** (§7). Not reviewed.

## The graphs

- **Loops**: finitely many variables with finitely many values, any factor graph, potentials $\psi_f>0$. A set $C$ of factors is *cut*. For statements about the beliefs of belief propagation the factors
  outside $C$ form a forest.
- **Merging, factors close to 1**: finitely many variables with finitely many values, any graph, any order of elimination, tables $\ge0$.
- **Merging, messages that are measures**: this covers mixtures of Gaussians. One merge in any graph, or a merge after every step of a chain.

Not covered: potentials with zeros in a cut factor, continuous variables on a loop, and merges *inside* a loopy iteration, where the fixed point itself moves (but see the remark in §2).

## 1. One lemma for both

> [!theorem] two weights with a bounded ratio
> Let $w\ge0$ be a weight on a finite set with positive sum, and $m\,w\le w'\le M\,w$ with $0<m$. Then the normalised laws of $w$ and $w'$ differ on every event by at most
>
> $$
> \frac{\sqrt M-\sqrt m}{\sqrt M+\sqrt m}=\tanh\frac D4,\qquad D=\log\frac Mm .
> $$
>
> No smaller bound holds for all such weights.

^thm-tilt

In Lean: `tilt_sub_le`, `tilt_attained`; the form with $\tanh$ is a rewriting by hand.

## 2. Cutting loops

Replace every factor $f\in C$ by the product $\prod_{v\in f}u_{f\to v}(x_v)$ of one positive function for each of its variables. This is the *cut graph*. Its weight differs from the right one by the factor
$\prod_{f\in C}R_f$ with $R_f=\psi_f/\prod_vu_{f\to v}$. Let $D_f=\log(\max R_f/\min R_f)$.

> [!theorem] the error of a cut
> 1. For **any** positive functions $u$, every event has the same probability in the graph and in the cut graph up to $\tanh\bigl(\tfrac14\sum_{f\in C}D_f\bigr)$.
> 2. Let the $u_{f\to v}$ be the messages of a fixed point of belief propagation, and let the factors outside $C$ form a forest. Then the belief of every variable **is** its exact marginal in the cut graph.
> 3. So the beliefs of a fixed point have at most the error $\tanh\bigl(\tfrac14\sum_{f\in C}D_f\bigr)$.

^thm-cut

In Lean: `cut_error_le`, `varBeliefOf_eq_cut`, `fixedPoint_error_le` (the bound is written with the products of the $\max R_f$ and the $\min R_f$). The proof of 2 reads the messages of the cut factors as factors on single variables. They close no loop
(`isAcyclic_cut`), the same messages are a fixed point there (`isFixedPoint_cut`), and on a forest a fixed point is exact (`beliefs_eq_marginals`, [[Bethe Free Energy]]).

**What this says about convergence.** Being a fixed point fixes *which* law the beliefs belong to. How far that law is from the right one is the size of the $D_f$, which the equations of the fixed
point do not limit. And part 1 needs no convergence: after any number of sweeps one can cut with the messages at hand and compute the marginals of the forest exactly.

**Clusters** need no theorem of their own. Multiplying some factors into one gives another factor graph for the same law, and the theorem holds for it. If the clusters leave no loop, $C=\emptyset$ and the error is 0: that is exact elimination.

**Loop corrections.** Write $c_fR_f=1+r_f$ with any $c_f>0$, and let $q$ be the law of the cut graph. The exact weight is $q\prod_{f\in C}(1+r_f)=q\sum_{S\subseteq C}\prod_{f\in S}r_f$. The correction of order $k$ keeps the sets with
$|S|\le k$. Order $|C|$ is exact. Order 0 is $q$ itself: its marginals are the current beliefs of belief propagation if the messages are a fixed point and the other factors form a forest (part 2 above), and not in general.

> [!theorem] the error of a truncated correction
> Let $|r_f|\le\rho_f$ and let $T_k$ be the truncated sum. If $\mathbb E_qT_k>0$, the corrected probability of every event has at most the error
>
> $$
> \frac1{\mathbb E_q T_k}\sum_{S\subseteq C,\ |S|>k}\ \prod_{f\in S}\rho_f .
> $$

^thm-truncated

In Lean: `truncated_error_le`, `abs_prod_sub_truncated_le`, two steps that are put together by hand. The corrected numbers need not lie in $[0,1]$.

## 3. Merging

> [!theorem] merged messages, factors close to 1
> In an elimination (multiply tables, sum out variables, in any order) replace some messages by others within a factor $[e^{-\varepsilon_i},e^{\varepsilon_i}]$. Then the marginal that is read off at the end differs from the one without merging by at most
> $\tanh\bigl(\tfrac12\sum_i\varepsilon_i\bigr)$ on every event.

^thm-merged

In Lean: `Approx`, `Approx.bounds`, `merged_marginal_error_le`. For merged Gaussians no such factor exists, because the tails differ. There the change on events counts.

> [!theorem] merged messages, measures
> Let $\mu$ be a message and $\hat\mu$ its replacement, with $|\mu(A)-\hat\mu(A)|\le\delta$ for every event, and let the rest of the graph multiply it by a function with values in $[0,B]$. Then the probability of every event has at most the error $B\delta/\hat Z$, where $\hat Z$
> is the evidence that was computed. On a chain with a merge after every step,
>
> $$
> \text{error}\ \le\ \frac1{\hat Z}\sum_tB_t\,\delta_t ,
> $$
>
> where $\delta_t$ is the change by the merge at $t$ alone and $B_t$ the largest density of the later evidence, over the states at $t$.

^thm-measures

In Lean: `merge_error_le`, and `merge_chain`, `merge_chain_marginal` for the chain. All quantities belong to the approximate run, except $B_t$, for which an upper bound is needed.

**Both together.** If a graph is cut and the elimination of the cut graph is merged, the error is at most the sum of the two bounds (`loop_and_merge_error_le`). Neither term depends on the other approximation being small.

## 4. Local consistency says nothing about accuracy

> [!theorem] counterexamples
> 1. **Convergence from every start.** Three variables $\pm1$ in a triangle, with couplings $J=\tfrac12\log100$ and fields $\theta=\tfrac12\log\tfrac{91}{100}$. Flooding converges from every start to one fixed point. It gives $+1$ the belief $\tfrac1{92}$; the probability is more than $\tfrac25$.
> 2. **An error close to 1.** For every $\varepsilon>0$ there are three positive factors on two binary variables with a fixed point that gives a value at most the belief $\varepsilon$, although its probability is at least $1-\varepsilon$.
> 3. **Consistent beliefs of nothing.** Three binary variables, any two of them always different and each value with probability $\tfrac12$: these beliefs are locally consistent, and no joint law has them.
> 4. **A small merge.** For every $\varepsilon>0$ there is a message with two components, one of mass at most $\varepsilon$, and evidence after which the dropped component has at least the probability $1-\varepsilon$.

^thm-counterexamples

In Lean: `triangle_converges_to_wrong` (with `flood_converges_of_two_neighbours`, [[Loopy Message Passing]]), `three_factors_wrong`, `consistent_without_joint`, `prune_amplified`. The second example: with $\pi=(1-p,p)$, take the table with both marginals $\pi$ and correlation
$\tfrac25$, and divide it by $\pi\pi^\top$. Three such factors, times $\pi\pi^\top$ once, have the belief $\pi$. The joint law weighs the table three times, and for small $p$ the value of probability $p$ wins. The fourth shows that the factor $B/\hat Z$ in §3 cannot be left out.

## 5. Hand arguments, not in Lean

- **The fixed point of example 2 attracts.** At the fixed point a message changes its half log-odds by the correlation $\tfrac25$ times the change of what the factor hears, and a factor hears the messages of two others. So a round trip changes the messages by at most $\tfrac45$ of the largest change, to
  first order: flooding converges from every start near the fixed point.
- **Which factors to cut.** At a fixed point the $D_f$ do not depend on $C$. For factors on two variables the sum over $C$ is smallest if the rest is a spanning forest with the largest $\sum D_f$, which the greedy algorithm finds. For wider factors any forest gives a valid bound; the greedy one
  need not be the best.
- **$\delta$ from Runnalls' cost.** If two components of total weight $W$ are merged at the cost $c$ ([[Mixture Belief#^prop-merge|Mixture Belief]]), the relative entropy of the normalised pair is at most $c/W$. By Pinsker's inequality, which Mathlib does not have, $\delta\le\sqrt{Wc/2}$. So
  `reduce_mixture` could report a bound from numbers that it already computes.
- **A cheap $B_t$ for linear-Gaussian chains** (F63). Let $x_i=a_sx_{i-1}+b_s+\mathcal N(0,q_s)$ with independent switches of weights $p_s$, and $y_i=x_i+\mathcal N(0,r)$ for some of the $i>t$. Fix the later switches and the state after step $t$. Each observation, given the earlier ones, is Gaussian with a variance of at least
  $q_{s_i}+r$, so its density is at most $(2\pi(q_{s_i}+r))^{-1/2}$. Averaging over the switches gives $B_t\le\prod_{i>t}\sum_sp_s(2\pi(q_s+r))^{-1/2}$, the product over the observed $i$. The cost is linear in the length. It does not look at the values of the observations, so after surprising ones it is far above the evidence.
- **The plan computes the marginal.** `Approx` compares two runs of one elimination. That the run without merging gives the marginal is the distributive law; `loop_and_merge_error_le` takes it as a hypothesis.

## 6. Measured

`julia -t auto bench/elimination_error.jl`, 2027-01-02, Julia 1.13.4, fixed seeds. The script compared a bound with the true error 53041 times and found no violation (tolerance $10^{-8}$). For the discrete graphs the error is the largest over all variables, in total variation.

**Loops.** 100 random binary graphs per row, couplings of standard deviation $\beta$, fields of standard deviation $\tfrac12$. Entries: median error / median bound. *Adaptive* absorbs the loop of the cut factor with the largest $D_f$, *random* that of any cut factor, as long as no cluster has more than the given number of variables.

| graph | $\beta$ | propagation | order 1 | order 2 | clusters, adaptive | clusters, random | table entries: clusters, exact elimination |
|---|---|---|---|---|---|---|---|
| ring of 6 | 1 | 0.0015 / 0.10 | exact | exact | exact (6 variables) | exact | 64, 8 |
| ring of 6 | 2 | 0.020 / 0.21 | exact | exact | exact (6 variables) | exact | 64, 8 |
| $K_4$ | 0.5 | 0.020 / 0.41 | 0.0064 / 0.19 | 0.0007 / 0.008 | 0.0083 / 0.19 (3 variables) | 0.016 / 0.27 | 8, 16 |
| $K_4$ | 1 | 0.090 / 0.70 | 0.034 / 0.71 | 0.0084 / 0.076 | 0.036 / 0.38 (3 variables) | 0.067 / 0.50 | 8, 16 |
| $3\times3$ grid | 0.5 | 0.0075 / 0.40 | 0.0014 / 0.28 | 0.00013 / 0.026 | 0.0011 / 0.12 (6 variables) | 0.0027 / 0.19 | 64, 16 |
| $3\times3$ grid | 1 | 0.048 / 0.71 | 0.018 / 1.2 | 0.0036 / 0.27 | 0.0095 / 0.24 (6 variables) | 0.023 / 0.38 | 64, 16 |
| $3\times3$ grid | 2 | 0.16 / 0.97 | 0.095 / 3.5 | 0.061 / 1.5 | 0.040 / 0.47 (6 variables) | 0.066 / 0.71 | 64, 16 |

- **On these graphs exact elimination is the best method.** Clusters of factors need tables as large as elimination or larger, because they do not use the order. They are no substitute for a junction tree; they show what the bound does as a guide.
- **The bound is a usable guide, and loose.** Absorbing the largest $D_f$ first has a smaller median error than a random choice in every row for $K_4$ and the grid. But on the ring with $\beta=0.25$ the median bound is 0.024 and the median error $7\cdot10^{-7}$: the true error of one loop contains
  all its couplings, the bound only the range $D_f$ of one cut factor. That range depends on the coupling of the factor and, through the messages, on the fields and the other couplings.
- **Loop corrections can fail badly.** At $\beta=1$ on the grid the median error of order 2 is 0.0036 and the largest 16. The medians leave out the graphs with $\mathbb E_qT_k\le0$, where the correction is not defined: 11 of 100 for order 1 and 1 for order 2 on that row, 43 and 20 at $\beta=2$. The bound is above 1 in the bad cases.
- **Without convergence.** Within 1000 sweeps with damping 0.3 propagation did not converge on 26 of 100 grids at $\beta=2$. There the script checks part 1 of the theorem, for the cut graph with the messages at hand.
- **The examples of §4.** The triangle gives 0.01087 against 0.42975, from five random starts; the bound is 0.94. For the three factors at $p=0.001$ the belief is 0.001 and the probability 0.985. Flooding returns to this fixed point from 5% beside it. From uniform messages it goes to another one, with the belief 1.000.
  At $p=0.1$ the two beliefs are 0.10 and 0.92, and the probability is 0.51: both are wrong.

**Merging alone, a cut alone, both.** A ring of 6 variables with 5 values, 200 instances, entries $e^{\beta\xi}$ with standard normal $\xi$. Exact elimination carries 25 numbers, merged to $K$ classes; after the cut a message has 5, merged to $L$ classes. The marginal of each variable has an elimination of its own. Median error / median bound, each the largest over the variables:

| $\beta$ | $K$, $L$ | merging alone | cut alone | both |
|---|---|---|---|---|
| 0.3 | 5, 3 | 0.0033 / 0.15 | 0.0000021 / 0.23 | 0.0022 / 0.30 |
| 1 | 3, 2 | 0.081 / 0.77 | 0.0017 / 0.70 | 0.061 / 1.2 |
| 1 | 10, 4 | 0.014 / 0.21 | 0.0017 / 0.70 | 0.0088 / 0.80 |

In the median merging costs more than the loop here, also in the first and the last row, where the bound of the loop is the larger one. So the two bounds do not tell which approximation is the worse one.

**Gaussian components.** A switching chain of 8 steps (256 components), 100 instances, $K$ components kept per switch, the larger error of $P(s_T=1)$ and $P(x_T>0)$. *Surprising* evidence: the last observation is moved by 5. Equal Gaussians of one switch are joined before the first reduction. The first version of this table did not do that, and pruning lost mass by dropping copies (found by the review of the pull request).
Bounds above 1 say nothing; they are not clipped.

| evidence | method | $K$ | median error | largest error | median bound | median bound with Pinsker | median of the largest $B_t\hat\mu_t(1)/\hat Z$ | bound below ½ |
|---|---|---|---|---|---|---|---|---|
| typical | merge | 1 | 0.000029 | 0.0046 | 0.021 | 0.96 | 7.6 | 99 of 100 |
| typical | prune | 1 | 0.0053 | 0.10 | 2.5 | 2.5 | 14 | 23 |
| typical | merge | 4 | 0.000000094 | 0.000020 | 0.000042 | 0.033 | 7.6 | 100 |
| typical | prune | 4 | 0.0010 | 0.056 | 0.42 | 0.42 | 10 | 55 |
| surprising | merge | 1 | 0.000022 | 0.0046 | 4.3 | 350 | 9500 | 35 |
| surprising | prune | 1 | 0.00028 | 0.10 | 720 | 720 | 10000 | 8 |
| surprising | merge | 4 | 0.000000048 | 0.000068 | 0.037 | 35 | 10000 | 65 |
| surprising | prune | 4 | 0.000049 | 0.031 | 560 | 560 | 9100 | 17 |

- On these chains merging loses less than pruning at the same number of components, in the median and in the largest error and in the median bound, for 1, 2, 4 and 8 components. With the copies joined pruning does better than in the first version (at $K=4$ and typical evidence a median of 0.0010 instead of 0.0016), and the order
  stays the same. The two reductions are Runnalls' greedy pairs and the heaviest components; other rules and other chains were not tried.
- Surprising evidence makes the bound useless through $B/\hat Z$ in many cases, while the errors hardly change here. Example 4 of §4 shows that they can.
- $\delta$ is computed by the trapezoidal rule with steps of a twentieth of the smaller standard deviation, so these bounds hold up to its error, which was not bounded. $P(x_T>0)$ has an error below $10^{-10}$ per component at the point where it is checked. For $B_t$ the script adds up the largest density of each sequence of switches, which costs as much as the enumeration.

## 7. Expectations and open points

Not proved and not measured:

- For I55: a graph can report $\tanh(\tfrac14\sum_{f\in C}D_f)$ after any run at the cost of a few sweeps, and refuse if a requested accuracy is not reached. It would refuse often: the bound is far above the error in most rows.
- For F63 a cheap $B_t$ was found (§5), and choosing reductions by it was measured: it loses more answers than Runnalls' cost ([[Universal Approximation by Switching Quadratics]] §9). Missing is a cheap $B_t$ that uses the observations.
- A sharper bound for loops should multiply the couplings along each loop. With one binary loop the correction of order 1 is exact, so nothing is lost there; for several loops this is open here.
- Merges inside a loopy iteration, zeros in cut factors, larger graphs, and trees with Gaussian mixtures on several branches (a hand argument by one merge at a time should cover them) are not treated.

Related: [[Loopy Message Passing]], [[Bethe Free Energy]], [[Mixture Belief]], [[Switching Constraint Factors]], [[Universal Approximation by Switching Quadratics]], [[Formal Verification in Lean]]
