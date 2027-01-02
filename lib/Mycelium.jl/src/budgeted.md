#implementation

> `inference_methods` lists the methods that can answer a query on a graph, each with its predicted cost and memory and with a bound on its error if one is known. `budgeted_infer` chooses one under a budget. With
> `certified = true` the answer has a proved bound below the requested error, or it is an explicit refusal that names the smallest budget that would do. Graphs with continuous variables have no certificate. Feature I55, first part.
> The first version gave false certificates, found by a review (L-027, below); the proof as it stands now has not been reviewed.

> Sources: the bound for cut loops is [[Errors of Approximate Elimination]] (V128). The backward error of Cholesky is Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., 2002, theorems 10.3 and 10.4, quoted from memory and not looked up. Everything else is worked out here.
>
> code: `lib/Mycelium.jl/src/budgeted.jl`; tests: `lib/Mycelium.jl/test/budgeted.jl`; measurements: `bench/budgeted_inference.jl`
>
> Theory (CT-ML wiki): [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## What is certified

The error is the total variation between the returned and the true marginal of each queried variable by itself: the largest difference in the probability of any event. Two things give a bound.

| bound | methods | known |
|---|---|---|
| rounding of an exact computation | `:elimination` and `:cluster` on graphs of tables; `:tree_messages` on trees of `TableFactor`s, categorical `PriorFactor`s and observations | before the run |
| $\tanh(\tfrac14\sum_{f\in C}D_f)$ for the cut factors $C$, plus rounding | `:cut_messages` | before the run from the tables, after it also from the messages |

Nothing else does. `:messages`, the beliefs of a loopy schedule, has the status `:unknown` whether it converged or not, and so has `:sampling`, since no bound on the mixing time is known. A graph with continuous variables has an *estimate* from its conditioning, and an estimate is no certificate. The triangle of V128 is a test: flooding converges there to an answer that is wrong by 0.42.

`:cut_messages` uses part 1 of the theorem, which holds for any positive functions in place of a cut factor. So it needs no convergence, and its answer is not the belief of the schedule but the marginal of the cut graph, computed by elimination.
Two choices follow from that:

- **Constants are allowed.** With constants instead of messages $D_f$ is the range of the logarithms of the table. This gives the bound before the run. In the run each factor takes the messages or the constants, whichever has the smaller range, so the bound can only fall. On the triangle the constants win: $\tanh(\tfrac14\log100)=0.82$ against 0.94 at the fixed point.
- **Which factors are cut** is decided by a greedy forest of the largest ranges. In the run the planned cut is compared with the greedy one for the new ranges. Another cut is taken only if its bound is lower and its elimination costs no more, in operations and memory, than what was predicted: the budget was checked against the prediction.

A table with a zero cannot be cut. It is kept if the forest allows it, and otherwise the method does not apply. The Lean theorem `cut_error_le` assumes that **all** tables are positive. With zeros in a kept table the bound rests on `tilt_sub_le` instead, which asks only for a weight $w\ge0$ with positive sum and $m\,w\le w'\le M\,w$. Here $w$ is the weight of the cut graph and $w'$ the right one. They differ by $\prod_{f\in C}R_f$, which lies between $\prod m_f>0$ and $\prod M_f$, whatever the kept tables are. That step is by hand.

## Observed variables

A `DataFactor` or `InputFactor` on a discrete variable is substituted into the tables before anything is planned. The variable disappears from them, so an observation opens the loops through it and lowers the width.

## Elimination

The library had no elimination order. `_elimination_order` sums out the variable whose table is smallest next. `width` is the largest number of variables in a table, minus 1. That is an upper bound on the treewidth, which is not computed: finding it is NP-hard. Each queried variable has an elimination of its own.

`:cluster` is the existing cluster node over all factors. It enumerates the joint discrete states, so elimination beats it on tables; it is there for graphs with continuous variables.

## Rounding

*A proof by hand, for the discrete methods. Not in Lean, not reviewed.* It bounds the total variation between the exact marginal and the law of the **returned logarithms**, $e^{\ell_k}/\sum_je^{\ell_j}$ in exact arithmetic. Reading the probabilities off with `exp` rounds once more.

**Assumptions.** $u$ is the unit roundoff of the coarsest number type among the tables, and at least that of `Float64`.

- (A1) The law is the one of the numbers in the tables as `cluster_form` returns them, `-Inf` for zero. What a factor computed to get them is not covered.
- (A2) Sums and differences are rounded to nearest: $\mathrm{fl}(a\pm b)=(a\pm b)(1+\delta)$ with $|\delta|\le u$. This holds for subnormal numbers too. Converting a number has the same relative error.
- (A3) `exp` and `log` are right up to one unit in the last place. So their relative error is at most $2u$. Below the smallest normal number $\nu$ the absolute error of `exp` is at most $2u\nu$, and $\nu\le2^{-14}$ for every type here. This is what Julia's implementations aim at; it is not proved here.
- (A4) Nothing overflows. This follows from the bound itself: the code gives none unless it is at most $\tfrac18$, and then every size is below $1/(8u)$, far below the largest number of each type (for `Float16`, 256 against 65504).

**Sizes.** The size of a table is $s_f=\max|\log\psi_f|$ over its finite entries, for the whole table, also where an observation excludes an entry. Let $S=\sum_fs_f$ and $H=\sum_v\log K_v$. Sums of logarithms can cancel, so every error below is measured by **sums of sizes**, never by the size of a sum.

**Step 1, one $\log\sum\exp$.** `_lse` computes $m+\log\sum_i e^{x_i-m}$ with $m=\max x_i$, over $K$ numbers. Let $T=\sum_ie^{x_i-m}\in[1,K]$. To first order in $u$:

- The difference $x_i-m$ is wrong by $u|x_i-m|$. This changes the term by at most $u\,t\,e^{-t}\le u/e$ with $t=|x_i-m|$, *however large* $t$ is. All terms: $Ku/e$.
- `exp` adds $2u$ relative to each term, or, if the term is below the smallest normal number, at most $2^{-13}u$ absolute (the worst case is `Float16`): at most $2uT+2^{-13}uK$.
- Summing $K$ nonnegative numbers in any order adds at most $(K-1)uT$.
- Since $T\ge1$, the sum is right up to the relative error $(K/e+2+2^{-13}K+K-1)u\le(2K+1)u$.
- `log` adds $2u\log K$, and the last addition $u(|m|+\log K)$.

Together at most $u\,(|m|+2K+3\log K+2)$. A `-Inf` among the $x_i$ gives an exact zero, and only `-Inf` gives `-Inf`: the zeros of every message are the right ones. Errors of at most $E$ in the finite $x_i$ move the result by at most $E$, since $\log\sum\exp$ is monotone and commutes with adding a constant.

**Step 2, elimination.** Let $A=1+S+H$. Every partial sum that `_eliminate` forms is a sum of entries of different tables, and of $\log\sum\exp$ over eliminated variables, which adds at most $\log K_v$ to the size. So it is at most $S+H$ in size, and at most $A$ with the errors made so far (which are below 1). There are $n_f$ tables and $n_v$ variables.

| operation | how often | error, each |
|---|---|---|
| a table is converted to `Float64` | once per table | $us_f$, together $\le uA$ |
| a table or a message is added to the working array | each is used once: $\le n_f+n_v$ | $uA$ |
| $\log\sum\exp$ for a variable | $\le n_v$ | $u(A+2K_v+3\log K_v+2)$ |
| the normalisation $\ell_k=w_k-z$ | once | $2uA$; the error of $z$ is the same for all $k$ and drops out of the law |

Every message enters one later sum, so the errors of all steps add up along the way to the last array, by step 1. An entry of it is wrong by at most

$$
E_1=u\Bigl[(n_f+2n_v+3)\,A+\sum_v(2K_v+3\log K_v+2)\Bigr].
$$

**Step 3, higher orders.** The code takes $E=2E_1$ and gives no bound if $E>\tfrac18$. If $E\le\tfrac18$, the number of roundings $N$ that are composed along any path satisfies $Nu\le\tfrac1{16}$, so $(1+u)^N\le1.07$. A relative error $\rho\le\tfrac18$ of $T$ changes $\log T$ by at most $\rho/(1-\rho)\le1.15\,\rho$. The term $t\,e^{-t}$ becomes $t\,e^{-t(1-u)}\le1.001/e$ for every $u\le2^{-11}$. The product of these factors is below 2.

**Step 4, from logarithms to events.** If all entries of $\ell$ are right up to $E$ and a common constant, the two weights have a ratio in $[e^{-E},e^E]$ and the same zeros. By `tilt_sub_le` with $D=2E$ every event differs by at most $\tanh(E/2)\le E/2$. The code returns $E$.

**Messages on a tree** (`_tree_rounding`). The same steps with the operations of `factor_message(::TableFactor, …)` and `combine`. Messages are normalised on the way, so their sizes need an argument of their own:

- Let $S'$ sum the sizes of the tables behind a message and $H'$ the $\log K$ of the variables that were summed out behind it. A finite entry, not normalised, lies between $-S'$ and $S'+H'$. So two finite entries differ by at most $2S'+H'$. (Without zeros $2S'$ would do; with zeros the entries can sum over different numbers of states.) The largest entry of a normalised message on $K$ states lies between $-\log K$ and $0$, so its size is at most $2S'+H'+\log K$. A prior is sent as it is stored, with its size $s_f$.
- What meets at a factor comes from different parts of the tree, and through different variables. The partial sums are at most $2S+H$ in size. At a variable with $K$ states two messages are added at a time: at most $2S+H'+2\log K\le2S+2H$. So $L=1+2S+2H$ bounds all of them, with 1 for the errors made so far.
- At a variable with $d_v$ edges there are at most $d_v$ calls of `combine`, each with one addition and one subtraction that are not common to all states: $2d_vuL$.
- At a factor with $d_f$ edges and $N_f$ entries: one conversion, $d_f-1$ additions, a $\log\sum\exp$ over at most $N_f$ numbers, one normalisation: $u\,[(d_f+2)L+2N_f+3\log N_f+2]$.

Each factor and each variable sends one message towards the queried variable. The sum over all of them is $E_1$, and $E=2E_1$ as before. For other factor types, whose messages were not followed line by line, the method gives no bound.

**Enumeration** (`_enumeration_rounding`). `:cluster` adds the $n_f$ logarithms of each of the $\mathcal A$ joint states: an error of at most $u(n_f+1)(1+S)$ in each logarithm. Then it forms $q_a=e^{l_a-z}$, adds the $q_a$ of each state of the query, and takes logarithms. Here relative errors are averaged with the weights $q_a$:

- The difference $l_a-z$ costs $u\sum_aq_a|\log q_a|\le u\log\mathcal A$; the error of $z$ is common to all. `exp` costs $2u$, and underflow less than $u\mathcal A$ in all.
- Summing nonnegative numbers costs at most $u\mathcal A$ relative.
- The marginal $p_k$ goes through `log` and two subtractions: at most $4u\sum_kp_k|\log p_k|+2u\le4u\log\mathcal A+2u$.

If a law changes by relative errors $\varepsilon_a$, its total variation changes by at most $\sum_aq_a|\varepsilon_a|$ to first order. So $E_1=u\,[(n_f+1)(1+S)+2\mathcal A+6\log\mathcal A+8]$ and $E=2E_1$.

**Cut loops.** The elimination of the cut graph has the bound of step 2, with the sizes of the messages in place of those of the cut tables. The range $D_f$ of $\log\psi_f-\sum_vu_v$ is computed by $d_f$ subtractions, and is rounded up by $4u(d_f+2)(s_f+\sum_v\max|u_v|)$, `_range_above`. The two errors add up by the triangle inequality.

**How loose it is.** Large tables that cancel get no bound or a large one, also when the answer happens to be right. That is the price of not looking at the cancellation.

## Conditioning

**An estimate, not a certificate.** With continuous variables `:cluster` reports in its check how badly conditioned the solve is. Let $J$ be the joint precision of one discrete state, $n\times n$, $D$ its diagonal to the power $-\tfrac12$, and $\lambda$ the smallest eigenvalue of $DJD$. Cholesky solves exactly with some $J+\Delta J$, and $|\Delta J_{ij}|\le\frac{\gamma}{1-\gamma}\sqrt{J_{ii}J_{jj}}$ with $\gamma=\frac{(3n+1)u}{1-(3n+1)u}$. So

$$
\lVert J^{-1/2}\,\Delta J\,J^{-1/2}\rVert\le\frac{n\gamma}{(1-\gamma)\,\lambda} .
$$

With $\varepsilon$ four times that, a margin for the inverse that is reported as the covariance, $r=\varepsilon/(1-\varepsilon)$, mean $m$ and Pinsker's inequality, the estimate is $\tfrac r2\sqrt{n+m^\top Jm}$, averaged over the discrete states.

It leaves out the rounding while $J$, the linear terms and the log-weights of the states are formed, where large terms can cancel, the conversion of a Gaussian prior to its mean and covariance, and the error of $\lambda$ itself. A bound would need all of them, with the sizes of the terms accumulated.

## The choice

1. Methods whose bound before the run is at most the requested error and that fit: the cheapest.
2. With `certified = true`, `:cut_messages`, whose bound the run can lower, if it fits.
3. With `certified = false`, the first that fits, exact methods first.
4. Otherwise an `InferenceRefusal`. `sufficient` holds the budgets that would do, `possible` the method that only a run can decide. Both are empty if no budget helps, for example if the requested error is below the rounding.

`Inf` is no bound, also when the requested error is `Inf`.

An answer and a refusal are different types, so code that reads `marginals` from a refusal fails.

## Measured

`julia --project=bench bench/budgeted_inference.jl`, 2027-01-02, one machine with 4 cores, one thread, Julia 1.13.4. Run in the test environment of Mycelium, not in `bench/`.

**Cost.** One operation is meant to be one entry of a large table. The three fixed costs (per message, per variable summed out, per joint state) were fitted by hand to this same script, so the table shows how well the model fits, not how it does on other graphs. Chains, rings and grids up to 64 variables with 2, 4 and 8 states:

| method | ns per operation: median | smallest | largest | graphs |
|---|---|---|---|---|
| `:elimination` | 12 | 3.8 | 33 | 24 |
| `:tree_messages` | 6.8 | 6.1 | 11 | 9 |
| `:cluster` | 9.9 | 9.4 | 20 | 6 |
| `:cut_messages` | 7.0 | 5.9 | 13 | 18 |
| `:messages` | 6.6 | 5.3 | 13 | 27 |

- The number of operations of an elimination is predicted exactly, because the run replays the order (a test). In seconds the prediction is less exact: one elimination costs up to 9 times as much per operation as another (33 ns with small tables, 3.8 ns with large ones). An earlier run on the same kind of machine was slower by a factor of about 1.6 throughout.
- Flooding stopped after 22% to 34% of the 50 sweeps that the prediction assumes.
- On the 12 graphs with more than one certified method the cheapest by prediction was also the fastest.
- **Planning is not free and not in the cost:** 1.5 ms in the median and 9.4 ms at most, more than the run itself on most of these graphs.

**Memory.** The prediction is the largest number of bytes in live numbers. The peak of the process was not measured. Elimination *allocates* 21 times that in total in the median (2.8 to 93 times): arrays have headers, and every step makes new ones.

**How often a cut is certified.** 100 random binary graphs per row, couplings of scale $\beta$, all variables queried, requested error 0.1:

| graph | $\beta$ | certified before the run | after it | bound / error, median |
|---|---|---|---|---|
| ring of 6 | 0.1 | 100% | 100% | $3.0\cdot10^{7}$ |
| ring of 6 | 0.3 | 82% | 100% | $1.6\cdot10^{5}$ |
| ring of 6 | 1 | 5% | 69% | $3.0\cdot10^{3}$ |
| $3\times3$ grid | 0.1 | 23% | 98% | $3.1\cdot10^{4}$ |
| $3\times3$ grid | 0.3 | 0% | 37% | $1.5\cdot10^{3}$ |
| $3\times3$ grid | 1 | 0% | 0% | 170 |

So messages make the bound much better than the tables alone, and it stays far above the error. On all these graphs elimination is cheaper and exact; the cut is of use only where the width is large and the couplings are weak.

## Review L-027 (Codex, run again by Claude, 2027-01-02)

All six findings on the first version were right. Their tests are in "review L-027: no false certificate" and the two testsets on number types.

| finding | what was done |
|---|---|
| 1. A switch beside a Gaussian got a wrong answer with a certificate: the bound used the size of the sum of the log-weights, and large ones cancel | No certificate with continuous variables any more. Accumulating the sizes of the log-weights would have closed this case, but not the same mistake in the linear terms and the precision. The discrete bounds now carry the size of each table |
| 2. With `BigFloat` of 2048 bits the certified error was 0 | Came from the same bound, which is gone. The discrete bounds take at least the unit roundoff of `Float64` |
| 3. `error = Inf` took "no bound" for a proved one | A bound has to be finite |
| 4. The cut of the run could cost more than the budget that was checked | Another cut is taken only if it costs no more than predicted |
| 5. The predicted memory left out arrays that are alive | It counts the given tables, working arrays and marginals; for an elimination the prediction equals the count of the run (a test) |
| 6. The theorem in Lean assumes positive tables, the code allowed zeros in kept ones | The bound rests on `tilt_sub_le`, stated above; a test with a zero in a kept table |

While the proof was written out, two more gaps of the same kind were closed: the bound for messages on a tree left out that two normalised messages each can add $\log K_v$, and it was given to every factor that declares exact messages, not only to those whose code the argument follows. No wrong answer was found for either.

## What it does not do

- **A graph with continuous variables is not certified**, by any method, not even for its discrete variables. The messages of a tree and the cluster are exact in exact arithmetic, but [[rounding]] and the conditioning above only estimate what is lost, and an estimate is no certificate.
- **Clusters of parts of the graph**, which leave a tree, are not tried; neither are loop corrections, other elimination orders, or an elimination that shares work between queries.
- Graphs with both discrete and continuous variables have no cost for messages (`Inf`), because mixtures can grow. Only a budget without a limit admits them.
- Sampling runs on tables without zeros only.
- The budget is checked against the prediction. A run is not stopped when it takes longer.
- Plates are refused, except by `:messages`. Derivatives are not supported: tables are read as `Float64`.
