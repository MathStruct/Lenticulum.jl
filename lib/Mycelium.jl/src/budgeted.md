#implementation

> `inference_methods` lists the methods that can answer a query on a graph, each with its predicted cost and memory and with a bound on its error if one is known. `budgeted_infer` chooses one under a budget. With
> `certified = true` the answer has a proved bound below the requested error, or it is an explicit refusal that names the smallest budget that would do. Feature I55, first part. Not reviewed.

> Sources: the bound for cut loops is [[Errors of Approximate Elimination]] (V128). The backward error of Cholesky is Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., 2002, theorems 10.3 and 10.4, quoted from memory and not looked up. Everything else is worked out here.
>
> code: `lib/Mycelium.jl/src/budgeted.jl`; tests: `lib/Mycelium.jl/test/budgeted.jl`; measurements: `bench/budgeted_inference.jl`
>
> Theory (CT-ML wiki): [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## What is certified

The error is the total variation between the returned and the true marginal of each queried variable by itself: the largest difference in the probability of any event. Three things give a bound.

| bound | methods | known |
|---|---|---|
| rounding of an exact computation | `:elimination`, `:tree_messages` and `:cluster` on graphs of tables | before the run |
| $\tanh(\tfrac14\sum_{f\in C}D_f)$ for the cut factors $C$, plus rounding | `:cut_messages` | before the run from the tables, after it also from the messages |
| conditioning of the joint precision | `:cluster` with continuous variables | after the run |

Nothing else does. `:messages`, the beliefs of a loopy schedule, has the status `:unknown` whether it converged or not, and so has `:sampling`, since no bound on the mixing time is known. The triangle of V128 is a test: flooding converges there to an answer that is wrong by 0.42.

`:cut_messages` uses part 1 of the theorem, which holds for any positive functions in place of a cut factor. So it needs no convergence, and its answer is not the belief of the schedule but the marginal of the cut graph, computed by elimination.
Two choices follow from that:

- **Constants are allowed.** With constants instead of messages $D_f$ is the range of the logarithms of the table. This gives the bound before the run. In the run each factor takes the messages or the constants, whichever has the smaller range, so the bound can only fall. On the triangle the constants win: $\tanh(\tfrac14\log100)=0.82$ against 0.94 at the fixed point.
- **Which factors are cut** is decided by a greedy forest of the largest ranges. In the run the cut chosen before is compared with the new one, since for factors on more than two variables the greedy one need not be the best.

A table with a zero cannot be cut. It is kept if the forest allows it, and otherwise the method does not apply.

## Observed variables

A `DataFactor` or `InputFactor` on a discrete variable is substituted into the tables before anything is planned. The variable disappears from them, so an observation opens the loops through it and lowers the width.

## Elimination

The library had no elimination order. `_elimination_order` sums out the variable whose table is smallest next. `width` is the largest number of variables in a table, minus 1. That is an upper bound on the treewidth, which is not computed: finding it is NP-hard. Each queried variable has an elimination of its own.

`:cluster` is the existing cluster node over all factors. It enumerates the joint discrete states, so elimination beats it on tables; it is there for graphs with continuous variables.

## Rounding

*A hand argument, to first order.* All computations on tables are in logarithms. Let $L$ bound the magnitude of every partial sum: the sum over the factors of the largest finite $|\log\psi_f|$, plus $\sum_v\log K_v$. An addition then has at most the error $u(1+L)$, with the unit roundoff $u$.
A $\log\sum\exp$ over $K$ numbers adds at most about $(K+4)u(1+L)$. In an elimination every table and every message is used once, so the errors add up to at most $E=2u(1+L)N$ with $N$ the number of these steps, counted generously. An entry that is wrong by a factor in $[e^{-E},e^E]$ changes an event by at most $\tanh(E/2)$ ([[Errors of Approximate Elimination#^thm-merged|the theorem on merged messages]]).
The code returns $E$. Tables of `Float32` get the $u$ of `Float32`, also in `:elimination`, which computes in `Float64`.

## Conditioning

*A hand argument.* Let $J$ be the joint precision of one discrete state, $n\times n$, $D$ its diagonal to the power $-\tfrac12$, and $\lambda$ the smallest eigenvalue of $DJD$. Cholesky solves exactly with some $J+\Delta J$, and $|\Delta J_{ij}|\le\frac{\gamma}{1-\gamma}\sqrt{J_{ii}J_{jj}}$ with $\gamma=\frac{(3n+1)u}{1-(3n+1)u}$. So

$$
\lVert J^{-1/2}\,\Delta J\,J^{-1/2}\rVert\le\varepsilon,\qquad \varepsilon=\frac{4\,n\gamma}{(1-\gamma)\,\lambda} .
$$

The factor 4 is a margin for the inverse that is reported as the covariance. The scaling matters: units of the variables do not change $\lambda$. With $r=\varepsilon/(1-\varepsilon)$, mean $m$ and Pinsker's inequality the two Gaussians differ by at most $\tfrac r2\sqrt{n+m^\top Jm}$ on every event.
With switches the log-weight of each state has an error of its own, from $\tfrac12m^\top Jm$, $\tfrac12\log\det J$ and the sums. The largest of these is added.

**What is assumed:** $J$ and the linear terms are taken as they were computed. Rounding while they are formed, for instance with a badly conditioned noise covariance $Q$, is not in the bound. The check says so in `assumptions`. A singular precision has no bound.

## The choice

1. Methods whose bound before the run is at most the requested error and that fit: the cheapest.
2. With `certified = true`, the one method of the graph whose bound comes from its run, if it fits.
3. With `certified = false`, the first that fits, exact methods first.
4. Otherwise an `InferenceRefusal`. `sufficient` holds the budgets that would do, `possible` the method that only a run can decide. Both are empty if no budget helps, for example if the requested error is below the rounding.

An answer and a refusal are different types, so code that reads `marginals` from a refusal fails.

## Measured

`julia --project=bench bench/budgeted_inference.jl`, 2027-01-02, one machine with 4 cores, one thread, Julia 1.13.4. Run in the test environment of Mycelium, not in `bench/`.

**Cost.** One operation is meant to be one entry of a large table. The three fixed costs (per message, per variable summed out, per joint state) were fitted by hand to this same script, so the table shows how well the model fits, not how it does on other graphs. Chains, rings and grids up to 64 variables with 2, 4 and 8 states:

| method | ns per operation: median | smallest | largest | graphs |
|---|---|---|---|---|
| `:elimination` | 18 | 6.4 | 52 | 24 |
| `:tree_messages` | 10 | 5.8 | 11 | 9 |
| `:cluster` | 17 | 14 | 27 | 6 |
| `:cut_messages` | 11 | 9.7 | 13 | 18 |
| `:messages` | 11 | 8.7 | 13 | 27 |

- The number of operations of an elimination is predicted exactly, because the run replays the order (a test). In seconds the prediction is less exact: one elimination costs up to 8 times as much per operation as another (52 ns with small tables, 6.4 ns with large ones).
- Flooding stopped after 22% to 34% of the 50 sweeps that the prediction assumes.
- On the 12 graphs with more than one certified method the cheapest by prediction was also the fastest.
- **Planning is not free and not in the cost:** 2.8 ms in the median and 11 ms at most, more than the run itself on most of these graphs.

**Memory.** The prediction is the largest number of bytes in live numbers. The peak of the process was not measured. Elimination *allocates* 22 times that in total in the median (2.8 to 96 times): arrays have headers, and every step makes new ones.

**How often a cut is certified.** 100 random binary graphs per row, couplings of scale $\beta$, all variables queried, requested error 0.1:

| graph | $\beta$ | certified before the run | after it | bound / error, median |
|---|---|---|---|---|
| ring of 6 | 0.1 | 100% | 100% | $3.0\cdot10^{7}$ |
| ring of 6 | 0.3 | 82% | 100% | $1.6\cdot10^{5}$ |
| ring of 6 | 1 | 5% | 69% | $3.0\cdot10^{3}$ |
| $3\times3$ grid | 0.1 | 23% | 100% | $2.8\cdot10^{4}$ |
| $3\times3$ grid | 0.3 | 0% | 48% | $1.5\cdot10^{3}$ |
| $3\times3$ grid | 1 | 0% | 1% | 210 |

So messages make the bound much better than the tables alone, and it stays far above the error. On all these graphs elimination is cheaper and exact; the cut is of use only where the width is large and the couplings are weak.

## What it does not do

- **A tree with continuous variables is not certified.** Its messages are exact in exact arithmetic, but [[rounding]] only estimates what they lose to rounding, and an estimate is no certificate. Only `:cluster` certifies, at a cost of $n^3$.
- **Clusters of parts of the graph**, which leave a tree, are not tried; neither are loop corrections, other elimination orders, or an elimination that shares work between queries.
- Graphs with both discrete and continuous variables have no cost for messages (`Inf`), because mixtures can grow. Only a budget without a limit admits them.
- Sampling runs on tables without zeros only.
- The budget is checked against the prediction. A run is not stopped when it takes longer.
- Plates are refused, except by `:messages`. Derivatives are not supported: tables are read as `Float64`.
