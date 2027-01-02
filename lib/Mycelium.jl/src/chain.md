#implementation

> A linear-Gaussian chain of $N$ variables smoothed in $O(\log N)$ batched steps instead of $2N$ messages one after the other: `smooth_chain` on arrays, also on a device,
> and `chain_schedule` for a tree with a long chain in it. Both are exact.

> Sources: [[Bibliography#^sarkka2021temporal|Särkkä & García-Fernández 2021]] (arXiv:1905.13002), who write filtering and smoothing as associative operators and evaluate them by parallel scans; the potential form and the messages below are derived here. code: `chain.jl`, `bench/chain_smoother.jl`; tests: `lib/Lenticulum.jl/test/chain_schedule.jl`; vault: [[Parallelism and Compilation]] §3.
>
> Bibliography: [[Bibliography#^sarkka2021temporal|Särkkä & García-Fernández 2021]]

## Theory

A chain is a product $\prod_k f_k(x_k,x_{k+1})$ of Gaussian potentials; the terms of a single variable belong to the potential on its left. Joining two neighbours,

$$
(f\otimes g)(x,z)=\int f(x,y)\,g(y,z)\,dy ,
$$

is associative, so the potentials can be joined in any order, for instance in a balanced tree. That is the operator of Särkkä and García-Fernández in another form:
they carry a conditional law and a likelihood, here it is one symmetric matrix per segment.

**One matrix.** Write the energy of a segment $i\dots k$ as $\tfrac12 v^\top E v$ with $v=(x_i,x_k,1)$. The last row and column hold $-h$ and twice the constant. Integrating out a variable
is then one Schur complement, which also updates $h$ and the constant ($+\log\det-d\log2\pi$). A join adds two such matrices and eliminates the shared variable.

**Up and down.** The way up joins pairs until one segment is left; closing its ends gives $\log Z$. On the way down every segment gets a message into its left and one into its
right end. A half passes them on to its sibling: the message through $f$ is $\int f(x,y)\,m(x)\,dx$. At the leaves these are the messages of belief propagation, so marginals, free energy, gradients and M-steps of the
library work as after any other schedule. No message is computed by a subtraction.

**When it works.** The pivot of a join is the precision of the shared variable given the two ends. It is positive definite if every transition has noise in all directions. On the way down the
left end is integrated out with only what is known from its left, so without a prior on $x_1$ the transition has to be invertible. Otherwise a pivot vanishes, and the
code throws. The tree schedule carries flat directions exactly ([[messages]]) and handles these cases. A noise covariance that is singular is refused as well.

## Implementation

- **Layout.** All segments of a level are one array with the segment as its *first* index. An elimination step is then a broadcast over whole slices, on a device $O(d\log N)$ kernels in all, and on the host a loop that vectorises over the segments for any $d$.
- **Blocks on the host.** The chain is cut into blocks of 64 segments with a tree each, and a tree over the blocks. The first version ran whole levels at once; copying slices with a stride of $N$ then took most of the time. Blocks are also what the threads take
  (`scheduler`); the result does not depend on it.
- **`chain_schedule`** looks for the longest path of variables of one dimension, joined by belief-propagation factors that have a `cluster_form` and two bidirectional edges, and leaves out variables that touch an observation; `ends` names the path. The tasks beside it are
  those of `tree_schedule`, before and after. A message that nothing informs is sent as `TrivialBelief`, as the tree schedule does, not as the rounding error of a zero.

## Measurements

`bench/chain_smoother.jl`, a Kalman model with a scalar observation per state, one thread, 2026-12-25, while test suites ran (so times vary by about 30 %, up to twofold):

| $N$ | $d$ | tree schedule (ms) | chain schedule (ms) | `smooth_chain` (ms) | sequential smoother on matrices (ms) |
|---|---|---|---|---|---|
| 100 | 2 | 17.6 | 3.5 | 0.21 | 0.21 |
| 1000 | 2 | 91.4 | 36.7 | 1.23 | 1.43 |
| 4000 | 2 | 517 | 237 | 11.3 | 10.4 |
| 1000 | 8 | 633 | 150 | 27.3 | 5.8 |
| 100 000 | 2 | – | – | 227 | 305 |
| 10 000 | 8 | – | – | 259 | 61 |

The means agree to $2\cdot10^{-15}$ in every row.

- On one thread there is no gain from the parallel form as such: at $d=2$ it equals a sequential smoother written on plain matrices, at $d=8$ it takes 4 to 5 times as long. It does more arithmetic, and it allocates about 50 KiB per variable at $d=8$.
- `chain_schedule` is 2 to 5 times faster than the tree schedule. What is left are the messages of the observations and the objects in the store.
- A model that is only a chain is therefore best given to `smooth_chain`: 75 times faster than the graph at $N=1000$, $d=2$.

**Threads and a GPU** (2026-12-25, `smooth_chain` in `Float32`, ms; RTX 3080; the CPU was busy with test suites; the script is not in the repository):

| $N$ | $d$ | 1 thread | 3 threads | GPU |
|---|---|---|---|---|
| 1000 | 2 | 0.6 | 0.7 | 4.6 |
| 100 000 | 2 | 89 | 40 | 9.5 |
| 1 000 000 | 2 | 1095 | 516 | 31 |
| 1000 | 8 | 7.4 | 4.4 | 11.9 |
| 10 000 | 8 | 75 | 30 | 20 |
| 100 000 | 8 | 883 | 355 | 73 |
| 2000 | 32 | 443 | 192 | 87 |

**Accuracy in `Float32`** (same day, against a smoother in `Float64`; $N=2000$, $d=8$, four observed coordinates). Largest error of a mean, in posterior standard deviations:

| noise of a transition, of an observation | `smooth_chain` | sequential, same potentials | sequential, covariance form |
|---|---|---|---|
| 0.3, 0.5 | $3\cdot10^{-4}$ | $2\cdot10^{-4}$ | $4\cdot10^{-6}$ |
| 0.01, 0.5 | $3\cdot10^{-3}$ | $2\cdot10^{-3}$ | $2\cdot10^{-5}$ |
| 0.001, 0.5 | $0.2$ | $0.2$ | $9\cdot10^{-5}$ |
| 0.3, 0.01 | $0.3$ | $0.3$ | $5\cdot10^{-6}$ |

The loss is that of the precision form, not of the tree: small noise makes large precisions that cancel. With small noise and $d=2$ the code sometimes throws instead, but not always. In `Float64` the error stayed below $10^{-8}$ in all cases.

## Limits

- `tree_schedule` is no remedy for small noise: it lost digits too, and called the result exact, until LP-130. `kalman_smoother` is one ([[kalman]]). When the scan of a `chain_schedule` gives its warning, the report is not `exact` either ([[rounding]]).
- In `Float32` small noise costs accuracy without a warning, see above: use `Float64` if a transition or an observation has a standard deviation far below that of the state. A tree over covariances (Särkkä and García-Fernández's own form) should not have this limit; not built.
- One dimension along the chain; exact observations (`DataFactor` on the chain's own variable) and pins are refused.
- `chain_schedule` computes on the host and refuses messages in device arrays. `smooth_chain` takes device arrays.
- ForwardDiff goes through both. Reverse mode does not, since the kernels write in place; `free_energy_gradient` does not need it.
- No filtering marginals (given the past only) from `smooth_chain`. After a `chain_schedule` sweep the messages to the right hold them.
- Nonlinear transitions would need an iteration around it (row I49).
