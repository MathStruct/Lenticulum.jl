#overview #comparison

> Sixteen small experiments on what survives composition and edits: relations turned into kernels, scalarisations
> moved across an expectation, weighted potentials, solvers for owned objectives, Gibbs
> blocks, curvature bounds, gain bounds for sweeps, the repair of a certificate, consensus ADMM, elimination with switches, the training of one appended factor, a bound for cuts in its backward pass, readouts under added states and sensors, the curvature of soft switches, coordinates for a learned precision, and splitting branches. They test the claims of
> [[RQ-010 Composing Solver Guarantees|RQ-010]] and [[RQ-012 Reusing Guarantees After Graph Edits|RQ-012]] to [[RQ-016 Choosing Solvers for Owned Objectives|RQ-016]] on small cases. Only §7, §11 and §13 run the library.

> Sources: original to this vault; code: `bench/relation_kernels.jl`, `bench/scalarisation_order.jl`,
> `bench/potential_wiring.jl`, `bench/owned_solvers.jl`, `bench/sampler_composition.jl`,
> `bench/curvature_wiring.jl`, `bench/gain_bounds.jl`, `bench/gain_repair.jl`,
> `bench/consensus_admm.jl`, `bench/switching_elimination.jl`, `bench/appended_factor.jl`, `bench/backward_cut.jl`, `bench/latent_edits.jl`, `bench/switch_curvature.jl`, `bench/precision_parameters.jl`, `bench/branch_splitting.jl`

Each script needs only Julia's standard library (`julia bench/<name>.jl`; `bench/gain_bounds.jl`, `bench/appended_factor.jl` and `bench/latent_edits.jl` need `--project=bench`), stops when a checked statement
fails, and runs at small size in `bench/smoke.jl`. The numbers are from 2026-12-24, Julia 1.13.4.

## 1. Relations to kernels (G13)

Let $K(R)$ give every answer of an input the same mass. All 150,363 composable pairs of total relations
on sets of sizes 1 to 3:

| pairs | number | $K(R)K(S)\ne K(R\circ S)$ |
|---|---|---|
| all | 150,363 | 111,661 |
| $R$ a map | 15,328 | 0 |
| only $S$ a map | 13,310 | 3,384 |
| both of constant out-degree | 5,723 | 1,026 |
| both of constant out- and in-degree | 259 | 36 |
| both affine over cyclic groups | 386 | 0 |

The support is right in every pair. Regular fibres are not enough: on $\mathbb Z/3$ relate $x$ to $x$ and
$x+1$. Every row and column has two entries, the relation composed with itself is everything, and the
product of the kernels has rows $(1/4,1/2,1/4)$ up to order. Affine relations do work, with a proof in
[[RQ-014 From Relations to Statistical Games|RQ-014]]. The tensor product is preserved in all 196 pairs of sizes 1 and 2; size 3 was not checked.

**Inversions.** The Bayes inversions of $K(R)$ and $K(S)$ compose to that of $K(R)K(S)$ at every observation
with positive evidence (1,088,685 checked, under three priors; 212,309 observations without evidence
have no inversion). Under a uniform prior, the inversions of $K(R)K(S)$ and $K(R\circ S)$ agree in 5,625
of the 111,661 pairs whose kernels differ. Comparing backward answers alone misses those.

## 2. Scalarisation and expectation (G14)

Action A costs 0 or 2 fairly, B costs $6/5$, and each outcome is refined into two leaves with costs
$c\pm\delta$. The scalarisation is $\sigma(z)=z^2$.

| $\sigma$ applied | A, $\delta=0$ | B, $\delta=0$ | A, $\delta=1/2$ | B, $\delta=1/2$ | prefers |
|---|---|---|---|---|---|
| at the leaves | 2 | 36/25 | 9/4 | 169/100 | B |
| between the chance stages | 2 | 36/25 | 2 | 36/25 | B |
| at the root | 1 | 36/25 | 1 | 36/25 | A |

With exact copies the middle placement has no error, so the row's tree alone does not test it; the spread
$\delta=1/2$ was added for that. The gaps are variances and add by the law of total variance. The
message (mean, second moment) gives the leaves' values under both groupings. With the identity
nothing changes. Over 4,410 fair lotteries against a sure cost, the preferred action reverses in
155. The sufficient condition (error below half the action gap) holds in 3,546, none of them reversed.

## 3. Weighted potentials under edits (G12)

`bench/potential_wiring.jl` keeps the weights along a spanning forest. The triangle has a potential with ratios
$2,3,1/6$, loses it with $1/5$ (it returns the cycle, with product $6/5$), and regains it when that
edge is removed or restored. Changing a forest edge instead is found as well.

Parallel interactions have to be summed first. $(2,1)$ and $(1,2)$ disagree but sum to $(3,3)$, which has a
potential. $(1,1)$ and $(-2,1)$ sum to $(-1,2)$, which has none.

Over 18,000 random edits on 3, 5 and 8 players the verdict agrees every time with the exact rank of the linear
system for the weights. Every accepted $w$ passes the dense symmetry condition; every returned cycle has a
product other than 1. Edges visited, kept forest against a rebuild after each edit: 17,926 to 17,201 (3
players), 25,413 to 42,373 (5), 25,105 to 53,861 (8). These are counts, not times, and the scan for edges that
reconnect a split tree is not in them.

## 4. Solvers for owned objectives (G15)

On $[-1,1]^n$, at most 2,000 evaluations of the field for every method (a run stops once its norm exceeds $10^{100}$); the distance to the equilibrium:

| game | $\eta$ | descent | projected | extragradient |
|---|---|---|---|---|
| saddle $xy$ | 0.1 | leaves the box | 1.0 | 3.9e-3 |
| | 0.5 | leaves the box | 1.1 | 4.6e-46 |
| saddle, $\mu=0.1$ | 0.01 | 8.4e-2 | 8.4e-2 | 2.0e-1 |
| | 0.1 | 2.7e-5 | 2.7e-5 | 1.5e-7 |
| | 0.5 | leaves the box | 1.1 | 1.1e-79 |
| G12's loop, $\mu=0.69$ | 0.1 | 1.9e-70 | 1.9e-70 | 1.1e-32 |
| | 0.9 | 0 | 0 | **1.7** |

- The projected step keeps its proved factor whenever $\eta<2\mu/L^2$ (asserted at every step). The
  loop has no weighted potential and is solved all the same: losing the potential is not divergence.
- No method is best everywhere. At equal evaluations extragradient loses to the plain step on the strongly
  monotone loop, and at $\eta=0.9>1/L=0.68$ it does not converge there although the plain step does.
- For $J=-x^2$ at 0 the residual is 0 and the regret 1.
- For the leader and follower of [[Objectives and Owners in Statistical Games]] §3, backward induction gives
  $(1/2,1/2)$ and the simultaneous game $(1,1)$. The leader's solution has regret $1/4$ in the
  simultaneous game: a test for the one rejects the right answer to the other.

## 5. Gibbs blocks after an edit (I44)

Two binary variables with weights $(4,1,1,4)$; then the likelihood of $x_1$ is multiplied by $(9,1)$.
$\kappa$ is the largest total variation distance between two rows.

| kernel, after the edit | invariant | $\kappa$ | error of its stationary law | steps to 0.01 | bound |
|---|---|---|---|---|---|
| fresh sweep | yes | 0.28 | 0 | 3 | 4 |
| fresh $x_1$ block, cached $x_2$ block | yes | 0.28 | 0 | 3 | 4 |
| cached $x_1$ block, fresh $x_2$ block | no | 0.60 | 0.4 | 5 | 10 |
| cached sweep | no | 0.60 | 0.4 | 5 | 10 |
| cached independent refresh | no | 0 | 0.4 | 1 | 1 |
| identity | yes | 1 | no unique law | – | – |

The edit does not touch $p(x_2\mid x_1)$, so only the $x_1$ block has to be rebuilt; this held in all 486
edits with weights 1 to 3, and the cached $x_1$ block was wrong in all of them. For a cached kernel $K$ with
$\kappa(K)<1$ and stationary law $\nu$,
$\mathrm{TV}(\pi',\nu)\le\mathrm{TV}(\pi',\pi'K)/(1-\kappa(K))$: this is the residual bound of
[[RQ-012 Reusing Guarantees After Graph Edits|RQ-012]] for laws. It held in 1,458 checks, with equality in some. Each block alone has
$\kappa=1$, while the sweep of both contracts. With coupling weights $(64,1,1,64)$, $\kappa=63/65$: 64 steps, bound 148.

## 6. Curvature bounds under edits (I39)

Chains and grids of links with curvature between integers $m_i$ and $\ell_i$, so $M\preceq\nabla^2E\preceq L$ exactly.

- **Nullspace.** The components of the wiring without an anchor or a clamp give the nullity of $M$ in all ten cases (chain of 20
  and $5\times5$ grid; anchor inserted, removed, a coordinate clamped, a link with $m=0$), as do the exact rank and the
  eigenvalues. A lower bound kept from before the anchor's removal is rejected by exact elimination.
- **Rate.** The largest ratio of the metric step over 500 pairs is $0.779$ on the chain, where the bound is $0.875$, and $0.738$ on the grid, where it is $0.823$.
  The bound $1-\min_i m_i/\ell_i=0.875$ needs no matrix at all ([[Compositional Inference and Optimisation]] §4). It says nothing once
  one $m_i$ is 0, although $M$ can still be positive definite, as on the grid.
- **Diagonal metric.** The diagonal of $L$ does not dominate $L$ (it is short by a factor 2). The row sums of $|L|$ do, with bounds $0.9995$ and $0.9989$.

Steps and time to a relative error of $10^{-8}$, one anchor, one machine:

| variables | factorising $L$ | metric step | diagonal step | Newton |
|---|---|---|---|---|
| 100 | 0.04 ms | 19 steps, 0.1 ms | more than 20,000 | 5 steps, 0.3 ms |
| 900 | 0.63 ms | 30 steps, 1.7 ms | more than 20,000 | 7 steps, 6.0 ms |
| 3,600 | 2.4 ms | 44 steps, 14 ms | more than 20,000 | 7 steps, 30 ms |

The metric step factorises once and Newton at every step. The times include the factorisations.

## 7. Gain bounds for a sweep (I41)

A weight vector $w>0$ with $Kw\le qw$, $q<1$, for the gains $K$ of the single updates certifies flooding **and** every sequential order
([[Compositional Inference and Optimisation]] §6). Of 3,000 random rational maps with 2 to 6 coordinates:

| sweep | certified | undecided, converges | undecided, spectral radius at least 1 |
|---|---|---|---|
| flooding | 2,276 | 365 | 359 |
| sequential | 2,276 | 365 | 359 |

No certified map has a radius of 1 or more. Radius 1 need not mean divergence: for $T=\begin{pmatrix}0&1\\1&0\end{pmatrix}$ flooding alternates, while the sequential sweep is at a fixed point after one sweep. The equal columns are a coincidence: in 61 maps only flooding converges, and in 61 others only the
sequential sweep. The gain matrix of the composed sequential sweep certifies 210 of the undecided ones, since it sees some cancellations. For the
cancellation matrix of RQ-010, flooding reaches the answer in two sweeps while the sequential sweep has radius $0.806$.

Mycelium's sweeps, precisions at their fixed point, where the linear terms follow a linear map:

| graph | sweep | spectral radius | certified $q$ | largest ratio measured |
|---|---|---|---|---|
| divider, $R=(2,3)$ | flooding | 0.9347 | 0.9871 | 0.9765 |
| | sequential | 0.8736 | 0.9722 with flooding's $w$ | 0.9231 |
| divider, $R=(2,2)$ | flooding | 0.99984 | 0.99996 | 0.99992 |
| four variables, factors of three | flooding | 1.1547 | undecided | – |

On the divider the gain matrix has the same radius as the map, so taking absolute values loses nothing there. The radii agree with [[Composing Optimisers]] §4.
The residual bound $\|x-Tx\|_w/(1-q)$ held at every step but was up to about 80 times too large for $R=(2,3)$. The factorwise certificate of
[[Loopy Message Passing]] agrees in all three cases, and needs only the factors, not a sweep or its fixed point.

## 8. Repairing a certificate after an edit (I43)

Scalar variables, proper priors, links $\tfrac w2(x_u-cx_v-r)^2$. The certificate is the vector $d$ of [[Loopy Message Passing#^thm-factorwise]];
the inequality of a variable reads the links at that variable only. After every edit, the inequalities that were not read again were
equal to a full rebuild bit for bit. "Evaluated" counts evaluations of an inequality when $1-q$ may halve (two for a visit that raises $d$); messages are counted until all means stay
within $10^{-8}$ of a dense solve, relative to the largest mean:

| graph | edit | evaluated | $q$ after | messages, warm | messages, fresh |
|---|---|---|---|---|---|
| $14\times14$ grid, weak priors | append a leaf | 2 (of 197 rows) | 0.977 | 74,117 | 109,673 |
| | close a long loop | 2 | 0.980 | 66,767 | 110,299 |
| | weight shared by 4 links | 76 | 0.990 | 79,996 | 111,667 |
| | weight of all others | 210 | 0.995 | 216,834 | 197,925 |
| same, strong priors | append a leaf | 2 (of 197 rows) | 0.657 | 3,706 | 9,314 |
| | weight of all others | 197 | 0.776 | 14,638 | 13,398 |
| binary tree of 255, weak priors | append a leaf | 2 (of 256 rows) | 0.981 | 256 | 2,863 |
| | close a long loop | 4 | 0.990 | 678 | 5,513 |

- **The certificate stays local, the messages do not.** On the grids the queue computed all messages again after every edit, or all but one (changes below $10^{-12}$ are not passed on). On the tree
  the appended leaf's own mean took 3 messages, all means 256. This is what this queue does, not a lower bound.
- **Warm starts can lose.** After the change of the weight of nearly all links, fresh messages were cheaper on all three graphs.
- **Keeping $q$ is expensive, relaxing it accumulates.** Repairing to the old $q$ took 2,066 evaluations for the weight of four links on the weak grid, against 76. But
  relaxed bounds drift: on the tree $q$ reached $0.9988$ before the last edits were undone.
- **Every edit has to be checked, deletions too.** A shared weight touches the rows of all its links. Removing a link also removes its share of
  $\Lambda$: in the script's example of three variables the largest ratio goes from $0.909$ to $1.364$, although another $d$ still works.

## 9. Consensus ADMM from local MAP queries (I40)

A chain of 9 variables with quadratic links $w=2$ and data terms of weight $0.7$, quadratic or absolute, one of them an outlier. References: a dense solve, and all
$3^9$ sign patterns with the optimality conditions. Sweeps until the relative error of $x$ is below $10^{-8}$:

| data terms | links as | $\rho=0.1$ | $\rho=1$ | $\rho=10$ |
|---|---|---|---|---|
| quadratic | 8 factors | 462 | 73 | 746 |
| quadratic | 1 factor | 218 | 55 | 535 |
| absolute | 8 factors | 1,192 | 140 | 1,082 |
| absolute | 1 factor | 1,389 | 151 | 871 |

- Every grouping and every $\rho$ has the same limit, as regrouping requires. The number of sweeps changes by a factor of up to 10 with $\rho$. Larger local problems
  do not always need fewer sweeps.
- On the scalar problem $\tfrac12(x-y)^2+\tfrac12|x|$ the error against the soft threshold is below $2\cdot10^{-12}$.
- It is no competitor to elimination where that is possible: the cheapest quadratic run costs about 6,000 multiplications in local solves, one dense solve about 400.

Outside the guarantee:

- **Contradictory clamps** $x=0$ and $x=1$: the dual residual is 0 from the second sweep on, the primal one stays at $1/\sqrt2$ and the dual variables grow by $1/\sqrt2$ per sweep. A stop on
  the dual residual alone would accept $x=\tfrac12$.
- **Inexact local answers**: errors of $10^{-2}$ and $10^{-4}$ in every answer leave relative errors of $2\cdot10^{-3}$ and $3\cdot10^{-5}$ in $x$; with
  errors $1/k^2$ it is $8\cdot10^{-9}$ after 5,000 sweeps.
- **Posterior means in place of local MAP** for the absolute terms: both residuals fall below $10^{-9}$, at a wrong answer that depends on $\rho$ (relative error
  $0.21$, $0.12$, $0.043$ for $\rho=0.1,1,10$). The posterior mean belongs to another penalty than the MAP ([[ProxDM and Proximal Alternatives]] §2). No residual shows this.

## 10. Elimination with switches (I42)

A chain of 11 scalar states and 10 binary switches that select its linear dynamics and noise. Some states are clamped, every $k$-th. Evidence, switch marginals, state means and
the joint mode agree with the enumeration of all 1,024 sequences within $10^{-13}$, for three orders:

| clamped | largest table | sum of tables, left to right | sum, every second state first |
|---|---|---|---|
| none | 1,024 | 5,116 | 3,250 |
| every 5th | 32 | 280 | 226 |
| every 3rd | 8 | 90 | 90 |
| every 2nd | 4 | 64 | 62 |

- **The order changes the work, not the largest table.** A switch can only be summed out once no state in reach depends on it. So the last state eliminated between
  two clamps meets all $L$ switches between them, and an elimination that goes by the structure of the graph forms a table of $2^L$ quadratics in every order. Only a clamp, or an approximation, helps. Special
  coefficients can help too: if all $a_s=0$, the likelihood splits into one factor for each switch, and only the Markov prior links neighbours. Tables of 4 are then enough, for independent switches tables of 2. Eliminating a switch first is refused: the result
  would be a mixture.
- **The determinant matters.** Without it the log evidence is off by $6.63$ and the switch marginals by up to $0.17$. The joint mode does not contain it.
- **Joint mode and switch marginals are different queries.** The switches of the joint mode differ from the most probable switch sequence in 57 of 200 random chains. The mode prefers the
  switch with the small noise (share $0.95$ against $0.77$), whose density is higher at its peak.
- **A budget.** A forward pass that merges the lightest components beyond $B$ per switch, 20 chains without clamps:

| $B$ | largest table | log evidence, median and largest error | last switch, largest error |
|---|---|---|---|
| 1 | 2 | 0.045, 0.12 | 0.028 |
| 4 | 8 | 0.0091, 0.033 | 0.0086 |
| 16 | 32 | 0.0026, 0.024 | 0.0062 |
| 512 | 1,024 | exact | exact |

The largest errors fall slowly and not always (last switch: $0.012$ at $B=8$). No bound of the error is known here.

## 11. Training an appended factor (L25)

A frozen chain $x_1\to\dots\to x_5$ of scalar `GaussianFactor`s with sensors at its ends is edited three times. Each edit adds one factor $(A,b)$, which is trained and then
frozen. The loss is the squared error of one posterior mean, over 16 records. Relative error of the gradient of the new parameters against central differences of the same computation:

| edit, readout | all parameters or new only | wires to the host detached | host eliminated |
|---|---|---|---|
| new leaf $x_5\to$ out, read there | $3\cdot10^{-12}$ | $3\cdot10^{-12}$ | $3\cdot10^{-12}$ |
| new input in $\to x_1$, read at $x_5$ | $9\cdot10^{-12}$ | **1** (gradient 0) | $9\cdot10^{-12}$ |
| long link $x_1\to x_5$, read at $x_4$ | $2\cdot10^{-11}$ | **1** (gradient 0) | $2\cdot10^{-11}$ |

- **Where the loss is read decides.** The argument is in [[RQ-011 Local Gradients After Graph Edits|RQ-011]]. The prediction of every record is equal (`==`) with and without detached wires, so nothing in the forward
  pass shows a gradient of 0. Trained by it, the parameters do not move; held-out loss $0.136$ and $0.161$, against $0.090$ and $0.053$ with the right gradient.
- **In a loop a single cut is wrong too.** With only the wire to $x_1$ cut the error is $0.14$, with only the wire to $x_5$ cut $0.98$. Both agree within $10^{-9}$ with
  the exact derivative of the graph in which the messages on the cut wire are constants. In the loop of two links in RQ-011 a cut gives $0.2764$ in place of $1/5$, although the readout is on the new side.
- **A short replay has the right derivative of another function.** On the loop, 4, 8 and 16 sweeps agree with their own central differences within $10^{-10}$ and are $0.07$, $0.12$ and $0.02$ away from the converged gradient.
  After 2 sweeps the gradient is 0: the parameters have not reached the readout.
  More sweeps are not always better.
- **The free energy needs no derivative through the host.** With a sensor on every new leaf, `free_energy_gradient` at the fixed point agrees with central differences within $10^{-10}$ for all three edits. This supports the envelope gradient;
  detaching wires cannot change it, since that driver holds the beliefs fixed anyway. A converged replay that does follow the other wires, with those of the new factor detached, agrees as well, although the library warns that such mixed graphs
  give another gradient in general. On the loop this is the gradient of the Bethe free energy; that of $-\log p$ is $0.035$ away. Without a sensor on the leaf the evidence does not depend on the leaf's factor at all.
- **Freezing works.** After 40 calls of `parameter_step` the old parameters were equal (`isequal`) to those before, and the new ones were not.

Work for one gradient and one record, prediction loss, new input (milliseconds; one machine, smallest of five, after compilation):

| states | message updates, with a derivative | inference | Zygote, all | Zygote, new | ForwardDiff, new | host eliminated once, then per gradient |
|---|---|---|---|---|---|---|
| 4 | 26, 7 | 0.045 | 4.7 | 4.3 | 0.066 | 0.005, 0.002 |
| 16 | 74, 31 | 0.12 | 10 | 10 | 0.14 | 0.020, 0.003 |
| 64 | 266, 127 | 0.50 | 41 | 45 | 0.65 | 0.19, 0.003 |

These are times of one chain on one machine. The review measured 1.69 ms against 1.66 ms for the last comparison below on another.

- Reverse mode saves nothing by differentiating the two new parameters only. Forward mode over them costs little more than inference. For the new leaf only 1 update of 260 carries a derivative, and neither uses that.
- **`free_energy_gradient` gained nothing from a frozen host until L33**: 3.3 ms with it frozen and 3.2 ms without, at 64 states, as every learnable factor was differentiated and the frozen coordinates then set to zero. It now skips a key without
  active coordinates ([[gradient]], "Keys with nothing to train"). The same script afterwards, in ms, open → frozen: 0.21 → 0.13 at 4 states, 0.66 → 0.21 at 16 and 3.0 → 0.74 at 64 (new leaf); 0.22 → 0.11, 0.68 → 0.20 and 3.2 → 0.92 (new input).
  The rest still grows with the host: the check of the free energy evaluates every factor.
- The eliminated host has to be computed again for every record and after every change inside it. The elimination here is dense and written in the script, not in the library.

## 12. A bound on the error of a backward cut (L26)

The bound of [[RQ-011 Local Gradients After Graph Edits|RQ-011]], tried on scalar Gaussian belief propagation written in the script (not the library). The unknowns are the linear term and the precision of each message.
With the absolute values of the entries in place of block norms, a vector $v\ge b+|J|v$ gives the bound $v^\top|r|$ for any candidate $\hat\lambda$ with residual $r$. A candidate $\hat g$ is accepted when
$v^\top|r|\le\varepsilon(\|\hat g\|-v^\top|r|)$, which implies a relative error of at most $\varepsilon$. $v$ is found by iteration and its inequality is checked. Two ways to a candidate: grow the set of
messages whose adjoint is solved exactly, from those of the new factor by the largest $v^\top|r|$ outside; or push one residual at a time into $\hat\lambda$, the largest first.

Edits of §11, and an 8 × 8 grid with one long link. Work is counted in products of a 2 × 2 block with a vector (a product with a 2 × 2 matrix counts as two). The products with $B$ or $g$ that give the gradient are included; sums, comparisons and the block derivatives themselves are not:

| edit, tolerance | messages | grown set | smallest radius that passes | least by enumeration (true error, bound) | pushes: work | $v$: work | full adjoint | forward mode |
|---|---|---|---|---|---|---|---|---|
| new leaf, all three | 10 | 2 | 2 | 1, 1 | 2 | 0 | 17 | 1 |
| new input, all three | 12 | 6 | 10 | 5, 5 | 6 | 20 | 22 | 41 |
| long link, $10^{-2}$ | 14 | 10 | 14 | 9, 10 | 23 | 112 | 147 | 346 |
| long link, $10^{-4}$ | 14 | 10 | 14 | 10, 10 | 44 | 112 | 267 | 538 |
| grid, strong priors, $10^{-2}$ | 226 | 30 | 98 | – | 54 | 2162 | 465 | 760 |
| grid, strong priors, $10^{-4}$ | 226 | 116 | 202 | – | 437 | 2162 | 1809 | 2520 |
| grid, weak priors, $10^{-2}$ | 226 | 217 | 218 | – | 2225 | 4422 | 4521 | 4780 |
| grid, weak priors, $10^{-4}$ | 226 | 226 | 226 | – | 5099 | 4422 | 10397 | 16080 |

The full adjoint and forward mode are iterated until they change by less than $\varepsilon/10$, without a guarantee.

- **No claimed bound was exceeded, up to rounding**, in 27090 claims on 3870 random graphs of 4 to 7 variables, nor in the table. Exact gradients there come from the solved adjoint, which agrees with differences of the dense solution.
  The check allows $10^{-9}$ of the bound plus $10^{-11}$ of the size of the gradients: a set whose equations are solved exactly claims a bound near 0, and the error of the solve is about $10^{-16}$.
  In 12565 of the claims the relative error is above $10^{-12}$ (the arbitrary candidates, one per graph, are not among them). There the bound is a median of 3 times the error; 90 % lie below 10.1 times in the first family of graphs and 11.7 times in the second; the worst are 660 and 1568 times.
- **Growing by the weighted residual beats a radius** and is at most one message above the least set the bound accepts. It keeps both messages of the new factor from the start, which explains that one.
- **A certificate for one gradient does not pay on the grid.** Finding $v$ costs more than the whole adjoint with strong priors, and with weak ones between 0.4 and 1.0 times as much, before any push. It is forward mode with absolute values, so this is not a surprise.
- **One certificate for many gradients does.** Take the largest $|J|$ and $b$ over 8 records, with a margin of 5 %. At $\varepsilon=10^{-3}$, per record: 270 for $v$, 197 for the pushes and 226 to check the inequality, against 905 for the full
  adjoint (strong priors); 638, 3659 and 226 against 7120 (weak). Over 10 training steps $v$ then never had to be found again; without the margin, at every step (its check then fails after 28 products per record).
- **How local the gradient is depends on the model.** With weak priors even an error of $10^{-2}$ needs nearly all messages.
- **Fallback.** With proper priors and links, none of 2000 random graphs lacked a certificate. This is expected, as such models are walk-summable [@malioutov2006walksums], but the step from there to $|J|$ is not proved here. With one
  norm per block 82 did. With one link of negative precision (the whole still positive definite) 115 of 2000 did not converge in 2000 sweeps, and 15 of the other 1885 had no certificate (0.8 %; 293 with block norms). These need the full pass.

Not measured: wall time (choosing the largest residual is not counted, and the script scans all messages for it), other factor types, vector messages, and the error from messages that have not converged.

## 13. Readouts under added states and sensors (L27)

The control of [[Latent Variables and Identifiable Answers]] §2: one row $h_1+h_2=b$ and a weak sensor $\eta(h_1-h_2)=c$, with $b=1$, $c=0.01$, rotated together with unused states so that no kernel lies along a coordinate.
The library's `readout` and `readout_adjoint` ([[row_qr]] §6) against exact values.

- **Width alone does nothing here.** With 0 to 300 unused states and $\eta=0$ the sum is right to $4\cdot10^{-16}$, its gain to the data is 1, conjugate gradients need one step, and the difference is refused. A penalty on the null
  directions leaves the sum alone. A prior of precision $\lambda=0.01$ on all states gives $2b/(2+\lambda)$, at any width.
- **Weak coupling hurts the difference, not the sum.** The gain of the difference to $c$ is $1/\eta$, that of the sum 0. Relative error of the difference:

| $\eta$ | QR (`readout`) | normal equations | prior $10^{-6}$ | damped steps, $\lambda=10^{-3}$, to $10^{-6}$ |
|---|---|---|---|---|
| $10^{-1}$ | $10^{-15}$ | $3\cdot10^{-14}$ | $5\cdot10^{-5}$ | 5 steps |
| $10^{-3}$ | $10^{-16}$ | $2\cdot10^{-11}$ | $0.33$ | 6915 steps |
| $10^{-4}$ | $3\cdot10^{-16}$ | $7\cdot10^{-10}$ | $0.98$ | 690783 steps |
| $10^{-6}$ | $3\cdot10^{-17}$ | $2\cdot10^{-5}$ | $1$ | over $10^6$ |
| $10^{-8}$ | $10^{-16}$ | $0.24$ | $1$ | over $10^6$ |
| $10^{-9}$ | $2\cdot10^{-17}$ | not positive definite | $1$ | over $10^6$ |

  The errors are against the exact solution of the rounded rows, with rows that pin the unused states added (rounding lets the difference see them a little, by $10^{-26}$ at $\eta=10^{-10}$); those of the data are not in them, and they enter with gain $1/\eta$. Damping has no bias at its limit but needs about $\lambda/\eta^2$ steps, while the sum is there after 2. Conjugate
  gradients with a relative residual of $10^{-10}$ stop after one step at $\eta\le10^{-9}$, with the difference entirely wrong and nothing reported.
- **The sum still loses digits.** It is a difference of two entries of size $c/\eta$: at $\eta=10^{-10}$ its error is $4\cdot10^{-9}$, although no error of $c$ reaches it. Within $20\,u\,(1+c/\eta)$, $u$ the machine precision, in the whole sweep.
- **Appending is safe, removing is not.** On 2889 random edits that append rows and states a determined readout stayed determined and its gain never grew, as [[RQ-021 Observable Stability with Latent Variables|RQ-021]] proves. Removing one row
  lost the readout 2792 times and raised its gain in 53 other cases.
- **A cached reduction does not survive a sensor.** At $\eta=0$ the choice $h_1=h_2$ is exact for the sum. After a sensor $h_1=0.8$ it gives $1.12$ with slope $0.8$ in $b$, in place of $1$ and $1$.
- **A small gain to the data does not bound a parameter gradient.** Let the first row be $a h_1+h_2=b$. At $a=1$ the derivative of the sum in $b$ is 1 for every $\eta$, and in $a$ it is $-h_1=-(b+c/\eta)/2$: $-0.505$ at $\eta=1$ and $-50.5$ at $\eta=10^{-4}$,
  confirmed by differences within $10^{-7}$ in $b$ and a relative $10^{-8}$ in $a$.

Not covered: nonlinear residuals, states with a proper law, message passing, and rows whose own size differs by orders of magnitude.

## 14. The curvature of a soft switch (I47)

[[Curvature of Soft Switches]] §2 replaces the signs of the eigenvalues of the Hessian $H=A-UU^\top$ by those of the small matrix $S=I-U^\top A^{-1}U$, with a bound $\|U\|\|R\|/\mu$ for approximate solves of residual $R$ and $A\succeq\mu I$. The script tests this without
the library. To the bound it adds an allowance for rounding, $20nu$ times the sizes involved, which is a rule of thumb and not proved. The certificate is one for the $A$ and $U$ given; errors made in computing them from a model are outside it. The script compares the branch energies in 256 bits, so that large offsets do not swallow their differences. A sign inside the bound is reported as unresolved.

**Through the threshold.** Two centres $\pm a$ with one Hessian $\Lambda$ in dimension 200: the sign changes at $T_0=a^\top\Lambda a$. Signs from conjugate gradients to a relative residual $\varepsilon$, the same on both sides:

| $\lvert T/T_0-1\rvert$ | $\varepsilon=10^{-2}$ | $10^{-4}$ | $10^{-8}$ | $10^{-12}$ | products with $A$, refined until decided |
|---|---|---|---|---|---|
| $10^{-1}$ | unresolved | right | right | right | 64 |
| $10^{-2}$ | unresolved | right | right | right | 118 |
| $10^{-4}$ | unresolved | unresolved | right | right | 264 |
| $10^{-8}$ | unresolved | unresolved | unresolved | right | 714 below, 712 above |
| $10^{-12}$ and 0 | unresolved | unresolved | unresolved | unresolved | gives up after 1752 to 1756 |

The products include those for the residual of each refinement. Each refinement starts from zero, so the last column can be improved.

**Random models.** 2000 models in dimension 2 to 10 with 1 to 4 switches of 2 to 5 branches, against the signs of $S$ in 256 bits, which agree with those of $H$ in all of them:

| $\varepsilon$ | all signs certified | some unresolved | false certificates | wrong count without the bound |
|---|---|---|---|---|
| $10^{-1}$ | 891 | 1109 | 0 | 25 |
| $10^{-2}$ | 1523 | 477 | 0 | 1 |
| $10^{-4}$ | 1997 | 3 | 0 | 0 |
| $10^{-8}$ | 2000 | 0 | 0 | 0 |

The bound is cautious: at $10^{-1}$ it leaves 1109 models open, although the plain signs are wrong in only 25 of the 2000.

**Outside the assumptions.** For $E_\pm=\pm x$ the base is 0 and $H=-1/T$. The pseudoinverse gives $S=I$ and misses the negative direction; that $U$ does not vanish on $\ker A$ shows it. A prior of $10^{-3}$ makes the test valid, and it finds the direction. A switch that
two factors share has to be summed once: at $T=1.5$ the curvature is $-0.67$, and $+0.67$ if each factor gets a switch of its own.

**Cost.** Milliseconds, one BLAS thread, best of three, on a machine that was running other tests; two runs differ by up to about 40 %. $m$ is the number of columns of $U$. The direct way forms $H$ and factorises it. The small matrix is timed with the residual of its check, $m$ products with $A$ (first run):

| base | $n$ | $m$ | $H$ and its $LDL^\top$ | $A$ factorised, $S$, residual | factor of $A$ at hand: $S$, residual |
|---|---|---|---|---|---|
| dense | 400 | 16 | 2.0 | 2.0 | 0.69 |
| dense | 1000 | 2 | 17 | 14 | 1.3 |
| dense | 1000 | 16 | 17 | 14 | 2.3 |
| dense | 1000 | 128 | 19 | 28 | 16 |
| tridiagonal | 1000 | 16 | 16 | 0.12 | 0.10 |
| tridiagonal | 1000 | 128 | 19 | 2.3 | 2.3 |

So for a dense base that has to be factorised anyway, the two ways are close: the small matrix is a little faster at few columns and slower at many. An earlier version of this section left out the time to form $H$ and gave the direct way the advantage. The small matrix pays clearly when $A$ is sparse, or when its factor is reused and $m$ is small against $n$. Storage beyond $A$ is $nm+m^2$ numbers against $n^2$.

Not covered: a trajectory, on which $A$ changes with the responsibilities and its factor cannot simply be reused; a bound that includes rounding with a proof; compressed $U$; a region around the point.

## 15. Coordinates for a learned precision (L31)

Four parameterisations of a Gaussian precision $J$ ([[Square-Root Factors and Gaussian Branches]] §3) are fitted to the same samples from the same start, with L-BFGS and gradients written out by hand. The library is not used.

- **triangular:** $LL^\top$, the diagonal of $L$ an exponential.
- **spectral:** $V\Lambda V^\top$ with eigenvalues in $[10^{-2},10^2]$ through a sigmoid, and $V=V_0(I-K)^{-1}(I+K)$ for skew $K$.
- **rectangular:** $R^\top R$ with $2n$ rows.
- **low rank:** $D+BB^\top$ with two columns. This is a smaller model.

**Training.** $n=12$, 240 samples, medians over 10 seeds, from a start with $n-2$ equal eigenvalues. "Excess" is the loss in nats per sample above that of the inverse sample covariance, the best over all $J$; the triangular and the rectangular family reach it in every case. "Evaluations" counts losses, those of the line search included, until $10^{-3}$ above the best of the family itself. For the low-rank family the best of five starts stands in for it.

| target | excess, spectral | excess, low rank | evaluations: triangular | rectangular | spectral | low rank |
|---|---|---|---|---|---|---|
| eigenvalues in 0.1 to 10 | 0 | 2.3 | 20 | 19 | 198 | 56 |
| two eigenvalues, six times each | 0 | 0.73 | 9 | 6 | 64 | 48 |
| diagonal plus rank 2 | 0 | 0.094 | 30 | 13 | 201 | 15 |
| smallest eigenvalue $10^{-4}$ | 47 | 23 | 484 | 354 | not within 3000 | 1388 |

- **On a target inside the low-rank family** its fit is closer to the truth than that of the full families (KL 0.086 against 0.192), with 36 parameters instead of 78: the lower loss of the others there is overfitting.
- **The spectral family costs the most evaluations and time** (36 to 130 ms against 1 to 8 on the first three targets). Its bound holds the condition number at $10^4$ or below, and the price is 47 nats on the target outside. There it also stops above its own optimum, which is known in closed form
  (the inverse sample covariance with its eigenvalues clipped; the sigmoid only approaches it): by 0.06 in the median and 2.7 at most.
- **The low-rank family depends on the start:** one of four others was better by up to 0.56 nats. Whether the runs end in local optima, and whether the best of the five is the optimum, was not checked. For the full families the optimum is known, and they reached it.
- **From a start with distinct eigenvalues** the triangular and rectangular families need about as many evaluations, and the spectral one 138, 68 and 216 on the first three targets. The low-rank one then stays 0.009 nats above its reference in the median on the target with two eigenvalues, so it misses $10^{-3}$ in the median.

**Gradients.** At equal eigenvalues, and at condition numbers up to 51, the relative error against central differences in 256 bits is below $2\cdot10^{-14}$ in all four. The formulas divide by no gap between eigenvalues. At condition $10^8$ the error is $3\cdot10^{-9}$ to $9\cdot10^{-9}$. Directions that do not move $J$ to first order, for
$n=6$: none of 21 for the triangular root, 51 of 72 for the rectangular one, 1 of 18 for low rank (the rotation of the two columns), and for the spectral one a direction per pair of equal eigenvalues, so 15 of 21 at a multiple of the identity. (The low-rank family is tested at matrices of its own, $\lambda_{\min}I$ plus $\lambda_{\max}$ along two directions. At condition $10^8$ the counts depend on the cutoff for the rank and are not given here.)

**Solves near rank loss.** $J=\delta I+BB^\top$ up to a factor in the diagonal, with $BB^\top$ of size 1; median relative error of $J^{-1}b$ computed from the parameters:

| $\delta$ | triangular | rectangular (QR) | low rank | $J$ formed, then Cholesky |
|---|---|---|---|---|
| $10^{-1}$ | 2e-16 | 3e-16 | 1e-16 | 3e-16 |
| $10^{-4}$ | 3e-16 | 6e-15 | 1e-16 | 2e-13 |
| $10^{-8}$ | 2e-16 | 6e-13 | 1e-16 | 2e-9 |
| $10^{-12}$ | 4e-16 | 6e-11 | 1e-16 | 2e-5 |

These are errors for the $J$ that the stored parameters define. So a solve should start from the parameters and not from $J$.

**Cost** at $n=256$, one BLAS thread, microseconds to prepare the factor from the parameters and for one solve: triangular 490 and 16, spectral 1800 and 14, rectangular 2300 and 12, low rank 4 and 2. Numbers needed for solves: 32,896 (a triangle, which the script holds in a dense array of 65,536), 65,792, 32,896 (likewise) and 772; parameters: 32,896, 32,896, 131,072 and 768. The machine ran other tests.

**A default follows for this setting:** the triangular root. It has no redundant direction, the fewest parameters of the full families, and accurate solves. Rectangular rows are as fast to train and are natural where the factor is a stack of residuals. The low-rank form is for large $n$ or few samples. If a bound on the condition number is needed, the spectral form gives it at a
high price in training.

Not covered: stochastic gradients and Adam, other ranks and shapes of $R$, other maps for $V$, larger $n$ in training, a mean or data that condition the factor, AD through the library, and parameters scaled by hand.

## 16. Splitting quadratic branches (L32)

A walk of six steps from a known origin is seen with noise: $x_t=x_{t-1}+b_t(k_t)+w_t$, $y_t=x_t+\varepsilon_t$, with a switch $k_t$ of $K_t$ branches at each step and variances 0.1 for both noises. Eliminating $x$ couples the switches, so the likelihood is a mixture over all $\prod K_t$ assignments; that product
is the peak table. The E-step is exact, by enumeration. The M-step solves for the offsets with a tiny ridge and improves the variances by 20 inner iterations, so it is a generalised EM. The library is not used. 300 sequences for training, 300 for validation, 4000 held out, 10 seeds.

- **Split:** start with one branch per step. Propose for each branch the two centres of a two-means clustering of its residuals, refit all proposals within the budget (table at most 64), take the one with the best validation score. Rule *any* goes on while validation gains at all, rule *2 se* only while the gain is at least two standard errors.
- **Merge:** start with two branches at every step, and merge the two closest branches of a step as long as validation does not lose.

Held-out score in nats per sequence below that of the true law, and in brackets the mean table:

| truth | one branch | two everywhere | split, any | split, 2 se | merge | true structure, fitted |
|---|---|---|---|---|---|---|
| no fork | 0.016 (1) | 0.037 (64) | 0.021 (13.9) | 0.016 (1) | 0.021 (12) | 0.016 (1) |
| two forks at $\pm1$ | 1.337 (1) | 0.037 (64) | 0.034 (32.4) | 0.029 (4.4) | 0.031 (22.4) | 0.029 (4) |
| two forks at $\pm0.6$ | 0.363 (1) | 0.036 (64) | 0.032 (33) | 0.028 (4.4) | 0.030 (18.4) | 0.027 (4) |
| three-way fork and fork | 1.827 (1) | 0.444 (64) | 0.037 (38.2) | 0.033 (6.6) | 0.444 (30.4) | 0.033 (6) |
| one choice for two steps | 1.965 (1) | 0.639 (64) | 0.633 (16.6) | 0.632 (4) | 0.633 (20.8) | 0.632 (4) |

- **With the margin of two standard errors** the splits found every true branch in all four fixtures with forks. There were no false splits without a fork, and 0 to 0.1 per seed with forks. The score is that of the true structure to within 0.001.
- **Without the margin** validation accepts 2.7 to 4.9 false splits per seed. They cost little score, about 0.005 nats at most, but the table grows 4 to 14 times in the fixtures above. One of many proposals wins by chance; so the margin matters for the inference cost, not for the score.
- **Merging** leaves 2.0 to 3.1 false branches per seed and cannot find a third branch that its start does not have.
- **Heavy tails:** with Laplace steps and no fork, rule *any* gains 0.016 nats with a mean table of 33, as the branches imitate the tails. Rule *2 se* stays with one branch.
- **A choice shared by two steps** is beyond this family: each step gets the right two branches, and 0.63 nats are missing, a little less than $\log 2=0.69$, the information in the second choice. More branches do not help. A split of the wiring would be needed, one switch with two ports.

**A budget below the truth.** Three forks need a table of 8. Rule *2 se* with budgets 1, 2, 4 and 8 finds 0, 1, 2 and 3 of them, and the score is 1.44, 1.27, 0.94 and 0.03 nats below the truth. With budget 16 or 64 the table stays at 8, and no proposal was refused when the rule stopped.

Every round refits all proposals: 36 to 65 refits per seed with rule *any* and 6 to 31 with rule *2 se*, against one fit for a fixed structure. Not covered: coefficients that differ by branch, longer walks where enumeration fails, an elimination order other than the full product, splits of shared switches, small samples, other margins than two standard errors, and the library's own `RegimeFactor`.

## What this does not show

The cases are small, and the graphs of §6–§13 have scalar variables. The certificates are checked in floating point in §8, with a margin of $10^{-6}$. Evaluations are counted, not timed, in §8, and
the number of messages is judged against the dense solution, which a user does not have. The open parts of the research questions stay open.
