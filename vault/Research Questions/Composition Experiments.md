#overview #comparison

> Five small experiments on what survives composition: relations turned into kernels, scalarisations
> moved across an expectation, weighted potentials under edits, solvers for owned objectives, and Gibbs
> blocks after an edit. Four are exact enumerations in fractions. They test the claims of
> [[RQ-012 Reusing Guarantees After Graph Edits|RQ-012]] to [[RQ-016 Choosing Solvers for Owned Objectives|RQ-016]] on toy cases and use no factor of the library.

> Sources: original to this vault; code: `bench/relation_kernels.jl`, `bench/scalarisation_order.jl`,
> `bench/potential_wiring.jl`, `bench/owned_solvers.jl`, `bench/sampler_composition.jl`

Each script needs only Julia's standard library (`julia bench/<name>.jl`), stops when a checked statement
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
[[RQ-014 From Relations to Statistical Games|RQ-014]]. The tensor product is preserved in all 196 pairs of sizes 1 and 2.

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

On $[-1,1]^n$, 2,000 evaluations of the field for every method; the distance to the equilibrium:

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
$\kappa=1$; only the sweep contracts. With coupling weights $(64,1,1,64)$, $\kappa=63/65$: 64 steps, bound 148.

## What this does not show

The cases are toys: at most three elements, two binary variables, bilinear fields. No factor, message or gradient of the
library is exercised. The open parts of the research questions stay open.
