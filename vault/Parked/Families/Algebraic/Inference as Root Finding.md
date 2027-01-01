#model #derivation

> The forward pass of an algebraic factor. Given a [[Channels and Polarity|polarity]],
> inference means solving a polynomial system — and everything interesting follows from
> counting its solutions.

> Sources: original to this vault (design and analysis); code: `lib/AlgebraicFactors.jl/src/polynomial.jl`, `lib/AlgebraicFactors.jl/test/polynomial.jl` (single-branch Gaussian sites, rank cases, circle and graph oracles), `lib/AlgebraicFactors.jl/ext/AlgebraicFactorsHomotopyContinuationExt.jl`, `lib/AlgebraicFactors.jl/test/homotopy.jl` (isolated square-system roots and branch mixtures); Breiding & Timme, *HomotopyContinuation.jl: A Package for Homotopy Continuation in Julia* (2018); Breiding, Rose & Timme, *Certifying Zeros of Polynomial Systems Using Interval Arithmetic* (2023), Theorem 3.6 and Lemma 7.1.
> tests: `tools/check_parked.py` (selected mathematical examples only)
>
> Bibliography: [[Bibliography#^breiding2018homotopycontinuation|Breiding & Timme 2018]] · [[Bibliography#^breiding2023certifying|Breiding et al. 2023]]
>
> Theory (CT-ML wiki): [Compact Closed Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Compact-Closed-Category) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model)

## The problem

Split $x = (x_o, x_u)$ with $x_o \in \mathbb{R}^p$ observed (clamped) and
$x_u \in \mathbb{R}^q$ unobserved (to be inferred), $p+q = N$. Inference is

$$
\text{find } x_u \in \mathbb{R}^q \ \text{ such that } \ r_\Theta(x_o, x_u) = 0 \in \mathbb{R}^k
$$

a system of $k$ polynomial equations of degree $\le d$ in $q$ unknowns, with coefficients
depending polynomially on the clamped $x_o$.

**There is no distinguished direction.** The same $\Theta$ answers any polarity; only the
split changes. This is [compact closure](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model#copiers-cups-and-caps-remark-8) made completely concrete —
the "forward" and "backward" passes of an algebraic factor are the *same computation* with
different variables held fixed.

## Well-posedness is a rank condition

| | | |
|---|---|---|
| $k = q$ | **square** | generically finitely many solutions |
| $k < q$ | **underdetermined** | a regular real root of full row rank lies on a positive-dimensional solution set |
| $k > q$ | **overdetermined** | generically *no* solution: one option is to minimise $\|r\|$ instead |

For a square system the classical regular-root criterion at a solution $x^\star$ is

$$
\boxed{\;\operatorname{rank} J_u(x^\star) \;=\; \operatorname{rank}\frac{\partial r_\Theta}{\partial x_u}(x^\star) \;=\; q \;=\; k\;}
$$

This suffices for a locally unique smooth branch. It is not necessary for uniqueness or even smooth dependence, as $(u-o)^3=0$ shows.
**The rank check at a root is distinct from the interface’s
`supports_polarity` declaration.** The latter declares an available algorithm
before parameters, beliefs or a point are supplied. `PolynomialFactor` declares
all single-target polarities and computes rank at message time: a deficient
Jᵤ returns an improper site, including a flat site at rank zero ([[polynomial]]).
The square invertible case above is the classical root IFT; k>q can still have
an isolated root or a locally unique least-squares minimiser. It is not necessary
for all forms of local inference.

The overdetermined case is not a failure mode to be avoided; it is the README's
"output only the closest point to the variety, instead of a point on the variety". It is
handled by replacing root finding with

$$
x_u^\star = \arg\min_{x_u} \ \sigma\bigl(r_\Theta(x_o,x_u)\bigr)
$$

Nonnegativity gives an infimum, **not necessarily an attained minimiser**.
For example r(x,y)=(xy−1,x) has no zero, yet r(1/n,n)=(0,1/n) tends to zero.
The test file checks that sequence; the two equations directly show why no
zero exists. Existence or coercivity assumptions are needed before treating
minimisation as a total solve. A proper target Gaussian prior makes the
fixed-SPD-metric polynomial objective coercive; the implemented finite
Gauss–Newton loop still does not certify convergence.

## Implemented local approximation

L-SPEC-004 §3(b) implements one branch via the cavity mean (zero without one),
exact polynomial Jacobians and Gaussian sites with the Sampson covariance frozen
per iteration. `iterations` relinearises the current posterior with the original
prior; `likelihood_message` returns the extrinsic site and `invert` pools once.
Observed inputs can be Dirac or proper Gaussian. The tests compare all linear
polarities with the actual linear constraint, a circle with a separately written
fixed-final-metric scalar objective, and ab+c=0 in a Mycelium graph with a joint
Laplace calculation. This is Gauss–Newton curvature, not the full Hessian away
from zero residual. It neither enumerates roots nor implements an IFT backward
pass or nonlinear game entropy (exact graded game quantities are implemented only
for degree one with `branches = :single`, `test/game_exact.jl`). Optional
`HomotopyBranches()` enumerates isolated roots of square targets and returns
extrinsic normalised branch likelihood mixtures from `factor_message`/`likelihood_message`
and posterior mixtures from `invert` (§4, [[homotopy]], both via `polynomial_branches`);
no IFT backward pass or branch-game free energy is added.

## How many solutions

For a square system of $q$ equations of degree $d$ in $q$ unknowns, over $\mathbb{C}$:

$$
\#\{\text{isolated solutions}\} \;\le\; d^q \qquad \textbf{(Bézout)}
$$

and more sharply, by **Bernstein–Khovanskii–Kushnirenko (BKK)**, the number of isolated solutions in
the torus $(\mathbb{C}^*)^q$ is bounded by the **mixed volume** of the Newton polytopes —
much smaller for sparse systems. Since the learned $\Theta$ is typically dense in the
monomial basis, expect Bézout in practice unless sparsity is imposed.

| $d$ | $q$ | Bézout bound |
|---:|---:|---:|
| 2 | 10 | 1 024 |
| 3 | 10 | 59 049 |
| 3 | 20 | $3.5\times10^{9}$ |
| 3 | 30 | $2.1\times10^{14}$ |

**The exponential is in the number of *unobserved* channels, not the total dimension.** That
is a genuinely useful distinction: a factor in $N = 50$ variables of which only $q=6$ are
ever inferred at once is fine ($3^6 = 729$), even though its parameter count
$m = \binom{53}{3} = 23{,}426$ is uncomfortable. **Inference cost and learning cost are
governed by different exponentials**, and a graph can be designed to keep $q$ small per
message while $N$ is large. This is the strongest argument for the factor-graph
architecture within this family.

## How to actually solve it

**Homotopy continuation** is the right tool: deform a start system with known solutions into
the target and track the paths. Total-degree homotopy tracks $d^q$ paths; **polyhedral
homotopy** tracks only mixed-volume-many. It is:

- **enumerative** — tracks paths toward isolated complex roots; numerical failed
  paths and infinity diagnostics must be inspected before asserting completeness;
- **embarrassingly parallel** — one path per core;
- **certifiable** — HC's interval/Krawczyk certification can prove an isolated
  nonsingular zero near a candidate. This is not α-theory, nor by itself proof
  that all roots were found.

In Julia this is `HomotopyContinuation.jl` (Breiding–Timme); the classical alternative is
Bertini. For positive-dimensional solution sets, **witness sets** and numerical irreducible
decomposition handle the $k<q$ case.

Cheaper local alternatives, when completeness is not needed: Newton from a warm start (the
previous message's value, or the prior's mean). This is what a message-passing schedule
would actually do in the inner loop, falling back to homotopy only when Newton fails.

### Alternatives when the system is not square

- **Gauss–Newton / Levenberg–Marquardt** on $\sigma(r) = \tfrac12 r^\top M r$: uses $J^\top M J$
  (reducing to $J^\top J$ when $M = I$) and needs the *vector* residual — see
  [[Scalar and Multivariate Energy]] §6. Local, fast, no completeness guarantee.
- **Moment–SOS relaxation** gives lower bounds. State an Archimedean domain hypothesis for the usual convergence theorem and verify attainment and a matching upper bound before claiming global optimality. See [[Varieties Ideals and Real Nullstellensatz]]. The order-$\rho$ dense matrix has size $\binom{q+\rho}{\rho}$.

## Real versus complex

1. A total-degree homotopy can start with $d^q$ complex paths. Sparse homotopies can use fewer. Inspect failures, diverging paths and nearly real roots.
2. The real count can change. For $y^2=x$ it ranges from zero to two. See [[Branches and the Discriminant]].
3. $V_{\mathbb{R}}$ may be empty even when $V_{\mathbb{C}}$ is large
   ([[Varieties Ideals and Real Nullstellensatz]] §"Problem 1"). Inference then has no answer
   as a hard root problem. A soft model may instead minimise $\|r\|$, or
   report failure: the implemented §4 inference throws and keeps path/root
   diagnostics available through `polynomial_branches`.

## Example with a known answer

Five planar points give five homogeneous linear conditions on six conic coefficients. When the evaluation matrix has rank five, rank–nullity gives one solution up to scale. Five collinear points allow every product of their common line with a second line. Thus even a linear coefficient solve needs a rank check. In nonlinear systems a generic complex count is also distinct from the number of admissible real roots.

Related: [[Branches and the Discriminant]], [[Backpropagation by the Implicit Function Theorem]], [[Channels and Polarity]], [[The Algebraic Factor as a Statistical Game]]
