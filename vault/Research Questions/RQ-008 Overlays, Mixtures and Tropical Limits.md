#open-problem

> **Status: open (2026-11-05).** Area: probabilistic graphical models, tropical geometry, topological data analysis · Prerequisites: [[Switching Constraint Factors]], [[Why Learned Relations Do Not Collapse]] · Related: [[Feature Backlog]] (overlaid factors), `lib/VariationalDiffusion.jl/examples/calibration.md`, [[LP-022 Constraint factors are normalised in their residual, not their channels]].

> Sources: Zhang, Naitzat & Lim, *Tropical Geometry of Deep Neural Networks*, ICML 2018 (ReLU networks are tropical rational maps); original analysis of this repository. code: `lib/Lenticulum.jl/src/switching.jl`; tests: `lib/Lenticulum.jl/test/rq008.jl`
>
> Bibliography: [[Bibliography#^zhang2018tropical|Zhang et al. 2018]]
>
> Theory (CT-ML wiki): [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## Question

Several factors overlaid on the same variables multiply, so their energies add. Which relations
can such overlays of simple factors (linear constraints, fixed nonlinear energies, switches)
represent? Which of them stay tractable, and normalised in their data channels? How does the
combinatorics of a switching factor's low-noise limit (a tropical polynomial) relate to the
topology of the learned relation (its branches and their connections)? The motivation is a
program in which a large learned model is distilled step by step into a factor graph of small
learners. There, each step needs to know how many branches a piece has and how the pieces connect.

## Setting

- **Overlay.** Factors $f_1, \dots, f_m$ on one variable set $z$ form the overlay $f(z) = \prod_i f_i(z)$, with energy
  $E = \sum_i E_i$. Each $f_i$ keeps its own parameters.
- **Linear constraint.** $E_{\mathrm{lin}}(z) = \tfrac12 (Az - c)^\top Q^{-1} (Az - c)$, convex in $z$.
- **Switching factor** (`SwitchingConstraintFactor`, the location-shift case: $A$, $Q$ shared by the
  outcomes) with its outcome $k$ summed out:

$$
E_{\mathrm{sw}}(z) = -\log \sum_{k=1}^K w_k\, \mathcal N(Az - b_k;\ 0, Q).
$$

- **Tropical polynomial** (max-plus): $T(y) = \max_k (\langle a_k, y\rangle + c_k)$, convex and piecewise affine. Its
  tropical hypersurface is, for distinct terms, the set where the maximum is attained at least twice; it partitions $y$-space
  into the cells where each term wins.

## What is known

1. **Convex overlays stay unimodal** (elementary). A sum of convex energies is convex, so an overlay
   of log-concave factors (a linear constraint and a convex $\varphi(z)$) is log-concave: its superlevel
   sets are convex and its mode is unique if any term is strictly convex. Such an overlay cannot
   represent a multimodal mixture, so it cannot replace a switching factor in general. A mixture whose components lie close
   together is log-concave and can be such an overlay: with equal weights, variance 1 and means $\pm\frac12$ the energy
   $x^2/2-\log\cosh(x/2)$ has a second derivative of at least $\frac34$.
2. **The summed-out switch is a soft-min, and a difference of convex functions** (derived here;
   checked in `lib/Lenticulum.jl/test/rq008.jl` against the graph's exact free energy to $10^{-12}$). With $y = Az$,

$$
E_{\mathrm{sw}}(z) = \tfrac12 y^\top Q^{-1} y \;-\; \operatorname{logsumexp}_k\Bigl(b_k^\top Q^{-1} y - \tfrac12 b_k^\top Q^{-1} b_k + \log w_k\Bigr) + \tfrac12 \log\det 2\pi Q .
$$

   That is the linear constraint's convex quadratic minus a convex log-sum-exp of affine functions
   of $y$.

3. **Its low-noise limit is tropical** (derived here; checked in `lib/Lenticulum.jl/test/rq008.jl`). With $Q = sQ_0$,

$$
s\,E_{\mathrm{sw}}(z) \;\longrightarrow\; \tfrac12 y^\top Q_0^{-1} y - \max_k\Bigl(b_k^\top Q_0^{-1} y - \tfrac12 b_k^\top Q_0^{-1} b_k\Bigr), \qquad s \to 0,
$$

   a convex quadratic minus a tropical polynomial in $y$. The error is $O(s \log s)$, dominated by
   $s \cdot \tfrac12 \log\det 2\pi s Q_0$. Measured: 0.035, $8.1 \cdot 10^{-4}$ and $1.3 \cdot 10^{-5}$ at $s = 10^{-2}, 10^{-4}, 10^{-6}$, that is $0.76$–$0.92\, s\lvert\log s\rvert$. The
   weights drop out of the limit; they set where the cells' boundaries lie at finite $s$.
   So the limiting energy is an overlay of a linear constraint and a concave piecewise-linear
   factor (minus a tropical polynomial), with learnable offsets $b_k$. The tropical hypersurface
   separates the regions each outcome wins.

4. **ReLU networks are tropical rational maps** (Zhang, Naitzat & Lim 2018), differences of two
   tropical polynomials. The same max-plus language describes switches and any piecewise-linear
   learner distilled into them.
5. **Collapse.** A linear constraint with every coefficient learned collapses on data (LP-022). A
   plain overlay with a convex $\varphi$ does not prevent it, because at $A = 0$, $c = 0$ the linear factor is still
   at its maximum (with a fixed $c\ne0$ it is not). An overlay node that normalises its product over the data channel,
   $Z(\theta) = \int \prod_i f_i(z)\, dz_{\text{data}}$, would: it makes the overlay a conditional density. For
   log-concave members this is a log-concave integral, so it is tractable by Laplace or quadrature in
   low dimension.
6. **Branch counts are measured by hand today.** `examples/calibration.md` counts recalled branches
   of learned implicit relations against analytic ones.

In Lean (`lean/Lenticulum/OverlayTropical.lean`): items 1 to 3 (`convexOn_overlay`, `convex_minimiser_unique`, `softPair_not_convex` for two equal weights at a temperature below $\lambda a^2$; `switchEnergy_eq`, `convexOn_logSumExp`, `convexOn_tropical`;
`logSumExp_bounds`, `tendsto_switchEnergy`), with whitened $y$ and offsets. The distance between $s\log\sum_k w_ke^{\cdot/s}$ and the maximum is at most $s\max(\lvert\log\min_k w_k\rvert,\lvert\log\sum_k w_k\rvert)$ for every $y$,
so only the normaliser of the noise gives the order $s\log s$. The law of the switches in the last section is `overlay_switch_law`. Not in Lean: items 4 to 6, and the sampler of the last section.

## What would count as an answer

- **A representation theorem.** Characterise the energies an overlay of linear constraints and
  fixed piecewise-linear factors represents (all differences of convex piecewise-quadratic
  functions?), and which of them are normalisable in a given channel.
- **A tractability result.** For which overlays are exact or provably good messages available
  (closed form, EP with convergence, a cluster node)? And what does the normalised overlay node cost?
- **A topology statement.** Relate the tropical hypersurface of a switching factor (its cells and
  their adjacency) to the homology of the learned relation's zero set at small noise. For instance,
  the number of branches of a query against the number of cells its line crosses.
- **A measurement protocol.** Persistent homology of the root sets of `implicit_roots` over a grid
  of queries ($\beta_0$, the components, as a branch count; $\beta_1$, the loops), compared with the analytic
  relation on the calibration benchmark, and used to choose the number of outcomes $K$ of a distilled
  switch.

## Why it matters here

- **Overlaid factors** (the Feature Backlog's "mirrored factors"): the identity in 2 says which
  overlays add expressive power (a concave, piecewise-linear member) and which do not (a convex one).
  It also suggests building the overlay as one node, exact like a cluster node, with an optional
  normaliser.
- **Distillation into a factor graph** (the LenticulumLM moonshot, [[Language Models]]; a diffusion model distilled
  subgraph by subgraph): each distilled piece needs a branch count and a connectivity. The tropical
  form gives the pieces, and persistent homology measures the target.
- **The calibration defects** (spurious and off-domain roots, merged branches) are questions about
  the topology of the smoothed relation against the data's.

## Leads

- **Verify 2 and 3 in more cases:** outcome-dependent $A_k$ or $Q_k$ (`RegimeFactor`). If the curvatures $A_k^\top Q_k^{-1}A_k$ differ, the pieces are
  different quadratics, and the limit is a minimum of quadratics, not a quadratic minus a tropical
  polynomial.
- **The overlay node** exists since 2026-11-05 for members with a cluster form (`OverlayFactor`,
  `lib/Mycelium.jl/src/overlay.md`), with the normaliser per joint outcome; it equals a cluster node
  of the members and the closed forms (`lib/Lenticulum.jl/test/overlay.jl`). Open: members with nonlinear energies
  (EP or Laplace), and the normalisation of the whole product, which gates the outcomes by $x$.
- **Dequantisation.** The passage from log-sum-exp to max as $s \to 0$ is Maslov's dequantisation. The
  temperature $s$ is the switch's noise, so annealing the noise is a path from a smooth mixture to its
  tropical skeleton, as annealing the field levels is for implicit relations (`calibration.md`).
- **Persistent homology** on the calibration benchmark's root sets: Ripser-style Vietoris–Rips over
  the found roots, per query line and over the whole grid.
- **Known not to work:** convex members alone, for several modes (1). A product of experts with log-concave experts is
  unimodal.

[[Universal Approximation by Switching Quadratics]] treats approximation at fixed and vanishing temperatures. [[Square-Root Factors and Gaussian Branches]] derives the branch integrals and [[Curvature of Soft Switches]] counts unstable directions after marginalising a switch.

## An exact generative overlay (derivation, 2026-12-22)

Consider several location switches with independent prior weights, shared noise across
each switch's outcomes, and optional ordinary Gaussian constraints. Stack their
whitened residuals as $Az-b(k)$, where $k$ lists the choices and
$b(k)=b_0+\sum_i d_i(k_i)$. A fixed row can supply a prior. The target joint density
is proportional to

$$
\left(\prod_i w_i(k_i)\right)\exp\left(-\tfrac12\|Az-b(k)\|^2\right).
$$

All weights are positive. Use Lebesgue measure on the continuous channels and counting
measure on the switches. No hard constraints are included. A law for every polarity,
including an empty clamp, requires $A$ to have full column rank. Otherwise the joint
is constant along a null direction. A particular slice can still be proper.

### Draw a switch assignment, then solve

Clamp $z_C=c$, write $B=A_F$, $d=b(k)-A_Cc$, $J=B^\top B$ and assume $B$ has full
column rank. Let $P=I-BJ^{-1}B^\top$. Orthogonal projection splits the squared residual
into its minimum $\|Pd\|^2$ and the squared distance from the least-squares solution
in the metric $J$. Integrating on the free coordinates therefore gives

$$
p(k\mid c)\ \propto\ \left(\prod_i w_i(k_i)\right)e^{-\|Pd\|^2/2},
\qquad z_F\mid k,c\sim\mathcal N(J^{-1}B^\top d,J^{-1}).
$$

The omitted Gaussian volume is common to all assignments. For outcome-dependent
coefficients or covariances retain the determinant of $J_k$ and the original Gaussian
normalisers. Given a draw of $k$, draw fresh standard normal noise $\epsilon$ in the
residual space and solve $B^\top(Bz_F-d-\epsilon)=0$. The solution has exactly the
stated covariance. Use a QR factorisation in practice. Drawing the switches from their
priors and then solving would miss the residual penalty. This supplies a case of
[[RQ-009 Calibrated Samples from an Energy in Every Polarity]] where a random solve
has the desired law by construction.

### Which switches interact?

Expanding the projected square gives a pairwise discrete model. For switches $i,j$
the cross term in the energy is $d_i(k_i)^\top P d_j(k_j)$. Subtract each switch's
reference offset from its choices and add it to $b_0$. With these centred choices
the edge vanishes exactly when all the cross terms vanish. Even disjoint residual
blocks can become coupled through the eliminated variables. A tree permits exact
sum-product and conditional sampling from the resulting messages. In general the
cost of discrete elimination depends exponentially on induced width. Recheck the
edges after a clamp changes $B$.

For an example take two scalar residuals $z-k_1,z-k_2$ with unit variance and
independent fair signs $k_i=\pm1$ before observing the constraints. The free slice
has $J=2$. Equal signs have residual energy zero and opposite signs have energy one.
Thus agreement has probability $1/(1+e^{-1})$. At $z=0$ the two signs instead
become independent and fair. An edit that fixes a variable can simplify inference.

### What the tropical approximation keeps

At positive temperature the exact smooth switch uses log-sum-exp. Replacing it by
a maximum gives a different energy. For a common positive definite precision $J$,
any energy of the form

$$
\tfrac12 z^\top Jz-\log\sum_k e^{a_k^\top z+c_k}
$$

is a proper shared-covariance Gaussian mixture by completing the square. Its means
are $J^{-1}a_k$ and masses are proportional to
$\exp(c_k+\tfrac12 a_k^\top J^{-1}a_k)$. In the hard maximum version each winning
cell has a quadratic energy. An interior minimum occurs precisely when its own mean
lies strictly inside the cell (merge identical terms first). Distinct active slopes
cannot give a local minimum at a tie, since every active quadratic would have to
be locally minimal there. For instance, the hard envelope of equal-variance Gaussians
centred at $\pm a$ with equal weights has two minima for every $a>0$. For unit
variance the smooth energy has derivative $z-a\tanh(az)$ and a unique minimum at
zero for $0<a<1$. Thus counting cells does not count smooth modes.

Use the hard version to propose assignments and the smooth model to score them.
A positive **addition** of a convex max-affine term to a positive definite quadratic
would instead leave a strictly convex energy. The sign matters.

### Measured (F16, 2026-12-24)

`bench/overlay_sampling.jl` chooses the switches by eliminating the projected pairwise
model and then draws $z$ by a least-squares solve with noise on the right-hand side.
The reference integrates $z$ separately for every assignment from the original energy.

- **Exactness.** On 200 random graphs (3 or 4 variables, 4 or 5 switches with 2 or 3
  outcomes) and all 2360 clamps the total variation between the two laws of the
  assignments is at most $3.4\cdot10^{-15}$. A cross term counts as zero only if it is
  below $10^{-13}$ of the size of the offsets and below $10^{-12}$. Conditional means and covariances agree
  to $7\cdot10^{-15}$.
- **Samples.** 100000 draws on each of 12 graphs have a total variation of 0.0082 from
  the exact law. Exact draws are expected to have about 0.0084 (normal approximation). No mean is off by more
  than 1.7 standard errors, no covariance by more than 2.4.
- **Known answers.** Two signs agree with probability $1/(1+e^{-1})$ on the free slice and
  $\tfrac12$ at $z=0$. In a cycle $z_1-z_2$, $z_2-z_3$, $z_3-z_1$ with offsets $\pm1$ and
  one anchor, the three signs are equal with probability $1/(1+3e^{4/3})=0.081$. Without
  the anchor the solver refuses the query, and one clamp makes it proper.

Two wrong ways to choose the switches, with the correct solve for $z$ (medians over the
clamps; error of the mean in posterior standard deviations):

| free variables | priors: total variation | mean | variance ratio | most probable: total variation | mean | variance ratio |
|---|---|---|---|---|---|---|
| 1 | 0.68 | 0.27 | 1.08 | 0.78 | 0.25 | 0.71 |
| 2 | 0.63 | 0.44 | 1.13 | 0.82 | 0.42 | 0.69 |
| 3 | 0.56 | 0.48 | 1.06 | 0.85 | 0.52 | 0.70 |
| 4 | 0.46 | 0.42 | 1.06 | 0.88 | 0.58 | 0.66 |

These are medians. Over all clamps the mean is off by up to 2.7 standard deviations with
the priors and 1.4 with the most probable assignment. The latter also loses about 30 % of
the variance in the median.

**Cost.** On a chain $z_{t+1}-z_t=\pm1$ with a weak row on every $z$ all pairs of switches
interact when everything is free, so the largest table is not smaller than the list of
assignments: with 15 switches it has $2^{15}$ entries. Routing takes 17 ms. With every third variable clamped the switches
interact only within groups of three. The largest table has 8 entries at every length,
and routing 15 switches takes 0.3 ms. One QR of 0.02 ms or less serves all assignments.
So the cost is decided by the clamp.
