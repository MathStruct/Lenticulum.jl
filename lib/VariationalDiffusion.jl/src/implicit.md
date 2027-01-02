#implementation

> Implicit inference and its backward pass for a diffusion model: a deterministic residual field,
> a solver that only reports roots it trusts, and an adjoint that turns one linear solve into
> gradients for parameters, inputs, anchors and precisions. The theory is in
> [[Implicit Diffusion Learners]] and [[Backpropagation through Implicit Inference]].

> Sources: code: `implicit.jl`; the trust-region solver (§11): Nocedal & Wright, *Numerical Optimization*, 2nd ed., ch. 4 and 7; Steihaug 1983; the ridge residual (§5): Genovese et al. 2014, Ozertem & Erdogmus 2011 (the ridge as the set where the gradient projected on the Hessian's normal eigenvectors vanishes; SCMS moves along the same projection of the mean-shift vector, here it is a Newton step)
>
> Bibliography: [[Bibliography#^nocedal2006numopt|Nocedal & Wright 2006]] · [[Bibliography#^steihaug1983cg|Steihaug 1983]] · [[Bibliography#^genovese2014ridge|Genovese et al. 2014]] · [[Bibliography#^ozertem2011scms|Ozertem & Erdogmus 2011]] · [[Bibliography#^li2023diffclassifier|Li et al. 2023]]
>
> Theory (CT-ML wiki): [Least Fixed Point](https://mathstruct.org/CategoryTheory-ML-Wiki/Least-Fixed-Point) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Reverse Derivative Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Reverse-Derivative-Category)

## 1. What is in the file

| name | is |
|---|---|
| `FieldNodes`, `field_nodes`, `noisefree_nodes` | the fixed $(t_k, \varepsilon_k, w_k)$ that make the field deterministic; for root queries `noisefree_nodes(n)` (no noise, one node per level) is the recommended choice (P10, `examples/nodes_calibration.md`). The constructor refuses a level outside $(0, 1]$ and a weight that is not positive and finite: the field divides by $\alpha_t$ and weights by $\lambda_t = \lambda\sigma_t/\alpha_t$, which vanishes at $t = 0$ (Q46; [[Universal Approximation for Implicit Diffusion Learners]] §1) |
| `ImplicitDiffusion` | the relation: a `NoisePredictor` plus a node set plus λ; `batched = true` evaluates one noise level per network call |
| `prior_field`, `prior_jacobian`, `prior_vjp`, `prior_jvp` | $g_\theta(z)$, the block of $\partial g/\partial z$ on chosen coordinates (`coords`), $(\partial g/\partial z)^\top w$ and $(\partial g/\partial z)\,v$ |
| `implicit_residual` | $r = g + \rho^2\odot(z - z_0)$ on the free coordinates |
| `implicit_infer` → `ImplicitSolution` | a root with a primal residual diagnostic, `iters`, `converged`, `stable`, and a choice of `DenseSolve()` or `KrylovSolve()` ([[krylov]]) |
| `implicit_pullback` | the adjoint: `(z₀ = …, ρ = …, ps = …)` |

## 2. Design decisions

- **Deterministic by construction.** RED-Diff redraws $(t, \varepsilon)$ every step; here the nodes are fixed, so inference is a function and the implicit function theorem applies. `field_nodes` uses antithetic pairs so that the $-\varepsilon$ control variate cancels exactly.
- **Polarity as a precision vector**, the same encoding as `precision_vector(f, polarity)`: `Inf` is a hard clamp, imposed by projection, never as a penalty.
- **The solver trusts Newton only where it should.** A Newton step is taken when the symmetric part of $J_{FF}$ is positive definite, with backtracking on $\lVert r_F\rVert$; otherwise a fixed descent step along the field. Newton is attracted to every root, saddles and maxima included; restricting it to locally convex regions keeps it on stable roots.
- **Two flags, not one.** `converged` (the residual is small) and `stable` ($\operatorname{sym}J_{FF}\succ0$) are separate, because a converged unstable root is on the zero set but not in the relation one wants.
- **The pullback refuses non-converged and unstable states by default.** The IFT says nothing about a non-root, and silently returning a gradient there is what made the first prototype diverge. An unstable root ($\operatorname{sym}J_{FF}\not\succ0$, a saddle or maximum for a gradient field) is not a member of the relation, so it is refused by default too; passing `allow_unstable = true` asks explicitly for the derivative of that branch where $J_{FF}$ is regular (L35). On `DenseSolve`, nonfinite entries and singular or nearly singular folds keep their own diagnosis before the stability check.
- **No AD dependency.** The input Jacobian has a finite-difference fallback (`epsilon_jacobian`); the parameter VJP is an interface method (`epsilon_vjp_params`) that closed-form predictors implement exactly and a Lux network gets from the AD backend in its `ad` field ([[backends]]). A model with no parameters skips it.

## 3. Implementation difficulties

1. **The tolerance floor.** The field of a narrow mixture at small $t$ has a floating-point noise floor around $10^{-11}$ (it scales like $1/\sigma_t$). An absolute tolerance of $10^{-11}$ made a third of the solves "fail"; the tolerance is relative, `tol * (1 + ‖z‖)`.
2. **The prototype's solver.** A version with a fixed descent step in non-convex regions and an energy line search dropped about 60% of solves during training, and its training stalled at RMSE 0.15. The package's solver (Newton where convex, residual backtracking) dropped none and reached 0.012.
3. **Smoothing levels.** With RED-Diff's training range of noise levels, the deterministic field of a circle has its only root at the centre. The default `levels` stop at $t = 0.05$; the trade-off is measured in [[Implicit Diffusion Learners]] §5.
4. **Dense Jacobians.** The block $J_{FF}$ is formed densely by default, which is fine while few coordinates are free (§6) but not when a whole image is free. `linsolve = KrylovSolve()` uses shared GMRES or MINRES for the Newton step and adjoint, and Lanczos for stability ([[krylov]]).

## 4. How it is tested

`test/runtests.jl`, against the closed-form mixture of [[analytic]] and the Gaussian oracle:
- the field equals $\nabla\Phi$ and its Jacobian is symmetric;
- both branches of the circle are found, and they merge near the branch point;
- the smoothing bias is monotone in the levels and matches $R - (s^2+\sigma^2/\alpha^2)/(2R)$;
- noise-free roots are Tweedie fixed points;
- noise-free nodes over several levels give the gradient of the once-smoothed potential, and on the
  ring about half the radial bias of `field_nodes` with 200 pairs per level at the same levels (ratio
  0.4–0.6; with 8 pairs, as on the calibration benchmark, the reviewer of P10 measured 0.38 at $t \le 0.1$);
- the Gaussian root and its derivative match the closed form;
- every adjoint cotangent matches finite differences of the full solve;
- training through inference reduces the loss by more than 50×;
- the Krylov solver, adjoint, Laplace marginals and mixtures agree with the dense ones, and `prior_jvp` equals $Jv$ on every backend;
- Zygote through `implicit_infer` (its `rrule`) equals `implicit_pullback` and finite differences;
- the free-coordinate block equals the slice of the full Jacobian and `prior_vjp` equals $J^\top w$, for the closed form, finite differences, Zygote, ForwardDiff, Enzyme, energy networks, products and (separate suite) Reactant; batched and unbatched nodes give the same field, Jacobian, answer and gradient;
- `implicit_roots` finds both branches of the circle, and the Laplace covariance of a Gaussian
  query equals the closed form $1/(\kappa + \rho^2)$.

## 5. All answers, and how sure (`answers.jl`)

Two functions build on `implicit_infer` without changing it.

**`implicit_roots`** solves from `z₀` and from perturbed starts (normal on the free coordinates,
the clamped ones fixed), keeps converged and stable answers, and removes duplicates. For an
energy-parametrised predictor the answers are ordered by the query's energy. On the circle,
"$y$ given $x = 0.6$" returns both branches; near $x = \pm 1$ they merge into one. It finds
what its starts reach: no guarantee of completeness
([[Open Problems in Implicit Diffusion Learning]] T1). To train on a target with several valid answers, take the root nearest to
it and call `implicit_pullback` there; a branch that the starts miss biases this ([[branch_exploration]]).

**`implicit_laplace`** inverts the symmetric part of $J_{FF}$, the residual's Jacobian on the
free coordinates at the answer, which is the curvature of the query's energy. The subtle part
is the units. With $x_k = \alpha_k z + \sigma_k\varepsilon_k$ and $\varepsilon_\theta = -\sigma_t\nabla_x\log p_t$,

$$
g(z) = \nabla_z\Bigl[\sum_k w_k\,\lambda\,\frac{\sigma_k^2}{\alpha_k^2}\bigl(-\log p_{t_k}(x_k)\bigr)\Bigr] + (\text{terms linear in } z),
$$

so the prior term is a sum of smoothed negative log-densities with weights
$\lambda\sigma_k^2/\alpha_k^2$. They sum to one exactly when $\lambda = 1/\sum_k w_k\sigma_k^2/\alpha_k^2$,
`density_lambda(schedule, nodes)`, and then the energy is a proper negative log-density in
the units of the clamp's Gaussian likelihood, and the covariance is in data units. The
linear terms come from the noise draws and cancel for antithetic nodes. For queries with only
hard inputs and free outputs, λ scales the curvature and leaves the answers unchanged.

On the circle with this λ, the standard deviation of $y$ is 0.135 at $x = 0$ (the smoothed
ring's width: data width 0.05 combined with the noise levels gives about 0.12), 0.17 at
$x = 0.6$ (the vertical line crosses the ring obliquely), and it grows towards the branch
points (0.31, then 0.41) and off the circle (0.53). Calibration is to the density **smoothed
at the field's noise levels**, so it is wider than the data's own spread, the same smoothing
that biases the answers inwards ([[Implicit Diffusion Learners]] §5).

**`laplace_belief`** returns that covariance as a `GaussianBelief` (marginalised onto chosen
free coordinates), and **`implicit_mixture`** combines all answers into a `MixtureBelief`. Its
weights are Laplace estimates of each answer's probability mass,
$w_k \propto e^{-E(z_k)}\,\det(\Sigma_k)^{1/2}$, with $E$ the query's energy. That needs an
energy: energy networks have one, and so does the closed-form mixture, whose energy is the
same formula with $E_\theta = -\log p_t$ in closed form (so ordering in `implicit_roots` uses it
too). With $x = 0.3$ on a circle whose upper half carries three times the data, the upper
answer gets weight 0.78. The unweighted circle gives 0.54 rather than 0.5, because the field's
random noise draws are not symmetric; the ratio of the two odds is 3.0. For plain ε-networks
the weights are equal.

**`coverage`** (`coverage.jl`) says whether an answer lies where the model has seen data: the
distance to the nearest data point, the denoiser's reconstruction error and the energy, each as
a p-value against held-out points. A clamp off the relation still converges, and is flagged
there ([[coverage]]).

**`round_trip`** (F3) asks the same question of the model alone, in data units. It reverses the
query: the hard-clamped coordinates $C$ are freed, every other one is clamped at the answer, and
`implicit_infer` solves back from the answer. The result is $\lVert z'_C - z_{0,C}\rVert$, how far the
clamps move. An answer on the relation is already a root of the reversed query and stays; a
query off the relation ($x = 1.3$ on the circle) has its root on the smoothed density's ridge,
and the reversed query walks $x$ back onto the relation. For a radially symmetric density the
modes of both slices lie on the same mode circle, so on the closed-form ring the distance of an
answer on the relation is zero up to the field's discreteness, and from $x = 1.3$ it is $1.3 - R'$
with $R' \approx 0.99$ the smoothed ring's mode radius (test "round trip: …"). A reversed solve that
does not converge to a stable root gives `Inf`.

It costs one more solve per answer and needs no data and no reference set, unlike `coverage`.
What it does not see: an answer on a wrong branch is on the relation and passes (T1), and with
a smoothing bias larger than the tolerance an answer on the relation fails. It also fails answers
where the relation runs parallel to the clamped coordinates (the top of the circle for "$y$ given
$x$"): the reversed query is ill-conditioned there and does not return to the clamp, so the check
asks for local invertibility in the reverse direction as well as membership. Its effect on the
calibration benchmark is in `examples/calibration.md`.

**`ridge_residual`** (F3) tests membership alone, from the field at the answer, with no further
solve. The relation is the ridge of the smoothed density (Genovese et al. 2014; Ozertem & Erdogmus
2011): across it the field pulls back, along it the field may still
drift where the density varies along the relation. With $S$ the symmetric part of the full Jacobian
$\partial g/\partial z$ (clamped coordinates included), $V$ its eigenvectors of the $k$ largest
eigenvalues $\Lambda$ ($k$ the codimension, by default the number of free coordinates) and $g$ the
field, the normal Newton step

$$
\delta = V\Lambda^{-1}V^\top g(z)
$$

is the first-order displacement to the ridge, and $\lVert\delta\rVert$ its distance in data units. The
tangential part of $g$ is dropped, and that is the difference from the full score's norm. For a
Gaussian the field is affine with a symmetric Jacobian that shares the covariance's eigenvectors,
so the step is exact: the distance to the major axis through the root (codimension 1), or to the
root itself (codimension 2), to $10^{-8}$; the weight λ scales $g$ and $S$ alike and cancels (test
"ridge residual: …"). On the closed-form ring the answers for $x = 0$ and $x = 0.6$ are within
$2\cdot10^{-3}$ of the ridge with a radial normal, the projection from $x = 1.3$ is $1.3 - R'$ away to
$0.01$, and at $x = 0$, the top, the round trip moves the clamp by about 0.2 where the ridge
residual passes. When a normal curvature is not positive the field does not pull back across, and
the distance is `Inf` (the ring's centre). The result also carries the eigengap between normal and
tangential curvatures: where it is small (a crossing of two branches, an isotropic blob) the normal
directions, and so the distance, are not well determined.

What it does not do: the Jacobian is formed in full, one derivative pass per coordinate and level,
so there is no matrix-free version for a state as large as MNIST's (`query_report` skips it with
`KrylovSolve`); the codimension must be known or assumed; a non-conservative field (a trained
ε-network) is judged by its Jacobian's symmetric part; and, like the round trip, an answer on a
wrong branch passes. Its effect on the calibration benchmark is in `examples/calibration.md`.

What is still missing: λ chosen for calibration is not always the λ one wants for balancing soft
evidence.


## 6. Cost: free-coordinate blocks and batched nodes

Every consumer of the Jacobian needs only a block of it: the solver and its stability check need
$J_{FF}$, the Laplace covariance needs $J_{FF}$, and the adjoint needs $J_{FF}$ and
$J_{FC}^\top\lambda$. So `prior_jacobian(m, z, ps, st; coords = free)` computes only $J_{FF}$, and
`prior_vjp` computes $J^\top\lambda$ (hence $J_{FC}^\top\lambda$) without forming $J$. The cost
then grows with the number of **free** coordinates, not with the dimension:

| backend | the block $J_{FF}$, per noise level | $J^\top w$ |
|---|---|---|
| none (finite differences) | $2\lvert F\rvert$ forward passes along the free coordinates | from the per-node Jacobian (slow; small $n$ only) |
| `GaussianMixtureEps` | closed form, restricted | closed form |
| DifferentiationInterface | one Jacobian of $u \mapsto (\sum_b w_b\,\varepsilon(x_b + Pu))_F$, a map $\mathbb R^{\lvert F\rvert}\to\mathbb R^{\lvert F\rvert}$: $\lvert F\rvert$ JVPs or VJPs | one input VJP |
| energy networks | the Hessian of $\sum_b w_b E(x_b + Pu)$: $\lvert F\rvert$ Hessian-vector products | one HVP |
| Reactant | $\lvert F\rvert$ compiled input VJPs | one compiled VJP |

All columns move together with $z$ ($x_b = \alpha z + \sigma\varepsilon_b$), so one derivative of the
weighted sum over a noise level's nodes covers all of them.

**Batching.** With `batched = true` the nodes of one noise level go through the network as the
columns of one matrix, for the field, the block, the VJPs and the parameter cotangent: 8 calls
instead of 64 with the default nodes. It is opt-in because the predictor must accept a matrix at
a scalar time; the closed-form mixture does not.

**Measured** (an MLP $802 \to 256 \to 256 \to 794$, 64 nodes, Zygote, CPU), a query with 10 of 794
coordinates free, as in the MNIST classification of [[MNIST in Both Directions]]:

| | time |
|---|---|
| full $794\times794$ Jacobian, as every solver iteration used to compute it | ≈ 26 s (batched; unbatched is slower) |
| the $10\times10$ block, unbatched | 0.74 s |
| the $10\times10$ block, batched | 0.04 s |
| the field, unbatched / batched | 3.1 ms / 1.0 ms |

With ForwardDiff the block costs 0.04 s either way: forward mode already pays per free coordinate.

**Many free coordinates** (the image generated, the label clamped: 784 of 794 free) make the block
itself the cost: one dense $784\times784$ block takes 33 s. With `KrylovSolve` a whole
`implicit_infer` takes 1.1 s (two Newton iterations), the adjoint 0.24 s and a Laplace marginal on
ten coordinates 0.8 s; one Jacobian-vector product costs 3.2 ms and one vector-Jacobian product
5.7 ms ([[krylov]] §4).

## 7. Many queries at once (`many.jl`)

Each column's solution stores the residual in the primal type of its coordinates. The state
vector can still carry AD tangents. The constructor applies the same rule to single solutions
(`test/runtests.jl`, “ImplicitSolution keeps a primal residual”).

`implicit_infer_many(m, Z₀, ρ, ps, st)` solves the columns of `Z₀` as separate queries with
one polarity. Each query keeps its own Newton or descent step, backtracking, stability test and
stopping rule in ImplicitSolvers' `solve_columns`. Both inference entry points call that
driver. The batched adapter builds full states from the active free coordinates and supplies
the field, scale, Jacobian blocks and, for the trust region, the merit. Per iteration, one
call per noise level evaluates the field of all unfinished queries. The
free-coordinate blocks of all of them come from one more call per level, which stacks the
$\lvert F\rvert$ directions as copies of the inputs side by side: JVPs in general, VJPs (rows)
when the predictor has an AD backend. The blocks are dense, so this suits few free coordinates,
which is classification's shape.

The answers are those of `implicit_infer`, query by query: equal to $10^{-10}$ on the circle,
with the same iteration counts, and to $10^{-6}$ for a Lux network with every backend, batched or
not (tests). On the CPU the gain is small: 1.9 s against 2.6 s one by one, for 100 queries with finite
differences, where the network's cost dominates. On a GPU it is the difference between 24 ms and
1.8 ms per query and iteration ([[energy_network]] §8).

## 8. Classification: categorical answers

`implicit_classify(m, z₀, ρ, ps, st; label, classes)` makes the label coordinates free, starts
the solver from every class code (the columns of `classes`, e.g. one-hot vectors), and reads the
`implicit_mixture` on the label coordinates as a class with `categorical_answer`. Each root goes
to its nearest code, and the Laplace masses of the roots of a class are summed. Roots at least
half the smallest distance between two codes away from every code are reported as `unassigned`
mass, not dropped and not renormalised away. The answer keeps the mixture it was read from. With
a matrix of queries, `implicit_classify` solves all queries from all codes in one
`implicit_infer_many`, and batches the Jacobian blocks and energies of the roots as well.

**Measured** on three classes in the plane with one-hot labels (closed-form mixtures, width
0.15, `density_lambda`), against the exact posterior $p(\text{class}\mid x)$ of the data:

| $x$ | answer | exact |
|---|---|---|
| a class centre | 1.000 | 1.000 |
| on the boundary between two classes | 0.500 / 0.500 | 0.500 / 0.500 |
| 0.02 off the boundary | 0.713 / 0.287 | 0.744 / 0.256 |
| 0.04 off | 0.860 / 0.140 | 0.895 / 0.105 |
| 0.06 off | 0.939 / 0.061 | 0.961 / 0.039 |

Within 0.04 everywhere, and slightly less confident than the data. This is the smoothing: the
answer is the posterior of the density smoothed at the field's noise levels, which is wider
than the data's. A query far from every class ($x = (3, 3)$) is still answered with certainty
(class 3, the nearest). Classification inherits the extrapolation problem, and `coverage` is the
flag for it ([[coverage]]).

## 9. Conditional fields: block levels

With a predictor with noise blocks ([[predictor]] §6), `ImplicitDiffusion(pred, nodes; levels)`
says, per block, whether it is annealed with the nodes (`nothing`) or held at a fixed level.
`conditional_levels(pred, ρ)` holds every fully clamped block at `tmin`: the network sees the
clamp clean at every node, and the field on the free coordinates is the smoothed conditional
score instead of the joint score at a common level. The node input is
$\alpha_k\odot z + \sigma_k\odot\varepsilon_k$ with $\alpha$, $\sigma$ per coordinate. The weight of coordinate $i$ at a
node of level $t$ is $\lambda\,(\sigma_t^2/\alpha_t^2)\,\alpha_i/\sigma_i$: RED-Diff's $\lambda\sigma_t/\alpha_t$ on the annealed
blocks, and chosen so that the field of an energy network stays the gradient of

$$
U(z) = \sum_k w_k\Bigl[\lambda\tfrac{\sigma_k^2}{\alpha_k^2}\,E(x_k, \tau_k) - \varepsilon_k^\top(\lambda_\cdot\odot z)\Bigr],
$$

which `implicit_energy` returns. The Jacobian block on the free coordinates gains the factor
$\lambda_i\alpha_j$; the VJP scales the cotangent by $\lambda$ before the network and by $\alpha$ after.
Without `levels` every formula reduces to the scalar one, and the tests check that a blocked
predictor with every block annealed gives the unblocked relation.

**What it changes: the bias against conditioning (T2).** On the unit circle (48 narrow
components), query $y$ given $x$, 19 values of $x$ in $[-0.9, 0.9]$, the radius of the stable
answers (exact: 1):

| field levels | joint field (x smoothed too) | x held clean |
|---|---|---|
| 0.002–0.05 | 0.978 ± 0.008 (18/19 stable) | 0.993 ± 0.011 (19/19) |
| 0.05–0.2 | 0.637 ± 0.135 (18/19) | 0.775 ± 0.048 (19/19) |

Smoothing $x$ as well pulls the joint answer inwards; holding the clamp clean leaves only the
smoothing in $y$. It does not remove the bias, which now comes from the free coordinates alone.
Tested: field = $\nabla U$, Jacobian against finite differences, adjoint against finite
differences in the clamp and in a mixture mean, batched against unbatched, many queries
against single ones, a Lux energy network on JLArrays.

## 10. Single roots, tolerances, continuation

The scalar and batched score-based solvers choose the default tolerance from the arithmetic
of the field. They pass `Tolerance(atol = tol, rtol = tol)` to `solve_columns` with the norm
of the full state as the scale. The driver compares with `tol + tol * norm(z)`. The Krylov
Newton step uses shared GMRES or MINRES.

Found on MNIST ([[MNIST in Both Directions]] §6; Open Problems I13):

- **Probabilities from a single root.** When a classification query has one stable root, the
  Laplace mixture gives the class probabilities 0 and 1. `categorical_answer(mix, classes;
  temperature = τ, cov_scale = κ)` instead reads each root's Gaussian as evidence about the code:
  $p(k) = \sum_j w_j\,\mathcal N(c_k;\ \mu_j, \kappa\Sigma_j + \tau^2 I)/\sum_l \mathcal N(c_l;\ \mu_j, \kappa\Sigma_j + \tau^2 I)$. A root
  between two codes splits its mass between them. `calibrate_temperature(answers, classes,
  truth)` fits τ and κ by maximum likelihood on held-out answers (alternating golden sections
  over $\log\tau$ and $\log\kappa$). Tests: for answers drawn as $\mathcal N(c_k, 0.7^2 I)$ it recovers
  $\tau = 0.7$, and for a covariance twice too wide in standard deviation $\kappa = 1/4$. On MNIST the
  Laplace covariance is too wide (κ = 0.45), and with both parameters the probabilities have a
  calibration error of 0.009 ([[MNIST in Both Directions]] §7). `implicit_classify` passes both on.
- **Unassigned mass as a coverage flag.** `coverage(ref, z; unassigned)` returns the mass and
  sets `flagged` when $p < \alpha$ or at least half the answer lies between the codes.
- **Tolerances that follow the arithmetic.** `tol` defaults to `default_tolerance(m, z, ps)`,
  $\max(10^{-9}, 30\,\epsilon)$ for the type the field is computed in: the parameters' type on a
  device (Float32 on a GPU gives about $3.6\cdot10^{-6}$), and on the CPU the promotion of parameters
  and state (Float32 weights against a Float64 state compute in Float64, so $10^{-9}$). A Float32
  field's rounding floor is 10 to 15 $\epsilon$ relative, with 10 free coordinates and with 784 (§11);
  the first version, $10\,\epsilon$, sat on it, and solves stalled just above. A state that is coarser than the
  field sets the tolerance (Q54). `ImplicitProx`, `ProxDM` and `prox_infer` use the same default; until Q54 theirs
  was a fixed $10^{-9}$, which no solve in Float32 reaches. Test: `test/q54_float32.jl`. Checked on CUDA in `Float32`
  (2026-12-28, `54fee5d603`, RTX 3080, CUDA.jl 6.6.0, CUDA runtime 13.5.0, Julia 1.13.1): `DiffusionFactor` messages
  with `ImplicitProx` and the default tolerance (`tol = nothing`) match CPU `Float64` for both `EnergyNetwork` with
  reference (`:polarity` and `:belief`, `:point` / `:gaussian` / `:mixture`, single and mixture evidence, `Float32` and
  `Float64` beliefs; 14 cases, max difference $4.6\cdot10^{-6}$) and score `MLP` (`AutoZygote`, 12 single-evidence
  cases, max difference $2.2\cdot10^{-4}$), keeping `Float32` beliefs for `Float32` evidence (`104/104` assertions);
  `GaussianMixtureEps` is a host analytic oracle whose `epsilon` bypasses `DeviceTransfer`.
- **Precise evidence (Q58).** The state is a floating-point number, so $\rho_i^2(z_i - z_{0,i})$ moves in steps of about
  $\epsilon\rho_i^2\lvert z_i\rvert$. In Float32 that is above the default tolerance from $\rho_i^2\approx300$, and a query answered to the last
  digit did not count as converged (LP-124). A looser norm would also accept errors on the other coordinates. With the default tolerance the
  solver now decides on

  $$
  e_i = \max\bigl(\lvert r_i\rvert - u\,\epsilon\,\rho_i^2\max(\lvert z_i\rvert, \lvert z_{0,i}\rvert),\ 0\bigr),\qquad
  \lVert e\rVert \le \mathrm{tol}\,(1 + \lVert z\rVert),
  $$

  with $u$ = `evidence_ulps` = 2 and $\epsilon$ of the state's type. This is a backward error: changing the target $z_{0,i}$ by $\delta_i$ changes $r_i$ by
  $-\rho_i^2\delta_i$, so an accepted $z$ meets the old bound for targets moved by at most $u\,\epsilon\max(\lvert z_i\rvert,\lvert z_{0,i}\rvert)$. A coordinate without evidence has no
  allowance. The line search and the trust region's residual comparison use $\lVert e\rVert$ as well, since progress on a soft coordinate is
  invisible in $\lVert r\rVert$ beside a large rounding error. The Newton direction $d=-J^{-1}r$ also decreases $\lVert e\rVert$ at first order: with the
  allowance held fixed, the slope of $\tfrac12\lVert e\rVert^2$ along it is $-\sum_i e_i\lvert r_i\rvert\le-\lVert e\rVert^2$. `residual` stays $\lVert r_F\rVert$ and can be above the bound of
  a converged answer. An explicit `tol` is met by the whole residual, unless `evidence_ulps` is given too. `implicit_infer_many` and `ImplicitProx`
  follow the same rule. Test: `test/q58_precise_evidence.jl`, against closed forms.

  Limits. The scale $1+\lVert z\rVert$ is the old one, over all coordinates, so a large coordinate still loosens the test of a small one. An error $\delta$ on
  a coordinate of curvature $\kappa$ is seen only if $\kappa\delta$ exceeds the bound. The allowance covers the evidence term, not the rounding of a field with a large
  curvature of its own. The Gauss–Newton model (`:trust_region` without an energy) squares the condition number, so in Float32 it can stall under precise evidence.
  `ProxDM`, and the extra solve of the flatness check for `generators` ([[orbits]]), keep their tolerances.
- **Continuation in the noise level.** `implicit_infer(…; continuation = (8, 3))` solves first
  with every node's level multiplied by 8 (capped at 1), then by 3, each from the previous
  answer, then the actual relation. A smoother field has fewer, wider basins. With
  Newton-or-descent it is not a general cure: on the circle a high level smooths both branches
  into one blob centred on the origin, and the continuation stops at the symmetric point between
  them (from $x = 0.6$, $y = 3$ the plain solve finds the branch $y = 0.78$ in 5 iterations; the
  continuation ends at $y = 0.06$, unstable). With the trust region (§11) it walks off that point
  onto a branch. It is for starts far from every basin with a single plausible answer,
  such as a clamped label and a blank image: on MNIST, 3–4 of 10 modes with 784 free pixels
  converge with it and none without, at five to nine times the cost
  ([[MNIST in Both Directions]] §7).

## 11. A trust-region solver

Newton-or-descent takes a Newton step where $\operatorname{sym}J_{FF}$ is positive definite and a fixed
descent step along the residual elsewhere. Far from a basin, and in non-convex regions, the
descent steps are too short and the Newton steps are not taken, so the iteration stalls.
`implicit_infer(…; method = :trust_region)` is a trust-region method on a merit function
(Nocedal & Wright 2006, ch. 4):

- **with an energy**, the query energy $Q(z) = U(z) + \tfrac12\lVert\rho_F(z_F - z_{0,F})\rVert^2$,
  whose gradient is the residual and whose Hessian is $\operatorname{sym}J_{FF}$. An indefinite
  model can step along negative curvature. If a start already satisfies the root tolerance,
  the solver returns that point and reports its stability.
- **without one**, $\tfrac12\lVert r_F\rVert^2$ with the Gauss–Newton model (Levenberg–Marquardt), which
  can stop at a minimum of the residual that is not a root; `converged` then says so.

The iteration and quadratic steps live in ImplicitSolvers ([[descent]]). VariationalDiffusion
supplies the merit choice, a symmetric free-coordinate model for `DenseSolve` or Hessian-vector
products for `KrylovSolve`, and the stability check. The driver shrinks the radius to a quarter
of the step norm or doubles it according to the ratio of actual to predicted decrease. It uses
the arithmetic epsilon supplied by `_arith_eps` to switch to the residual comparison when
merit rounding dominates and to stop when the radius drops below the precision floor.

`method = :auto`, the default, uses it for relations with an energy (energy networks, mixtures,
products of them) and Newton-or-descent otherwise. `implicit_infer_many` has the same method for
many queries: each query keeps its own radius and acceptance test, and the residuals, Jacobian
blocks and energies of all unfinished queries, and of their trial points, are evaluated together.
Each query's answer and iteration count are those of `implicit_infer` (a test, on the circle from
28 starts including far ones).

**Measured.** On the circle (y given x, 20 values of $x$ and 8 starts each, 50 iterations at
most):

| | converged and stable | mean iterations |
|---|---|---|
| Newton-or-descent | 122/160 | 18.3 |
| trust region (dense or Krylov, identical) | **160/160** | **6.6** |

On MNIST, modes with the label held and 784 free pixels ([[MNIST in Both Directions]] §7, at most
50 iterations):

| start | method | converged and stable | median residual | iterations | time per mode |
|---|---|---|---|---|---|
| blank image | Newton-or-descent | 0/10 | 2.9 | 50 | 22 s |
| blank image | trust region | **10/10** | $6\cdot10^{-5}$ | 16 | **6 s** |
| a sample | Newton-or-descent | 0/10 | 16 | 50 | 19 s |
| a sample | trust region | **9/10** | $6\cdot10^{-5}$ | 37 | 6 s |

Continuation in the noise level with Newton-or-descent reached 3–4 of 10 at 120–220 s per mode;
the trust region needs neither it nor the time.

On easy queries it costs a little more. MNIST classification (one start per query, batches of
1000, 1000 tuning images) converges for every query with either method, with the same
accuracy; the trust region takes 15.7–67.7 ms per query against 13.1–66.4 ms for Newton-or-descent
(2–20% more, for the energy it evaluates at each trial point). For large batches of easy
queries `method = :newton` is the faster choice. Getting there needed the tolerance fix of §10:
the solves first stalled at residuals of $5\cdot10^{-5}$, just above a tolerance of $10\,\epsilon$.

## 12. What a query costs (`cost.jl`)

Root finding and the diffusion classifier (Li et al. 2023) read the same network. Counting the
network passes each makes per query, and weighting them by their measured cost per column,
predicts which is cheaper:

$$
\text{root finding} \approx S\bigl[(I+1)\,N\,(|F|\,c_d + c_\varepsilon) + (I+1)\,N\,c_E\bigr],\qquad
\text{classifier} \approx K\,M\,c_\varepsilon,
$$

with $S$ starts, $I$ iterations, $N$ field nodes, $|F|$ free coordinates (one input derivative
each per node, for the Jacobian block), $K$ classes and $M$ noise draws; the trust region adds
the energy $c_E$ at each trial point, Newton-or-descent a trial residual instead.
`pass_costs(pred, X, t, ps, st; directions)` measures $c_\varepsilon$, $c_E$ and $c_d$ at the batch width
the solvers use; `root_cost`, `classifier_cost` and `break_even_classes` evaluate the formulas.

**Measured on MNIST** (block model, image held clean, levels 0.05–0.2, 16 nodes, 1000 tuning
images, RTX 3080): per column $c_\varepsilon$ = 2.9 µs, $c_E$ = 1.1 µs, $c_d$ = 15.1 µs (a Hessian-vector product,
forward over reverse, about five ε evaluations).

| | measured | predicted | accuracy |
|---|---|---|---|
| root finding, Newton-or-descent (3.0 iterations) | 15.1 ms | 10.0 ms | 95.0% |
| root finding, trust region (3.8 iterations) | 18.5 ms | 11.9 ms | 95.0% |
| diffusion classifier, 10 × 32 draws | 3.1 ms | 2.0 ms | 93.9% |
| diffusion classifier, 10 × 128 | 10.7 ms | 8.1 ms | 94.2% |
| diffusion classifier, 10 × 256 | 21.5 ms | 16.2 ms | 93.7% |

The predictions are 1.3 to 1.6 times too low: host-side work (assembling node inputs, transfers,
narrower calls as queries leave the batch) is not counted. It is similar for both methods, so
the **ratio** is right within 10% (5.0 predicted against 4.9 measured for Newton, 6.0 against
6.0 for the trust region, at 32 draws), and the ratio decides which to use.

**What it says.**
- With one-hot labels, $|F| = K$: root finding's cost grows with the classes as fast as the
  classifier's, with a larger constant ($N(I+1)\,c_d$ against $M\,c_\varepsilon$ per class). It is never
  cheaper; here 5–6 times dearer at 32 draws.
- With a label code of fixed dimension $d$ (an embedding instead of one-hot), root finding's cost
  is fixed and the classifier's grows with $K$. At these units (the classifier called in wide
  batches, 2.9 µs per ε; in chunks of 100 as measured above it costs twice that) it is cheaper above
  $K^\ast \approx 10d + 4$ classes (Newton-or-descent; $12d + 3$ with the trust region): about 45
  classes for a 4-dimensional code, 110 for a 10-dimensional one.
- The classifier's accuracy did not grow with more draws (93.7–94.2% from 32 to 256), one point
  below root finding's. Where accuracy matters, the comparison is not at equal accuracy at all.
- The derivative passes dominate: $|F|\,c_d$ is about 50 times $c_\varepsilon$ here. Halving the nodes halves the
  cost; Newton-or-descent is cheaper than the trust region on easy queries; a cheaper Jacobian
  block (fewer directions by Krylov, or a reverse-mode Hessian) is where root finding gains most.

Related: [[analytic]], [[reddiff]], [[factor]], [[energy_network]], [[krylov]], [[sampler]], [[Deterministic Relaxation]], [[Inference Signatures]],
[[The Implicit Diffusion Factor as a Statistical Game]]

## Singular Jacobians in the pullback; non-conservative Laplace (2026-11-04, LP-023)

- The dense `implicit_pullback` solve refuses a free-block Jacobian that is singular to working
  precision ($\kappa \cdot \varepsilon \ge 10^{-2}$, on a primal host copy with AD duals stripped; $\kappa$ was $\mathrm{cond}_1$ and is since Q69 the scaled condition number of [[report]] §3). At a fold or branch
  point the implicit function theorem does not apply, and the solve returned Inf/NaN. Tikhonov
  damping, which one review proposed, would return a gradient of a different problem silently.
  The solve uses `ImplicitSolvers.adjoint_solve` after the conditioning check. The Krylov path
  passes the transposed Jacobian action to shared GMRES or MINRES and warns when it stops short.
- `implicit_laplace` of a field that is not a gradient (a noise predictor that is not an energy
  network) returns the inverse of $\operatorname{sym} J_{FF}$, which is then a local-curvature measure, not a
  posterior covariance; the docstring says so and a warning fires when
  $\lVert J - J^\top \rVert > 2 \cdot 10^{-6} \lVert J \rVert$.

Tests: `test/review_singular.jl` (a stub relation supplies the Jacobian).

## Unstable roots in the pullback (L35, 2026-12-30)

`implicit_pullback` previously refused only non-converged states, not converged unstable roots
($\operatorname{sym}J_{FF}\not\succ0$, a saddle or maximum), where [[Backpropagation through Implicit Inference]] §6
says not to backpropagate even though the IFT formula still gives the derivative of that branch
when $J_{FF}$ is invertible.

`implicit_pullback` now takes `allow_unstable::Bool = false` and checks refusals in strict order:

1. **Non-converged** (`!sol.converged`): always throws `ArgumentError`, even with `allow_unstable = true`.
2. **Orbit checks** (`!isempty(generators)`): tangent validation and readout invariance along the orbit run before the linear system is formed.
3. **Nonfinite or singular / nearly singular $J_{FF}$** (`DenseSolve`, including lifted $J_{FF}$ with `generators`):
   checked on a floating-point primal host copy (`float(LenticulumCore.stop_gradient(Matrix(Jff)))`)
   **before** stability, so nonfinite entries get a nonfinite diagnosis and a fold or branch point
   always keeps its `"singular or nearly so … a fold or branch point"` diagnosis regardless of
   `sol.stable` or `allow_unstable`. Since Q69 the condition number is scaled by the terms of $J_{FF}$
   ([[report]] §3), so cancellation near zero is caught in a 1×1 free block too. Known limits: cancellation inside
   the relation's own Jacobian is not seen there; `KrylovSolve` forms no $J_{FF}$ and has no dense singularity
   check.
4. **Unstable root**: refused by default (`allow_unstable = false`) when `!sol.stable` or, with
   `DenseSolve`, when `!_stable(primal)` (a saddle or maximum for a gradient field, or a
   non-dissipative point for a general field). Passing `allow_unstable = true` computes the exact
   IFT branch derivative of that regular root.

`KrylovSolve` forms no $J_{FF}$, so it has no dense singularity check and relies on `sol.stable`
alone; with `allow_unstable = true`, MINRES (symmetric energy models) and GMRES both solve regular
indefinite adjoint systems. The `ChainRulesCore.rrule` of `implicit_infer` calls `implicit_pullback`
with the default `allow_unstable = false`, so AD through `implicit_infer` refuses unstable roots.

Tests: `test/l35_unstable_pullback.jl` (refusal vs `allow_unstable = true` on the same saddle and
maximum roots against Newton/closed-form/FD oracles, singular folds keeping the fold diagnosis across
all flag/opt-in combinations, randomized indefinite `Float64`/`Float32` dense and Krylov systems,
orbits with `generators`, Zygote `rrule`, ForwardDiff Duals, and all-clamped queries; Krylov fold
diagnosis recorded as `@test_broken`).

## To which condition number a gradient is valid (Q68, 2026-12-31)

Measured by `test/q68_implicit_gradients.jl` (slow tier) on random relations with four free coordinates and a prescribed
condition number $\kappa$ of $J_{FF}$, six instances for each $\kappa$, one noise level, against a 256-bit root and a
derivative written by hand. "Curved" is a linear field plus three $\tanh$ units, "linear" the same without them. An
entry is the largest $\kappa$ of the sweep up to which every instance is within the target: relative error $10^{-6}$ in Float64,
$10^{-2}$ in Float32. All six gave a gradient in every cell up to these limits; the sweep prints how many did. A relation without an AD backend
has no parameter gradient, so its row covers targets, clamps and precisions only. Read by another model (#304), not by a person.

| | Float64, curved | Float64, linear | Float32, curved | Float32, linear |
|---|---|---|---|---|
| **adjoint alone**, at the exact root rounded | | | | |
| AD backend, `DenseSolve` | $10^7$ (end) | $10^9$ | $10^3$ (end) | $10^4$, then refused |
| AD backend, `KrylovSolve` (GMRES, MINRES) | $10^7$ (end) | $10^9$ | $10^3$ (end) | $10^5$, with a warning |
| no backend (differences), either solver | $10^4$ | $10^3$ | $10^3$ (end) | $10^3$ |
| **after `implicit_infer`**, AD backend | | | | |
| default `tol` | $10$ | $10^9$ | $30$ | $10^4$ |
| `tol = 1e-14` (Float32: $5\varepsilon$) | $10^4$ | $10^9$ | $100$ | $10^4$ |

"End" is the end of the sweep. It was put there because, by the estimate below, rounding the inputs of a curved relation then moves the root by about the
distance to a fold; that distance was not measured.
The sweep's steps are factors of 10 (curved Float64, linear Float32), 100 (linear Float64) and $\sqrt{10}$ (curved Float32).

- **The backends agree.** ForwardDiff, Zygote and Enzyme on a noise predictor, Zygote and ForwardDiff over Zygote on an energy
  have the same error, about $\kappa\varepsilon$. So have the solvers. Only one backend for each kind of field was swept through `implicit_infer`.
  Mooncake and Reactant were not measured.
- **The root is the weak part, not the adjoint.** Estimate: if the relation is curved, the error after a solve grows like $\kappa^2$ times
  the accepted residual $\delta$, since the root is off by $\kappa\,\delta$ and the smallest curvature, $1/\kappa$, changes by as much. The errors agree with it
  in that they stay below $30(\kappa^2\,\mathtt{tol} + \kappa\varepsilon)$ wherever that is below 0.1; the sweep knows the requested `tol` and records
  neither the residual nor the distance to a fold. With the default tolerance a
  gradient at $\kappa = 10^4$ can be wrong in the second digit while the solution is `converged` and `stable` (the pullback warns, Q70). For gradients of
  an ill-conditioned relation pass a small `tol`.
- **What is diagnosed**: unstable roots (every backend and solver), a missing root farther from the fold than the tolerance
  (not converged), an exactly singular $J_{FF}$ and $\operatorname{cond}_1 J_{FF}\,\varepsilon \ge 10^{-2}$ (dense), and a Krylov solve that stops
  short (a warning). With its default `rtol = 1e-8`, `KrylovSolve` warns on nearly every Float32 query, also where the gradient is good.
- **What was not, until Q70** (next section): within the tolerance of a fold, `implicit_infer` returns a stable, converged answer whose gradient is wrong by more
  than 10 %, or that is near no root at all ($z^2 = c$ at $c = 10^{-10}$, $0$ and $-10^{-10}$). And without an AD
  backend the singularity test compares with $\varepsilon$ and not with the error of the differences: at $\kappa = 10^{11}$ no digit is right. All three are now refused or warned of.
- **A change of branch.** Where a branch ends and the answer jumps to another, the gradient is that of the branch returned. It says nothing about the jump.

## The root behind a gradient (Q70, 2026-12-31)

**The criterion, written before the sweep** (after a pilot on instances 1 to 4 of Q68's sweep). The estimate $e$ is the relative change of the
adjoint state under one Newton step. A gradient with $e < 10^{-2}$ is returned as it is, one with $10^{-2} \le e < 1/4$ with a warning, and one with
$e \ge 1/4$ is refused. With the true relative error known from the 256-bit oracle, the diagnostic is accepted if on fresh instances, with an AD backend and after `implicit_infer`,

1. no gradient with an error above $2\cdot10^{-2}$ comes back without a warning;
2. nothing with an error below $5\cdot10^{-3}$ is flagged at a condition number up to the limits of the table above, in Float64 and Float32;
3. no gradient with an error below $10^{-1}$ is refused at any condition number of the sweep.

Without a backend, and at the exact root rounded (which no solver returns), the counts are reported.

**What was compared.** At the solution $z$ with residual $r$, Jacobian $J$ and adjoint $\lambda = J^{-\top}b$, let $d = J^{-1}r$ and $z^+ = z - d$.

| diagnostic | estimate | extra cost (dense) |
|---|---|---|
| second adjoint | $\lVert J(z^+)^{-\top}b - \lambda\rVert / \lVert\lambda\rVert$ | a residual, a Jacobian |
| **defect** (the package) | $\lVert J^{-\top}(b - J(z^+)^\top\lambda)\rVert / \lVert\lambda\rVert$ | a residual, a vector-Jacobian product |
| quotient | $\lvert (b - J(z^+)^\top\lambda)\cdot d\rvert / \lvert b\cdot d\rvert$ | the same, one solve less |
| contraction | $2\lVert J^{-1}r(z^+)\rVert / \lVert d\rVert$ | two residuals |

**The sweep** (`test/q70_gradient_diagnostic.jl`, slow tier, 12 fresh instances for each condition number of Q68's sweep, $10$ to $10^7$ curved and to $10^{15}$
linear in Float64, $10$ to $10^3$ and to $10^7$ in Float32). "Wrong" is an error above $2\cdot10^{-2}$, "good" one below $5\cdot10^{-3}$; a flag is an
estimate of at least $10^{-2}$. Counts in the order second adjoint / defect / quotient / contraction.

| | runs | wrong | missed | good | false alarms |
|---|---|---|---|---|---|
| AD backend, default and tight `tol` | 1104 | 8 | 0/0/0/0 | 1069 | 0/0/0/952 |
| AD backend, `tol` 1000 times the default in Float64 and 839 times in Float32, curved | 288 | 63 | 7/7/10/8 | 153 | 0/0/11/21 |
| AD backend, exact root rounded | 552 | 0 | | 552 | 2/2/4/552 |
| no backend, linear | 240 | 64 | 2/2/2/0 | 157 | 3/3/3/143 |
| no backend, curved, every `tol` | 336 | 4 | 0/0/0/2 | 310 | 0/0/8/201 |

- **The criterion is met**: nothing wrong is silent, no false alarm at any condition number, and nothing was refused with an AD backend at these tolerances. Only 8
  of these gradients are wrong, so the loose tolerance was added afterwards to make more. There 8 gradients are refused, the best of them 30 % off. Without a backend the best refused gradient was 4 % off.
- **The defect is the error.** With four coordinates it was within a factor 3 of the true error wherever that is above $10^{-6}$ (24 instances, fast tier), and it agrees with the
  second adjoint without a second Jacobian. The quotient was up to 200 times off, to both sides, in a pilot with 20 and 100 coordinates. The contraction compares two
  residuals, so it is noise once the answer is as good as the arithmetic allows.
- **Why not refine the root instead.** The gradient at $z^+$ with the second adjoint has about the square of the error ($7\cdot10^{-2}$ becomes $2\cdot10^{-3}$) where the
  tolerance is the cause. At the rounding floor it stays wrong ($6\cdot10^{-2}$ in Float32), and with differences it is no better, so a refined gradient would need the
  check again. It would also hide that the answer itself is off. A smaller `tol` repairs both, so the pullback warns and changes no number.
- **Cost** (one thread, an energy network of two hidden layers of 64, one node, `tol` default, two runs): the pullback takes 1.2 to 1.3 times as long with `DenseSolve` at 4 and 16
  coordinates, with no difference beyond the noise at 64, and 4.5 to 6.2 times with `KrylovSolve` (the third review of #314 measured 4 to 9 on random relations of 2 to 40 coordinates). `check_root = false` skips it.
- **The matrix-free solves** of the check are repeated on what is left of the right-hand side, each to `rtol` $10^{-4}$, until the remainder is rounding: below $10\varepsilon$ of the
  right-hand side, or no longer halved by a round. Nothing less was enough. At $10^{-2}$ GMRES stopped before it reached a single soft direction, and the
  estimate was $10^4$ times too small. At $10^{-4}$, beside a residual of $5\cdot10^{-10}$ in a stiff coordinate, it does not see the $10^{-14}$ that belongs to a fold (first review of #314). A rule
  that went on only until the seed saw no more of the remainder missed a fold whose part of $b\cdot d$ is 9 % (second review), and the solve for the change had the same gap where the stiff
  coordinate is curved. Measuring that solve's rounding against $b$ and not against $q$ itself lost a soft part of $4\cdot10^{-7}$ in Float32, 40 % of the change (third review). A solve that stops short gives a warning that the check could not decide.
  The second part of the rule matters on ordinary gradients. On the sweep's instances at the default tolerance and up to $\kappa = 10^9$ (Float32: $10^4$), with an AD backend, demanding $10\varepsilon$
  alone, in up to 12 rounds, left 284 of 504 undecided. With it `KrylovSolve()` and `DenseSolve()` gave the same verdict on 500 and `KrylovSolve` could not decide on 4, all linear in Float32 at
  $\kappa = 10^4$. Without a backend (144 instances) 14 were undecided and one was warned about that the dense check passes (runs by hand).
- **A Newton step of zero** counts as no change. What is left of $q$ is then the rounding of $\lambda$, which is the singularity test's part.
- **Precise evidence** (Q58): $\rho$ from 10 to 3000 on all or on two of the four coordinates, in Float32 and Float64, 8 instances each, gave no flag, with the scaled singularity test of Q69 (a run by hand, not a test).

**What it can miss.**

- **One cotangent of several.** The estimate is the change of $\lambda$ as a whole. A seed that is almost blind to the soft direction leaves the cotangents
  that do depend on it wrong in silence, and $\bar\rho = 2\rho(z - z_0)\lambda$ is off by more than $\lambda$ where $z \approx z_0$: all 7 misses at the loose tolerance are of this
  kind. Both are `@test_broken`. Counting $\bar\rho$ would flag every query whose targets agree with its answer.
- **What $z$ and $z^+$ share**: the truncation error of the differences, a residual that rounds to zero off the root, and a feature of the field narrower than the step
  between them. Without a backend 2 of 64 wrong gradients passed, both at $\kappa \ge 10^{11}$.
- **Rounding in the solve for $\lambda$** on a linear relation, about $\kappa\varepsilon$: that is the singularity test's part with `DenseSolve`, and the solver's own
  warning with `KrylovSolve`, which has no test for a cancellation between $\rho^2$ and the field.
- **A zero adjoint** (a zero seed) is not checked.
- **Matrix-free, a fold below the rounding of the residual.** With $10^{-13}$ in the soft coordinate of $z_1^2 = z_3$ and $5\cdot10^{-10}$ in a stiff one, the fold's part of the residual is
  $10^{-26}$. `KrylovSolve` takes that for rounding and returns $5\cdot10^{12}$ in silence; `DenseSolve` refuses it (`@test_broken` for `KrylovSolve`). Near a fold
  use `DenseSolve`.

## Boxed variables in the query drivers (Q25, 2026-11-29)

A closure that captures a variable assigned more than once gets it in a `Core.Box`: every read is
a dynamic dispatch and an allocation, and JET stops inferring there. `implicit_infer` had three:
`st` (reassigned by the continuation loop and by the Newton residual), `z` (assigned in the
continuation branch and again below it) and, through them, everything the column driver returned.
Now `implicit_infer` only checks its arguments and runs the continuation; each stage is
`_implicit_solve`, where every captured variable is assigned once. The Newton residual updates the
state, so the state lives in a `Ref` (`_state_cell`): of the state's type when
`Base.promote_op(implicit_residual, …)` says the residual returns it in that type, otherwise a
`Ref{Any}`, which keeps whatever state the relation returns, as the box did. A typed `Ref` alone
was wrong: a relation whose state changes type between calls (a Float32 cache after a Float64 one)
had its state converted or got an `InexactError` (Mistral's review, LP-109;
`test/q25_state_type.jl`). The same kind of box was removed in `implicit_roots` and
`implicit_mixture` (`answers.jl`: `_distinct_roots`, `_root_energies`, `_roots_mixture`), in
`coverage_reference` (`idx` and `C` assigned once), in `implicit_infer_many` (the Newton system's
local Jacobian was the trust region's captured `J`, so both were boxed), and in `blockranges` and
`_prior_ranges` (`factor.jl`: the ranges from `cumsum` of the block sizes, no running offset).
`_coarsest_type` folds over the parameter tree instead of collecting it into a vector.

All of it is bit for bit the old code: 42 results (dense and Krylov, Newton and trust region, with
and without continuation, many queries, roots, mixtures, classification, coverage references, the
ranges; Float64 and Float32) compared before and after, and Mistral's probes (`blockranges`,
`_prior_ranges`, `_coarsest_type`, `implicit_infer`, the answers) found no difference; the
session's script is kept with the review. One difference on purpose: `coverage_reference` with no
calibration points (`ncal = 0`, or an empty `data` or `calibration`) threw a `MethodError` from an
empty `Vector{Any}`, and would now have returned an empty reference; it throws an `ArgumentError`.

JET reports (`test/jet.jl`, Julia 1.13.1 and 1.12.7): `default_tolerance` 6 → 0, `implicit_infer`
19 → 1, `implicit_infer_many` 16 (Float32 22) → 1, `implicit_roots` 9 → 3, `implicit_mixture` 19 →
4, `query_report` 40 → 20, `blockranges`, `precision_vector`, `assemble_state` and
`coverage_reference` 5, 6, 10 and 15 → 0, `implicit_solution` 30 → 1, `factor_message` 60 → 21,
`implicit_factor_pullback` 38 → 3, `round_trip` 24 → 1, `implicit_classify` 23 → 6. With the boxes
gone, JET sees into the column driver on the Krylov path, which went 20 → 21 (Float32 29): the
Krylov trust-region model is inferred abstractly (`ImplicitSolvers/descent.jl` 184–293). The one
report left on nearly every query is the solution built from the driver's reports, which are a
`Vector{SolverReport}` (an abstract element type; making it concrete changes ImplicitSolvers'
interface and is not done).

Run time (Q13's benchmarks, `benchmark/compare.jl --base HEAD --packages VariationalDiffusion
--interleave`, 2026-11-29, one machine, the faster of two runs): `relation/implicit_infer` 611 →
579 µs and 11 483 → 11 255 allocations, `relation/implicit_infer_many` 654 → 619 µs,
`relation/zygote_gradient` 1 259 → 1 216 µs; about 5 %, from a query of a few dozen iterations.

## LP-114 model state

Residual and merit evaluations advance the relation state even at trial points.
Jacobian and matrix-free derivative evaluations hold the state fixed at the
value supplied by the solver. The solve returns the last updated state.

Adjoint buffers use the promotion of the solution and seed,
including when every coordinate is hard-clamped.

The ChainRules pullback differentiates the solution with respect to the target,
finite precisions and model parameters. The relation, model state and solver
options are fixed.

The adjoint buffers use the promoted types of the solved cotangent, the solution,
the target, the precisions and the incoming seed. Wider precision arithmetic and
ForwardDiff precision tangents therefore survive the solve and the write back.
