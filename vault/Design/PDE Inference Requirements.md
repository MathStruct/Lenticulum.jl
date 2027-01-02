#design #application

> Requirements survey, 2027-01-02. T5 is a fixed-mesh external validation pilot, not a plan to turn Lenticulum into an FEM library. Native discretized and adaptive factor graphs are deferred. The decisions below are proposals, not implemented interfaces.

> Sources: [[Electrical Impedance Tomography]], [[Shared Solver Layer]], [[L-SPEC-010 Structure Edits]], [[L-SPEC-011 Plate Edits]], [[LP-127 Production readiness and compositional learning]]; Lenticulum master at 3f18096cd368c8acfbcf592ccb3624dfec1c717b; [ModularEIT README](https://github.com/DanielBoigk/ModularEIT.jl/blob/3057490c54ae4b63a51086f68d13d42659ac2905/README.md), [exports](https://github.com/DanielBoigk/ModularEIT.jl/blob/3057490c54ae4b63a51086f68d13d42659ac2905/src/ModularEIT.jl), [AD extension](https://github.com/DanielBoigk/ModularEIT.jl/blob/3057490c54ae4b63a51086f68d13d42659ac2905/ext/ModularEITChainRulesCoreExt.jl). code: `lib/Lenticulum.jl/src/nonlinear.jl`, `lib/Lenticulum.jl/src/glue.jl`, `lib/ImplicitSolvers.jl/src/adjoint.jl`, `lib/Mycelium.jl/src/edits.jl`; measurements: `bench/sparse_solves.md`.

> Theory (CT-ML wiki): [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## 1. Three graphs, three levels

Distinguish the physical discretization (mesh, basis, degrees of freedom, local operators), the statistical factor graph (variables, priors, observations and conditional relations), and the computational graph (assembly, solvers, derivative actions and caches). The three need not coincide. In particular a statistical factor can enclose an entire PDE discretization and call a specialized numerical solver. It can expose only the material parameters and predicted observations. A factor per cell is not necessary for acausal inference.

| Level | Scope | Priority |
|---|---|---|
| A: external solver | Fixed mesh and backend, parameter-to-observation operator, compositional inference | T5, medium; first and sufficient for an EIT example |
| B: field-aware relations | Independent state and material spaces, readouts, optional external adaptation and transfers | low; only after evidence of benefit |
| C: native discretized graph | Local residual assembly, hierarchy and refinement/coarsening of statistical graphs | low; feasibility study, no implementation commitment |

A dedicated LenticulumPDE package is not a prerequisite or a current priority. Keep the pilot in an isolated example/benchmark environment; no new mandatory dependency of the core packages. Do not copy Ferrite or Gridap's geometry, basis, assembly or adaptive mesh implementations.

## 2. Survey of usable infrastructure and remaining boundaries

This is a source inventory, not a claim that the two projects interoperate today.

| Need | Existing machinery inspected | Gap or decision |
|---|---|---|
| Discretization, electrode models, field transfers | ModularEIT README and exports: Ferrite and Gridap backends, separate potential/conductivity spaces, complete electrode model, interpolation, L2 projection and electrode transfer | Reuse the backend; the example need not expose mesh internals |
| Forward and inverse solves | ModularEIT exposes `forward_neumann`, `forward_dirichlet`, `system_matrix!`, projected direct and block Krylov solvers, adjoint objectives, parametrization and regularization | Build a thin adapter with explicit gauge and ordering; never invert an ungrounded stiffness matrix |
| Matrix-free derivatives | ModularEIT exports `jacobian_operator`. Its ChainRules extension differentiates residual and objective in conductivity coordinates; it can fall back to a dense Jacobian on some errors and converts residual cotangents to Float64 | Test the exact adapter and log-conductivity chain rule; do not assume differentiation through the mesh, contacts, current patterns or solver iterations. Keep the full-size dense fallback out of a claimed matrix-free path |
| Local statistical factors | `NonlinearFactor` accepts a fixed map and optional Jacobian matrix; `FunctionFactor` is its exact-relation counterpart via a local hard constraint; `SplitFactor` and linear constraints express affine observations | Try the existing nonlinear factor on a small reduced parameter space. Exact forward evaluation does not imply exact nonlinear posterior inference. Dense local Gaussian messages and sigma points may be prohibitive at full field dimension |
| Root, linear and adjoint solves | ImplicitSolvers accepts callable actions, GMRES/MINRES, preconditioning and true residual checks; the caller builds the parameter cotangent. See [[Shared Solver Layer]] and `lib/ImplicitSolvers.jl/src/adjoint.md` | No new generic root solver needed. Use ModularEIT's own solves when appropriate. Operator-valued *statistical* messages (I62) are a different question from matrix-free adjoints |
| Sparse inference and reuse | `bench/sparse_solves.md` compares sparse Cholesky, QR, Schur and Krylov with reused structures; I10/I53 cover incremental inference and plans, P40/I54 the solver decision and benchmarks, Q6/Q68/Q70 derivative rules and validation | Reuse existing rows; do not add another generic sparsity, caching or AD project. Numerical changes must invalidate numerical factors but need not invalidate symbolic analysis |
| Mesh adaptation | ModularEIT documents residual/recovery/goal-oriented indicators, Dörfler marking, hierarchical quadrilateral refinement and triangle bisection/coarsening | Defer until T7; external re-discretization may leave the statistical graph unchanged if its parameterization is mesh-independent |
| Graph editing | Mycelium's `GraphBuilder` rebuilds a graph; `transfer` copies shared-edge messages and pins by name as a warm start, not a correctness certificate; see [[L-SPEC-010 Structure Edits]] | Resizing a field, rather than editing an edge at fixed dimension, needs geometric transfer and invalidation. Do not duplicate I10, I53, S1 or the existing graph-edit questions |

There are two important differences between numerical linear algebra and statistical inference: applying a sparse operator to a vector does not imply that the posterior covariance is sparse, and an adjoint of a forward solve does not implement a backward probability message. A low-rank likelihood curvature, sparse prior precision or iterative/sampled approximation may make the latter feasible; which is needed must be measured.

## 3. T5: the smallest useful pilot

Use the grounded complete-electrode model of [[Electrical Impedance Tomography]]. Fix geometry, contact impedances and current patterns in the first version. Use a low-dimensional coefficient vector $a$ with $m=Ha$, $\sigma=\exp(m)$ (or a small conductivity basis), not one stochastic variable per mesh node. For each experiment write

$$
K(\sigma,z)u_j=BI_j,\qquad
F_j(a)=P_j u_j(a),\qquad
d_j\mid a\sim\mathcal N(F_j(a),R_j).
$$

The first practical graph has a prior on $a$, one measurement factor per pattern or a joint vector of measurements, and observation values. Use the same likelihood for forward, inverse and held-out predictions. A grounded PDE state may be reconstructed on demand, rather than exposed as a statistical variable. Keep the exact gauge used in ModularEIT and match the data frame; voltage differences are invariant to a common offset. A correlated noise model requires the joint covariance or its correct conditional/marginal blocks, not independent factors with the same observations counted more than once.

For a fixed invertible grounded operator $K$, differentiating $Ku=b$ gives

$$
K\,Du[h]=Db[h]-DK[h]u,\qquad
K^\top\lambda=P^\top w,\qquad
w^\top DF[h]=\lambda^\top(Db[h]-DK[h]u)
$$

when $P$ is fixed. With $b=BI$ fixed and $m=Ha$ the derivative in a direction $\delta a$ includes $D\sigma[\delta a]=\sigma\odot H\delta a$. If the current, readout, gauge or geometry changes, include the appropriate extra derivative (or refuse that query). This is an identity under differentiability and invertibility, not evidence that an adapter is correct. The first adapter can use ModularEIT's residual operator after verifying its sign, weighting, masks and coefficient coordinates; its objective gradient alone does not provide a predictive likelihood.

**Execution order and exit criteria.**

1. Pin dependency revisions in the example environment. On a tiny fixed disk or rectangle reproduce ModularEIT forward voltages, charge balance, gauge-invariant differences and residuals. Use an analytic or dense reduced reference and randomized directional differences, including $w^\top Jv=(J^\top w)^\top v$. Report failures and conditioning.
2. Run a small inverse problem with the same prior, likelihood, parameterization and noise realization in both implementations. Compare MAP (not necessarily posterior mean), objective and unwhitened/whitened residuals. Compare approximate posterior on the small problem against numerical integration or an independent sampler; include multiple starts. A posterior approximation is not exact merely because a schedule converges.
3. Predict held-out measurements, integrating the inferred material uncertainty, and compare to plug-in estimates and reference conditional predictions. Separate algorithmic uncertainty from additive sensor noise and modeling error; report coverage/interval width across seeds. Check prior-dominated directions by the preconditioned Jacobian in the EIT note.
4. Repeat with contact and discretization mismatch on an independently finer simulation mesh. Measure forward solves per iteration, derivative products, cold/warm wall time, peak memory (not allocations alone), failed solves and posterior representation size as state, parameter and pattern counts grow. Only then try a learned prior with explicit noise, normalization/calibration and training split.
5. Produce a reproducible tutorial; leave the expensive experiment outside ordinary CI. A tiny adapter/gradient oracle should be tested when the pilot is implemented. No mesh edits, field types, multigrid implementation or native PDE factors are exit criteria.

If the lower-dimensional path works, T5 is successful even if a full-dimensional covariance is impractical. Document that boundary. I62 is a follow-up investigation after T5, not a requirement to make T5 start.

## 4. Deferred field representation and readout (U8)

A field should carry a domain, space/basis, degrees of freedom and a mesh or space version; a readout is a relation on this representation, not a new interpolation algorithm inside Lenticulum. For a finite element expansion $u_h(x)=\sum_i u_i\phi_i(x)$, a fixed position defines a sparse row $E_x$ with entries $\phi_i(x)$. The exact linear readout is $y=E_xu$. For unknown position it is a nonlinear relation; inside a cell,

$$
D y[\delta u,\delta x]=E_x\delta u+\nabla u_h(x)\cdot\delta x .
$$

At element boundaries gradients may jump; discontinuous fields may even have ambiguous values without a trace convention. Refuse out-of-domain positions or specify extension. In the continuum, evaluation at a point is only meaningful on a space with a specified bounded evaluation functional or representative (for instance sufficient Sobolev regularity). Flux, derivative, electrode average, volume integral, convolution and moving sensor observations each specify their domain, units and admissible functionals. Port dimensions, basis and coordinate/frame transformations are explicit, including the distinction between coefficient and L2 gradients.

Experiment: test fixed readouts on known affine fields and integral conservation; compare arbitrary positions and derivatives against the backend, including element interfaces and moving sensors; compare inference from physical coordinates across two meshes. Do not make every mesh node a user-facing factor.

## 5. Deferred refinement, coarsening and probability (I63, T7)

For nested spaces, let $P:V_H\to V_h$ be prolongation in coefficient coordinates and $R:V_h\to V_H$ a chosen restriction, with $RP=I$ when available. One possible restriction is the mass-matrix projection $R=(P^\top M_hP)^{-1}P^\top M_h$ for positive definite $M_h$ and full-column-rank $P$. It is a left inverse, as multiplication by $P$ shows. Non-nested spaces and moving geometry require a new transfer contract.

For a Gaussian belief with mean $\mu_H$ and covariance $C_H$, refinement with an independent centered innovation $\eta$ yields

$$
X_h=PX_H+\eta,\quad
\mu_h=P\mu_H,\quad
C_h=PC_HP^\top+C_\eta.
$$

This follows by linearity of expectation and independence. For dimension-increasing $P$, the pushforward with $C_\eta=0$ has rank at most $\dim V_H$; it cannot represent uncertainty in new modes. To preserve the projected coarse law in this model take $R\eta=0$ almost surely (equivalently $RC_\eta R^\top=0$ for centered Gaussian innovation); then $RX_h=X_H$. Coarsening maps covariance to $RC_hR^\top$ but cannot recover lost modes by itself. A fine posterior need not obey this simple refinement model: transfer is a warm start unless a projective prior/likelihood and an inference rule justify the distribution. Precision is not transferred by the covariance formula.

Graph edits must distinguish unchanged geometry and unchanged *meaning*, not merely names. Rebuild stale rows, factorizations, messages, pins, optimizer moments and derivative state as needed. Check cold versus warm results after changing the material and state spaces separately, including coarsening. Retain the graph-level observation identity independent of its discretization.

**Open question: discretization-consistent inference.** Can a continuum field prior, likelihood and readout family produce posterior laws and approximate messages stable across discretizations, without treating resolution as extra evidence? A simple baseline is a shared latent prior $\mu$ on a common probability space. Suppose potentials $\Phi_h\geq0$ converge $\mu$-almost everywhere to a finite $\Phi$. Then $Z_h=\int e^{-\Phi_h}d\mu\to Z>0$ by dominated convergence. The normalized densities $e^{-\Phi_h}/Z_h$ converge in $L^1(\mu)$ (split the difference into numerator and normalization errors). Hence these posteriors converge in total variation on the common space. This does not prove convergence of singular finite-dimensional pushforwards on a function space, MAP estimators, mesh-dependent learned priors or approximate BP messages. Compare those via common readouts and appropriate metrics; do not use Euclidean identity covariance independently on every mesh.

Experiments: fixed common prior versus naive independent nodal prior, check projected prior/predictive moments and posterior readouts under refinement; compare prolongation alone against conditional new-mode sampling, covariance compression and cold inference. Use separate forward-state error and inverse/readout error criteria; compare residual, goal-oriented, sensitivity/uncertainty marking and uniform refinement with matched budgets. A forward estimator alone does not certify resolution of an inverse problem. Record calibration, error, memory, operations, transfer cost and refinement/coarsening hysteresis. First let ModularEIT own refinement; explore statistical-graph edits only where the statistical space actually changes.

## 6. Deferred native discretization factors (T8)

A fixed mesh can be translated to a graph of local element contributions, conservation/assembly, constitutive laws, boundary and interface relations, quadrature and field observations. Do not insist on a separate type for each; ordinary linear, nonlinear and sum constraints may suffice. A general PDE framework would additionally need mixed spaces, nonlinear/time-dependent operators, constraint and gauge handling, stable weak formulations, mesh hierarchy, multilevel solvers and error estimates. None is needed for T5.

For assembly maps $A_T$ and local residuals $r_T$, the weak equations have the form $\sum_T A_T^\top r_T=0$. Requiring every $r_T=0$ is in general stronger: two scalar contributions $+1$ and $-1$ sum to zero but are individually nonzero. An energy formulation, where available, gives stationarity after summing the element energies; it is not justified to jointly minimize a forward PDE energy in conductivity and state and call that Bayesian inversion. Model the forward law and the inverse likelihood/prior separately.

Experiment: start with fixed 1D/2D Poisson and a small manufactured solution. Compare assembled versus local residual graph, boundary flux, nullspace/gauge, mesh convergence, matrix-free actions, derivative transpose identity and memory/runtime against the independent FEM backend. Include a cancellation fixture and a nonconforming/hanging-node rejection or constraint case. Only expand to mixed or time-dependent PDEs or native AMR if there is measured compositional value over a solver factor. A nested graph with a multilevel solver is not automatically a probabilistic multilevel method.

## 7. Backlog disposition and status

T5 remains medium priority. I62 records the possible operator-valued statistical-message gap, contingent on T5. U8, I63, T7 and T8 are proposed low-priority follow-ups, with independent gates and no package commitment. See [[Backlog T Tooling]], [[Backlog U Utility Factors and Data]], [[Backlog I Inference and Graph Execution]]. Existing I10/I53, P40/I54, Q6/Q68/Q70 and S1 stay at their existing priorities; no reprioritization of the release plan.

Survey complete; proposals only, not independently reviewed. Source inspection at the revisions above; no Julia execution, solver interoperability or adaptive posterior measurement was performed. No library or CI change.
