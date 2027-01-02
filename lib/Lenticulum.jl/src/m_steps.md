#implementation

> Closed-form M-steps for `LinearConstraintFactor`, `SwitchingConstraintFactor` and
> `RegimeFactor` (`MyceliumLearning.m_step`): weighted least squares in the learned coefficient blocks
> given the fixed ones, the outcome masses as weights, and per-outcome noise for `RegimeFactor`.

> Sources: code: `m_steps.jl`; Mycelium `lib/MyceliumLearning.jl/src/em.jl` (the statistics and `em_step`); tests: `test/em.jl`, `test/evidence.jl`; MacKay, *Bayesian Interpolation*, Neural Computation 4(3), 1992 (the evidence for hyperparameters)
>
> Bibliography: [[Bibliography#^mackay1992bayesian|MacKay 1992]]
>
> Theory (CT-ML wiki): [[Switching Constraint Factors]]

## 1. The minimiser

With $x$ the factor's continuous channels and $\varphi = [x;\, e_k]$, the residual is $r = W \varphi$, $W = [A,\ -B]$, and

$$
\mathbb E_b[-\log f] = \tfrac12 \operatorname{tr}\bigl(Q^{-1} W S_\varphi W^\top\bigr) + \tfrac12 \sum_k n_k \log\det 2\pi Q_k - \sum_k n_k \log w_k,
\qquad
S_\varphi = \begin{pmatrix} \sum_k S_k & M \\ M^\top & \operatorname{diag}(n) \end{pmatrix},
$$

$M = [m_1, \dots, m_K]$. Split the columns of $W$ into learned ($L$) and fixed ($F$: a declared output,
frozen paths). The minimiser over $W_L$ is the same for every $Q$:

$$
W_L = -W_F\, S_{FL}\, S_{LL}^{+}, \qquad \text{plus } W_L^{\text{old}} (I - S_{LL} S_{LL}^{+}),
$$

the second term keeping the old values in the directions the statistics do not see (an outcome
of mass zero, a channel that never varies). The weights are $w_k = n_k / \sum_j n_j$. `RegimeFactor` solves
per outcome ($\varphi = [x; 1]$ with that outcome's moments) and, with learned noise, sets
$Q_k = W_k S_{\varphi,k} W_k^\top / n_k$ and stores its Cholesky factor (`L`, log-diagonal).

**With nothing fixed the minimiser is $W = 0$** (LP-022): a relation normalised in its residual
puts every point on itself. `m_step` refuses it with an `ArgumentError` naming LP-022. Declare an
`output` or freeze a coefficient.

## 2. Checked by

`test/em.jl`:
- **A mixture of regressions** with one noise level per line: the graph's EM follows hand-written
  EM (weighted least squares and residual variance per line) to $10^{-10}$ after 1, 3 and 8 steps, and
  $F$ never increases. Frozen weights stay.
- **A mixture of factor analysers** in a cluster per point (three regimes, $x \in \mathbb R^2$ latent): EM
  lowers $F$ by more than 100 and stops where the free-energy gradient (ForwardDiff) in $A$, $b$ and
  the noise is below $10^{-4}$.
- **Switches over a frozen sum:** stationary to $10^{-5}$, the frozen paths unchanged, SQUAREM
  reaching plain EM's fixed point.
- **The refusal** for a sum with every coefficient learned.

## 3. Gaussian factors (2026-11-05)

`GaussianFactor` ($y = Ax + b + \varepsilon$) and `GaussianPrior` have cluster forms now: the residual $y - Ax - b$ with the
coefficient of $y$ fixed at the identity, and the current noise covariance (`noise_covariance`,
the eigenvalue floor included). A noise prior enters a cluster as the log-weight of the form's only outcome, which leaves the belief
alone and charges the prior once per node in the free energy (L2, 2026-12-25; it was refused before). Their M-steps:

- `GaussianFactor`: least squares in $A$ and $b$ by the same block solve (the $y$ block fixed), and,
  with learned noise, the residual covariance $W S_\varphi W^\top / n$. It is floored as
  `_noise_metrics` floors it (covariance eigenvalues at least `eigenvalue_floor`) and stored in the
  factor's own coordinates (log-precisions, or the precision's Cholesky factor).
- `GaussianPrior`: its mean is fixed. With learned noise its covariance is
  $\mathbb E[(x - \mu)(x - \mu)^\top]$. Tied priors with different means are refused: one second moment cannot serve both
  (they were pooled about the first one's mean until 2026-12-25).
- **With a noise prior** the noise takes its MAP value. $A$ and $b$ do not depend on $Q$, so $S$, the covariance either of the two gives above, is formed first, and
  $Q$ minimises $\tfrac12(\log\lvert Q\rvert + \operatorname{tr}Q^{-1}S) - \log p(Q)$, without the floor.
  - Wishart with $\nu$ degrees of freedom and scale $V$ on the precision, dimension $d$: $Q = (S + V^{-1})/(\nu - d)$. For $\nu\le d$ the free energy falls without bound as $Q$ grows, and the step throws.
  - Log-normal, for each variance $v$ with observed $s$: $v = \exp(m - \tfrac32\sigma^2 + W(z))$ with $z = \tfrac12\sigma^2 s\,e^{3\sigma^2/2 - m}$ and Lambert's $W$, computed from $\log z$ by Newton's method.
- **One prior for $N$ tied factors.** The free energy charges the prior in every node, so $N$ tied factors with prior $p$ count it $N$ times. `per_replica(p, N)`
  gives each factor its share: a prior of the same family whose negative log density times $N$ is that of $p$ up to a constant. For Wishart, $\nu' = d + 1 + (\nu - d - 1)/N$ and $V' = NV$; for log-normal, $m' = m + (N-1)\sigma^2$ and $\sigma'^2 = N\sigma^2$.

`test/em.jl`, "Gaussian factors":
- **Regression, fully observed:** one M-step gives least squares to $10^{-10}$ and the residual
  covariance to $10^{-8}$.
- **Factor analysis** ($x$ latent, diagonal noise): the clustered free energy equals the
  unclustered one to $10^{-10}$, EM does not raise it, and it stops where the gradient in $A$, $b$ and
  the log-precisions is below $10^{-5}$.
- **A prior's learned covariance** equals the sample covariance about its mean.

`test/map_noise.jl` (L2), on random factor analyses with a Wishart or log-normal prior on both covariances:
- the free energy of the clustered graph equals that of the unclustered one to $10^{-10}$;
- the gradient of the objective above vanishes at the M-step, and 20 random points near it are higher;
- EM does not raise the free energy, and the gradient for $A$, $b$ and both covariances ends below $10^{-4}$;
- with `per_replica`, seven observations give $(T + V^{-1})/(N + \nu - d - 1)$, the MAP value for one prior ([[noise]]), with
  $T = \sum_{i=1}^N (x_i - \mu)(x_i - \mu)^\top$ the scatter of the $N = 7$ observations about the prior's mean.

## 4. What it does not do

- `LinearConstraintFactor` and `SwitchingConstraintFactor` have fixed noise, so it is not
  updated.
- No M-step for `NonlinearFactor`,
  `LikelihoodFactor` (not learnable) or the other families.

## Tied factors and the fixed noise (GH-16, 2026-11-17)

`m_step_signature` listed only the output channel and its fixed coefficient, so tied factors with
different fixed noise pooled their `MomentStats` and one unweighted regression served both — a
common noise precision cancels within one factor's M-step, but not across tied factors, where the
pooled objective is a different weighted least squares (the repro moved the optimum from `10/101`
to `5` and raised the free energy). The fixed noise is now part of the signature of the constraint
factors and of a `GaussianFactor` whose noise is not learned (a learned noise is a parameter, tied
through `ps` already), and an incompatible tie is refused with the existing "differ in fixed
structure" error before pooling. Tests: Lenticulum `test/em.jl`, "GH-16" — the heterogeneous-noise
tie throws, and a same-noise tie pools to the joint optimum.


## Element type

Computation follows Julia promotion of the parameters, noise, incoming messages and data it reads;
data and parameters are not converted to force a result type. Constants and numerical
hyperparameters are cast at use.

Regression workspaces and parameter copies follow promotion of parameters and statistics, and the
outcome-mass floor is cast at use. The solve itself preserves Float32, as checked against an
independent regression oracle in `p31_element_type.jl`. End-to-end EM was Float64 until P32 made
`MyceliumLearning.MomentStats{T}` generic; an EM step on Float32 inputs now returns Float32 parameters
(`p31_element_type.jl`). Accelerated EM (`accelerate = true`) still widens through
`LenticulumCore/src/parameter_tree.jl` (an empty flattened subtree is `Float64[]`; MyceliumLearning
`element_type.jl`, `@test_broken`).

Checks: `lib/Lenticulum.jl/test/p31_element_type.jl`. The implementation is not a claim of coverage
for every mixed precision, derivative, or device configuration.

## Device arrays (Q7)

The regressions assemble moment Gram matrices and solve the learned blocks on the statistics and
parameter backend. Rank-deficient least squares uses the core spectral helper for the small
pseudoinverse. Learned full covariance flooring also uses the host spectral helper.
Positive-mass regime decisions read a scalar reduction for each outcome. The Q7 fixtures include
the fixed-output regressions and learned noise updates.

LP-114 LT-L4 uses the upper triangle of the learned normal block on either
backend. Both the pseudoinverse and the preserved null-space update use that
same symmetric block.

LP-114 LT-M12 casts the covariance eigenvalue floor to the working primal
type before clipping, for both diagonal and full noise updates.

## Hyperparameters by the evidence (L8)

When the weights $w$ are a variable of the graph, a `GaussianPrior` on them with a learned covariance is the regulariser with
its strength $\lambda$ free. The weights are integrated out by the belief, so the free energy is $-\log p(y\mid\lambda)$ and `fit_em` ascends the
evidence (it lowers the free energy), not the penalised fit: the log normaliser of the prior keeps $\lambda$ away from zero ([[The Regulariser and the Loss]] §2).

- `learn_noise = :isotropic`: one $\lambda$ for all $d$ weights, $\lambda'=d/\mathbb E\lVert w-\mu\rVert^2$;
- `learn_noise = :diagonal`: one per weight, which sends the precision of an irrelevant weight up;
- the same options on the likelihood learn the noise. For regression put the design matrix into a `GaussianFactor(p => N)` with `A` and `b` frozen
  (`freeze = ((:A,), (:b,))`) and cluster it with the prior, since M-steps read cluster beliefs.

At the fixed point of EM MacKay's conditions hold: with $\gamma=d-\lambda\operatorname{tr}\Sigma$ well-determined weights,
$\lambda=\gamma/\lVert m\rVert^2$ and $\beta=(N-\gamma)/\lVert y-Xm\rVert^2$. His update iterates those equations; EM is slower and never raises the free energy.
When the evidence prefers no weights at all, $\lambda$ grows until the eigenvalue floor stops it.

`test/evidence.jl`: free energy, gradient, one EM step and the conditions at the fixed point against the dense evidence, on random regressions;
probabilistic PCA against its closed form; Float32, a JLArrays free energy. Not covered: priors of other shapes (a learned scale of a fixed
covariance), and hyperpriors on $\lambda$ with a closed M-step.
