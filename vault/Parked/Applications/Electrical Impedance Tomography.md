#application #derivation

> A proposed ModularEIT benchmark for three queries on the same physical graph. T5 in [[Backlog T Tooling]] owns the experiment.

> Sources: original design for [ModularEIT.jl](https://github.com/DanielBoigk/ModularEIT.jl). Compare [[Energy Markets and Power Grids]] and [[Regular Branches Under Approximation]].
> tests: proposed in T5. No reconstruction or calibration result is claimed.
> Theory (CT-ML wiki): [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## Fix the physical conventions first

Let $m$ be log conductivity on a mesh, $z$ positive contact impedances and $I_j$ the applied electrode current pattern for experiment $j$. Require $\mathbf 1^\top I_j=0$. Fix the common voltage offset, for example by summing electrode voltages to zero. Use the same gauge in the data. A mask selects measured differences via $P_j$.

Represent the grounded finite element equations by $K(m,z)u_j=B I_j$ and the measurements by $d_j=P_j u_j+\epsilon_j$ with specified noise covariance. The states include electrode potentials. The graph shares $m,z$ across patterns. A separate prior on $m$ regularises the inverse problem. A prior cannot by itself show that the measurements identify a parameter.

## Three queries

- Supply conductivity and currents to predict voltages. Compare against the independent forward solver.
- Observe noisy voltages to reconstruct conductivity. Compare a smoothness prior with a learned prior under the same likelihood.
- Hide whole electrodes or patterns. Infer missing voltage differences while marginalising conductivity uncertainty. Compare against a plug-in reconstruction.

> [!proposition] A check on the inverse gradient
> For fixed $z,I,P$, invertible differentiable $K$ and positive definite fixed noise covariance $R$, let $L=(Pu-d)^\top R^{-1}(Pu-d)/2$. Solve $K^\top\lambda=P^\top R^{-1}(Pu-d)$. Then $DL[h]=-\lambda^\top DK[h]u$.
>
> [!proof]
> Differentiate the state equation to get $KDu[h]=-DK[h]u$. Substitute into $DL[h]=\lambda^\top KDu[h]$. Sum over current patterns and differentiate the prior separately.

## Experiment

Start with a fixed mesh and deterministic inclusion phantoms. Verify charge balance, gauge invariance of differences and the adjoint against central differences over a step-size sweep. Hold out patterns before training. Repeat on a finer simulation mesh with perturbed contacts to expose model mismatch. Report forward residual, reconstruction error, coverage and width for held-out differences, time and memory. Track failed solves separately. Compare the smallest singular directions of the whitened measurement derivative with reconstruction errors. Which directions are informed primarily by the prior?
