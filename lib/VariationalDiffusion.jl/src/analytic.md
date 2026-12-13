#implementation

> Closed-form noise predictors: the optimal $\varepsilon^\ast$ of a Gaussian mixture, with its exact
> input Jacobian and parameter VJP. A ring of narrow components is a circle **relation with an
> exact score**, which makes implicit inference and its backward pass checkable against
> arithmetic.

> Sources: code: `analytic.jl`
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## 1. The formulas

For $p_0 = \frac1J\sum_j\mathcal N(\mu_j, s^2I)$ under the VP-SDE, $p_t$ is the mixture with means
$\alpha_t\mu_j$ and variance $v_t = \alpha_t^2s^2+\sigma_t^2$. With $u_j = (x-\alpha_t\mu_j)/v_t$, responsibilities
$\gamma_j \propto \exp(-\lVert x-\alpha_t\mu_j\rVert^2/2v_t)$ and $\bar u = \sum_j\gamma_ju_j$:

$$
\varepsilon^\ast = \sigma_t\,\bar u,\qquad
\partial_x\varepsilon^\ast = \sigma_t\Bigl[\tfrac{1}{v_t}I - \textstyle\sum_j\gamma_j u_j(u_j-\bar u)^\top\Bigr],\qquad
(\partial_{\mu_j}\varepsilon^\ast)^\top w = \sigma_t\alpha_t\gamma_j\bigl[-\tfrac{w}{v_t} + u_j\,(u_j-\bar u)^\top w\bigr].
$$

The input Jacobian is $\sigma_t$ times ($1/v_t$ minus a covariance of the $u_j$), so it is
**symmetric**, as $-\sigma_t\nabla^2\log p_t$ must be.

## 2. Implementation difficulties

- **The sign of the covariance term.** The first prototype had $+\operatorname{Cov}$; finite differences caught it (error 0.58). The responsibilities' gradient is $\gamma_j(\bar u - u_j)$, not $\gamma_j(u_j - \bar u)$.
- **Log-sum-exp.** Responsibilities are computed from shifted log-weights, because at small $t$ the exponents are of order $1/v_t\sim10^4$.
- **Equal weights, isotropic components.** Enough for relations along curves; general weights and covariances would add parameters but no new ideas.

## 3. Why it lives in `src/` and not in `test/`

It is an *oracle*, the same role `GaussianFactor` plays in the parent package. It is also a
usable model: a mixture whose means are trained by [[implicit]]'s adjoint is an implicit learner
with an exact score, which [[Backpropagation through Implicit Inference]] §7 uses to learn a
parabola from a circle.

## 4. The derivative interface it implements

`epsilon_jacobian`, `epsilon_jacobian_block` (the block on the free coordinates, summed over a noise level's nodes), `epsilon_vjp_input` and `epsilon_vjp_params` are defined in this file for every predictor. A
closed-form predictor implements them exactly, as above. A `NoisePredictor` around a Lux network
gets them from the AD backend in its `ad` field, through a package extension; without one the
Jacobian falls back to finite differences and the VJP raises an error that names the fix
([[backends]]). The mixture's gradient and Hessian of $\log p_t$ are reused by `MixtureProx`,
the exact proximal operator ([[proxdm]]).

Related: [[implicit]], [[predictor]], [[backends]], [[proxdm]], [[Implicit Diffusion Learners]]

## LP-018 column times and finite weights (2026-10-29)

The generic batched input VJP selects the time column with the corresponding state column,
including scalar times expanded over noise blocks. Passing the full time matrix into each
single-point Jacobian caused a shape error. Mixture constructor weights are scaled by their
maximum before summation, and nonfinite weights are refused. Evidence: `test/lp018.jl`,
“LP-018.4 generic batched VJP column times” (`epsilon = X .* T`, matrix and scalar times)
and “LP-018.9 mixture weights avoid finite overflow”. The mixture-specific Jacobian block,
VJP and JVP already select per-column coordinate times.

## LP-113 review fix

The mixture forward pass used to broadcast observations against component means as if
the whole batch were one point. It now evaluates each column at its own noise levels and
adds the corresponding parameter VJPs. `LP-113 VD-H1` compares the batched predictor,
prior field and denoising gradient with separate column evaluations.

The review of the fix (Gemini Hydrogen) found two gaps, both shown by `LP-113 Q32 review`: a
time matrix whose width was neither 1 nor the batch size was silently cut to the batch (or
threw a `BoundsError`); it now throws a `DimensionMismatch`. An empty batch returned the input's
element type where a full batch returns the type promoted with the means and the time; both now
agree.

## LP-114 default scale

The default Gaussian mixture width has the means' floating-point element type.
An explicit width retains its type and participates in the usual promotion.

Input finite differences scale the step by one plus the size of the point
and use the working primal type. Float64 retains the historical relative step
`1e-6`. Other floating-point types use the cube root of machine epsilon.

The finite-difference Jacobians choose their increments from the input type and
their matrix element type from the first difference. Parameters that produce
wider or dual-valued outputs preserve that arithmetic in the Jacobian. The
mixture log-density takes its Gaussian normalizer's type from the log mixture
weights, keeping Float32 density evaluations in Float32 when all inputs use it.
