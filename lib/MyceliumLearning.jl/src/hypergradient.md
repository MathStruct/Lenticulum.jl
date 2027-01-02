#implementation

> `hypergradient(build, ps, λ; outer, schedule, ad)`: how an outer objective, such as the free energy of held-out data, depends on hyperparameters $\lambda$ of a graph through the parameters fitted to it, by the implicit function theorem.

> Sources: Lorraine, Vicol & Duvenaud, *Optimizing Millions of Hyperparameters by Implicit Differentiation*, AISTATS 2020 (the formula); the treatment of the beliefs and of undetermined directions is original to this repository; code: `hypergradient.jl`; tests: `lib/Lenticulum.jl/test/hypergradient.jl`
>
> Bibliography: [[Bibliography#^lorraine2020hyperparameters|Lorraine et al. 2020]]

## The formula

Let $F(\theta,\lambda)$ be the free energy of the graph with its beliefs already minimised out, that is, at converged messages, and $\theta^\star(\lambda)$ a minimum over the parameters that are learned. Then ([[The Regulariser and the Loss]] §5)

$$
\frac{d}{d\lambda}\,\mathcal L\bigl(\theta^\star(\lambda),\lambda\bigr) = \partial_\lambda\mathcal L + \Bigl(\frac{d\theta^\star}{d\lambda}\Bigr)^{\!\top}\partial_\theta\mathcal L,
\qquad \frac{d\theta^\star}{d\lambda} = -\bigl(\nabla^2_{\theta\theta}F\bigr)^{-1}\nabla^2_{\theta\lambda}F .
$$

The gradient $\nabla_\theta F$ at converged messages is the envelope gradient: the messages can be held. Its *derivative* cannot hold them, since the beliefs move with $\theta$ and $\lambda$. So both second derivatives are the forward-mode derivative of
"build the graph, run the messages to their fixed point, take the envelope gradient". On a graph with loops the same holds for the Bethe energy, because a fixed point of belief propagation is a stationary point of it.

The cost is one such evaluation for every few entries of $(\theta,\lambda)$, and an eigendecomposition of the Hessian: for tens to hundreds of parameters. The formula of the paper avoids the Hessian by a Neumann series; that is not built here.

## What it checks

The formula holds only at an isolated minimum, and gives a number anywhere. Each case where it would be wrong is an error:

- **`ps` is not at the minimum.** The Newton step to it is returned as `step`, and may be at most `tol` times $1+|\theta_i|$ in each parameter. A `fit_em` that stopped at a loose tolerance fails here.
- **A saddle or a maximum:** the Hessian has a negative eigenvalue, beyond the error of the Hessian (below).
- **An undetermined direction.** The logits of weights are fixed only up to a constant, so the Hessian is singular along it. An eigenvalue counts as zero up to the error of the Hessian (below). Directions are found after the Hessian is scaled to a diagonal of ones, so a parameter with a small curvature of its own is not taken for one (LP-124, 88); in `Float32` this ends at $5\cdot10^{-7}$ of the largest curvature. The direction is left out, provided that $\mathcal L$ does not depend on it and that no $\lambda$ pushes the minimum along it. These two are relative to the whole vector, with a tolerance for what rounding leaves ($10^{-8}$ to $10^{-4}$, by the smallest curvature that is kept, and at least $3.5\cdot10^{-4}$ in `Float32`; by differences $10^{-4}$, and an error where the inaccuracy of the Hessian could explain a larger part).
  For $\lambda$ the vector is one column of $\partial^2F/\partial\theta\,\partial\lambda$, after the scaling: with ForwardDiff a $\lambda$ that only tilts $F$ is refused beside any curvature, but one that also moves another parameter $10^{12}$ times more strongly passes, without a minimum (LP-134, 8; a `@test_broken`).
  The derivatives of the messages are converged to that accuracy relative to the column and not to a better one. $F$ itself may not have a slope along such a direction either, by more than `tol` in units of $F$ per unit of the parameter (LP-134, 10): a point exactly on its line
  gives $F$ the slope $-1/2$ in $\log\sigma$ and no curvature, for ever.
- **Derivatives of the messages that have not converged.** Nothing in a sweep shows them: at messages of zero, $m\leftarrow0.99\,m+\lambda$ has converged at once, with the derivative 1 instead of 100. So the second derivatives are taken after $n$ and after $2n$ further sweeps, starting with the number that the messages
  took, and $n$ is doubled until the two agree to $\delta=\sqrt\epsilon$ in every column, each compared with itself, so that a weak $\lambda$ is not lost beside the Hessian (89; by differences to $10^{-3}$, with an allowance for their rounding). If the slowest part shrinks geometrically, the second one is then off by about $\delta^2$.
- **An inference that is not a stationary point**, or a factor of one's own that stops a derivative: the Hessian must come out symmetric. This shows neither with a single parameter nor in the mixed block $\nabla^2_{\theta\lambda}F$.
- **What has another derivative than that of the free energy:** a `StraightThroughFactor`, and factors whose term is taken at fixed messages (`held` in [[gradient_semantics]]).

## The error of the Hessian

An eigenvalue of a symmetric matrix moves by at most the norm of the change of the matrix (Weyl), so what is told from zero depends on how the Hessian was computed (LP-124, 93). The limit is the larger of `rtol`, $10n\epsilon$ (by differences $10^{-6}$) of the largest eigenvalue, and ten times the measured error, all after the scaling. Measured are

- the asymmetry of the Hessian, which is exactly symmetric at a stationary point;
- by differences also the change of the Hessian when the step is doubled, entry by entry, and at least the rounding of the free energy, $\epsilon|F|/(h_ih_j)$.

These are estimates and no bounds, hence the factor ten. **Two limits remain with differences.** An error that is the same at both steps is not seen: a free energy made for it, with terms in $t^4$ and $t^6$ that cancel in the comparison, has a maximum that passes for a minimum.
And a negative eigenvalue inside the band, by the limits above at most $10^{-4}$ of the largest and about $10^{-6}$ on the mixture below, counts as zero. ForwardDiff has neither. By differences the slope is itself a difference, and differencing it again leaves about $\epsilon F/h^2$ of rounding and $h^2$ of truncation. The step $10^{-6}$ of a first derivative would leave $10^{-4}$ of the Hessian; the step for second derivatives is therefore $\varepsilon^{2/3}$, $10^{-4}$ by default, near $\epsilon^{1/4}$.
On the mixture below the error is then about $10^{-7}$. Where it exceeds $10^{-3}$ of the largest eigenvalue the call is refused, and already above $10^{-5}$ if a direction counts as undetermined: the band of ten times the error would otherwise hide a saddle or a slow slope
(review L-006 of PR 268: a negative eigenvalue of $0.004$ beside an error of $6\cdot10^{-4}$ passed). A direction whose curvature is below the limit counts as undetermined, so a very weakly determined parameter needs ForwardDiff. With differences `build` is called at $\lambda$ moved by up to $2\cdot10^{-4}(1+|\lambda|)$: a variance smaller than that needs a smaller `ε` or ForwardDiff.

With several minima, as in mixtures, the result belongs to the minimum that `ps` is.

A frozen parameter can be a hyperparameter: `build` then returns `(graph, ps′)`. Inside the inference a freeze stops the derivative in the messages from one factor to another, so the freezes are taken off there (on the ring below the result is wrong without this), and so are the `detach` marks of edges, since a datum behind one can depend on $\lambda$; which parameters are learned is read before that. `outer` runs the user's own code, so a graph
in it must not freeze a parameter that depends on $\lambda$.

## Two defects found on the way

- **The second derivative of an entropy was infinite.** The entropies of categorical beliefs were written $p\log p$, and the second derivative of $\log$, $-1/p^2$, overflows for $p<10^{-154}$. A point some 26 standard deviations from the other of two regression lines has such a probability.
  All five places now use `LenticulumCore._plogp`, which holds the logarithm constant below 16 times the square root of the smallest normal number. Its slope at $p=0$ is therefore that logarithm, $-351$ in `Float64`, where the true one is $-\infty$.
- **Frozen beside learned parameters under ForwardDiff** made a `Vector{Real}` in the message path (`_pin_coordinates`), which failed with a `MethodError` in a `RegimeFactor`. They now have one element type.

## Tests

`test/hypergradient.jl` of Lenticulum, with ForwardDiff unless said otherwise:

- a mixture of two regressions, four random data sets, $\lambda$ being an input and three observations, $\mathcal L$ the free energy of held-out data that also depends on $\lambda$: gradient and response against the fit repeated at $\lambda\pm h$ by a Newton method (relative error below $10^{-5}$);
- the frozen noise of that mixture as $\lambda$, in the same way, and the refusals;
- the prior mean and variance of a latent variable, against the closed form of probabilistic principal components ($10^{-8}$);
- a ring of four variables, three random models, with the prior means, the prior variance and the frozen noise of the relations as $\lambda$, against repeated fits of the Bethe energy ($10^{-5}$), and against 50 times as many sweeps ($10^{-12}$);
- the entropy term and its two derivatives against the exact values, and the Hessian of a point's free energy against its closed form, up to a distance where it used to be infinite.

- the seven findings of Codex on the first version (LP-124, 81 to 87), each on a small graph: parameters in another order than the graph's, a slope without curvature, `Float32`, detached edges and straight-through factors, a loop whose messages stand still, scales, and $p\log p$ at zero;
- three from its second reading (88 to 90): intercepts with the curvatures 1 and $10^{-6}$ in `Float32`, that loop seen through a coefficient of $10^{-8}$, and $\lambda$ of integers.

Without `ad` the derivatives are central differences of an inference, which needs `Float64`. On the four mixtures they agree with ForwardDiff to $10^{-5}$ (measured $10^{-7}$, on sixteen seeds), and the refusals work as with ForwardDiff; a quadratic whose Hessian has the eigenvalue $\pm10^{-3}$, $\pm10^{-4}$ or 0 tests the limit, and free energies with a chosen fourth-order term test the refusals where the error does not decide. The limit on the messages, $10^{-10}$, over the step $10^{-4}$ bounds the accuracy, and more so where the messages converge slowly. In `Float32` with ForwardDiff the mixture above agrees
with `Float64` to $10^{-3}$. Not covered: factors with a state of their own (refused), reverse-mode backends, and device arrays.

Related: [[em]], [[graph_adjoint]], [[structure_scores]], [[The Regulariser and the Loss]]
