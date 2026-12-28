#implementation #derivation

> A loss for a learned energy that is no normalised density of its data ([[LP-022 Constraint factors are normalised in their residual, not their channels|LP-022]]): an
> unnormalised toric factor, a DEQ with its state observed, an energy of your own. It compares the energy of each data point with those of a few perturbed
> points. No sampling of the model, no derivative in the data. It learns the energy up to a constant.

> Sources: Schröder, Ou, Lim, Li, Vollmer & Duncan, *Energy Discrepancies: A Score-Independent Loss for Energy-Based Models*, NeurIPS 2023 ([arXiv:2307.06431](https://arxiv.org/abs/2307.06431)), §3 (Theorem 2: score matching for short perturbations, maximum likelihood for long ones), §4 (the estimator with $w$, Theorem 3), Appendix B.1 (the bias), Appendix D.3 (binary data). The derivations of §1 and §2 are written out here; that $w=1$ has the right minimiser for every $M$ was derived here and not found stated in that paper. code: `energy_discrepancy.jl`; tests: `lib/MyceliumLearning.jl/test/energy_discrepancy.jl`, `lib/AlgebraicFactors.jl/test/energy_discrepancy.jl`, `lib/ImplicitLayers.jl/test/energy_discrepancy.jl`; the measurement before it: `lib/VariationalDiffusion.jl/examples/clean_energy.md` (F12)
>
> Bibliography: [[Bibliography#^schroeder2023discrepancy|Schröder et al. 2023]]

## 1. The loss

Let $p$ be the law of the data, $q(y\mid x)$ a kernel that perturbs a point, and $E$ the energy. The **energy discrepancy** is

$$
\mathrm{ED}(E) = \mathbb E_{p(x)}[E(x)] - \mathbb E_{p(x)q(y\mid x)}\bigl[E_q(y)\bigr], \qquad E_q(y) = -\log\int q(y\mid x')\,e^{-E(x')}\,dx' .
$$

Write $p_E(x\mid y) = q(y\mid x)e^{-E(x)+E_q(y)}$. This is normalised for every $E$ whose $E_q$ is finite, also when $e^{-E}$ itself has no finite integral. Then

$$
\mathrm{ED}(E) = -\mathbb E\bigl[\log p_E(x\mid y)\bigr] + \mathbb E\bigl[\log q(y\mid x)\bigr],
\qquad
\mathrm{ED}(E) - \mathrm{ED}(-\log p) = \mathbb E_y\,\mathrm{KL}\bigl(p(x\mid y)\,\Vert\,p_E(x\mid y)\bigr) \ge 0 .
$$

So it is the negative log-likelihood of guessing a data point from its perturbed version. If $q>0$, equality needs $e^{-E(x)}/p(x)$ to be a function of $y$ alone, hence constant: the
minimiser is $E = -\log p$ up to a constant.

**Only some channels perturbed.** If $q$ leaves the channels $c$ as they are, $y$ determines $x_c$, and the same argument holds for each value of it: the minimiser is
$E(x) = -\log p(x_{\text{rest}}\mid x_c)$ up to a function of $x_c$. This is the right use for a relation whose energy is flat along itself, such as a DEQ: its $e^{-E}$ has no finite integral
over both channels, but one over the state given the input.

## 2. The estimator

The kernels here are symmetric, $q(y\mid x') = q(x'\mid y)$, so $e^{-E_q(y)}$ is an expectation over points $x'_j\sim q(\cdot\mid y)$. With one $y$ per data point and $M$ such points,

$$
L_{M,w} = \frac1N\sum_i \log\Bigl(\frac wM + \frac1M\sum_{j=1}^M e^{E(x_i)-E(x'_{ij})}\Bigr) .
$$

This is the contrastive form of the paper with its $w$-stabilisation. The points are given to the loss from outside, so they are fixed while it is differentiated.

**The value is biased by $O(1/M)$.** With $v = \mathbb E[e^{E(x)-E(x')}\mid x,y]$ and to leading order

$$
\mathbb E[L_{M,w}] - \mathrm{ED} \approx \mathbb E\Bigl[\frac{w}{M v} - \frac{\operatorname{Var}(e^{E(x)-E(x')}\mid x,y)}{2Mv^2}\Bigr] .
$$

The second part, Jensen's inequality, makes the loss too low. An optimiser can use it: with $w=0$ an energy that is high at all $M$ points of some data point lowers the loss without limit, although $\mathrm{ED}$ is bounded.
Test "the value, its closed form and its bias" has the closed form for a Gaussian.

**With $w=1$ the minimiser is right for every $M$, also $M=1$.** Then

$$
L_{M,1} = -\frac1N\sum_i \log\frac{e^{-E(x_i)}}{e^{-E(x_i)}+\sum_j e^{-E(x'_{ij})}} - \log M ,
$$

the cross-entropy of a classifier that has to find the data point among $M+1$ points. Given $y$ and the unordered points $u_0,\dots,u_M$, the data point is $u_k$ with a probability proportional to
$p(u_k\mid y)\prod_{l\ne k}q(u_l\mid y)$. Since $p(u\mid y)\propto p(u)q(y\mid u)$ and $q$ is symmetric, that is proportional to $p(u_k)$. The cross-entropy is smallest where the classifier has these probabilities, at
$e^{-E}\propto p$. So the expected loss is minimal at $E=-\log p$, for any width of the kernel; $M$ and the width only change how large the sampling error is. It is a form of noise contrastive estimation in which the noise is made from the data point.
F12 used this value, and it is the default.

With another $w$ the minimiser is wrong by an amount that vanishes as $M\to\infty$: too flat for $w>1$, too steep for $w<1$. The test "w = 1 has the right minimiser" sums over all configurations of a law on four states, without sampling:
at the true energy the gradient is below $10^{-14}$ for $w=1$ and $M=1,2,3$, and points to flatter energies for $w=4$ and to steeper ones for $w=1/4$.

**What is exact and what is not.** Exact: the minimiser of the expected loss for $w=1$; the derivative of the loss for given points. Approximate: the value as an estimate of $\mathrm{ED}$ (bias $O(1/M)$), and any fit from $N$ data points and their drawn points (sampling error, larger than that of maximum likelihood).

## 3. The implementation

- `energy_discrepancy(e, E)` takes energies: `N` of the data and `M × N` of the perturbed points. A network that evaluates a batch at once uses this form.
- `energy_discrepancy(f, points, perturbed, ps, st)` evaluates a factor at points on **all** its channels, by the term that it has in the graph's free energy, one point at a time. A channel without a value is refused, since the factor would integrate it out.
- `perturbed_points(rng, points, kernels; M)` draws. `GaussianPerturbation(σ)` or `GaussianPerturbation(lo, hi)`, one width per data point; `LabelPerturbation(labels; probability)`, which replaces a label by a uniform one. With `probability = 1` for
  all channels, $y$ tells nothing about $x$, and $\mathrm{ED}$ is the negative log-likelihood itself up to a constant.

The logarithm of the sum is taken after subtracting $\max(\max_j(E(x)-E(x'_j)),\log w)$, which is held constant in the derivative (its derivative cancels). The result can neither overflow nor become $\log 0$
while the differences $E(x)-E(x'_j)$ are numbers of the type of the energies. A difference too large for the type is refused, one too far below zero counts as $-\infty$ (with $w=0$ it is refused if every difference of a data point is).

A perturbed point of energy $+\infty$ is one outside the support. It adds nothing to the sum, nor to its derivative, whatever the derivative of its energy. That is exact where the point stays outside when the parameters move. It is not where the
parameter is just about to admit it: for $E(x')=-\log t$ at $t=0$ the term is $t\,e^{E(x)}$, with a slope that is not zero, but the derivative of $E$ is infinite and the loss takes 0.

A training step, for any rule or optimiser:

```julia
P = perturbed_points(rng, batch, (z = GaussianPerturbation(0.05, 1.0),); M = 16)
g = parameter_gradient(p -> energy_discrepancy(f, batch, P, p, st), ps; ad = AutoForwardDiff())
```

## 4. What it does not do

- **The constant.** The loss is the same for $E$ and $E+c$. An energy with a free constant gets a random one from the rounding errors that an adaptive optimiser scales up (F12). The absolute level is L14.
- **Weights of modes far apart.** If no perturbation leads from one mode to the other, their relative weight has no influence on the loss: for modes at $\pm4$ and steps of 0.2 its slope is below $10^{-12}$ at a wrong weight (a `@test_broken`). With widths log-uniform
  between 0.2 and 6 the weight is found. The widest kernel has to reach the farthest modes.
- **Parameters that only move the energy along unperturbed channels** are not learned, and get a zero gradient.
- **Frozen parameters, graphs and minibatch loops.** The loss is that of one factor whose channels are all observed. It is not a term of the graph's free energy, and `train!` and `freeze` do not know it. A factor with latent neighbours is not covered.
- **Many dimensions.** Nothing is measured here beyond three. The variance of the estimate must be expected to grow with the dimension, since most perturbed points are then unlikely ones. A clean energy trained by NCE failed near surfaces with four and more free directions (F53).
- **Device arrays.** The form that takes energies runs on them (tested with JLArrays, not on a GPU). Drawing the points and evaluating a factor point by point are host code.
- The warning of `free_energy_gradient` (LP-022) is unchanged: this loss is an alternative to that gradient, not a cure of it.
