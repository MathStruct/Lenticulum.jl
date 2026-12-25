# [Lenticulum](@id lenticulum)

```@meta
CurrentModule = Lenticulum
```

The user-facing package: **Gaussian beliefs** and the **linear-Gaussian factors** built on
them. If you want to try the framework on something, start here — everything in this package
has a closed form, so you can check the answers.

## Gaussian beliefs

`GaussianBelief` stores a Gaussian in **canonical form** — information vector `η = Λμ` and
precision `Λ = Σ⁻¹` — rather than as a mean and covariance. Two reasons:

1. **Pooling becomes addition.** Combining two beliefs adds their canonical parameters, which
   is exact, associative, commutative and total.
2. **Improper beliefs are representable.** A factor → variable message is a *likelihood*, and
   a likelihood constraining only some directions has a singular `Λ`. The moment form cannot
   write that down at all.

```julia
g = Gaussian([1.0], fill(2.0, 1, 1))   # from mean and covariance
belief_mean(g), belief_cov(g)           # back again
uninformative(1)                        # η = 0, Λ = 0
isproper(g)                             # is Λ positive definite?
```

`belief_mean` on an improper belief throws rather than returning a plausible-looking
pseudo-mean.

## The factors

| factor | is | channels |
|---|---|---|
| `GaussianFactor` | ``p(y \mid x) = \mathcal{N}(y; Ax+b, Q)`` | two, named |
| `GaussianPrior` | ``\mathcal{N}(\mu, \Sigma)`` on one channel | one |
| `LinearConstraintFactor` | ``0 = \sum_i A_i x_i - c + \varepsilon`` | **any number** |
| `HardConstraintFactor` | ``\sum_i A_i x_i = c`` **exactly**; messages are `ExtendedGaussian`s | any number |
| `SwitchingConstraintFactor` | ``0 = \sum_i A_i x_i - b_k + \varepsilon``, outcome ``k`` of weight ``w_k`` | any number, plus the outcome |
| `RegimeFactor` | ``0 = \sum_i A_{i,k} x_i - b_k + \varepsilon_k``, ``\varepsilon_k \sim \mathcal{N}(0, Q_k)``: coefficients and noise per outcome | any number, plus the outcome |
| `NonlinearFactor` | ``p(y \mid x) = \mathcal{N}(y; f(x), Q)``, ``f`` given | two, named |
| `LikelihoodFactor` | ``p(y \mid x) = L(y \mid Ax + b)``, ``L`` non-Gaussian (counts, ordered categories) | two, named |

`GaussianFactor` is *bidirectional*: both `(x observed, y unobserved)` and the reverse, each
exact. By default parameters are `(A, b)` and `noise` is fixed. Opt-in
`learn_noise=true` (full covariance), `:diagonal` or `:isotropic` (one variance for all dimensions) adds positive-precision noise
coordinates; train them with normalised free energy, not the residual norm alone.
GaussianPrior supports the same covariance-learning options with its mean fixed.
`lib/Lenticulum.jl/test/learnable_noise.jl` checks these parameter derivatives against references.

`LinearConstraintFactor` is the **acausal** generalisation — one equation over `n` channels,
none of them distinguished, with one supported polarity per channel. It subsumes
`GaussianFactor` exactly (same messages, same energy) and is what you want for conservation
laws, balance equations and anything written as a relation rather than an assignment:

```julia
# Kirchhoff's current law at a three-way node: i₁ + i₂ + i₃ = 0
f  = LinearConstraintFactor((i1 = 1, i2 = 1, i3 = 1), 1; noise = 1e-8)
ps = (A = (i1 = ones(1,1), i2 = ones(1,1), i3 = ones(1,1)), c = [0.0])
```

The `noise = 1e-8` there stands in for a relation that holds exactly. `HardConstraintFactor`
holds it exactly: its messages are `ExtendedGaussian`s (LenticulumCore), hard along what the
equation fixes and flat along what it cannot see, so `HardConstraintFactor((i1 = 1, i2 = 1, i3 = 1), 1)`
with the same parameters is Kirchhoff's law itself. Its free energy is the finite limit of the
noisy relation's as the noise vanishes (`hard_constraint.md`, "Free energy"); on trees the Bethe
free energy of a graph with it is ``-\log Z``.

`SwitchingConstraintFactor` lets one discrete outcome choose the right-hand side: a
measurement of the linear observable ``\sum_i A_i x_i``. It is the smallest factor that leaves
the Gaussian class. Its message to a continuous channel is a mixture of ``K`` Gaussians, its
message to the outcome a `CategoricalBelief`, and its local free energy is closed form. With
`K = 1` it is a `LinearConstraintFactor`. Both constraint factors also have a mean-field message
(`Mycelium.mean_field_message`), used when their node is added with `rule = MeanField()`, and an
exact message for mixture inputs (`Mycelium.mixture_message`), used by `rule = MixtureReduction(M)`;
on `rule = ExpectationPropagationRule()` a switching node sends Gaussian sites instead of
mixtures. In a plate, tied switching factors send their outcome messages as one block and
evaluate their free energy in one call (`FrozenSwitchingBeliefs`).
`RegimeFactor` lets the outcome choose the coefficients and the noise as well (mixtures of
regressions, of factor analysers, Gaussian mixtures with one covariance per component). It is
exact inside a Mycelium cluster node and is a one-factor cluster outside one. The
tutorial [mixtures from switching factors](@ref tutorial-switching) works through both. The design
and the experiments behind it are in
the vault notes *Switching Constraint Factors* (the theory) and *Composing Stochastic Factors*
(the experiments):

```julia
# a three-component mixture in the plane, z = b_k + ε
f  = SwitchingConstraintFactor((z = 2,), 3, 2; noise = 0.1)
ps = (A = (z = Matrix(1.0I, 2, 2),), b = [-1.0 1.0 0.0; 0.0 0.0 2.0], logw = zeros(3))
```

`NonlinearFactor` takes a hand-written function (a measurement model, known dynamics) and
approximates its messages through a local linear model: the Jacobian (`Linearization()`, the
extended Kalman filter) or sigma points (`Unscented()`, the unscented Kalman filter). Backward
messages are linearised at the cavity belief, and `iterations > 1` relinearises the posterior
in `invert`, which is Gauss–Newton on the MAP:

```julia
f = NonlinearFactor(x -> [hypot(x[1], x[2])], 2 => 1; noise = 0.01, method = Unscented())
```

`LikelihoodFactor` observes a Gaussian latent through a non-Gaussian likelihood of a linear
predictor ``z = Ax + b``: `PoissonLikelihood` (counts, log link), `BivariatePoissonLikelihood`
(two counts with a common shock) or `OrdinalProbitLikelihood` (ordered categories; one cutpoint
is binary probit), or any `AbstractLikelihood` you define. The message to ``x`` is Gaussian, by
`Laplace()` or `ExpectationPropagation()` (adaptive Gauss–Hermite moments) at the cavity; the
message to ``y`` is the predictive, a `CategoricalBelief` over the outcomes:

```julia
f = LikelihoodFactor(OrdinalProbitLikelihood([-1.0, 1.0]), 2; A = [1.0 -1.0],
                     method = ExpectationPropagation())
p = predictive(f, Gaussian([0.3, 0.0], [1.0 0.2; 0.2 0.5]))
probabilities(p)            # P(y = 1), P(y = 2), P(y = 3)
```

## Known gaps

- Covariance learning is opt-in for GaussianFactor/GaussianPrior; other factor
  families retain their own noise restrictions.
- A loopy graph of constraint factors cannot bootstrap without a weak prior on every variable.

## API

```@index
Modules = [Lenticulum]
```

```@autodocs
Modules = [Lenticulum]
```


## Exact Gaussian game composition (LP-009)

`ComposedFactor(first,second)` supports two GaussianFactors sharing an intermediate
channel of matching dimension. The internal channel is integrated out; endpoint game/free
energy equals the collapsed GaussianFactor with covariance `B*Q₁*B' + Q₂`, including
propagated first-stage noise. Both endpoint polarities, messages and Gaussian pushforwards
are exact. Component noise hyperpriors and other compositions are unsupported.
Independent TensorFactor games use NamedTuple products keyed by `parts`, preserving each
branch's channel game and grading; scalar free energies add. Correlated beliefs are refused.

## Composite parameter gradients

Gaussian `ComposedFactor(a,b; coupling)` is a collapsed endpoint game. Its historical
diagonal, exact and analytic pathwise gradients all differentiate that collapsed law;
there is no exposed internal message to cut. Score coupling currently requires Dirac
input/endpoint beliefs, explicit `rng` and `nsamples >= 2`, and a fixed scalar baseline.
It samples the exact internal posterior and returns `MyceliumLearning.GradientEstimate` with
componentwise standard errors. The baseline equal to the reference endpoint NLL cancels
the posterior score noise. ForwardDiff/Zygote and reference differences support the
analytic gradients; the score estimator uses the documented schedule-backend whitelist.
An explicit Mycelium graph exposes internal boundaries when different cuts are needed.


The private static-replay message adapters for GaussianFactor, GaussianPrior and
GaussianComposite carry the selected AD backend context while retaining their
existing functional inverse formulas. This preserves CPU ForwardDiff/Zygote
marginal-likelihood gradients when ImplicitLayers replay selects its IFT backend.
It adds no dense device Gaussian factorisation; the JLArrays diagonal-message
subset is described under [Mycelium](@ref mycelium).
