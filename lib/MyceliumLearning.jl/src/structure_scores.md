#implementation #derivation

> Scores for comparing structures whose parameters were fitted: Laplace's approximation of the evidence, and
> the free energy of a prediction, which is normalised also when the factors are not.

> Sources: MacKay, *Bayesian Interpolation*, Neural Computation 4(3), 1992 (Laplace's method for the evidence); [[The Regulariser and the Loss]] §2, §6; code: `structure_scores.jl`, Mycelium's `_without_factors` (`edits.jl`); tests: Lenticulum `test/structure_scores.jl`; measurement: `bench/structure_scores.jl`
>
> Bibliography: [[Bibliography#^mackay1992bayesian|MacKay 1992]]

## Laplace's evidence

A fitted structure's free energy $F(\hat\theta)=-\log p(D\mid\hat\theta)$ falls with every part that is added. BIC adds
$\tfrac12\log N$ per parameter. With $J=F-\log p(\theta)$, $g=\nabla J$, $H=\nabla^2J$ at $\hat\theta$, integrating the second-order expansion of $J$ gives

$$-\log p(D)\;\approx\;J(\hat\theta)-\tfrac12 g^\top H^{-1}g-\tfrac p2\log 2\pi+\tfrac12\log\det H .$$

It is exact when $J$ is quadratic (linear regression with known noise). The term in $g$ allows the point to be a maximum-likelihood fit;
`decrement` reports it, and a large one means the expansion is about the wrong point.

**The Hessian of a graph** is the central difference of the envelope gradient, each at messages converged for the changed
parameters. Differentiating each factor's term twice at fixed beliefs would leave out how the beliefs move, and give the
curvature of EM's bound instead of that of the likelihood. The cost is $2p+2$ inferences and gradients.

**What it refuses.** No prior (without a proper one the integral does not exist; an additive constant left out of
$\log p(\theta)$ changes the comparison between structures of different sizes). A Hessian that is not positive
definite: no minimum, or a flat direction. Two factors in factor analysis under a rotation-invariant prior have one at every mode.
Learned relations that are not normalised in their data channels, whose $F$ is no $-\log p$ ([[LP-022 Constraint factors are normalised in their residual, not their channels]]).

**What it does not see.** Other modes: $m$ equivalent ones make the value $\log m$ too high (the sign of a factor, the order of
mixture components). On a graph with loops $F$ is the Bethe free energy, which can prefer a wrong structure for every large amount of
data ([[RQ-004 Is the Bethe Criterion Consistent for Structure Learning]]); neither score here repairs that.

## Held-out data

The plain free energy of held-out data does not judge a part that is not normalised: a relation $Ax+Bz=c+\varepsilon$ with $A=B=0$, $c=0$
has a low free energy on every data set. `predictive_free_energy` takes the difference of two:

$$F(y\ \text{observed})-F(y\ \text{free})=-\log\frac{Z(y)}{\int Z(y')\,dy'}=-\log p(y\mid\text{the other data},\theta),$$

where $Z(y)$ integrates the product of the factors over the latent variables. The second term is the normaliser, so the score is
a log density of $y$ whatever the factors are, given exact free energies (a tree with exact messages) and a finite normaliser. The test integrates it over $y$
numerically, on random relations: 1, where $e^{-F}$ gives something else. When the relation gives up, the density flattens and the score rises.

The targets are removed from the graph, so a factor that only absorbs its target cannot predict it and is refused. A
plate that loses a node in every replica stays a plate, with its weight.

## Against the exact evidence

`bench/structure_scores.jl`, 2026-12-25, 200 random data sets per row: $x=wz+\varepsilon$ in three dimensions, five structures (which loadings are free), the truth and its
parameters drawn from the prior. The exact evidence is an importance-sampling estimate of the closed-form likelihood's
integral (4000 draws, largest standard error 0.08 nats, so choices between near-equal structures can differ by chance).
The error is that of the score's difference to the structure without loadings, in nats.

| $N$ | score | same choice as the evidence | error, loadings present in the truth | error, a loading absent | evidence lost by the choice |
|---|---|---|---|---|---|
| 30 | BIC/2 | 70.0 % | 1.41 | 1.54 | 0.144 |
| 30 | Laplace, both signs counted | 83.0 % | 0.29 | 0.43 | 0.112 |
| 30 | Laplace, one mode | 76.0 % | 0.71 | 0.69 | 0.105 |
| 30 | 5-fold prediction | 65.5 % | 1.82 | 1.62 | 0.188 |
| 300 | BIC/2 | 91.0 % | 1.52 | 2.26 | 0.068 |
| 300 | Laplace, both signs counted | 96.5 % | 0.12 | 0.31 | 0.036 |
| 300 | Laplace, one mode | 94.5 % | 0.68 | 0.60 | 0.019 |
| 300 | 5-fold prediction | 77.0 % | 3.76 | 3.03 | 0.268 |
| 1000 | BIC/2 | 91.0 % | 1.83 | 2.46 | 0.115 |
| 1000 | Laplace, both signs counted | 98.5 % | 0.09 | 0.29 | 0.027 |
| 1000 | Laplace, one mode | 99.0 % | 0.68 | 0.59 | 0.003 |
| 1000 | 5-fold prediction | 72.0 % | 4.23 | 4.16 | 0.486 |

- Laplace's choice agrees with the evidence at least as often as BIC's in every row; at $N=10$ (not in the table) they agree equally often (64 %), and there BIC's
  choices lose less evidence (0.137 against 0.275 nats).
- The error of BIC does not fall with $N$: it leaves out the terms of order one.
- Laplace's error falls where the structure's loadings are all in the truth, and stays near 0.3 where one is absent.
  There the posterior is not one Gaussian, or two apart, at any $N$: the modes $\pm w$ of an absent loading meet at zero.
- Cross-validation answers another question, how well the fit predicts, and is no estimate of the evidence.

Not measured: graphs with loops, more than four parameters, structures with a discrete latent variable, a prior that is wrong for the data.
