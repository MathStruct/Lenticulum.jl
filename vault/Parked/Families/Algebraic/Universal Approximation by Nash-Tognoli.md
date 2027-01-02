#model #derivation

> A smooth embedded relation can be approximated in its original coordinates. Inference also depends on the projections we intend to use.

> Sources: Banecki (2026), *Optimal embedding dimension in the Nash–Tognoli theorem*, [preprint](https://arxiv.org/abs/2605.22928), Theorem 1.3. Lerario and Stecconi (2021), *What is the degree of a smooth hypersurface?*, Corollary 7 (§1.6, p. 210) for the degree bound and Theorem 5 for the condition number, [paper](https://doi.org/10.5427/jsing.2021.23l).
> tests: see the linked derivations and sources. Independent verification remains open under Q62.
>
> Bibliography: [[Bibliography#^banecki2026optimal|Banecki 2026]] · [[Bibliography#^lerario2021degree|Lerario & Stecconi 2021]]

## The theorem

Nash–Tognoli gives a nonsingular real algebraic model up to diffeomorphism for a compact smooth manifold without boundary. Banecki's preprint gives a stronger embedded statement. For a smooth compact submanifold without boundary in $\mathbb{R}^N$ one may take the real locus of a nonsingular complex algebraic subset defined over the reals in the same ambient dimension, up to a small isotopy. Obstructions for cycles in other ambient varieties do not establish an obstruction here.

A finite list of defining equations fits [[The Veronese Parametrisation]] by taking their maximum degree and padding the coefficient rows. This gives no prescribed row count or sparse support. Even on a smooth locus the chosen list can have dependent differentials.

## Degree bounds

For a compact $C^2$ hypersurface without boundary of reach $\rho>0$ inside a disk $D$ with boundary clearance greater than $\rho$, Lerario and Stecconi give an isotopic polynomial zero set **inside the disk** with

$$
d\le 2c(D)(1+\rho^{-1}+5N\rho^{-2}),
$$

where $c(D)>0$ is a constant depending on the size of the disk $D$ (and in particular on the diameter of the hypersurface). This bounds the degree for the topology in that setting. An error tolerance for a particular inference query, control outside the disk and recovery of coefficients from samples are separate demands.

## Which approximation matters?

Translate the parabola $x=y^2$ to $x=y^2+\varepsilon$ with $\varepsilon>0$. Even a small positive translation removes the fibre at $x=0$. On a compact patch away from the fold one instead has a uniform inverse bound. [[Regular Branches Under Approximation]] gives a quantitative result there and explains why full residual rank alone does not suffice.

For arbitrary codimension, seek degree and factor-size bounds under explicit regularity, separation and projection margins. Report those margins for every requested polarity. See [[RQ-017 Uniform Answers Under Composition]] and [[Backlog F Families]] F70.

Related: [[Varieties Ideals and Real Nullstellensatz]], [[The Veronese Parametrisation]], [[Open Problems in Algebraic Implicit Learning]], [[Implicit Learners]]
