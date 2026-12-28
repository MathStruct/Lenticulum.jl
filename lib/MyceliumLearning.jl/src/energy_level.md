#implementation #derivation

> The constant that a learned energy lacks: $\log Z=\log\int e^{-E}$, so that $E+\log Z$ is a negative log-density. Needed to compare models by their energies and for a log-evidence.
> It comes from noise-contrastive estimation against a reference of known density, with the constant as the only parameter. The result has a standard error, and is refused when the two laws overlap too little for one.

> Sources: Gutmann & Hyvärinen, *Noise-Contrastive Estimation*, AISTATS 2010 (the constant as a parameter of a classifier); Rhodes, Xu & Gutmann, *Telescoping Density-Ratio Estimation*, 2020 ([arXiv:2006.12204](https://arxiv.org/abs/2006.12204)). With a given energy this is also the acceptance ratio method of Bennett (J. Comput. Phys., 1976) and the optimal bridge estimator of Meng & Wong (Statistica Sinica, 1996); these two are named from memory and were not looked up. The derivations of §1, §2 and §4 are written out here. code: `energy_level.jl`; tests: `lib/MyceliumLearning.jl/test/energy_level.jl`; measurement: `bench/energy_level.jl`
>
> Bibliography: [[Bibliography#^gutmann2010nce|Gutmann & Hyvärinen 2010]] · [[Bibliography#^rhodes2020telescoping|Rhodes et al. 2020]]

## 1. The estimate

Let $p=e^{-E}/Z$ be the law of the energy and $q$ the reference. There are $N_1$ points $x\sim p$ and $N_0$ points $y\sim q$; $n=N_1+N_0$, $s_1=N_1/n$, $s_0=N_0/n$. A classifier that knows $E$, $q$ and a guess $c$ of $\log Z$ says that a point $z$ came from $p$ with the probability

$$
w(z) = \frac{s_1 e^{-E(z)-c}}{s_1 e^{-E(z)-c}+s_0\,q(z)} .
$$

Its cross-entropy is convex in $c$, and its derivative vanishes where

$$
\sum_x \bigl(1-w(x)\bigr) = \sum_y w(y) .
$$

The left side minus the right side increases with $c$, so there is one root; the code bisects to the last bit. At $c=\log Z$ both sides have the same expectation, $n s_1 s_0 O$, with the **overlap**

$$
O = \int \frac{p\,q}{s_1 p+s_0 q}\,dz \in [0,1] .
$$

This needs overlap somewhere, not everywhere: where $q$ has no mass, $w=1$ and the point adds nothing. A mode that the reference misses does no harm, as long as the points $x$ have it in the right proportion.

## 2. The standard error

The curvature of the cross-entropy is $H=\sum w(1-w)$ over all points, with expectation $n s_1 s_0 O$ as well. The variance of the derivative is, with $m=s_1p+s_0q$,

$$
N_1\operatorname{Var}_p(1-w)+N_0\operatorname{Var}_q(w) = n\int m\,w(1-w) - n s_1 s_0^2O^2 - n s_0 s_1^2O^2 = n s_1 s_0\,O(1-O) .
$$

Dividing by $H^2$,

$$
\operatorname{Var}(\hat c) \approx \frac{1-O}{n s_1 s_0\,O} = \frac{1-O}{k}, \qquad k = n s_1 s_0 O .
$$

$k$ is the expected number of points of either sample that the classifier takes for points of the other, the **confusable points**. The code uses the empirical variances over $H^2$ (the sandwich form).

**When it can be trusted.** Coverage of $\pm1$, $\pm2$ and $\pm3$ standard errors over 38 400 runs, by the number $k$ found in the run (`bench/energy_level.jl`, 2):

| $k$ | runs | within 1 | within 2 | within 3 | worst error, in standard errors |
|---|---|---|---|---|---|
| below 0.1 | 7593 | 0.087 | 0.161 | 0.232 | 95.6 |
| 0.1 to 1 | 2142 | 0.384 | 0.668 | 0.839 | 10.2 |
| 1 to 3 | 1999 | 0.611 | 0.884 | 0.974 | 5.9 |
| 3 to 6 | 1671 | 0.678 | 0.938 | 0.990 | 4.7 |
| 6 to 10 | 1537 | 0.661 | 0.942 | 0.995 | 3.8 |
| 10 to 20 | 2666 | 0.677 | 0.951 | 0.998 | 3.9 |
| 20 to 50 | 5005 | 0.677 | 0.952 | 0.998 | 3.7 |
| above 50 | 15787 | 0.680 | 0.955 | 0.997 | 5.0 |

With no overlap the reported error stays near a half while the estimate is off by any amount. So `energy_level` refuses below $k=10$, where the reported error would be about 0.3 or more anyway.

## 3. One contrast, or a telescope

For $\mathcal N(0,I)$ against $\mathcal N(0,1.5^2I)$ with 2000 points from each, the root mean square error of $\log Z$ (`bench/energy_level.jl`, 1; 100 runs):

| dimension | one contrast (reported) | $k$ | average of $e^{-E}/q$ over the reference's points | telescope of 8 contrasts (reported) |
|---|---|---|---|---|
| 1 | 0.008 (0.008) | 933 | 0.010 | 0.010 (0.009) |
| 4 | 0.018 (0.018) | 762 | 0.022 | 0.018 (0.018) |
| 16 | 0.040 (0.041) | 374 | 0.087 | 0.035 (0.036) |
| 32 | 0.082 (0.072) | 162 | 0.332 | 0.047 (0.051) |
| 64 | 0.146 (0.166) | 35 | 1.445 | 0.070 (0.072) |
| 128 | 0.800 (0.656) | 1.9, refused | 6.036 | 0.088 (0.103) |

The telescope goes through laws between the two and adds up the differences; it had the same total number of points, and exact draws from the laws in between. It wins once $k$ is a small part of the points, and loses little before that. But it needs those draws:

- For a **given energy** the laws between it and the reference have to be sampled by a Markov chain, whose error no formula here contains. The way of Rhodes et al. avoids that by mixing data and noise. The densities of such mixtures are unknown, so each ratio has to be learned, and the error of a learned ratio is unknown as well.
- An energy **per noise level** has them for free: the data with noise added are exact draws at each level.

Hence the choice: one contrast is the function, and the telescope is the same function called along a chain. For this the reference may itself lack its constant: the result is then $\log Z_E-\log Z_r$. The test "a chain of laws is not" goes from a normal law through 13 noise levels to a mixture that does not overlap it, in one and three dimensions.
With new points for every step the errors are independent and their squares add. If a level's points serve in both of its steps, they are correlated and the sum of squares is not the variance.

The average over the reference's points alone needs no points of the energy, but fails silently where the reference misses mass: with a second mode out of reach that holds 30 % of it, it is off by $\log 0.7=-0.36$ in the limit, while the contrast is right (test "a reference that misses a mode").

## 4. Points that are not the energy's

§1 supposes $x\sim e^{-E}/Z$. If $x$ are data and the learned energy is not quite theirs, $\hat c$ converges to something else than $\log Z$, and the standard error does not say so. There is a partial check. If the energy is right, the residual, $1-w$ at each $x$ and $-w$ at each $y$, has mean zero when multiplied by
**any** function $h$ of the point:

$$
N_1\int p\,(1-w)\,h - N_0\int q\,w\,h = n\int m\,\bigl(w(1-w)-(1-w)w\bigr)h = 0 .
$$

`mismatch` takes $h=w$, subtracts the part that the choice of $c$ has used up ($h=w-\sum w^2(1-w)/\sum w(1-w)$), and divides by its standard deviation. A warning comes above 5. Points from $\mathcal N(0,1)$, the energy $\frac\lambda2(x-m)^2$, the reference $\mathcal N(0,2^2)$, 2000 points from each (3 of the script):

| energy | bias of $\log Z$ | reported error | mean of `mismatch` |
|---|---|---|---|
| right | 0.001 | 0.014 | 0.1 |
| $\lambda=1.1$ | −0.020 | 0.015 | −2.5 |
| $\lambda=1.3$ | −0.063 | 0.017 | −6.2 |
| $\lambda=0.7$ | 0.048 | 0.010 | 9.8 |
| $m=0.1$ | −0.003 | 0.014 | −0.4 |
| $m=0.3$ | −0.030 | 0.015 | −3.3 |

So it sees a wrong width better than a wrong place, and a bias of twice the reported error passes without a warning ($m=0.3$). It cannot see a mode with a wrong weight where the reference has no mass. **Draws from the model itself have none of this bias.**

**A mode that no point shows** (Gemini's review of pull request 267). If $e^{-E}$ has a mode that neither the points $x$ nor the reference reach, no statistic of these points can know of it. The energy of $\tfrac12\mathcal N(0,1)+\tfrac12\mathcal N(20,1)$, with
$x$ from the mode at 0 only and the reference $\mathcal N(0,1.5^2)$: $\log Z$ is too low by $\log 2$, 82 standard errors, with an overlap of 0.93 and a `mismatch` of 1.1 (a `@test_broken`). It happens with a Markov chain that has not mixed, and with data when the
learned energy has a mode of its own away from them. A reference broad enough to reach such modes is the only protection. A mode that $x$ has and only the reference misses does no harm (§1).

With the energy $\frac\lambda2(x-m)^2$ learned by [[energy_discrepancy]] from $N$ data points (4 of the script), against its own $\log Z$: from $N$ other data the error is 0.041 ($N=300$) and 0.014 ($N=3000$), where 0.036 and 0.011 are reported; from draws of the model 0.034 and 0.012, where 0.036 and 0.011 are reported. Here the family contains the law of the data; for one that does not, the bias stays as $N$ grows.

**The reference must not be fitted to the same points.** To first order this would not matter, since every reference has the same $\log Z$ as its limit. To second order it does (5 of the script; a Gaussian in three dimensions, nine fitted parameters): the bias is −1.22, −0.69 and −0.18 standard errors for 30, 100 and 1000 points, and at most 0.11 with a reference fitted to other points.

## 5. What is exact and what is not

Exact: the root of the equation in §1, for given points; that $\log Z$ solves it in expectation if the points come from both laws. The energies themselves are rounded, and a large free constant makes that matter: in Float32 with an offset of $10^7$ their steps are 1, and
the estimate was wrong by 83 standard errors (root mean square of 200 runs with 2000 points; measured once, the script is not in the repository) before `energy_level` refused it. It now refuses when that step exceeds the standard error; an offset of $10^5$, a step of 0.008, still passes. Subtracting the constant afterwards
does not bring the digits back.

Approximate: the standard error and the normal law behind it (large $k$); `mismatch` as a standard normal number. It has somewhat heavier tails for few confusable points: with a right energy and $k$ around 12 and 24 it exceeded 5, a false alarm, in about 3 of 10 000 runs (2 of the script).

## 6. What it does not do

- **Learn the energy with its constant.** That is noise-contrastive estimation of all parameters, as F12 did (`lib/VariationalDiffusion.jl/examples/clean_energy.md`). There is no loss for it here.
- **A constant per condition.** An energy that is a density only of some channels given the others has a $Z$ that depends on those others. This function gives one number, for points on all channels.
- **Correlated points.** The standard error counts each point as independent.
- **Many dimensions with a poor reference.** The overlap shrinks exponentially with the dimension at a fixed misfit per coordinate; see the table in §3.
- **Trained networks.** Nothing here was measured on an `EnergyNetwork`; the levels in the test are exact mixtures.
- **Device arrays:** the form that takes energies runs on them (tested with JLArrays, not on a GPU); each step of the bisection is one reduction.
