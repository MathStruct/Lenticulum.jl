#experiment

> A learned relation has to say where it is and how much mass each part of it has. This experiment learns the two with two functions, a residual first and an energy along the relation after it, and compares them with one
> energy that does both, at equal cost. It measures separately whether each branch is found and whether it gets the right share.

> Sources: original to this repository. F62 ([[Backlog F Families]]), on the formulas of [[Geometry and Mass of a Relation]] (V130) and the calibration suite ([[calibration]], [[branch_shares]], [[energy_shares]],
> [[clean_energy]]); code: `bench/support_density.jl`, raw rows in `bench/data/support_density/`. Not reviewed by another model family.

Run `julia -t 4 --gcthreads=1 --project=bench bench/support_density.jl` from the repository root.

## 1. Plan (written and committed before the first full run)

### Laws and queries

All in the plane, with data noise $s=0.02$, from the suite: the **D-curve**, the **circles 90/10**, the **lemniscate** $y^2=x^2-x^4$ (a crossing) and the **pitchfork** $xy=y^3$ (a crossing, and two curves that end). Added here: **circles 99/1**, the same
circles with a tenth of the weight on the outer one.

- **Geometry:** $x$ on the grid of the suite (step 0.1, from −1.4 to 1.4; for the circles from −2.4 to 2.4); for the D-curve also $y$ from −2.4 to 2.4, for the pitchfork also $y$ from −1.4 to 1.4 without 0. Queries beyond the relation are the **empty fibres**.
- **Mass:** the clamps of the suite with more than one branch; for the lemniscate $x=0.2,0.4,0.6,0.8$.

### Arms

| arm | energy | training |
|---|---|---|
| **one** | $\lvert x\rvert^2/2R^2+\mathrm{net}(x)$ | NCE against a mixture of 8 Gaussians fitted to the data, the best loss of F12 |
| **split** | $\tfrac12\lambda^2\rho^2-\log(\lambda\lvert\nabla\rho\rvert)+U$ | $\rho$ with half of the budget, by the geometry loss; $\lambda$ from the distances of data to the zeros; both frozen; then $U$ by the same NCE |
| **split-0** | $\tfrac12\lambda^2\rho^2+U$ | the same $\rho$ and $\lambda$; no volume correction |
| **joint** | that of split | $\rho$, $\lambda$ and $U$ together by NCE: the same form without the separation |

The **geometry loss** is, with $y=x+h\varepsilon$ and $h$ log-uniform in $[0.02,1]$,

$$
\mathbb E\,\frac{\lvert\rho\nabla\rho(y)-(y-x)\rvert^2}{h^2}+\mathbb E\,\frac{\rho(x)^2}{0.02^2}.
$$

The first term is denoising score matching for the energy $\rho^2/2$. In F12 that loss loses the weights of separate branches, because it does not see a constant on each of them. Here this is wanted: nothing in the loss trades one separate branch against another, so
for a function class that can fit all of them its minimum does not depend on their weights (argued, not proved; at large $h$ and with a finite network it holds only approximately). The constant of $\rho^2$ that the first term leaves free is set to 0 by the second.

$\lambda$ is one number, and at least 1. That bounds the precision below, as V130 asks. The *weighted residual* is still not bounded below away from the relation: $\rho$ may have zeros that are not on it. This is measured as a wrong answer.

**Equal compute.** Every arm trains until it has used $2.5\cdot10^{11}$ multiply-adds in matrix products, counted in the code, forward and backward. One network of width 128 (17025 parameters) against two of width 88 (16371). The derivative $\nabla\rho$ makes a step dearer, so those
arms take fewer steps. Not counted: activations, Adam, the fitted mixture, which all arms share.

### Two readings

- **Geometry.** An answer counts for a branch within $\tau=0.1$, as in the suite. Answers are the zeros of $\rho$ on the slice; for an energy its local minima on the slice, taken (i) all, (ii) below the 95 % quantile of the energies of held-out data, the rule of F3, (iii) below the best of all thresholds, chosen on
  the answers themselves. (iii) is not a method but a bound for all of them. Reported: recall, precision, their harmonic mean **F1**, the part of the empty fibres that get an answer, the recall of the outer circle, and the recall at $0.1\le\lvert x\rvert\le0.3$ next to a crossing.
- **Mass.** The **TV** between the exact shares of the branches and those of $e^{-E}$ on the slice, by quadrature, so no sampler is involved. For $\rho$ also the shares from the zeros alone, $e^{-U}\lvert\nabla\rho\rvert/\lvert\partial_F\rho\rvert$ (V130, §6).

### Criteria

Eight seeds, paired; 95 % intervals over seeds by Student's t, for each law by itself and without a correction for five laws.

1. **Geometry.** Split finds more: F1 of its zeros minus F1 of *one* under rule (ii) has its interval above 0, on the circles 99/1 and on the lemniscate. Against bound (iii) the same question says whether the gain is more than a better threshold.
2. **Mass.** Split is no worse: the interval of the difference in TV to *one* ends below 0.01, on every law.
3. **The volume correction helps**: the interval of TV(split) − TV(split-0) lies below 0 on at least one law, and above 0 on none. This is the expectation of V130, §6.
4. **The separation itself** and not the form of the energy does it: split against joint, F1 and TV.

**Separation is worth a place in the library only if 1 holds against (iii) too, and 2 holds.** Anything else is reported as it is.

### What the pilots changed

Seeds 1001 and 1002, used only for this. With the noise of F12 several arms, *one* among them, put mass where neither data nor mixture reach (log-likelihoods up to 100 nats below the law). Since then a tenth of the noise is $\mathcal N(0,1.5^2I)$, for all arms. Of the step sizes
$2\cdot10^{-3}$ and $6\cdot10^{-3}$ *one* gets the larger and the others the smaller, each its better one. In the last pilot split lost to *one* on the pitchfork (F1 0.83 against 1.00) and was ahead of rule (ii) only on the circles 99/1 and slightly on the lemniscate; so the pilots do not promise
that criterion 1 holds against (iii), or 2.

## 2. Result (2027-01-02, Julia 1.13.4, 8 seeds, 18 minutes on 4 threads)

**Separating the two did not pay off.** With the same number of multiply-adds, one energy finds the branches at least as well and has shares that are at least as good; only the usual threshold on that energy loses the rare circle. The separation does not earn a place in the library in this form.

| criterion | outcome |
|---|---|
| 1. geometry, against the 95 % rule | **not met**: better on the circles 99/1 (+0.274 ± 0.199), not on the lemniscate (−0.023 ± 0.098); worse on the D-curve and the pitchfork |
| 1. against the best threshold (bound iii) | **not met**: ahead on no law, behind on the circles 99/1, the D-curve and the pitchfork |
| 2. mass no worse by more than 0.01 | **not met** on any law: the intervals end between 0.016 and 0.39. No law shows split better, and none shows it worse beyond the interval |
| 3. the volume correction helps | **not met**: better on no law, slightly worse on the pitchfork (+0.022 ± 0.012) |
| 4. separate against joint training | F1 better on the lemniscate (+0.203 ± 0.152) and the pitchfork (+0.171 ± 0.107), open on the other three; the shares do not differ beyond the intervals |

Mean ± half the 95 % interval over seeds.

### Geometry

F1 of the answers:

| law | one, 95 % rule | one, best threshold | split, zeros | joint, zeros |
|---|---|---|---|---|
| D-curve | 0.999 ± 0.003 | 0.999 ± 0.003 | 0.919 ± 0.079 | 0.801 ± 0.111 |
| circles 90/10 | 0.947 ± 0.033 | 0.985 ± 0.004 | 0.835 ± 0.157 | 0.906 ± 0.100 |
| circles 99/1 | 0.500 ± 0.000 | 0.987 ± 0.005 | 0.774 ± 0.199 | 0.655 ± 0.332 |
| lemniscate | 0.925 ± 0.001 | 0.925 ± 0.001 | 0.903 ± 0.098 | 0.699 ± 0.155 |
| pitchfork | 0.997 ± 0.004 | 0.997 ± 0.004 | 0.791 ± 0.031 | 0.620 ± 0.096 |

The three cases the task asks for:

| | one, all minima | one, 95 % rule | split, zeros | joint, zeros |
|---|---|---|---|---|
| **rare ring**: recall of the outer circle, 90/10 | 0.983 ± 0.005 | 0.877 ± 0.088 | 0.883 ± 0.131 | 0.978 ± 0.011 |
| the same, 99/1 | 0.984 ± 0.007 | 0.000 ± 0.000 | 0.764 ± 0.217 | 0.661 ± 0.345 |
| **crossing**: recall beside it, lemniscate | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.969 ± 0.074 | 0.656 ± 0.248 |
| the same, pitchfork | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.986 ± 0.033 | 0.639 ± 0.138 |
| **empty fibres** answered: D-curve | 1.000 | 0.000 | 0.163 ± 0.254 | 0.423 ± 0.302 |
| circles 90/10 | 1.000 | 0.000 | 0.375 ± 0.371 | 0.062 ± 0.148 |
| circles 99/1 | 1.000 | 0.000 | 0.438 ± 0.414 | 0.312 ± 0.311 |
| lemniscate | 1.000 | 0.000 | 0.188 ± 0.311 | 0.562 ± 0.349 |
| pitchfork | 1.000 | 0.000 | 0.703 ± 0.078 | 0.797 ± 0.209 |

1. **The rare ring is in the energy; the threshold loses it.** The local minima of *one* lie on the outer circle as often with 1 % of the weight as with 10 %. A quantile of 95 % of the data's energies can exclude a branch with 1 % of the data, and does. So the premise of this experiment, that a rare branch is
   geometrically valid, holds, but one energy with a better rule of acceptance serves it. Without any threshold *one* answers every empty fibre; the best threshold, which needs the answers, does both (recall 0.984, no empty fibre answered).
2. **The residual depends on the seed.** On the closed curves its F1 is at least 0.95 in 17 of 32 runs, and falls as low as 0.35 in the others, through zeros that are not on the relation and, on the circles, lost branches. This is the weak point that V130 names: nothing in the fit keeps $\lvert\rho\rvert$ away from 0 off the relation. Why some seeds end
   there was not examined.
3. **A zero set cannot end.** Where a smooth $\rho$ crosses zero with $\nabla\rho\ne0$ its zero set goes on, so the two curves of the pitchfork are prolonged: 70 % of its empty fibres get an answer, in every seed about the same. Here the energy along the relation has to carry the boundary of the support: with the 95 % rule on the energy of split this falls to 11 %.
4. **The outer circle is not quite immune to its weight** under the geometry loss: its recall falls by 0.119 ± 0.109 from 90/10 to 99/1. In the plan the loss was argued not to depend on the weights at its minimum; with finite training it does.

### Mass

TV of the branch shares by quadrature; nats below the law on held-out data in brackets:

| law | one | split | split-0 | joint |
|---|---|---|---|---|
| D-curve | 0.015 ± 0.003 (0.01) | 0.019 ± 0.012 (0.09) | 0.015 ± 0.005 (0.06) | 0.031 ± 0.017 (0.11) |
| circles 90/10 | 0.034 ± 0.008 (0.03) | 0.196 ± 0.226 (2.12) | 0.192 ± 0.228 (2.29) | 0.020 ± 0.016 (0.04) |
| circles 99/1 | 0.035 ± 0.020 (0.02) | 0.072 ± 0.047 (0.36) | 0.062 ± 0.032 (0.27) | 0.032 ± 0.012 (0.07) |
| lemniscate | 0.039 ± 0.009 (0.07) | 0.037 ± 0.038 (0.35) | 0.030 ± 0.029 (0.26) | 0.043 ± 0.030 (0.39) |
| pitchfork | 0.056 ± 0.022 (0.10) | 0.092 ± 0.031 (0.52) | 0.070 ± 0.024 (0.43) | 0.155 ± 0.044 (0.47) |

1. **Errors of the geometry become errors of the mass.** With $\rho$ and $\lambda$ frozen, $U$ cannot put mass where $\rho$ misses a branch. The large TVs on the circles 90/10 (0.754, 0.458, 0.172) are in the three seeds with the lowest F1 there.
2. **Where the geometry is right the shares are as good as those of one energy.** In the 17 runs with an F1 of split of at least 0.95 the difference in TV to *one* lies between −0.040 and +0.011. This selection was made after the run, so it is a hint and not a result.
3. **The volume correction itself is right, and not needed here.** With the exact residual of the D-curve the corrected energy has the shares of the law to 0.0003, and to 0.0010 with a factor $e^{\tanh y}$ on the residual; without the correction they are off by 0.17 and 0.42. With a learned $\rho$ it brings nothing, probably because the geometry loss
   already asks for $\lvert\nabla\rho\rvert\approx1$ on the relation, so that $\log J$ is nearly constant there. So the expectation of V130 (training is easier with $\log J$ in the energy) was tested only for a residual with this scale. Split-0 also gets half as many steps again for $U$ (3066 against 2056), as it needs no derivative.
4. **Joint training gives good shares on the circles but poor zeros**: with both parts free, $U$ can do the work of the residual. That this is the reason was not checked.

### Costs

| arm | multiply-adds | steps | seconds per run, four at once |
|---|---|---|---|
| one | $2.500\cdot10^{11}$ | 3903 | 25 |
| split | $2.502\cdot10^{11}$ | 5157 for $\rho$, 2056 for $U$ | 23 |
| split-0 | $2.501\cdot10^{11}$ | 5157, 3066 | 25 |
| joint | $2.500\cdot10^{11}$ | 2063 | 23 |

## 3. What this does not say

- **λ ≥ 1 during training, not certainly after it.** The arm *joint* clamps $\log\lambda$ at 0 before each gradient, not after the last step, so the returned $\lambda$ can be just below 1. Whether it happened is not stored.
- **The gradient check of the stored run** compared the first and the last entry of each parameter array with central differences: 12 comparisons of 11 different entries, since the last array has one. The script compares all entries since 2027-01-02; the benchmark was not run again.
- **One geometry loss, one budget, two step sizes.** Another loss for $\rho$, one with negative points off the relation or several starts with a choice among them, might remove the bad seeds; the criteria say nothing about that. The budget is about half of what the same NCE used in F12, and whether the gap closes with more was not measured.
- **The plane, codimension 1.** One scalar residual and one constant noise width. A precision that varies along the relation, several equations, and more dimensions were not tried. In the plane a mixture of 8 Gaussians is already near some of these laws.
- **Fresh data at every step**, so about $3900\times256$ samples for *one*: with 1 % weight that is still ten thousand points on the outer circle. With few data the rare ring is a harder case.
- **Eight seeds and two groups of outcomes**: the intervals by Student's t are rough for the residual arms.
- Composition with other factors, where a separate geometry might be useful, was not tested.

Related: [[Geometry and Mass of a Relation]], [[clean_energy]], [[calibration]], [[RQ-009 Calibrated Samples from an Energy in Every Polarity]], [[LP-127 Production readiness and compositional learning]]
