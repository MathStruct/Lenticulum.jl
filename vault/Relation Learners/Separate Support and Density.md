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
