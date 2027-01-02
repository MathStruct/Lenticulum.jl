#open-problem

> **Status: open (2026-12-21).** Area: energy-based models, geometric measure theory, Monte Carlo, probabilistic graphical models · Prerequisites: [[Three Senses of Implicit]], [[Why Learned Relations Do Not Collapse]], [[Training Energy-Based Models]] · Related: [[RQ-001 One Potential, Every Polarity]], [[RQ-008 Overlays, Mixtures and Tropical Limits]], [[Open Problems in Implicit Diffusion Learning]] (T1, T2, T4, T9, T10), [[Switching Constraint Factors]], [[LP-115 Findings of the review of PR 46]], [[Backlog F Families]] (F2, F3, F8, F9, F11–F15), [[Backlog L Learning]] (L13–L16, L18, L23).

> Sources: original to this vault (synthesised from the review of GitHub PR #46, [[LP-115 Findings of the review of PR 46]], with independent analyses by Astra 6.3 and Claude Opus 5.5); Mohamed & Lakshminarayanan, *Learning in Implicit Generative Models* ([arXiv:1610.03483](https://arxiv.org/abs/1610.03483)); LeCun et al., *A Tutorial on Energy-Based Learning*, 2006; Salimans & Ho, *Should EBMs model the energy or the score?*, ICLR 2021 EBM workshop; Du et al., *Reduce, Reuse, Recycle*, ICML 2023; Gutmann & Hyvärinen, *Noise-Contrastive Estimation*, AISTATS 2010; Song, Garg, Shi & Ermon, *Sliced Score Matching*, UAI 2019; Rhodes, Xu & Gutmann, *Telescoping Density-Ratio Estimation*, 2020; Schröder et al., *Energy Discrepancies*, NeurIPS 2023 ([arXiv:2307.06431](https://arxiv.org/abs/2307.06431)); Balcerak et al., *Energy Matching*, NeurIPS 2025 ([arXiv:2504.10612](https://arxiv.org/abs/2504.10612)); Wang & Du, *Equilibrium Matching*, 2025 ([arXiv:2510.02300](https://arxiv.org/abs/2510.02300)); Zhang, Naitzat & Lim, *Tropical Geometry of Deep Neural Networks*, ICML 2018. Repository evidence: `lib/VariationalDiffusion.jl/src/sampler.md`, `lib/VariationalDiffusion.jl/src/energy_network.md`, `lib/VariationalDiffusion.jl/examples/calibration.md`, `lib/Lenticulum.jl/src/switching.md`, `lib/Lenticulum.jl/examples/regime_lines.md`.
>
> Bibliography: [[Bibliography#^mohamed2016implicit|Mohamed & Lakshminarayanan 2016]] · [[Bibliography#^lecun2006tutorial|LeCun et al. 2006]] · [[Bibliography#^salimans2021ebm|Salimans & Ho 2021]] · [[Bibliography#^du2023reduce|Du et al. 2023]] · [[Bibliography#^gutmann2010nce|Gutmann & Hyvärinen 2010]] · [[Bibliography#^song2019sliced|Song et al. 2019]] · [[Bibliography#^rhodes2020telescoping|Rhodes et al. 2020]] · [[Bibliography#^schroeder2023discrepancy|Schröder et al. 2023]] · [[Bibliography#^balcerak2025matching|Balcerak et al. 2025]] · [[Bibliography#^wang2025equilibrium|Wang & Du 2025]] · [[Bibliography#^zhang2018tropical|Zhang et al. 2018]]
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## Question

Let a learned scalar energy $E_\theta$ define a proper joint probability distribution over the channels of a relation (possibly with latent continuous or discrete variables), where data lie near a submanifold or multi-valued relation $M \subset \mathbb R^n$ of codimension $k$. Under what conditions can a single model simultaneously:

1. **expose an explicit scalar energy** $E_\theta$ (with derivatives $\nabla E_\theta$, $\nabla^2 E_\theta$, and additive composition $E = \sum_c E_c$ across factors),
2. **act as an implicit relation in sense (3)** of [[Three Senses of Implicit]] (one joint law answering every admissible choice of clamped, free, and marginalised channels $(C, F, U)$, including multi-valued branches), and
3. **be generative** (producing calibrated unconditional samples and conditional samples across every admissible polarity—including the relative probabilities of separated branches—while training without collapse and ideally without equilibrium MCMC inside the training loop)?

In particular: when does **sampling by drawing residual noise and solving an implicit equation** reproduce the Boltzmann law $e^{-E_\theta}$ across polarities, when can a single clean ($t = 0$) learned energy outperform multi-level diffusion energies on calibration and factor composition, and which of the candidate families earn library abstractions after prior experiments?

[[RQ-001 One Potential, Every Polarity]] asks when one potential gives isolated, regular *modes* in every query direction; this question asks when one energy gives calibrated *distributions and branch probabilities* in every query direction and under composition.

## Setting

**State space and joint energy.** Let $X = (X_1, \dots, X_n)$ take values in a product space with a specified product base measure $\mu$ (Lebesgue on continuous channels, counting measure on discrete channels), optionally augmented by latent variables $(Z, K)$ with base measure $\mu_L$. A proper joint energy $E_\theta$ defines

$$
P_\theta(dx, dz, dk) = Z_\theta^{-1} \exp\bigl(-E_\theta(x, z, k)\bigr)\, \mu(dx)\,\mu_L(dz, dk),
\qquad
0 < Z_\theta < \infty .
$$

When latents are present, the visible energy is $E_{\mathrm{vis}}(x) = -\log \int \exp(-E_\theta(x, z, k))\, \mu_L(dz, dk)$, which generally differs from $\min_{z,k} E_\theta(x, z, k)$.

**Polarity and conditional slice.** A query partitions the visible coordinates into clamped channels $C$, free channels $F$, and unreported (marginalised) channels $U$, with $x = (x_C, x_F, x_U)$. For a clamp $x_C = c$ with finite positive slice normaliser

$$
Z_\theta(c) = \int \exp\bigl(-E_\theta(c, x_F, x_U, z, k)\bigr)\, d\mu_F\, d\mu_U\, d\mu_L,
$$

the target conditional law is

$$
\pi_\theta^F(x_F \mid x_C = c) = \frac{1}{Z_\theta(c)} \int \exp\bigl(-E_\theta(c, x_F, x_U, z, k)\bigr)\, d\mu_U\, d\mu_L .
$$

**Data law and branches.** Let the data-generating distribution $\mu^\star$ concentrate near a relation $M \subset \mathbb R^n$ of codimension $k$ with positive density $q$ on $M$ and isotropic smoothing width $s > 0$ (or a specified finite mixture). For a regular clamp $x_C = c$, partition the free space into measurable branch regions $\{B_j(c)\}$ around the distinct branches of $M \cap \{x_C = c\}$. The exact **branch share** is $\pi_j^\star(c) = \mu^\star(B_j(c) \mid x_C = c)$.

**Two separate errors.** Evaluating a generative implicit relation must always separate:
1. *Model error:* the discrepancy between the learned Boltzmann conditional $\pi_\theta^F(\cdot \mid c)$ and the data conditional $\mu^\star(\cdot \mid c)$ (measurable in low dimension by independent numerical quadrature of $e^{-E_\theta}$).
2. *Sampler error:* the discrepancy between the empirical output of the inference algorithm and the model's own $\pi_\theta^F(\cdot \mid c)$.

Branch calibration on a slice is measured by total variation over branch indicators, $\mathrm{TV}_{\mathrm{branch}}(c) = \tfrac12 \sum_j \lvert \widehat\pi_j(c) - \pi_j^\star(c)\rvert$, paired with within-branch 1-D Wasserstein distance $W_1$ (or KS) and effective sample size per unit time of the branch indicators.

**Solve-and-sample procedure.** Given a residual $r_\theta : \mathbb R^{n+d} \to \mathbb R^m$, offsets $b_k$, prior $p(z)$, outcome weights $w_k$, and noise covariance $Q \succ 0$, compare two objects:
- the **Boltzmann law** $p_B(x, z, k) \propto p_0(x)\, p(z)\, w_k\, \mathcal N(r_\theta(x, z) - b_k;\ 0, Q)$ (with a proper reference $p_0$ if needed for integrability), and
- the **solve-sampler**, which draws $z \sim p(z)$, $k \sim w$, $v = b_k + \varepsilon$ with $\varepsilon \sim \mathcal N(0, Q)$, and solves $r_\theta(x, z) = v$ for $x$ (or for $x_F$ given $x_C = c$).

## What is known

Claims below are tagged by evidence level: **[proved]** (elementary proof given or standard theorem), **[derived]** (analytical derivation done for this vault on 2026-12-21, not yet checked numerically in code), **[measured]** (repository measurement with source), **[lit]** (literature result summarised in the vault or external papers, not independently verified here), and **[conjecture]** (expectation conditional on experiments).

### 1. Constructive positive baseline

- **Proper finite Gaussian mixtures satisfy all three requirements [proved].** For $p(x) = \sum_k \pi_k \mathcal N(x; \mu_k, \Sigma_k)$ with $\Sigma_k \succ 0$, the visible energy $E(x) = -\log \sum_k \pi_k \mathcal N(x; \mu_k, \Sigma_k)$ is explicit and normalised, every coordinate conditional is a closed-form Gaussian mixture with exact branch weights $p(k \mid x_C) \propto \pi_k \mathcal N(x_C; \mu_{C,k}, \Sigma_{CC,k})$, and sampling is exact. In Lenticulum, `RegimeFactor` (and `SwitchingConstraintFactor` for shared precision) supplies this tractable subclass inside cluster nodes; its cost is expressivity (approximating a smooth curved $d_M$-manifold to accuracy $\varepsilon$ scales combinatorially in $d_M$, **[conjecture]**).

### 2. Structural obstructions

#### O1. Boltzmann law against solve-and-sample (change of variables and coarea)

Write $\phi_Q(e) = \mathcal N(e; 0, Q)$, $J_i(v, z) = \lvert\det D_x r_\theta(x_i(v, z), z)\rvert$ at each regular root $x_i$ of $r_\theta(x, z) = v$, and $S(v, z) = \sum_{i=1}^{R(v, z)} J_i(v, z)^{-1}$.

1. **Square injective case ($m = n$, $R = 1$) [proved]:** By change of variables, solving $r_\theta(x, z) = v$ yields $p_S(x \mid z, k) = \phi_Q(r_\theta(x, z) - b_k)\,\lvert\det D_x r_\theta(x, z)\rvert$ with marginal $p_S(z, k) = w_k p(z)$. The Boltzmann law has $p_B(x \mid z, k) = \phi_Q(r_\theta(x, z) - b_k) / Z_k(z)$ and $p_B(z, k) \propto w_k p(z) Z_k(z)$, where $Z_k(z) = \int \phi_Q(r_\theta(x, z) - b_k)\, dx$. They disagree both in the Jacobian factor inside $(z, k)$ and in the latent tilt $Z_k(z)$ across $(z, k)$; they agree everywhere iff $\lvert\det D_x r_\theta\rvert$ is constant in $(x, z)$ (affine $r_\theta$ in $x$).
2. **Multi-root case ($m = n$, $R(v, z)$ roots) [derived]:** Selecting root $i$ with probability $\alpha_i(v, z, k)$ yields $p_S(x \mid z, k) = \phi_Q(r_\theta - b_k)\,\alpha_i\, \lvert\det D_x r_\theta\rvert$. Under $p_B$, the residual-space marginal is $p_B(v \mid z, k) \propto \phi_Q(v - b_k)\, S(v, z)$ and the conditional branch share given $v$ is $J_i^{-1} / S(v, z)$. Consequently, drawing $v \sim \phi_Q(\cdot - b_k)$ and picking root $i$ with probability $J_i^{-1} / S(v, z)$ is *still* biased unless the residual draw itself is reweighted by $S(v, z)$.
3. **Exact importance correction [derived]:** For any polarity with $\lvert F\rvert = m$, drawing $(z, k) \sim p(z) w_k$, $v \sim \phi_Q(\cdot - b_k)$, finding **all** $R(v, z)$ regular roots of $r_\theta(c, x_F, z) = v$, picking $I \sim \mathrm{Uniform}\{1, \dots, R\}$ (weight $0$ if $R = 0$), and assigning self-normalised importance weight

$$
W = \frac{R(v, z)}{\lvert\det \partial_{x_F} r_\theta(c, x_I, z)\rvert}
$$

   cancels $\frac{1}{R}$ and simultaneously restores the branch weights $J_i^{-1}$, the residual density $S(v, z)$, and the latent tilt $Z_k(z)$:

$$
\mathbb E\bigl[h(x_I, z, k)\, W\bigr] = \sum_k w_k \int p(z) \int \phi_Q\bigl(r_\theta(c, x_F, z) - b_k\bigr)\, h(x_F, z, k)\, dx_F\, dz .
$$

   This recovers $p_B(x_F, z, k \mid x_C = c)$ exactly, provided every root is found (which re-enters [[Open Problems in Implicit Diffusion Learning]] T1). When $\lvert F\rvert < m$ the system is overdetermined; when $\lvert F\rvert > m$ (including unconditional sampling of a codimension-$m$ relation with $m < n$), the regular fibre $M_{v, z} = \{x_F : r_\theta(c, x_F, z) = v\}$ has positive dimension $\lvert F\rvert - m$, so "solve for $x_F$" is underdetermined without a measure along the fibre.
4. **Coarea gauge sensitivity ($m < n$) [proved / derived]:** By the coarea formula with $J_r = \sqrt{\det(D_x r_\theta\, D_x r_\theta^\top)}$ and a reference density $p_0(x)$,

$$
\int p_0(x)\, \phi_Q(r_\theta(x, z) - b_k)\, dx = \int \phi_Q(v - b_k) \left[\int_{M_{v, z}} \frac{p_0(x)}{J_r(x, z)}\, d\mathcal H^{n - m}(x)\right] dv .
$$

   Replacing $r_\theta$ by $\varphi(x)\, r_\theta$ for any smooth $\varphi > 0$ leaves the zero set unchanged, while in the limit $\sigma \to 0$ it multiplies the unnormalised tangential density and the unnormalised branch weights by $1/\varphi^m$ (this said $1/\varphi$, which is the case $m = 1$; corrected 2026-12-31, V130). The normalised shares change only if $\varphi$ differs between the branches. Knowing the relation as a set does not determine its probability distribution. The limits, the changes that keep them and the failures at singular points are in [[Geometry and Mass of a Relation]], partly in Lean.
5. **Polarity-dependent energy corollary [derived]:** Unweighted solve-sampling for a polarity $F$ with $\lvert F\rvert = m$ matches a Boltzmann density iff the energy is $E_F = E_B - \log\lvert\det \partial_{x_F} r_\theta\rvert$, which depends on the polarity (the first concrete use found for [[Backlog F Families]] `F8`). For a smooth plane curve $r(x, y) = 0$, both coordinate polarities are exact without weights iff $\lvert\partial_x r\rvert$ and $\lvert\partial_y r\rvert$ are constant along the curve, i.e. the curve consists of lines of slopes $\pm a$ (E1's crossing lines pass; a circle fails).

#### O2. Worked minimal counterexamples and branch-share oracles [derived; confirmed by quadrature in `bench/solve_sampler.jl`]

1. **1-D cubic:** $r(x) = x^3 - x$, $b = 0$, $Q = \sigma^2$. At the three roots $\{-1, 0, 1\}$, $\lvert r'(-1)\rvert = 2$, $\lvert r'(0)\rvert = 1$, $\lvert r'(1)\rvert = 2$. As $\sigma \to 0$, the Boltzmann branch masses converge to

$$
\bigl(\tfrac14,\ \tfrac12,\ \tfrac14\bigr),
$$

   whereas uniform root selection gives $(\tfrac13, \tfrac13, \tfrac13)$ and unguided descent follows unknown basin volumes.
2. **2-D warped circle:** $r_a(x, y) = e^{a \tanh y}(x^2 + y^2 - 1)$ with an isotropic Gaussian reference. The zero set is the unit circle for every $a$, yet on the slice $x = 0$ as $\sigma \to 0$,

$$
P(y > 0 \mid x = 0) \;\longrightarrow\; \frac{1}{1 + \exp(2a \tanh 1)} \;\approx\; 0.179 \quad (a = 1),
$$

   while clamping $y = 0$ gives $0.5$ by symmetry.
3. **2-D D-curve (polarity-asymmetric arc-length oracle):** Upper half $y = +\sqrt{1 - x^2}$ (unit semicircle), lower half $y = -k\sqrt{1 - x^2}$ (semi-ellipse, $C^1$ at $y = 0$ via $r = x^2 + y^2 / c(y)^2 - 1$), with uniform data density $q$ in arc length. For a transverse slice of a smooth curve, the small-noise conditional share of branch $j$ satisfies $\pi_j \propto q(x_j) / \lvert\det(N_j^\top E_F)\rvert$, giving lower-to-upper ratio $\sqrt{1 + (k^2 - 1)x^2}$ when clamping $x$. At $k = 2$, the exact lower branch share is $0.500$ at $x = 0$, **$0.631$** at $x = 0.8$, and **$0.658$** at $x = 0.95$; clamping $y$ gives $0.500$ everywhere. Uniform root picking misses $x = 0.8$ by $0.131$.
4. **F2's 90/10 concentric circles:** Inner radius $1$ (unconditional weight $0.9$, arc length $2\pi$) and outer radius $2$ (weight $0.1$, arc length $4\pi$), uniform in angle. Because the outer circle has twice the perimeter and a steeper slice crossing, its small-noise conditional slice share is $1/19 \approx \mathbf{0.0526}$ at $x = 0$ and $\approx \mathbf{0.026}$ at $x = 0.9$—not $0.10$.

#### O3. Mixing barriers at small width $s$ [derived]

A finite energy cannot put positive mass on a zero-measure submanifold, so a smoothing width $s > 0$ is required. That brings T2's curvature bias $O(s^2 \kappa)$ and creates energy barriers of order $O(s^{-2})$ between separated branches. On the unit circle at slice $x = 0.6$ and $s = 0.02$, the midpoint $y = 0$ sits at distance $0.4$ from the circle, giving a barrier of roughly $0.4^2 / (2 s^2) = 200$ nats. Local gradient MCMC (Langevin / MALA) cannot cross such barriers at fixed temperature; a single clean energy therefore still requires annealing (tempered SMC / parallel tempering) or global proposals.

#### O4. Composition happens at $t = 0$ or needs correction [proved / lit / measured]

Noise convolution does not commute with products: $K_t(p_1 p_2) \neq (K_t p_1)(K_t p_2)$ (Du et al. 2023; [[Open Problems in Implicit Diffusion Learning]] T9). For two standard Gaussians $p_1 = p_2 = \mathcal N(0, 1)$ with additive Gaussian smoothing of variance $t$, the smoothed product has variance $\tfrac12 + t$, whereas the product of smoothed densities has variance $\tfrac{1 + t}{2}$ (discrepancy $t / 2$, **[proved]**). Clean ($t = 0$) energies add exactly at the potential level, avoiding the $t > 0$ discrepancy, though composing two *joint* densities still double-counts shared marginals (T10) unless factors represent likelihood potentials or include separators (`ProductRelation`, Open Problems I8).

#### O5. Collapse without a direction, and conditional normalisers [proved / derived / lit]

Cheap normalisers that prevent collapse in [[Why Learned Relations Do Not Collapse]] (fixing an `output` coefficient or tracking a directed flow Jacobian) break direction symmetry. Acausal energy training therefore requires joint contrast: denoising score matching, energy discrepancy (Schröder et al. 2023), noise-contrastive estimation (Gutmann & Hyvärinen 2010), telescoping ratios (Rhodes et al. 2020), or clean score matching (Song et al. 2019). Clean score matching is blind to relative weights between disconnected or nearly disconnected modes **[lit]** (the score does not see per-component constants). Even with a well-trained joint energy, comparing off-domain vs on-domain clamps (T4, F3) or comparing models requires the slice normaliser $Z_\theta(x_C)$ (for which Laplace sums over discovered roots are an approximation).

#### O6. Amortised proposals require evaluable densities [derived]

Pairing a fast generator $q_\varphi(x_F \mid x_C)$ with an explicit energy $E_\theta(x_C, x_F)$ via importance sampling or independent Metropolis–Hastings uses weights $e^{-E_\theta(c, x_F)} / q_\varphi(x_F \mid c)$ and requires full support coverage. A bare sense-(1) generator (`AdversarialFactors.GeneratorFactor`) does not expose $q_\varphi$, so its samples cannot be exactly reweighted by $e^{-E_\theta}$ unless $q_\varphi$ is tractable (a flow or mixture with a defensive broad component) or estimated by a density ratio (`RatioFactor` against a known reference).

#### O7. State-dependent switching gates (from PR #46) [proved / derived]

Writing $f(x, k) = w_k(x)\,\mathcal N(Ax - b_k; 0, Q)$ conflates three distinct objects ([[LP-115 Findings of the review of PR 46]]):
- A **directed normalised gate** $g_k(x_{\mathrm{in}})$ with invertible $A_{\mathrm{out}}$ is a mixture of linear experts: its forward density is **tractable** (not sense (1)), while reverse messages lose closed form.
- An **undirected unnormalised gate** $w_k(x)$ over all channels is an EBM with no direct sampler, infinite standalone normaliser whenever $\ker(A) \neq \{0\}$, and LP-022 collapse mode (3) if learned without normalisation.
- An **unnormalised log-linear tilt** $w_k(x) = \exp(a_k^\top x)$ stays in the conditional-Gaussian family ([[Switching Constraint Factors#^lem-closure]]), and for $a_k = A^\top Q^{-1}\delta_k \in \operatorname{row}(A)$ satisfies the exact identity **[proved]**

$$
e^{\delta_k^\top Q^{-1} A x}\,\mathcal N(Ax - b_k;\ 0, Q) = e^{\delta_k^\top Q^{-1} b_k + \tfrac12 \delta_k^\top Q^{-1}\delta_k}\,\mathcal N(Ax - b_k - \delta_k;\ 0, Q),
$$

  which is already `SwitchingConstraintFactor` with shifted offsets and weights; tilts outside $\operatorname{row}(A)$ diverge along $\ker(A)$, and quadratic tilts give per-outcome precisions, which is `RegimeFactor`.

### 3. Measurements already in this repository [measured]

- **Exact-model branch sampling (`VariationalDiffusion`):** on the 128-component 3:1 unit-circle mixture at $x = 0.3$, `implicit_sample` (`resample = 3`) draws the upper branch with frequency $0.75$ (exact $0.75$), and `implicit_mixture` Laplace weights give $0.78$ (`lib/VariationalDiffusion.jl/src/sampler.md` §3). Soft evidence (finite positive $\rho$) needs `twisted = true` (`sampler.md` §6).
- **Composition with SMC:** on circle $\cap$ line, `ProductRelation` with SMC reweighting gives upper share $0.744 \pm 0.019$ against $0.751$ exact ($0.655$ for summed scores alone; [[Open Problems in Implicit Diffusion Learning]] I8).
- **Calibration baseline (F2):** `lib/VariationalDiffusion.jl/examples/calibration.md` tests ε-MLPs (which expose no energy) on circle, lemniscate (best recall $0.564$), and 90/10 rings (minority recall $0.000$); it measures root recall, not branch probabilities, and does not separate learned-density error from search/sampler error.
- **Branch shares (F2, 2026-12-25):** `lib/VariationalDiffusion.jl/examples/branch_shares.md`. Quadrature confirms the slice shares of O2 for the D-curve and the two circles. With the exact field, replacement of the clamp has wrong shares or leaves the branches where the slice is oblique; `smc` removes most of it, except that the shares of the two circles stay as they are ($0.024$). Roots with equal weights miss the shares of the two circles by $0.33$.
- **Learned energies (X2, 2026-12-25, not reviewed):** `lib/VariationalDiffusion.jl/examples/energy_shares.md`. An `EnergyNetwork` trained by denoising loses the outer circle of the 90/10 rings in its energy at low noise: weight $0.000$ instead of $0.100$ at $\sigma/\alpha=0.015$, about right at $0.34$ and above. Its field still samples the shares ($\mathrm{TV}$ $0.025$ with `resample = 3`), while `smc` follows the wrong energy ($0.100$; $0.023$ from the energy's own shares). On the D-curve the samples of the field ($0.047$) are no better than equal weights on the true branches ($0.047$), so only the rings show that the field carries the shares; `smc` has $0.102$ there. Gaussian mixtures with 32 components reach $0.018$ and $0.076$.
- **Losses for a clean energy (X3, first part, 2026-12-25, not reviewed):** `lib/VariationalDiffusion.jl/examples/clean_energy.md`, by quadrature. With one network and the same data, score matching at one low noise level gives the 10 % ring the weight $0.000$, energy discrepancy $0.12$ and $0.10$, NCE $0.08$ to $0.10$. NCE against a fitted mixture has a mean $\mathrm{TV}$ of $0.016$ on the D-curve and $0.012$ on the rings, and $\log Z$ within $0.02$ of $0$.
- **Solve-and-sample against the Boltzmann law (X1, 2026-12-25, not reviewed):** `bench/solve_sampler.jl`, no learning. The four relations of O2, 18 slices in both polarities, $\sigma$ from $0.02$ to $0.2$, 40000 draws each. The roots come from a grid of width $0.001$: roots much closer together than that, or where the residual only touches the value, can be missed. TV of the branch shares from quadrature at $\sigma=0.05$:

  | slice | exact shares (limit $\sigma\to0$) | solve, one root at random | solve with $W=R/\lvert\partial_{x_F}r\rvert$ | descent | roots, equal weights | roots, Laplace |
  |---|---|---|---|---|---|---|
  | cubic | $\frac14,\frac12,\frac14$ | 0.170 | 0.004 | 0.199 | 0.167 | 0.000 |
  | warped circle, $x=0$ | $0.821, 0.179$ | 0.321 | 0.000 | 0.224 | 0.321 | 0.000 |
  | D-curve, $x=0.8$ | $0.631, 0.369$ | 0.133 | 0.001 | 0.138 | 0.132 | 0.001 |
  | D-curve, $x=0.95$ | $0.658, 0.342$ | 0.158 | 0.004 | 0.156 | 0.160 | 0.002 |
  | rings 90/10, $x=0$ | $0.026$ each outside, $0.474$ each inside | 0.002 | 0.002 | 0.270 | 0.447 | 0.000 |
  | rings 90/10, $x=0.9$ | $0.013$ and $0.487$ | 0.032 | 0.001 | 0.411 | 0.476 | 0.003 |

  Over all 72 queries the weighted solve has a TV of at most $0.008$, and its distribution function differs by at most $0.017$. Laplace weights reach $0.022$. Without weights the TV is up to $0.32$, by descent up to $0.41$. Where the shares are equal by symmetry, as when $y$ is clamped on the D-curve, every method is right, so a test in one polarity can pass by accident. The weights cost draws where the slice nearly touches the curve: at $x=0.95$ the effective part falls to $0.08$, and up to $0.4$ of the draws have no root. The D-curve with its plain residual $x^2+y^2/c(y)^2-1$ has the shares $\frac23,\frac13$ on each of its slices in $x$: the same set, another law (O1, item 4).
- **Switching and regimes:** `RegimeFactor` fits E1's two crossing lines on a Mycelium graph to $2.0 \cdot 10^{-8}$ of closed-form EM (`lib/Lenticulum.jl/examples/regime_lines.md`); a shared noise scale is $53.5$ nats worse.
- **Energy network cost:** `EnergyNetwork` exposes a conservative per-level energy $E_\theta(x, t)$ at $\approx 3\times$ training time on the circle ($41\,\mathrm s$ vs $15\,\mathrm s$, `lib/VariationalDiffusion.jl/src/energy_network.md` §6), with query energy $U(z)$ a node-weighted sum rather than $-\log p_0(z)$ and no absolute level across noise times (`energy_network.md` §3).

### 4. Candidate families compared [derived / lit / conjecture]

Every claim about unbuilt candidates is a design expectation conditional on the experiments below, not a measured result.

| id | family | energy (A) | any polarity (B) | sampling (uncond. / cond.) | branch calibration | exact $E_1 + E_2$ | training | what it could add beyond C0 |
|---|---|---|---|---|---|---|---|---|
| **C0** | Baseline: multi-level `EnergyNetwork` + `ImplicitDiffusion` / `implicit_sample` | per level; no absolute level; $U$ is node-weighted | ✓ (hard clamps, blocks) | ✓ / hard clamps; soft evidence with `twisted = true` only | 0.75 vs 0.75 on exact mixture; learned: mean $\mathrm{TV}$ 0.025 on the rings, 0.047 on the D-curve (X2) **[measured]** | ✗ at $t > 0$; SMC repairs product mass **[measured]** | DSM (MCMC-free, $\approx 3\times$ cost) | reference baseline |
| **C1** | Time-independent energy (`L15`: Energy Matching, Equilibrium Matching) | Energy Matching: Boltzmann near data **[lit]**; Equilibrium Matching: landscape, not $-\log p$ **[conjecture]** | ✓ | Langevin / descent (Equilibrium Matching likely follows basin measure **[conjecture]**) | Energy Matching: asymptotic if mixing; Equilibrium Matching: likely biased **[conjecture]** | ✓ if clean Boltzmann | MCMC-free (EqM) / partly MCMC (EM) **[lit]** | one field, clean composition, cheaper queries |
| **C2** | Clean $t = 0$ EBM (`L13` ED, `L14` NCE, `L16` SSM) + tempered SMC/MALA | ✓; absolute with NCE | ✓ (incl. soft evidence) | ✓ / ✓ asymptotic | ED & NCE **[conjecture]**; clean SSM blind to separated mode weights **[lit]** | ✓ | MCMC-free loss; SMC only at query time | exact $t = 0$ composition, soft evidence, absolute level |
| **C3** | Corrected latent switching (`F14`, revised PR #46 F10): Boltzmann or volume-tracked | joint over $(x, z, k)$; visible energy needs integration over $z$ | ✓ as slices; solve-sampling needs $R/\lvert\det \partial_{x_F} r\rvert$ or polarity-specific sub-block | fast unconditional; conditional by weighted IS or joint MCMC | exact only with all-root weights or convergent MCMC | joint energies add; latents need marginalisation | Boltzmann collapses under free energy (needs `L13`); volume-tracked uses MLE + encoder | amortised unconditional speed, explicit branch labels |
| **C4** | Volume-tracked invertible maps / finite invertible charts / residual flows | ✓ absolute ($-\log p_U(T(x)) - \log\lvert\det DT\rvert$) | conditional via MCMC on joint energy | exact unconditional / MCMC conditional | single diffeomorphism struggles with disconnected/thin support **[lit]**; finite charts may help **[conjecture]** | ✓ | exact MLE, no collapse | exact `L14` normaliser, model comparison |
| **C5** | Tractable mixtures: `RegimeFactor` (MFA) and gated variants (`F13`) | ✓ closed form, absolute (for MFA / directed MoE) | ✓ exact for MFA; directed gates lose reverse closed form | exact / exact (MFA); directed forward exact, reverse quadrature/MCMC | exact for the model | exact inside clusters; ADF collapse across graph (E6 **[measured]**) | EM or conditional MLE | exact constructive oracle and small-dimension baseline |
| **C6** | Global / amortised proposal + clean energy correction (IS / independent MH / SMC + MALA) | ✓ (any C1, C2, C4 target) | ✓ if proposal covers polarity | ✓ / ✓ with ESS diagnostic | asymptotic if proposal has full support (e.g. defensive mixture) | target ✓; ESS measures mismatch | proposal (forward KL / DSM) + target energy (`C2`) | crosses O3 mixing barriers; links `AdversarialFactors` (`RatioFactor`) to relation energies |

Energy-Based Reasoners (`F9`) are intentionally omitted from the triad and kept only as a low-priority comparison baseline: their energy is not $-\log p$, $x$ conditions the network unidirectionally, and they rely on unrolled/loopy descent (`F9d`, `L21`, `L24`). Their multi-directional implicit counterpart is tracked in [[Backlog F Families]] (`F15`, benchmarked on `F15a`): a symmetric joint energy $E_\theta(x)$ (or compositional factor graph of local constraint energies) over discrete or continuous variables, trained without unrolled BPTT via the loop-free objectives above (`F12`, `L13`/`L14`, or discrete `L18`) and optionally refined with IFT (`implicit_pullback`) and `L23`.

## What would count as an answer

Either of two routes—or a negative obstruction result delimiting what cannot be achieved—counts as an answer.

### Route 1: Mathematical characterisation

For a specified class of residual maps $r_\theta(x, z)$, characterise precisely when solve-and-sample agrees with the residual Boltzmann law across a family of polarities, accounting for image coverage, fibre volume, root selection, and latent normalisation—and settle whether O1's polarity-dependent energy corollary (`F8`) is sharp beyond affine residuals.

### Route 2: Gated experimental programme (conditional stages X1–X5)

Each stage below is **conditional on the preceding stage's gate**; no new permanent factor family should be added to `lib/` until the relevant gate passes. Common protocol: separate model error from sampler error (by independent quadrature in 1-D/2-D), test **both** coordinate polarities, report $\mathrm{TV}_{\mathrm{branch}}$, within-branch $W_1$, branch-indicator ESS per second, and wall-clock cost across multiple seeds. Proposed thresholds below are preregistered design targets, not measured bounds.

1. **X1 — Coarea and solve-sampler oracle (`F11(a)`, no learning):** On the 1-D cubic, 2-D warped circle ($a = 1$), 2-D D-curve ($k = 2$), and 90/10 rings, compare (i) finite-noise slice quadrature, (ii) unweighted solve-from-noise, (iii) $R/\lvert\det \partial_{x_F} r\rvert$-reweighted solve, (iv) gradient descent from Gaussian starts (testing basin measure), and (v) Laplace weights.
   - *Gate:* confirms unweighted solve/descent fails ($\mathrm{TV}_{\mathrm{branch}} > 0.08$) and reweighted solve matches quadrature ($\mathrm{TV}_{\mathrm{branch}} < 0.02$). Adds the D-curve and branch-share metric to `F2`.
   - *Result (2026-12-25, not reviewed):* passed with one exception. The weighted solve stays below $0.02$ in all 72 queries. The unweighted solve exceeds $0.08$ on the cubic, the warped circle and the D-curve wherever the shares are not equal, except on the D-curve at $x=0$, where they are. On the rings it does not ($0.002$ and $0.032$ at $\sigma=0.05$), because the outcome $k$ already carries the weights and both crossings are nearly perpendicular. See §3 of "What is known".
2. **X2 — Learned baseline calibration (`F11(b)`, conditional on X1):** Train `EnergyNetwork` (`C0`) and closed-form `RegimeFactor` (MFA, $K \in \{8, 16, 32\}$) on `F2` + D-curve; score `implicit_sample` (plain, held clamp, RePaint) and `implicit_mixture` in both polarities, plus 2-D numerical normalisation of the learned energy to separate training failure from search/sampling failure.
   - *Gate:* decides whether the sampling leg of the triad already works in `C0`, whether the missing 10% ring is a training vs search/sampling defect, and sets the quantitative bar for X3.
   - *Result (2026-12-25, not reviewed):* the missing ring is a training defect of the energy, not of the search or the sampler. The sampling leg works in `C0` through the field, but not through its energy. The bar for X3: on the rings a mean $\mathrm{TV}$ of $0.025$ with samples; on the D-curve clearly below $0.047$, which equal weights reach too, so that matching the field there shows nothing; and own shares better than $0.095$ and $0.104$. Not run: the held clamp, and `RegimeFactor` itself (mixtures fitted by EM stand in for it).
3. **X3 — Clean $t = 0$ energy vs multi-level `EnergyNetwork` (`F12`, conditional on X2):** Prototype a clean energy $E_\theta(x)$ (with coercive quadratic reference) trained by `L13` (energy discrepancy), `L14` (NCE against a broad Gaussian), `L16` (sliced score matching, expected to miss 90/10 ring weights), and `L15` (if available), sampled by inverse-temperature SMC + MALA. Evaluate on: (a) 90/10 ring weights (target $0.08$–$0.12$ unconditional, median conditional $\mathrm{TV}_{\mathrm{branch}} < 0.03$), (b) D-curve both polarities, (c) off-domain separation via Laplace $-\log\hat Z(x_C)$ vs raw root energy (`F3`), and (d) **composition** (circle $\cap$ line, exact $0.751$) and **soft Gaussian evidence** (in `implicit_sample` only with `twisted = true`).
   - *Gate:* only promote a clean-energy factor or library `L13`/`L14` implementation if it matches or beats `C0` on calibration and improves composition/soft evidence within $\le 3\times$ cost per ESS.
   - *Result, first part (2026-12-25, not reviewed):* by quadrature NCE reaches the ring weight of (a), $0.08$ to $0.10$, and against a fitted mixture a mean conditional $\mathrm{TV}$ below $0.03$ on both laws. ED has the ring weights $0.123$ and $0.100$, but a mean conditional $\mathrm{TV}$ of $0.062$ on the rings. Score matching misses the ring, as expected (at one low noise level; the sliced estimator was not run).
   - *Result, second part (2026-12-25; run again 2026-12-26 after a review):* in two dimensions the gate is met on calibration, soft evidence and cost, but not on composition, so it stays open. With an energy trained by NCE against a fitted mixture, importance sampling from that mixture given the evidence has a median $\mathrm{TV}$ of $0.020$ and $0.009$ on clamps (D-curve, rings), against $0.022$ and $0.018$ for `C0`; $0.004$ and $0.013$ under soft evidence, against $0.022$ and $0.020$ for `C0` with `twisted = true`; but $0.028$ and $0.025$ on the product with a line, against $0.032$ and $0.019$ for `C0` without `smc`. One effective draw takes $2$ to $7$ evaluations of the network, against $544$ to $1402$. The products tested are the D-curve and the rings with the line $y=x$; the pair named in (d), with the exact share $0.751$, was not run with the clean energy. The density of $x$ separates off-domain clamps with AUROC $1.000$, by quadrature and by importance sampling. Tempered SMC works too, but is less accurate. See `clean_energy.md`, "Sampling".
   - *Result, third part (2026-12-25, not reviewed):* in more dimensions the gate is not passed. Near closed curves in up to 32 dimensions the energy with a mixture of 32 Gaussians nearly keeps it (mean $\mathrm{TV}$ $0.013$ to $0.036$, effective part above $10\,\%$). Near surfaces of dimension 5 and 9 the effective part is below $1\,\%$, the energy lies $16$ and $54$ nats below the law, and its shares are worse than those of the mixture alone; tempering from the mixture does not repair this. No library code. Open: noise that covers such surfaces (F54). See `clean_energy.md`, "More dimensions".
4. **X4 — Global proposals + energy correction (`F12`, runnable on exact targets in parallel with X3):** On separated exact multimodal targets (Gaussian mixture, warped circle, lemniscate slice), compare local MALA, annealed SMC, and alternating defensive global independent-MH + local MALA.
   - *Gate:* $\mathrm{TV}_{\mathrm{branch}} < 0.02$ and $\ge 3\times$ minority-indicator ESS/s over tuned local MALA; otherwise defer learned-proposal integration.
5. **X5 — Conditional extensions (independent / gated):**
   - *X5a — State-dependent switching gates (`F13`, revised PR #46 F9, independent of X2):* verify constant-gate limit and row-space tilt identity to $10^{-8}$, then test directed normalised gates vs undirected gated potentials on matched parallel lines with varying mixing, constant E1, and gated E1 against `RegimeFactor`. *Gate:* only consider a factor/option if held-out NLL improves by $\ge 0.05$ nats/obs on gated data with reverse $\mathrm{TV}_{\mathrm{branch}} < 0.03$.
   - *X5b — Corrected latent switching (`F14`, revised PR #46 F10, **conditional on X2–X3 leaving a concrete speed or latent-label gap**):* linear-Gaussian latent control (`RegimeFactor` oracle), then 1-D nonlinear latent $X_1 = Z + \varepsilon_1$, $X_2 = Z^2 + b_K + \varepsilon_2$, comparing Boltzmann (`L13`) and volume-tracked (MLE + encoder) variants against a visible clean EBM and naive solve-and-select as negative control. *Gate:* park unless $\mathrm{TV}_{\mathrm{branch}} < 0.03$ and a clear advantage over the visible energy is measured.

## Why it matters here

- **What "implicit learner" means in Lenticulum:** separates finding answers (`implicit_roots`, $T = 0$ min-sum) from calibrated conditional generation ($T = 1$ sum-product) across arbitrary polarities.
- **Architecture of `VariationalDiffusion`, `AdversarialFactors`, and `Mycelium`:** decides whether clean ($t = 0$) energy factors earning `LogPotentialBelief` messages, `L13`/`L14` losses, and soft-evidence samplers belong in `lib/`, or whether extending `EnergyNetwork` + SMC suffices.
- **Calibration remedies (`F3`) and polarity-dependent energies (`F8`):** clarifies how $-\log Z(x_C)$ governs off-domain detection and why unweighted solve-samplers land in `F8`.
- **Distillation (`RQ-008`):** distilling a learned relation into a factor graph requires accurate branch weights as well as branch counts.

## Leads

**Promising directions (all conditional on X1–X3):**
- **Clean energy + inverse-temperature SMC:** anneals $\beta \in [0, 1]$ instead of noise level $t$, keeping $t = 0$ factor composition exact while crossing O3 barriers.
- **Defensive global proposals + `RatioFactor`:** pairing a broad-support proposal (or `EnergyNetwork` samples whose density ratio against a known reference is estimated by `RatioFactor`) with MALA/SMC target correction (`C6`).
- **Piecewise-affine (tropical) residuals (`RQ-008`):** inside each linear region the Jacobian is constant, so solve-and-sample has constant per-cell weights and avoids smooth-gauge distortion locally.
- **Finite invertible charts:** a finite mixture of volume-tracked invertible charts retains tractable log-sum-exp visible energy and fast unconditional sampling without forcing a single diffeomorphism across disconnected branches.
- **PMI / separator energies:** $E_{\mathrm{joint}}(x, y) - E_x(x) - E_y(y)$ (or explicit separators as in `ProductRelation`, I8) to resolve T10 prior double-counting when composing learned clean energies.
- **Pólya–gamma augmentation for directed logistic gates:** conjugate Gibbs sampling for recurrent/gated switching linear models (Linderman et al., AISTATS 2017; metadata unchecked, not in `refs.bib`), if X5a motivates a gated switching factor.
- **External literature to check before implementing `C2`/`C3`/`C4` (metadata unchecked, not in `refs.bib`):** score-matching blindness to separated mode weights (Song & Ermon 2019; Wenliang & Kanagawa 2020), topological obstructions of single-chart normalising flows (Cornish et al. 2020), implicit normalising flows (Lu et al. 2021), and geometric coarea theory (Federer).

**Known not to work (or expected not to work without correction):**
- Unweighted solve-from-noise or uniform root selection on nonlinear residuals (O1, cubic counterexample **[derived]**).
- Training an unnormalised residual energy $E = \tfrac12\lVert r_\theta - b_k\rVert_{Q^{-1}}^2$ under the plain graph free energy (collapses to $r_\theta \equiv b_k$, [[LP-022 Constraint factors are normalised in their residual, not their channels]] **[proved / measured]**).
- Reusing unconditional prior draws $(z, k) \sim p(z) w_k$ for conditional generation without importance weights or latent inference (O1 **[proved]**).
- Importance-correcting a bare sample-only `GeneratorFactor` with $e^{-E}$ without its proposal density $q_\varphi$ (O6 **[proved]**).
- Fixed-temperature local MALA across separated branches at small width $s$ (O3, 200-nat barrier **[derived]**).
- Clean sliced score matching alone for relative weights of separated modes (O5 **[lit / conjecture]**).
- Equating an unconditional component weight (e.g. 10% outer ring) with its conditional slice share (O2 **[derived]**).
