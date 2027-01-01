#model #derivation

> Assembling everything into [AutoBayes Definition 20](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) and
> [Definition 27](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#parameterized-statistical-games-and-their-gradients). Every abstract slot gets a concrete,
> proposed mathematical inhabitant. The implemented subset is the polynomial
> residual, Sampson scalarisation, complete-data fitting and single-branch Gaussian
> messages. Optional homotopy also returns branch mixtures. The full statistical game remains proposed.

> Sources: original design and analysis; code: `lib/AlgebraicFactors.jl/src/polynomial.jl`, `polyfit.jl`, `veronese.jl`, `homotopy.jl`, `lib/AlgebraicFactors.jl/test/polynomial.jl`, `lib/AlgebraicFactors.jl/test/game_exact.jl` (residual, fitting, local messages, degree-one exact game and homotopy branch mixtures).
> tests: `tools/check_parked.py` (selected mathematical examples only)
>
> Theory (CT-ML wiki): [Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## The quadruple

A parameterized statistical game is $(\Theta, c)$ with $c(\theta) = (c, c', l^c, H^c)$.
For an algebraic factor of degree $d$ on $N$ channels with $k$ generators:

| slot | AutoBayes | algebraic realisation |
|---|---|---|
| parameter space $\Theta$ | any space | $\mathrm{Gr}(k,m)$, $m=\binom{N+d}{d}$ — [[The Parameter is a Grassmannian]] |
| $\Theta' $ (update space) | tangent bundle (Rem. 30) | $T_\Theta\mathrm{Gr}$, via $\Pi_\Theta(G)= G-G\Theta^\top\Theta$ for $\Theta\Theta^\top=I_k$ |
| forward kernel $c$ | $X \rightsquigarrow \llbracket c\rrbracket\times Y$ | root-solve in the chosen polarity |
| latent space $\llbracket c\rrbracket$ | scratch | **the branch index** $\{1,\ldots,D\}$ — [[Branches and the Discriminant]] |
| inversion $c'_\pi$ | $\mathcal{P}X \to \{Y\rightsquigarrow X\times\llbracket c\rrbracket\}$ | root-solve in the *opposite* polarity, weighted by prior and branch measure |
| **vector** energy $\mathbf{l}^c$ | $\to K_c$ | $r_\Theta(x) = \Theta\,v_d(x) \in \mathbb{R}^k$ |
| pointwise energy space | ours | $\mathbb{R}^k$ — **the signed residual noise space** (`pointwise_energyspace`; distinct from the cone-ordered `GradedEnergySpace` of `energyspace`), [[Algebraic versus Geometric Distance]] |
| scalarisation $\sigma_c$ | ours | $\tfrac12 r^\top M r$; $M=I$ (algebraic) or $M=(J\Sigma J^\top)^{-1}$ (Sampson) |
| **vector** entropy $\mathbf{H}^c$ | $\mathcal{P}X\times Y\to K_c$ | $-\sum_j w_j\log w_j$ over branches, times a direction $u\in K_c$ |
| gradient coupling | Def. 29's laxness | `ExactCoupling` — the IFT gives the exact Jacobian |

The table is a design sketch, not a fully implemented nonlinear branch-game contract. `PolynomialFactor`
declares every single-target observed polarity and supplies a local pure
`PolynomialModel` lens with frozen-metric Gaussian/GN messages. For degree one with
`branches = :single`, `PolynomialFactor` implements exact graded `free_energy`, `entropy`,
`local_free_energy`, `factor_belief` and `belief_free_energy` (`test/game_exact.jl`), while
nonlinear (`degree > 1`) or multi-branch game free energy/entropy throws (LP-009).
Optional `HomotopyBranches()` returns branch mixtures and `branch_entropy_bounds` (`homotopy.jl`),
not a full branch-game free energy. `connect!`, `Edge` and `ComposedFactor` accept all four
built-in couplings (including `ExactCoupling`) and per-edge `detach` (`L-SPEC-002`), while
`PolynomialFactor` itself does not implement an IFT backward pass through root solves or
nonlinear `ExactCoupling` branch derivatives.
Its `invert` is the final site pooled with the prior once. The tests check the
linear oracle, circle, improper fibre and a three-channel graph, not this
proposed nonlinear branch game. Its packed pointwise convention is x=nothing, y=z,
wrt=:y, differentiating all coordinates; [[polynomial]] explains named channels.

## What a scalar energy retains

[[Residual Measures and Branch Weights]] proves that a positive quadratic scalarisation preserves the zero set and recovers the tangent space through its Hessian at a regular root. Retaining $r$ exposes constraint identities, first derivatives and noise coordinates directly. This is useful even if the public objective is scalar.

## The energy/entropy split is genuinely two things here

[Proposition 18](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) insists energy and entropy behave differently.
In this family the difference is visible:

$$
F^c(\pi, x_o) \;=\; \underbrace{\sum_{j=1}^{D} w_j \cdot \tfrac12\bigl\|r_\Theta(x_o, x_u^{(j)})\bigr\|_M^2}_{\text{energy: pointwise, per branch, } =\,0 \text{ at an exact root}}
\;-\; \underbrace{\Bigl(-\sum_j w_j\log w_j\Bigr)}_{\text{entropy: a functional of the branch belief}}
$$

For the displayed proposed objective the residual term vanishes at exact roots,
provided the metric is defined. This alone does not establish the correct free
energy of a branch model: priors, branch Jacobians and normalisation may add terms.
An overdetermined system can still have an exact root, so k>q alone does not
imply nonzero energy. No branch free-energy claim is tested or implemented here.

## Composition: local only

By [[Composition is Elimination]] unrestricted fusion can lose constraints. The composite game is
formed by the [Definition 22](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22) laws applied to the local
data:

$$
\mathbf{l}^{dc} = \bigl(r^c_\Theta,\ r^d_\Phi\bigr) \in \mathbb{R}^{k_c}\oplus\mathbb{R}^{k_d},
\qquad
\mathbf{H}^{dc}(\pi,z) = \Bigl(\mathop{\mathbb{E}}_{(y,b)\sim d'}\bigl[\mathbf{H}^c(\pi,y)\bigr],\ \mathbf{H}^d(c_*\pi,z)\Bigr)
$$

The energy direct sum here is concrete: the composite residual is the **stacked** residual
vector, graded by factor. That is exactly the $E_G = \bigoplus_f E_f$ of
[[Scalar and Multivariate Energy]], and in this family it is literally how you would write
the joint system down — which is a good sign the grading is the right abstraction rather than
an imposition.

A finite branch law admits exact summation when the locations and masses are known. Any continuous latent coordinates require their own integration rule.

## Proposed alternating learning

From [[Fitting is a Nullspace Problem]] §"missing channels":

- **Branch update** $=$ the inversion $c'_\pi$: root-find the unobserved channels; obtain the branch
  belief $\{(x_u^{(j)}, w_j)\}$.
- **Spectral refit** for the algebraic surrogate: with branches fixed, the energy is quadratic in $\Theta$, so
  the update is the bottom-$k$ eigenspace of $S = \sum_{i,j} w_{ij}\, v_i^{(j)}(v_i^{(j)})^\top$ —
  a *globally optimal algebraic-distance* parameter step.

This spectral step holds for fixed branch weights/completions and the algebraic
objective only. Root solving is not generally closed form, and a hard completion
is not an expectation under the posterior. The full Sampson fit differentiates
its varying covariance and uses an iterative non-convex solver ([[polyfit]]).
This proposed alternating procedure is not implemented or validated as EM.

## Proposed exact gradient coupling away from singularities

[Definition 29](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#parameterized-statistical-games-and-their-gradients) is lax in general because $\theta$ moves the
pushforward prior and the sampling distribution. Here:

- the "sampling distribution" is a **finite branch set**, and its dependence on $\theta$ is
  differentiable away from the discriminant, with derivative given by the IFT;
- so the terms Definition 29 drops are **computable**, and the coupling can be `ExactCoupling`
  rather than `DiagonalCoupling`.

This requires regular branches, smooth positive masses and differentiable normalisation. Include derivatives of the weights as well as root locations. At a critical value inspect the actual limit, since rank loss alone settles neither continuity nor differentiability. The dominant costs depend on basis size, target dimension, branch count and graph separators.

Related: [[Factors are Parameterized Statistical Games]], [[Scalar and Multivariate Energy]], [[Branches and the Discriminant]], [[Open Problems in Algebraic Implicit Learning]]
