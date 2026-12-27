#definition #theorem #design

> Is an implicit diffusion learner a [parameterized statistical game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)?
> **Yes, once a polarity is chosen**: the composite of a *prior game*, whose energy is the
> smoothed negative log-density, and a *likelihood game*, whose energy is the clamp. Its
> inversion is the proximal inference of [[Implicit Diffusion Learners]] §4. Two things are
> missing: a real entropy for the inversion (the posterior is a Dirac) and, for a learned
> non-conservative network, a scalar loss. The two ways of training it — the game's
> block-diagonal gradient and the Lagrangian of the original sketch — are different semantics,
> and both are now implemented.

> Sources: St Clere Smithe & Perin, *AutoBayes*, [arXiv:2503.18608](https://arxiv.org/abs/2503.18608), Definitions 1, 20, 22, 27–29, Theorem 23, Remarks 24, 30; Mardani et al. [arXiv:2305.04391](https://arxiv.org/abs/2305.04391) §3 (the KL decomposition behind RED-Diff); Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020 (the denoising loss as a likelihood bound); code: `implicit.jl`, `factor.jl`, `statistical_game.jl`
>
> Bibliography: [[Bibliography#^stclere2025autobayes|St Clere Smithe & Perin 2025]] · [[Bibliography#^mardani2024reddiff|Mardani et al. 2024]] · [[Bibliography#^ho2020ddpm|Ho et al. 2020]]
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Para Construction](https://mathstruct.org/CategoryTheory-ML-Wiki/Para-Construction) · [Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor)

## 1. The polarity chooses the game

A diffusion model is one joint density over $Z$; it has no direction. A statistical game
$c : X \multimap Y$ does. The polarity supplies it, with the dictionary of [[Channels and Polarity]]:

| AutoBayes | here |
|---|---|
| $X$ (unobserved, solved for) | output coordinates, $\rho = 0$ |
| $Y$ (observed, clamped) | input coordinates, $\rho = \infty$ or large |
| $\llbracket c\rrbracket$ (latent) | latent coordinates |

Different polarities give different games from the same network: a $3^n - 2^n$-element family,
one for each way to read the relation ([[The Diffusion Factor]] §2).

## 2. The elements, one by one

Following RED-Diff's derivation, minimising $\mathrm{KL}(q \,\Vert\, p(x, u \mid y))$ splits into three parts:

$$
\underbrace{\mathbb E_q\bigl[-\log p(y \mid x, u)\bigr]}_{\text{likelihood energy}}
\;+\;
\underbrace{\mathbb E_q\bigl[-\log p_\theta(x, u)\bigr]}_{\text{prior energy}}
\;-\;
\underbrace{H(q)}_{\text{entropy}}
\;+\; \log p(y).
$$

Every element of Definition 20 then has a home:

| Definition 20 / 27 | the implicit diffusion factor | status |
|---|---|---|
| generative model, prior $\pi$ on $X$ and kernel $c : X \rightsquigarrow \llbracket c\rrbracket \times Y$ | the diffusion joint $p_\theta(z)$, read as prior on $(X, \llbracket c\rrbracket)$ times conditional of $Y$ | **present**, implicitly: only its (smoothed) score is available |
| inversion $c'_\pi : Y \rightsquigarrow X \times \llbracket c\rrbracket$ | proximal inference, `implicit_infer` | **present**; a Dirac at $z^\star$ |
| energy $l^c$ (pointwise) | the clamp, $\tfrac12\lVert P(z - z_0)\rVert^2 = -\log$ of a Gaussian observation of precision $\rho^2$ | **present** |
| the prior as its own game (Remark 24) | energy $\Phi_\theta(z)$, the smoothed $-\log p_\theta$ of [[Implicit Diffusion Learners]] §3, entropy 0 | **present** for an exact score; for a learned network only $\nabla\Phi$ exists (the residual) |
| entropy $H^c$ | $H(q)$ of the inversion | **missing**: $-\infty$ for a Dirac; needs $q = \mathcal N(\mu, \Sigma)$. With entropy 0 instead and a convex $\Phi$, the Dirac at the answer is the only optimal inversion (proved in Lean, [[Formal Verification in Lean]]) |
| loss $F^c$ | $\mathcal E(z^\star) = \tfrac12\lVert P(z^\star - z_0)\rVert^2 + \Phi_\theta(z^\star)$, up to the entropy constant | **present** for an exact score and for an energy-parametrised network (`implicit_energy`, [[energy_network]]); a denoising-loss estimate otherwise |
| parameters $\Theta$ (Definition 27, $\mathbf{Para}$) | network weights; **also** the precisions $\rho$ and λ | **present**; $\rho$ is differentiable by the adjoint |

> [!important] A correction to [[RED-Diff as a Statistical Game]] §2
> That note files the score-matching term as the game's *entropy* and then warns that it "is not
> an entropy". The decomposition above puts it where it belongs: it is the **energy of the prior
> game** (Remark 24, "priors are games too"), a cross-entropy $\mathbb E_q[-\log p_\theta]$ if $\Phi_\theta$ is the exact smoothed
> $-\log p_\theta$. The score-matching loss itself is an upper bound for it under the ELBO weighting, up to a term without the parameters (§4), and a surrogate otherwise. The
> entropy slot holds $H(q)$, the inversion's own entropy. The composite of prior game and
> likelihood game then has loss $F = \mathbb E_q[l + \Phi_\theta] - H(q)$, the variational free energy
> with the smoothed prior, by Theorem 23. The remaining defect is not a mislabelled term but a
> degenerate $q$.

## 3. Composition

Two implicit diffusion factors sharing a coordinate compose like any games: energies add,
entropies chain (Definition 22), and with vector energies the sum becomes a direct sum
([[Scalar and Multivariate Energy]]). The multivariate version is the natural one here, because
the residual is defined for every network while the scalar loss is not (§2, prior-game row).
The composite energy of a factor graph is the stack of its factors' energies, but inference on the
graph is **not** a root of the stacked residuals: these residuals are gradients, and at a shared
coordinate they *add*. (The learner itself shows it: with $\nabla\Phi(z) = z$ and the clamp's $z - 1$, the
answer is $z = \tfrac12$, the root of the sum, while the stack has none.) A root of the stack is a
configuration that satisfies every factor exactly; when there is one it is also a root of the sum.

What composition does *not* fix is the message problem of [[The Diffusion Factor]] §4: a factor
whose prior cannot be divided out sends posteriors, not likelihoods.

## 4. Two ways to train it, and what each means

### (A) The game's gradient: block-diagonal, generative

Lenticulum differentiates the loss with the inversion **held fixed**, which is stricter than AutoBayes' Definition 29
([[RQ-003 When Local Gradients Are Exact]]): the
`DiagonalCoupling` of [[Factors are Parameterized Statistical Games]]:

$$
\nabla_\theta F \;=\; \mathbb E_{q}\bigl[\nabla_\theta \Phi_\theta(z)\bigr]\Big|_{q = \delta_{z^\star}} .
$$

Since $\Phi_\theta$ is, up to $\theta$-independent constants, a weighted denoising loss (an
upper bound on $-\log p_\theta$ under the ELBO weighting), this is **denoising-score-matching
training on the completed configuration** $z^\star$. Alternating with inference is EM with a
diffusion prior: E-step, infer the missing coordinates; M-step, train the denoiser on the
completed data. It learns the *whole* relation, because it fits a density.

### (B) The Lagrangian of the original sketch: exact through the inversion, discriminative

Differentiating a downstream loss $\ell(z^\star(\theta))$ *through* inference keeps the term
that the frozen gradient of (A) drops: the dependence of the inversion on $\theta$. The
adjoint of [[Backpropagation through Implicit Inference]] computes it exactly. This is
supervised implicit learning, the way a DEQ is trained.

| | (A) game gradient | (B) bilevel / adjoint |
|---|---|---|
| differentiates through inference | no (stop-gradient) | yes (implicit function theorem) |
| objective | free energy, i.e. density fit | a task loss on the output |
| needs | parameter gradient of the denoising loss | one adjoint solve, plus one parameter-VJP per node |
| learns | every branch of the relation | the branches inference visits (§7 of the backpropagation note: the old upper arc of the circle survived) |
| coupling in [[Factors are Parameterized Statistical Games]] | `DiagonalCoupling` | `ExactCoupling` on the inversion |

The coupling row is a mathematical comparison, not a selectable graph feature:
`ExactCoupling` is refused by `connect!`, `Edge` and `ComposedFactor` (LP-011 option 2).
The factor-specific adjoint is distinct from the planned per-edge gradient machinery of
[[L-SPEC-002 Stop Gradient]].

They are complementary. (A) shapes the density; (B) shapes the answer the inference procedure
actually returns, including its smoothing bias, which (A) ignores. A practical scheme is (A)
to pretrain the relation and (B) to fine-tune for a task.

## 5. The deterministic relaxation as a game

With the noise-free single-level relaxation ([[Deterministic Relaxation]] §3) the prior energy
is $-\log p_t$ at one level and the inversion is the denoiser's fixed point. That is the same game
as a DEQ factor with an energy, except that the energy has a density reading. The equilibrium
family's factors "contribute no entropy" ([[DEQ as a Relation]] §5); this one contributes a
prior energy, and would contribute an entropy if its inversion were Gaussian.

## 6. What is left to do

1. **A Gaussian inversion.** Keep $\sigma > 0$ in RED-Diff's variational family, iterate on
   $(\mu, \Sigma)$, and $H(q)$ becomes finite. The Laplace approximation $\Sigma = J_{FF}^{-1}$ at
   $z^\star$ is already computed by the adjoint, so a first version costs nothing extra. In theory this is
   settled for one noise-free node and soft inputs: with a Gaussian inversion the loss is a variational
   free energy, $\mathrm{KL}(q \,\Vert\, \text{posterior}) - \log(\text{evidence})$, for the data law smoothed at
   $\sigma/\alpha$ (proved in Lean, [[Formal Verification in Lean]]). With several nodes the same holds for the prior $e^{-\Phi}/Z$, if the node weights are nonnegative and add up to at
   least 1, as with `density_lambda`, and $\sum_k c_k\varepsilon_k = 0$ (for other nodes see below). (With a negative weight $e^{-\Phi}$ need not be integrable: for data at 0, weights $2, -1$ and scales $2, 1$ it is
   proportional to $e^{z^2/4}$.) As for one node, the inversion needs a density, second moments and a finite entropy. $Z$ does not depend on the query, so the minimiser is not affected. The iteration on $(\mu, \Sigma)$ is not
   implemented. Three additions, all proved in Lean ([[Formal Verification in Lean]]):
   - *Hard inputs.* Take the game on the free coordinates $x$ alone, with the clamped part $y$ as its output and the joint density $p(x, y)$ in the energy.
     The loss is then $\mathrm{KL}(q \,\Vert\, p(\cdot \mid y)) - \log p(y)$. In terms of the learner it is the mean query energy of the completed
     configuration minus $H(q)$, up to constants, which is what the clamp in the code amounts to. The conditions on $q$ are the same as above, and one coordinate
     at least is free.
   - *A stationary Gaussian is not the Laplace approximation, in general.* For data in a ball, $\mathcal N(\mu, \Sigma)$ is a stationary point of the loss if and only if
     $$
     \mathbb E_q[\nabla_F \mathcal E] = 0 \quad\text{and}\quad \Sigma^{-1} = \mathbb E_q[J_{FF}] .
     $$
     `laplace_belief` has $\nabla_F\mathcal E(z^\star) = 0$ and $\Sigma^{-1} = J_{FF}(z^\star)$ instead. The two agree if $J_{FF}$ is constant. If $J_{FF}$ has
     the Lipschitz constant $M$, the precisions differ by at most $M(\lVert\mu - z^\star\rVert + \lVert A\rVert\sqrt{n})$, with $\Sigma = AA^\top$ and $n$ the number of free coordinates. Where the curvature in a
     direction $v$ is strictly larger at $z^\star$ than elsewhere, the Laplace precision $v^\top\Sigma^{-1}v$ is too large; the marginal variances can still compare the other way. So the
     iteration on $(\mu, \Sigma)$ would average the gradient and $J_{FF}$ over samples of $q$, and could start from the first version above. That it converges is not
     proved, nor that a stationary Gaussian is the best one: for data at $\pm4$ and scale 1 there is one at $\mu = 0$ with a larger loss than $\mathcal N(4, 1)$.
   - *Nodes with $v = \sum_k c_k\varepsilon_k \ne 0$.* The linear term is a change of the data law: with $W \ne 0$ the sum of the node weights, $\Phi$ is, up to a
     constant, the potential for the data law tilted by $e^{\langle v, y\rangle / W}$, with node $k$ shifted by a further $-(\sigma_k/\alpha_k)^2 v / W$.
     If the weights are nonnegative and add up to at least 1, all of the above then holds for the tilted law. It needs $e^{\langle v, y\rangle / W}$ to be integrable under the data law, as it is for bounded data;
     for one node of weight 1, $e^{-\Phi}$ is not integrable otherwise.
2. ~~**A scalar loss for learned networks**~~ — done for energy-parametrised networks:
   with $\varepsilon_\theta = \sigma_t\nabla_x E_\theta$ the field is the gradient of
   `implicit_energy`, exactly ([[energy_network]]). A network that outputs $\varepsilon$ directly still
   has only the denoising-loss estimate.
3. ~~**AD for `epsilon_vjp_params`** on a Lux network~~ — done, through any AD backend ([[backends]]).
4. ~~**The factor interface**~~ — done: `DiffusionFactor(…; prox = ImplicitProx(nodes))` inverts
   with the deterministic solver; `implicit_solution` reports, `implicit_factor_pullback`
   differentiates ([[implicit_factor]]).

Related: [[Implicit Diffusion Learners]], [[Inference Signatures]],
[[Backpropagation through Implicit Inference]], [[Deterministic Relaxation]],
[[RED-Diff as a Statistical Game]], [[Factors are Parameterized Statistical Games]],
[[Scalar and Multivariate Energy]]
