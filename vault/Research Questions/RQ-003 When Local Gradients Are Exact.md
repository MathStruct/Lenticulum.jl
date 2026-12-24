#open-problem

> **Status: open (2026-10-24); the exact case is proved for finite discrete games and frozen inversions (2026-12-23), and fails for Definition 29 itself, for which the exact condition is known.** Area: variational inference, optimisation · Prerequisites: statistical games, the envelope theorem, Fisher's identity · Related: [[Factors are Parameterized Statistical Games]], [[L-SPEC-002 Stop Gradient]], the CT-ML wiki's [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) and [Automatic Differentiation of Expected Values](https://mathstruct.org/CategoryTheory-ML-Wiki/Automatic-Differentiation-of-Expected-Values).
>
> Sources: St Clere Smithe & Perin, *AutoBayes*, arXiv:2503.18608, 2025 (Definitions 27–29, Theorem 23, Remarks 24, 30); the question is original to this vault.
>
> Bibliography: [[Bibliography#^stclere2025autobayes|St Clere Smithe & Perin 2025]]

## Question

When parameterized statistical games are composed, AutoBayes composes their gradients locally
(Definition 29) and drops two terms: where an upstream parameter moves the pushforward prior seen
downstream, and where a downstream parameter moves the sampling distribution of an upstream
inversion (Theorem 23 and the text after Definition 29). Lenticulum's convention drops a third one: where a parameter moves its
own game's inversion. **When are the dropped terms zero, and when they are not, how far is the
fixed point of local-gradient descent from a stationary point of the true composite free energy?**

## Setting

Two games $c : X \multimap Y$ with parameter $\theta$ and $d : Y \multimap Z$ with parameter $\varphi$,
a prior $\pi$ on $X$ (as a prior game, Remark 24), an observation $z$, and the composite free energy
$F(\theta, \varphi) = F^{dc}(\pi, z)$ of Theorem 23. The **local gradient** is
$\bigl(\mathbb E_{d'}[\nabla_\theta F^c],\ \nabla_\varphi F^d\bigr)$, and there are two of them:

- **Definition 29** holds the prior of $d$ fixed and averages over $d'$, but $\nabla_\theta F^c$ is the gradient of the whole loss
  of $c$, in which $c'$ may depend on $\theta$ (Definition 27); the same for $d$.
- **The frozen local gradient** also holds each game's own inversion fixed (`frozenLocalGradient` in Lean). In
Lenticulum this is the intended meaning of `DiagonalCoupling()`, the default annotation on
every edge. The annotation does not implement AD stops or a graph backward pass;
non-default annotations are refused at construction (LP-011 option 2).

## What is known

- **Proved, for finite discrete games** (2026-12-23, in Lean, `lean/Lenticulum/LocalGradients.lean`,
  [[Formal Verification in Lean]]): if both inversions are exact (the Bayesian posterior), the **frozen** local
  gradient is the gradient of the composite free energy, and both are the gradient of $-\log p(z)$, as in
  the EM algorithm. The term through the inversions vanishes by the envelope theorem, because the free
  energy is stationary in the belief at the exact posterior; the rest is Fisher's identity
  $\nabla \log p(z) = \mathbb E_{\text{post}}[\nabla \log p(z, \cdot)]$. Exactness is needed only at the
  parameter where the gradient is taken, provided the inversions are differentiable there: an amortised
  inversion that happens to be exact at one parameter loses nothing there. All probabilities are positive
  and the prior has no parameter.
- **What is dropped otherwise** (proved in the same setting). With $q$ the composite inversion and $p$ the joint
  probability of the latent variables and $z$, as functions of the parameter,
  $$
  \nabla F - (\text{frozen local gradient}) \;=\; \sum_w \bigl(\log q_w - \log p_w\bigr)\,\nabla q_w .
  $$
  Since $\sum_w \nabla q_w = 0$, $p$ can be replaced by the exact posterior here, so the dropped term is
  small when $\log q$ is close to the log-posterior or when $q$ hardly moves with the parameter. This
  is what pathwise (reparametrisation) and score-function estimators restore, at a cost in variance.
- **Exact inversions are not enough for Definition 29.** Let $c$ emit $y \in \{0, 1\}$ with $P(y = 1) = \tfrac34$, and let $d$ have
  $P(z = 1 \mid y = 1) = s(\varphi)$, the logistic function, and $P(z = 1 \mid y = 0) = \tfrac12$; observe $z = 1$ and use the exact posterior
  $q(\varphi) = P(y = 1 \mid z = 1)$ for every $\varphi$. At $\varphi = 0$:

  | derivative | value |
  |---|---|
  | composite free energy, $-\log p(z)$ | $-\tfrac38$ |
  | frozen local gradient | $-\tfrac38$ |
  | Definition 29, component of $d$ | $-\tfrac38 + \tfrac3{32}\log 3 \approx -0.272$ |

  The loss of $d$ alone contains neither the prior nor the energy of $c$, so $d$'s posterior is not stationary for it: $q'(\varphi)$ contributes
  $q' \log 3$. In the composite the energy of $c$ cancels it. Found in the review of PR 54 ([[LP-117 Findings of the review of PR 54|LP-117]]); the three derivatives are proved
  in Lean (`binary_composite`, `binary_frozen`, `binary_downstream`), and also for the example as two games with exact inversions (`lean/Lenticulum/BinaryGame.lean`):
  Definition 29 is not the gradient there (`binaryGames_not_gradient`).
- **When Definition 29 is exact, for exact inversions** (proved in the same setting, `localGradient_eq_of_exact`). With $\nu$ the pushforward prior, both priors held,
  $$
  (\text{Definition 29}) - \nabla\bigl(-\log p(z)\bigr) \;=\; \mathbb E_{d'}\Bigl[\sum_{x, a} \log \pi(x)\,\nabla c'(x, a \mid y)\Bigr] + \sum_{y, b} \log \nu(y)\,\nabla d'(y, b \mid z).
  $$
  So it is exact if and only if this change of the mean log-priors is zero. That is the case if no inversion depends on the parameter, and if $\pi$ and $\nu$ are uniform. In the example above the second sum is
  $\tfrac3{32}\bigl(\log\tfrac34 - \log\tfrac14\bigr) = \tfrac3{32}\log 3$, the difference in the table. The reason: the energy of a game does not contain its prior, so its exact posterior is stationary for the loss with the prior added, and without that term it need not be (it is for a uniform prior, where the term is constant).
- Not proved: continuous latent variables, where the derivative has to pass under an integral.

## What would count as an answer

The exact-inversion case is proved for finite discrete games and frozen inversions. For Definition 29 with exact inversions the condition is known. Left: for approximate inversions, a bound on the distance between
the fixed points of local and true gradient descent in terms of the inversion error (for example
the KL divergence from the exact posterior); and a linear-Gaussian chain where both can be computed
in closed form, as a test.

## Why it matters here

It decides when `DiagonalCoupling` can stay the default and when a graph must ask for
`PathwiseCoupling` or `ScoreFunctionCoupling`, which the stop-gradient specification
([[L-SPEC-002 Stop Gradient]]) has to settle.

## Leads

For the approximate case, the formula of the dropped term above and the variational EM literature
(the gap between the ELBO gradient and the evidence gradient is a KL derivative).
