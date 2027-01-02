#application

> **Could several diffusion LLMs pass messages until they agree — a Mixture of Experts as a
> factor graph of expert models?**
>
> A product of sequence models rewards joint support. Compare that target with mixtures, local decoding and masked denoising.

> Sources: Hinton, *Training Products of Experts by Minimizing Contrastive Divergence*, Neural Computation 2002; Nie et al., *Large Language Diffusion Models* (LLaDA); Lou, Meng & Ermon, *Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution* (SEDD, ICML 2024); Sahoo et al., *Simple and Effective Masked Diffusion Language Models* (MDLM); Du et al., *Reduce, Reuse, Recycle: Compositional Generation with Energy-Based Diffusion Models and MCMC*, ICML 2023 — [arXiv:2302.11552](https://arxiv.org/pdf/2302.11552); Liu, Li, Du, Torralba & Tenenbaum, *Compositional Visual Generation with Composable Diffusion Models*, ECCV 2022; Li et al., *Contrastive Decoding*
> tests: `tools/check_parked.py` (selected mathematical examples only)
>
> Bibliography: [[Bibliography#^hinton2002poe|Hinton 2002]] · [[Bibliography#^nie2025llada|Nie et al. 2025]] · [[Bibliography#^lou2024sedd|Lou et al. 2024]] · [[Bibliography#^sahoo2024mdlm|Sahoo et al. 2024]] · [[Bibliography#^du2023reduce|Du et al. 2023]] · [[Bibliography#^liu2022composable|Liu et al. 2022]] · [[Bibliography#^li2023contrastive|Li et al. 2023]]
>
> Theory (CT-ML wiki): [Frobenius Monoid](https://mathstruct.org/CategoryTheory-ML-Wiki/Frobenius-Monoid) · [Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens) · [Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Functor)

> [!note] Developed in its own repository
> Language models assembled from implicit learners are now built in
> [LenticulumLM](https://github.com/MathStruct/LenticulumLM), which depends on Lenticulum.jl
> and has its own [vault](https://mathstruct.org/LenticulumLM/). Its first step is the
> structured case of §5: an $n$-gram chain of window relations joined by separators, exact in every
> query direction. Its roadmap takes up the open points of this note.

## 1. Product, not mixture

The distinction is not pedantry — the two are different distributions with different behaviour.

| | form | logic | who must be satisfied |
|---|---|---|---|
| **Mixture** of experts | $p(x) = \sum_i w_i\, p_i(x)$ | **OR** | any one |
| **Product** of experts | $p(x) \propto \prod_i p_i(x)^{w_i}$ | **AND** | all of them |

"Run until they agree" is a conjunction: a sequence is good when *every* model finds it
plausible. That is the product, and in energy terms it is the operation this whole project is
built on:

$$
E(x) \;=\; \sum_i w_i E_i(x)
$$

The joint factorisation multiplies potentials. Summing out a selector $i$ with prior $w_i$ and conditional $p_i(x)$ gives a mixture within that same graph.

Worth noting that "Mixture of Experts" in current LLM practice (Switch Transformer, Mixtral)
means something else again: **sparse routing**, where a learned gate sends each token to top-$k$
experts. That is a mixture with a router, chosen for compute efficiency, and it has nothing to
do with agreement.

## 2. Where to combine predictions

Autoregressive experts can pool next-token probabilities before sampling. The product of these locally normalised conditionals generally differs from a globally normalised product of sequence laws because the step normalisers depend on the prefix. Absorbing masked diffusion repeatedly updates predictions over remaining masked positions, while revising already-unmasked tokens requires explicit remasking or a non-absorbing/corrector transition kernel. Specify the forward corruption kernel. Discrete diffusion includes transitions other than masking.

## 3. Categorical pooling

For nonnegative categorical vectors on a common vocabulary, normalise $p_i q_i$ by $Z=\sum_i p_i q_i$. This requires $Z>0$. Two distinct one-hot clamps give zero, and `combine` rejects disjoint supports in `lib/Mycelium.jl/src/messages.jl`. Pooling per-position marginals also loses correlations between positions.

## 4. The deflation: for $k$ experts on one sequence, the graph is a star

Be honest about what the graph looks like. Two ways to draw it:

- **Variables = token positions, factors = the LLMs.** Each model touches every position, so
  every factor has degree $n$. That is a densely connected graph — the worst case for message
  passing, and nothing about it is sparse.
- **One variable = the whole sequence, factors = the LLMs.** Then it is a **star**: $k$ unary
  factors on one variable.

On a star, message passing degenerates. The marginal is `combine` of the $k$ messages, which is
**adding the $k$ energies** — the thing you would have written anyway.

For unary factors the product can be formed directly when the whole table is available. The entropy count still matters for evidence: $k$ factor entropies equal $kH(b)$ and the variable correction removes $(k-1)H(b)$, leaving $H(b)$. A whole-sequence table can be exponentially large.

## 5. Where the graph would earn its place

When there is actual structure — which means when the factors have **different scopes**:

- **Heterogeneous spans.** A code model over code blocks, a mathematics model over equations, a
  general model over prose. Different factors covering different, overlapping regions is a real
  graph rather than a star.
- **Hard constraints.** A JSON schema, a grammar, a type-correctness check, a unit check. These
  are genuine acausal relations — a `LinearConstraintFactor` in spirit, a hard factor in effect
  — and combining them with a soft model belief is exactly what a factor graph does.
- **Tool outputs as clamped variables.** A retrieved document, a computed result, a compiler
  verdict: a `DataFactor` pinning part of the state, with everything else inferred around it.
- **Cross-document or multi-turn structure**, where a claim in one place must be consistent with
  a claim in another.

> [!note] Constrained decoding is already this
> Grammar-constrained decoding works by **masking logits** to forbid tokens the grammar
> disallows. That is `combine` of a categorical belief with a hard constraint factor, done at
> every step, by everyone, and never called factor-graph inference.

## 6. Much of modern decoding is already energy arithmetic

Once the framing is in place, a cluster of otherwise unrelated tricks turn out to be one
operation with different signs and weights:

| technique | in energy terms |
|---|---|
| logit averaging with nonnegative weights summing to one | normalised geometric pool |
| product-of-experts ensembling | $\sum_i w_i E_i$ — energies add |
| classifier-free guidance | $E(x\mid c) + w\,[E(x \mid c) - E(x)]$ — a weighted energy sum |
| **contrastive decoding** | $E_{\text{expert}} - E_{\text{amateur}}$ — an energy **difference** (equivalently maximising $\log p_{\text{expert}} - \log p_{\text{amateur}}$ up to normalisers and the plausibility filter) |
| constrained decoding | combine with a hard factor |

For $p_i=\operatorname{softmax}(z_i)$, exponentiating $\sum_i w_i z_i$ gives $\prod_i p_i^{w_i}$ times a token-independent constant. Averaging the probabilities themselves gives a mixture. The log ratio in contrastive decoding is related to [[ratio]], but a plausibility filter can further restrict the admissible tokens.

## 7. The real technical obstruction: composing at $t > 0$

This is the part that would bite in practice, and it has a literature.

Adding the scores of several diffusion models does **not** sample from the product of their data
distributions. If $q_t$ is the forward noising kernel, then

$$
q_t * (p_1 p_2) \;\not\propto\; (q_t * p_1)\,(q_t * p_2)
$$

Proportionality need not hold at positive noise. Use a Markov operator instead of convolution for general discrete kernels. MCMC with an invariant product target at each level can improve sampling of that chosen sequence of targets. It does not make the two forward laws identical.

## 8. Agreement can fail in specific ways

Hard constraints can make a product empty. Softmax models with finite logits have full token support but can still put little mass on each other's favourites. For unweighted products even two identical uniform experts on $m$ symbols give $Z=1/m$. Thus $-\log Z$ mixes uncertainty and disagreement.

## 9. A testable abstention signal

Compare normalised overlap $p^\top q/(\|p\|\|q\|)$, predictive entropy and held-out error at matched coverage. Agreement alone cannot certify correctness. Evaluate with shared mistakes and incompatible clamps.

## 10. Scope

For windows joined by separators compare the sequence law with exact enumeration. Further language-specific experiments belong in LenticulumLM.

## Sources

- Hinton, *Training Products of Experts by Minimizing Contrastive Divergence*, Neural
  Computation 2002 — the product, and why it is hard to sample.
- Nie et al., *Large Language Diffusion Models* (LLaDA); Lou, Meng & Ermon, *Discrete Diffusion
  Modeling by Estimating the Ratios of the Data Distribution* (SEDD, ICML 2024); Sahoo et al.,
  *Simple and Effective Masked Diffusion Language Models* (MDLM) — the diffusion LLM family.
- Du et al., *Reduce, Reuse, Recycle: Compositional Generation with Energy-Based Diffusion
  Models and MCMC*, ICML 2023 — [arXiv:2302.11552](https://arxiv.org/pdf/2302.11552). Why the
  naive score sum differs from the product target and how MCMC sampling helps at each noise level.
- Liu, Li, Du, Torralba & Tenenbaum, *Compositional Visual Generation with Composable Diffusion
  Models*, ECCV 2022.
- Li et al., *Contrastive Decoding* — the energy-difference row of §6.

Related: [[Motivating Examples]], [[Energy-Based Factor Graphs]], [[Training Energy-Based Models]],
[[The Diffusion Family]], [[ratio]], [[Scalar and Multivariate Energy]], [[messages]],
[[Parallelism and Compilation]]
