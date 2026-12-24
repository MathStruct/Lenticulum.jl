#definition

> `MixtureBelief(components, weights)` is a weighted sum ``\sum_k w_k\,b_k`` of beliefs of one
> type. It is how a belief holds **several answers at once**: both branches of a relation,
> both poses of a robot arm. Its product with another belief is again a mixture, so it travels
> through message passing; `reduce_mixture` keeps it from growing.

> Sources: code: `open_model.jl` (the type), `messages.jl` (density and products), `beliefs.jl` in the top-level package (Gaussian components: `moment_match`), Mycelium's `gaussian.jl` (product, `reduce_mixture`); Runnalls, *Kullback-Leibler Approach to Gaussian Mixture Reduction*, IEEE Transactions on Aerospace and Electronic Systems 2007 (the merge cost)
>
> Bibliography: [[Bibliography#^runnalls2007kl|Runnalls 2007]]
>
> Theory (CT-ML wiki): [Markov Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Markov-Category)

## Why it is needed

Point inference returns one branch of a multivalued relation; [[Implicit Learners]] can now
find all of them (`implicit_roots`), and a Laplace approximation gives each a Gaussian. A
mixture of those Gaussians, weighted, is the belief that holds the whole answer, and it is the
form in which that answer can be passed to a neighbouring factor
([[Open Problems in Implicit Diffusion Learning]] T1, I1).

## How it behaves

- **Density**: ``\log p(x) = \log\sum_k w_k\,p_k(x)``.
- **Pooling with a belief ``b``**: ``\bigl(\sum_k w_k p_k\bigr)\,p_b \propto \sum_k w_k Z_k\,\frac{p_k\,p_b}{Z_k}``
  with ``Z_k = \int p_k\,p_b``: each component is pooled with ``b``, and its weight is scaled
  by how much it overlaps ``b``. A component far from the evidence loses weight. Exact for
  Gaussian components (the overlap is a ratio of log-partition functions) and categorical ones.
  An uninformative Gaussian message has no normalising constant; it is the same for every
  component and cancels, so the product is still exact.
- **Mixture with mixture**: every pair of components, ``K \cdot L`` of them. That growth is the
  price of exactness.
- **Reduction**: `reduce_mixture` drops negligible components and merges pairs into single
  Gaussians with the same weight, mean and covariance, choosing the pair whose merge costs least
  by Runnalls' bound on the Kullback–Leibler divergence. The merges preserve the overall
  mean and covariance exactly; dropping components does not.
- **Projection**: `moment_match` gives the single Gaussian with the mixture's mean and
  covariance, the projection step of expectation propagation.
- **Entropy**: no closed form; `variable_entropy` is not defined for mixtures.

## What a reduction costs

> [!proposition] merging components
> Let a mixture have weights $w_k\ge0$, means $m_k$ and covariances $\Sigma_k\succ0$. Merge its components in groups, each into one Gaussian with the weight $w'_g$, the mean $m'_g$ and the
> covariance $\Sigma'_g\succ0$ of its group. Then
>
> $$
> \operatorname{KL}(\text{before}\,\|\,\text{after})\le\tfrac12\Bigl[\sum_g w'_g\log\det\Sigma'_g-\sum_k w_k\log\det\Sigma_k\Bigr].
> $$
>
> The mean and the covariance of the whole mixture do not change. If the merged mixture is merged again, the two bounds add up to a bound for both steps together.
>
> > [!proof]
> > Write the merged mixture as $\sum_kw_k\,\mathcal N(m'_{g(k)},\Sigma'_{g(k)})$. The relative entropy of a sum is at most the sum of the relative entropies (data processing, for the map that
> > forgets the component). The closed form for two Gaussians has the terms $\operatorname{tr}\Sigma_g'^{-1}\Sigma_k+(m_k-m'_g)^\top\Sigma_g'^{-1}(m_k-m'_g)$. Their weighted sum over a group is
> > $w'_g\operatorname{tr}I$, which cancels the dimension. Two merges in a row are one merge with the groups composed, and the sum over the middle components cancels. $\square$

^prop-merge

For one pair this is Runnalls' cost, the one `reduce_mixture` minimises greedily. **So the sum of the costs of all merges bounds the relative entropy of all merges together**, although relative
entropy has no triangle inequality. `reduce_mixture` does not return this sum. The bound says nothing about the best choice of pairs, and it does not cover the pruning before it.
After pruning, `reduce_mixture` scores the pairs with the weights that are left, without renormalising. That does not change its choices, but for the normalised mixture the sum has to be divided by the
mass kept: weights $(0.34,0.34,0.32)$, means $(-10,10,40)$, variances 1, with the third component dropped, give the cost 1.569, the bound $1.569/0.68=2.308$ and the relative entropy 1.614.

> [!proposition] projection
> Let $p$ be any law with second moments, mean $m$ and covariance $\Sigma\succ0$. For every Gaussian $N'$ with nonsingular covariance
> $\operatorname{KL}(p\|N')=\operatorname{KL}(p\|\mathcal N(m,\Sigma))+\operatorname{KL}(\mathcal N(m,\Sigma)\|N')$. So `moment_match` gives the closest Gaussian.
>
> > [!proof]
> > The logarithm of $\mathcal N(m,\Sigma)/N'$ is a quadratic polynomial, so it has the same mean under $p$ and under $\mathcal N(m,\Sigma)$. If $p$ has no density, both sides are infinite. $\square$

^prop-projection

**Pruning** components of total weight $r$ and renormalising changes the probability of every event by at most $r$. The mean can move by any amount, because the dropped component may be far away:
it moves by $r\,\lVert m_{\text{kept}}-m_{\text{dropped}}\rVert$, with the means of the two parts (for $0<r<1$ and finite means).

All three are proved in Lean (`lean/Lenticulum/MixtureReduction.lean`: `klDiv_merge_le`, `klDiv_merge_pair_le`, `IsMerge.comp`, `klDiv_eq_add_of_hasMoments`, `abs_prune_sub_le`, `integral_prune_sub`, `exists_prune_mean`;
[[Formal Verification in Lean]]).

Related: [[Beliefs]], [[Belief Algebra]], [[Gaussian Belief]], [[Categorical Belief]],
[[Inference Signatures]]
