#implementation

> `beliefs.jl`: Gaussian belief projections (`moment_match`) and `kl_divergence`.
> `reduce_mixture` moved to Mycelium (P17, 2026-11-12) and is re-exported here.

> Sources: code: `beliefs.jl`, `lib/LenticulumCore.jl/src/gaussian_belief.jl`, `lib/Mycelium.jl/src/gaussian.jl`; Minka, *Expectation Propagation for Approximate Bayesian Inference*, UAI 2001; Runnalls, *Kullback–Leibler Approach to Gaussian Mixture Reduction*, IEEE TAES 2007
>
> Bibliography: [[Bibliography#^minka2001ep|Minka 2001]] · [[Bibliography#^runnalls2007kl|Runnalls 2007]]
>
> Theory: [[Gaussian Belief]] · [[Belief Algebra]] · [[Mixture Belief]]

## 1. Where the Gaussian belief pieces live

The Gaussian belief implementation is split across three layers according to what each package
needs:

| Layer | File | Contents |
|---|---|---|
| `LenticulumCore` | `src/gaussian_belief.jl` | `GaussianBelief(η, Λ)`, `Gaussian(μ, Σ)`, `uninformative`, `isuninformative`, `isproper`, `belief_mean`, `belief_cov`, `logpartition` |
| `Mycelium` | `src/gaussian.jl` | `combine`, `belief_logdensity`, `variable_entropy`, `belief_distance`, `can_damp`, `_damp`, `combine_with_overlap`, `reduce_mixture`, `reduce_message` |
| `Lenticulum` | `src/beliefs.jl` | `kl_divergence`, `moment_match` |

## 2. Projections onto the Gaussian family

- **`kl_divergence(q, p)`**: Computes $\mathrm{KL}(q \,\|\, p)$ for two proper `GaussianBelief`s
  using their Cholesky factors.
- **`moment_match(b)`**: Computes the inclusive KL projection
  $\arg\min_{q \in \mathcal{G}} \mathrm{KL}(b \,\|\, q)$ by matching the first two moments of a
  `SampleBelief` or `MixtureBelief{<:GaussianBelief}`.
- **`reduce_mixture(m; max_components, prune)`** (in Mycelium since P17): Prunes negligible components and greedily
  merges pairs minimizing Runnalls' upper bound on the KL divergence introduced by each merge:
  $$\frac{1}{2}\Bigl[(w_i + w_j)\log\det\Sigma_{ij} - w_i\log\det\Sigma_i - w_j\log\det\Sigma_j\Bigr]$$
  while preserving the total mean and covariance of the unpruned mixture.

## 3. What it does not do

- **Proper components only.** `kl_divergence`, `moment_match(::MixtureBelief)`, and
  `reduce_mixture` require every input `GaussianBelief` component to be proper ($\Lambda \succ 0$)
  so its mean, covariance, and log-determinant exist. Improper likelihood messages must be
  combined with a proper prior before projection or mixture reduction.
- **Inclusive KL (`moment_match`) only.** Exclusive M-projection ($\arg\min_q \mathrm{KL}(q \,\|\, p)$)
  is not implemented here.

## 4. Implementation difficulties

- **Sample covariance singularity at small `N`.** When a `SampleBelief` has fewer distinct samples
  than $d + 1$ (or collinear particles), the weighted empirical covariance $\Sigma$ is rank-deficient
  and its precision $\Lambda = \Sigma^{-1}$ does not exist. `moment_match(s::SampleBelief)` checks
  `isposdef(Symmetric(Σ))` and throws an `ArgumentError` rather than fabricating an arbitrary
  regulariser.
- **Weight-prune vs. moment-preservation trade-off in `reduce_mixture`.** Pruning components with
  $w_i < \text{prune} \cdot \max_k w_k$ before greedy merging changes total variation by at most
  the removed probability mass after renormalisation. It gives no moment bound without
  bounds on component locations and covariances; setting `prune = 0.0` preserves the exact first two moments across all merges.

Related: [[Gaussian Belief]], [[Mixture Belief]], [[Belief Algebra]], [[lib/Lenticulum.jl/src/gaussian|gaussian]]

## LP-018 projections and pruning (2026-10-29)

Particle weights are divided by their maximum before summing, so `[1e308,1e308]`
has the same moments as `[1,1]`. All-zero weights are refused explicitly. Pruning's
removed mass bounds total variation, not moments: components at 0 and `1e12` with
removed mass `1e-10` shift the mean by 100. Merging without pruning still preserves
moments. Evidence: `test/lp018.jl`, “LP-018.9 finite particle weights in moment
matching” and “LP-018.13 pruning bounds mass, not moments”.

## The reduction of a message (2026-11-03)

**Moved to Mycelium (2026-11-12, P17).** This method and `reduce_mixture` are in
`lib/Mycelium.jl/src/gaussian.jl` now. Defined here, the method was type piracy (Mycelium's function on
LenticulumCore's types, declared in `test/aqua.jl`), and Mycelium without Lenticulum refused to reduce
a Gaussian mixture. Lenticulum re-exports `reduce_mixture`; the code is unchanged. Mycelium's
`test/mixture_reduction.jl` checks it with Mycelium alone (merges keep the total mean and covariance,
30 random mixtures).

`Mycelium.reduce_message(m::MixtureBelief{<:GaussianBelief}, M)` is what a `MixtureReduction(M)` node
sends: `reduce_mixture(m; max_components = M)` (Runnalls 2007) when `m` has more than `M`
components, and the one component itself when one is left, so a budget of one sends a Gaussian.
Runnalls' merge needs the components' moments, so a mixture with an improper (likelihood)
component over the budget is refused with that reason; under the budget it passes. Pruning
(weights below $10^{-8}$ of the largest) happens only when a reduction is needed. Tested in
`test/mixture_rules.jl`.

## Element types (Q4)

Moment matching takes the working type from the samples and weights. Matrix-form samples
keep their array family, and uniform weights are allocated from that matrix. The default for a
sample with only integer coordinates and no numeric weights is Float64.

## Device arrays (Q7)

Moment matching uses the weight storage of the samples or components. A scalar reduction
supplies a component weight when that component is evaluated by a host loop.
LP-114 LT-M7 evaluates moment matching on the device of the incoming samples,
components or weights. It assembles the covariance there and uses the
device-aware positive-definiteness check for sample moments.
