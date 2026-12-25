#design #open-problem

> Which operations can be done with beliefs, and where each one lives. The organising
> principle: **an operation between variables is a factor, and the operation on beliefs is
> that factor's message**, one per polarity. Today only pooling (`combine`) exists, and only
> partially. This note lists the rest, what each needs, the order in which to build them, and
> where they should live (§6).

> Sources: Loeliger, *An introduction to factor graphs*, IEEE Signal Processing Magazine 2004; Loeliger, Dauwels, Hu, Korl, Ping & Kschischang, *The factor graph approach to model-based signal processing*, Proc. IEEE 2007 (message tables for equality, addition and matrix nodes); Minka, *Expectation Propagation for approximate Bayesian inference*, UAI 2001; Fritz, *A synthetic approach to Markov kernels, conditional independence and theorems on sufficient statistics*, Adv. Math. 2020 (Markov categories); code: `Mycelium/messages.jl` (`combine`), `LenticulumCore/open_model.jl` (`pushforward`)
>
> Bibliography: [[Bibliography#^loeliger2004intro|Loeliger 2004]] · [[Bibliography#^loeliger2007factor|Loeliger et al. 2007]] · [[Bibliography#^minka2001ep|Minka 2001]] · [[Bibliography#^fritz2020synthetic|Fritz 2020]]
>
> Theory (CT-ML wiki): [Markov Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Markov-Category) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens)

## 1. Operations are factors

In a Forney-style factor graph a variable is a wire and everything else is a factor
([[Everything is a Factor]]). So "add two beliefs", "mix two beliefs" or "x implies y" is not
an operation on the graph's variables; it is a factor connecting them, and what happens to the
*beliefs* is the message that factor sends.

A factor sends a different message for each choice of output, which is Lenticulum's polarity
([[Channels and Polarity]]). Take the addition factor $z = x + y$:

| polarity | message | operation on beliefs |
|---|---|---|
| $x, y \to z$ | $p_z = p_x * p_y$ | convolution |
| $z, y \to x$ | $p_x(x) = \int p_z(x + y)\,p_y(y)\,dy$ | correlation: convolution with the reflected $p_y$ |
| $z, x \to y$ | the same, with $x$ and $y$ swapped | |

Backwards is not the inverse of forwards. The message to $x$ is again a convolution, of $p_z$ with the reflected $p_y$, so for Gaussians the variances add in every row: adding $y$ and then taking it away returns
the mean of $x$ and its variance plus twice the variance of $y$. In Lean (`lean/Lenticulum/BeliefOperations.lean`): `toSummand_eq`, `gaussian_toSum`, `gaussian_toSummand`, `gaussian_round_trip`, and
`evidence_eq`: the readings share one evidence.

The "operation" is one relation; the three operations on beliefs are its three readings.
That is the same move the implicit learners make for learned relations, applied to the
building blocks.

## 2. The catalogue

| operation | as a factor | on beliefs | Gaussian | Dirac | Sample | status |
|---|---|---|---|---|---|---|
| **identification** $x = y$ | equality node; the copy map of a Markov category | product of the incoming beliefs | exact | absorbing | needs densities | implicit: a variable node *is* an equality node |
| **fusion** (pooling) | the variable node | product of densities, normalised | add $(\eta, \Lambda)$ | absorbing | importance reweighting | `combine`: Gaussian, Dirac, Trivial, categorical; samples reweighted by any density; mixtures componentwise ([[Beliefs]]) |
| **addition**, linear maps $z = Ax + By$ | linear factor | convolution / correlation | exact | shift | pairwise sums (forward) | Gaussian through the linear factors only |
| **deterministic function** $z = f(x)$ | function factor | forward: pushforward; backward: inversion | linearised or unscented | exact | exact forward | forward `pushforward`; backward is the implicit learners' job |
| **mixture** | factor with a categorical switch $s$, $p(x \mid s)$ | weighted sum of components | a Gaussian mixture | a weighted point set | union with weights | `MixtureBelief` ([[Mixture Belief]]): density, products, `reduce_mixture`; the switch is `SwitchingConstraintFactor` |
| **marginalisation** | delete a wire (the delete map) | integrate out | drop blocks | drop coordinates | drop coordinates | Gaussian only, inside the linear-Gaussian code |
| **conditioning** | clamp | restrict and renormalise | Schur complement | | reweight | Gaussian only |
| **logic**: implication, AND, OR, XOR | factor on Bernoulli variables | discrete sum-product | | | | a `TableFactor` with the truth table (`-Inf` for the impossible rows) sends these messages, normalised; no factors with names of their own |
| **projection onto a family** | moment matching | the nearest Gaussian in $\mathrm{KL}(p \Vert q)$ | identity | degenerate | sample moments | `moment_match` for samples and Gaussian mixtures; an EP outcome factor is not built |
| **tempering** $p^\alpha$, **division** $p/q$ | power EP, cavity distributions, counting numbers | scale / subtract natural parameters | exact | | | missing as operations; `counting_number` in `Mycelium` already assumes them |
| **composition with a kernel** | transition factor (a random walk in time) | Chapman–Kolmogorov | exact for linear-Gaussian | | propagate particles | Gaussian through the linear factors |
| **max instead of sum** | the semiring | max-product: MAP rather than marginals | same algebra, different meaning | natural | | not a separate mode; point inference already behaves this way |

More entries of the table in Lean (same file). Fusing a mixture fuses each component and multiplies its weight by its evidence, after which the weights are normalised again (`fuse_mixture`; no component may have evidence zero, such components drop out). Two contradictory Diracs have the product zero (`fuse_contradictory`).
Two powers $p^\alpha$ and $p^{1-\alpha}$ of a positive $p$ fuse to $p$, for every real $\alpha$ (`fuse_temper`). For a Gaussian, integrating a variable out and maximising over it agree up to a constant (`sum_eq_max`); for tables the most probable pair and
the most probable value can differ (`max_ne_sum`). The messages of AND, OR and XOR are `gate_and`, `gate_or`, `gate_xor`. The factor of an implication gives modus ponens and modus tollens with degrees, and a
certain conclusion says nothing about the premise (`imply_messages`, `imply_certain`). For Gaussians, marginalisation, conditioning and fusion with a site are in `lean/Lenticulum/GaussianSites.lean`
(`isGaussian_marginal`, `isGaussian_section`, `isGaussian_tilt`). Not in Lean: the remaining rows, and fusion of general densities on continuous spaces.

## 3. The categorical reading

Copy, delete, tensor and composition are the structure of a **Markov category**: they exist
for every belief type that is a probability measure, and they compose freely. Mixture is the
convex structure of the distribution monad. **Fusion is different**: the product of two
densities is not a morphism of the Markov category but **conditioning**, a Bayesian inversion
([[Inversions and Bayesian Lenses]]). That is why it is the one operation that is partial,
needs densities, and can fail (two contradictory Diracs). Everything else in the catalogue is
easy in principle; fusion and projection are where the approximations live.

## 4. What to build, by what it unlocks

Status: items 1–3 are **built** (categorical and mixture beliefs, densities, sample
reweighting, mixture products and reduction, `moment_match`, and the first non-Gaussian
factor with Gaussian messages, [[likelihood|`LikelihoodFactor`]]); item 4 and the relocation of
§6 are not.

1. **`belief_logdensity` beyond Gaussians, and moment projection (EP).** Pooling of Sample
   beliefs (densities exist for Gaussians only, [[Beliefs]]), and the first
   non-Gaussian factor whose messages stay Gaussian: *built* as `LikelihoodFactor`, a latent
   Gaussian observed through a Poisson, bivariate-Poisson or ordinal-probit likelihood, with
   Laplace and EP messages and a predictive over the discrete outcomes ([[likelihood]]).
2. **A mixture belief.** The important one for the implicit learners: today point inference
   returns *one* branch of a multivalued relation ([[Inference Signatures]] §3). A mixture
   holds both, e.g. the circle's $y = \pm 0.8$ or the robot arm's elbow up and down. The cost is
   combinatorial growth under products, so it comes with merging and pruning, as in
   Gaussian-sum filters.
3. **Bernoulli and categorical beliefs.** Logic factors, and switch variables: "is this enzyme
   active?" ([[Metabolomics and Proteomics]]) is a Bernoulli latent that turns a reaction on or
   off, and the mixture factor's switch $s$ is a categorical.
4. **Addition and linear maps for Sample and Dirac beliefs.** Bookkeeping, but it lets the
   particle path compose with the linear factors.

Each item is a belief type or a message rule, not a change to the graph machinery: `combine`
dispatches on belief types, and a factor's messages are its inversions
([[Messages are Inversions]]), so the catalogue extends by adding methods.

## 5. The nearest existing implementation

RxInfer.jl (and ForneyLab.jl before it) implements exactly such message rules, per node type
and distribution family, including mixtures, addition and equality nodes
([[Related Julia Projects]] §5). Its rules are the reference to check against; what this
project adds is that the factors themselves can be learned relations queried in any polarity.
Using it as the engine, and what that would gain and lose, is in [[RxInfer as a Backend]].

## 6. Interop and package layout (for later)

**Where the beliefs live was the real constraint**, and step 1 below is done (October 2026).
All six belief types, `GaussianBelief` included, are now in `LenticulumCore`; their rules
(`combine`, densities, entropy, products, and mixture reduction `reduce_mixture`) are in
`Mycelium`; only the projection `moment_match` and `kl_divergence` stay in the top-level package. The
diffusion factors use it at once: `laplace_belief`, `implicit_mixture`, and Gaussian messages
from `ImplicitProx(…; message = :gaussian)` ([[implicit_factor]] §5).

**The plan:**

1. **One low layer for all beliefs and their algebra** — *done*, as `LenticulumCore` (types)
   plus `Mycelium` (rules). Every factor package can now produce and consume every belief
   type.
2. **Connectors as package extensions** on that layer, not as a second graph package. The
   first one exists: `as_distribution` / `as_belief` to and from the BayesBase /
   ExponentialFamily / Distributions types RxInfer uses, for all six belief types
   ([[interop]], [[RxInfer as a Backend]] §4). Still open from the table below:

   | connector (Distributions.jl extension) | what it enables |
   |---|---|
   | `SampleBelief(rng, d::Distribution, n)` | any distribution as a particle belief |
   | `GaussianBelief(::MvNormal)`, and back to `MvNormalCanon` | interop with the ecosystem |
   | belief densities through `logpdf` | densities beyond Gaussians, hence pooling of particle beliefs by importance reweighting (§4, item 1) |
   | `fit(Family, ::SampleBelief)` | infer a distribution from particles: projection onto a family, the EP step |

   A later ExponentialFamily.jl / BayesBase.jl extension could lend `combine` their
   closed-form products (`prod` with `ClosedProd`), the most developed product rules in Julia.
3. **Split `Mycelium` into a core and a full package only if** the graph machinery itself
   acquires heavy dependencies. Today it does not, and extensions cover the connectors.

Other Julia belief representations worth connecting or checking against: MonteCarloMeasurements.jl
(particles with arithmetic, so addition is convolution), ParticleFilters.jl, KernelDensity.jl,
MeasureTheory.jl (densities relative to base measures), AbstractGPs.jl (beliefs over functions),
Bijectors.jl (pushforward beliefs), and IncrementalInference.jl with ApproxManifoldProducts.jl
(multimodal, kernel-density beliefs on manifolds: the existing Julia take on non-Gaussian SLAM).

Related: [[Beliefs]], [[Gaussian Belief]], [[Dirac Belief]], [[Sample Belief]], [[Trivial Belief]],
[[Messages are Inversions]], [[Everything is a Factor]], [[Inference Signatures]],
[[Related Julia Projects]]
