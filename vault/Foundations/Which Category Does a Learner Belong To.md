#overview #comparison #design

> A model can describe a function, a relation, a distribution or a decision. The category
> depends on which observations and composition laws we promise to preserve. One linear
> equation already distinguishes these choices.

> Sources: St Clere Smithe & Perin, *AutoBayes*, Definitions 9–11, 20, 22 and 27–29, Theorem 23. Cruttwell et al., *Categorical Foundations of Gradient-Based Learning*, Definition 3.14. Ghani et al., *Compositional game theory*, Definition 3. The classification and proposed extensions are original to this vault.
>
> Bibliography: [[Bibliography#^stclere2025autobayes|St Clere Smithe & Perin 2025]] · [[Bibliography#^cruttwell2022gradient|Cruttwell et al. 2022]] · [[Bibliography#^ghani2018compositional|Ghani et al. 2018]]
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Para Construction](https://mathstruct.org/CategoryTheory-ML-Wiki/Para-Construction)

## 1. Start with the same equation

Consider $y=x_1+x_2$. With the inputs known this is a linear map. With $y$ known
it is a linear relation whose answers form an affine line. Asking for an answer
of least norm selects $(y/2,y/2)$. Choosing a probability distribution over the
line is another decision.

Take $X_1,X_2$ independent and centred Gaussian with variances $v_1,v_2>0$.
Then $\mathbb E[X_1\mid Y=y]=v_1 y/(v_1+v_2)$. The same relation gives
$y/2$ for equal variances and $3y/4$ for variances three and one. The support
alone cannot recover either the posterior or the prior. Giving a solver permission
to choose a polarity does not determine the probability law.

For each use of a model ask four questions. What flows along a wire? How are two
boxes connected? How are private variables eliminated? Which observations must
agree after regrouping? The answers determine which mathematical claims to test.

## 2. Established descriptions and what they preserve

| description | arrows and composition | what a client can ask |
|---|---|---|
| Set, smooth maps, finite-dimensional linear maps | functions composed by substitution, with the indicated regularity | evaluate in the supplied direction |
| Relations | subsets of a product, composed by existentially quantifying the intermediate point | does a compatible witness exist? |
| Finite weighted relations | matrices over a chosen semiring, composed by matrix multiplication in that semiring | total mass, minimum cost or feasibility |
| Stochastic kernels | normalised transition laws composed by integration | predict an output law under an input law |
| Bayesian lenses | forward kernel and prior-dependent backward update, composed using the pushed-forward prior | revise a belief about an input after an observation |
| Statistical games in AutoBayes | an open model, inversion, pointwise energy and entropy, with a chain rule for composing losses | evaluate a statistical objective as well as perform inference |
| Open games in compositional game theory | strategy profiles, play, coplay and a best-response relation indexed by context | which unilateral changes are responses in this context? |

The table collects several choices of arrows. They need different objects and
notions of equality. A Markov category abstracts stochastic structure. A
hypergraph category describes wiring with junctions, as in [[Acausal Composition is a Hypergraph Category]].
A deterministic copying map alone does not supply arbitrary acausal junctions.
A Cartesian differential or reverse differential structure supplies differentiation
laws. Neither chooses a loss or makes an inverse well defined.

**Two actual maps.** Taking the graph of a function preserves identities and
composition into relations. On finite sets, taking positive support of a nonnegative
matrix also preserves composition because a sum of nonnegative products is positive
exactly when some product is positive. Signed weights can cancel. Conversely, turning
a nonempty relation into a uniform transition can fail to preserve composition.
Let an input reach $u,v$ and let $u$ reach only $a$ while $v$ reaches $a,b$.
Normalising each row first gives $(3/4,1/4)$. Composing relations first gives
uniform mass $(1/2,1/2)$ on the two reachable outputs.

**Adding parameters.** A parameterised arrow can be presented as $P\otimes X\to Y$.
Ordinary sequential composition collects the parameters of both arrows. Tying the
two copies to one value requires explicit sharing. A reverse derivative must then
accumulate both contributions. A parameter space alone gives neither player
ownership nor a learning algorithm. See [[Lux as a Parametric Lens]].

## 3. Which description fits each model?

Read each row as one valid interpretation under the stated assumptions. The table
mixes existing factors, mathematical baselines and research targets. It is not a
list of Julia types or of implemented conversions.

| model or family | useful description | extra choice or limitation |
|---|---|---|
| Linear map, hard linear constraint | linear map or linear relation for homogeneous equations | offsets give affine relations, which may have empty composition |
| Gaussian prior, linear Gaussian channel | probability law or Gaussian kernel | an unanchored residual over all channels may be improper |
| `LinearConstraintFactor`, nonlinear least squares | real residual with a chosen metric | normalisation in residual space alone does not normalise every channel |
| `TableFactor` | finite nonnegative weighted relation represented in log space | use sum-product for marginals and min-plus on negative log weights for a joint mode |
| Boolean constraint, symbolic unification | relation on assignments | existential elimination can lose number and weight of witnesses |
| Polynomial or toric constraint | algebraic equations interpreted as relations | a projection may require a richer description than polynomial equalities |
| Tropical cost | min-plus weighted relation, or max-plus with the opposite sign | retain witnesses for ties, multiplicities disappear under minimum |
| `SwitchingConstraintFactor` | discrete switch and shared-precision Gaussian residual | marginalising the switch gives a smooth mixture energy |
| `RegimeFactor` | discrete switch with outcome-dependent linear maps and noise | branch determinants can change posterior odds |
| MLP or transformer block | parameterised map, differentiable where its primitives are | sampling from output logits adds a stochastic kernel |
| Neural ODE | flow map where the initial-value problem has a unique solution on the interval | smooth dependence on inputs requires regularity |
| Deep equilibrium model | fixed-point relation | a differentiable local map needs a selected branch and an invertible implicit Jacobian |
| Normalising flow | invertible transformation with a base measure | density evaluation needs the volume correction |
| Energy-based model | positive weight from a scalar energy | a finite, nonzero partition function is needed for a probability law |
| Energy-based implicit diffusion | statistical game after choosing a polarity, prior, likelihood and inversion | a point answer alone omits posterior uncertainty |
| Unconstrained score network | vector field, or part of a stochastic transition | a nonconservative field cannot be the gradient of a scalar energy |
| VAE, variational EM | forward model and variational inversion with a common bound | sharing an objective does not make the approximation exact |
| GAN | generator kernel plus a strategic training problem | the minimax and non-saturating losses define different games |
| Control, active inference, single-agent RL | policy kernels and dynamics, with decisions scored by a specified criterion | a critic can be an estimator with no independent strategic role |
| Multi-agent RL | stochastic dynamics with a policy per owner | rewards, information and move order distinguish team, simultaneous and hierarchical games |

For the polynomial row, projecting $xy=1$ onto the real $x$ axis gives
$\mathbb R\setminus\{0\}$. No family of polynomial equalities in $x$ alone defines
that set. For the equilibrium row, $T(x,y)=y-(y^2-x)$ has two fixed points
in $y$ for $x>0$. No unique output follows until a selection is specified.
These two obstructions motivate [[RQ-014 From Relations to Statistical Games]].

## 4. How much structure can we remove?

Start with a **proposed** multiplayer statistical model. Keep the forward model
and inversion, the graded energy and entropy, parameters, owners, admissible
decisions, information, preferences and a solution concept. The following
restrictions can be imposed independently.

| change | what remains | what can be lost |
|---|---|---|
| give every owner the same scalar objective | a team problem | conflicting incentives |
| use one owner | a statistical decision problem | unilateral deviations and equilibrium questions |
| use one scalar channel with the ordinary chain rule | scalar statistical game, if the remaining laws hold | coordinate and factor attribution |
| fix parameters | an inference problem | adaptation, while input derivatives may remain |
| forget energy and entropy | the underlying model and inversion | any preferred fitted solution |
| forget the inversion | forward prediction, retaining or marginalising latent output as declared | the choice of approximate backward update |
| restrict kernels to deterministic ones | maps on finite sets | stochasticity |
| retain only feasible support | relations on finite sets | probabilities and evidence scores |

Restricting a class of objects, forgetting data and choosing a construction are
different operations. The existence of the proposed category would require identities,
associative composition up to declared equivalences, tensor compatibility and a rule
for how player identities and permissible deviations survive wiring. In particular
two occurrences of one player must not silently become two independent players.
There is no claim here that all rows are functors or that every model embeds in
one universal category.

## 5. From classification to a solver

A useful description rules out invalid plans. Exact finite marginalisation needs
sums, a MAP query needs extremisation, and a Nash claim needs unilateral checks.
A graph can support several queries. Each compiled plan should name the requested
answer, assumptions and failure conditions. See [[Objectives and Owners in Statistical Games]]
and [[Compositional Inference and Optimisation]].

Related: [[Three Senses of Implicit]], [[Factors are Parameterized Statistical Games]],
[[The Implicit Diffusion Factor as a Statistical Game]], [[The Algebraic Factor as a Statistical Game]].
