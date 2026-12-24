#design #derivation #comparison

> One vector of losses can support a team, a potential game or a conflict. The owners,
> their permitted deviations and the derivatives of their objectives decide which solver
> is justified. This note proposes a classification for Lenticulum.

> Sources: Letcher et al., *Differentiable Game Mechanics*, Lemma 2 and Corollary 3. Ghani et al., *Compositional game theory*, Definition 3. St Clere Smithe & Perin, *AutoBayes*, Definitions 20 and 27. The proposed interface and worked examples are original to this vault.
>
> Bibliography: [[Bibliography#^letcher2019mechanics|Letcher et al. 2019]] · [[Bibliography#^ghani2018compositional|Ghani et al. 2018]] · [[Bibliography#^stclere2025autobayes|St Clere Smithe & Perin 2025]]
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor)

## 1. One model, several questions

A learner exposes two costs $F(x)=((x-1)^2,(x+1)^2)$. A single owner minimising
their sum chooses zero. A positive weighted sum with weights $(3,1)$ selects $1/2$.
The worst cost is smallest at zero. In the coordinatewise Pareto order the entire
interval $[-1,1]$ is efficient. All these queries still have one decision variable.
Giving one player control of each loss leaves unspecified who may change $x$.

Keep these objects separate.

| object | example | what it supplies |
|---|---|---|
| signed residual | $Ax-b$ | direction of correction and a Jacobian |
| scalar point cost | $\|Ax-b\|^2/2$ | preference after choosing a metric |
| graded energy | one channel per factor or term | attribution before aggregation |
| ordered objective | costs under a cone order | dominance and potentially incomparable answers |
| loss distribution | cost under uncertain outcomes | the joint tail needed for a risk criterion |
| owned scalarisations | a loss for each owner together with their decision blocks | incentives for changes they can actually make |

A residual norm squared is convex but generally fails to be monotone under the
coordinate order on signed residuals. A scalar objective can still have a gradient
and Hessian. It does not uniquely determine the original residual representation.
See [[Scalar and Multivariate Energy]] and [[RQ-007 Risk Scalarisations and Local Decomposition]].

## 2. Add ownership

For a fixed query take a vector loss $\mathbf F(\theta)$ after inference. Start with
a product of independently changeable blocks $\theta_i$ and losses to minimise,

$$
J_i(\theta)=\sigma_i(\mathbf F(\theta)),\qquad
g_i(\theta)=\nabla_{\theta_i}J_i(\theta).
$$

If the scalarisations are linear, write $J=W\mathbf F$. Rows of $W$ express
preferences. A separate assignment says who controls each block. Signed payoffs
can require a larger space than positive scalarisations on a cone. In particular
one cannot silently negate a monotone cost and call the result another positive
scalarisation on the same cone.

P16 in [[Backlog P The Three Paths]] and G5–G11 in [[Backlog G Decisions, Control and Games]] concern proposed
extensions. The choice of observed information, allowed deviations and timing is
additional data. A Bayesian lens sends an inferred belief backwards. An open game
also asks what a strategy could gain by changing given a continuation. A cotangent
alone cannot answer this for a discrete action.

## 3. Restrictions on the owners

| structure | condition | example or consequence |
|---|---|---|
| single owner | one decision maker | ordinary supervised learning |
| identical interests | all $J_i$ coincide | distributed fitting of one loss |
| exact potential | $g_i=\nabla_i\Phi$ | owners can disagree about terms they cannot influence |
| weighted potential | $g_i=w_i\nabla_i\Phi$ for constant $w_i>0$ | block scaling of a common gradient |
| two-player zero-sum | $J_1+J_2=0$ | classical minimax GAN, robust minimax control |
| general sum | no agreement imposed | independent agent rewards |
| hierarchical | a leader anticipates a specified follower response | bilevel hyperparameter selection |
| epistemic | decisions condition on types or beliefs over strategies | opponent modelling and higher-order beliefs |

The first potential conditions are nested for a fixed player set. Zero-sum can
overlap them, for example when $J_1=x^2-y^2=-J_2$ with owners $x,y$. The joint
field is $(2x,2y)$. The timing and information rows are independent choices.
A pair of different losses alone does not establish a leader and follower.

For a contrasting example let $J_1=(x-1)^2+y^2$ and $J_2=(y-x)^2$.
Simultaneous best responses give $(1,1)$. A leader choosing $x$ first anticipates
$y=x$ and minimises $(x-1)^2+x^2$, giving $(1/2,1/2)$. Both use the same losses.

## 4. A differential test for choosing methods

Assume twice continuously differentiable losses on an open convex product domain.
Use total derivatives through the chosen smooth inference branch. Write

$$
Dg=S+A,\qquad S=(Dg+Dg^\top)/2,\qquad A=(Dg-Dg^\top)/2.
$$

| global hypothesis | consequence | next check |
|---|---|---|
| $A=0$ | a potential exists | convexity, coercivity and constraints |
| $D^{-1}Dg$ symmetric for a fixed positive block scaling $D=\operatorname{diag}(w_i I)$ | weighted potential | consistency of weights around loops |
| $S\succeq0$ | monotone field by integration along segments | feasible set, Lipschitz bound and existence of a solution |
| $S\succeq\mu I$ with $\mu>0$ | strong monotonicity | choose a step using a global Lipschitz bound |
| $S=0$ | skew differential, called Hamiltonian in differentiable game mechanics | check rotation and whether an equilibrium exists |

These are sufficient structure tests for planning. A sampled Jacobian describes a
point. An arbitrary stop-gradient rule can change the field being classified.
For a shared variable or joint feasibility constraint, first define what deviations
are allowed. With independent convex feasible sets and own-action convex costs,
the variational inequality for $g$ is equivalent to Nash optimality. Without
own-action convexity a zero of $g$ can even be a maximum.

**A potential hidden behind different losses.** For
$J_1=x^2+xy+3y^2$ and $J_2=y^2+xy+5x^2$,
$g=(2x+y,x+2y)$ derives from $\Phi=x^2+xy+y^2$. The Hessian has eigenvalues one
and three. This is a legitimate reduction to convex minimisation.

**A monotone game without a potential.** With $J_1=xy=-J_2$,
$g=(y,-x)$. A simultaneous descent step multiplies squared distance to zero by
$1+\eta^2$. An extragradient step $z^+=z-\eta g(z-\eta g(z))$ instead multiplies
it by $1-\eta^2+\eta^4$, strictly below one for $0<\eta<1$. Neither player has a
nonzero own-action Hessian. The difference comes from the coupling.

**A strongly monotone game.** Add $\mu x^2/2$ to the first cost and $\mu y^2/2$
to the second. The new field has $S=\mu I$ while retaining the rotation. More
generally for a $\mu$-strongly monotone, $L$-Lipschitz field the projected forward
step on a nonempty closed convex set contracts with factor at most
$\sqrt{1-2\eta\mu+\eta^2 L^2}$ when $0<\eta<2\mu/L^2$. Expand the squared distance
before projection and use nonexpansiveness (in Lean: `projectedStep_contracts` and
`exists_equilibrium` in `lean/Lenticulum/ProjectedStep.lean`). This supplies a solver guarantee
without constructing a common scalar objective.

## 5. What can disappear under composition?

- Adding costs with the same owners and compatible block scalings preserves a
  weighted potential. Shared owners with incompatible scalings can obstruct it.
  See [[RQ-013 Potential Games Under Wiring]].
- A nonlinear scalarisation may change a preferred action when applied before
  expectation. See [[RQ-015 Scalarisation Under Composition]].
- An omitted response derivative may change a strategic problem even if its forward
  answers stay fixed. See [[RQ-011 Local Gradients After Graph Edits]].
- A candidate solver must establish the requested solution concept. See
  [[RQ-016 Choosing Solvers for Owned Objectives]].

Related: [[Which Category Does a Learner Belong To]], [[The Two-Part Diagram]],
[[GANs as Two Factors]], [[Compositional Inference and Optimisation]].
