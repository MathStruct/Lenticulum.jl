#design #derivation #open-problem

> A graph edit changes the problem, the iteration that solves it and the derivatives
> needed for learning. This proposal derives a plan from the wiring and records which
> statements about that plan still hold after an edit. No compiler is implemented here.

> Sources: Hanks et al., *A Compositional Framework for First-Order Optimization*, 2024, Theorem 3.3 and Examples 3.5 and 4.5. Boyd et al., *Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers*, 2011, §3.2 and §7.2, equation (7.9). The proposed plan, examples and experiments are original to this vault.
>
> Bibliography: [[Bibliography#^hanks2024compositional|Hanks et al. 2024]] · [[Bibliography#^boyd2011admm|Boyd et al. 2011]]
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## 1. Start with one edit

A model has already read a paragraph. A new factor links its last pronoun to an
earlier name. We want to fit the link, reuse the old computation and allow the new
evidence to change the reading of the paragraph. Three sets of factors matter.

| set | membership test | example |
|---|---|---|
| trainable | which parameter blocks may change? | only the new link |
| forward | which cached results might change? | every message reached by a changed input |
| backward | which sensitivities affect the requested derivative? | the paths from the link through old beliefs to the loss |

These sets can differ even on a tree. A frozen dictionary can answer a new query.
A frozen parser can transmit a derivative. A trainable link can have zero gradient
if all paths to the loss are detached. Measuring the three sizes separately is
the first experiment, L25.

[[Composing Optimisers]] studies modifiers of an existing update.
[[The Inferencer and the Optimizer]] describes graphs acting on graphs. Here the
question is how to obtain the update itself, together with a checkable statement
about its result, from the pieces of the original graph.

## 2. What composes?

Think of a wiring diagram as an operation with several open graphs as inputs.
Substitution plugs a diagram into one of its boxes. An algebra assigns a meaning
to each diagram consistently with substitution and identity wiring. Hanks et al.
give such algebras for optimisation problems and dynamics, with structure-preserving
maps for particular first-order methods. [AlgebraicOptimization.jl](https://github.com/AlgebraicJulia/AlgebraicOptimization.jl)
is their implementation.

For example, the wiring selects local coordinates $A_i x$. The objective and its
gradient assemble as

$$
E(x)=\sum_i f_i(A_i x),\qquad \nabla E(x)=\sum_i A_i^\top \nabla f_i(A_i x).
$$

The transpose adds contributions when a variable is shared. Rewiring by $x=By$
replaces $A_i$ by $A_iB$. Pulling each derivative back twice gives the same
answer as pulling it back once along the composite. Local minimisers alone lose
the curvature information that determines a shared compromise.

For a proposed Lenticulum plan, keep the query, mathematical assumptions, algorithm,
schedule, numerical stopping rule and dependency records together. Require equivalent
observable answers under regrouping for exact plans. Two elimination orders can have
different costs. For approximate plans record the error of each order separately.
An observed spectral radius near a solution is a diagnostic. Label a bound proved
only on a region with that region and check that the iteration stays inside it.

## 3. Decide what an answer means

| request | candidate plan | required check |
|---|---|---|
| finite marginals | eliminate by summing joint tables | positive evidence mass, joint separator states and normalisation constants |
| finite joint mode | eliminate by minimising summed costs | retained argmin witnesses, ties and feasible support |
| Gaussian marginals | sparse linear solve and selected inverse entries | proper precision on the free space, determinant terms for evidence |
| convex minimum | metric gradient step or two-block consensus | curvature or proximal assumptions below |
| message equilibrium | fixed-point sweep | invariant domain and gain bound on the actual schedule |
| posterior samples | invariant transition kernel | target invariance and a separate mixing argument |

First eliminate tractable interiors, subject to a separator memory budget. A
separator carries a function of its **joint** state. For instance, eliminate $u$
from $E(u,v)=a(v)u^2/2+b(v)$ with $a(v)>0$. Minimising gives $b(v)$.
Integrating the Boltzmann weight gives effective energy
$b(v)+\log a(v)/2-\log(2\pi)/2$. Dropping that determinant changes the branch
weights in [[RQ-009 Calibrated Samples from an Energy in Every Polarity]].

With switches that select Gaussians, the states between two clamps have to go before the switches between them. The last such
state meets all $L$ of these switches, so an elimination that goes by the structure of the graph forms a table of $2^L$ quadratics
in every order. (Coefficients can make the table factorise, for example transitions that do not depend on the state.) The memory budget then decides
between exact elimination and an approximation, not between orders ([[Composition Experiments]] §10).

A convergent message update can still give an incorrect variance. Check RQ006 in
[[Small Adversarial Cases for Relational Models]]. For infeasible evidence report
the contradiction. For unknown convergence report the stopping reason and residual.
Neither a small residual nor a single stable root establishes global optimality.

## 4. A rule for curvature

Assume twice differentiable factors on the full Euclidean space and symmetric
constant bounds $0\preceq M_i\preceq \nabla^2 f_i\preceq L_i$. Pull back and add,

$$
M=\sum_i A_i^\top M_i A_i\preceq \nabla^2 E(x)
\preceq L=\sum_i A_i^\top L_i A_i.
$$

On a clamped slice use the free columns of $A_i$ and include the clamp as a
constant shift. Since $v^\top Mv=\sum_i\|M_i^{1/2}A_i v\|^2$, the nullspace is
the intersection of the local pulled-back nullspaces. The energy
$((x-y)^2+(y-z)^2+(z-1)^2)/2$ has one minimiser $(1,1,1)$ although each term
alone leaves two directions free. Deleting the anchor restores translation symmetry.
In Lean: `ker_pullback`, `ker_stack`, `wired_bounds`, `pullback_comp` and the example in
`lean/Lenticulum/CurvatureWiring.lean`.

If $M\succ0$, then $T(x)=x-L^{-1}\nabla E(x)$ contracts in $\|v\|_L^2=v^\top Lv$
with factor at most

$$
1-\lambda_{\min}(L^{-1/2}ML^{-1/2}).
$$

In scaled coordinates its derivative is symmetric between zero and
$I-L^{-1/2}ML^{-1/2}$. Integrate the derivative on the segment between two
points. This proves the bound for an exact metric solve. In Lean the factor is $1-m$ for any $0<m\le1$
with $mL\preceq\nabla^2E\preceq L$, of which the eigenvalue above is the largest that $M$ certifies
(`metricStep_contracts`). The steps then converge to the only stationary point, the global
minimum (`exists_minimiser`).

**A rate from the factors alone.** If $M_i\succeq c\,L_i$ for every factor with one $c>0$, then $M\succeq cL$, since pulling back and adding
preserve the order. So whenever $L\succ0$ the factor is at most $1-c$, for every wiring, and an edit changes it only
through the smallest $c$ of the factors present. That $L\succ0$ has to be checked again after an edit. One factor with $M_i=0\neq L_i$ makes this test
undecided. Measured in [[Composition Experiments]] §6.

For quadratic factors
with $M=L$ this step already solves the global system. Measure factorisation cost
before claiming an advantage. A cheaper block diagonal upper bound must still
dominate the full Hessian. See [[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]].

## 5. When only local minimisation is easy

Introduce local copies $z_i=A_i x$ and a scaled dual variable $u_i$ per equality.
Group **all** copies into one block and the shared variables into the other.
For fixed $\rho>0$, one scaled consensus ADMM iteration is

$$
\begin{aligned}
z_i^+ &= \arg\min_z f_i(z)+\tfrac{\rho}{2}\|z-A_i x+u_i\|^2,\\
x^+ &= \arg\min_y \sum_i\|A_i y-z_i^+-u_i\|^2,\\
u_i^+ &= u_i+z_i^+-A_i x^+ .
\end{aligned}
$$

The first line is a local MAP query with Gaussian evidence of precision $\rho I$.
For coordinate selections covering every free variable, the second averages the
copies $z_i^++u_i$ at each variable. For a general full-column-rank stack $A$ use
least squares. Track $\|z^+-Ax^+\|$ and $\rho\|A(x^+-x)\|$.

Under proper closed convex objectives, existence of a primal-dual saddle point
and exact subproblem solves, the standard two-block result gives vanishing primal
residual and convergence of objective values to the optimum (Boyd et al. §3.2).
A learned denoiser, a local stationary point or a posterior mean does not by itself
meet the first line. Keep these substitutions in a separate experimental arm. With posterior means both residuals vanished
at a wrong answer that depends on $\rho$ ([[Composition Experiments]] §9).

## 6. Feedback, schedules and edits

Let $T$ map a nonempty complete product domain into itself. Suppose component
distances obey $d_i(Tx,Ty)\le\sum_j K_{ij}d_j(x,y)$ for $K\ge0$. Find $w>0$
and $0\le q<1$ with $Kw\le qw$. Taking the maximum of $d_i/w_i$ proves contraction.
If the spectral radius of $K$ is below one, $w=(I-K)^{-1}\mathbf1$ works by the
nonnegative geometric series. The residual divided by $1-q$ bounds distance to
the unique fixed point in that norm. In Lean: `IsGain.weightedDist_le` and `exists_fixedPoint` in
`lean/Lenticulum/GainBounds.lean`. A witness with $q<1$ exists exactly when the spectral radius of $K$ is
below one (`exists_witness_iff`), so the test loses nothing beyond the step from the map to $K$.

For a sequential sweep, multiply the single-update gain matrices in execution
order. Each retains identity rows for untouched blocks. For parallel updates,
assemble their rows from the same old state. The two maps $(x,y)\mapsto(2y,0)$
and $(x,y)\mapsto(0,2x)$ each square to zero. Their composition has an eigenvalue
four. Individual convergence says little about feedback in different metrics. The product rule and
this example are in Lean too (`isGain_sweep`, `isGain_update`, `nilpotent_pair`). Each map alone has a
witness with rate $1/2$, but no weights serve both below 1.

**One witness for every order.** The product is not needed for a certificate. Let row $i$ of $K$ bound the update of block $i$ alone,
each block having one update, and let $Kw\le qw$ with $q<1$. If all errors satisfy $d_i\le w_i$, an update of block $i$ from the
current state gives at most $(Kw)_i\le qw_i\le w_i$, so the other bounds stay valid. After every block has been
updated once, in any order, all errors are at most $qw_i$. So the witness of flooding certifies each sequential sweep with
the same $q$. The gain matrix of the composed sweep can still certify more, because it sees some cancellations ([[Composition Experiments]] §7).

After a change to a fixed-size gain matrix, keep the old witness and test changed
rows of $Kw\le qw$ if all other rows are provably unchanged (`IsWitness.of_rows`). In the product matrix of a sequential sweep an early edit
can change many later rows; in the matrix of the single updates it changes only the rows of the blocks that read the edit. Extend the witness for new variables
and recheck the domain. If the test fails, try a new witness or regroup the graph.
Failure of a sufficient test leaves convergence undecided.

For a sampler, an analogous bound can act on laws in a complete Wasserstein space.
If the kernel also preserves the intended posterior, contraction controls distance
to that posterior. A kernel that always returns the wrong law contracts perfectly.
This is why the plan must check both claims.

## 7. A policy for incremental training

Start with old parameters frozen. Reuse an incoming message only while its full
dependency set is unchanged. For example, on a tree an old component attached by
a single edge can cache its outgoing cavity message if no evidence, parameters or
wiring inside it changed. Its posterior can still change after the edit. A second
attachment generally needs a joint boundary response.

Use [[L-SPEC-002 Stop Gradient]] for the distinction between `freeze=:all` on
a factor and `detach=true` on an attachment. The latter cuts derivatives both
ways. A finite replay and a derivative of a converged fixed point are different
targets. Compare each with finite differences of the corresponding computation.
Respect the supported combinations in [[gradient_couplings]].

For an exact inner optimum $x^*(\theta)$ of a differentiable unconstrained energy,
the derivative of $E(x^*(\theta),\theta)$ drops the state term by stationarity
along a differentiable solution branch. A separate prediction loss usually keeps
that term. For instance, add a factor producing $u=\theta$ before a frozen map
$y=2u$ and score $y^2/2$. At $\theta=1$ the correct derivative is four. Detaching
the interface gives zero. The optimiser then sees no reason to train the new factor.

The proposed default is to freeze old parameters, retain necessary input derivatives
and cut further paths only with an independence argument or an error budget.
[[RQ-011 Local Gradients After Graph Edits]] gives a test for this last step, and says when the wires to the host can be detached
exactly ([[Composition Experiments]] §11).

## 8. Where to start

1. Compare exact elimination, curvature and gain checks on the same small edited graphs.
   See [[RQ-010 Composing Solver Guarantees]]. I39–I42 are done: [[Composition Experiments]] §6, §7, §9 and §10.
2. Fit one new link at a time with a frozen host. Measure both gradient bias and saved
   work. L25 and L26 are done: [[Composition Experiments]] §11 and §12.
3. Stress invalidation and sampling separately in [[RQ-012 Reusing Guarantees After Graph Edits]]
   (I43 and I44, done: [[Composition Experiments]] §5 and §8). The curvature and gain rules are formalised (V22, see [[Formal Verification in Lean]]).
