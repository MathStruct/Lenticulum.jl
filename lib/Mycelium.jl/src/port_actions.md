#implementation

> A factor declares how a group acts on each of its ports (`PortAction`), and `check_equivariance` compares the declarations of the
> factors that meet in a graph and tests them on the factors' own residuals and messages. The report is that of `check_composition`, in which a missing declaration is `:unknown`. Feature F77.

> Sources: original to this vault (F77); the theory is [[Invariant Relations and Equivariant Queries]]. code: `lib/Mycelium.jl/src/port_actions.jl`; tests: `lib/Mycelium.jl/test/port_actions.jl`, `lib/Lenticulum.jl/test/port_actions.jl`. The pattern and the report: [[provenance]]; the statuses: [[checks]].
>
> Theory (CT-ML wiki): [Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Functor)

## Design

**An action** of a group $G$ on a port with points $x\in\mathbb R^n$ is here a linear representation: an invertible matrix $M(g)$ for each $g$, with

$$
M(e)=I,\qquad M(gh)=M(g)M(h),\qquad M(g^{-1})M(g)=I.
$$

Every port has its own. The **trivial action** $M(g)=I$ is a declaration like any other (the mass in $F=ma$), and is not the same as no declaration. The group elements are values with Julia's `one`, `*` and `inv`, in most cases matrices.

| on | $g$ acts by |
|---|---|
| a point $x$, a clamp | $M(g)x$ |
| a residual $r\in\mathbb R^m$ | $\rho(g)r$, a representation of its own, declared for the factor |
| a Gaussian with moments | $(\mu,\Sigma)\mapsto(M\mu,\;M\Sigma M^\top)$ |
| a Gaussian in precision form | $(\eta,\Lambda)\mapsto(M^{-\top}\eta,\;M^{-\top}\Lambda M^{-1})$ |
| an extended Gaussian | its flat directions become $M\operatorname{span}(D)$, the rest as by moments |
| no information | nothing |

The precision form needs no covariance: a direction $v$ with $\Lambda v=0$ goes to $Mv$, and $M^{-\top}\Lambda M^{-1}Mv=0$. So a likelihood that is flat in some directions is moved with them. A message is a function of $x$ and is moved as $f\mapsto f\circ M^{-1}$. A density gets the further factor $|\det M|^{-1}$, which is constant in $x$ and is not in $(\eta,\Lambda)$.
For an action that does not preserve volume the free energy therefore shifts by a constant, which nothing here reports.

**Invariant relation, equivariant update.** These are two claims, and the report keeps them apart.

- The *relation* is invariant if $r(M_xx,M_yy)=\rho(g)\,r(x,y)$: then the zero set is mapped to itself, since $\rho(g)$ is invertible. This is sufficient, not necessary. It reads the residual and says nothing about the noise or the solver.
- The *update* is equivariant if the message computed from moved inputs is the moved message, for every channel the factor sends to. This is a property of the code that computes messages.

Neither implies the other in general. With a residual $y-Ax$ that is equivariant and a noise $Q$ that is not, $\rho Q\rho^\top\ne Q$, the relation passes and the update fails. So does a nonlinear factor that places sigma points along the columns of a Cholesky factor: the function can be equivariant while the approximation is not.

**In a graph.** Let every variable have one action, shared by all its edges, and every factor an equivariant update. The product of messages commutes with $f\mapsto f\circ M^{-1}$, so by induction over the tasks every message of a schedule, on a tree or a cycle, moves with the initial messages and the evidence. This is the wiring proposition of [[Invariant Relations and Equivariant Queries]] for messages instead of sets. The evidence has to move too:
a data factor with a fixed value $y$ has an equivariant update only under the elements that fix $y$, and the check says so.

**What is not declared is `:unknown`.** No check is verified because of a missing declaration, and a declaration that is present is tested at the given group elements and at random inputs. That can refute a symmetry and cannot prove one; each verified check names this as its assumption.

**An unsupported reverse message is refused.** An edge that is `Bidirectional` says that the factor also sends on it. If the factor does not support that direction, the check throws a `PolarityError` instead of leaving the direction out of an otherwise verified report.
