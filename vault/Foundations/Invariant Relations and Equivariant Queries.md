#derivation #theorem

> Rotate a force and the acceleration rotates with it. Ask instead for the mass and the answer stays fixed. Both statements follow from one symmetry of the set of admissible triples. A solver that picks one admissible triple can still break that symmetry.

> Sources: original derivations below. See [[Geometric Deep Learning and Physical Laws]] for the distinction between symmetry and conservation. Existing code: `lib/AlgebraicFactors.jl/src/grassmann.jl` and [[orbits]]. The general interfaces below are proposals.
> tests: `tools/check_parked.py` (`test_invariant_relations_and_equivariance`: $F=ma$ query partitions, sign-flip $\delta$-tube fibre error, Stiefel vertical velocity vs Grassmann projection, $SE(3)$ registration invariance and collinear stabilizer, `RQ-031` step-defect recurrence, and F84 frequency conjugacy vs trace separation).
> Theory (CT-ML wiki): [Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Functor) · [Dagger Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Dagger-Category)

## From a map to a relation

Let a group $G$ act on sets $X,Y$ on the left. On pairs use the diagonal action $g(x,y)=(gx,gy)$. Each component can carry a different action, including the trivial one. Hold the learned parameters fixed throughout. Transforming the parameters as well would compare different predictors.

> [!theorem] Graph theorem
> A map $f:X\to Y$ is equivariant exactly when its graph $\Gamma_f$ is invariant as a set.
^thm-graph

> [!proof]
> The image of $(x,f(x))$ belongs to the graph exactly when $gf(x)=f(gx)$. Apply this for every $x,g$. Using $g^{-1}$ gives equality of sets from inclusion. No metric, topology or Lie structure enters.

The elements of the graph need not be fixed. For any relation $R$, writing $R[x]=\{y:(x,y)\in R\}$, the same argument gives

$$
gR=R\quad(\forall g)
\iff R[gx]=gR[x]\quad(\forall g,x).
$$

This includes empty fibres. For $F=ma$ with $m>0$ the action is $(F,m,a)\mapsto(QF,m,Qa)$ for a rotation $Q$. At $F=a=0$ every positive mass works. At $a=0$ and $F\ne0$ none does.

## What survives wiring and changing the question?

> [!proposition] Equivariance under wiring and query partitions
> Give each variable one action, shared by every incident factor. If each local relation is invariant, then for any partition into evidence $x$, requested variables $y$ and hidden variables $z$, the answer
> $$
> A(x)=\{y:\exists z,\ \forall a,\ (x,y,z)_{\partial a}\in R_a\}
> $$
> satisfies $A(gx)=gA(x)$. Here $\partial a$ lists the ports of factor $a$.
^prop-wiring

> [!proof]
> Transform one common witness $z$ to $gz$. Restriction to ports commutes with the action, so every factor accepts the transformed tuple. Apply the inverse to prove the reverse inclusion. This also proves closure under intersection, products and relational composition. Swapping two ports commutes with their reordered actions, giving closure under converse.

Thus equivariant maps embed faithfully by their graphs into invariant relations. The identity graph is the diagonal and the unique intermediate witness in graph composition is $f(x)$, so $\Gamma_h\circ\Gamma_f=\Gamma_{h\circ f}$. The image on arrows consists exactly of total single-valued relations. This is the internal relation construction in $G$-sets: subobjects of $X\times Y$ are invariant subsets, and projecting the set of matching triples gives the composite.

**Evidence matters.** A fixed extra clamp $c$ leaves only the guaranteed symmetry $G_c=\{g:gc=c\}$. To test the full group, transform $c$ too. If an action permutes ports across the query boundary, compare the correspondingly permuted queries. A mathematical converse does not implement a reverse message.

## Energies, residuals and laws

For invariant local energies their sum $E$ is invariant. With well-defined extended values put $V(x,y)=\inf_z E(x,y,z)$. Substituting $z'=gz$ in the infimum gives $V(gx,gy)=V(x,y)$. Hence

$$
\operatorname*{argmin}_{y'} V(gx,y')
=g\operatorname*{argmin}_y V(x,y).
$$

Indeed the bijection preserves every pairwise energy comparison. A singleton yields an equivariant map. To identify minimizers of $V$ with projections of joint minimizers one also needs attainment in $z$ at the minimizing $y$. For $E(y,z)=y^2+e^z$, $V$ has a minimum at zero but the joint problem has none.

Conversely, an isometric action on a metric output space gives the invariant energy $d(y,f(x))^2/2$ for every equivariant $f$, by preservation of distance. Its unique minimizer is $f(x)$. Squared distance need not be smooth everywhere. Without a metric, the indicator cost zero on an invariant relation and one outside still represents its **zero set**. On an empty fibre every candidate minimizes that cost.

An equivariant residual $r(gx,gy)=\rho(g)r(x,y)$ for a linear representation has invariant zeros since $\rho(g)$ is invertible. A squared norm additionally needs norm preservation on the residual range for invariance. Under simultaneous positive scaling, $r=y-x$ scales and its square scales quadratically, yet the diagonal remains invariant. Even residual equivariance is unnecessary: $e^x(y-x)$ has the same zeros but no fixed scalar transformation law under scaling by two.

For a differentiable invariant energy under isometries, differentiating $E\circ g=E$ gives $dE_{gp}Dg_p=dE_p$. Pairing with arbitrary tangent vectors and using the metric gives $\nabla E(gp)=Dg_p\nabla E(p)$. Without isometry the covector identity still holds.

**Probability needs a measure.** Suppose $G$ acts by measurable bijections, $V$ is $G$-invariant, and $K_x(dy)\propto e^{-V(x,y)}\mu(dy)$ with $G$-invariant base measure $\mu$ and finite positive normalizers. Changing variables in numerator and denominator gives $K_{gx}(gB)=K_x(B)$ for measurable $B$. The same substitution works for integrating hidden variables with invariant measure. On $\{-1,1\}$ with sign flips, zero energy and base masses $1,2$, the resulting probabilities differ. For singular constraints see [[Residual Measures and Branch Weights]]. An unbounded translation orbit with constant density against Lebesgue measure cannot be normalized.

## Approximating a relation or its answers?

Let $P$ be a compact metric configuration space with an isometric action, and $R$ a nonempty closed invariant subset. The distance $D(p)=\inf_{q\in R}d(p,q)$ is invariant by substitution and 1-Lipschitz by the triangle inequality. Its zeros are exactly $R$ by closedness. If a continuous learner $u$ approximates $D$ uniformly within $\delta$, then

$$
R\subseteq\{u\le\delta\}\subseteq\{D\le 2\delta\}.
$$

Both inclusions follow by adding the error bound once. Thus the sublevel set is within Hausdorff distance $2\delta$ of $R$. For finite $G$, replacing $u$ by the mean of $u(gp)$ over $g$ gives exact invariance by reindexing and preserves the bound by averaging errors (for a compact Lie group, integration against normalized Haar measure plays the same role). This is a conditional approximation result. It gives no network size bound.

Even exact symmetry and convergence of graphs need not give uniform convergence of answers. On $[-1,1]\times\{-1,1\}$ with the Euclidean metric, take the invariant relation $xy\ge0$ under simultaneous sign flip. Its $\delta$-tube adds the answer $-1$ at $x=\delta/2$ for $0<\delta<1$, since $(0,-1)$ is admissible. The fibre error stays two. Compare [[RQ-017 Uniform Answers Under Composition]] and [[RQ-023 Approximating Orbits with Finite Learners]].

## When a point answer is impossible

> [!proposition] Selection criterion
> Assuming choice, an invariant relation admits an equivariant set-theoretic selector exactly when each input orbit has a representative $x$ with some $y\in R[x]$ fixed by all of $G_x$.
^prop-selector

> [!proof]
> Necessity follows from $hf(x)=f(hx)=f(x)$ for $h\in G_x$. Conversely choose such a pair on each orbit and put $f(gx)=gy$. If $gx=g'x$ then $g'^{-1}g\in G_x$, so both definitions agree. Invariance gives membership and the group law gives equivariance. This proves neither continuity nor measurability.

For $SO(n)$, $n\ge2$, take scalar $s$ fixed and $E(s,y)=(\|y\|^2-s)^2$. At $s>0$ the minimizers form a sphere. Every nonzero vector moves under some rotation, ruling out a deterministic equivariant minimizer. Uniform surface probability works. Its mean is zero by symmetry and fails the constraint. A solver started at zero also sees zero gradient there. Report feasibility separately from equivariance. (For the Lean formalisation of orbit collapse and tilt sensitivity on $\tfrac14(\|h\|^2-b)^2$, see [[RQ-023 Approximating Orbits with Finite Learners]] and [[RQ-024 Gradients Across Symmetry Changes]].)

At a critical point $p$ of a smooth invariant energy, every tangent to the Lie group orbit lies in the Hessian kernel. Indeed the orbit consists of critical points by the differential identity. Differentiate the vanishing differential along an orbit curve. With evidence fixed use only its stabilizer. Equality of kernel and orbit tangent is an extra hypothesis: at $s=0,y=0$ the Hessian vanishes while the orbit is a point. See [[Morse-Bott Critical Manifolds]] and [[Implicit Differentiation Modulo Latent Symmetries]].

## Three distinct design decisions

1. **State geometry.** In the repository's row convention, a Stiefel frame satisfies $\Theta\Theta^\top=I_k$. A Grassmann point identifies $\Theta$ and $U\Theta$ for $U\in O(k)$, since two orthonormal bases of the same plane differ by an orthogonal matrix. Differentiation gives $H\Theta^\top+\Theta H^\top=0$. A vertical velocity $\Omega\Theta$ for skew $\Omega$ satisfies this, yet the existing horizontal projection $H-(H\Theta^\top)\Theta$ kills it. A frame learner must retain these directions. Separate parameter updates from beliefs on a manifold, including their base points and measures.
2. **Symmetry.** Specify the action on each port and the induced pushforward on beliefs. A vector may carry rotations while living in Euclidean space. Quotienting out an internal frame change is appropriate only when the observable ignores it. A physical output that rotates with the input must retain that information.
3. **Relation.** For a left action of a group $G$ on a set $X$, the action relation $y=hx$ on $G\times X\times X$ is invariant under $(h,x,y)\mapsto(aha^{-1},ax,ay)$ for $a\in G$, since $(aha^{-1})(ax)=a(hx)$. If $h_0x=y$, all transformations $h\in G$ solving the query form the left coset $h_0G_x$, by multiplying by $h_0^{-1}$. A group product, inverse or action can therefore be queried without assuming a unique inverse pose.

For a graph of frames, let $h_{ji}$ map frame $i$ to $j$. Under independent frame changes $a_i$, use $h'_{ji}=a_jh_{ji}a_i^{-1}$. In any path product adjacent inverse pairs cancel. A closed path based at $i$ therefore changes by conjugation by $a_i$, preserving the identity constraint. A particular matrix entry need not survive. This distinguishes a local gauge change from applying one common rotation.

### Registration as a test

For ordered point pairs fit a rigid motion $h=(R,t)\in SE(3)$ by minimizing

$$
E(h,X,Y)=\sum_i\|Rx_i+t-y_i\|^2.
$$

Change source and target frames independently by $a,b\in SE(3)$. Send $(h,X,Y)$ to $(bha^{-1},aX,bY)$. The predicted and observed points both acquire $b$, preserving distances. Three noncollinear exact pairs determine at most one proper motion: the relative motion fixes two independent differences, hence their cross product, and fixing one point removes translation. Collinear data with two distinct points retain rotations about the line. Compare transformed solution sets there, not the angles returned by two SVDs.

See [[RQ-031 Equivariance of Approximate Queries]] and [[Backlog F Families]] F77–F85 for the proposed checks and implementation order.
