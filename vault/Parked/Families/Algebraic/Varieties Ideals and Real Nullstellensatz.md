#model #derivation

> The minimum algebra needed, and the three places where working over $\mathbb{R}$ — which
> we must — breaks the textbook complex picture.

> Sources: original to this vault (design and analysis; no single paper).
> tests: `tools/check_parked.py` (selected mathematical examples only)

## Ideals and varieties

For $S \subseteq k[x_1,\ldots,x_N]$, the **variety** is
$$
V(S) = \{x \in k^N : f(x) = 0 \ \ \forall f \in S\}
$$
For $X \subseteq k^N$, the **vanishing ideal** is
$$
I(X) = \{f : f(x) = 0 \ \ \forall x \in X\}
$$

$I(X)$ is always an ideal, and always **radical** ($f^n \in I \Rightarrow f \in I$). The two
operations are almost inverse:

$$
V(I(X)) = \overline{X}^{\,\text{Zar}}, \qquad I(V(J)) = ?
$$

Over an algebraically closed field, **Hilbert's Nullstellensatz** answers the second:
$I(V(J)) = \sqrt{J}$. That is the clean correspondence
$\{\text{radical ideals}\} \leftrightarrow \{\text{varieties}\}$ that makes algebraic
geometry work.

## Problem 1: we are over $\mathbb{R}$, and $\mathbb{R}$ is not closed

Hilbert's Nullstellensatz **fails** over $\mathbb{R}$. The standard witness:

$$
J = \langle x^2 + y^2 \rangle \subset \mathbb{R}[x,y], \qquad V_{\mathbb{R}}(J) = \{(0,0)\}, \qquad I(V_{\mathbb{R}}(J)) = \langle x, y\rangle \neq \sqrt{J} = J
$$

A *curve* over $\mathbb{C}$ has a *single real point*. The correct statement is the **Real
Nullstellensatz** (Dubois, Risler, Stengle):

$$
I(V_{\mathbb{R}}(J)) \;=\; \sqrt[\mathbb{R}]{J} \;:=\; \Bigl\{f : f^{2n} + \textstyle\sum_i \sigma_i^2 \in J \text{ for some } n, \ \sigma_i \in \mathbb{R}[x]\Bigr\}
$$

the **real radical**. Two consequences for us, both bad:

- **Real dimension can collapse.** The learned $V_{\mathbb{C}}(r_\Theta)$ may be a nice
  $(N-k)$-dimensional variety while $V_{\mathbb{R}}(r_\Theta)$ is a point, or empty. Nothing in
  the [[Fitting is a Nullspace Problem|fitting procedure]] prevents this: the fit only sees
  the data points, and is free to return an ideal whose real locus is barely bigger than
  the training set.
- **Real radicals are much harder to compute** than radicals. Where a complex problem needs
  a Gröbner basis, the real problem needs real quantifier elimination or a
  Positivstellensatz certificate, and the complexity gap is large.

> [!warning] This is a genuine, unsolved-in-practice gap
> There is no known cheap regulariser that globally guarantees the learned ideal's *real* locus is
> well-behaved across unseen queries. Finite-sample residuals constrain the locus at the training
> points, and full Jacobian rank at a real root $x_0 \in V_{\mathbb{R}}(r_\Theta)$ guarantees
> local real dimension $N-k$ near $x_0$ by the real implicit function theorem, but neither
> globally certifies nonemptiness or rules out dimension collapse and spurious components on
> unseen fibres. See [[Open Problems in Algebraic Implicit Learning]] §"Which real answers survive approximation?".

## Problem 2: a variety does not determine its equations

$V(f) = V(f^2)$ as sets, but $\langle f \rangle \neq \langle f^2\rangle$. More importantly,
if $\Theta$ and $\Theta'$ have the same **row space**, then $r_\Theta$ and $r_{\Theta'}$ cut
out the same variety and have the same ideal-in-degree-$d$. So the parameter is identified
only up to $GL_k$ acting on the left.

That is not a nuisance to be regularised away — it is the statement that the parameter lives
on a Grassmannian. See [[The Parameter is a Grassmannian]].

## Problem 3: singularities

A rank test on the supplied equations tests their regularity. At a smooth point of codimension $c$, generators of the local vanishing ideal have differential rank $c$. For a reduced complete intersection with $k=c$ local generators this gives the familiar test. Arbitrary residual lists need not satisfy these hypotheses.

For $r=y^2$ the zero set is a line and $Dr=0$ everywhere on it. For $r=y^2-x^3$ the origin is a cusp. For $r=x^2+y^2-1$ the circle is smooth even where $r_y=0$. These cases require different responses. A singular point still has a Zariski tangent space, possibly larger than the local dimension.

There is no general reason for a fitted system to be generically singular. For instance the singular quadrics form a proper discriminant in the space of projective quadrics, since singularity means that the symmetric coefficient matrix has zero determinant. A particular fit needs a separate check. See [[Regular Branches Under Approximation]].

## Positivstellensatz — the constructive route back

Stengle's Positivstellensatz gives certificates for semialgebraic infeasibility. For polynomial optimisation the usual moment–SOS convergence argument via Putinar requires an Archimedean quadratic module, for instance by including a valid ball bound. On a nonempty compact feasible set with this hypothesis the lower bounds converge to the minimum. Finite termination and extraction of all minimisers require more. On an unbounded domain even attainment can fail ([[Inference as Root Finding]]). The dense moment matrix at order $\rho$ has size $\binom{N+\rho}{\rho}$.

## What to remember

| complex textbook | our situation |
|---|---|
| $I(V(J)) = \sqrt{J}$ | $I(V_{\mathbb{R}}(J)) = \sqrt[\mathbb{R}]{J}$, much harder |
| complex dimension | check the dimension of the real locus separately |
| smooth generic hypersurface | check the fitted equations and each projection |
| ideal and zero locus | row equivalence is only one source of redundancy |

Related: [[The Veronese Parametrisation]], [[The Parameter is a Grassmannian]], [[Open Problems in Algebraic Implicit Learning]]
