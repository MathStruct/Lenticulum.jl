#open-problem #derivation

> **Status: open (2026-12-22).** Area: implicit differentiation and incremental learning.
> Can we choose the smallest backward computation that keeps the update of a new factor
> within a specified error?

> Sources: original to this vault. Related: [[RQ-003 When Local Gradients Are Exact]], [[L-SPEC-002 Stop Gradient]], [[Compositional Inference and Optimisation]] §7, [[Exchanging Beliefs Between Frozen Models]].

## Question

Insert a trainable factor with parameters $\theta$ into a frozen host. Keep the
forward query intact. Which old attachments can be detached exactly, and when can
one bound the bias from cutting more? A useful test should cost less than computing
a full gradient on every edit.

## Setting

On a differentiable branch let $m=T(m,\theta)$ be the converged messages. Write
$J=D_m T$, $B=D_\theta T$, $g=\nabla_m\ell$ for a scalar loss $\ell(m,\theta)$.
Assume $I-J$ invertible. Differentiating the equilibrium gives

$$
(I-J^\top)\lambda=g,\qquad
\nabla_\theta\ell_{\rm total}=\partial_\theta\ell+B^\top\lambda .
$$

Frozen parameters do not occur in $\theta$. Their factors can still contribute
to $J$. Compare derivatives at the same equilibrium, with the same direct loss
term. A detached finite replay has its own target and cannot be substituted into
this formula without checking its residual.

## What is known

**A sufficient test, derived here.** Embed a candidate adjoint $\hat\lambda$ into
the full state, filling omitted coordinates with zero. Compute its residual against
the original equation, $r=g-(I-J^\top)\hat\lambda$. In a Euclidean norm with
$\|J\|_2\le q<1$, the geometric series gives

$$
\|B^\top(\lambda-\hat\lambda)\|_2
\le \|B\|_2\,\|r\|_2/(1-q).
$$

If the cut also changes $B$ to $\hat B$, add
$\|(B-\hat B)^\top\hat\lambda\|_2$. A missing direct term costs its own error.
For a non-Euclidean contraction use the corresponding dual norm for adjoints.
A spectral radius alone does not give the Euclidean bound.

**A local version.** Partition messages into Euclidean blocks. Let
$K_{ij}\ge\|J_{ij}\|_2$, $b_i\ge\|B_i\|_2$ and $s_i=\|r_i\|_2$.
For spectral radius below one, the block error vector satisfies
$e\le s+K^\top e$, hence

$$
\|B^\top(\lambda-\hat\lambda)\|_2
\le b^\top(I-K^\top)^{-1}s.
$$

Any nonnegative $v$ with $v\ge b+Kv$ gives the upper bound $v^\top s$ without inverting $I-K$, and
without any assumption on the spectral radius of $K$ (added 2026-12-25). It takes one line: with $e\ge0$,
$b^\top e\le(v-Kv)^\top e=v^\top(e-K^\top e)\le v^\top s$. The inequality for $v$ is the whole certificate, provided the
adjoint equation has a solution. If the radius is below one, $v\ge(I-K)^{-1}b$ by iteration, so the bound above is the best of this kind. Reuse $v$ while its inequality remains
valid. The residual includes incoming effects on the first omitted blocks.
Computing it solely inside the retained region can incorrectly give zero.
When the retained equations are solved exactly and $g$ vanishes outside, only
the omitted neighbours of the retained adjoint can have nonzero residual.

**Sanity check.** Let $u=\theta$, $y=2u$, $\ell=y^2/2$ at $\theta=1$.
Order the simultaneous state as $(u,y)$. Then $K_{21}=2$ is the only nonzero
entry, $b=(1,0)$ and $g=(0,2)$. Keeping only $\hat\lambda=(0,2)$ gives
$s=(4,0)$ and $v=(1,2)$. The bound is four, exactly the lost gradient, although
the Euclidean norm of $J$ exceeds one. A component with no directed path from
the active parameter to the loss contributes zero in this linearisation.

In Lean (`lean/Lenticulum/AdjointCertificates.lean`): the two bounds (`adjoint_error`, `gradient_error` with a changed $B$; `block_certificate`, with `block_error` for the step from the equation to the blocks) and
the numbers of this example (`doubler`). Not in Lean: that $I-J$ is invertible, the formula with $(I-K^\top)^{-1}$, and everything below.

**When the wires to the host can be detached.** Let $f$ be the new factor. Assume that $\theta$ occurs in $f$ only, that the evidence and all other parameters are fixed, and that the loss
depends on $\theta$ only through the belief of one readout variable: there is no direct term $\partial_\theta\ell$ and no other path. On a **tree**, a message into $f$ is computed from the subtree behind its wire,
which does not contain $f$, so it does not depend on $\theta$. Hence only the messages on the path from $f$ to the readout carry a derivative.

- If the readout lies behind a wire of $f$ that is not cut, detaching the other wires of $f$ is exact. This is the case of a new leaf read at the leaf.
- If the readout lies behind the cut wire, the detached gradient is 0, whatever the right one is. A direct term survives the cut: with $\ell=y^2/2+\theta$ in the doubler above, it gives 1.

With a loop through $f$ the messages into $f$ can depend on $\theta$, and then the first item need not hold. Take $x,y$ with unit priors and two links of unit variance, $y=x+\varepsilon$ and the new $y=x+\theta+\varepsilon'$. Read at $y$, the
derivative of the mean is $1/5$; with the wire of the new link to $x$ cut it is $0.2764$.

**For the free energy** no path is needed: at a fixed point the derivative at fixed beliefs is the full one ([[LP-020 The fixed-message parameter gradient is not the free-energy gradient]]), so all wires of $f$ can be
detached, on a tree and in a loop. This uses that the beliefs are a stationary point of the same Bethe free energy, on a branch that is differentiable in $\theta$, and that the set of admissible beliefs does not move with
$\theta$. A hard constraint $x=\theta$ violates the last condition: the belief at one $\theta$ is not admissible at another, so there is no derivative at fixed beliefs. In a loop the result is in general not the gradient of $-\log p$.

[[Composition Experiments]] §11 checks these on one chain with three edits and on the loop above; the direct term and the hard constraint are not in the script.

## What would count as an answer

Construct a cut selection procedure that meets tolerance $\epsilon$ and accounts
for the cost of checking it. Compare with the smallest valid cut by enumeration
on tiny graphs. Test whether a weighted residual can guide expansion on larger
ones. If the bound is unavailable, fall back to a full backward pass or label
the approximation unverified. A small gradient error alone does not ensure the
outer optimisation reaches the global optimum.

## Why it matters here

A frozen component may be compressed exactly. For example, an old quadratic
interior with private variable $u$ and boundary $x$ has energy
$((u-x)^2+u^2)/2$. Its minimiser is $u=x/2$ and its reduced energy is $x^2/4$.
Cache the boundary curvature $1/2$. Add $(x-\theta)^2/2$ and obtain
$x^*=2\theta/3$ with derivative $2/3$. Reusing a stale value of $u$ instead
would give derivative $1/2$ for the resulting conditional minimisation. A cached
response can retain sensitivity even when all original parameters are frozen.

## Leads

L25 and L26 are done ([[Composition Experiments]] §11, §12). On scalar Gaussian graphs the weighted residual guides the expansion
well, and the bound held in every case, up to rounding; its certificate pays only when it is shared by several gradients. Open: other factor types, vector messages and wall time in the library. Separate gradient errors due to
stopping inference early, cutting paths and switching between solution branches.
Measure wall time, touched blocks and memory including certificate maintenance.
