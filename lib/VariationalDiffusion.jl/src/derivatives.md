#implementation #definition #example

> "The gradient through inference" can be the derivative of four different functions: one branch of answers, a truncated iteration, an expectation over several
> answers, an observable of an orbit. `implicit_gradient` makes the caller name one, returns the value that was differentiated, and refuses
> where the named derivative does not exist or a selection changes.

> Sources: original to this vault (L36, [[LP-127 Production readiness and compositional learning]]); the observable is that of [[Observable Derivatives at Constant Rank]] §3 and §7; the branch that of [[Backpropagation through Implicit Inference]] §2; the weights those of [[implicit]] §5. code: `derivatives.jl`; tests: `lib/VariationalDiffusion.jl/test/l36_derivative_policies.jl`, `l36_review.jl` (the findings of [[LP-133 Review of the derivative policies]]).

## 1. Four derivatives

A query $q=(z_0,\rho,\theta)$ has the residual $r(z;q)$ on its free coordinates, answers $z_1,z_2,\dots$ (stable roots) and a loss $\ell$ on the state.

| policy | the function of $q$ that is differentiated | exists where |
|---|---|---|
| `BranchDerivative()` | $\ell(z^\star(q))$, with $z^\star$ the smooth branch of roots through the given answer | $J_{FF}$ is regular at the answer |
| `BranchDerivative(select = …)` | $\ell(z_{k(q)}(q))$, with $k(q)$ the answer of lowest energy or of lowest loss | also, no other answer ties with the selected one |
| `UnrolledDerivative(K; step)` | $\ell(z_K(q))$, $z_{k+1}=z_k-s\,r(z_k;q)$ from a fixed $z_{\text{start}}$ | always, if $r$ is smooth and the iteration stays finite |
| `ExpectationDerivative()` | $\bar\ell(q)=\sum_k w_k(q)\,\ell(z_k(q))$, $w_k\propto e^{-Q(z_k)}\det(H_k)^{-1/2}$ | every given answer is regular and stable; ties of the energy do no harm |
| `ObservableDerivative(generators)` | the one value of $\ell$ on the orbit of answers | $\ell$ is invariant on the orbit, the rank is constant, and the input keeps the symmetry when it moves |

$Q$ is the energy of the query, $H_k$ its Hessian $J_{FF}$ at $z_k$.

**Today's behaviour** is the first row. `implicit_pullback`, the `rrule` of `implicit_infer` and `implicit_factor_pullback` compute it and are unchanged;
`implicit_gradient` without a policy is the same. Given several answers and no rule, it refuses.

**The expectation.** With $c_k=w_k(\ell(z_k)-\bar\ell)$,

$$
d\bar\ell=\sum_k w_k\,\nabla\ell(z_k)\cdot dz_k-\sum_k c_k\bigl(\partial_q Q(z_k)\,dq+\tfrac12\,d\log\det H_k\bigr).
$$

$Q$ is stationary at $z_k$, so only its explicit dependence on $q$ is left. The determinant also depends on $z_k$, so its slope in the state goes into the cotangent of the adjoint solve, and one solve per
answer is enough. That slope is a third derivative of the energy. With $H^{-1}=\sum_i l_il_i^\top$ it is a sum of derivatives of $J(z)\,l_i$ along $l_i$, taken by central differences of `prior_vjp` with a step and its half, $4\lvert F\rvert$ calls per
answer, and the same for the parameters. Since $\sum_kc_k=0$, what all $Q(z_k)$ share drops out; the code subtracts the slopes of the heaviest answer first, so that it drops out in Float32 too.

## 2. Three cases with exact values

**Two answers with moving weights.** $U(y)=\tfrac14(u^2-1)^2+\tfrac s2(3u-u^3)$ with $u=y-\kappa c$ and $s=c+\tau$, where $c$ is clamped. Since $U'=(u^2-1)(u-\tfrac32s)$, the answers are
$y=\kappa c\pm1$ for every $\lvert s\rvert<\tfrac23$, with the energies $\pm s$ and the curvatures $2(1\mp\tfrac32s)$. For $\ell=y$:

| | value | $d/dc$ | no derivative |
|---|---|---|---|
| branch | $\kappa c\pm1$ | $\kappa$ | at $s=\pm\tfrac23$, where the answer $\pm1$ meets the saddle |
| lowest energy | $\kappa c-\operatorname{sign}s$ | $\kappa$ | also at $s=0$, where the value jumps by 2 |
| expectation | $\kappa c+m(s)$, $\ m=\tanh\bigl(-s-\tfrac14\log\tfrac{1-3s/2}{1+3s/2}\bigr)$ | $\kappa+\tfrac12(1-m^2)\bigl(\tfrac{3/2}{1-9s^2/4}-2\bigr)$, at $s=0$: $\kappa-\tfrac14$ | at $s=\pm\tfrac23$ |
| unrolled | $y_K$ | by the recursion, from the start | |

For $\kappa=0$ no answer moves. Every branch derivative is zero, and so is their weighted mean, but the expectation moves.

**A gauge direction.** $U(h)=\tfrac14(\lVert h\rVert^2-b)^2$, $b>0$ clamped; the answers are a circle of radius $\sqrt b$. Derivatives in $b$:

| | $\ell=\lVert h\rVert^2$ | $\ell=h_1$ |
|---|---|---|
| branch | none: $J$ is singular along the circle | none |
| observable | $1$; none at $b=0$, where the value is $\max(b,0)$ | none: $h_1$ is not constant on the circle |
| unrolled, from the point of the circle at the angle $\varphi$ | $1-(1-2sb)^K$ | $\tfrac{\cos\varphi}{2\sqrt b}\bigl(1-(1-2sb)^K\bigr)$: depends on the start |
| expectation over finitely many answers | none | none |

Here $s$ is the step. A tilt $\varepsilon h_1$ breaks the symmetry, and $\lVert h\rVert^2$ has no derivative in $\varepsilon$ ([[Observable Derivatives at Constant Rank]] §7).

**A fold.** $U(y)=\tfrac13y^3-cy$, $c$ clamped; the answer is $\sqrt c$, the saddle $-\sqrt c$. Derivatives in $c$:

| | $c>0$ | $c=0$ | $c<0$ |
|---|---|---|---|
| branch, $\ell=y$ | $\tfrac1{2\sqrt c}$ | none | no answer |
| branch, $\ell=y^2$ | $1$ | none (one-sided: $1$) | no answer |
| expectation, one answer | as the branch | none | no answer |
| unrolled from $y=\sqrt c$, $\ell=y$ | $\tfrac{1}{2\sqrt c}\bigl(1-(1-2s\sqrt c)^K\bigr)$ | $sK$: finite, and without a limit | finite as long as the iteration is, far from any root |

An unrolled gradient is thus no evidence that the answer has one.

## 3. What is refused and what warns

| situation | policy | |
|---|---|---|
| not converged, unstable, singular, too far from a root | all but unrolled | refused, as in `implicit_pullback` ([[implicit]], "The root behind a gradient"). `allow_unstable` exists for the branch |
| several answers, no rule | branch | refused |
| two answers tie within ten times the solver's tolerance | branch with `select` | refused |
| a relative change of $z_0$, $\rho$ or $\theta$ below `within` (default $10^{-3}$) changes the selected answer | branch with `select` | warns, and returns this distance as `margin` |
| no energy | expectation, `:lowest_energy` (also with one answer) | refused: the weights that `implicit_mixture` uses then are equal by convention |
| an answer given twice: closer than `unique_tol` (default $10^{-3}$, relative) on the free coordinates | expectation | refused |
| halving the step of the determinant's differences changes the gradient by more than 1 %, and by more than the rounding of the answers' parts | expectation | warns. Where these parts cancel, a change above 1 % of the small rest can thus pass |
| $\ell$ differs at another point of the orbit, or changes along it | observable | refused |
| the gradient in an input named in `wrt` differs at another point of the orbit | observable | refused, and names the input |
| the iteration diverges | unrolled | refused |

The `margin` is $\min_j(h_j-h_k)/\lVert\nabla(h_j-h_k)\rVert$ for the heights $h$ (energies or losses), divided by one plus the norm of the input, separately for $z_0$, $\rho$ and $\theta$. It is an estimate of first order.

## 4. Measured

- The three cases agree with the closed forms to $10^{-8}$ in Float64 and $10^{-3}$ in Float32, the fold to ten times that (bounds of the test). In Float64 the branches and the expectation also agree with central differences of `value`, solved again at the moved query, to $10^{-7}$.
- A mixture of three narrow components far apart, with a clamp and soft evidence: the gradient of the expectation in $z_0$, $\rho$ and the means agrees with the derivative of the exact posterior to $10^{-7}$ (Float64) and $10^{-3}$ (Float32). The weighted mean of the
  branch derivatives is off by more than 30 % in $z_0$.
- Random overlapping mixtures, products of two and energy networks (three seeds each, one direction in the parameters) agree with central differences to $10^{-5}$, for the expectation, the selected branch and the unrolled iteration. For the unrolled policy this is the only comparison with differences.
- Near the edge $s=\tfrac23$ of the first case the relative error of $d\bar\ell/dc$ at the default tolerance was at most $2.1\cdot10^{-3}$ in Float64 and $2.4\cdot10^{-3}$ in Float32, for distances $10^{-1}$ to $10^{-5}$ from it, without a warning (one script, not in the repository, 2027-01-02).
  Those are below the 1 % from which `implicit_pullback` warns.

- $U=(u^2-a^2)^2/(8a^2)+\theta u(u^2-a^2)^2/(8a^3)$ has a curvature that changes over the distance $a$, while the standard deviation of an answer stays 1. The exact slope of the expectation of $u/a$ in $\theta$ is $-\tfrac12$. For $a=1,\,0.1,\,0.01$
  it is right to $10^{-5}$ in Float64; in Float32 to $10^{-3}$ at $a=1$, and a result that is off by more than 1 % warns.

## 5. What it does not do

- **A loss that reads the input itself.** $\ell$ is a function of the state. If it also depends on $z_0$, $\rho$ or $\theta$ directly, as with a weight decay, that part is not in the gradient, and the caller adds it.
- **Answers that were not given.** The expectation and the selection know only the answers in the list. One that `implicit_roots` missed changes the value, and nothing notices. A lone answer without `select` says nothing about others.
- **A change of branch between two queries.** The margin is that of one query. Whether the solver lands in another basin at the next one is not tracked, nor is the gradient of a random start's basin edges ([[branch_exploration]]).
- **The expectation is that of the answers**, not of the density: $\ell$ is not averaged over the Gaussian around each answer, and the weights are Laplace's. Both are exact only for well separated, nearly Gaussian modes. With the default λ of a model the weights are not calibrated (`density_lambda`).
- **The root check is that of the adjoint** and does not cover the error of the determinant's slope at an inexact root.
- **The step of the determinant's slope** is a small part of the answer's standard deviation. Two steps find a curvature that changes faster than that, unless both happen to agree.
- **Very small weights**: in Float32 a relative weight below about $10^{-45}$ is zero, and its answer leaves the gradient. That matters only if its loss, or the slope of its loss, is above about $10^{20}$ times the others'.
- **Losses near the largest number**: the expectation uses differences of losses. Two of opposite sign near $2\cdot10^{38}$ overflow in Float32, which ends in an error.
- **Observables**: agreement at three other points is no proof. An input that keeps the symmetry only for some of its changes (the precisions of two rotated coordinates, moved together) is refused as a whole.
- **Unrolled** means the plain descent above, with the model state fixed. It is not the derivative of the iterates of `implicit_infer`, and it stores the whole path.
- **Matrix-free** solves have no test for a singular Jacobian, so a fold or an orbit can pass there with `KrylovSolve()`.
- The gradient of an energy network's energy in its parameters comes from the DifferentiationInterface extension; it was not run with Reactant or on a device.

Related: [[implicit]], [[orbits]], [[branch_exploration]], [[Observable Derivatives at Constant Rank]], [[Backpropagation through Implicit Inference]], [[gradient_semantics]]
