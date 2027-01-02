#theorem #counterexample #design

> A hidden state that is not unique can still give a unique derivative of an observable. This holds if the rank of the
> Jacobian is constant and the observable has one value on each fibre of solutions. Where the rank changes, every linear test can pass although there is no
> derivative, or a different one.

> Sources: V129, LP-127; the linear case in [[Latent Variables and Identifiable Answers]] §3 and [[RQ-021 Observable Stability with Latent Variables]]; the case of a symmetry in [[Implicit Differentiation Modulo Latent Symmetries]], with its literature. The reduction of §3 is the usual one behind the constant rank theorem. Code: `lean/Lenticulum/ObservableDerivatives.lean`, `lib/VariationalDiffusion.jl/src/implicit.jl`, `lib/VariationalDiffusion.jl/src/orbits.jl`.
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

What is proved in Lean carries the name of its theorem. §6 lists what is not. Neither the statements nor the note were reviewed by another person or model.

## 1. Setting

The hidden state $h$ solves $F(h,\theta)=0$. The observable is $L(h,\theta)$. At a solution write

$$
J=D_hF,\quad B=D_\theta F,\quad g=D_hL,\quad c=D_\theta L.
$$

A **tangent** of a perturbation $v$ of the parameter is a $u$ with $Ju+Bv=0$. The perturbation is **compatible** if it has a tangent, that is if $Bv\in\operatorname{im}J$. A **fibre** is the set of solutions $h$ for one $\theta$.

## 2. The linearised problem

> [!theorem] linear criterion
> Over any field and in any dimension:
> 1. For one compatible $v$, the change $gu+cv$ is the same for all tangents $u$ if and only if $\ker J\subseteq\ker g$ (`change_const_iff`).
> 2. There is one and only one linear map $D$ on the compatible perturbations with $Dv=gu+cv$ for every tangent $u$, if and only if $\ker J\subseteq\ker g$ (`exists_derivative_iff`).
> 3. The adjoint equation $WJ=g$ has a solution if and only if $\ker J\subseteq\ker g$ (`exists_adjoint_iff`). Then $Dv=cv-WBv$ for each solution $W$ (`change_eq_adjoint`).

^thm-linear

The observable may have any number of components. The case of one component in finite dimensions was in `LatentAnswers.lean` before. An adjoint also returns a number for a perturbation that is not compatible.
That number depends on the chosen $W$ and is no derivative.

## 3. Constant rank

Let $x_0=(h_0,\theta_0)$ be a solution, $h$ in a finite-dimensional space, $\theta$ in a Banach space (finite-dimensional ones included), $F$ and $L$ of class $C^1$ at $x_0$. Choose a projection $Q$ onto $\operatorname{im}J(x_0)$; there is one (`exists_reduction`). The **reduced equations** are $QF=0$. The hypothesis is

> [!definition] constant rank along the reduced equations (`RankAlong`)
> At every $x$ near $x_0$ with $QF(x)=0$, the rank of $J(x)$ is that of $J(x_0)$.

^def-rank

Either of two conditions gives it:

- the rank is constant in a whole neighbourhood of $x_0$ (`RankAlong.of_eventually`);
- near $x_0$ the reduced equations imply the others (`RankAlong.of_reduced`).

The second is needed for energies. On the circle of minima of $\frac14(\|h\|^2-b)^2$ the Hessian is $2hh^\top$. Next to the circle it is $2hh^\top+(\|h\|^2-b)I$, which is invertible. So the rank is not constant in a neighbourhood. But if near $x_0$ the residual is orthogonal to known
directions $A_jh$ **for all nearby parameters**, and at $x_0$ these span the kernel of a symmetric $J$, the reduced equations imply the others (`reduced_of_generators`). The gradient of an energy with the generators $A_j$ is orthogonal to them. The group need not be compact.

> [!theorem] invariance along the fibres (`invariant_iff`)
> With constant rank the following are equivalent:
> 1. near $x_0$, $L$ has one value on all solutions with the same $\theta$;
> 2. $\ker J\subseteq\ker g$ at **every** solution near $x_0$.

^thm-invariance

> [!theorem] derivative of the observable (`exists_observable`)
> With constant rank and condition 2 there is a $C^1$ function $\ell$ of $\theta$ near $\theta_0$ with $L(h,\theta)=\ell(\theta)$ at every solution near $x_0$, and
> $$
> D\ell(\theta_0)\,v=gu+cv\qquad\text{for every compatible }v\text{ and every tangent }u.
> $$

^thm-observable

With §2 this is $cv-WBv$ for any adjoint $W$. No branch $h(\theta)$ has to be selected, and no selection has to be differentiable.

> [!proof] idea, for both theorems
> Let $K=\ker J(x_0)$. By the implicit function theorem the solutions of $QF=0$ near $x_0$ are the points $(\varphi(k,\theta),\theta)$ with $k\in K$ (`exists_slice`). The vector $D_k\varphi\,w$ is in $\ker QJ$, and with constant rank $\ker QJ=\ker J$.
> So $F(\varphi(k,\theta),\theta)$ does not depend on $k$, and the $D_k\varphi\,w$ are exactly the kernel of $J$ (`exists_chart`). The derivative of $L$ along $k$ is $g\,D_k\varphi$. It vanishes for all $k$ if and only if $L$ is constant on the fibre. Take $\ell(\theta)=L(\varphi(k_0,\theta),\theta)$. $\square$

## 4. Which perturbations are allowed

Compatible is a condition of first order. Whether a solution exists for $\theta\ne\theta_0$ is another question.

> [!theorem] parameters with a solution (`exists_solutions`)
> With constant rank there are $C^1$ functions $c$ and $h$ with $c(\theta_0)=0$, $h(\theta_0)=h_0$ and $F(h(\theta),\theta)=c(\theta)$ near $\theta_0$. Every solution near $x_0$ has $c(\theta)=0$. The derivative $Dc(\theta_0)v$ vanishes if and only if $v$ is compatible.

^thm-solutions

So near $x_0$ the parameters with a solution are the zeros of $c$. If the reduced equations imply the others, all nearby parameters have one, and every perturbation is compatible (`exists_solutions_of_reduced`). In general this fails: $F=\theta^2$ has rank 0 everywhere and every perturbation is compatible at
$\theta=0$, but no other $\theta$ has a solution (`compatible_not_solvable`). Then $D\ell\,v$ describes no change of the parameter that keeps a solution.

## 5. Counterexamples

| example | what holds | what fails | Lean |
|---|---|---|---|
| $F=h^4-\theta^2$, $L=h^2$ | all $\theta$ have a solution; **at every solution** all perturbations are compatible and $\ker J\subseteq\ker g$; $L$ has one value on each fibre | the rank drops at $0$. The value is $\lvert\theta\rvert$, without a derivative at $0$; the linear formula gives $0$ | `quartic_fold` |
| $F=(h^3-\theta)^2$, $L=h^3$ | each $\theta$ has one solution, and $J=0$, $B=0$ at all of them; $\ker J\subseteq\ker g$ at $0$ | the rank is constant on the solutions only, and is 1 near them. The value is $\theta$ with the derivative 1; the linear formula gives $0$ | `cubed_square` |
| $F=h_1-\theta$, $L=h_1+h_2^2$ | rank 1 everywhere, $\ker J\subseteq\ker g$ at $0$ | the test holds at one point of the fibre only. $L$ is no function of $\theta$ | `pointwise_only` |
| gradient of $\frac14(\lVert h\rVert^2-1)^2+\varepsilon h_1$, $L=\lVert h\rVert^2$ | at $\varepsilon=0$ the solutions with $\lVert h\rVert=1$ have one value of $L$, and $\ker J\subseteq\ker g$ at each | the perturbation breaks the symmetry. At $(1,0)$ the formula gives $-1$, at $(-1,0)$ it gives $1$, and at $(0,1)$ the perturbation is not compatible | `tilted_circle` |

In the second row $\ker J\subseteq\ker g$ fails at the solutions with $\theta\ne0$. A test at $0$ alone does not see that. The fourth row shows that compatibility at one point is not enough either: the answer depends on the representative. A fifth example is in
[[RQ-024 Gradients Across Symmetry Changes]]: $\max(b,0)$ for the circle that collapses, in `OrbitCollapse.lean`.

**What this says for RQ-024.** The formula is a derivative of the observable at $x_0$ if the rank is constant (in the sense above) and the kernel test holds at all solutions near $x_0$. It is one in the compatible directions only. At a change of rank it says nothing: it can return a number where there is no derivative, and a wrong number where there is one.
In the first row the terms can be read off for $\theta\ne0$: $g=2h$, $J=4h^3$, $B=-2\theta$, so $-gB/J=\theta/h^2=\pm1$. The couplings $g$ and $B$ both vanish at the transition, and their product vanishes as fast as $J$. A pseudoinverse at $0$ drops this term.

## 6. What is not proved

- **Hand argument, not in Lean.** For one real parameter, if $\ell$ is continuous at a transition $\theta_*$, differentiable beside it, and the formula has the same limit $d$ from both sides, then $\ell'(\theta_*)=d$, by the mean value theorem. This is a sufficient condition for a gradient to continue across a change of rank. In terms of singular
  values, the **sum** of the contributions $(gv_j)(u_j^\top B)/\sigma_j$ of the vanishing $\sigma_j$ has to converge, with the same limit on both sides, if the rest of the formula does. Convergence of each contribution is sufficient and not necessary, since they can cancel: for $f(t)=t\sin\log\lvert t\rvert$ (with $f(0)=0$),
  $F=(t(h_1-f(t)),\,t^2(h_2-f(t)))$ and $L=h_1-h_2$ the contributions are $f'(t)$ and $-f'(t)$, without a limit at $0$, and their sum is $0$. A condition on $F$ and $L$ at $\theta_*$ alone that guarantees it is the open part of RQ-024.
- **Hand argument, not in Lean.** Let the space of $\theta$ or that of the values of $F$ be finite-dimensional. If $(J\;B)$ is onto at $x_0$, then $Dc(\theta_0)$ is onto $\ker Q$. By the implicit function theorem the parameters with a solution form a $C^1$ surface, and its tangent space at $\theta_0$ is the space of compatible perturbations.
- **Expectation.** The same results for an infinite-dimensional $h$, if the kernel and the range of $J$ have closed complements and $\dim\ker$ is replaced by a suitable condition. Not worked out.
- **Not treated.** Distances: all statements are local and give no size of the neighbourhood, no bound on $D\ell$ and no numerical test for constant rank. A small singular value and a zero one are different cases here, and rounding cannot always tell them apart.
- Mathlib (v4.37.1) has the implicit function theorem but, as far as a text search shows, no constant rank theorem. `exists_chart` is the part of it that is needed here.

## 7. What `implicit_pullback` may promise

The residual is $r_F$ on the free coordinates. The parameters are $z_0$, $\rho$ and $\theta$. The function solves one adjoint equation at **one** answer.

| call | what it can promise | what it does not check |
|---|---|---|
| without `generators`, dense | $J_{FF}$ is regular up to the condition limit. Then the fibre is a point, every perturbation is compatible, and the result is the derivative of the branch through the answer | which other branches there are. On an orbit rounding decides whether $J_{FF}$ passes as regular ([[orbits]] §1), so a returned gradient does not exclude an orbit |
| without `generators`, `KrylovSolve()` | the same, **if** $J_{FF}$ is regular | regularity. On an orbit or at a fold it can return a number with no test behind it |
| with `generators` | $\ker J_{FF}$ is the tangent space of the orbit at the answer (dense, up to the condition limit), and $\bar z$ vanishes on it. If the relation keeps the symmetry for all nearby parameters **and** the readout is invariant on the orbit, the result is the derivative of the readout (§3) | both conditions. It tests the relation, the evidence and the readout at this answer and these parameters only (the table in [[orbits]] §3) |

**A perturbation that breaks the symmetry.** With `generators` the function returns a cotangent for *every* parameter, also for those that break the symmetry when they move. For these there is no guarantee that the entries are derivatives, and they can depend on which point of the orbit the solver found. For the energy of the fourth counterexample, with $\varepsilon$ as a network parameter
and $\bar z=2z$, the function returned $-1$, $1$, $0$ and $-0.765$ at the angles $0$, $\pi$, $\pi/2$ and $0.7$, dense and matrix-free (measured on 2026-12-31 with a script that is not in the repository). The minimisers have no derivative there: for $\varepsilon\ne0$ the minimum is at $-\operatorname{sign}(\varepsilon)$ times the first axis, so
$\|h\|^2=1+\lvert\varepsilon\rvert+O(\varepsilon^2)$. The soft targets have the same problem: the one-sided slopes of $\|u\|^2$ have opposite signs, tested in `lib/VariationalDiffusion.jl/test/f34_orbits.jl` ("a parameter that breaks the symmetry").

It need not go wrong. For $\frac14(\|h\|^2-1-t)^2+t^2h_2^2$ every $t\ne0$ breaks the symmetry, and the formula gives the right derivative $1$ of $\|h\|^2=1+t$ at every point of the circle. The function cannot tell the two cases apart.

What may be used without a further argument is the pairing of the cotangents with perturbations that keep the symmetry: the sum of $\bar\rho$ over coordinates that are rotated into each other, not its entries, and the parameters of a network that is invariant by construction for all their values. A training step on a network that is
invariant only at its present parameters uses entries that may mean nothing.

**For L36** (done as `ObservableDerivative`, [[derivatives]]). An observable derivative needs from the caller (i) the generators, (ii) that the readout is invariant on the whole orbit, (iii) which parameters keep the symmetry. (i) can be refuted at one point. A second representative can refute the result: solve the adjoint at $gz$ as well and compare. If the two differ, there is no derivative that holds on the whole orbit. Agreement is no proof. At a change of
rank the policy has to be a refusal or a one-sided report.

Related: [[Implicit Differentiation Modulo Latent Symmetries]], [[Latent Variables and Identifiable Answers]], [[Morse-Bott Critical Manifolds]], [[Backpropagation through Implicit Inference]],
[[RQ-021 Observable Stability with Latent Variables]], [[RQ-024 Gradients Across Symmetry Changes]]
