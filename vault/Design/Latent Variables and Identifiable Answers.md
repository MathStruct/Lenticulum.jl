#derivation #design

> A graph may determine the requested output uniquely while admitting infinitely many hidden states. Check what the query sees, what the backward solve requires and whether the latent law has finite mass.

> Sources: original linear examples and derivations for this vault. See [[Compositional Inference and Optimisation]] for the conditions on local solves and [[RQ-011 Local Gradients After Graph Edits]] for frozen factors.
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

## 1. Why depth can be misleading

Write a feedforward network as constraints $h_i-f_i(h_{i-1})=0$ with input fixed. The Jacobian in the hidden states is block lower triangular with identities on its diagonal. It is invertible regardless of width. Products of layer Jacobians in its inverse can still amplify errors. An implicit graph may lack the triangular structure entirely.

For a clamped least-squares problem $\min_h\|Ah-b\|^2/2$ and a linear readout $Ch$, every solution has the form $h_*+\ker A$. Hence

$$
\text{unique readout}\quad\Longleftrightarrow\quad\ker A\subseteq\ker C.
$$

This follows by subtracting any two solutions. `LenticulumCore.readout` checks it for whitened rows ([[row_qr]] §6, I46). A disconnected latent is the simplest zero column. Even if every variable touches a factor, duplicated columns can leave an invisible difference.

## 2. A two-variable control

Take residuals $h_1+h_2-b$ and $\eta(h_1-h_2)-c$. In the orthonormal sum and difference basis the Hessian eigenvalues are $2$ and $2\eta^2$. For $\eta>0$ the optimal sum is $b$ and difference $c/\eta$. A perturbation in $c$ has gain $1/\eta$ on the difference and zero on the sum.

At $\eta=0$ the sum is still unique. Fixing $h_1=h_2$ selects a representative without moving that sum. Adding $\lambda\|h\|^2/2$ instead gives sum $2b/(2+\lambda)$, which changes the answer. A penalty solely on the null direction avoids that bias here.

For Lebesgue measure the zero-coupling Gibbs integral diverges along the difference. A proper prior, a compact domain or a measure on the quotient needs to be specified. A normalised independent prior integrates to one even if its latent is never observed. A flat tangent at one point alone does not establish a symmetry. The energy $h^4$ has a unique minimum and finite Gibbs mass despite a zero Hessian there.

## 3. What the gradient needs

At a differentiable solution of $F(h,\theta)=0$ let $J=F_h$ and $B=F_\theta$. For a parameter direction $v$,

$$
J\dot h=-Bv,\qquad J^\top p=\nabla_h L.
$$

A tangent exists at the linear level if $Bv\in\operatorname{im}J$. All such tangents give the same loss derivative precisely when $\nabla_h L\perp\ker J$. In finite dimensions this is equivalent to adjoint solvability. Then

$$
D_v L=\partial_\theta L\,v-p^\top Bv.
$$

Indeed substitute the adjoint into $\nabla_h L^\top\dot h$. Two adjoints differ by an element of $\ker J^\top$, orthogonal to $Bv$. This calculation assumes a differentiable branch. It cannot prove one exists or that the derivative agrees across distinct representatives. At rank changes even a pseudoinverse may jump. [[Observable Derivatives at Constant Rank]] gives existence and agreement of the representatives if the rank is constant.

For a small positive singular value $\sigma_j$ with left and right vectors $u_j,v_j$, the contribution to $CJ^\dagger B$ is $(Cv_j)(u_j^\top B)/\sigma_j$. Track both couplings before rejecting a large state. Scaling and units affect these numbers.

[[Morse-Bott Critical Manifolds]] gives the geometric test for a critical surface. [[Implicit Differentiation Modulo Latent Symmetries]] proves local existence of a differentiable representative when symmetry accounts for the kernel.

In Lean (`lean/Lenticulum/LatentAnswers.lean`): the feedforward constraints of §1 for any layers (`layers_bijective`, `layers_linear_bijective`), the unique readout (`readout_unique_iff`), the control of §2
(`control_unique`, `control_sum`, `control_ridge`, `control_mass`, `quartic_mass`) and the gradient of this section (`exists_adjoint_iff`, `tangent_loss_const_iff`, `tangent_loss_eq`, `hasDerivAt_loss_branch`).
Not in Lean: the contribution of a small singular value.

## 4. After inserting a factor

First clamp the requested ports. Compare the old and new rank, then perturb along the suspected null directions and inspect both loss and output. Eliminate a redundant block or choose a representative only after checking invariance. For linear rows that stay as they are, appended factors keep a determined readout determined and do not raise its gain ([[RQ-021 Observable Stability with Latent Variables#^prop-append|RQ-021]]). A new sensor can make an old symmetry observable, so invalidate the cached reduction after edits. Freezing parameter updates leaves these state equations unchanged. Cutting their derivatives may hide the problem.

The useful physics analogy is gauge freedom when a whole transformation group preserves every relevant observation. Genuine uncertainty should be marginalised or reported. [[RQ-021 Observable Stability with Latent Variables]] tests the distinction.
