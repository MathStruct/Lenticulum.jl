#design #derivation

> Give a factor rows for the information it contributes. After clamping and choosing the switches, stack the rows and check their rank. A proper Gaussian branch needs enough information in the composite, even when individual members leave directions free.

> Sources: Dellaert and Kaess, *Square Root SAM*, §4 and Algorithm 1, for square-root information inference. The design comparison, derivations and proposed experiments are original to this vault. See [[Switching Constraint Factors]] and [[RQ-008 Overlays, Mixtures and Tropical Limits]].
>
> Bibliography: [[Bibliography#^dellaert2006sam|Dellaert & Kaess 2006]]
>
> code: `lib/Lenticulum.jl/src/switching.jl`, `lib/Mycelium.jl/src/overlay.jl`, `lib/LenticulumCore.jl/src/small_cholesky.jl`. `bench/switching_chain.jl` is the experiment of §6. `bench/adversarial/formulas.jl` checks the evidence, the adjoint and the low-rank inverse on random instances.
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## 1. Assemble only the information supplied

A member with residual $A_i z-b_i(k)$ and noise covariance $Q_i=C_iC_i^\top\succ0$ supplies the whitened rows

$$
R_i=C_i^{-1}A_i,\qquad d_i(k)=C_i^{-1}b_i(k).
$$

Use triangular solves. If $z=P_i x+c_i$ is an affine port, substitute $R_iP_i$ and $d_i-R_ic_i$. This covers sharing coordinates and clamping values. Stack the resulting rows into $R,d$. At fixed discrete assignment $k$ use the energy

$$
E(x,k)=c(k)+\tfrac12\|Rx-d(k)\|^2,\qquad J=R^\top R.
$$

Here $c(k)$ collects weights and any normalisation terms. Since $v^\top Jv=\sum_i\|R_iv\|^2$ in common coordinates,

$$
\ker J=\ker R=\bigcap_i\ker R_i.
$$

Thus local PSD precision is sufficient. For example $[1,-1]$ leaves a common translation free. Adding $[1,0]$ removes it. Requiring each member to have full rank would force the difference sensor to invent information about the origin. A full-column-rank $R$ gives a unique minimiser and finite Gaussian integral on Euclidean space. Otherwise translations along its kernel leave the energy unchanged, making the Lebesgue integral infinite. A particular readout may still be unique as in [[Latent Variables and Identifiable Answers]].

## 2. Solve, score and sample

Take $n$ free coordinates and a thin QR factorisation $R=UT$ with $U^\top U=I$ and $T$ square upper triangular and invertible. Orthogonal decomposition gives

$$
\|Rx-d\|^2=\|Tx-U^\top d\|^2+\|(I-UU^\top)d\|^2.
$$

The minimiser satisfies $T\hat x=U^\top d$. For $\xi\sim\mathcal N(0,I)$ the draw $\hat x+T^{-1}\xi$ has covariance $T^{-1}T^{-\top}=J^{-1}$. With temperature one, change variables to $y=Tx-U^\top d$ to obtain

$$
\log Z_k=-c(k)-\tfrac12\|(I-UU^\top)d\|^2
+\tfrac n2\log(2\pi)-\sum_j\log|T_{jj}|.
$$

Use Householder transformations on the augmented right-hand side to obtain the residual without constructing the projector. A joint MAP assignment maximises the negative minimum energy. A marginal switch probability uses the integrated weight $Z_k$. These rankings can differ when $T$ depends on $k$.

For example, take energies $x^2/2$ and $1+x^2/32$. The first wins joint MAP. The second has $4/e$ times as much integrated weight. This example specifies unnormalised potentials. For normalised Gaussian components include the corresponding log-volume terms in $c(k)$.

In the existing `SwitchingConstraintFactor` the coefficients and noise are shared across outcomes and the offsets vary. With fixed ports and clamping, one QR factorisation therefore serves all assignments of such members. Their right-hand sides and residual costs still differ. The `normalise` option of `OverlayFactor` changes the conditional model. Use the actual normalisers before comparing evidence. The following extensions are proposals.

## 3. What to train and what to cache

| Stored object | State precision | Advantages and limitations |
|---|---|---|
| Rectangular $R$ | $R^\top R$ | Direct additive information, permits rank deficiency. Left orthogonal transformations of both $R,d$ preserve the energy |
| Lower triangular $L$ with positive diagonal | $LL^\top$ | Unique Cholesky coordinates for SPD matrices. Evaluate the centred energy with $L^\top(x-m)$ |
| Orthonormal $V$ and nonnegative diagonal $\Lambda$ | $V\Lambda V^\top$ | Explicit spectral bounds. Repeated eigenvalues leave a choice of basis |
| Positive diagonal $D$ and thin $B$ | $D+BB^\top$ | Cheap solves at small rank, restricted off-diagonal structure |
| Sparse QR of stacked rows | $T^\top T$ after column ordering | Reusable elimination data. Fill and update cost depend on the ordering |

The learned factor parameters describe a relation. A QR or Cholesky factor of the assembled system also depends on the query and graph version. Cache it under those dependencies. Changing only a right-hand side preserves the factorisation. Appending rows permits retriangularisation of the old triangle stacked with the new rows. Indeed the old orthogonal transformation leaves the appended rows untouched. Retain the transformed right-hand side and residual norm for evidence. Removing rows may destroy rank. Refactor if a downdate cannot certify it. `RowQR` implements these edits ([[row_qr]], I45) and the readouts that a deficient system still determines (I46).

**Measured** ([[Composition Experiments]] §15, L31): of the dense forms the triangular one is the default to start from; the spectral bound is expensive in training.

**Conditioning.** Singular values of $R$ square to the eigenvalues of $J$, so $\kappa_2(J)=\kappa_2(R)^2$ at full column rank. QR avoids explicitly forming the normal equations. Use pivoting or an SVD when rank is uncertain. A trainable positive diagonal in $L$ guarantees invertibility but no uniform spectral floor. For $L$ with rows $(1,0),(M,1)$ the determinant of $LL^\top$ is one while its largest eigenvalue diverges with $M$. Its smallest eigenvalue tends to zero. If a floor is justified, stack $\sqrt\epsilon I$ under $R$. This changes the model and can bias the answer.

**SVD and eigencoordinates.** If $R=U\Sigma V^\top$, then $J=V\Sigma^2 V^\top$. Retain the projected offset $U^\top d$ and the discarded residual cost for evidence. A precision alone loses the linear and constant terms. For square orthogonal $V$, constraining every eigenvalue to $[m,M]$ with $m>0$ gives $\kappa_2(J)\le M/m$. A truncated basis needs a complement or an explicit null-space interpretation.

**Diagonal plus low rank.** For $D\succ0$ set $W=D^{-1}B$, $S=I+B^\top W$. Multiplication by $D+BB^\top$ verifies

$$
J^{-1}=D^{-1}-WS^{-1}W^\top,\qquad
\det J=\det D\,\det S.
$$

The determinant follows by taking either Schur complement of the block matrix with rows $(D,B)$ and $(-B^\top,I)$. For $B$ of size $n\times r$, setup costs $O(nr^2+r^3)$, storage $O(nr+r^2)$ and a subsequent solve $O(nr+r^2)$. This positive update differs in sign from [[Curvature of Soft Switches]].

## 4. Train through a branch

For fixed discrete state and full column rank, differentiate $R^\top(R\hat x-d)=0$. Write $e=R\hat x-d$. For a scalar loss depending on $\hat x$, solve $Jw=\nabla_{\hat x}\ell$ with the cached triangle. Then

$$
d\ell=(Rw)^\top\,\mathrm d d-e^\top(\mathrm dR)w-(Rw)^\top(\mathrm dR)\hat x,
$$

where $\mathrm d d$ denotes a perturbation of the right-hand side. Thus the gradients with respect to the offset and rows are $Rw$ and $-ew^\top-(Rw)\hat x^\top$. This includes the residual term for inconsistent measurements. Add explicit loss derivatives separately. A likelihood also needs derivatives of its log normaliser: $\mathrm d\log Z=-\mathrm dc+e^\top\mathrm dd-e^\top(\mathrm dR)\hat x-\operatorname{tr}(J^{-1}R^\top\mathrm dR)$, so its gradients are $e$ in the offset and $-e\hat x^\top-RJ^{-1}$ in the rows. For normalised branch masses $\pi_k=Z_k/\sum_j Z_j$, differentiation gives $\mathrm d\log\pi_k=\mathrm d\log Z_k-\sum_j\pi_j\,\mathrm d\log Z_j$. Freezing an old parameter does not detach its state contribution.

In Lean (`lean/Lenticulum/SquareRootFactors.lean`): the kernel of stacked rows (`ker_overlay`), the solve and the evidence (`qr_solve_unique`, `integral_branch`, `integral_branch_div`, `lintegral_branch_eq_top`,
`log_abs_det_triangular`, `evidence_example`), the sample and its covariance (`map_sample`, `covariance_sample`), the low-rank inverse and determinant (`lowRank_inv`, `lowRank_det`), and this gradient
(`hasDerivAt_loss_lsq`). The derivative of $\log Z$ is in `lean/Lenticulum/GaussianEvidence.lean` (`log_evidence_eq`, `hasDerivAt_log_evidence`). Not in Lean: §3 on conditioning and on the SVD.

## 5. Where complexity remains

With $m$ independent $K$-way switches, enumeration has $K^m$ assignments. Integrating out a shared continuous state generally couples the switches through the residual projector in §2. Sparse original wiring need not imply sparse discrete interactions after elimination. A branch solve being exact does not establish an efficient global sampler. For nonlinear convex members Gaussian formulas cease to apply, even when the branch minimiser remains unique.

[[RQ-026 Learning and Updating Square-Root Factors]] covers storage, training and updates. [[RQ-028 Learning Sparse Switching Graphs]] asks how to allocate branches without exhausting the inference budget. [[Universal Approximation by Switching Quadratics]] separates existence from cost.

## 6. A switching chain on strings, measured (F31)

`bench/switching_chain.jl` (2026-12-24). Position $t$ has a switch $k_t\in\{1,\dots,K\}$, a latent $h_t\in\mathbb R^n$ and a token drawn from row $k_t$ of a table. The energy is

$$
-\sum_t u_t(k_t)+\tfrac12\sum_t\|h_t-b_t(k_t)\|^2+\tfrac12\sum_t\|R_th_{t+1}-F_th_t\|^2.
$$

With $J$ the precision of $h$ and $\beta(k)$ the stacked offsets, integrating $h$ out gives, as in §2,

$$
\log p(k)=\sum_t\big(u_t(k_t)-\tfrac12\|b_t(k_t)\|^2\big)+\tfrac12\beta(k)^\top J^{-1}\beta(k)+\text{const}.
$$

So the switches get single and pairwise terms only, but between **all** pairs of positions. The script enumerates the $K^L$ assignments. A missing token sums out, because each emission row sums to one.

**A categorical chain is a special case.** Take a chain with tables $w_t(k_t,k_{t+1})$. Give each latent two blocks of size $K$: the first holds $3w_{t-1}(\cdot,k_t)$, the second the unit vector $e_{k_t}$. Couple the second block of $t$ to the first of $t+1$ with coefficient 1. Each such pair has the precision with rows $(2,-1),(-1,2)$, whose inverse has $\tfrac13$ off the diagonal. This gives the term $w_t(k_t,k_{t+1})$, and the self terms go into $u$. So with $n=2K$ the switching chain contains every categorical chain with positive transition probabilities (finite $w$). The script checks this to $10^{-16}$.

In Lean (`lean/Lenticulum/SwitchingChain.lean`): the law of the switches (`switch_law`, `switch_law_pairs`), for any linear coupling rows, and the special case (`categorical_chain`). The tokens are not in Lean.

**Checks.** The marginal of the switches agrees with the integral over $h$ for every assignment, the gradient with finite differences, and every conditional with sums over whole strings.

The column "table" is the largest table that elimination along the string needs. The script itself enumerates all $K^L$ assignments, for the baselines too.

**Copy and parity,** 6 bits, fitted to the exact law, best of 6 starts. The values are the excess log loss of the whole string in nats; $\log2=0.693$ means that the rule was not found.

| model | parameters | table | copy (last = first) | even parity |
|---|---|---|---|---|
| bigram | 11 | 4 | 0.693 | 0.693 |
| no coupling, $K=4$ | 42 | 4 | 0.693 | 0.693 |
| switching, $K=2$, $n=1$ | 40 | 64 | 0.000 | 0.693 |
| switching, $K=4$, $n=2$ | 130 | 4096 | 0.000 | 0.693 |
| categorical, $K=2$ | 33 | 4 | 0.693 | 0.693 |
| categorical, $K=4$ | 117 | 16 | 0.001 | 0.693 |

- **Copy is learned through the coupling.** Without it the loss stays at $\log2$. Not every start succeeds: 2 of 6 for switching with $K=2$, $n=1$, all 6 with $K=4$, $n=2$, 3 of 6 for the categorical chain with $K=4$. The categorical chain with $K=2$ can represent copy, by carrying the first bit in its switch, but no start found it.
- **Parity is not learned by any model, although two can represent it.** With parameters set by hand the switching chain with $K=4$, $n=2$ and the categorical one with $K=4$ have an excess below $10^{-6}$. So this is a failure of training from random starts.

**Characters.** Windows of 5 from 11344 characters of these notes (`bench/data/prose.txt`; 27 symbols), split in order into training, validation and test. Of 6 starts the one with the best validation loss counts. Test log loss in nats per character:

| model | parameters | table | window | last | first | middle | calibration error |
|---|---|---|---|---|---|---|---|
| unigram | 26 | 27 | 2.854 | 2.854 | 2.853 | 2.854 | 0.010 |
| bigram | 728 | 729 | 2.482 | 2.390 | 2.388 | 1.965 | 0.035 |
| no coupling, $K=6$ | 181 | 6 | 2.853 | 2.853 | 2.851 | 2.852 | 0.010 |
| switching, $K=4$, $n=2$ | 135 | 1024 | 2.687 | 2.641 | 2.642 | 2.428 | 0.033 |
| categorical, $K=4$ | 134 | 16 | 2.686 | 2.647 | 2.645 | 2.420 | 0.047 |
| switching, $K=6$, $n=1$ | 189 | 7776 | 2.774 | 2.759 | 2.757 | 2.647 | 0.032 |
| switching, $K=6$, $n=3$ | 217 | 7776 | 2.614 | 2.550 | 2.548 | 2.228 | 0.025 |
| categorical, $K=6$ | 216 | 36 | 2.608 | 2.535 | 2.531 | 2.210 | 0.033 |

- **At equal parameters there is no difference beyond the spread between starts,** which is about 0.1. The gaps on the window are 0.001 and 0.006 in favour of the categorical chain. At $K=4$ the switching chain is ahead by 0.006 and 0.003 on the last and the first character.
- **It costs far more.** The table of the elimination grows like $K^L$, that of the categorical chain stays at $K^2$.
- **The coupling does the work.** Without it the loss is that of the unigram model.
- **The bigram is best** at every query, with more than three times the parameters.

**Limits.** One short text, one split, windows of 5, at most 6 switches, and 1000 training steps. The start and the step size were chosen on the validation text for $K=4$; with the first choice (emission spread 0.5, step 0.03) 3 of 4 switching chains stayed at the unigram loss here, and 3 of 6 in the rerun of the review, so all these numbers include the training. Without a coupling the offsets cancel; they are not counted as parameters. An approximate elimination was not tried.
