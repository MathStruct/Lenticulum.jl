#open-problem

> **Status: open (2026-10-24); answered for a single loop, of scalar and of vector variables (2026-12-25, not reviewed).** Area: applied topology, numerical linear algebra · Prerequisites: cellular sheaves, Gaussian belief propagation · Related: [[LP-012 Factor graphs and schemes]], [[Loopy Message Passing]], [[The Linear Gaussian Chain]].
>
> Sources: Hansen & Ghrist, *Toward a Spectral Theory of Cellular Sheaves*, J. Appl. Comput. Topol. 3, 2019; Malioutov, Johnson & Willsky, *Walk-Sums and Belief Propagation in Gaussian Graphical Models*, JMLR 7, 2006; Engwerda, Ran & Rijkeboer, Linear Algebra Appl. 186, 1993 (the matrix equation behind one loop; read only through papers that quote it); Moallemi & Van Roy, *Convergence of Min-Sum Message-Passing for Convex Optimization*, IEEE Trans. Inf. Theory 56(4), 2010; Bordenave & Lelarge, *Resolvent of Large Random Graphs*, 2010; the question is original to this vault.
>
> Bibliography: [[Bibliography#^hansen2019sheaves|Hansen & Ghrist 2019]] · [[Bibliography#^malioutov2006walksums|Malioutov et al. 2006]] · [[Bibliography#^engwerda1993necessary|Engwerda et al. 1993]] · [[Bibliography#^moallemi2010convergence|Moallemi & Van Roy 2010]] · [[Bibliography#^bordenave2010resolvent|Bordenave & Lelarge 2010]] · [[Bibliography#^kesten1959symmetric|Kesten 1959]] · [[Bibliography#^mckay1981expected|McKay 1981]] · [[Bibliography#^nica1994cycles|Nica 1994]] · [[Bibliography#^weiss2001gaussian|Weiss & Freeman 2001]]

## Question

A linear-Gaussian factor graph can be read as a cellular sheaf: each variable and factor carries
a vector space, and each edge a linear map saying how they must agree. **What do the sheaf's
Laplacian and cohomology say about Gaussian belief propagation, in particular about its fixed points
and about the variances that loopy propagation gets wrong?**

## Setting

Variables $v$ with stalks $\mathbb R^{d_v}$; factors $a$ with stalks $\mathbb R^{m_a}$ and the factor
$\exp(-\tfrac12 \lVert \sum_{v \in a} A_{a,v} z_v - c_a \rVert^2_{Q_a^{-1}})$. The restriction maps
are $A_{a,v} : \mathbb R^{d_v} \to \mathbb R^{m_a}$, the coboundary is
$(\delta z)_a = \sum_{v \in a} A_{a,v} z_v$, and the weighted sheaf Laplacian is
$L = \delta^\top Q^{-1} \delta$. The joint precision of the graph (with priors) is $L$ plus the prior
precisions.

## What is known

- The MAP estimate (equal to the posterior mean) minimises the weighted Dirichlet energy
  $\tfrac12\lVert\delta z - c\rVert^2_{Q^{-1}}$ plus the priors: a sheaf-harmonic extension problem.
  This much is a restatement, not a result.
- Gaussian belief propagation computes exact means on loopy graphs when it converges (walk-summable
  models), but its variances are wrong in general ([[Loopy Message Passing]]).
- Global sections of the sheaf ($\delta z = 0$) are the configurations that satisfy every factor
  exactly (Hansen & Ghrist 2019).

**One loop of scalar variables** (2026-12-25, not reviewed). Let the joint precision $J$ be positive definite, with an entry $J_e$ for each edge of one loop and no other off-diagonal entries. Cut the loop at a
variable, and let $P_+$ be its exact marginal precision. Let $P_-$ be the one after the sign of one edge entry is flipped; which edge does not matter. If $P_->0$, the messages have a fixed point with a positive
belief precision $B$, and every such fixed point satisfies

$$
B^2=P_+P_-,\qquad\text{so}\qquad \frac{\text{variance of propagation}}{\text{exact variance}}=\sqrt{P_+/P_-}.
$$

- **Why.** Eliminating the rest of the loop between two copies of the cut variable leaves $-px^2-qz^2+2rxz$, and $P_\pm=D\pm2r$ with $D=d-p-q$ for the diagonal entry $d$. Every message is $a^2$ over a cavity precision, so
  propagation sees $r^2$ only. Its fixed point solves $u(D-u)=r^2$, and $B=D-2u=\sqrt{D^2-4r^2}$.
- **The sheaf reading.** For factors $(A_uz_u+A_vz_v-c)^2/(2Q)$ the edge entry is $A_uA_v/Q$. Following $\delta z=0$ around the loop multiplies $z$ by the monodromy $\prod_e(-A_u/A_v)$, whose sign is that of $\prod_e(-J_e)$.
  A change of sign of a variable changes two edges and leaves this product alone. **The sign of the monodromy decides the direction of the error**: for a positive one, as with attractive couplings, propagation is
  too certain; for a negative one, a frustrated loop, it is not certain enough. It is exact only if an edge entry is zero.
- **Without $P_->0$ there is no such fixed point**, because $B^2$ would not be positive. So a positive definite $J$ is not enough: a frustrated loop whose attractive partner is not positive definite fails.
- **What it says about a correction.** The variances of propagation are the same for both signs, so no function of the final variances alone repairs them. One pass around the loop that keeps the signed $r$ does.
- **Trees attached to the loop** change only the diagonal entries (by hand, not in Lean).

In Lean (`lean/Lenticulum/LoopVariance.lean`): the elimination (`energies_isLeast`, `exact_isLeast`), the messages (`leftward_eq`, `rightward_eq`, for cavity precisions above $q$ and $p$, which `Fixed` asks for), the fixed point (`precision_sq`, `exists_fixed`) and the direction of
the error (`compare`). There $P_+$ is defined by the least energy for a fixed value of the cut variable, which for a Gaussian is the marginal precision. Not in Lean: that the iteration converges to this fixed point, and
the sheaf itself. A script (not in the repository) compared 3000 random loops of 3 to 8 variables with the inverse of $J$: the largest relative difference of $B^2$ and $P_+P_-$ was $10^{-15}$, and the direction of the error
was right in all of them. Weiss and Freeman ([[Bibliography#^weiss2001gaussian|2001]]) describe the error by the unwrapped loop; whether the formula above is in the literature was only searched briefly.

**One loop of vector variables** (2026-12-25, not reviewed). The entries are now matrices. Cut the loop at a variable with the diagonal block $D$. Eliminating the others leaves $-x^*Px-z^*Qz+2\operatorname{Re}x^*Rz$, and
the exact precision is $S+R+R^*$ with $S=D-P-Q$. Multiply one edge by a phase $e^{i\theta}$. This gives the exact precision

$$
H(\theta)=S+e^{i\theta}R+e^{-i\theta}R^*,\qquad H(0)\text{ the given loop},\quad H(\pi)\text{ with one sign flipped}.
$$

**Propagation averages over all phases.** At a fixed point with positive definite cavity precisions and a positive definite belief precision $B$,

$$
B^{-1}=\frac1{2\pi}\int_0^{2\pi}H(\theta)^{-1}\,d\theta .
$$

- **Why.** The messages do not change with the phase, so propagation cannot see it. With the cavity precision $V$ and the *transport* $A=-V^{-1}R^*$ once around the loop one has
  $H(\theta)=(1-e^{-i\theta}A)^*\,V\,(1-e^{-i\theta}A)$ and $V^{-1}=B^{-1}-AB^{-1}A^*$. So
  $H(\theta)^{-1}=B^{-1}+F(e^{-i\theta})+F(e^{-i\theta})^*$ with $F(w)=wA(1-wA)^{-1}B^{-1}$, which is analytic on the closed disc and vanishes at $0$. Its average is zero.
- **Scalars.** The average of $1/(S+2r\cos\theta)$ is $1/\sqrt{S^2-4r^2}$, the geometric mean from above. For vectors two signs are not enough: the geometric mean fails, for the determinants as well.
- **The error** is $H(0)^{-1}-B^{-1}=A(1-A)^{-1}B^{-1}$ plus its adjoint. It can have both signs at once: propagation can be too certain in one direction and not certain enough in another, for the same variable.
- **It can be exact although every edge couples.** Take three variables in the plane with the diagonal blocks $190$, $2$, $2$, the edges $3$ and $1$, and the third edge $15$ times a rotation with the cosine $-\tfrac35$. The belief precision and the
  exact one are both $16$, and $52$ after flipping a sign. So for vectors exact variances do not show that the loop is harmless; for scalars they did.
- **The sheaf reading.** The phases are the characters of the group $\mathbb Z$ of turns around the loop. Propagation works on the unwrapped loop, and the average picks the part that has made no net turn.

In Lean (`lean/Lenticulum/VectorLoop.lean`), for blocks of one common size with complex entries: the elimination (`energies_isLeast`, `exact_isLeast`, `ports_phase`), the messages (`leftward_eq`, `rightward_eq`), the average
(`covariance_eq_average`), the error (`covariance_error`, `twisted_inv`, `exact_iff_transport`) and the example (`exact_though_coupled`). Not in Lean: blocks of different sizes, the errors
with both signs, and the last item. A script (not in the repository) ran propagation on 1902 random loops of 3 to 5 variables with up to 3 components. The average over 512 phases agreed with it to a relative $3\cdot10^{-15}$. Weiss and Freeman
unwrap the loop, and the literature knows averages over graph covers; a brief search did not find this formula.

**When it works at all** (2026-12-25, not reviewed). Let the elimination of the other variables be possible (positive definite pivots), as it is for a positive definite $J$.

- **Existence.** A fixed point with positive definite cavity precisions and a positive definite belief exists **exactly if $H(\theta)$ is positive definite for every phase $\theta$**. It is then the only one.
  The cavity precisions have to be asked for. For $S=\operatorname{diag}(\tfrac{15}4,\tfrac32)$ and $R=\begin{pmatrix}0&\frac52\\5&0\end{pmatrix}$ the messages have a solution with the belief $B=S$, although some $H(\theta)$ are not positive definite; its cavity precisions have eigenvalues of both signs.
- **Convergence.** Then the message that goes around the loop converges to it from zero, in both directions. The excess of the cavity precision after $k$ turns is at most $(A^k)^*mA^k$ for the final message $m$ and the
  transport $A$, whose powers vanish.
- **A positive definite $J$ is not enough.** For scalars the two signs decide, because $S+2r\cos\theta$ is smallest at one of them. For vectors all phases count.
- **Why the phases.** The cavity precisions are the least energies of longer and longer pieces of the unwrapped loop. The energy of a piece with the variables $x_0,\dots,x_k$ is the average over the phases of
  $p^*H\,p$ for the polynomial $p(z)=\sum_jz^jx_j$. So a bound $H\ge\varepsilon$ for all phases bounds every piece, and the decreasing sequence has a positive definite limit.

*Known before.* The factorisation of $H(\theta)$ above says that the cavity precision solves $V+RV^{-1}R^*=S$. This is the equation $X+A^*X^{-1}A=Q$ with $A=R^*$, for which Engwerda, Ran and Rijkeboer
([[Bibliography#^engwerda1993necessary|1993]]) proved necessary and sufficient conditions. As later papers quote it, there is a solution $X>0$ if and only if $Q+\lambda A+\lambda^{-1}A^*$ is positive semidefinite on the unit circle and its determinant is not zero for all $\lambda$; there is then a largest solution, and it is the only one for which
$X+\lambda A$ is invertible for all $|\lambda|<1$. The iteration $X_{k+1}=Q-A^*X_k^{-1}A$ from $X_0=Q$ is quoted for $Q=I$, with convergence to the largest solution. On the circle the function is $H(\theta)$. So **the existence theorem is not new**, apart from the last step: that the belief is positive definite as well corresponds to the strict inequality $H(\theta)>0$. Convergence from zero
messages is known to the same extent. The paper itself was not read. The statement on the determinant is from a search result for a paper by Guo, and the other statements are from the appendix of [arXiv:1211.1872](https://arxiv.org/abs/1211.1872).

In Lean (`lean/Lenticulum/VectorLoopFixed.lean`): `exists_fixed_iff`, `fixed_unique`, `leftward_tendsto`, `rightward_tendsto`, and for the argument `average_chain`, `chain_ge`, `iterate_tendsto`. The convergence is that of the message
at the cut variable after each full turn. Not in Lean: other schedules, damping, and the remark on scalars. A script (not in the repository) ran flooding on 13 707 random loops of 3 to 5 variables with up to 3 components. It
converged to positive definite beliefs in exactly the 582 loops where all sampled phases were positive definite. In 785 others $J$ was positive definite and propagation failed. Another 130 loops too close to the boundary were left out.

**Several loops** (2026-12-25, not reviewed). Two things change, because the walks around several loops do not commute.

- **Each loop on its own still averages over its phases.** Take a fixed point on any graph, and one loop of it. Subtract the messages that arrive from outside the loop from its diagonal blocks. Then the statement above applies to this
  loop. For several loops through one variable: the covariance of the belief is the average over the phases of loop $i$, with the messages of the other loops in the diagonal block, for every $i$ at once
  (`one_loop_at_a_time`).
- **The average over the phases of all loops at once is not what propagation computes.** For two scalar loops with couplings $a,b\neq0$ through one variable, with $2\lvert a\rvert+2\lvert b\rvert<S$, it is strictly larger than the variance of propagation (`lt_average_phases`). The walk that goes around
  loop 1, around loop 2, and back around both has no net turn, so the phases keep it. But it does not retrace its steps, so it is not on the unwrapped graph, which is a tree. For scalars such a walk has a positive weight. For vectors the
  difference can have both signs.
- **What takes the place of the phases: large unitary matrices.** A message does not see a unitary factor $U$ on its edge, of any size $N$ (`message_unitary`). For independent random unitary matrices on the edges, the normalised trace over
  the factor of size $N$ came close to propagation for large $N$. This is what free probability suggests, where large random unitary matrices behave like the generators of a free group. For small couplings the next paragraph proves the algebraic part.
- **A fixed point does not need a model.** Couple four scalar variables with the diagonal entry $17$ each to each other one by $-6$. All messages equal to $4$ are a fixed point, with cavity precisions $9$ and beliefs of precision $5$. But $J$ has the
  eigenvalue $17-18=-1$, so there is no Gaussian (`fixed_without_model`). For one loop this cannot happen. So with several loops positive beliefs are no certificate, and $J$ has to be checked on its own.

| one variable, $S=1$, two loops | propagation | average over phases | one sample with $N=1200$ |
|---|---|---|---|
| couplings $0.24$, $0.24$ | $1.42086$ | $1.71451$ | $1.4196$ |
| couplings $0.3$, $0.15$ | $1.38122$ | $1.49334$ | $1.3803$ |
| couplings $0.4$, $0.08$ | $1.77939$ | $2.02613$ | $1.77911$ |

In Lean: `lean/Lenticulum/SeveralLoops.lean`, with the names above. Not in Lean: the first item for general graphs, the remarks on walks, the vectors with both signs and the unitary matrices. The table is from a script that is not in the
repository. A second one found the phases above propagation on the complete graph with four vertices and on two triangles with a common edge, for one random choice of scalar couplings each. Open: a condition for the
existence of a fixed point on a general graph (see the end of this section).

**Several loops with small couplings: a sum over words** (2026-12-25, not reviewed). Take loops through one variable. A *word* is a list of loops with directions. It is *reduced* if a loop is never followed at once by the same loop
in the other direction. Let $B$ be the precision of the belief at a fixed point, $V_l$ the cavity precision and $R_l$ the coupling in the direction $l$, with the transport $T_l=-V_l^{-1}R_l$. Put a unitary matrix $U_l$ of size $N$ on each loop.

- **An exact formula, for all unitary matrices** (`twisted_inverse`, `trace_formula`). The normalised trace of the exact covariance over the factor of size $N$ is
$$\sum_{w\ \text{reduced}} T_w\,B^{-1}\cdot\tfrac1N\operatorname{tr}U_w ,$$
  where $T_w$ and $U_w$ are the products along the word. The empty word gives $B^{-1}$, which is what propagation computes. All the rest is its error. With $N=1$ and $U=1$ this is a formula for the error on the graph itself.
- **Why phases are not enough.** The word that goes around loop 1, around loop 2, and back around both is reduced, but its phases cancel. So its trace is $1$ for all phases, and it stays in the average.
- **The limit** (`tendsto_belief`). If the normalised traces of all nonempty reduced words tend to $0$, the normalised trace of the covariance tends to $B^{-1}$. For independent Haar unitary matrices this property is known from free
  probability. It is a hypothesis here, not proved.
- **Permutations suffice** (`exists_group`, `exists_covers`). For each length there is a finite group with one element per loop in which no nonempty reduced word up to this length is one. Its multiplications are permutation matrices, and these
  words have trace zero. A model with permutations on its loops is a finite cover of the graph. So the covariance of propagation is the limit of exact covariances on finite covers, averaged over the copies of the variable. The covers do not depend on
  the model.

*Small* means here: with $b$ loops, the absolute values in each row of each $T_l$ sum to at most $q$, and $2bq<1$. This makes the sum over words converge absolutely, which is all that the theorems use (`Summing`). It is a condition on the fixed point and not sharp. An example is $S=1$ with
two loops of coupling $2/13$, where the variance of propagation is $39/35$ (`small_example`). The three rows of the table above do not satisfy it, but they satisfy the better condition of the next paragraph. For the example, with the groups
$\mathrm{SL}_2(\mathbb Z/p)$ and the matrices $\begin{pmatrix}1&2\\0&1\end{pmatrix}$, $\begin{pmatrix}1&0\\2&1\end{pmatrix}$:

| copies | $1$ | $24$ | $120$ | $336$ | $1320$ | propagation | average over phases |
|---|---|---|---|---|---|---|---|
| variance | $0.619048$ | $1.093213$ | $1.113984$ | $1.114368$ | $1.114285$ | $1.114286$ | $1.122379$ |

In Lean: `lean/Lenticulum/LoopWords.lean`, with the names above. Not in Lean: Haar unitary matrices, and the table, which is from a script that is not in the repository.

**Graphs** (2026-12-25, not reviewed). *All of the last paragraph holds on every graph*, with variables of any sizes, several edges between two variables, and edges from a variable to itself.

- **A graph is a set of loops through one variable** (`GraphFixed.bouquet`). Take the list of all variables as one variable. An edge from $s$ to $t$ becomes a loop, whose coupling has the single nonzero block $(s,t)$. A fixed point on the graph
  gives a fixed point for these loops.
- **Words become walks** (`walk_of_ne_zero`). The product along a word is zero unless each step starts where the last one ended.
- **The error of propagation** (`graph_error`). Let $J$ be the joint precision and $B_v$ the precision of the belief at $v$. Then
$$(J^{-1})_{vv}-B_v^{-1}=\sum_{w} T_w\,B_v^{-1},$$
  where $w$ runs over the nonempty walks from $v$ to $v$ that never go back at once along the edge they came from. If there is no such walk, as on a tree, propagation is exact at $v$ (`exact_of_no_walk`).
- **The limit** (`graph_tendsto`, `graph_covers`). The covariance of propagation at each variable is the limit of the exact covariances on finite covers of the graph, averaged over the copies. The permutations depend only on the set of edges.

**When the sum converges** (`Contracting`, `Contracting.summing`). It is enough that there are positive weights, one for each step and index, that shrink by a factor below $1$ with each step that does not go back. This is a condition on the matrix
with the absolute values of the entries of the $T_l$, from each step to the steps that can follow it. By hand, it says that this matrix has a spectral radius below $1$. For the three rows of the table the radius is $0.926$, $0.821$ and $0.901$. An
example in Lean is the complete graph with four scalar variables, $1$ on the diagonal and all couplings $2/9$. There the beliefs have the precision $5/6$ (`complete_example`), so the variance of propagation is $1.2$. The exact one is
$1.11429$, and random covers with $1000$ copies gave $1.19991$, the mean of five.

*Known before.* Covariances as sums over walks, and belief propagation in these terms: Malioutov, Johnson and Willsky, [Walk-Sums and Belief Propagation in Gaussian Graphical Models](https://jmlr.org/papers/v7/malioutov06a.html), 2006. Walks that do
not go back, for the determinant: Johnson, Chernyak and Chertkov, [Orbit-Product Representation and Correction of Gaussian Belief Propagation](https://arxiv.org/abs/0904.3769), 2009. Graph covers for quadratic functions: Ruozzi and Tatikonda,
[Message-Passing Algorithms for Quadratic Minimization](https://arxiv.org/abs/1212.0171), 2012. A short search did not find the error of the covariance or the limit of covers in this form. The papers were not read in full, so whether they are new is open.

In Lean: `lean/Lenticulum/GraphWords.lean`, with the names above. Not in Lean: the spectral radius, the numbers for the table and the random covers, which are from scripts that are not in the repository. When a fixed point exists is the next paragraph.
What happens if the sum does not converge absolutely is under "The limit of covers without absolute convergence" below.

**When a graph has a fixed point** (2026-12-25, not reviewed). Matrices are compared in the Loewner order: $X\preceq Y$ if $Y-X$ is positive semidefinite. A *message* is here what an edge takes from the precision of a variable, so
$B_v=S_v-\sum(\text{messages into }v)$.

- **Larger messages give larger messages** (`next_mono`): if $0\preceq y$, $x\preceq y$, and $y$ leaves positive definite beliefs, one step takes $x$ to no more than $y$. Without $0\preceq y$ this is false, also with positive beliefs. On a chain $u$, $v$, $w$ with ones on the diagonal and couplings $1$, let the messages into $v$ be $y=(-5,3)$ and
  $x=(-5,0)$. The beliefs at $v$ are $3$ and $6$, but the next message into $u$ is $1/(1-3)=-\tfrac12$ for $y$ and $1$ for $x$: the cavity precision $1-3$ is negative.
- **A certificate** (`Upper`) is a choice of positive semidefinite messages that leaves positive definite beliefs and that one step of propagation does not make larger.
- **Convergence** (`messages_converge`). With a certificate, the messages that start at zero increase to a fixed point. It is the least one, so its beliefs have the largest precisions.
- **Existence** (`exists_fixed_iff`). There is a fixed point with positive definite precisions *if and only if* there is a certificate.
- **A certificate from the edges** (`upper_of_pairs`). It is enough that the joint precision is a sum of one positive semidefinite term for each edge, with positive definite diagonal blocks, and a positive definite term for each variable. The term of an edge is a matrix with one block for each end. For an edge from a variable to itself this matrix has two blocks, and it is not enough that
  what it adds to $J$, the sum of its four blocks, is positive semidefinite.

A fixed point still needs no model: for the four variables with $17$ and $-6$ from above the certificate is the fixed point itself, and the messages from zero go to $4$ (by a script).

**Small couplings suffice for everything** (`small_couplings`, `small_covers`). Take numbers $\sigma_v$ with $S_v\succeq\sigma_v$ and $r_e\ge\lVert R_e\rVert$ (operator norm), and positive weights $x_v$ with
$$\sum_{e\text{ from }v\text{ to }u} r_e\,x_u<\sigma_v\,x_v\qquad\text{for every }v,$$
  where $e$ runs over the edges at $v$ in both directions, and an edge from $v$ to itself counts twice. Then propagation from zero messages converges, the sum over words converges absolutely, and the covariances of propagation are the limit of
the exact ones on finite covers. *Nothing else is assumed.* The proof compares with the scalar model with the numbers $\sigma_v$ and $r_e$. On the complete graph with four variables and $\sigma=1$ the condition holds for all couplings of norm
below $1/3$ (`complete_dominant`). It is sufficient, not necessary.

**Uniqueness** (`beliefs_unique`). Two fixed points of the same model whose sums over words converge absolutely have the same beliefs, since both are the limit on the same covers.

*Known before.* For scalar variables: walk-summable models, which include the diagonally dominant ones (Malioutov, Johnson and Willsky, as above). For vector variables: Du, Ma, Wu, Kar and Moura,
[Convergence Analysis of Distributed Inference with Vector-Valued Gaussian Belief Propagation](https://jmlr.org/papers/v18/16-556.html), 2018, show that the precisions of the messages converge to a unique limit for linear measurements with Gaussian noise. Only the abstracts
were read. So the convergence is not claimed as new.

In Lean: `lean/Lenticulum/GraphExistence.lean` and `lean/Lenticulum/SmallCouplings.lean`, with the names above. Not in Lean: the messages for $17$ and $-6$. The means and the speed of convergence are the next two paragraphs. A script that is not in the repository found no
violation of convergence, order and positivity in $120$ random models with a certificate from the edges, nor of existence and contraction in $60$ random models with small couplings. A condition on $J$ alone that is necessary and sufficient is under "Exactly when there is a fixed point" below.

**The means** (2026-12-25, not reviewed). Give each variable a potential $h_v$, so that the exact mean solves $J\mu=h$. Propagation sends messages for the potentials too, and the mean of the belief is $B_v^{-1}(h_v+\sum\text{messages})$.

- **Exact at every fixed point** (`exact_means`), on every graph and without small couplings, as long as the beliefs are positive definite. For each edge, take what its two messages miss in the equation $J\mu=h$. The fixed point says that this is
  multiplied by a matrix that does not have the eigenvalue one, so it is zero (`edge_exact`). So only the covariances of propagation are wrong. This is known (Weiss and Freeman 2001, see [[Bethe Free Energy]]).
- **Convergence for small couplings** (`small_means`). Under the condition `Dominant` from above, $J$ is invertible, and the means of the beliefs converge to $J^{-1}h$, for every $h$ and every start of the messages for the potentials. The precisions
  and the potentials are updated in the same steps, and the messages for the precisions start at zero.
- **Without the condition the means can diverge although the covariances converge.** For the four variables with $17$ and $-6$ from above and a random $h$, the messages for the precisions converge, but the largest mean was $108$ after $20$ steps,
  $3\cdot10^4$ after $40$ and $4\cdot10^9$ after $80$. The solution of $J\mu=h$ is below $1$. So converged covariances do not show that the means converge.

In Lean: `lean/Lenticulum/GraphMeans.lean` and `lean/Lenticulum/SmallMeans.lean`, with the names above. Not in Lean: this divergence, which is from a script that is not in the repository. That example has no positive definite $J$; "When the means converge" below has examples in Lean with one. The speed of convergence is the next paragraph. In the same script the means of $60$
random models with small couplings agreed with the exact ones to $10^{-15}$ (relative).

**The speed, and the size of the error** (2026-12-25, not reviewed). Measure the couplings by one number $0\le\theta<1$: there are weights $x_v>0$ and bounds $S_v\ge\sigma_v>0$, $\lVert R_e\rVert\le r_e$ such that at each variable
$\sum_e r_e\,x_{\text{other end of }e}\le\theta\,\sigma_v x_v$ (`Ratio`). This is the condition `Dominant` with a margin. All messages start at zero. The errors of matrices are in the operator norm, those of means in the Euclidean norm.

| what | bound |
|---|---|
| covariance of propagation against the exact one (`covariance_error`) | $\theta^{g}/((1-\theta)\,\sigma_v)$, with $g\ge1$ such that no nonempty closed walk at $v$ that never turns back at once is shorter than $g$ |
| precision after $k$ steps against its limit (`precision_speed`) | $\theta^{2k+2}\,\sigma_v/(1-\theta)$ |
| covariance after $k$ steps against its limit (`small_bounds`) | $\theta^{2k+2}/((1-\theta)(1-\theta^2)^2\,\sigma_v)$ |
| mean after $k$ steps against the exact mean $\mu$ (`mean_speed`) | $\theta^{k+1}H x_v/((1-\theta)(1-\theta^2))$, if $\lVert\mu_u\rVert\le Hx_u$ for all $u$ |

- **Longer loops make a smaller error.** In a graph without double edges and without edges from a variable to itself, $g=3$ is always allowed. On a tree every $g$ is allowed, so the covariances are exact.
- **The precisions converge at the square of the rate that is proven for the means.** The proof for the means follows what the messages miss in $J\mu=h$: that part is multiplied by the linear part of the step (`defect_next`).
- **The proof** compares everything with a model of one number per variable (`rest_step`), and for the covariances it adds up all long words (`long_sum`).

*Known before.* For scalar variables the condition is the *scaled diagonal dominance* of Moallemi and Van Roy ([[Bibliography#^moallemi2010convergence|2010]]), with their $\lambda$ for $\theta$. For convex objectives, also not quadratic ones, they prove that the estimates of the means have an error of at most a constant times
$\lambda^t/(1-\lambda)$ after $t$ steps (Theorem 1, [arXiv:0705.4253](https://arxiv.org/abs/0705.4253)). So the rate for the means is known for scalars. The theorem does not treat variables with several components, and it has no bound for the precisions or for the error of the covariances; whether other papers do was not searched.

In Lean: `lean/Lenticulum/SmallBounds.lean`, all bounds together in `small_bounds`. Not in Lean: that a bound is the best possible. A script that is not in the repository compared the bounds with $400$ random models on five graphs, with numbers and
with matrices. None was violated. The largest ratio of error to bound was $0.99$ for the covariances of the fixed point, $0.70$ for the precisions, $0.69$ for the covariances after $k$ steps and $0.89$ for the means.
Open: bounds for other starts of the precisions, and for couplings that are not small.

**Exactly when there is a fixed point** (2026-12-25, not reviewed). Unroll the graph from a variable $v$ into a tree: from each variable the tree goes on along all edges except the one it came from, up to the depth $k$. Every variable and every edge of the
tree carries the matrix of the model (`tree`).

- **The tree computes propagation** (`root_variance`). If the tree of depth $k$ has a positive definite joint precision, the exact covariance at its root is the covariance of the belief after $k$ steps from zero messages.
- **The condition** (`fixed_iff_trees`). There is a fixed point with positive definite precisions *if and only if* all these trees have a positive definite joint precision and the covariances at their roots stay bounded, for all $k$ and $v$. It uses only
  $S$ and $R$, and no messages. Then the covariances at the roots converge to those of a fixed point (`trees_of_upper`). It is a condition on infinitely many trees, so it is not a test that ends.
- **Phases do not matter** (`fixed_phase`). Multiplying a coupling by a number of absolute value one changes nothing, so the signs of scalar couplings play no role.
- **Regular graphs** (`regular_fixed_iff`). For scalar variables with $q+1\ge3$ ends of edges each (an edge from a variable to itself has both ends there and counts twice; three such edges at one variable give $q+1=6$), $\sigma$ on the diagonal and couplings of absolute value $r>0$, there is a fixed point if and only if $\sigma\ge2\sqrt q\,r$. The number of variables and the way
  the edges are placed do not matter. Small couplings in the sense of `Dominant`, with equal weights, need $\sigma>(q+1)\,r$, which is more.
  The number $2\sqrt q$ is the known spectral radius of the infinite tree with $q+1$ edges at each variable, which is the unrolled graph (Kesten [[Bibliography#^kesten1959symmetric|1959]] for free groups; McKay [[Bibliography#^mckay1981expected|1981]] has it as the end of the limiting spectrum of large
  regular graphs; both as cited by later texts, not read).
- **Whether $J$ is positive definite does not decide.** On the complete graph with four variables the threshold is $\sigma^2\ge8r^2$. With $17$ and $-6$ there is a fixed point, but $J$ is not positive definite (`fixed_not_posDef`). With $16$ and $6$ it is the other
  way round (`posDef_not_fixed`).
- **Not unique.** With $17$ and $-6$ the cavity precisions $9$ and $8$ both give a fixed point, with the beliefs $5$ and $3.5$ (by hand: both solve $w=17-72/w$). So uniqueness needs a condition such as that of `beliefs_unique`.

*Known before.* The unrolled tree is the computation tree of the literature. For scalar variables, Malioutov, Johnson and Willsky (as above) give a condition on it that they call essentially necessary for the convergence of the variances, and Su and Wu,
[On Convergence Conditions of Gaussian Belief Propagation](https://repository.hku.hk/handle/10722/214163), 2015, are cited for a necessary and sufficient one. Only search results were read. So the condition is not claimed as new, also not for matrices.

In Lean: `lean/Lenticulum/GraphTrees.lean` and `lean/Lenticulum/RegularGraphs.lean`, with the names above. Not in Lean: the second fixed point. By scripts that are not in the repository: in $150$ random models with numbers and matrices, trees up to depth $4$
were positive definite exactly when the beliefs were, in all $734$ cases ($7$ of them not positive), with the same covariances up to $5\cdot10^{-14}$; and propagation on five regular graphs agreed with the threshold at $1.0005$, $0.99$ and $0.95$ times its value.
Open: a test that ends, for graphs that are not regular and for matrices.

**The limit of covers without absolute convergence** (2026-12-25, not reviewed). The covariance of propagation is still the limit of the exact ones on covers if two weaker conditions hold (`cover_limit`, `graph_limit`):

- **The squares of the words can be summed** (`Squares`): $\sum_w|(T_w)_{ij}|^2<\infty$ over the reduced words, for all $i,j$. Absolute convergence is more (`squares_of_summing`).
- **The exact covariances are bounded in the mean over the copies.** For all large covers the joint precision $J_N$ with $N$ copies is invertible, and the sum of the squared entries of $J_N^{-1}$ is at most $C\,N$, with one $C$ for all of them. A common lower
  bound $J_N\succeq\delta>0$ is enough (`graph_limit_of_le`), but $J_N$ need not be positive definite.

As before, the normalised traces of the nonempty reduced words have to vanish (`Vanishing`).

*The proof.* Cut the sum over words off at a length $K$. Applied to $J_N$ it gives the identity, up to an error with words of the lengths $K$ and $K+1$ only (`mul_partial`). In the limit different words are orthogonal, so the mean square of the error is
bounded by the sum of the squares of these words (`tendsto_squares`), which is small for large $K$. The second condition carries this over to $J_N^{-1}$ by the Cauchy–Schwarz inequality.

**Regular graphs** (`regular_limit`). For scalar variables with $q+1\ge3$ ends of edges each, the first condition holds at the fixed point with the largest precisions, that with the cavity precision $\tfrac12\bigl(\sigma+\sqrt{\sigma^2-4qr^2}\bigr)$, and the limit is its variance. This is so whenever $\sigma>2\sqrt q\,r$, that is, strictly above the threshold for a fixed point. Absolute convergence needs $\sigma>(q+1)\,r$ there (by hand:
the $q$ ways to go on, each with the transport $r/w$, have to sum to less than $1$). For the complete graph with four variables, random covers and the mean of five of them, by a script that is not in the repository:

| $\sigma$, coupling | absolute convergence | $100$ copies | $800$ copies | propagation | smallest eigenvalue with $800$ copies |
|---|---|---|---|---|---|
| $17$, $-6$ | no | $0.2725$ | $0.2005$ | $0.2$ | $-1$ |
| $17$, $6$ | no | $0.3616$ | $0.2005$ | $0.2$ | $0.04$ |
| $17.5$, $6$ | no | $0.13238$ | $0.13206$ | $0.13194$ | $0.53$ |
| $18.5$, $6$ | yes | $0.09830$ | $0.09853$ | $0.09853$ | $1.53$ |

In the first row every cover has the eigenvalue $-1$, because vectors that are constant over the copies come from the graph itself, but its share of all eigenvalues goes to zero. The large values with $100$ copies come from single eigenvalues near zero, which
is what the second condition excludes.

In Lean: `lean/Lenticulum/CoverLimit.lean`, with the names above. Not in Lean: that random covers satisfy the second condition, the table, and that absolute convergence fails in its first three rows. *Known before:* Bordenave and Lelarge ([[Bibliography#^bordenave2010resolvent|2010]], [arXiv:0801.0155](https://arxiv.org/abs/0801.0155)) show for the adjacency and Laplace matrices of graphs that the
spectral measures converge if the graphs converge locally, and compute the limit on trees from an equation for the resolvent that has the form of propagation. Permutation covers with vanishing traces converge locally to the unrolled tree. So the idea is known. Their Theorems 1 and 2 are for scalar matrices of graphs and for the spectral measure, that is, for the resolvent away from the real line;
the statement here is at zero, with matrix weights, and needs a condition there. Whether it is known in that form was not searched. Open: the
threshold $\sigma=2\sqrt q\,r$ itself, and which covers satisfy the second condition. When the squares can be summed is the next paragraph.

**A margin is the same as summable squares** (2026-12-25, not reviewed). A model has a *margin* if its diagonal blocks $S_v$ can be replaced by $S_v-\delta$ for some $\delta>0$ and propagation still has a fixed point with positive precisions. For all finite
graphs and matrix-valued variables:

- **A model has a margin if and only if it has a fixed point whose squares of the words can be summed** (`squares_iff_margin`).
- Such a fixed point has the largest precisions of all fixed points of the model (`graph_largest`), so there is at most one (`squares_unique`).
- So with a margin only the condition on the covers remains: the covariances of this fixed point are the limit of the exact ones on all covers with vanishing traces whose covariances are bounded in the mean over the copies (`margin_limit`).

*The proof.* Let $W_l$ be the cavity precisions of the fixed point, $W'_l$ those of the model with the smaller diagonal, and $\Delta_l=W_l-W'_l$. The inverse lies above its tangent, $W'^{-1}-W^{-1}\succeq W^{-1}\Delta W^{-1}$, so
$\Delta_l\succeq\delta+\sum_a T_a^*\Delta_a T_a$, with the sum over the steps $a$ that can come before $l$ (`difference_ge`). For the fixed point with the largest precisions $\Delta_l\succeq0$. So this can be repeated, and what is left over at the end can be dropped. This bounds $\delta\sum_w T_w^*T_w$ by $\Delta$. For the other direction finitely many of these sums give weights that
shrink under a step, and moving the cavity precisions a little along these weights gives a fixed point for a smaller diagonal (`margin_of_squares`).

*An example, by hand.* The complete graph with four variables, diagonal $17$ and couplings $-6$, has the two cavity precisions $9$ and $8$. The squares over words of length $k$ grow like $(2\cdot36/w^2)^k$, with $0.889$ for $w=9$ and $1.125$ for $w=8$, so only the first can be summed.

*At the threshold* of a regular graph, $\sigma=2\sqrt q\,r$, there is no margin, since below it there is no fixed point (`regular_fixed_iff`). So the squares cannot be summed there, and `graph_limit` does not apply. This step is by hand. The limit holds all the same, see "The limit without a margin" below.

In Lean: `lean/Lenticulum/Margin.lean`, with the names above. A script that is not in the repository computed the growth factor of the squares for $16$ random complex models on four small graphs, with blocks of size one and two: always below $1$, at most $0.961$, $0.725$
and $0.370$ at a distance of about $0.001$, $0.1$ and $1$ from the smallest diagonal with a fixed point. Whether this equivalence is known was not searched. The limit without a margin is under "The limit without a margin" below. Which covers satisfy the condition on them is the next paragraph.

**Which covers have the limit** (2026-12-25, not reviewed). Take a model with a margin $\delta$, and any covers whose normalised word traces vanish. Let $J_N$ be the joint precision with $N$ copies. It need not be positive definite or invertible.
In this paragraph "propagation" means its fixed point with the largest precisions, the one with summable squares, to which the messages from zero converge. There can be others: the complete graph with $17$ and $-6$ has the variances $\tfrac15$ and $\tfrac27$, and only the first is the limit.

- **Few eigenvalues are small** (`graph_few_low`): for every $c<\delta$, the number of eigenvalues of $J_N$ below $c$, divided by $N$, tends to zero.
- **Without them the limit always holds** (`graph_cut_limit`): for $0<c<\delta$, invert $J_N$ on the eigenvectors with eigenvalue at least $c$ and put zero on the others. The averages over the copies tend to the covariances of propagation.
- **With them it holds if they contribute nothing in the mean** (`graph_low_limit`): $J_N$ is invertible for large $N$, and $\frac1N\sum_{\lambda<c}\frac1{|\lambda|}\to0$. This is so if all $|\lambda|\ge g_N$ for some $g_N>0$ and the share of the eigenvalues below $c$, divided by
  $g_N$, tends to zero (`graph_gap_limit`).

So the only thing that can go wrong on a cover is a few eigenvalues very close to zero.

*The proof.* For each $t<\delta$ the model with the diagonal $S-t$ has summable squares (`squares_of_margin`), so finitely many words give an approximate inverse of $J_N-t$ whose mean square is bounded by some $M_t$ (`exists_approx`). Then at most about $2M_th^2N$
eigenvalues lie within $h$ of $t$ (`low_step`). So the limiting share of the eigenvalues below $t$, as a function of $t$, has the derivative zero for all $t<\delta$. It is constant there, and it is zero far to the left, since the mean squares of $J_N$ are bounded.

*Random covers, by hand and with a theorem that is not in Lean.* Bordenave and Collins (Annals of Mathematics 190, 2019, [arXiv:1801.00876](https://arxiv.org/abs/1801.00876); only the abstract and search results read) show that independent random permutations, on the
vectors orthogonal to the constant one, are asymptotically strongly free with probability tending to one. If this applies here with the matrices $R_i$ as coefficients, all eigenvalues below $c$ come from the vectors that are constant over the copies. Those are eigenvalues of the
joint precision of the graph itself, a fixed finite number. So the condition holds with probability tending to one whenever the joint precision of the graph is invertible.

*Measured*, by a script that is not in the repository: the complete graph with four variables, one random cover each, $c$ half the margin, the variance of the first variable averaged over the copies:

| $\sigma$, coupling | copies | eigenvalues below $c$, per copy | without them | all | propagation |
|---|---|---|---|---|---|
| $17$, $-6$ | $200$ | $0.0050$ | $0.1973$ | $0.1960$ | $0.2$ |
| $17$, $-6$ | $800$ | $0.0025$ | $0.2010$ | $0.2458$ | $0.2$ |
| $17.5$, $-6$ | $800$ | $0.0013$ | $0.1318$ | $0.1312$ | $0.1319$ |
| $18$, $6$ | $800$ | $0$ | $0.1110$ | $0.1110$ | $0.1111$ |

In the second row one eigenvalue close to zero moves the full average; the margin is only about $0.03$ there.

In Lean: `lean/Lenticulum/CoverSpectrum.lean`, with the names above; `exists_approx` is in `CoverLimit.lean`. The limit without a margin is the next paragraph, and random covers in Lean are the one after it.

**The limit without a margin** (2026-12-25, not reviewed). Neither the margin nor the squares of the words are needed. Take any model with a fixed point, with or without a margin, and any covers whose normalised word traces vanish. One fixed point has the largest
beliefs of all (`Largest`, `exists_largest`); propagation that starts with zero messages converges to it. Let $J_N$ be the joint precision with $N$ copies.

- **Bounded covariances are enough** (`graph_limit_largest`): if $J_N$ is invertible for large $N$ and the squared entries of $J_N^{-1}$ sum to at most $C\,N$, then the averages of $J_N^{-1}$ over the copies tend to the covariances of the largest fixed point. This is
  `graph_limit` without its condition on the words.
- **Few eigenvalues are small** (`graph_few_small`): the share of the eigenvalues below $c$ is as small as one likes, for small $c$ and then large $N$.
- **Without them the limit always holds** (`graph_cut_tendsto`): the averages without the eigenvalues below $c$ are as close as one likes to the covariances of the largest fixed point, for small $c$ and then large $N$. In contrast to a model with a margin, $c$ has to go
  to zero.
- **With them it holds if they contribute little** (`graph_tail_limit`): $J_N$ is invertible for large $N$, and $\frac1N\sum_{\lambda<c}\frac1{|\lambda|}$ is as small as one likes, for small $c$ and then large $N$.

*The proof.* The model with the diagonal $S+\varepsilon$ has the margin $\varepsilon$, so the results above apply to $J_N+\varepsilon$. As $\varepsilon\to0$ its least messages increase to those of the largest fixed point (`approached`). In particular the mean of $1/(\lambda+\varepsilon)$
over the eigenvalues with $\lambda\ge-\tfrac12\varepsilon$ stays bounded (the share of the others tends to zero for each $\varepsilon$, and they are left out), so few eigenvalues are near zero (`few_small`), and what those contribute goes to zero with $c$, because the mean of $1/(\lambda+\varepsilon)$ converges as $\varepsilon\to0$ (`cut_tendsto`).

*Measured at the threshold*, by a script that is not in the repository: the complete graph with four variables, diagonal $12\sqrt2$, couplings $\pm6$, one random cover with $900$ copies each. The mean variance of all variables without the eigenvalues below $c$; propagation gives
$0.2357$:

| coupling | $c=1$ | $c=0.3$ | $c=0.1$ | $c=0.03$ | all |
|---|---|---|---|---|---|
| $6$ | $0.1132$ | $0.1585$ | $0.1884$ | $0.2146$ | $0.2345$ |
| $-6$ | $0.1134$ | $0.1569$ | $0.1897$ | $0.2150$ | $0.2147$ |

With $300$ copies the full averages were $0.1877$ and $0.1760$, because of single eigenvalues close to zero.

In Lean: `lean/Lenticulum/NoMargin.lean`, with the names above. Without any fixed point there is no covariance of propagation to compare with. For what is known see "The limit of covers without absolute convergence". Open: that random covers satisfy one of the conditions at the threshold. The theorem of Bordenave and
Collins does not give this by itself, since the eigenvalues may come close to zero there.

**Random covers** (2026-12-25, not reviewed). For each edge take an independent uniform permutation of $N$ copies. The probability that the following fails tends to zero as $N\to\infty$, for any $\eta>0$:

- **With a margin $\delta$** and $0<c<\delta$: the number of eigenvalues of the joint precision below $c$ is at most $\eta N$ (`random_few_low`), and the covariances without these eigenvalues, averaged over the copies, are within $\eta$ of those of the largest fixed point (`random_cut_margin`).
- **For every model with a fixed point**, with or without a margin: the same for every $c$ below some $c_0(\eta)>0$, with the largest fixed point (`random_few_small` for one such $c$, `random_cut`).
- **The full covariances** (`random_bounded`): for every $C$, the cover either has covariances that are not bounded by $C$ in the mean (or do not exist), or its averages are within $\eta$ of those of the largest fixed point.

*The proof.* Follow a nonempty reduced word with $k$ letters from one copy. As long as the walk has not come back to a copy it has seen, its next step uses an entry of a permutation that is not known yet. Exchanging that entry with one for a new copy shows that it comes back with a small
probability (`count_step`). So for $N>k$ the mean normalised trace of the word is at most $k^2/(N-k)$ (`mean_trace`). A property that holds from some point on in every sequence of permutation covers with vanishing traces then holds with probability tending to one (`typical`), and the paragraphs above
give such properties. That the traces vanish is well known for random permutations: Nica ([[Bibliography#^nica1994cycles|1994]]) has the limit law of the number of cycles of a given length in a word, fixed points included (as later papers cite it; not read). This proof was made for the note.

*Checked*, by a script that is not in the repository: for two permutations, $N=4$ and $N=5$, and all reduced words with up to three letters, counted over all choices, the mean trace is at most $0.8$ of the bound. For a word with six letters, the mean of $300$ samples is $0.0025$ for $N=400$, against the
bound $0.0914$.

In Lean: `lean/Lenticulum/RandomWalks.lean` and `lean/Lenticulum/RandomCovers.lean`, with the names above; there the number of copies is written $N+1$. **Not proved:** that the covariances of random covers are bounded in the mean with probability tending to one. With a margin this should follow from the theorem of
Bordenave and Collins, if the joint precision of the graph itself is invertible (see "Which covers have the limit"). At the threshold it is open.

**When the means converge** (2026-12-25, not reviewed). Hold the messages for the precisions at a fixed point with positive beliefs. One sweep of the messages for the potentials is then an affine map. Its linear part $L$ is the sweep for $h=0$; it does not
depend on $h$. If $J$ is invertible, the map has exactly one fixed point, and there the means are exact.
*Known before.* Malioutov, Johnson and Willsky (as above) prove that the means converge for walk-summable models. Later papers credit Su and Wu (2015, as above) with a necessary and sufficient condition for the convergence of propagation without damping, and they treat damping too; only search results were read. So the condition with the
eigenvalues of $L$ is not claimed as new.

- **The condition.** The potentials converge from every start if and only if all eigenvalues of $L$ are smaller than one in absolute value (`means_iff`). With the damping $\nu\mapsto(1-\eta)\nu+\eta(\text{sweep of }\nu)$ they converge from every start for some
  $\eta>0$ if and only if all eigenvalues of $L$ have a real part below one, and then they do for every small $\eta$ (`damped_iff`).
- **A positive definite $J$ with converging precisions is not enough** (`four`). Take four variables with $43$ on the diagonal of $J$ and $15$ off it. The messages for the precisions converge from zero to $9$, with the beliefs $16$. But $L$ has the
  eigenvalue $-\tfrac65$, so without damping the means diverge from almost every start. All eigenvalues have a real part of at most $\tfrac35$, so every small damping makes them converge.
- **Damping does not always help** (`ten`). Take ten variables in five pairs, with $4908$ on the diagonal, $1430$ between partners and $-784$ between all others. $J$ is positive definite, and the messages for the precisions converge from zero to $715$ between
  partners and $256$ between the others, with the beliefs $2145$. But $L$ has the eigenvalue $\tfrac87$: the message $-7$ between partners and $2$ between the others grows by this factor in each sweep. So the potentials do not converge from every start for any
  damping $\eta>0$, and neither do the means, because the messages into a variable do not cancel for this eigenvector: $-7+8\cdot2=9$.
- **How often.** In $20\,000$ random models with three to six variables and a positive definite $J$ the precisions converged in $18\,262$. Among these the means diverged without damping in $34$, and in none for every damping. So such models are rare in this
  family. The ten variables were found by a search that looked for them.

So converged precisions with positive beliefs do not show that the means converge, and if they do not, damping may not repair it. Whether they converge can be computed from $L$ before any data is known.

In Lean: `lean/Lenticulum/MeanConvergence.lean`, with the names above. The theorems `four` and `ten` say less than the two examples: that the *potentials* do not converge from *some* start (for `ten` with every damping), not from almost every start, and not that the means diverge. For the four variables
`four_re` proves a real part below one, not the bound $\tfrac35$. The rest is by hand and by the script. `bench/bp_means_diverge.jl` checks the two fixed points and eigenvectors in rational arithmetic and has the random models. Not covered: damping of the precisions and the potentials together from
the start, and other schedules than flooding. A condition on $J$ alone is the next paragraph.

**A condition on $J$ for damping** (2026-12-25, not reviewed). Let all variables be scalars and scale $J$ to ones on the diagonal. Write $c_{uv}=\lvert J_{uv}\rvert$ for $u\neq v$. Let $M$ be the matrix with

$$M_{vv}=1-\sum_{w\neq v}\tfrac12c_{wv}(1+2c_{wv}),\qquad M_{uv}=\tfrac12J_{uv}(1-2c_{uv}).$$

Assume that every $c_{uv}$ is at most $\tfrac7{20}$, that for each variable $u$ and each other variable $v$ the squares of the couplings of $u$, without that to $v$, add up to at most $\tfrac14$, and that $M$ is positive definite. If $u$ is not coupled to some $v$, this asks for all its squares together to be at most $\tfrac14$. That is more than the proof needs, and
`damping_vector` below asks for it only at the ends of edges: a variable with four couplings of $0.28$ and a further variable without a coupling meet that condition, but not this one. Then (`damping`):

- $J$ is positive definite, and the messages for the precisions converge from zero to a fixed point with positive beliefs;
- for every data the potentials have exactly one fixed point, where the means are exact, and with every small damping they converge to it from every start.

*Idea of the proof.* The second assumption bounds the messages for the precisions by $2J_{uv}^2$, so every cavity precision is between $\tfrac12$ and $1$. Suppose that the sweep of the potentials has an eigenvalue $z$ with $\operatorname{Re}z\ge1$. Eliminating the
messages of its eigenvector leaves an equation for the vector $m$ of the means. The real part of $m^*(\dots)m=0$ is $m^*Mm$ plus one term for each pair of variables. Each of these terms is nonnegative (`pair_bound`), where $c\le\tfrac7{20}$ is used, so $m=0$,
and the eigenvector is zero (`eigen_re`).

- **What it covers.** If each row of $J$ is strictly diagonally dominant and no $c_{uv}$ is above $\tfrac12$, then $M$ is positive definite (`mix_dominant`; three variables with $c=\tfrac12$ give $M=0$, so strictness is needed); the first two assumptions have to be checked separately. The four variables with $43$ and $15$ from above meet all three.
  They are not walk-summable, and without damping their means diverge. So the condition reaches models where damping is needed.
- **What it does not cover.** It is sufficient, not necessary, and it does not contain walk-summability: one variable coupled to $100$ others with $0.05$ each is walk-summable, and $M$ is not positive definite. The ten variables from above violate the second and the
  third assumption, as they must violate one.
- **Random models** (`bench/bp_damping_condition.jl`, three to eight variables, no coupling above $0.4$). With mixed signs $17\,653$ of $20\,000$ met the condition, $4$ of them not walk-summable. With all couplings positive and of similar size $14\,500$ of $20\,000$ met
  it; $1372$ of these were not walk-summable, and all $1372$ diverged without damping. No model that met the condition had an eigenvalue with a real part of one or more. The largest was $0.70$, so the condition is not sharp there. Damping also worked for $2179$ and $1046$ models
  that did not meet it.

In Lean: `lean/Lenticulum/DampingCondition.lean`, with the names above, `mix` for $M$, and `mix_four` for the third assumption of the four variables; the other two assumptions of that example are only checked in the script. Not covered: whether
$\tfrac7{20}$ and $\tfrac14$ can be raised. The next paragraph has the size of the damping, and the one after it variables with several components.

**How much damping is enough** (2026-12-25, not reviewed). Under the condition of the last paragraph every damping $0<\eta\le\tfrac1{15}$ makes the potentials converge from every start, with
$\nu\mapsto(1-\eta)\nu+\eta(\text{sweep of }\nu)$ (`damping_size`). The number is the same for all models that meet the condition. It does not depend on how many variables there are, on their degrees, or on how close $M$ is to being singular.

*Idea of the proof.* The damped sweep contracts for an eigenvalue $z$ of the sweep exactly if $\eta\lvert z-1\rvert^2<2(1-\operatorname{Re}z)$, a disc that touches the line $\operatorname{Re}z=1$ in $1$. First, $\lvert z\rvert\le3$ for every eigenvalue
(`eigen_le`): measure each message in units of its coupling and use the diagonal of $M$ and the second assumption. Then the inequality for one pair, which the last paragraph has for $\operatorname{Re}z\ge1$, also holds for every $z$ with
$\lvert z\rvert\le3$ outside the disc for $\eta=\tfrac1{15}$ (`pair_size`), and the rest of the proof is the same.

The number is safe, not sharp. For a given model a damping works exactly if it is below the smallest $2(1-\operatorname{Re}z)/\lvert z-1\rvert^2$ over the eigenvalues $z$ of $L$; the smallest value itself does not work. Among the $32\,153$ random models of `bench/bp_damping_condition.jl` that met the condition this was
never below $0.74$, and no eigenvalue was above $1.68$ in absolute value. Complete graphs with equal positive couplings at the edge of the condition need more damping: among those with $3$ to $40$ variables the smallest value was $0.67$, for six variables,
with an eigenvalue of $1.97$ in absolute value (a script of the orchestrator, not in the repository). Whether there are models for which it is much smaller is not known.

In Lean: `lean/Lenticulum/DampingSize.lean`, with the names above. The last two paragraphs of this section have how fast the damped sweeps converge, and damping while the precisions still change.

**The condition for variables with several components** (2026-12-25, not reviewed). The last two paragraphs hold for variables of any dimensions, with the same numbers (`damping_vector`). Scale each variable so that its own block of $J$ is the identity. An edge $i$
between $u$ and $v$ has a matrix $R_i$ as its coupling, and $c_i>0$ is its largest singular value, or any larger number. An edge with $R_i=0$ is left out. Several edges between the same two variables are allowed, an edge from a variable to itself is not. Let $M$ have the diagonal blocks
$\bigl(1-\sum_i\tfrac12c_i(1+2c_i)\bigr)I$, with the sum over the edges of the variable, and the blocks $\tfrac12(1-2c_i)R_i$ for the edges. Assume that every $c_i$ is at most $\tfrac7{20}$, that at each end of an edge the squares $c_j^2$ of the other edges add up to at
most $\tfrac14$, and that $M$ is positive definite. Then $J$ is positive definite, the messages for the precisions converge from zero to a fixed point with positive beliefs, and for every data the potentials have exactly one fixed point, to which they converge
from every start with every damping $0<\eta\le\tfrac1{15}$.

*Idea of the proof.* For scalars the inequality for one pair was a determinant. Here the two cavity precisions and $R$ do not commute, so there are no common directions. Choose coordinates in which the cavity precisions are the identity and the coupling is diagonal,
with the entries $\ell_k$ (`simultaneous`). The messages then split into directions, but the length of the means does not: it becomes a form $A$ with $1\le A\le2$ and $\pm\operatorname{diag}(\ell)\le cA$. These bounds say that $2-A$ is at most $1$, $2-\operatorname{diag}(\ell)/c$ and
$2+\operatorname{diag}(\ell)/c$. A positive form is convex, so $2-A$ is also at most the weighted harmonic mean of the three (`weights`). With weights that are linear in $1-\operatorname{Re}(1/z)$ this is enough for every direction at once. What remains are four polynomials in two
variables that have to be nonnegative on a rectangle (`polyA`, `polyB`). A script wrote each of them as a sum of nonnegative products, and Lean checks these sums.

*Random models* (`bench/bp_damping_vector.jl`, three to six variables with one to three components). Of $5000$ models with random couplings $4379$ met the condition, and all of these converge without damping. Of $5000$ models whose couplings nearly agree in a common direction
$4373$ met it, and $169$ of these diverge without damping. In none of them did the precisions fail to converge or the damping $\tfrac1{15}$ fail to contract. Every damping below $0.80$ would have worked.

In Lean: `lean/Lenticulum/DampingVector.lean`, with `DampingEdge.lean` for one edge and `DampingNumbers.lean` for the polynomials. The scaling to identity blocks is an assumption there, not a step of the proof. The singular value depends on this scaling only through a
rotation, so the condition does not depend on which root of the block is taken.

**How fast the damped sweeps converge** (2026-12-26, not reviewed). Take the condition of the last paragraph, and let $\delta>0$ be a number with $J\ge\delta I$, after the scaling to identity blocks. Then every eigenvalue $\lambda$ of the sweep of the potentials satisfies
$1-\operatorname{Re}\lambda\ge\delta/20$ (`gap`). With a damping $0<\eta<\tfrac1{15}$ the error of the potentials gets smaller for each sweep by at least the factor $1-\eta(1-15\eta)\,\delta/20$: the error divided by the powers of this factor tends to zero, from every
start (`damping_rate`). The bound for the factor is smallest at $\eta=\tfrac1{30}$. This is a statement about many sweeps. The error can grow in the first ones, and the constant in front of the powers is not bounded.

*Idea of the proof.* The condition gives one inequality for each edge, and the joint precision gives another, in which the coupling has its full weight. For an eigenvalue close to one, a mean of the two holds for every edge (`near`), with the weight $\kappa=N/(N+\tfrac1{25})$, $N=|\lambda-1|^2$, for
the first. The weight is the same for all edges, so the inequalities still add up. For an eigenvector with the means $\mu$ this gives $\kappa\,\mu^*M\mu+(1-\kappa)\,\mu^*J\mu\le(1-\kappa)\,20\,(1-\operatorname{Re}\lambda)\,|\mu|^2$, where the diagonal blocks of $M$ are positive, so that the sum over the edges is at most
$|\mu|^2$. Since $M$ is positive and $J\ge\delta I$, the claim follows. The step uses $N\le30\,(1-\operatorname{Re}\lambda)$, which is the disc for the damping $\tfrac1{15}$. For one edge, a lower bound for its metric (`lower`) leaves an inequality in four numbers. It is concave in $1-\operatorname{Re}\lambda$, so two
polynomials in three variables remain, and each is a sum of products of nonnegative numbers on seven boxes (`RateNumbers.lean`).

The first version of this proof used the second inequality alone and gave $\tfrac1{1350}$. It lost most where an eigenvalue close to one lies near the edge of the disc, and there the condition helps.

*Random models* (`bench/bp_damping_vector.jl`, now with $5000$ more models whose couplings are scaled up to just below the edge of the condition). In the $13\,745$ of $15\,000$ models that met the condition, $1-\operatorname{Re}\lambda$ was never below $0.67\,\delta$. Four scalar variables, each coupled to all others with $+0.35$, give $\tfrac{10}{91}(4+\sqrt2)\,\delta\approx0.595\,\delta$ (first from a script of the orchestrator, not in the repository). So the factor $\tfrac1{20}$ is about
twelve times smaller than the worst case found. A search over the weights on a grid (not in the repository) suggests that this way of proof gives at most about $\tfrac1{10}$. Not covered: the time in which the precisions still change, and a bound that does not get worse with $\delta$.

In Lean: `lean/Lenticulum/DampingRate.lean`, with `RateNumbers.lean` for the polynomials.

**Damping while the precisions still change** (2026-12-26, not reviewed). The paragraphs above update the potentials with the precisions at their fixed point. In practice one sweep updates both. Take the condition for variables with several components, and let each sweep update the
precisions with a damping $0<\theta\le1$ and the potentials with a damping $0<\eta\le\tfrac1{15}$, both from the messages of the sweep before. The precisions start at zero and the potentials anywhere. Then both converge. The limit does not depend on $\theta$, on $\eta$ or on the start
of the potentials, and the means converge to the exact means $J^{-1}h$ (`together`).

*Idea of the proof.* Two facts, and neither needs the condition. First, the precisions converge from zero with every damping $\theta$, to the same limit as without damping, whenever they converge without damping to a fixed point with positive beliefs: the messages still increase, and they stay below every fixed
point (`precisions_damped`). Second, the potentials follow. If the damped sweeps converge from every start with the precisions at their fixed point, they converge along any precisions that tend to it (`follow`). A sweep is then an affine map that changes from step to step, and its linear part tends to a map $A$ whose
powers tend to zero. In the norm $\sum_{j<N}|A^jv|$, with $N$ so large that $|A^Nv|\le\tfrac12|v|$, the map $A$ contracts, and so do all later sweeps (`perturbed`). So everything above about when damping is enough carries over to sweeps that update both.

*Random models* (`bench/bp_damping_together.jl`, three to six variables with one to three components, couplings just below the edge of the condition, $80$ models for each $\eta$). The means reached $J^{-1}h$ in all of them. With $\eta=\tfrac1{15}$ the largest error of a mean was below $10^{-6}$ after a
median of $296$ sweeps, for $\theta=1$ and $\theta=\tfrac12$ as well as with the precisions at their fixed point from the start. So in these models nothing is gained by waiting for the precisions. A small $\theta$ can be the slower part: with $\eta=\tfrac12$, which the theorem does not cover, the
median was $39$ sweeps for $\theta=1$ and $293$ for $\theta=\tfrac1{15}$. Not covered: precisions that do not start at zero (except when they are known to converge). The next paragraph has a rate, and the one after it updates one message at a time.

In Lean: `lean/Lenticulum/DampingTogether.lean`.

**How fast these sweeps converge** (2026-12-26, not reviewed). The condition for damping lets the squares $c_j^2$ of the other edges at an end of an edge add up to exactly $\tfrac14$. Then there may be no geometric rate. Take five variables, each two of them coupled with $c=1/\sqrt{12}$. They meet the condition. Without
damping the precision message after $k$ sweeps is $\tfrac16-\tfrac1{6(k+1)}$, so its error is $\tfrac1{6(k+1)}$, and divided by $r^k$ it grows without bound for every $r<1$ (`critical`).

With a gap there is a rate. Let the squares add up to at most $q(1-q)$ with $q<\tfrac12$, and let the rest of the condition hold. Then the error of the precision message of edge $i$ after $k$ sweeps with the damping $\theta$ lies between zero and

$$\frac{\rho^k}{1-q}\,c_i^2\,I,\qquad\rho=1-\theta\,\frac{1-2q}{1-q},$$

from the first sweep on (`precision_rate`). For the potentials and the means, let $J\ge\delta I$ with $\delta>0$, and let the damping of the potentials be $0<\eta<\tfrac1{15}$. Their errors divided by $r^k$ tend to zero, from every start of the potentials, for every $r$ that is larger than $\rho$ and at least
$1-\eta(1-15\eta)\,\delta/20$ (`together_rate`). So the slower of the two parts sets the bound. This part is again a statement about many sweeps, with no bound for the constant in front.

*Idea of the proof.* The inverse is a convex function of a positive matrix, so it lies above its tangent at the limit (`inv_tangent`). If all errors of the precisions are at most $D\,c_j^2$, a cavity precision is off by at most $D\,q(1-q)$. The cavity precisions at the limit are at least $1-q$, so the next error is at most
$D\,q(1-q)\,(c_i/(1-q))^2=\tfrac q{1-q}D\,c_i^2$ (`precision_step`). For the potentials, divide the error by $r^k$. This gives again a sweep that changes from step to step, and `perturbed` applies to it (`follow_rate`). That step needs no condition: whenever both parts have the rate $r$ on their own, the sweeps for both have it.

*Random models* (`bench/bp_damping_together.jl`). The largest error of the precisions was $0.9996$ of its bound, so the factor $\rho$ cannot be improved by much for the precisions. The factor for the potentials is far from sharp, as above. For the five variables the script gives $k/(6(k+1))$ up to rounding errors.

In Lean: `lean/Lenticulum/SweepRate.lean`.

**One message at a time** (2026-12-26, not reviewed). So far a sweep computed all messages from those of the sweep before. Often one message is updated at a time, and the next update already uses it. Take rounds in which every message has its turn once, in an order that may change from round to round. An update sets the
precision of the message without damping, and moves its potential with the damping $\eta$. The precisions start at zero and the potentials anywhere. Under the condition for variables with several components there is a bound $\eta_0>0$ such that for every $0<\eta<\eta_0$ and every such order both converge. The limit is
that of the full sweeps, and the means converge to $J^{-1}h$ (`one_at_a_time`). The bound $\eta_0$ depends neither on the order nor on $h$, but the theorem gives no number for it. The next paragraph has one, under another condition.

*Every graph.* The condition is needed only for the limit of the full sweeps. On every graph where the precisions converge from zero to a fixed point with positive beliefs, and where the full sweeps of the potentials converge for some damping, single updates converge for every small damping (`single_converge`). The
precisions alone need less: they converge from zero to the same limit in any order in which every message is updated again and again (`precisions_single`).

*Without damping the order matters* (`order_matters`). Four variables with precision one, each two coupled with $\sqrt3/5$, meet the condition. Number them $1$ to $4$ and update the messages in the order
$2\to4$, $4\to2$, $4\to1$, $2\to3$, $3\to2$, $1\to4$, $1\to3$, $3\to1$, $1\to2$, $4\to3$, $3\to4$, $2\to1$. With the precisions at their limit $\tfrac15$, no data and no damping, there is a start for which every round changes the sign of all potentials. So they do not converge.

*Idea of the proof.* Let $A$ be the full sweep of the potentials at the limit. A round of single updates with a small damping is $I-\eta(I-A)$ up to an error of the order $\eta^2$, in every order, because the updates of a round add up to the full step (`run`). In a norm in which a damped full sweep contracts, $I-\eta(I-A)$
contracts by $1-a\eta$ with some $a>0$. For small $\eta$ this is more than the error (`rounds`). The precisions increase and stay below the fixed point, and after enough updates they are above those of $k$ full sweeps.

*Random models* (`bench/bp_damping_vector.jl`, $1934$ models that met the condition, three random orders each). Without damping one order of $5802$ had a spectral radius of at least one, although $173$ of the models diverge with undamped full sweeps. So bad orders are rare, but a search finds them: with four variables coupled with
$0.35$ it reached a radius of $1.2$, and with five coupled with $0.288$ one of $2.1$. With $\eta=\tfrac12$ and $\eta=\tfrac1{15}$ no order with a radius of at least one was found, by chance or by the search. Outside the condition the order decides in some models too, and an order can diverge where undamped full sweeps converge.
Not covered: orders in which some messages have more turns than others (for the potentials).

In Lean: `lean/Lenticulum/SingleUpdates.lean`.

**A number for the damping of single updates** (2026-12-26, not reviewed). Take two numbers $0<r<p$ with $\tfrac12\le p<1$. Let $0<c_e\le r$ bound the coupling $R_e$ of every edge, let the squares of the other bounds add up to at most $p(1-p)$ at each end of an edge, and let the following matrix be positive semidefinite: its
block for a variable is $\bigl(1-\tfrac58\sum_e\tfrac{c_e}{r+c_e}\bigr)I$, with the sum over the edges of the variable, and its block for an edge is $\tfrac38\tfrac1{r+c_e}R_e$. Put $\kappa=1-\tfrac rp$. Then **every damping $0<\eta\le\kappa/50$ is small enough** for updates of one message at a time, in rounds of
any order, with the precisions from zero and the potentials from every start, and the means converge to $J^{-1}h$ (`damping_number`).
With the precisions at their limit there is also a rate: every round multiplies $\sum_e(|V_e|^2+|V'_e|^2)/c_e$ by at most $1-\eta\kappa$, where $V_e$ and $V'_e$ are the errors of the potentials of the two messages of the edge $e$.

*The example.* The four variables coupled with $\sqrt3/5$ meet this with $p=\tfrac35$ and $r=\tfrac9{20}$. So with the damping $\tfrac1{200}$ every order converges (`order_tamed`), also the one that does not converge without damping.

*Idea of the proof.* An eigenvalue gives no number, because the norm that belongs to it is not known. Instead, take the Euclidean norm with the weights $1/c_e$, and let $A$ be the sweep of the potentials at the limit of the precisions. The cavity precisions are between $p$ and $1$. This gives an inequality for each edge, for any
potentials (`edge_two`), and the edges add up to $\langle V,V-AV\rangle\ge\kappa\|V\|^2$ (`margin`). Also $\|A\|\le\tfrac{16}5$, even if each message sees only some of the others (`bounded`). In a round the change $D$ of the potentials is $\eta(AV-V)$ plus $\eta$ times what the earlier updates of the round add, and that is
at most $\tfrac{16}5\eta\|D\|$ in every order. Hence $\|V+D\|^2\le(1-\eta\kappa)\|V\|^2$ for $\eta\le\kappa/50$ (`Splits.round`).

*Random models* (`bench/bp_damping_vector.jl`, $2432$ models that met the new condition with the largest $p$ and the smallest $r$, $63$ of them diverge with undamped full sweeps): no violation of the inequality, of the bound for $A$ or of the rate, with three random orders each. The median of $\kappa$ was between $0.45$ and $0.79$ for the
three kinds of models, so the damping is about $0.01$. The inequality is nearly sharp, but the number is far from what is needed: with $\eta=\tfrac12$ no order with a radius of at least one was found. Neither condition implies the other. Of the models scaled to the edge of the old condition $684$ of $1000$ met the new one, and $22$ of the
other $1996$ met only the new one.
Not covered: a number that does not shrink with $\kappa$; the next paragraph has one for small couplings. Whether $\tfrac12$ is enough for every model under one of the two conditions is open. A rate is proved only with the precisions at their limit.

In Lean: `lean/Lenticulum/SingleRate.lean`.

**A damping of fixed size for single updates** (2026-12-26, not reviewed). Let every bound be $0<c_e\le\tfrac18$, let every variable have at least one component, and let the matrix of the condition for several components be positive definite: its block for a variable is $\bigl(1-\sum_e c_e(\tfrac12+c_e)\bigr)I$ and its block for an edge is
$(\tfrac12-c_e)R_e$. Then **every damping $0<\eta\le\tfrac1{150}$ is small enough** for updates of one message at a time, in rounds of any order, with the precisions from zero and the potentials from every start, and the means converge to $J^{-1}h$ (`fixed_damping`). The number is the same for all these models, also for those at the edge of
the condition, where the $\kappa$ of the last paragraph can go to zero.

*Idea of the proof.* The last proof needs $\langle V,V-AV\rangle\ge\kappa\|V\|^2$. This one uses an energy instead. With the precisions at their limit, let $\mu_v$ be the mean that belongs to the potentials $V$ without data, and
$$E(V)=\langle\mu,J\mu\rangle+\tfrac35\|V-AV\|^2,$$
with the norm that has the weights $1/c_e$. There is a form $g$ with $E(V)=g(V,V-AV)$, for which $g(U,V-AV)$ is symmetric in $U$ and $V$ (`form`, `Steady.symm`). This rests on an exact identity: a linear map that acts on each edge alone takes the potentials $V-AV$ to potentials whose sum at the variable $v$ is $(J\mu)_v$
(`Settled.answer_step`, `Settled.load_answer`). Under the condition $g(Z,Z)\ge0.07\|Z\|^2$, again edge by edge (`edge_ends`, `Steady.lower`), and $|g(U,Z)|\le6.42\|U\|\|Z\|$ (`Steady.upper`). If a round changes $V$ by $D$, then in every order
$$E(V+D)\le E(V)-\Bigl(\bigl(\tfrac2\eta-1\bigr)\cdot0.07-\tfrac{16}5\cdot6.42\Bigr)\|D\|^2$$
(`Energy.round`), and the bracket is positive for $\eta\le\tfrac1{150}$; the paragraph on the order below has the reason for its form. No step divides by a margin of the sweep. Each round also multiplies $E$ by at most a factor $q<1$ that is the same for all orders, but $q$ depends on the model and has no formula: a fixed damping is not a fixed rate.

*Random models* (`bench/bp_damping_vector.jl`, $450$ models with $5$ to $13$ variables, scaled to the edge of the condition, three random orders each): no violation of the two bounds, of the symmetry or of the decrease of the energy. The constants are far from sharp: $g(Z,Z)$ was at least $0.41\|Z\|^2$, and the upper constant at most $3.8$. The smallest
margin of the sweep was $4\cdot10^{-5}$, for couplings that are all negative. For $366$ of the $450$ models the number $\kappa/50$ of the last paragraph is $\tfrac1{150}$ or more, so the new theorem gives a larger damping only for the other $84$. With $\eta=\tfrac12$ every round had a radius below one.
Not covered: couplings above $\tfrac18$ at the edge of the condition, for which the next paragraph has a much smaller number; a larger number; and the question whether $\tfrac12$ is enough.

In Lean: `lean/Lenticulum/FixedDamping.lean`.

**The same for couplings up to 7/20** (2026-12-26, not reviewed). Now take the whole condition for several components: every bound is $0<c_e\le\tfrac7{20}$, at each end of an edge the squares of the bounds of the other edges add up to at most $\tfrac14$, the matrix of the last paragraph is positive definite, and every variable has at least one
component. Then **every damping $0<\eta\le10^{-8}$ is small enough** for updates of one message at a time, in rounds of any order, with the precisions from zero and the potentials from every start, and the means converge to $J^{-1}h$ (`wide_damping`). This is the condition under which `damping_vector` proves that damped full sweeps converge, so single updates now have
one number under the same condition, also at its edge. The number itself is far too small to be useful.

*Idea of the proof.* The energy of the last paragraph has the weight $\tfrac35$ in front of $\|V-AV\|^2$. The energy is now
$$E(V)=\langle\mu,J\mu\rangle+\langle\Lambda(V-AV),V-AV\rangle$$
with a symmetric operator $\Lambda$ that depends on the model. No formula for it is known; its existence follows from the lemma of Kalman, Yakubovich and Popov, which is proved here for finite dimension with a separating hyperplane (`exists_weight`). Write $B=I-A$, and $\langle Z,SZ\rangle$ for the part of $g(Z,Z)$ without $\Lambda$.
The lemma asks for an inequality at every frequency $\omega\ne0$:
$$\langle Z,SZ\rangle+2049\,\|(i\omega-B)Z\|^2\ge\tfrac1{128}\|Z\|^2 .$$
This is again a sum over the edges (`frequency`, `edge_frequency`). For one edge it comes down to a polynomial inequality in three numbers, the coupling, the frequency and a direction. The polynomial is written as a sum of nonnegative terms on four intervals (`FrequencyNumbers.poly_nonneg`). The term with $2049$ also bounds the weight,
$\|\Lambda\|\le34428$ (`bounded_weight`, `weight_size`), and this rough bound is the reason for the $10^{-8}$. That $E$ is positive follows from the convergence of damped full sweeps, because each of them makes $E$ smaller (`gap`). The rest is `Energy.round` as before, and again the factor per round depends on the model and has no formula.

*Random models* (`bench/bp_damping_vector.jl`, $1053$ models that meet the condition, $893$ of them with a coupling above $\tfrac18$, most of them scaled to its edge): no violation of the inequality at the frequencies that were tried, or of the other bounds that the proof uses. The constants are far from sharp: in the place of $\tfrac1{128}$ the smallest
number was $1.01$. With $\eta=\tfrac12$ and three random orders for each model every round had a radius below one; the largest, $0.9998$, was for couplings that are all negative.
Not covered: a useful number and an explicit weight (the next two paragraphs have both), a rate that does not depend on the model, and the question whether $\tfrac12$ is enough.

In Lean: `lean/Lenticulum/WideDamping.lean`, `lean/Lenticulum/WideEdge.lean`, `lean/Lenticulum/FrequencyNumbers.lean` and `lean/Lenticulum/WeightExists.lean`.

**The damping 1/160 for couplings up to 1/4** (2026-12-26, not reviewed). Take the condition of the last paragraph with $c_e\le\tfrac14$ in the place of $\tfrac7{20}$. Then **every damping $0<\eta\le\tfrac1{160}$ is small enough** for updates of one message at a time, in rounds of any order, with the precisions from zero and the potentials
from every start, and the means converge to $J^{-1}h$ (`quarter_damping`). The part of the condition on the squares holds by itself when all bounds are at most $\tfrac16$, so the theorem for couplings up to $\tfrac18$ is a special case, up to the slightly larger number there.

*Idea of the proof.* The energy is the one of the last paragraph, but now the weight $\Lambda$ has a formula. It has one block for each end of an edge, $\tfrac1{c}\,h(c)\,\big((1-4c)I+8cP\big)$ with the cavity precision $P$ at that end and
$$h(c)=\frac{\tfrac72(1-2c)-1}{(1-2c)^2(1+2c)} .$$
The height $h(c)$ is forced by the inequality for one edge below, in which the matrix of the condition has the multiplier $\tfrac72$: at an edge with $P=\tfrac12I$ and the largest coupling, every other height fails. The inequality for one edge (`edge_weight`) is about two Hermitian matrices, the precisions $P$ with $\tfrac12I\le P\le I$ and the coupling $K$ with $\|K\|\le c$, that need not commute.
It is proved by a certificate: the difference of the two sides is a sum of squares of combinations of ten vectors, plus combinations that are nonnegative because of $\|K\|\le c$ and $(P-\tfrac12I)(I-P)\ge0$. The coefficients are polynomials in $c$, so that one certificate covers all couplings. They come from a semidefinite program and were
rounded to fractions, so that the identity is exact; Lean checks it (`QuarterNumbers.certificate`). For the form $g$, with $E(V)=g(V,V-AV)$, this gives $g(V,V)\ge\tfrac{13}{50}\|V\|^2$ and $|g(U,V)|\le\tfrac{487}{20}\|U\|\|V\|$. These are bounds for $g$, not lower bounds for the energy itself, and the two numbers give the damping $\tfrac1{160}$ with `Energy.round`. The factor per round depends on the model, as before.

In `bench/bp_damping_vector.jl`, 699 random models met the condition, 685 of them with a coupling above $\tfrac18$. There was no violation of the bounds that the proof uses. The smallest lower constant was $0.96$ (proved: $0.26$), and the largest size $10.7$ (proved: $24.35$), so the bounds leave room. With the damping $\tfrac12$ the largest
radius of a round was $0.99998$, for couplings that are all negative.
Not covered: couplings above $\tfrac14$ (on sampled edges a weight of this form still worked for $c=0.28$, with another multiplier than $\tfrac72$, and failed for $c=0.3$; the next paragraph has a richer weight), a larger number, a rate that does not depend on the model, and the question whether $\tfrac12$ is enough.

In Lean: `lean/Lenticulum/QuarterDamping.lean`, `lean/Lenticulum/QuarterEdge.lean` and `lean/Lenticulum/QuarterNumbers.lean`.

**The damping 1/750 for couplings up to 7/20** (2026-12-26, not reviewed). Take the whole condition of `wide_damping`, with $c_e\le\tfrac7{20}$. Then **every damping $0<\eta\le\tfrac1{750}$ is small enough** for updates of one message at a time, in rounds of any order, with the precisions from zero and the potentials from every start, and
the means converge to $J^{-1}h$ (`range_damping`). This replaces the number $10^{-8}$ under the same condition. For couplings up to $\tfrac14$ the last paragraph still has the larger number.

*Idea of the proof.* The energy is the same, with a larger formula for the weight. It has one block for each edge, which now mixes the two ends: $\tfrac1c\,\Omega$ with the precisions $P$ of both ends, the coupling $K$ and $W=(P-K)^{-1}$, and
$$(1-2c)^2(1+2c)\,\Omega=\alpha_1I+\alpha_2P-\frac{1+2c}{c^2}K^2+\alpha_3\,KWK+\alpha_4\,(KW+WK)+\alpha_5K-c(1-2c)\,W^2,$$
where
$$\alpha_1=9-\tfrac{161}4c+\tfrac{107}2c^2,\quad\alpha_2=8c(2-5c),\quad\alpha_3=\frac{19-45c}{2c},\quad\alpha_4=\tfrac{31}4c-2,\quad\alpha_5=\frac{\tfrac{53}4c-2-\tfrac{67}2c^2}{c}.$$
Only the value of $\Omega$ at an edge with $P=\tfrac12I$ and $K=cI$ is forced, now with the multiplier $7$ in the place of $\tfrac72$. The other numbers are a choice, rounded from a semidefinite program, and have no meaning of their own. The inequality for one edge (`RangeEdge.edge_weight`) has a certificate of the same kind as before, with sixteen vectors
in the place of ten (`RangeNumbers.certificate`), and two smaller certificates show $\|\Omega\|\le18$ (`RangeEdge.weight_len`). For the form $g$, with $E(V)=g(V,V-AV)$, this gives $g(V,V)\ge\tfrac15\|V\|^2$ and $|g(U,V)|\le\tfrac{1384}{15}\|U\|\|V\|$, again no lower bound for the energy itself. This gives the damping $\tfrac1{750}$ with `Energy.round`.

In `bench/bp_damping_vector.jl`, $1050$ random models met the condition, $556$ of them with a coupling above $\tfrac14$. There was no violation of the bounds that the proof uses. The smallest lower constant was $1.01$ (proved: $0.2$), the largest size $23.7$ (proved: $92.3$), and the largest size of the weight $15.1$ (proved: $18$). With the damping $\tfrac12$ the largest
radius of a round was $0.99995$, for couplings that are all negative.
Not covered: couplings above $\tfrac7{20}$, a larger number, a rate that does not depend on the model, and the question whether $\tfrac12$ is enough.

In Lean: `lean/Lenticulum/RangeDamping.lean`, `lean/Lenticulum/RangeEdge.lean`, `lean/Lenticulum/RangeNumbers.lean` and `lean/Lenticulum/RangeBounds.lean`.

**The order only decides signs** (2026-12-26, not reviewed). The numbers $\tfrac1{150}$, $\tfrac1{160}$ and $\tfrac1{750}$ of the last paragraphs were first $\tfrac1{500}$, $\tfrac1{500}$ and $\tfrac1{2500}$, with the same energies. The difference is a better estimate of one round (`Energy.round`).
Fix an order, and split the sweep into $A=A_<+A_>$, where $A_<$ is what a message gets from messages that come earlier in the round. If a round changes $V$ by $D$, then $D=\eta(AV-V)+\eta A_<D$ (`Splits.change`), and because $g(U,V-AV)$ is symmetric,
$$E(V+D)=E(V)-\Bigl(\frac2\eta-1\Bigr)g(D,D)+g\bigl(D,(A_<-A_>)D\bigr).$$
This is an identity, so with it nothing is lost. The matrix $A_<-A_>$ is $A$ with other signs. The bound $\|A\|\le\tfrac{16}5$ comes from the lengths of the messages alone, so it holds for $A_<-A_>$ too (`bounded`). With $g(D,D)\ge a\|D\|^2$ and $|g(U,Z)|\le G\|U\|\|Z\|$ the energy falls by at least
$\bigl((\tfrac2\eta-1)a-\tfrac{16}5G\bigr)\|D\|^2$. The older estimate bounded the terms one by one and had $\tfrac{2a}\eta-\tfrac{53}5G$.

*What is left to gain.* The two constants $a$ and $G$ are proved separately, and that costs most of the rest. One inequality per edge for the whole right side, with the bounds $\tfrac{16}5$ and $5$ (for the means) as the only facts about the graph, was tried as a semidefinite program on sampled edges with scalar variables (a script not in the repository).
With the weight of the last paragraph it allowed a damping of about $\tfrac1{200}$, and with the best weight about $\tfrac1{70}$. On finitely many edges such numbers are only upper limits for this kind of proof. So a proof that $\tfrac12$ is enough needs another idea.
In `bench/bp_damping_vector.jl` there was no violation of the new estimate, or of the bound for $A_<-A_>$, in $2199$ models with three random orders each.
Not covered: such an inequality, a rate that does not depend on the model, and the question whether $\tfrac12$ is enough.

In Lean: `Splits.change` and `bounded` in `lean/Lenticulum/SingleRate.lean`, `Energy.round` in `lean/Lenticulum/FixedDamping.lean`.

**A damping of 0.61 is not enough** (2026-12-26, not reviewed; computed, not proved in Lean). Take six scalar variables, each two of them coupled with $0.249995$. They meet the condition, close to its edge, and the smallest eigenvalue of $J$ is $0.75$, so the model is not close to singular.
There are three orders that diverge for $\eta=0.61$ when they take turns (`changing` in `bench/bp_damping_vector.jl`). The radius of the three rounds together, as a factor per round, is $0.766$ for $\eta=\tfrac12$, $0.997$ for $\eta=0.6$ and $1.010$ for $\eta=0.61$, and it is one at $\eta\approx0.6025$.
So under the condition no number above about $0.6025$ can be enough for all orders, and a proof for $\tfrac12$ has little room.

*Changing orders are worse than one order.* Each of the three orders alone has a radius of at most $0.71$ for $\eta=0.61$. The random models above repeat one order for the radius of a round, so they do not see this.

*The search.* The orders come from a search over couplings and orders together (scripts not in the repository): complete graphs with four to eight variables and a few other symmetric graphs, mostly scalar, up to four orders in turn, and longer cycles in which each round is the last one with the variables renamed.
With one order again and again the smallest damping that failed was $0.83$. Nothing failed at $\tfrac12$: apart from models with a nearly singular $J$, which are slow for another reason and were left out, the largest radius per round there was $0.86$. The search is not exhaustive. Larger graphs and long cycles without symmetry were hardly tried, and some runs had not settled.
Whether $\tfrac12$ is enough stays open.

## What would count as an answer

A statement relating the variance error of loopy Gaussian belief propagation to a sheaf-theoretic
quantity (the first cohomology, the spectrum of $L$, or the cycle structure seen by the sheaf), with
a proof or a counterexample; and a check on a small loopy graph with exact variances.

## Why it matters here

It would give the CT-ML wiki a *Cellular Sheaf* note with a concrete payoff, and Lenticulum a
diagnostic for when loopy variances can be trusted.

## Leads

Walk-sum analysis of Gaussian BP (Malioutov, Johnson & Willsky); sheaf Laplacians and diffusion
(Hansen & Ghrist); Robinson's *Topological Signal Processing*.
