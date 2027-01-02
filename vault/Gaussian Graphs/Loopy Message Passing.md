#algorithm #open-problem

> What happens off a tree. Short answer: no guarantees, several partial remedies, and one
> problem specific to this project that I have not seen treated anywhere.

> Sources: original to this vault (design and analysis; no single paper); the coupling condition in "Local convergence" is Mooij & Kappen, *Sufficient Conditions for Convergence of the Sum-Product Algorithm*, IEEE TIT 53(12), 2007, arXiv:cs/0504030. The other statements there are standard facts about iterations, worked out for the sweep's two blocks of messages. Walk-summability in "Gaussian graphs" is Malioutov, Johnson & Willsky, *Walk-Sums and Belief Propagation in Gaussian Graphical Models*, JMLR 7, 2006; the proof here is a different one, by contraction.
>
> Bibliography: [[Bibliography#^mooij2007sufficient|Mooij & Kappen 2007]] · [[Bibliography#^malioutov2006walksums|Malioutov et al. 2006]]
>
> Theory (CT-ML wiki): [Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## What is lost

On a tree, [[Schedules|two sweeps]] give the true marginals and the true free energy. Off a
tree, all three of these fail:

1. **Convergence is not guaranteed.** Flooding BP can oscillate indefinitely, and does, on
   graphs with strong couplings around short loops.
2. **Fixed points are not unique.** Multiple fixed points can exist, and which one you reach
   depends on the initialisation and the [[Schedules|schedule]].
3. **A fixed point need not give the true marginals.** It is a stationary point of the
   [[Bethe Free Energy|Bethe free energy]] (Yedidia–Freeman–Weiss), which equals the true free
   energy on a tree, but need not off a tree. The Euler characteristic $\chi=1-L$ counts
   independent cycles in a connected graph; it does not quantify the approximation error.
   [[Finding a Factor Graph]] measures the error for Gaussian candidate factors.

General discrete exact inference is #P-hard, but the presence of a loop alone does not imply
intractability: Gaussian integration remains a linear-algebra calculation, as the dense oracle
in [[Finding a Factor Graph]] demonstrates. Loopy BP trades exactness for local computation;
the trade depends on the model family and graph structure.

## Local convergence

A flooding sweep is a map $T$ on the messages. Write $f$ for the factor-to-variable messages and $v$ for
the variable-to-factor ones, in natural parameters (normalised: log-odds for a binary variable,
$(\eta, \Lambda)$ for a Gaussian). Each kind is computed from the other kind of the previous sweep, so
at a fixed point $x_0$ the Jacobian has two blocks:

$$
T(f, v) = \bigl(G(v), H(f)\bigr), \qquad
J = \begin{pmatrix} 0 & B \\ C & 0 \end{pmatrix}, \qquad B = G'(v_0),\quad C = H'(f_0).
$$

The matrix $BC$ is the linearised **round trip**: how a change of the factor messages returns after two
sweeps. The nonzero eigenvalues of $J$ are the square roots of those of $BC$, in pairs $\pm\lambda$. In
natural parameters $H$ only adds up messages, so all nonlinearity is in the factors.

> [!theorem] Local convergence of a sweep
> Let $T$ be differentiable at a fixed point $x_0$, and let every complex eigenvalue of its Jacobian have
> modulus below $q < 1$. Then there is a constant $C$ such that for every start $x$ near $x_0$ and every $n$
> $$
> \lVert T^n(x) - x_0 \rVert \;\le\; C\, q^n\, \lVert x - x_0 \rVert .
> $$

^thm-local-rate

> [!proof]
> By Gelfand's formula $\lVert J^N \rVert < q^N$ for some $N$. The derivative of $T^N$ at $x_0$ is $J^N$, so $N$ sweeps
> contract the distance to $x_0$ by $q^N$ near $x_0$, and the start stays near. The fewer than $N$ sweeps left
> over cost a constant factor.

The constant matters in practice: it can be large when $J$ is far from normal, and then a better rate
can need more sweeps ([[Composing Optimisers]] §4.1). When does the condition hold?

- **On a tree always.** If no message depends on itself, however indirectly, $J$ is nilpotent and all eigenvalues are $0$.
- **For weak couplings**, by a condition on the model alone, below.
- **Otherwise it is a property of the fixed point**, to be computed. `bench/bp_spectrum.jl` does so.

> [!theorem] Weak couplings (Mooij & Kappen)
> Let $p(s) \propto \exp\bigl(\sum_{i<j} J_{ij} s_i s_j + \sum_i \theta_i s_i\bigr)$ with $s_i = \pm 1$. If at every
> variable $i$ and for every neighbour $k$ left out
> $$
> \sum_{j \ne k} \tanh \lvert J_{ij} \rvert \;\le\; c < 1 ,
> $$
> then flooding converges from **every** start to one fixed point, and two sweeps shrink the error (the
> sum of the absolute errors of the factor messages, in half log-odds) by the factor $c$.

^thm-weak-couplings

> [!proof]
> The factor's message $\operatorname{artanh}(\tanh J \tanh h)$ has slope at most $\tanh \lvert J \rvert$ in the incoming
> half log-odds $h$. A change of the message $k \to i$ reaches the messages $i \to j$ with $j \ne k$, each scaled by
> at most $\tanh \lvert J_{ij} \rvert$. So the round trip contracts the sum by $c$, and Banach's theorem applies.

So on a single loop of binary variables, where one neighbour is left, flooding converges for every finite coupling (also in Lean); with $d$ neighbours of
equal coupling it needs $(d-1) \tanh \lvert J \rvert < 1$. The fields $\theta$ play no part.

**Sequential sweeps.** Send all factor messages first and compute the variable messages from the new ones. That costs as
many messages as one flooding sweep, and its nonzero eigenvalues are those of $BC$ itself, so its spectral radius is the
square of flooding's. Near a fixed point the two converge or diverge together, and if they converge, the
sequential sweep makes twice the progress for the same work. This is
the $\rho^2$ per sweep measured in [[Composing Optimisers]] §4.1. Orders that follow a loop can do
better still; nothing is proved about them here.

## Gaussian graphs

Take scalar variables with joint $\exp(-\tfrac12 x^\top J x + h^\top x)$ and factors on one or two variables. Here
the condition is on the matrix alone, and for the usual graphs it always holds.

> [!theorem] Pairwise Gaussian graphs converge
> Let every variable have a proper prior, of precision $u_i > 0$, and let every other factor touch two variables,
> at most one factor for each pair, and be a nonnegative quadratic, such as a linear constraint $\mathcal N(A_i x_i + A_j x_j; c, Q)$ with $Q \succ 0$.
> Then flooding from uninformative messages converges at a linear rate, whatever the loops, and the
> means of the beliefs converge to the **exact** means.

^thm-pairwise-gaussian

More generally it is enough that $J$ is **walk-summable**: the comparison matrix, with the diagonal of $J$ and
$-\lvert J_{ij} \rvert$ off it, is positive definite. The graphs of the theorem are walk-summable.

> [!proof]
> Let $\alpha_{ij}$ be the precision that the factor between $i$ and $j$ sends to $j$, without the factor's own share of
> $J_{jj}$, so that $\alpha_{ij} \leftarrow -J_{ij}^2 / D_{ij}$ with $D_{ij} = J_{ii} + \sum_{k \ne j} \alpha_{ki}$. This map $f$ is increasing.
> If $L < f(L)$ with positive $D(L)$, the iteration from $L$ increases to a fixed point $\alpha^\ast$, and
> $\lvert \alpha - \alpha^\ast \rvert \le t(\alpha^\ast - L)$ implies $\lvert f(\alpha) - \alpha^\ast \rvert \le t(\alpha^\ast - f(L))$, a contraction for every start above $L$.
> For pairwise factors $L$ is the uninformative start.
>
> Walk-summability gives weights $d > 0$ with $\sum_{k \ne i} \lvert J_{ik} \rvert d_k < J_{ii} d_i$. Then $w_{ij} = d_j \alpha^\ast_{ij} + \lvert J_{ij} \rvert d_i$ is positive, and
> the linear terms contract in the norm weighted by $w$, up to an error that vanishes with $\alpha - \alpha^\ast$. If $J x = h$, then
> $\beta_{ij} = \alpha^\ast_{ij} x_j - J_{ij} x_i$ is their fixed point, and the belief at $i$ has the mean $x_i$.

What it does not say:

- **The variances are not exact** on a graph with loops, although they converge ([[Bethe Free Energy]]). For a single loop of scalar variables the error has a closed form
  ([[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]]): the precision is the geometric mean of the exact ones for the two signs of the loop.
- **The rate can be poor.** It tends to $1$ as the priors get weak: the divider with equal resistors and priors of
  variance $10^4$ has radius $0.99984$ ([[Composing Optimisers]] §4.1).
- **For vector variables, and for factors on three or more variables, the means can diverge**: see the next section.
  Variables without a prior of their own, and several factors on one pair, are in "When the means converge".

## Vector variables and wide factors

With variables of any dimension and factors on any number of them, half of the theorem survives.

> [!theorem] Precisions always converge, means need not
> Let every variable have a proper prior and let the factors be nonnegative quadratics.
>
> 1. The **precisions** of the messages converge at a linear rate, from every nonnegative start, to one fixed
>    point. If a factor's precision for a variable alone is at most $C$ times that variable's prior precision, and there
>    are $m$ factors, the rate is at most $N/(1+N)$ per round trip, with $N = mC$. This is for starts of at most $C$
>    times the prior; for a larger start take a larger $C$.
> 2. If the messages reach a fixed point, the means of the beliefs are **exact**.
> 3. The **means can diverge**, although every prior is proper.

^thm-wide-gaussian

> [!proof]
> 1\. A message is a minimum over the other variables of the factor, so it is increasing in the cavity precisions, and
> scaling them by $k \ge 1$ scales it by at most $k$. If two runs have messages with $\alpha \preceq (1+t)\alpha'$, the
> cavities, which contain the prior, satisfy this with $\tfrac{N}{1+N}t$, and so do the next messages. The run from zero
> increases, and its limit is the fixed point.
>
> 2\. Take a fixed point of the natural parameters; the additive constants of the messages do not matter. Then the gradient of each message at $x$ is
> the gradient of its factor at the minimiser over the other variables, given $x$ and the cavities. At the means of the beliefs these minimisers, one for each
> variable of a factor, are one and the same point, because the factor's belief is strictly convex. So the means of the beliefs minimise the factor beliefs too, and summing the gradients over the
> factors gives the gradient of the joint, which is zero. The joint precision is positive definite, so this point is the mean.
>
> 3\. Take four variables with prior $\mathcal N(0, 3)$, and observe the sum of each three of them as $1$ with variance $1$. All
> messages have the same precision $a$ and linear term $b$. With $P = \tfrac13 + 2a$ a round trip gives $a' = P/(P+2)$ and
> $b' = (P - 4b)/(P+2)$. The combination $e = b - \tfrac1{28} - \tfrac9{28}a$ is multiplied by $-4/(P+2)$, and $P \le 1$, so it
> grows by $\tfrac43$ at least each time.

Three remarks:

- **Two-variable factors do not help when the variables are vectors**: a factor on three scalars can be rewritten as one vector variable with three
  links. In a scratch run of such a graph the means diverged too, by a factor $1.33$ for each two round trips.
- **Damping repairs the example.** Its round trip has the eigenvalues $-\tfrac43, -\tfrac13, \tfrac12 \pm 0.44i$ at the fixed
  point, for the linear terms, all with real part below $1$, so some damping works ("Damping" below). For Mycelium's `damping`, the weight of the old factor
  message, the mode $-\tfrac43$ needs more than $\tfrac14$: the radius of a sweep is $1.033$ at $0.2$, $0.966$ at $0.3$, $0.860$ at $0.5$ and $0.921$ at $0.8$.
  **Use `damping = 0.5`.** Runs from uninformative messages diverged at $0$ and $0.2$ and reached the exact means at $0.3$, $0.5$ and $0.8$ (computed, not proved).
  That is not so for every graph: see the end of the next section.
- **Converged precisions say nothing about the means.** A stopping rule must look at both.

Convergence of the precisions is due to Du, Ma, Wu, Kar & Moura, *Convergence Analysis of Distributed Inference with
Vector-Valued Gaussian Belief Propagation*, arXiv:1611.02010; the proof here by ratios is worked out separately. It is proved in Lean
(`lean/Lenticulum/MinSum.lean`) for messages defined by the minimum and for the homogeneous quadratic parts of the factors; linear terms do not change the
precisions (`step_quad` in `lean/Lenticulum/VectorStart.lean`, for factors with positive semidefinite precisions and proper priors). Part 3 is proved as stated. Part 2 is proved for a fixed point of the
precisions and linear terms (`isMean_of_fixed` in `lean/Lenticulum/GaussianFixed.lean`). For costs that need not be quadratic the general statement is that the stationary points of the beliefs give one of the joint, which says nothing about expectations; it is proved for messages as functions that a sweep reproduces up to a constant for each message (`lean/Lenticulum/MinSumFixed.lean`), if they are
differentiable and every minimum is attained; it is attained in finite dimension for factors bounded below and cavities that tend to infinity. The constants matter: with the prior costs $t^2 - 2t$ on $x$ and $y$ and two equal factors $(x-y)^2$, each
message at the fixed point is $a t^2 - 2at$ with $a = \tfrac{\sqrt5 - 1}2$, but every message comes out lower than the one it was computed from by $1$, so no choice of constants makes the functions equal. That this minimum is the Gaussian marginal, up to a constant, and
that a constant $C$ exists in finite dimension, are standard and not part of the Lean proof.

## When the means converge

For scalar variables, and in a second form for vectors, there is a condition that covers wide factors, several factors on one pair, variables without a
prior, and every order of the messages. Let $\Lambda$ be the diagonal of the precision matrix of the joint, and let $A_f$ hold
the couplings of the factor $f$, off the diagonal.

> [!theorem] Factorwise walk-summable graphs converge
> Let the matrix with the diagonal $\Lambda$ and the entries $-\sum_f \lvert A_f \rvert$ off it be positive definite. Start from messages
> with a precision of at least the factor's own share of $\Lambda$, and with the factor's own linear term where it has no coupling to other variables. Renew each message once at
> least in every $N$ steps, in any order, each from the current state.
> Then the means of the beliefs converge at a linear rate to the **exact** means, whatever the loops and the width of the factors.

^thm-factorwise

Under this condition there is exactly one vector of exact means (`existsUnique_mean`, and `existsUnique_isMean` for vectors).

The difference to walk-summability of the joint is that the factors are taken one by one: couplings of two factors that cancel
in the joint do not cancel here. With proper priors it is enough that the comparison matrix of each factor's precision (its couplings replaced by minus their
absolute values) is positive semidefinite. For a nonnegative factor on **two** variables it always is, which is why pairwise graphs always
converge, also with several factors on one pair. For a factor on three it need not be: for $(x + y + z - 1)^2$ it is not, and this is
the counterexample above.

> [!proof]
> Positive definiteness gives weights $d > 0$ with $\sum_f \rho_f(w) < \Lambda_w d_w$, for the load $\rho_f(w) = \sum_{u \ne w} \lvert (A_f)_{wu} \rvert d_u$. Let $a$ be the
> precision of a message to $v$ without the factor's own share, and $\varepsilon$ the error of its linear term at the exact mean. A new
> message has $\lvert a \rvert d_v \le \rho_f(v)$, so all cavities stay dominant. If every incoming message has $\lvert \varepsilon \rvert \le T (a d + \rho_f)$, the
> maximum principle for the factor's equations gives the new one $\lvert \varepsilon \rvert \le cT(a d + \rho_f)$ with one $c < 1$. The bound compares
> a message with its own precision only, so messages that wait keep theirs, and after $N$ steps all have gained the factor $c$. The
> error of a mean is at most $T d_v$.

> [!theorem] With proper priors the start does not matter
> Let in addition every variable have a proper prior, of precision $p_v > 0$, and let the precision of every factor be positive semidefinite. Then the means converge to the
> exact ones from **all** messages with nonnegative precisions, the uninformative ones among them, whatever their linear terms, and in every order that renews each message once at least in
> every $N$ steps. Every belief is proper at every step, and the linear rate holds from some step on.

^thm-any-start

> [!proof]
> The proof above needs only that $a d + \rho_f$ is positive where $\rho_f > 0$. Precisions do not depend on the linear terms, and a new message is monotone in the old ones.
> Flooding from flat messages converges to the fixed point $a^\star$ of the precisions ([[#^thm-wide-gaussian]]). Flooding from the factors' own shares has the same limit and stays in the range
> $a d \ge -\rho_f$, so $a^\star$ is in it, and as a new message computed from a state in the range, $a^\star$ is strictly inside. So flooding from flat messages is strictly inside after some number $j$ of sweeps. By monotonicity
> every other run is above it after $jN$ steps, and the theorem above applies from there.

**How many sweeps until the messages are inside the range.** Inside means $a d + \rho_f > 0$ wherever $\rho_f > 0$; from there on the error bound at the end of this part holds. Let $C$ bound the factors' own shares by the priors, $q_{fv} \le C p_v$, let $r = \tfrac{\lvert F\rvert C}{1 + \lvert F\rvert C}$, and let $T$ satisfy
$\lvert (A_f)_{wv}\rvert d_v \le T\bigl(\Lambda_w d_w - \sum_g \rho_g(w)\bigr)$ for all $f$ and $w \ne v$. Then $n + 1$ rounds of $N$ steps are enough if, wherever $\rho_f(v) > 0$,
$$
(1 + T)\,\lvert F\rvert\, C^2\, r^n\, p_v d_v \;<\; \rho_f(v) .
$$
The proof compares flooding from flat messages with flooding from the factors' own shares: the second is inside the range by $\rho_f / (1 + T)$ after every sweep, and the two approach each other with the rate $r$ of
[[#^thm-wide-gaussian]]. This bound compares the factors with the priors alone, so it is far from sharp when the priors are weak.

A better one takes $k$ sweeps to compute. Let $\theta \in [0, 1]$ be such that the precisions after $k$ sweeps from flat messages are at least $\theta$ times those after $k$ sweeps from the factors' own shares. Then $km$ rounds of $N$ steps are
enough if, wherever $\rho_f(v) > 0$,
$$
(1 - \theta)^m \bigl((1 + T)\, q_{fv} d_v - T \rho_f(v)\bigr) \;<\; \rho_f(v) .
$$
The reason: a new message is an infimum of functions that are affine in the old ones, so a sweep is concave in the messages, and the gap between the two runs shrinks by $1 - \theta$ in every $k$ sweeps. Every $k \ge 1$ may be tried. For $k = 1$ there is always a
$\theta \ge 1 - r$. On 30 random graphs with two-dimensional variables and weak priors 1 to 3 sweeps were needed; the first bound asked for 65 to 21069, the second for 2 to 114 with $k = 2$ and for at most 12 with the best $k \le 8$ (computed).

The simplest test needs no bound: run flooding from flat messages until $a d + \rho_f > 0$ wherever $\rho_f > 0$, in $j \ge 1$ sweeps. Then **every** start with nonnegative precisions and every order for which one fixed $N$ exists such that any $N$ consecutive steps renew every message is inside from step $jN$ on (`run_margin`).
At least one round is needed also if all $\rho_f$ are zero: a message without a coupling can hold any linear term until it is renewed, and the test does not see it.

**What the entry gives.** "A linear rate from step $n_0$ on", with some constant, says no more than a linear rate from the start, since a larger constant covers the first steps. The content is a bound with its constants. Let
$\nu_{fv} > 0$ be a lower bound of $a d + \rho_f$ after $j \ge 1$ sweeps from flat messages, where $\rho_f(v) > 0$, and let the errors of the linear terms after round $j$ of the actual run be at most $S \nu_{fv}$. Then $k$ steps later
$$
\lvert \text{mean}_v - x_v \rvert \;\le\; S\, c^{\lfloor k/N \rfloor}\, d_v, \qquad c = 1 - \min_w \frac{\Lambda_w d_w - \sum_f \rho_f(w)}{\Lambda_w d_w + \lvert F \rvert \max \rho} .
$$
The rate $c$ does not depend on the start, the order or $j$. $S$ does depend on the start, and no bound of it is given. The errors in $S$ are those at the exact means, $\varepsilon = b - a x_v + \sum_{w \ne v} (A_f)_{vw} x_w$ for a message with the linear term $b$ beyond the factor's own, so $S$ needs $x$ or a bound of it
from elsewhere. The test of the precisions alone gives no tolerance for stopping. On 30 random scalar graphs with weak priors the error stayed below $0.5$ of this bound (computed).

No bound can do without the priors. For the two factors of the first remark below with prior precisions $p$ added, $j$ is 3, 6, 10, 13 for $p = 10^{-1}, \dots, 10^{-4}$ and 20 for $10^{-6}$ (computed, with $d = (1.6, 1)$), so it grows like
$\log(1/p)$.

One sweep is enough if one vector $d > 0$ satisfies $q_{fv} d_v \ge \rho_f(v)$ for every factor $f$ and variable $v$, with $q_{fv}$ the factor's own share of
$\Lambda_v$. That each comparison matrix is positive semidefinite does not give this: with prior precisions $0.1$ and the factors $\tfrac12(2x - y)^2$, $\tfrac12(x - 2y)^2$, where $d = (1, 1)$ works for the sum, the
first message to $x$ has $a d_x + \rho_1 = -\tfrac{4}{1.1} + 2 < 0$; it becomes positive in the third sweep, where the first bound above asks for 493 and the second for 3 (with $k = 3$).

Both theorems are proved in Lean (`lean/Lenticulum/ScheduledPropagation.lean`, `lean/Lenticulum/UninformativeStart.lean`), and the two bounds, the test and the error bound (`means_converge_from`, `means_converge_of_gain`, `means_converge_of_margin`, `mean_error_le_of_margin` in `lean/Lenticulum/VectorStart.lean`), except the remark on one sweep.

Four remarks:

- **Without priors an uninformative start can fail**, although the matrix condition holds. Take $\tfrac12(x - y)^2$ and $\tfrac12(x - 2y - 1)^2$ alone. The joint precision
  $\begin{pmatrix} 2 & -3 \\ -3 & 5 \end{pmatrix}$ is positive definite and equals the matrix of the theorem, and the means are $(-1, -1)$. But each factor sends a flat message as long
  as it hears one, so all messages stay flat in every order. Start from the factors' own shares instead.
- **The gaps have to be bounded.** If the time between two renewals of a message can grow without bound, there is no rate per step. A schedule may
  skip the pairs of a factor and a variable it does not touch, if no message is stored for them or the stored one is zero and stays so. Any other value stored there would stay in the mean for ever; a renewal sets it to zero, and the Lean statements renew every pair.
- **The condition is sufficient, not necessary.** A single factor $(x + y + z - 1)^2$ with weak priors violates
  it, but its graph is a tree, so the messages are exact after finitely many sweeps.
- **Outside it, damping can fail altogether**, also with proper priors. Take three variables with the prior precision $\tfrac54$ and the three factors
  $\tfrac12\bigl(18 x_f - 13 \sum_{w \ne f} x_w\bigr)^2$. The precisions of the messages have the fixed point $36$ (to $x_f$) and $5$, and there the linear terms follow a linear map with the
  eigenvalues $\tfrac{198 \pm i\sqrt{4060}}{169}$. The real part is above $1$, so **no** weight in $(0, 1]$ of the new message makes the means bounded for all starts: not if the damped messages are used at once, and not in
  `Mycelium`'s flooding, which damps the factor-to-variable messages only. Proved in Lean from the converged precisions (`lean/Lenticulum/DampingFails.lean`); runs from uninformative messages
  with a nonzero $h$ diverged as well (computed, for the weights $1$, $0.5$ and $0.1$). Then use an exact method: a junction tree or a direct solve.

**Vector variables.** The theorem holds for variables $x_w \in \mathbb R^{n_w}$, with the size of a block for its absolute value.

> [!theorem] Vector variables
> Let $\Lambda_w \succeq \ell_w I$ for the diagonal blocks of the joint precision, and let the matrix of numbers with the diagonal $\ell_w$ and the entries $-\sum_f \lVert (A_f)_{wu} \rVert$ off it, one
> row for each variable, be positive definite (operator norms). Start from messages with a precision of at least the factor's own share, and exactly the factor's own message where it has no coupling. Then the means converge at a linear rate
> to the exact means, in every order that renews each message once at least in every $N$ steps.

^thm-vector-means

> [!proof]
> As before, but in each direction by itself: for every unit vector $p$ the error $\varepsilon$ of a message and its precision $a$ without the own share satisfy
> $\langle p, \varepsilon\rangle \le T(d_v \langle p, a p\rangle + \rho_f(v))$. The maximum principle is applied to the variable with the largest $\lVert y_w\rVert / d_w$, in the direction of $y_w$. For the new message to $v$ take the
> solution for the incoming errors plus the response to $v$ moved by $-cT d_v p$: it is at most $cT d_w$ at every $w$, and pairing with $p$ gives the bound with $cT$.

Proved in Lean (`lean/Lenticulum/VectorPropagation.lean`); a scratch run on 25 random graphs in random sequential order agreed. Unlike for scalars, factors on two vector variables need not satisfy the
condition, even with proper priors; the example of the previous section with vector links shows that the means can then diverge (computed).

[[#^thm-any-start]] holds for vectors too, under the condition of [[#^thm-vector-means]], if every prior precision is positive definite and every factor's precision positive semidefinite: from all messages with symmetric positive
semidefinite precisions, with the same bounds on the number of sweeps, for $q_{fv} \preceq C P_v$ in the order of matrices, the largest eigenvalue of the prior precision for $p_v$, norms of the blocks and $\ell_w$ for $\Lambda_w$. In the second bound $q_{fv}$ becomes a number that is at least the largest eigenvalue of the factor's own share, and
$\theta$ compares the precisions of the two runs, own shares included, in the order of matrices. For the rate $c$ take $\ell_w$ for $\Lambda_w$ too. The blocks have to be symmetric, $\Lambda_w = \Lambda_w^\top$ and $(A_f)_{wu} = (A_f)_{uw}^\top$: the convergence proof does not use it, but without it the limit solves the linear system and is
not the mean of the Gaussian. Proved in Lean
(`lean/Lenticulum/VectorStart.lean`); on 30 random graphs, with weak priors and in random sequential order, the means from flat messages were exact up to $3 \cdot 10^{-15}$.

## The remedies, and what each actually does

### Damping

$$\mu^{\text{new}} \;\leftarrow\; \alpha\,\mu^{\text{new}} + (1-\alpha)\,\mu^{\text{old}}$$

The standard cure for oscillation: it cannot create a fixed point that was not there, but it
can stop the iteration overshooting one that was. Costs convergence *speed* when the iteration
was already fine.

**What it does to the spectrum.** `Mycelium` damps only the factor-to-variable messages. With $\delta = 1 -
\text{damping}$ the Jacobian becomes

$$
J_\delta = \begin{pmatrix} (1-\delta) I & \delta B \\ C & 0 \end{pmatrix}.
$$

> [!theorem] One-sided damping
> 1. $\mu \ne 0$ is an eigenvalue of $J_\delta$ exactly when $\mu^2 - (1-\delta)\mu = \delta\nu$ for an eigenvalue $\nu$ of the
>    round trip $BC$.
> 2. If the undamped fixed point is stable (all eigenvalues inside the unit disk), it stays stable for every
>    $0 < \delta \le 1$.
> 3. Some $0 < \delta \le 1$ makes the fixed point stable exactly when $\operatorname{Re} \nu < 1$ for every eigenvalue $\nu$ of $BC$.

^thm-damping

> [!proof]
> (1) Write out $J_\delta (u, w) = \mu (u, w)$ and insert $w = \mu^{-1} C u$. (2) If $\lvert\mu\rvert \ge 1$, then
> $\lvert\mu\rvert^2 \le (1-\delta)\lvert\mu\rvert + \delta\lvert\nu\rvert$ with $\lvert\nu\rvert < 1$ is impossible. (3) Outside the unit disk $\mu = 1 + \delta(\nu/\mu - 1)$,
> so $\mu = 1 + \delta(\nu - 1) + O(\delta^2)$, which has modulus below $1$ for small $\delta$ if $\operatorname{Re}\nu < 1$.
> Conversely the two roots satisfy $(1-\mu_1)(1-\mu_2) = \delta(1-\nu)$ and have a real sum, so if both lie
> in the disk, the real part of the left side is positive.

Damping **all** messages with weight $\alpha$ maps each eigenvalue $\lambda$ of $J$ to $1 - \alpha + \alpha\lambda$ and can succeed
exactly when $\operatorname{Re}\lambda < 1$ for all of them. That asks for more: $\pm\lambda$ come in pairs with $\nu = \lambda^2$, and
$\lvert\operatorname{Re}\lambda\rvert < 1$ implies $\operatorname{Re}\nu < 1$, but not the other way round ($\lambda = 1.1 + i$ has $\nu = 0.21 + 2.2i$).
So damping one side is the better choice, not only the cheaper one.

What follows for use:

- Damping cures **oscillation** of any strength, $\nu$ negative or complex with $\operatorname{Re}\nu < 1$, if it is strong enough.
- It cannot cure a **real $\nu \ge 1$**: a mode that reinforces itself round the loops. More damping
  only slows the divergence; another schedule, another start or another graph is needed.
- It does not always improve the rate. On the divider (1) gives $0.9347$ undamped, $0.9167$ at damping
  $0.5$ and $0.9591$ at $0.8$, as measured in [[Composing Optimisers]] §4.1.
- Damping in other smooth coordinates (probabilities for a categorical message) has the same
  linearisation at the fixed point, so the same verdict; the region of convergence can differ.

The statements of this section and the previous two are proved in Lean, except the last bullet
(`lean/Lenticulum/BeliefPropagation.lean`, `lean/Lenticulum/GaussianPropagation.lean`, [[Formal Verification in Lean]]). Except for the global results on
weak couplings and Gaussian graphs, they concern a fixed point that is
given: that one exists, how large the region of convergence is, and what happens
at a radius of exactly $1$ are not covered, and neither are residual schedules or sequential ones in another order. For Gaussian graphs, "When the means converge" covers every order.

Implemented only where a convex combination of beliefs is defined — for `DiracBelief` with
numeric payloads, interpolation of the values. Elsewhere it is a no-op, and `can_damp` reports
that rather than letting a caller believe damping is active when it is not.

### Residual scheduling

Send whichever pending message would change the most, rather than sweeping uniformly
(Elidan, McGraw & Koller). Converges on many graphs where flooding does not, because it spends
its effort on the parts that have not settled.

Requires a usable `belief_distance`; with the current belief types most pairs return `Inf` and
it degrades to an arbitrary order. Recorded, not hidden.

### Reporting rather than pretending

`ConvergenceReport` carries `converged`, `sweeps`, `residual` and a `reason`. Two deliberate
choices:

- **`belief_distance` returns `Inf` for unknown pairs, not `0`.** An unverifiable residual makes
  the loop run to `maxsweeps` and report "convergence cannot be verified". A false "converged"
  is much worse than a wasted sweep.
- **`converged == false` is not an error.** On a loopy graph it is the expected outcome; the
  caller decides whether the marginals are good enough.

## What this framework adds to the standard story

Three things that are not in the ordinary loopy-BP literature, because they come from the
[statistical game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) structure:

### 1. The approximation is quantified in two independent ways

- **Bethe deficit**: $\chi(g) = 1 - L$, an integer, computed from the graph alone
  ([[Bethe Free Energy]]).
- **Mean-field laxness**: whenever a factor sends separate messages about coupled channels, the
  discarded correlation is the mutual information between them
  ([Remark 16](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens#parallel-composition-is-lax), [Remark 26](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22)).

Both are reportable. The framework's recurring instruction — *track the laxness, do not hide
it* — has a concrete meaning here.

### 2. Approximate inversions are already legal

A solver that stopped early, a message computed with a damped or truncated inversion, a
moment-matched pushforward: all of these are just **inexact $c'$**, which
[Definition 9](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) permits outright. The loss gets worse; nothing breaks.

That is a much more graceful failure mode than an unrolled iterative solver that diverges, and
it is a genuine architectural advantage of building on Bayesian lenses rather than on
differentiable fixed points.

### 3. Monodromy: branch labels do not survive a loop

This one is specific to Lenticulum and I have not seen it discussed in the implicit-layer
literature.

[[Branches and the Discriminant]] shows that for an implicit factor the latent space
$\llbracket c \rrbracket$ is the **set of solution branches**, and that transporting the
observed input around a loop can **permute** them (the monodromy group). Consequences:

> **Message passing around a cycle in the factor graph can return to a different branch than
> it started on.** If the monodromy is transitive there is no continuous global choice of
> branch at all, so any implementation that caches "which branch we took last time" is making a
> *local* choice that cannot be made global.

This is a correctness issue, not a convergence issue: the iteration can converge perfectly to a
consistent assignment that is on the wrong sheet. It affects exactly the graphs Lenticulum
exists to allow — loopy ones with multi-valued factors — and it has no known remedy. Recorded
in [[Open Problems in Algebraic Implicit Learning]] (§"What happens at a branch change?"), and it lands here.

## Practical guidance

| situation | do |
|---|---|
| tree | `tree_schedule`; one sweep; exact; done |
| DAG, unidirectional | `forward_backward_schedule`; this is a Lux forward pass |
| scalar Gaussian variables with proper priors, factors on at most two | flooding converges, to exact means; the variances are approximate |
| vector variables or wider Gaussian factors, with proper priors | the precisions converge, and under the condition on the sizes of the blocks ([[Loopy Message Passing#^thm-vector-means\|Vector variables]]) the means too; otherwise watch the means, and damp if they oscillate; if they converge, they are exact; if no damping helps, solve exactly |
| scalar Gaussian variables, factorwise walk-summable | every order with bounded gaps converges, to exact means: with proper priors from any messages of nonnegative precision, uninformative ones too; without them start from the factors' own shares of the precision |
| few short loops | `flooding_schedule` with damping ≈ 0.2–0.5 |
| many loops, slow convergence | `ResidualSchedule` |
| diverging or oscillating even with strong damping | a round-trip eigenvalue with $\operatorname{Re}\nu \ge 1$ is likely (near a fixed point): change the schedule or the graph, not the damping |
| oscillating regardless | accept it; report the residual; do not average the oscillation and call it a marginal |

And: **check `istree(g)` before believing any number the graph produces.** It is one integer
subtraction and it decides whether you have an answer or an approximation.

How wrong a converged run on finite discrete variables can be, and a bound computed from its messages: [[Errors of Approximate Elimination]].

Related: [[Schedules]], [[Bethe Free Energy]], [[Errors of Approximate Elimination]], [[Branches and the Discriminant]], [[passing]]
