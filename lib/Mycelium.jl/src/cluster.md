#implementation

> Cluster nodes: `cluster(g, name, factors)` replaces a set of factor nodes by one node that runs
> exact inference inside (enumeration of the discrete states, Gaussian elimination of the
> continuous ones) and looks like one factor outside, with exact messages and a closed-form local
> free energy. A whole switching chain in one cluster has the free energy $-\log p(y)$ to
> $10^{-12}$; three switches in one cluster send the messages of E7's hand-built block factor.

> Sources: Yedidia, Freeman & Weiss, *Constructing Free-Energy Approximations and Generalized Belief Propagation Algorithms*, IEEE Trans. Inf. Theory 51(7), 2005 (regions; here a region is solved exactly); de Jong, *The Diffuse Kalman Filter*, Ann. Statist. 19(2), 1991 (the diffuse likelihood: flat directions). code: `cluster.jl`; Lenticulum `src/switching.jl` (`cluster_form` for the constraint factors and `GaussianPrior`); tests: `../test/cluster.jl`, Lenticulum `test/cluster.jl`
>
> Bibliography: [[Bibliography#^yedidia2005bethe|Yedidia et al. 2005]] · [[Bibliography#^dejong1991diffuse|de Jong 1991]]
>
> Theory (CT-ML wiki): [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

Implements: [[L-SPEC-009 Cluster Nodes]], [[Extending Mycelium]] §5.

## What a cluster computes

Every factor in a cluster states itself through `cluster_form(factor, ps)` as a conditionally
linear-Gaussian term: a residual $r = \sum_c A_c x_c - C_{:,k}$ with noise $\mathcal N(0, Q)$ and weight $w_k$,
the column $k$ read from one discrete channel or fixed, so that
$-\log f = \tfrac12 r^\top Q^{-1} r + \tfrac12\log\det 2\pi Q - \log w_k$. A discrete-only factor (a categorical prior)
has no rows. Mycelium implements the form for `PriorFactor` (categorical or proper Gaussian
belief), Lenticulum for `LinearConstraintFactor`, `SwitchingConstraintFactor` and `GaussianPrior`.

For a joint assignment $a$ of the cluster's discrete variables, the product of the factors and the
incoming messages is $\exp(h_a^\top x - \tfrac12 x^\top J x + c_a)$ over the free continuous variables, with
$J = \sum_f G_f^\top Q_f^{-1} G_f + \sum_v \Lambda_v$ the same for every assignment (the forms share $A$ and $Q$ across
outcomes), $h_a = \sum_f G_f^\top Q_f^{-1} c_{f,a} + \sum_v \eta_v$, and $c_a$ collecting the quadratic constants, the
normalisers, the log-weights and the incoming discrete log-probabilities. Points (data, pins) are
substituted into the constants; a Gaussian-mixture input is collapsed to its moments.

- **Message to a continuous channel $t$.** Eliminating the other continuous variables (a Cholesky
  of $J_{rr}$, shared) leaves per assignment $\exp(\tilde\eta_a^\top x_t - \tfrac12 x_t^\top \tilde\Lambda x_t)$ with
  $\tilde\Lambda = J_{tt} - J_{tr} J_{rr}^{-1} J_{rt}$ and the mass $c_a + \tfrac12 h_r^\top J_{rr}^{-1} h_r - \tfrac12\log\det J_{rr} + \tfrac{n_r}2 \log 2\pi$. The message
  is the mixture over the assignments, normalised components when $\tilde\Lambda$ is positive definite,
  unnormalised exponentials otherwise, as the switching factor's.
- **Message to a discrete channel.** $P(k) \propto \sum_{a: a_d = k} \exp(c_a + \log\!\int \exp(h_a^\top x - \tfrac12 x^\top J x)\,dx)$.
- **Local free energy.** The belief $b(x, a)$ is, given $a$, the Gaussian $\mathcal N(J^{-1}h_a, J^{-1})$, and $q_a \propto e^{\log Z_a}$.
  So $H(b) = H(q) + H(x \mid a)$ is closed form, and $\mathbb E_b[-\log \prod_f f]$ sums each factor's expected
  quadratic and its normaliser. Graded as `(fit, complexity, negentropy)`, as the switching
  factor's local free energy, so a cluster of switches and its block factor agree term by term.
- **Gradient.** `factor_belief` freezes $q$, the means per assignment and the covariance;
  `belief_free_energy` re-evaluates every factor's form at `ps` (LP-020). At an exact belief this is
  the gradient of $-\log p$. The bookkeeping of which outcome and which channels each factor reads
  is `_cluster_layout`, non-differentiable.

`cluster(g, name, factors)` builds the new graph: the variables touched only by the clustered
factors become internal, the others are the node's channels (named after the variables, on
bidirectional edges); a variable is discrete when a clustered factor switches on it
(`cluster_switch`). The node's parameters are a `NamedTuple` keyed by the clustered factors'
parameter keys, so tied factors inside keep one entry (`cluster_parameters` rearranges a parameter
tree). `cluster_marginal` reads the marginal of any cluster variable, internal ones included.

## Tests

Lenticulum `test/cluster.jl`:

- the switching chain of `test/mixture_rules.jl` ($T = 5$) with every factor but the data in one
  cluster: the free energy equals $-\log p(y)$ by enumeration to $10^{-12}$ (relative), every
  $x_t$'s marginal mean and variance match the enumerated posterior to $10^{-12}$, and the gradient
  in the tied offsets matches central differences of $-\log p(y)$ (reference differences $10^{-6}$,
  ForwardDiff and Zygote $10^{-7}$);
- E7's additive wiring ($z = u_1 + u_2 + u_3 + \varepsilon$, one two-outcome switch per $u_l$): the cluster of the three
  switches sends the message of the hand-built 8-outcome block factor (log-densities to $10^{-12}$),
  the same loopy schedule gives the same marginals on both graphs to $10^{-10}$, and the two nodes'
  local free energies agree term by term to $10^{-10}$; a cluster of one switch is that switch;
- the same wiring with the sum and the switches in one cluster: the plain graph has no free
  energy (mixture marginals at the $u_l$), the clustered one has $-\log p(z)$ to $10^{-12}$;
- refusals: a factor without a form, a missing name, a taken name, a key tied outside, a plate.

Mycelium `test/cluster.jl`: priors only, the message is the product of the Gaussian priors, an
internal categorical keeps its prior, and the refusals.

## Grouping by overlap and several clusters at once (2026-11-03)

`cluster(g, [name₁ => factors₁, name₂ => factors₂, …]; params)` makes several cluster nodes in one
call. With `params` they read one parameter entry, tied: one cluster per data point of one model
(`examples/structure_edits.jl`). Without it a parameter key shared between groups is refused,
since each node would hold its own copy. `cluster_parameters(gc, ps)` converts for every node.

`overlap_groups(C, maxsize)` is E7's greedy grouping (`Composing Stochastic Factors`): start from
singletons, merge the two groups whose largest pairwise overlap is largest while the merged group
fits and the overlap is positive. Lenticulum's `switch_overlaps(g, ps, sum, switches)` gives the
overlaps of switching factors feeding one linear factor: each switch's offset directions mapped
through the sum's coefficients, $|\cos|$ in the metric of the sum's total noise
$R = Q_{\mathrm{sum}} + \sum_l A_l Q_l A_l^\top$. For binary switches this is E7's $|G_{lm}|/\sqrt{G_{ll}G_{mm}}$, $G = W^\top R^{-1} W$: `test/cluster.jl`
compares both to $10^{-12}$ and the groups with E7's own function, copied as the oracle, for group
sizes 2, 3 and 4; two planted overlapping pairs end up in the same groups.

Whether it helps, `bench/cluster_overlap.jl` ($d = 8$, eight binary switches in four overlapping pairs,
interleaved so that index order splits them, 100 points from the model, 50 loopy sweeps), the mean
over points of the mean $\lvert\Delta P(k_l = 2)\rvert$ against the exact posterior (every factor in one cluster):

| E-step | mean $\lvert\Delta P\rvert$ | max |
|---|---|---|
| one switching factor per switch | 0.0922 | 0.2376 |
| clusters of the overlap groups, the switches only | 0.0922 | 0.2376 |
| E7's blocks of 4 in index order (partial sum + switches per cluster) | 0.0917 | 0.2433 |
| E7's blocks of 4 grouped by overlap | 0.0309 | 0.1446 |

Grouping by overlap cuts the error to a third, as in E7, but only with E7's wiring: each block's
switches feed a partial sum $s_b = \sum_{l \in b} u_l$ inside the block's cluster, and the blocks' sums feed
the sum node. Clustering the switches alone changes nothing, to four digits: they meet only at the
sum node, which collapses each $u_l$'s mixture to its moments separately, so the cluster's joint
over its switches never reaches the coupling. Blocks that ignore overlap help as little.

## Discrete tables, joint outcomes and impossible assignments (2026-11-03)

A `ClusterForm`'s `switch` may be a tuple of discrete channels; the outcome is then their joint
state, in column-major order (the first channel fastest, `LinearIndices`). `TableFactor(dims,
logtable)` uses this: a fixed factor $f(k_1, \dots, k_n) = \exp(\texttt{logtable}[k_1, \dots, k_n])$ over
discrete variables, a discrete-only term ($m = 0$) inside a cluster. Outside one it sends exact
belief-propagation messages (the table summed against the other channels' categorical messages,
or sliced at an observed state); it has no local free energy there.

Its entries may be $-\infty$, so a table can tie discrete variables together. That is how
`examples/structure_clusters.jl` writes E3b's switch over sums: each switch reads an outcome
$q_l = (\text{bit}, j)$ with $2J$ states, and a table over $(j, q_l)$ allows only the $q_l$ of cluster $j$.
Enumerating every joint state would cost $J (2J)^L$ assignments where $J 2^L$ are possible, so
`_cluster_joint` now adds every factor's log-weights first and drops the assignments of weight
zero before the Gaussian part (the precisions and solves). The beliefs keep the surviving
assignments only. Since 2026-11-04 the enumeration itself is pruned (`_enumerate_assignments`): the
assignments are built one discrete variable at a time, a factor's log-weights are added once all
its switch channels are assigned, and a partial assignment of weight zero is dropped there. The 2^16
cap now counts the possible assignments, not the full product: 18 binary variables tied equal by
tables (2^18 joint states, 2 possible) form one cluster (`test/cluster.jl`, "pruned enumeration";
before, the cap refused it). It does not speed up the plated example: at $(4, 3)$, 2 048 joint states
of which 32 are possible, a fitting step took 0.155 s against 0.158 s before (a scratch timing), since
the batched path builds one joint per plate group.

A cluster's message merges equal components: assignments the target does not see (an internal
discrete variable that does not move it) gave repeated components with split weights; they are now
one component with the summed weight, and a message whose components are all equal is one
Gaussian (`test/cluster.jl`, Mycelium's side). In `belief_free_energy` a $-\infty$ log-weight met a weight of exactly 0 and
gave `0 · (-Inf) = NaN`; such entries are set to 0 before the product (`_finite_logw`), which is the
$0 \log 0 = 0$ convention, and no AD backend sees the infinity.

Tests (`test/cluster.jl`): three categorical variables with two tables (one $-\infty$ entry each) in
one cluster give $F = -\log Z$ and the marginals of enumeration to $10^{-12}$, and belief propagation
through the tables (the graph is a tree) the same marginals; the observed-state message and the
column order. In Lenticulum, the switch over sums with $J = 2$, $L = 2$ in one cluster gives
$F = -\log p(z)$ to $10^{-14}$ (a scratch check), and the example checks it at $(3, 2)$ on 200 points
($9 \cdot 10^{-13}$) along with the gradient against central differences (`examples/structure_clusters.md`).

## Cluster nodes over a plate (2026-11-04)

`cluster(g, plate, name, factors; params)` clusters the template factors `factors` of every replica
of `plate` into one tied node per replica, and the graph keeps the plate. Inside each node the
variables carry their template names (`:z`, not `z[3]`), so every replica has the same channels,
which a plate group needs. `as_plate(g, name, n)` (`plates.jl`) records the nodes named `x[i]` of an
unplated graph as a plate; structure edits refuse plates, so an edited graph gets its plate back
this way.

Tied clusters differ only in what their replica's messages bring. When every replica has the
same factors (compared field by field) and its inputs the same shape (which channels are points,
the input precisions, the discrete inputs), their joint precisions and the surviving assignments
are shared. Each replica supplies the continuous part of its natural means and log-weights.
`factor_messages` builds one joint, its precision's factorisations and the surviving assignments
once (`cluster_batch.jl`), and `factor_beliefs` returns `FrozenClusterBeliefs`, whose
`belief_free_energies` evaluates all replicas as a few stacked matrix products: what the parameter
gradient differentiates. Replicas that differ fall back to the per-node methods.

Tests (`test/cluster.jl`, "Cluster nodes over a plate"): the switch over sums ($J = 2$, a table) on 12
points, plated against the same graph without the plate record: free energy equal to $10^{-10}$ and
to $-\sum_i \log p(z_i)$ by enumeration, the batched beliefs taken, the gradient equal to $10^{-8}$
with ForwardDiff and Zygote, batched messages equal to one by one, the fallback chosen when one
replica's input is a Gaussian instead of a point; `as_plate`'s refusals. On 50 points at $(3, 2)$ a
scratch timing gave sweeps plus free energy 3.7 times and the gradient 6 times faster than the
unplated clusters, at equal values ($9 \cdot 10^{-13}$, $10^{-11}$). The examples' timings are in
`examples/structure_edits.md` and `examples/structure_clusters.md`.

## Per-outcome coefficients and noise (2026-11-04)

A `ClusterForm` may give an entry of $A$ as an $m \times d \times K$ array and $Q$ as an $m \times m \times K$ array:
the factor's coefficients $A_{c,k}$ and noise $Q_k$ then depend on its outcome $k$, as in Lenticulum's
`RegimeFactor` (`src/regime.md`). Given the assignment $a$ of the cluster's discrete variables the
continuous ones are still jointly Gaussian, but the precision

$$
J_a = J_0 + \sum_{f \text{ varying}} G_{f,k_f(a)}^\top Q_{f,k_f(a)}^{-1} G_{f,k_f(a)}
$$

now depends on $a$ through the outcomes $k_f(a)$ of the varying factors only ($J_0$ holds the incoming
messages and the factors whose $A$ and $Q$ do not vary). The assignments are grouped into
**precision classes**, one per combination of those outcomes; each class is factorised once
(`_precision_classes`, the factorisation cache is keyed by class). Without a varying factor there
is one class and every computation is the one above.

- **Messages.** To a discrete channel nothing changes but the class-wise log-integrals. To a
  continuous channel each class gives its own precision $\Lambda_\kappa = J_{tt} - J_{tr} J_{rr}^{-1} J_{rt}$, so the
  message is a mixture whose components need not share a precision. Components are merged when
  both their precision and their natural mean are equal. A proper component is normalised and its
  mass moved into the weight; an improper one is the unnormalised exponential
  $\exp(\eta^\top x - x^\top \Lambda x / 2)$ its weight multiplies, which is how Mycelium's mixture products read it
  (`gaussian.jl`, `_improper_overlap`). So improper components with different precisions are
  weighted consistently. (The first version refused them, after `switching.md` §5; that concern is
  about a factor that projects flat inputs out, not about an exact message.)
- **Belief and free energy.** `FrozenClusterBelief` holds one covariance $\Sigma_\kappa$ and one entropy
  $H(x \mid \kappa)$ per class and the class of each assignment. In the free energy a factor whose $A$ and $Q$
  vary is evaluated per outcome group: its residual means with $A_{c,k}$, its trace term
  $\sum_\kappa q_{k,\kappa} \operatorname{tr}(Q_k^{-1} G_k \Sigma_\kappa G_k^\top)$ with $q_{k,\kappa}$ the belief's mass on the assignments of outcome $k$ in
  class $\kappa$, and its $\tfrac12 \log\det 2\pi Q_k$ weighted by the mass on outcome $k$. The negentropy is
  $-H(q) - \sum_a q_a H(x \mid \kappa(a))$.
- **Plates** (batched since 2026-11-12, Feature Backlog I6). The precisions $J_\kappa$ depend on the
  parameters and on the inputs' shape only, so tied replicas share them, the precision classes and
  their factorisations, as with one precision. What differs is the data term: a point $x_c$ shifts
  outcome $k$'s residual by $s_k = \sum_c A_{c,k} x_c$, so $h$ gets $-G_k^\top Q_k^{-1} s_k$ on the assignments
  of outcome $k$, one column per assignment instead of one vector, and $\delta$ gets
  $s_k^\top Q_k^{-1} C_{:,k} - \tfrac12 s_k^\top Q_k^{-1} s_k$ there (`_batch_joint`, per outcome group of `_joint_plan`).
  `FrozenClusterBeliefs` holds $\Sigma_\kappa$ and $H(x \mid \kappa)$ per class and the class of each assignment;
  `belief_free_energies` evaluates each varying factor per outcome group over all replicas at
  once (its columns of $M$ in every replica, the trace term per class weighted by $q$), and EM's
  `_moment_stats` adds $\Sigma_\kappa$ with the mass of class $\kappa$. A factor that is not in a cluster but is a
  one-factor cluster (Lenticulum's `RegimeFactor`) is batched the same way through `as_cluster`, its
  plate rows included in `moment_statistics`. What does not batch is what did not before: replicas
  whose inputs differ in shape (a different discrete observation, a different input precision, a
  categorical input with other labels: LP-032, where such a replica after the first was read
  positionally before the labels were part of the shape).
- **One factor outside a cluster.** `as_cluster(f)` is a factor as a one-factor cluster over its
  own channels. A factor stated only by a `cluster_form` gets its messages and Bethe free energy
  from it (Lenticulum's `RegimeFactor` does).

Tests: Lenticulum `test/regime.jl`. A mixture of factor analysers ($x \sim \mathcal N(0, I)$, $z = W_k x + \mu_k + \varepsilon_k$,
three regimes with different $W_k$ and $Q_k$) in one cluster gives $F = -\log p(z)$ to $10^{-12}$, the regime
posterior and the three posteriors of $x$ (each with its own covariance) to $10^{-12}$; the gradient in
$A$, $b$, $\log w$ and the noise's Cholesky factors agrees with central differences of $-\log p(z)$ to $10^{-6}$
(ForwardDiff and Zygote); over a plate of four points the batched path is taken and is exact.

Over a plate (Lenticulum `test/regime_plate.jl`): on random regime factors (per-outcome $A$ on both
channels, learned noise; six seeds, dimensions 1–3, 2–3 regimes, five replicas) the batched messages
to every channel, under six input patterns (points, Gaussian inputs of one precision, a categorical
input), equal the per-replica messages to $10^{-10}$, and the batched beliefs, graded free energies and
their Zygote and ForwardDiff gradients equal the per-replica ones to $10^{-9}$; a clustered mixture of
factor analysers with random parameters on seven points, plated, gives $F = -\sum_i \log p(z_i)$ to
$10^{-11}$ and the gradient of the closed form to $10^{-8}$ (ForwardDiff and Zygote) from stacked beliefs;
a mixture of regressions with one `RegimeFactor` per point and no cluster, plated and not, gives the
closed-form $-\log p(y \mid x)$ to $10^{-12}$, equal gradients, EM statistics from the stacked beliefs equal
to the per-node ones to $10^{-12}$, and the same EM path. Changing the per-assignment data term back to
one vector makes 60 of the first testset's 156 tests fail.

## Flat directions (2026-11-04)

A direction of the continuous variables that no factor in the cluster and no incoming message
determines is **flat**: the precision ($J_\kappa$, or $J_{rr}$ when the target's message eliminates the other
variables) is singular there. Until 2026-11-04 the node refused it. It now integrates such
directions out in the **diffuse limit**: a vague prior $\mathcal N(0, s^2 I)$, $s \to \infty$, with the factor $(2\pi s^2)^{k/2}$
of the $k$ flat directions dropped. On the range of $J$ (an orthonormal basis $U$, eigenvalues $\lambda$),

$$
\log \int \exp\bigl(h^\top x - \tfrac12 x^\top J x\bigr)\, dx \;\to\; \tfrac12 h^\top J^{+} h - \tfrac12 \log \operatorname{pdet} J + \tfrac{n - k}{2} \log 2\pi ,
$$

which needs $h \perp \ker J$: every quadratic term vanishes on $\ker J$ ($J$ is a sum of positive
semidefinite terms), so only a linear term of an incoming message can reach a flat direction, and
that integral diverges; it is refused. The dropped factor is the same for all assignments only if
they leave equally many directions flat; otherwise the node refuses (in the vague limit the
assignments with more flat directions would take all the weight, which is rarely what a model
means). This is the diffuse treatment of state-space models (de Jong 1991, the diffuse likelihood) and what
the constraint factors do with a flat input (`constraint.md` §4.1).

- **Where it matters.** A boundary channel with no incoming message yet (the first sweep of a
  loopy schedule), a factor outside a cluster with a flat input (`as_cluster`, Lenticulum's
  `RegimeFactor`), and combinations of variables the model never determines (only $u - w$ enters,
  so $u + w$ is flat).
- **Belief and free energy.** The frozen belief holds $M = J^+ H$ and $\Sigma = J^+$ per class, the flat
  directions at mean 0 and dropped; $H(x \mid \kappa)$ is the entropy on the range. Every factor's $G$ annihilates
  $\ker J$, so the fit terms are the limits of the vague ones, and their gradient in $\theta$ at the frozen belief
  is the vague gradient's limit (a term $G N N^\top / \varepsilon$ with $GN = 0$ vanishes).
- **Marginals.** `cluster_marginal` of a variable in a flat class is the information form of the
  other variables eliminated; a variable with a flat direction gets an improper component (zero
  precision there) rather than a covariance with zeros.
- **Deciding flatness.** An eigenvalue at most $10^{-10}$ times the largest is flat. Cholesky can
  succeed on a singular $J$ (rounding leaves a pivot of $10^{-15}$, and the first test then gave variances
  of $6 \cdot 10^{14}$ and a free energy 18.7 off), so its smallest pivot is checked against the same threshold.
  A precision that weak but meant (a prior of standard deviation $10^5$ beside factors of precision 1)
  is taken as flat, which shifts the free energy by the dropped constant.

Tests: Lenticulum `test/cluster_flat.jl`. With only $u - w$ determined, the free energy equals the
vague graph's ($s = 10^4$) less $\tfrac12 \log 2\pi s^2$ to $10^{-6}$ and the closed form $-\log p(z) + \tfrac12 \log 2$ to $10^{-12}$; the
switch posterior and the gradient (ForwardDiff, Zygote) equal the vague ones, and $u$'s marginal is
improper of zero precision. A `RegimeFactor` with $x \in \mathbb R^3$ seen through $2 \times 3$ maps sends the message to
the regime of the vague input to $10^{-7}$ and the closed form $w_k / \sqrt{\det W_k W_k^\top}$ to $10^{-12}$; a linear term along
a flat direction and regimes with different numbers of flat directions are refused; improper
components of rank one with different precisions have the closed-form $\Lambda_k$, $\eta_k$ and weights.

## Frozen parameter paths (2026-11-04)

Until 2026-11-04 `cluster` refused clustered nodes with frozen parameter paths, so the structure
examples held the sum node's coefficients fixed by hand in their fitting loops. A clustered node's
`freeze` now carries over to the cluster node, under its parameter key: `(key, path...)` for each
path, `(key,)` for a node frozen whole (or a factor that is `isfrozen`). The cluster node's
parameters are keyed by those keys, so the paths name the same coordinates, and the usual pinning
(`_factor_parameters`) zeroes their gradient on every path, the batched plate path included. Tied
groups must freeze the same paths. Test: Lenticulum `test/cluster.jl`, "Cluster nodes keep their
factors' frozen parameter paths" (zero gradient in the frozen `A`, the other gradients unchanged,
ForwardDiff and Zygote).

## Batching in one stacked joint (2026-11-13, Feature Backlog I19)

After I6 the batched path still built every replica's joint as its own `_ClusterJoint` (a `Dict`
of points, its data terms from loops over untyped plan entries) and its message by its own call of
`_joint_message`; only the factorisations were shared. On the mixture of two regressions as a plate
(`bench/regime_plate_profile.jl`, $N = 3000$, before the change) a profile put about 45% of
`fit_em`'s samples in building those joints, about 25% in the per-replica messages, and about 15% in
`as_cluster` and `_same_cluster` over every replica on every sweep.

Now the replicas' joints are one stacked joint (`_batch_joint`): replica 1's structure (free
variables, assignments, the class precisions $J_\kappa$), and $H$ ($n \times n_A N$) and the constants
($n_A N$) replica-major. For each factor and outcome group, the points of a channel are columns
of one matrix $P_c$. With $S = \sum_c A_{c,k} P_c$, the residual columns $R$ hold each outcome's
offset minus each replica's shift. One stacked solve gives $Q_k^{-1}R$. The batch adds
$G_k^\top Q_k^{-1}R$ to the natural means and $-\tfrac12 \operatorname{colsum}(R \odot Q_k^{-1}R)$
to the log-weights, along with the Gaussian normalisation.
`_joint_message` is split into
the parts that work on all columns of a joint (`_continuous_parts`: the target's natural means and
the log-weights, one set of solves per class; `_discrete_parts`: the log-weights) and the
assembly of one message from one replica's columns (`_continuous_message`, `_discrete_message`);
`_joint_belief` likewise into `_belief_parts`, which normalises $q$ per replica. The per-replica path
calls the same functions with all columns, so both compute the same thing. A plate row of factors
that are equal fieldwise gets one shared cluster (`_as_clusters`), which `_same_cluster` accepts at
once, and `_same_struct` compares fields through a generated, unrolled function.

Measured with `bench/regime_plate_profile.jl` (one machine, `-t auto`; logs in
`~/.cache/lenticulum/i19/`), before (at `1770cc13`) and after, the same 11 iterations and the same
$F$ to every printed digit:

| $N$ | `fit_em` before | after | one iteration before | after | allocated per iteration before | after |
|---|---|---|---|---|---|---|
| 300 | 0.338 s | 0.059 s | 52.8 ms | 10.5 ms | 64.9 MiB | 15.7 MiB |
| 3000 | 3.611 s | 0.625 s | 621.6 ms | 140.9 ms | 647.1 MiB | 153.8 MiB |

In [[Benchmark against RxInfer]] the plate then took 68 ms and 0.68 s against RxInfer's 126 ms and
3.4 s. After the change the profile ($N = 3000$) puts 24% of the samples in the regime factors'
batched messages, 27% in the tasks the plate schedule steps one at a time (the data factors' among
them), 18% in the free energy; per replica there is still one message object to build and the
grouping of equal components (`_continuous_message`). Both addressed by I20, below.

Tests: unchanged oracles (Lenticulum `test/regime_plate.jl`, `test/cluster.jl`: batched against per
replica on random instances); mutating the batched data term (the quadratic term, the Gaussian
inputs' $\eta$, the shift $G^\top Q^{-1} S$) fails 90, 54 and 60 of their tests. From the review
([[LP-034 Findings of the review of I19]]): a row with an unequal factor goes replica by replica
(`regime_plate.jl`), and flat directions in tied clusters over a plate agree with per replica and
the closed form (`cluster_flat.jl`).

## Block inputs (2026-11-15, Feature Backlog I20)

After I19 a plate sweep still went through the column path: the sweep holds the inputs as blocks
(`blocks.jl`), the default `factor_messages` for blocks split them into one NamedTuple per replica,
`_cluster_batchable` compared every replica's input shape, `_batch_joint` stacked the columns again,
and the result was one message object per replica, stacked once more by `belief_block`. Timed per
group call on the mixture plate ($N = 3000$, `~/.cache/lenticulum/i20/pieces.jl`): splitting
1.1–1.5 ms, the shape check 0.2–0.4 ms, the stacked joint 0.4–0.7 ms, the per-replica messages
0.9–2.4 ms, re-stacking up to 0.9 ms; the solves of `_continuous_parts` under 0.1 ms.

Now `factor_messages` and `factor_beliefs` of a vector of `ClusterFactor`s take a NamedTuple of
blocks directly (`RegimeFactor` forwards to them). `_block_batchable` reads the shape off the blocks:
points (on a discrete channel the same state in every column), Gaussians of one precision (shared,
or per replica and all equal), categorical inputs to a discrete channel equal in every column,
trivial or absent inputs. Anything else (mixture and vector blocks, inputs that differ between
replicas) goes through the columns as before. `_batch_joint` reads the points of a channel as the
block's matrix and adds a Gaussian block's $\eta$ to all replicas in one broadcast
(`_batch_points`, `_batch_eta!`). The result is built as a block: a `CategoricalBlock` for a
discrete target (`_discrete_block`); for a continuous target a `MixtureBlock` (a `GaussianBlock` for
one assignment) when every class has one precision, no assignment has weight zero and no replica
has two equal columns of $E$ (`_continuous_block`); otherwise each replica's
`_continuous_message`, stacked. That function now groups equal components by a linear scan over the
replica's few assignments with the precision classes deduplicated once (`_precision_ids`) instead
of a `Dict` keyed by columns; the grouping rule is the same (`isequal` of the columns, equal
precisions counted as one, order of first appearance).

The block path is not an approximation of the column path: the same arithmetic in the same order,
so its blocks are equal bit for bit (Lenticulum `test/regime_plate.jl`, "block inputs give the
column path's messages exactly": every block type it can return, merging, impossible states, several
classes, differing inputs; four mutations of the new code fail 18 to 69 of its tests).

Measured with `bench/regime_plate_profile.jl` (`~/.cache/lenticulum/i20/bench_base.txt` and
`bench_b.txt`, both 2026-11-15, the same 11 iterations and the same $F$ to every printed digit),
together with the grouped data factors of `plates.md` "Untied factors without parameters" and a
`fit_em` that no longer calls `haskey` on the parameter tree once per node:

| $N$ | `fit_em` before | after | one iteration before | after | allocated per iteration before | after |
|---|---|---|---|---|---|---|
| 300 | 0.057 s | 0.025 s | 10.3 ms | 3.9 ms | 15.7 MiB | 6.8 MiB |
| 3000 | 0.615 s | 0.219 s | 138.5 ms | 27.7 ms | 153.8 MiB | 63.8 MiB |

In [[Benchmark against RxInfer]] (2026-11-15, after I20) the plate took 30 ms and 0.24 s against RxInfer's
126 ms and 3.2 s, with the same estimates as closed-form EM.

The profile after ($N = 3000$): 51% of `fit_em`'s samples in the sweeps, of which most in the regime
factors' messages; 17% in the per-replica fallback of `_continuous_block`, which is the usual case
once the M-step has given the outcomes different noises (the message to a continuous channel then
has one precision per outcome, which a `MixtureBlock` cannot hold); 14% in `_energy_rows`, rebuilt
by every free-energy and EM call. Both done in I21 (2026-11-15): with several precisions `_continuous_block`
returns a `ComponentMixtureBlock` (`blocks.md`, "Mixtures with a precision per component"), component
$a$ holding its class's precision, and the energy rows are kept in the graph (`free_energy.md`).
`fit_em` then takes 0.018 s and 0.132 s at $N = 300$ and 3000 (`~/.cache/lenticulum/i20/bench_c.txt`),
the same iterates; in [[Benchmark against RxInfer]] 19 ms and 0.15 s against RxInfer's 125 ms and 3.4 s.

## Derivatives at fixed messages (2026-11-16, Feature Backlog P24)

At fixed incoming messages $\mu$ the cluster's free energy is

$$
F_c(\theta) = \mathbb E_{b_\theta}\Big[-\log \prod_f f_\theta\Big] - H(b_\theta) = \mathbb E_{b_\theta}[\log \mu] - \log Z_\theta,
\qquad b_\theta = \frac{1}{Z_\theta} \prod_f f_\theta \, \mu ,
$$

so its derivative in the parameters needs $\partial b_\theta / \partial \theta$, not only the
fixed-belief gradient that `free_energy_gradient` takes (LP-020). The two agree when the messages
carry no information about the cluster's free variables (only points, as in the clustered mixture of
factor analysers: $\log \mu$ is then constant under $b$ and the first term drops out), and differ
otherwise (the P24 testset of Lenticulum `test/regime_plate.jl` checks that they differ, by more than
$10^{-4}$, with Gaussian messages).

- **ForwardDiff.** The joint (`_cluster_joint`, `_enumerate_assignments`, `_log_integrals`,
  `_belief_parts`, `_continuous_parts`) is generic in its number type: `_ClusterJoint{T}` with `T`
  the floating promotion of the forms' and the incoming messages' number types
  (`_joint_numtype`). The Cholesky factorisations are LinearAlgebra's generic ones. The stacked
  joint of a plate (`cluster_batch.jl`) accepts plain floating types; duals go replica by replica.
- **Zygote.** The joint is built by enumeration with `push!` and in-place writes. Instead of
  rewriting it without mutation, `_cluster_local_energy` (which `local_free_energy` of a
  `ClusterFactor` and of a `RegimeFactor` call) has an rrule in `ext/MyceliumForwardDiffExt.jl`
  (loaded with ChainRulesCore and ForwardDiff; Zygote loads both) whose pullback takes
  `ForwardDiff.gradient` of the graded parts, weighted by the cotangent, over the flattened
  parameter tree. A cluster node has few parameters, so the forward passes are cheap; on a plate,
  P20's row rule already differentiates replica by replica, and each replica runs this rule. The
  incoming messages get a `@not_implemented` tangent: inside AD they would come from cluster
  messages, which Zygote cannot take either.
- **Found on the way.** On a plate row Zygote then stopped at the state write-back:
  `_writeback` records the empty state of a key that had none with a `push!`, whose reverse pass
  Zygote refuses. A row's state is empty or tied and stateless, so no tangent flows through it:
  `_group_writeback` is `@non_differentiable` (ChainRulesCore extension); the primal still writes
  it (the state tree keeps the key, which callers read).
- **Tests** (Lenticulum `test/regime_plate.jl`): five random regime factors with Gaussian messages
  on both continuous channels and a categorical one on the switch, alone and clustered with a prior
  (energy at the messages of one sweep): ForwardDiff against central differences of the value path
  (1e-6), Zygote against ForwardDiff (1e-10), on the flattened vector and on the `NamedTuple` with
  every graded part weighted; and the clustered mixture of factor analysers through
  `scalar_free_energy` on the store with block rows (were `@test_broken`).

## Flat directions under a derivative (2026-11-16, Feature Backlog P26)

The diffuse limit ("Flat directions", above) splits $J$ by an eigendecomposition, which has no rule for
dual numbers; until P26 ForwardDiff (and so Zygote, whose rule runs ForwardDiff, "Derivatives at fixed
messages") refused a cluster whose joint precision has flat directions. The quantities the limit uses,
$J^+$, $\operatorname{pdet} J$ and the range, are smooth on the positive semidefinite matrices of one rank
$r$, whose tangents at $J$ are the symmetric $D$ with $N^\top D N = 0$ ($N$ a basis of $\ker J$). With
$J = U \Lambda U^\top$ on the range, the range and the null space move only into each other to first order,

$$
U(\varepsilon) = U + \varepsilon\, N N^\top D U \Lambda^{-1}, \qquad
N(\varepsilon) = N - \varepsilon\, U \Lambda^{-1} U^\top D N ,
$$

both orthonormal to first order (check: $J(\varepsilon) N(\varepsilon) = O(\varepsilon^2)$ and
$U(\varepsilon)^\top N(\varepsilon) = O(\varepsilon^2)$), and $U(\varepsilon)^\top J(\varepsilon) U(\varepsilon) = \Lambda + \varepsilon\, U^\top D U + O(\varepsilon^2)$, since $J N = 0$.

- **Implementation.** `_Flat` holds $U$, $K = U^\top J U$ factorised (a `Diagonal` of the eigenvalues
  for floats, a Cholesky for duals) and $N$; `_psd_solve`, `_psd_inv` and `_psd_logdet` read $K$.
  `_psd_factor` hands a $J$ that Cholesky does not take to `_flat_factor`: for floats the
  eigendecomposition as before; for first-order ForwardDiff duals of a float the extension
  `MyceliumForwardDiffFlatExt` (loaded with ForwardDiff alone) decides flatness on the values, then
  builds $U(\varepsilon)$, $N(\varepsilon)$ and $K = U^\top J U$ from the duals, as above. No eigenvector is
  differentiated, so eigenvalues that repeat on the range are no difficulty.
- **Rank changes are refused.** A partial $D$ with $\max |N^\top D N| > \sqrt{\epsilon}\,\max(\max|D|, \max \lambda)$
  makes a flat direction determined to first order; there the limit drops a different constant and has no
  derivative, and the extension throws an `ArgumentError`. A direction that becomes determined only at
  second order passes the test: at $A_x = 0$ (a variable that enters no factor) the cross block of $D$ in
  $A_x$ is nonzero but $N^\top D N = 0$. The value is discontinuous there: once $A_x$ leaves 0 by more than
  the flatness threshold lets pass, the direction counts as determined and the free energy goes like
  $\log |A_x|$ (a scratch run of P24's example, 2026-11-16, not kept as a test). The derivative given in
  $A_x$ is the one along the matrices of constant rank, not of the value path. A model whose flat
  directions are flat for every parameter (a map $A_x$ with fewer rows than columns, below) is not affected.
- **Other number types.** Nested duals (a Hessian) and other non-float types still throw an
  `ArgumentError` naming P26 on the flat path.
- **Tests** (Lenticulum `test/regime_plate.jl`, testset "flat directions under a derivative"): twenty
  random $J(\theta)$ of rank $r < n$ with a rotating range, on half of them $J = c\,QQ^\top$ (all eigenvalues
  on the range equal), `_psd_logdet`, `_psd_solve` and `_psd_inv` through ForwardDiff against central
  differences ($10^{-5}$ relative); a rank-changing tangent refused; five random regime factors whose $x$
  is wider than their output and has no message ($d_x - d_z$ flat directions in every regime, checked),
  ForwardDiff of the free energy against central differences ($10^{-6}$) and Zygote against ForwardDiff
  ($10^{-10}$); and P24's former `@test_broken` ($A_x = 0$) in the parameters other than $A_x$.

## What it does not do

- **Factors outside the conditionally linear-Gaussian class.** A factor needs `cluster_form`
  (its $A$ and $Q$ may depend on its outcome since 2026-11-04, above). `DataFactor` stays outside:
  data reaches the cluster as point messages.
- **Flat directions with unequal counts, or reached by a linear term.** Refused (above). Flat
  directions in equal number are integrated out in the diffuse limit.
- **Enumeration is exponential.** At most $2^{16}$ joint discrete states of nonzero weight (pruned as
  they are built, above); equal components of a message are merged, but nothing reduces the
  number of distinct ones. Precision classes add one factorisation each.
- **Plates, other rules, other couplings.** `cluster(g, groups)` refuses graphs
  with plates (`cluster(g, plate, name, factors)` clusters a plate's factors, on a graph with one
  plate), nodes that are not on belief propagation, a parameter key tied
  to a node outside, and edges that are not bidirectional, diagonal and attached. The cluster node
  itself is a belief-propagation node; differentiating through inference (`adjoint = :implicit`)
  is not tested with it.
- **AD where the rank of the joint changes.** ForwardDiff (and so Zygote) through flat directions is
  the derivative at constant rank (above); a tangent that changes the rank to first order is refused, one
  that changes it at second order ($A_x$ leaving 0) gets the constant-rank derivative, and nested duals
  are refused. No tangent reaches the incoming messages under Zygote ("Derivatives at fixed messages").
- **Grouping rewires nothing.** `overlap_groups` chooses the groups; putting a partial sum per
  group into the graph, which is what makes the groups pay (below), is an edit of the graph. For
  switches feeding a Lenticulum linear factor, Lenticulum's `partial_sums` makes it
  (`src/switching.md` §14); Mycelium itself knows no sum factor.

## Difficulties

1. **Tied parameters.** The first version keyed the node's parameters by factor name and refused
   tied factors, which refused the switching chain at once (its observation and dynamics factors
   are tied). The node now keys them by parameter key, and refuses only a key shared with a node
   outside the cluster.
2. **A comparison the test could not make.** A cluster of the three switches and the block factor
   were first compared by the graph free energy; neither graph has one, since the $u_l$ have
   mixture marginals and Mycelium no mixture entropy. The test compares the nodes' local free
   energies instead, and a separate test shows that clustering the $u_l$ in removes the gap.
3. **Review (Gemini via `agy`, 2026-11-03).** Three findings were fixed: a factor channel left
   unconnected inside a cluster gave a `KeyError` (now refused by `cluster`, tested); a discrete
   input with no possible state gave an empty-collection error instead of an `ArgumentError`; the
   batched mixture product did not check the replica count. Two were not bugs: `_indefinite`
   depends on the precision only, so a shared one is one test; and Zygote through
   `belief_free_energy` works (the chain's gradient is tested with it, and `_cluster_layout` is
   non-differentiable in the ChainRulesCore extension, which the reviewed diff did not show).
4. **Review of the grouping (Gemini via `agy`, 2026-11-03).** Fixed: a cluster's parameter key could
   equal the key of a node left outside, and `cluster_parameters` would then overwrite that node's
   entry (refused now, tested); tied nodes compared their parameter keys in order, so the same
   factors listed in another order were refused (compared as sets now); `switch_overlaps` took the
   directions of a switch with three or more outcomes from the first outcome only (every pair
   now). Documented: the metric counts the noise of the sum and of the listed switches only.

## Review of 2026-11-05 (Mistral via `vibe`)

A read-only review of the EM code found that batched cluster nodes treated an observed **discrete**
boundary variable as "a point" without its state (`_input_shape`). Replicas that observed different
states were batched on replica 1's surviving assignments, so their messages, free energies and EM
statistics were those of replica 1's state. Reproduced in Lenticulum `test/cluster.jl` ("Batched
cluster nodes with an observed switch that differs between replicas"): a batched free energy of
54.76 against the exact 71.59, and the statistics' masses [6, 0] against [3, 3]. The observed state
is now part of the shape, so such replicas go replica by replica. The defect dates from the batched
path (2026-11-04); the examples observe no discrete variable, so their results are unaffected.

## Element type

P32 selects a joint's floating type by promoting its forms and incoming messages, starting
from the neutral type `Bool`, then taking `typeof(float(zero(T)))` (also valid for ForwardDiff
duals). No data or parameters are narrowed. Integer-only and empty inputs retain the Float64
fallback. Prior and table forms allocate their empty buffers and constants in their inputs'
types. Standalone tables select neutral-message constants from the promotion of the table
and all incoming messages before doing arithmetic, without converting the table. This keeps
an integer table with Float32 categorical inputs in Float32, even with an earlier missing
channel; integer-only inputs still float to Float64. An all-impossible table slice returns its typed negative-infinite maximum from
`_lse`, so other possible states do not acquire Float64 weights. Normalisers use `LenticulumCore._log2π(T)`; entropy floors use the primal floating type
and exact energy zeros are `false`. Moment and residual buffers follow their inputs.

`test/element_type.jl` checks paired Float32/Float64 clusters against discrete enumeration,
mixed incoming precision, dual joints and messages, marginals and energies.
P33 extends the shared stacked path in `cluster_batch.jl` to a plain floating type
`T <: AbstractFloat`. Every replica must have the same promoted joint type as well as
matching factors and input shape. For vector inputs every replica is checked; for block inputs
(a plate sweep) only the first column, since `_block_batchable` admits only blocks (one array per
variable, so one element type for all columns). ForwardDiff duals
and replicas with different joint types use the per-replica path. `FrozenClusterBeliefs{T}`
holds typed probabilities, moments, covariances, entropies and point matrices; work buffers
and normalising constants follow the joint or the arithmetic that reads the forms.
Block points retain their floating input type before stacking; eligibility includes their
type, so a wider observation widens the joint rather than being narrowed.

`test/element_type.jl`, "P33 cluster plate element types", compares a plate with observed
points and a discrete switch against per-replica calculations and explicit enumeration,
and compares the stacked Zygote parameter gradient with ForwardDiff and Float64.
This does not add differentiation through incoming messages or device batching; the
existing storage/shape restrictions still apply. It does not change the flat thresholds.

**Float32 plates, measured** (2026-11-19, `bench/float32_cluster_plates.jl`, one machine, 8 threads,
Julia 1.13.1; logs `~/.cache/lenticulum/p33-bench/run1.log` and `run2.log`, the table from `run2`).
`fit_em`, 10 iterations at `tol = 0`, best of three, on two regime plates: `reg1`, the mixture of two
scalar regressions of `regime_plate_profile.jl` (one-factor clusters), and `reg3`, the plate of
`p31_element_type.jl` (z ∈ R³, x ∈ R² with a prior, three regimes, a two-factor cluster). "Per replica"
forces `_cluster_batchable` to `false`, which is the path a Float32 plate took before P33.

| plate | $N$ | stacked F64 | stacked F32 | per replica F64 | per replica F32 (before P33) | allocated, stacked F64 / F32 |
|---|---|---|---|---|---|---|
| reg1 | 300 | 0.053 s | 0.054 s | 0.78 s | 0.77 s | 50.8 / 45.4 MiB |
| reg1 | 3000 | 0.482 s | 0.488 s | 9.33 s | 9.21 s | 480 / 426 MiB |
| reg3 | 300 | 0.036 s | 0.036 s | 0.90 s | 0.89 s | 44.7 / 34.7 MiB |
| reg3 | 3000 | 0.321 s | 0.300 s | 10.1 s | 9.78 s | 416 / 320 MiB |

So P33 makes a Float32 plate 14–33 times faster than before (it now takes the stacked path), and
Float32 is as fast as Float64 on either path (ratios 0.94–1.01), with 11–23 % less allocated on the
stacked path. Float32 does not pay off in speed here; an expectation, not measured: with joints of
dimension 2–5 the time goes to per-call work and small allocations, not to arithmetic whose cost
falls with the width. The final free energies agree: Float32 against Float64 on the stacked path to
2e-8–5e-7 relative; per replica against stacked bit for bit or to 5e-11 in Float64, and to
7e-7 relative in Float32 (rounding of a different order of operations). The per-replica Float64 time
of reg3 at 3000 varied between runs (12.6 s in `run1`, 10.1 s in `run2`); the stacked times agreed to
7 %.

The `reg1` plate passes `noise = T(0.1)` to `RegimeFactor`: before P34, with the default
`noise = 0.1` the fixed output coefficient (`output = :y`, `output_coeff = I`) was built as a
Float64 array, so the whole Float32 plate was computed and returned its free energy in Float64,
although with `learn_noise = true` the noise is the Float32 parameter `L`. P34 stores `I` as Booleans
and converts it to the parameters' type at use (Lenticulum `constraint.md`, "The fixed output
coefficient"). Measured after P34 (2026-11-19, stacked path only, same machine and settings, log
`~/.cache/lenticulum/p34-bench/run1.log`): `reg1d`, the plate with the default noise, is Float32 end
to end and gives the free energy of `reg1` bit for bit (253.38934f0 at 300, 2603.6838f0 at 3000);
`reg1w`, which passes the Float64 identity the constructor stored before P34, still returns Float64.
Widening costs no time here (Float32 against widened: 0.054 s against 0.055 s at 300, 0.498 s
against 0.488 s at 3000), only memory: 45.4 against 50.8 MiB and 426 against 479 MiB. In Float64 the
three plates give the same free energy bit for bit.

**Thresholds** (review of P32, [[LP-061 Findings of the review of P32]]). Codex's version kept the
Float64 values of the flat and range tolerances (`_FLAT_RTOL = 1e-10`, `sqrt(eps())`). In Float32 a
singular joint keeps rounding eigenvalues of a few `eps(Float32)·λmax` (5e-7·λmax in the review's
rank-2 regime joint), so the flat direction was missed: the message to the switch was off by 2e-2,
a tilt along the null space was accepted, and a flat graph was refused as divergent. The thresholds
now follow the precision of the joint's numbers (`_primal_eps(T)`, a dual's value type):
`_flat_rtol(T) = 1e-10·(eps(T)/eps(Float64))^(5/8)`, exactly `1e-10` for Float64 (Float64 results
unchanged bit for bit) and ≈ 2.9e-5 for Float32; the indefinite and range tests use `sqrt(eps(T))`.
The power 5/8 is a choice (1e-10 ≈ eps(Float64)^(5/8)), not derived. Consequence: in Float32 a joint
direction whose eigenvalue is below ≈ 2.9e-5 of the largest is flat. A Float32 cluster of a variable
with prior variances 1 and 1e-6 (condition ≈ 1e6, about 8·eps(Float32)) is refused as divergent,
where before P32 the joint was computed in Float64 and ran
(`~/.cache/lenticulum/p32/nearsing.jl`; variances 1 and 1e-4 give the closed form to 5e-8). Such a
model needs Float64. Tests: `lib/Lenticulum.jl/test/cluster_flat.jl`, "Flat directions in Float32".
Differentiation through mutated cluster messages remains outside the
existing Zygote rule's coverage. Device coverage is limited to the existing device suite.

## Device arrays (Q7)

The one-factor and general cluster joint use device buffers for their continuous precision
classes and information vectors when their inputs carry device arrays. The diffuse integral
calls the core host spectral helper to choose range and null bases, then solves on the original
backend. Assignment enumeration and class indices are host metadata, with reductions to read
discrete weights and decide which states survive. The RegimeFactor fixtures exercise both the
definite and diffuse branches.

The diffuse joint precision accepts BigFloat matrices when a generic symmetric
eigensolver is available. The BigFloat regime fixture in Lenticulum's
`test/eltypes.jl` loads GenericLinearAlgebra and checks the result against Float64.

## LP-094 part 2 (2026-11-27, element types from the review of Q19)

**Finding 2.** `_flat_factor`'s widened `Union{BlasFloat,BigFloat}` signature skipped the
`ArgumentError` fallback, so a BigFloat joint precision without GenericLinearAlgebra surfaced a
bare `MethodError` from `eigen!`. The widened method now checks
`hasmethod(LinearAlgebra.eigen!, Tuple{Symmetric{T,Matrix{T}}})` for a non-BLAS `T` first and
throws the fallback's error extended by "load GenericLinearAlgebra.jl for BigFloat". Test:
`lib/Lenticulum.jl/test/lp094.jl`, finding 2.

## Q20 device message paths

The single-node joint reads discrete support and component selection from bulk copies of the small vectors it enumerates. Continuous arrays and the stored posterior retain the joint storage. See `cluster_batch.md` for the stacked path.

## The free size `n` (Q25, 2026-11-29)

`_cluster_joint` counted the free coordinates in a loop (`n += …`) and then captured `n` in the
comprehension that allocates the precision classes, so `n` was boxed. The offsets and `n` now come
from `_free_offsets`, and `n` is assigned once. Lenticulum's JET budgets on the regime factor's
message and free energy, which go through this assembler, fell by 7 (115 → 108 and 116 → 109 on
Julia 1.13.1, alone; `lib/Lenticulum.jl/test/jet.jl`). The same operations in the same order;
Mycelium's and Lenticulum's suites pass.

LP-113 ML-H9. Referencing the first replica's complete joint made the other replicas' log-weights
sensitive to its point values through cancellation. The batch asks the shared joint builder for
the precision classes and discrete weights only, then assembles continuous terms from each
replica's data. `LP-113 ML-H9` compares the batched and individual messages with an outlier.

The constant-rank ForwardDiff path uses the device-aware primal spectral split and factors the reduced precision on the same device as the range and null bases.

Discrete Dirac clamps must lie in the variable’s state range `1:K`, or enumeration raises `ArgumentError`. Frozen-energy evaluation aligns residual coefficients with the point or Gaussian moments.
