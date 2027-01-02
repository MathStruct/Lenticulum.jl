#implementation

> `LinearConstraintFactor`: one equation $0 = \sum_i A_i x_i - c + \varepsilon$ over any
> number of channels, none of them distinguished. ModelingToolkit's `0 ~ ...` with a noise
> term, and the first factor in this project with **no preferred direction at all**.

> Sources: code: `constraint.jl`, `beliefs.jl`, `gaussian.jl`
>
> Theory (CT-ML wiki): [Hypergraph Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Hypergraph-Category) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## Graph free-energy edge directions

`LinearConstraintFactor` declares `Mycelium.uses_cavity == true`: its local free energy
uses residual statistics and entropy of the belief formed from incoming messages.
Graph free-energy evaluation rejects an attached `Emitting()` edge with `ArgumentError`;
use `Bidirectional()` if that channel must also send messages. Missing messages on permitted
edges retain their existing local behaviour. See [[free_energy]] and
[[LP-014 Emitting edges drop the cavity message from the free energy]].

## 1. Why this factor exists

The original table ([[The Table Revisited]]) promises *"Symmetry handling: symmetric, no distinguished input/output"*.
`GaussianFactor` does not deliver that. It has an `in_channel` and an `out_channel`, it is
written as $y = Ax + b$, and it admits exactly two polarities no matter how you build it.
It is *bidirectional*, which is a weaker property than *acausal*: it can be run backwards,
but it still knows which way is forwards.

This factor delivers it. There are $n$ channels, the equation is a sum over all of them, and
every channel can be the one solved for, given the others: $n$ polarities, one per channel, of
which none is the factor's own. The count is the content: **"acausal" is the statement that the
number of directions equals the number of channels**, rather than being fixed at two by the
factor's constructor. (`supported_polarities` lists $n \cdot 2^{n-1}$ since 2026-11-01: each
other channel may also be latent, and the list must match `supports_polarity`, L-SPEC-001.)

See [[ModelingToolkit as an Acausal Relation]] for where this comes from, and
[[Acausal Composition is a Hypergraph Category]] for why an improper `GaussianBelief` is what
makes it possible.

## 2. It subsumes `GaussianFactor`

$y = Ax + b + \varepsilon$ is $0 = (-A)x + Iy - b + \varepsilon$, so

| `GaussianFactor` | `LinearConstraintFactor` |
|---|---|
| `ps.A` | `ps.A.x = -A` |
| — | `ps.A.y = I` |
| `ps.b` | `ps.c = b` |

and the two agree on **messages in both directions, the pointwise residual, and all three
summands of the graded free energy**. That equality is asserted in the test suite rather
than argued for here, and it is the main reason to trust the n-ary code: it reduces to code
that was already checked against closed forms.

The one formula covering every direction is

$$
d = c - \sum_{i \ne t} A_i m_i,
\qquad
R = Q + \sum_{i \ne t} A_i S_i A_i^\top,
\qquad
\mu_{c\to t} = \mathcal{N}^{-1}\bigl(A_t^\top R^{-1} d,\ A_t^\top R^{-1} A_t\bigr)
$$

The target channel enters *only* as "which $A_i$ is called $A_t$". There is no forward case
and no backward case; `gaussian.jl`'s two branches were an artefact of naming two channels
`in` and `out`.

> [!note] The message is usually improper, and that is not a defect
> $A_t^\top R^{-1} A_t$ has rank at most $m$, the number of equations. A factor with fewer
> equations than unknowns in $x_t$ — the normal case for a connector equation — produces a
> singular precision. Only the canonical form of `beliefs.jl` can write this down; the moment
> form cannot represent it at all. See §5.

## 3. The `energy` signature has a causal bias

`LenticulumCore.energy(factor, x, a, y, ps, st)` takes the arguments in AutoBayes'
$X \times \llbracket c \rrbracket \times Y$ split. An acausal factor has no such split, so
the primary API here is

```julia
residual(f, vals::NamedTuple, ps)     # ALL channels, unsplit
```

and `energy` merges whatever `NamedTuple`s it is handed, throwing a specific error if given
positional arrays. This is a small wart with a real cause:

> The core interface's own `energy` signature presumes a causal factor. It was written
> against Definition 20, where $X$ and $Y$ are given as part of the open model, and an
> acausal factor only acquires an $X$/$Y$ split once a polarity is chosen — which is one step
> *later* than `energy` is called.

The honest fix is an `energy(factor, vals::NamedTuple, ps, st)` method on the interface, with
the four-argument form as a causal convenience. That is a `LenticulumCore` change and is not
made here, because the interface is used by `Mycelium` and by `VariationalDiffusion.jl` and
changing it for one factor is the wrong trade. Recorded rather than fixed.

## 4. Implementation difficulties

### 4.1 A latent channel is integrated out under a flat prior (fixed 2026-11-01)

Until 2026-11-01, if any non-target channel carried no information, `_message` returned
`TrivialBelief()`. The reasoning was that with a flat prior on $x_j$ the direction
$\operatorname{range}(A_j)$ of the residual is unconstrained, so the equation says nothing.

**That was too blunt.** The sharp answer takes the limit $S_j \to \infty$ properly. For a prior
$\mathcal N(0, \tau \Sigma_0)$ on the flat channels, with $G$ stacking their $A$'s,
$(R + \tau G \Sigma_0 G^\top)^{-1}$ tends to the $R^{-1}$-orthogonal projection that removes
$\operatorname{range}(G)$, the same limit for every $\Sigma_0 \succ 0$:

$$
\mu_{c\to t} \;=\; \mathcal{N}^{-1}\bigl(A_t^\top \Pi\, d,\ A_t^\top \Pi\, A_t\bigr),
\qquad
\Pi = R^{-1} - R^{-1}G (G^\top R^{-1} G)^{+} G^\top R^{-1}
$$

This is *not* zero unless $G$ has full row rank. Concretely: take two equations and one free
variable that appears in only one of them; the other equation survives. The normaliser that
diverges with $\tau$ does not depend on $x_t$, so the limit is a proper statement about the
message.

The code computes $\Pi$ through a factor: `_residual_metric` returns $T = U_\perp^\top L^{-1}$
with $R = LL^\top$ and $U_\perp$ an orthonormal basis of the complement of
$\operatorname{range}(L^{-1}G)$, so $T^\top T = \Pi$. When $G$ has full row rank, $T$ has no
rows and the message is `TrivialBelief()`, as before. `_projected_rank` decides whether anything
is left of $A_t$: rounding in the projection leaves singular values of order
$\epsilon \lVert L^{-1}A_t \rVert$, and those count as zero. With no flat channel the code is
unchanged. The mean-field message reads the same rule with the other channels at their means.
Several flat channels are projected out together, so their order does not matter.

The test (`test/switching_constraint.jl`, "flat inputs are integrated out") compares the flat
message with the message for a proper input of variance $10^7$, to within $10^{-5}$. The same
helper serves the switching factor (`switching.md` §5).

This is the "marginalise a latent channel" operation the vault keeps deferring
([[Open Models and Latent Channels]] §"marginalisation is the expensive one"), here specialised to
the linear-Gaussian case, where it is a pseudo-inverse rather than an integral.

**Partially improper inputs (2026-11-02).** A Gaussian input $\mathcal N^{-1}(\eta_i, \Lambda_i)$ with a singular
$\Lambda_i$ is the same limit in some directions only. `_split_moments` (`gaussian.jl`) splits it by
the eigendecomposition of $\Lambda_i$: on its range, a proper part with mean $\Lambda_i^{+}\eta_i$ and
covariance $\Lambda_i^{+}$, which enters $d$ and $R$ as before; along its null space $N_i$, a flat
part, whose coefficient $A_i N_i$ joins $G$. Eigenvalues below $16 n \epsilon\, \lambda_{\max}$ count as zero,
which also catches the rounding of a declared-improper site. Two inputs are refused, since
neither is a limit of Gaussians: a precision with a negative eigenvalue beyond that tolerance,
and an $\eta_i$ with a component along $N_i$ beyond $\sqrt\epsilon$ relative ($\exp(\eta^\top x)$ along a flat
direction). The mean-field message reads the proper part's mean and treats $N_i$ the same way.
The test ("a partially improper input is split") compares with a proper input whose variance
along $N_i$ is $10^7$, in an axis-aligned and a rotated basis.

A message whose (projected) $A_t$ is rank-deficient is declared improper
(`GaussianBelief(η, Λ, true)`), with or without flat directions; the rank is computed on values
(`stop_gradient`), so the derivative of the message is unchanged. With flat directions the
projection needs an SVD, which ForwardDiff cannot differentiate: it then fails with a
`MethodError` rather than give a derivative that ignores how the flat directions move. No
caller differentiates through such a message today (the full test suites pass); a derivative
would need the projection written through a full-column-rank basis of $G$.

### 4.2 A loopy acausal graph cannot start itself

Every message needs every *other* channel to be informative. On a cycle with no priors, sweep
one produces `TrivialBelief` everywhere, and so does every sweep after it. The graph
deadlocks — not with an error, but with a converged-looking fixed point of no information.

The test suite works around this the way practitioners do: a weak regularising prior on every
variable, which is enough to bootstrap and which the joint oracle also carries so the
comparison stays honest. When a well-posed linear system admits a direct solve, that solve
can avoid the initialisation problem. The divider below also illustrates a discrepancy in
marginal variances. See [[ModelingToolkit as an Acausal Relation]] §6–7.

### 4.3 On a cycle the variances are wrong even when the means are exact

Asserted in the test suite on the resistive divider: Gaussian loopy BP reproduces the exact
means to machine precision and gets every variance wrong by a common factor (about $5\times$
too large, with weak priors). That is Weiss & Freeman's theorem, and the direction is
model-dependent — a negative cycle gain inflates rather than deflates.

The practical consequence for an acausal library is severe and worth stating plainly:

> [!warning] Point estimates survive the cycle; uncertainty does not
> If you use this factor to build a circuit and read off currents, the numbers are right.
> If you read off error bars, they are wrong, and nothing in the API tells you so. The
> `ConvergenceReport` reports that the *messages* stopped moving, which is a different claim
> from the marginals being correct.

See [[Loopy Message Passing]].

### 4.4 Dirac channels are substituted, not represented

`residual_statistics` moves a clamped channel into the constant, $c \mapsto c - A_j v_j$, and
drops it from the joint. This is what keeps the joint precision finite (a Dirac is
$\Lambda = \infty$) and it makes the all-clamped case fall out of the same code rather than
needing its own branch — `gaussian.jl` has three hand-written branches for what is one loop
here. The cost is that the code path depends on the *runtime type* of each incoming message,
so it is not type-stable across belief types.

A factor belief that is flat in some direction (inputs that leave a coordinate free and an $A$
that does not reach it) has no free energy, and `residual_statistics` throws. It decides flatness
by the relative tolerance `_eig_tol` on the belief's precision, as `HardConstraintFactor` does
(2026-11-17, [[LP-047 Findings of the review of P5]]): before, it relied on `GaussianBelief`, which
took an eigenvalue of $10^{-16}$ (a rank-deficient precision after rounding) for a proper one, and
the entropy was then a finite number made of rounding; with two uninformative inputs that happened
in 25 of 400 random draws (`test/hard_free_energy.jl`, "Review of P5, F1"). The check is
`_check_not_flat`, and since LP-113 (LT-H8) the switching factor's `switch_statistics`, its block
`factor_beliefs` and the frozen beliefs of `gaussian.jl` make it too: `switch_statistics` had returned
an entropy of about 40 for a rank-deficient precision in 148 of 3000 random draws
(`test/lp113.jl`). The tolerance is relative ($16\,n\,\varepsilon\,\lambda_{\max}$), so in Float32 a proper
precision with a condition number above about $2.6\cdot10^5$ ($n = 2$) counts as flat too: a
`switch_statistics` with noise $10^{-7}$ against unit inputs throws in Float32 and passes in Float64
(review of Q31, by probe; kept, it is the rule of the linear relation).

### 4.5 `Q` is a hyperparameter, and the hard relation is unreachable

$Q \to 0$ recovers the hard relation $\{x : \sum_i A_i x_i = c\}$, which is what
ModelingToolkit actually means by an equation. The code cannot go there: `Q` must be positive
definite (checked in the constructor), and the tests use $10^{-3}$ or $10^{-4}$ as "hard".
Learning `Q` has the same blocker as in `gaussian.jl` — it needs a positive-definite
parametrisation.

There is a real object at the limit, and it is not a distribution: it is a *linear relation*,
represented by a subspace. The Gaussian-relations literature handles both at once
([[Acausal Composition is a Hypergraph Category]] §4); this file handles only the interior.

### 4.6 `ps.A` is a `NamedTuple` of matrices, which the optimiser story has not met yet

`initialparameters` returns `(A = (x = ..., y = ...), c = ...)` — one level deeper than
`GaussianFactor`'s `(A = ..., b = ...)`. `LuxCore.parameterlength` handles it, but
`Mycelium`'s `OptimiserFactor` has only ever seen flat parameter trees. Nothing is known to
be broken; nothing has been tested either.

## 5. Why the canonical form is load-bearing here

`beliefs.jl` argues for canonical form on two grounds: pooling becomes addition, and
likelihoods with rank-deficient precision become representable. The second one is what this
file lives on.

A connector equation — Kirchhoff, a mass balance, an interface constraint — is one scalar
equation among $n$ variables. Its message to any one of them has precision of rank 1 in a
space of dimension $\dim x_t$. In moment form that is a covariance with infinite eigenvalues,
i.e. not a covariance. Every acausal message is of this kind, so an acausal factor is
*impossible* in a moment-form library and costs nothing extra in a canonical-form one.

This is not a Julia observation; it is the content of the Gaussian-relations result that
improper priors are exactly what completes Gaussian maps into a hypergraph category. See
[[Acausal Composition is a Hypergraph Category]].

## 6. What is not here

- **No derivatives.** An MTK equation may contain `D(x)`; this one may not, so there is no
  DAE, no index, and no `mtkcompile`. [[Differential Algebra and DAE Factors]] is the note on
  what that would cost.
- **No nonlinearity.** $A_i$ is a matrix. A general residual $r_\theta$ is what
  [[Implicit Learners]] is about, and it loses the exact inversion.
- **No structural analysis.** MTK's incidence graph *is* a factor graph
  ([[ModelingToolkit as an Acausal Relation]] §4), so alias elimination and tearing have
  direct meaning here, and none of it is implemented.
- **No units, no connectors, no domains.** MTK's `@connector` generates the equations this
  factor represents; there is no sugar here that generates them for you.

Related: [[ModelingToolkit as an Acausal Relation]],
[[Acausal Composition is a Hypergraph Category]], [[Loopy Message Passing]],
[[Channels and Polarity]], [[Implicit Learners]], [[lib/Lenticulum.jl/src/gaussian|gaussian]], [[beliefs]]

## LP-018 covariance validation (2026-10-29)

Noise must have exactly the residual's dimensions and be symmetric before its positive
definiteness is checked. Wrapping an unchecked matrix in `Symmetric` silently discarded
one triangle; a short variance vector also silently changed the residual metric's size.
Invalid shape or symmetry now raises `ArgumentError` with the required property.
Evidence: `test/lp018.jl`, “LP-018.7 residual covariance validation”, including the
reported asymmetric matrix and one-element noise vector, a rectangular matrix and valid SPD noise.

## LP-020: the parameter gradient holds the belief fixed (2026-11-01)

`Mycelium.factor_belief` and `belief_free_energy` are implemented here with blocks $A_i$ and
offset $-c$ (`gaussian.md`, "The factor belief, held fixed"). The fixed-belief energy uses
`inv(Symmetric(Q))` rather than `inv` of a Cholesky factor, for which Zygote has no rule. On the
two-variable example of [[LP-020 The fixed-message parameter gradient is not the free-energy gradient]]
the gradient is now exact, and alternating training reaches maximum likelihood (`test/lp020.jl`).

## Mean-field energy (2026-11-02)

A `MeanField()` node's term in the graph free energy ([[L-SPEC-005 The Hybrid Free Energy]]) is
`Mycelium.mean_field_energy`: the factor free energy at the product of the marginals, with the
entropy left out. `_product_belief` builds that product as a `FrozenGaussianBelief` (points
substituted, means stacked, covariances block diagonal, entropy zero), so the method is
`belief_free_energy` again, and the gradient at fixed marginals reuses the LP-020 code. A
Gaussian-mixture marginal enters by its moments, which is exact for the quadratic energy. An
extended Gaussian without flat directions, a marginal with hard directions next to exact messages,
enters by its mean and its covariance, singular along the hard directions (I28): the energy reads
$A\Sigma A^\top$ and never inverts $\Sigma$, as the frozen factor belief of `_affine_gaussian_belief`
already holds it. Improper, trivial or flat marginals are refused: along a flat direction there is no
mean. Test: `test/hard_overlap.jl`, "I27, I28: review of I26" (a unary mean-field likelihood next to
two exact projections gives the dense $-\log Z$ and its gradient under every backend). Checked against Monte Carlo and a closed-form naive mean field
in `test/mean_field_free_energy.jl`.

## Batched messages for plates (2026-11-02)

*Update (2026-11-03).* With message blocks (`lib/Mycelium.jl/src/blocks.md`) there is a second
method, on a `NamedTuple` of blocks: inputs as point blocks, trivial blocks, or proper Gaussian
blocks with one shared precision take the shared path below. The common precision and
``H = Kc\,\mathbf 1^\top - \sum_n (K A_n) M_n`` give a `GaussianBlock` for full-rank targets.
Rank-deficient floating-point targets share one precision split and return a `VectorBlock`
of `ExtendedGaussian` messages (built with untyped comprehensions so Zygote differentiates through
them). When a flat input removes all target directions,
the projected kernel returns a `TrivialBlock`. Shared rank-deficient dual-valued messages keep
their declared-improper `GaussianBlock`. With a precision per replica and a rank-deficient
target, the block method uses the per-replica message calculation (matching `factor_message`,
including its range check on mixed Float32/Float64 inputs where `_shared_block_message` skips the
per-replica check by design). An explicit `nothing` input denotes an absent channel in both paths.
The free energy over a plate row uses
`factor_beliefs`/`belief_free_energies`/`local_free_energies` on blocks, through
`FrozenGaussianBeliefs` (`gaussian.md`); test: `test/plates.jl`.

`Mycelium.factor_messages(fs, target, polarity, inputs, priors, ps, st)` computes the messages of
tied replicas (`lib/Mycelium.jl/src/plates.md`). When all replicas have one noise covariance and
dimensions, and every replica's inputs have the same covariances and flat directions, the metric
$R$, its factorisation or the residual metric $T$, and the rank test depend on the parameters only,
so they are computed once; replica $i$'s message is then $K(c - \sum_n A_n m_{n,i})$ with the shared
$K$ and precision. That is the case for data (points) and a shared prior. The input means of all
replicas are stacked, so the messages come from one product $K(c\,\mathbf 1^\top - \sum_n A_n M_n)$,
and they share one precision matrix (messages are never mutated in place). Otherwise each replica
goes through `_linear_message`. `test/plates.jl` checks both paths against `factor_message`.
An improper message (a target the observations do not fix) is an `ExtendedGaussian` on both paths;
the shared path splits the precision once (its pseudo-inverse and null space) and checks each
replica's information vector against it (LP-113, LT-H9: the shared path returned a `GaussianBelief`
declared improper; `test/lp113.jl`).
"One relation" means one noise covariance, the same channels and the same fixed output channel and
coefficient (`_same_relation`): a plate template is called once per replica, so replicas can differ
in `output_coeff` while sharing the parameters. Every batch method (on vectors of beliefs, on
blocks, `factor_beliefs`) tests this before using the first replica's coefficients, and the
per-replica fallback merges each replica's own fixed coefficient (`_coeffs(fs[i], ps)`); the switching
factor's `_same_switching` includes the same test. Before, every batch path gave all replicas the
first one's coefficient, a wrong value without an error (LP-114, LT-M10, Q39; `test/lp114.jl`, random
coefficients against the single-replica methods). The noise and the coefficient are compared by type
before value (`_same_value`): equal values in Float32 and Float64 round differently, and `isequal` of
a host and a device array would index the device one. `belief_free_energies` throws when given a row
that is not one relation, since its frozen beliefs were built for one. A row with one differing
coefficient goes replica by replica as a whole; grouping the replicas that agree is not done (a cost,
not a wrong value).

## Mixture inputs (2026-11-03)

- `Mycelium.mixture_message(f::LinearConstraintFactor, ...)`, for `MixtureReduction(M)` nodes: the
  exact message with mixture inputs expanded, one component per combination of input components,
  each weighted by its evidence $\prod_i v_{i c_i}\, \mathcal N(d_c; 0, R_c)$. It is the switching factor's kernel with
  $K = 1$, $b_1 = c$ (`switching.md` §9, where the weights and the flat directions are worked out).
- `residual_statistics` now collapses a Gaussian-mixture message to its moments, as
  `factor_message` does. Before, a mixture cavity reached `_canon`, which has no method for it, so
  a linear factor next to a latent mixture had messages but no local free energy. The collapsed
  belief is the one the factor's messages were computed from (assumed-density filtering); it is
  not the exact mixture belief, and the free energy of such a graph is that of the collapsed
  beliefs. Found when a plate with a latent mixture was evaluated on its per-edge path
  (`test/plates.jl`).

## Output channels (2026-11-04, LP-022)

The factor is a Gaussian in its residual, normalised over $r \in \mathbb R^m$, and not a density of any channel.
With every coefficient learnable, the free energy on data is minimised by $A = 0$, $c = 0$ (every point
on the relation), and with learnable noise in the switching or regime factors it is unbounded below
(scale $A$ and the noise together). [[LP-022 Constraint factors are normalised in their residual, not their channels]]
measures both. `output = :y` fixes the coefficient of `y` (`dims[:y] == m`) at `output_coeff` (default the
identity) and drops it from the parameters. The factor is then the normalised conditional density of
`y` given the other channels, up to $|\det A_y|$. GaussianFactor is this case with $A_y = I$ (§2).

Implementation: one accessor, `_coeffs(f, ps)`, returns `ps.A` with the fixed coefficient merged in,
and every method of the three constraint factors reads the coefficients through it (messages, plate
blocks, mean-field and mixture messages, beliefs and free energies, cluster forms, `switch_overlaps`,
`partial_sums`). `ps.A` holding the output's coefficient is an `ArgumentError`, rather than being
silently overridden. The merge reorders the `NamedTuple`'s keys; nothing reads `A` by position.
Tests: `test/lp022.jl`.

`free_energy_gradient` warns once when such a factor without `output` learns its coefficients on
data (`Mycelium.learns_unnormalised`, LP-022).

## Zygote through the cavity free energy (P23, 2026-11-16)

`Zygote.gradient` in `ps` of `local_free_energy` (the cavity energy, at fixed messages, as opposed
to the fixed-belief `belief_free_energy` of LP-020) failed for this factor with every message kind,
and so did `Zygote.gradient` of a graph's `scalar_free_energy`, per edge and on plate blocks
(P20 left it as `@test_broken`). Four things stood in the way, met one after the other:

1. `_blockdiag` (the n-ary block diagonal of the messages' precisions) wrote into a zero matrix
   after `sum(...; init = 0)`. It is now `cat(blocks...; dims = (1, 2))`, which also takes the
   element type of the blocks rather than `Float64`.
2. `inv(_chol(Q, ...))`: Zygote has no rule for `inv(::Cholesky)`. Every `inv(_chol(M, what))` in
   the package is now `LenticulumCore._spd_inv(M, what)`, the same function with an rrule
   ($dM = \operatorname{sym}(-P^\top \bar P P^\top)$, the symmetric part because `_chol` factors
   $(M + M^\top)/2$).
3. `_reduced_relation` collected the blocks and the canonical messages with `push!`; it now rebinds
   tuples.
4. The messages' preprocessing: a mixture is collapsed by `moment_match`, which calls `Gaussian`
   and so `inv(::Cholesky)` again (now `_spd_inv` in LenticulumCore); an extended Gaussian with hard
   directions is reduced through `_complement`, an SVD with `full = true`, which has no Zygote rule.
   `_complement` is non-differentiable: a basis of a subspace has no unique derivative, and the
   messages are constants of a free energy in `ps`. A derivative in a message whose hard subspace
   moves would drop that motion; no AD path takes one today (ForwardDiff cannot either, P21).

Tests: Lenticulum `test/zygote_cavity.jl`, random factors with random messages of every kind
(proper, point, extended with hard directions, mixture), Zygote against ForwardDiff to $10^{-8}$,
and the rrule of `_spd_inv` against ForwardDiff with a non-symmetric cotangent; `test/plates.jl`,
the factor-analysis plate, on blocks and per edge, to $10^{-10}$ (it was `@test_broken`).
Not covered: extended Gaussians with flat directions in this test (they make the factor belief
improper unless the other messages fix those directions).


## Rank tolerances and the batched per-replica kernel (GH-17, GH-20, 2026-11-17)

`_range_svd` and `_projected_rank` hard-coded `eps(Float64)`; both now use the element type of the
decomposition (`_eps_eltype`), with the projection's tolerance at the promoted type of `Ta` and
`LiAt` (GH-17). The batched per-replica kernel `_linear_block_each`/`_block_moments_each`/
`_linear_block_loop` materialises `Matrix{Float64}` coefficients and accumulators, which threw
`Float64(::Dual)` as soon as an active coefficient carried a derivative; the batch is now taken
only when every array it touches is a plain host float array (`_plain_batch_arrays`), and dual or
device inputs go through the per-replica path, which preserves their scalar types (GH-20). Tests:
Lenticulum `test/plate_block_duals.jl` — ForwardDiff through the batched call against the finite
difference, batched against per-replica messages term for term, the shared-precision batched path
under duals, and Float32 blocks.

**On a device (I33)** `_linear_block_stack` takes the place of that loop: with $\Lambda_i = L_iL_i^\top$ and $W_i = L_i^{-1}A_n^\top$ the input adds
$W_i^\top W_i$ to the residual covariance $R_i$ and $W_i^\top L_i^{-1}\eta_i$ to the predicted value, and with $R_i = L_iL_i^\top$ and $V_i = L_i^{-1}A_t$ the
message has the precision $V_i^\top V_i$, each step one call for all replicas. It is taken for inputs that are points or Gaussians without flat
directions, in one float type. An input precision or a residual covariance that is not symmetric up to rounding or not positive definite, a target whose coefficient has dependent columns, and everything else go
through the per-replica path, with its results and errors. Priors that differ between replicas are inverted together in the same way
(`_prior_block_stack`, `gaussian.jl`). Tests: `test/plate_stacks.jl`.

## Element type (P30)

Messages and energies are in the promoted type of the coefficients, constant, noise and inputs; the
flat and point buffers and the per-replica batch workspaces take that type, and the fixed output
coefficient is a type parameter of `LinearConstraintFactor` (its default identity in the noise's
float type). P31 extends the same selection rule to `SwitchingConstraintFactor` and `RegimeFactor`
and removes the four-argument helper. Details and the P30 test: `gaussian.md`, "Element type".

**The fixed output coefficient (P34).** Taking the default identity in the noise's float type had a
cost found by `bench/float32_cluster_plates.jl`: with the default `noise = 0.1` the identity was a
Float64 matrix, so Float32 parameters and data gave a Float64 graph, also for a `RegimeFactor` with
`learn_noise = true`, whose noise is the parameter `L`. Now the constructor stores a Boolean
coefficient as it is (`I` as a `Matrix{Bool}`; `_output_eltype`), and `_coeffs(f, ps)` converts it at
use to the floating promotion of the parameters' coefficients and offsets (`_fixed_at`,
`_param_eltype`: `ps.A`, then `ps.b` or `ps.c`; Float64 when there are none). Only Booleans: 0 and 1
are exact in every number type, so two coefficients that are equal when stored, which is what the
M-step signature of tied factors compares, are equal at use. A first version kept every integer
exact, and an integer coefficient of 16777217 became 16777216 in Float32 while a tied factor with
16777217.0 kept its value (review of P34, [[LP-064 Findings of the review of P34]]). Other integers
keep the rule from before (`2I` in the noise's float type, an integer matrix in Float64). A floating
coefficient (`fill(2.0, 1, 1)`, `0.5f0 * I`) keeps its own type, and promotion decides as
everywhere else: with Float32 parameters a Float64 coefficient still widens the result. The fixed
coefficient is a constant, so `_fixed_at` is `@non_differentiable`; with ForwardDiff parameters it
becomes a matrix of duals with zero partials. Float64 results are unchanged bit for bit (the
converted identity is the matrix the constructor stored before). The three constructors share
this rule (`regime.jl`, `switching.jl`). What it does not do: a fixed noise `Q` still has the
constructor's type, so `LinearConstraintFactor` and `SwitchingConstraintFactor` with the default
noise (and `RegimeFactor` with `learn_noise = false`) still widen Float32 parameters to Float64;
that is the promotion rule, the noise being a constant the caller chose. Test:
`lib/Lenticulum.jl/test/p34_output_coeff.jl`.


## Element type

Computation follows Julia promotion of the parameters, noise, incoming messages and data it reads;
data and parameters are not converted to force a result type. Constants and numerical
hyperparameters are cast at use.

The declared-output helper now always receives an explicit scalar type; switching and regime
constructors use the same selection rule as `LinearConstraintFactor`. The legacy helper that
selected Float64 has been removed.

Checks: `lib/Lenticulum.jl/test/p31_element_type.jl`. The implementation is not a claim of coverage
for every mixed precision, derivative, or device configuration.

## Element types (Q4)

Fixed noise is converted to the promoted input type for single messages, shared and
per-replica messages, and free-energy evaluation. Residual buffers use the current
covariance or residual as their array anchor. Boolean zero arrays represent empty coordinates
or absent blocks. The default constant initializer constructs Float64 parameters before any
numeric inputs exist. BigFloat works on the scalar rank path, while the full flat-metric SVD
and joint precision rank test still require LAPACK in the matrix fixture.

## Device arrays (Q7)

The residual covariance and accumulated contributions use the input backend. The flat residual
metric computes its full SVD through the core host spectral helper and uses the resulting basis
and singular values on the device. The joint precision check uses the same transfer boundary for
its eigenvalues.

The flat residual metric accepts BigFloat matrices when a generic full SVD is
available. The same rank threshold and range-complement calculation apply.
The BigFloat message fixtures in `test/eltypes.jl` load GenericLinearAlgebra.

## LP-094 part 2 (2026-11-27, element types from the review of Q19)

- **Finding 2.** `_range_complement`'s widened `Union{BlasFloat,BigFloat}` signature skipped the
  `ArgumentError` fallback, so BigFloat without GenericLinearAlgebra surfaced a bare `MethodError`
  from `svd!`. The widened method now checks `hasmethod(LinearAlgebra.svd!, Tuple{Matrix{T}})` for
  a non-BLAS `T` first and throws the fallback's error extended by "load GenericLinearAlgebra.jl
  for BigFloat". Test: `test/lp094.jl`, finding 2 (run in a process where GenericLinearAlgebra is
  not loaded).
- **Finding 3.** In the plate method `Mycelium.factor_messages`, the per-replica branch used one
  offset `c = _offset_at(ps.c, Q)` computed from replica 1's covariance, so a replica with a wider
  element type got its offset rounded (2^24 + 1 became 2^24 in Float32). Each replica now takes
  `_offset_at(ps.c, covariances[i])`, and each replica's message equals its own `factor_message`.
- **Finding 6.** `_param_eltype` widened an all-integer parameter set to Float64
  (`float(promote_type(Bool, Int…))`), so a stored Boolean `output_coeff` converted to Float64 and
  widened a Float32 call. `_param_eltype(f, ps)` is now
  `_compute_eltype(float(eltype(f.Q)), ps)`: the parameters' floating promotion, defaulting to
  the stored noise's float type when the parameters hold no float. `_fixed_at` takes the factor
  (`regime.jl` and the ChainRules extension follow).

## Q20 device message paths

Frozen affine plate energies evaluate the column fits on the device and transfer their scalar values in one batch to the host collection of graded energies.

The direct constructor retains device storage for its covariance and an explicitly supplied output coefficient. It checks the coefficient rank through the host spectral hook.

Found on CUDA (LP-095): the mean-field product belief (`_product_belief`) copied each marginal's covariance to the host with `Matrix`; it keeps the marginal's storage now (`_matrix`).

## A function barrier before the block kernel (T3, 2026-11-28)

The method of `factor_messages` on blocks now checks the target and calls `_block_messages` with the
other channels (`_other_channels(Val(names), Val(target))`) and the coefficients (`_coeffs`), both
known only at run time because `target` and `output` are values. The body is compiled for their
concrete types; JET counts 50 reports at the entry instead of 85, and the kernel on a Gaussian block
of 64 replicas takes 5.3 instead of 5.75 μs at d = 2 (`lib/Lenticulum.jl/src/gaussian.md`, "Type
stability", which also says what is left: the parts' union with `nothing`, the `Any[]` accumulators
of `_linear_block_each`, the fallback through the replica method). The test is
`lib/Lenticulum.jl/test/jet.jl`.

## The input parts and the rank check per message (Q27, 2026-11-29)

A Gibbs sweep on the switching chain of `bench/gibbs_profile.jl` (I38) spent most of its time in two
costs of every message of `LinearConstraintFactor` and `SwitchingConstraintFactor`, neither of which
is work:

- **The input parts** were a comprehension over `names` filtered by the run-time `target`. Julia
  collected it into a vector whose element type it widened at run time (`grow_to!`, with static
  parameters computed at run time inside): 31.5 % of the samples of an incremental sweep at
  $T = 200$. `_input_parts(split, Val(names), target, inputs, dims, T)` builds a tuple over all the
  channels instead, the target's entry `(target, nothing)`, which `_accumulate` skips; the BP and the
  mean-field rules of both factors use it (`_split_moments`, `_mf_split`). A first version took the
  tuple over `_other_channels(Val(names), Val(target))`: its length depends on `target`, so it needed
  a dynamic call, which JET counted on typed inputs (4 reports against the budget of 2 in
  `test/jet.jl`, "linear-constraint message") and which cost a Gibbs sweep 5.02 against 4.54 ms.
- **The rank check** `_projected_rank(At, At)` of the coefficient, on every message without flat
  inputs, took two SVDs of a parameter. `_column_deficient(At)` makes the same decision: none when
  $A_t$ has fewer rows than columns, and for a plain host `Float32` or `Float64` matrix
  `_rank_deficient`'s memo per array (`gaussian.md`, "What the checks cost", I18), whose threshold
  is the same for such a matrix. Duals and device arrays keep `_projected_rank(At, At)`: for a
  Float32 dual its threshold is at the promoted type's eps, not Float32's, and changing that would
  change decisions. `_projected_rank(Ta, LiAt)` reuses the one SVD when `LiAt === Ta`, which the
  switching factor's four call sites pass when there are no flat directions (`T === Li`).

Both are bitwise-neutral: a probe of the session, kept outside the repository with the review
([[LP-108 Findings of the review of Q27|LP-108]], `session/bitwise.jl` in its folder), compared 3 052 records before and after, every target, BP and mean-field rule, of
300 random factors of 1 to 3 channels with points, proper, improper and mixture Gaussian, trivial and
missing inputs and rank-one coefficients, and the draws of Gibbs chains at $T = 5$ and 30 in both
update modes; `lib/Lenticulum.jl/test/q27_message_costs.jl` keeps the rank decisions and the
parts against the old forms. The effect on a sweep is in `lib/Mycelium.jl/src/sampling.md`, "Where a Gibbs sweep
spends its time"; on the Kalman chain of `bench/sweep_profile.jl` (`GaussianFactor`, which does not
take these paths) the sweep stays at 7.6–7.8 ms.

LP-114 LT-L3 factors the covariance in its own scale and adds the dimension times
`log(2π)` to its log determinant. The normaliser remains finite when scaling the
covariance by `2π` would overflow.

LP-114 LT-M11a aligns the shared block coefficients and input parts to the
working covariance before the residual calculation. Block beliefs provide the
device before coefficients, and host flat placeholders move with the other parts.

LP-114 LT-L7 merges the stored and fixed output coefficients once per residual.
