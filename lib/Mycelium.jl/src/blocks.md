#implementation

> Message blocks: the store holds the messages of one template edge of a plate, for all replicas,
> as one value, and a plate sweep reads and writes whole blocks; any other reader indexes an edge
> as before and gets its column. With the factor-analysis plate on blocks a sweep is about 9 times
> the hand-written E-step instead of about 240 times, and the free energy and its gradient over a
> plate are one call per template factor (`bench/plates.jl`).

> Sources: original to this repository (decision: [[L-ADR-0010 Plates get batched message blocks]]). code: `blocks.jl`, `messages.jl` (`MessageStore`), `plates.jl` (`_step_blocks!`, `_step_cavity!`), `passing.jl` (`factor_messages` on blocks), `free_energy.jl` (`local_free_energies`, `factor_beliefs`, `belief_free_energies`), `factors.jl` (`DataFactor`), `../../../src/constraint.jl`, `../../../src/gaussian.jl`; tests: `../../../test/plates.jl`; benchmark: `../../../bench/plates.jl`
>
> Theory (CT-ML wiki): [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

Implements: [[L-SPEC-006 Plates]] §5–§6.

## Blocks

A `BeliefBlock` is $n$ beliefs of one kind:

| block | holds | column $i$ |
|---|---|---|
| `TrivialBlock(n)` | nothing | `TrivialBelief()` |
| `PointBlock(X)` | $X \in \mathbb R^{d \times n}$ | `DiracBelief(X[:, i])` |
| `GaussianBlock(η, Λ, improper)` | $\eta \in \mathbb R^{d \times n}$; $\Lambda$ shared ($d \times d$) or a vector of $n$ | `GaussianBelief(η[:, i], Λᵢ, improper[i])` |
| `CategoricalBlock(logp, labels)` | $\log p \in \mathbb R^{K \times n}$, columns normalised | `CategoricalBelief(logp[:, i])` |
| `MixtureBlock(η, Λ, logw, improper)` | $\eta \in \mathbb R^{d \times K \times n}$, one $\Lambda$ for every component, $\log w \in \mathbb R^{K \times n}$ | `MixtureBelief` of `GaussianBelief(η[:, k, i], Λ, improper)` |
| `ComponentMixtureBlock(η, Λs, logw, improper)` | as `MixtureBlock`, but component $k$ has its own $\Lambda_k$ and flag, the same in every replica | `MixtureBelief` of `GaussianBelief(η[:, k, i], Λs[k], improper[k])` |
| `VectorBlock(beliefs)` | anything | `beliefs[i]` |

`belief_block(beliefs)` picks the most specific block for a vector of beliefs, keeping a precision
shared when every belief holds the same precision object. That sharing is the point. In a plate
of tied factors with data as points, every replica's message has the same precision (the prior's,
or $K A_t$ of a tied linear factor), so the block is one $d \times n$ matrix and one $d \times d$ one.

**Precisions of their own, on a device (I33).** There the vector of $n$ matrices is a `MatrixStack`, one $d \times d \times n$ array: a
kernel or a read for each replica would cost more than the arithmetic. Entry $i$ is a copy of slice $i$, so code written for a vector of
matrices stays right; `combine_blocks`, `block_distance`, the relative residual and the test for flat messages use the whole array.
`belief_block` builds it where the matrices are dense, of one size and type and on a device, and `adapt` to the host gives a vector again.
The linear algebra is in `LenticulumCore/src/matrix_stacks.jl`: broadcasts whose number grows with $d$ and not with $n$ for any array
type, and on CUDA cuSOLVER's batched `potrf`, cuBLAS's batched `trsm` and `gemm`. Tests: `test/matrix_stack_blocks.jl`, Lenticulum's
`test/plate_stacks.jl` (random plates against a dense solve of each replica), LenticulumCore's `test/matrix_stacks.jl` (against LAPACK,
with matrices that are singular, indefinite or hold a NaN). Times: `gpu/device_benchmarks.md`.

`GaussianBlock` (shared or per-replica precision), `ComponentMixtureBlock`, and `belief_block`
can be built inside a Zygote gradient. The vector constructors copy the flags and the fallback
belief list through the array constructor's differentiation rule.
The losses on natural parameters agree with ForwardDiff at `rtol = 1e-10`, with proper and
improper entries (`lib/Mycelium.jl/test/block_ad.jl`, LP-044).

The operations a sweep needs work column for column, just as the per-belief rules do:

- `combine_blocks`: Gaussian blocks add canonical parameters (shared plus shared stays shared),
  a point dominates a Gaussian, the trivial block is the unit, and the improper flag follows
  `combine` on each column. Any other pair is combined column by column with `combine`, with its
  errors.
- Categorical blocks multiply column by column (log-probabilities add, each column normalised);
  `block_distance` is the largest total variation, and the entropies of a variable row are one
  vectorised sum.
- A mixture block times a Gaussian block of one proper shared precision, in either order, is the
  componentwise product of `_mixture_product` with its overlaps, batched (`_mixture_gaussian`):
  proper components through the convolution form of `_overlap`, improper ones through its
  expansion about the Gaussian's mean, one factorisation for all $Kn$ pairs. With $K = 1$ a
  re-centring point can enter, so that, and any other pair, goes column by column.
- `block_distance`: the largest `belief_distance` over the columns ($\max(\|\Delta\eta\|_\infty, \|\Delta\Lambda\|_\infty)$
  for Gaussians, the norm of the difference for points), without temporaries.

## The store

`MessageStore`'s two directions are `EdgeMessages`, an `AbstractVector{Any}` that indexes like the
`Vector{Any}` it replaced. `MessageStore(g)` gives each template edge of each plate a *block row*
(the edges `pl.edges[k, :]`, replica $i$ in column $i$). A row either holds one `Message` whose
belief is a block, or its edges hold their own messages:

- `s.to_variable[e]` for an edge of a row held as a block returns `Message(replica(block, i),
  iteration)`, a view built on demand. Marginals, the free energy, both gradient drivers, the
  sampler and the tests read edges this way and did not change.
- `s.to_variable[e] = m` on such an edge first writes every column back as an edge message
  (`_unblock!`), so a per-edge write never mixes with a stale block.
- `fill!` (used by `reset!`) clears both. `copy` returns a plain `Vector{Any}` of the views, and a
  store built from vectors (`MessageStore(tv, tf, iteration)`, as the coupled drivers do) has no
  rows, so every block path is skipped for it.

### The erased message store (Q2)

`EdgeMessages.msgs` and `blocks` stay `Vector{Any}` on purpose (`tools/type_audit_exceptions.toml`):
one edge's message changes type during a run (`nothing`, then `TrivialBelief()`, then a Gaussian, an
extended Gaussian or a mixture), and edges of one graph differ, so no element type fits short of an
open union. The barrier is the factor's kernel: the emit plan (`_EmitPlan`, typed by its factor)
hands the kernel the beliefs it read, and the kernel runs on concrete types.

What it costs, measured on the Q12 budget grid (unit priors and linear constraints, flooding, the
seventh sweep; `~/.cache/lenticulum/q2/store_cost.jl`, 2026-11-28, Julia 1.13):

| grid | edges | one sweep | bytes | `Message` allocations | their bytes | time samples in dynamic dispatch |
|---|---|---|---|---|---|---|
| $10 \times 10$ | 460 | 2.52 ms | 3,224,808 | 5,936 | 284,928 (8.8 %) | 2.7 % |
| $20 \times 20$ | 1,920 | 11.08 ms | 13,761,352 | 25,456 | 1,221,888 (8.9 %) | 2.9 % |

The `Message` allocations are not the store's writes alone (two per edge): reading `m.belief` from
a `Message` that came out of the `Vector{Any}` allocates 80 B (`~/.cache/lenticulum/q2/read_cost.jl`),
because a `Message{B}` holds its belief inline, so the belief is boxed again when it leaves the
untyped `Message`. The largest sites are `excluded_marginal` (3,376 of the 5,936, one per incoming
edge), `_step!`, `sweep!`'s writes and `_available_mask` (`~/.cache/lenticulum/q2/box_sites.jl`).
Sampling the time in `jl_apply_generic` counts the dispatch itself only, not the type-unstable
code around it.

### Beliefs without their `Message` (Q22)

Since Q22 the store keeps each edge's belief itself in `beliefs::Vector{Any}` (already boxed),
beside `iterations::Vector{Int}`. The sweeps read and write through `_belief(m, e)`,
`_iteration(m, e)` and `_put!(m, e, belief, iteration)`, which build no `Message`; indexing
(`store.to_variable[e]`) still returns a `Message` or `nothing`, built on the read, and assigning
takes a `Message` or `nothing` (anything else is refused, where the old `Vector{Any}` took any
value). The accessors fall back to indexing on the other stores (`_EdgeSlice`, the coordinate
store of the graph adjoint, plain vectors), which hold `Message`s. Block rows are unchanged: a row
held as a block is still one `Message` of a `BeliefBlock`.

Measured with the same scripts (`~/.cache/lenticulum/q22/`, 2026-11-28, Julia 1.13):

| grid | one sweep | bytes | `Message` allocations | time samples in dynamic dispatch |
|---|---|---|---|---|
| $10 \times 10$ | 2.29 ms | 2,779,368 (−13.8 %) | 0 | 1.7 % |
| $20 \times 20$ | 10.10 ms | 11,847,752 (−13.9 %) | 0 | 1.4 % |

The bytes fell by more than the boxes' 285 kB; the rest is the dynamic dispatch on an untyped
`Message` that each read carried (not attributed site by site). The times are single runs, not a
benchmark comparison.

Under AD, a `_belief` read of an `EdgeMessages` is differentiated as the read it replaced (the
`rrule` in `MyceliumChainRulesCoreExt` runs `m[e]`, then `.belief`, through the AD), so the store's
cotangent keeps the form the rules of `_local_messages`, `EdgeMessages(v)` and `_replay_run` read:
one entry per edge, a `Message`'s cotangent. A structural cotangent of the store's `beliefs`, should
one arise, is turned into that form (`_edge_tangent`, `_store_messages`).

### What a typed store would save (I37)

The store could take a declared belief type and keep a small union instead of `Any`. `bench/typed_store.jl` measures two parts of a flooding sweep, without building it: the
variable side (reading and combining the messages) and the residual between the messages of two sweeps, once over `Vector{Any}` and once over `Vector{Union{Nothing,B,TrivialBelief}}`, on a $12 \times 12$ grid of
`GaussianFactor`s where every message has one type $B$: no pins, no block rows, no second type.

| $d$ | one sweep, ms | variable side, `Any` / typed, ms | residual, `Any` / typed, ms | saved in these two parts, share of a sweep | second run |
|---|---|---|---|---|---|
| 1 | 2.2 | 0.145 / 0.111 | 0.047 / 0.027 | 2.4 % | 1.4 % |
| 2 | 2.3 | 0.139 / 0.115 | 0.056 / 0.041 | 1.7 % | 1.9 % |
| 4 | 2.9 | 0.149 / 0.123 | 0.075 / 0.051 | 1.7 % | 1.7 % |
| 16 | 10.5 | 0.613 / 0.562 | 0.363 / 0.329 | 0.8 % | 0.8 % |

Times of the first run, 2026-12-27, Julia 1.13.4, one thread, Xeon at 2.1 GHz. The bytes are the same in both forms.

**This is not a bound for the whole sweep** (an earlier version of this note said so; LP-124, 57). Not measured: the reads of the factor side (`messages_into`, the inputs of a message), which a typed store
would also type, and what a known input type would save in the calls behind them. There the dispatch on the factor and its plan stays until the loop over the factors is typed (I2), so I37 is put off until then;
that is a judgement about the order, not a measured result. Also not measured: a Gibbs run with pins, and a mixture of belief types.

## Sweeps on blocks

`plate_schedule` records, per lifted group, the block row of each channel's edges
(`_GroupPlan.rows`), and for a group of variable → factor messages a `_CavityPlan`: the rows of
the other edges at each member's variable, in the same order for every member.

- **factor → variable** (`_step_blocks!`): the inputs are the rows' blocks (a row filled edge by
  edge is gathered into a block). The call is `factor_messages(factors, target, polarity, inputs::NamedTuple, priors, ps, st)`,
  which returns one block, and the block is written to the target row. The default method takes
  each column and calls the per-replica `factor_messages`, so a factor without block arithmetic
  still works. With damping or a detached target edge the result is committed edge by edge.
- **variable → factor** (`_step_cavity!`): the excluded marginal of every member is
  `combine_blocks` over the other rows, one block operation per row.

When a variable is pinned, an input row is partly filled, or a row is uninformative in some
columns only, the group takes the per-edge path of before. The tests check that a grouped sweep
still gives the sequential schedule's messages to $10^{-12}$, and that after a sweep of the
factor-analysis plate all six live rows are blocks: four Gaussian blocks with a shared
precision and two point blocks.

Batched methods: `LinearConstraintFactor` (inputs as points, trivial, or proper Gaussians with one
shared precision: one factorisation, then $H = Kc\,\mathbf 1^\top - \sum_n (K A_n) M_n$), `GaussianPrior`
(one conversion when the replicas share mean and covariance), `DataFactor` (the data as one
point block), and `SwitchingConstraintFactor` to its outcome (the same inputs as the linear
factor: one metric, then $\log P_i(k) = \log w_k - \tfrac12\lVert T(b_k - s_i)\rVert^2$ as a `CategoricalBlock`; 2026-11-03,
`switching.md` §10).

## Energies on blocks

A plate factor row whose messages are blocks (belief-propagation nodes on one key, edges in
rows, none detached) is evaluated by three hooks. Each defaults to a loop over replicas:

- `local_free_energies(factors, msgs, ps, st)`: every replica's local free energy, used by
  `factor_free_energies` and `scalar_free_energy`;
- `factor_beliefs(factors, msgs, ps, st)`, outside AD, and `belief_free_energies(factors,
  beliefs, ps, st)`, differentiable in `ps`: the parameter gradient's frozen beliefs and its
  energies (LP-020). `free_energy_gradient` differentiates one item per row instead of $n$.

`SwitchingConstraintFactor` implements them through `FrozenSwitchingBeliefs` (one precision,
covariance and $H(x \mid k)$, a mean per outcome and replica, the outcome posteriors as a $K \times n$
matrix; `switching.md` §10). `LinearConstraintFactor` and `GaussianPrior` implement them through `FrozenGaussianBeliefs` (in
Lenticulum's `gaussian.jl`): with every free input a Gaussian block of shared precision, the
factor beliefs share one covariance and entropy, and only the means differ, one column each. The
variable terms of the Bethe free energy go by rows as well: the marginal block of a variable row
and its entropies, one entropy evaluation for a shared precision.

`test/plates.jl` compares a store with blocks against the same messages held edge by edge (a
store built from the copied vectors): the scalar free energy agrees to $10^{-13}$ (relative), each
factor's graded terms to $10^{-12}$, and the gradient of the tied entry to $10^{-10}$ with ForwardDiff
and Zygote ($10^{-6}$ with reference differences, whose step is $10^{-6}$).

## Speed

`bench/plates.jl`, factor analysis with $d = 3$, $k = 2$ (minimum of five runs; a fresh store and one
sweep):

| $N$ | plate, grouped, before | plate, grouped, on blocks | by hand |
|---|---|---|---|
| 100 | 0.24 ms | 0.02 ms | 0.0015 ms |
| 300 | 0.71 ms | 0.04 ms | 0.0037 ms |
| 1000 | 2.39 ms | 0.09 ms | 0.0102 ms |

"Before" is the table of `plates.md` (commit 600a1c28). On blocks the grouped plate is about 9 to 13
times the closed form. The L-ADR-0010 expectation was 2 to 10; at $N = 1000$ it lands at its upper end.

The scalar free energy and its gradient (reference differences, the default backend) after one
sweep, with the messages as blocks against the same messages per edge:

| $N$ | $F$, blocks | $F$, per edge | $\nabla F$, blocks | $\nabla F$, per edge |
|---|---|---|---|---|
| 100 | 0.12 ms | 1.09 ms | 0.30 ms | 5.23 ms |
| 1000 | 1.14 ms | 10.67 ms | 2.06 ms | 57.40 ms |
| 3000 | 3.49 ms | 32.88 ms | 5.51 ms | 166.47 ms |

A plate of switching factors, a Gaussian mixture with one replica per point
(`bench/mixture_plates.jl`, $d = 2$, $K = 3$; the same minimum of five runs): the E-step is the messages
to the outcomes.

| $N$ | sequential | grouped, on blocks | both directions | by hand | $F$, blocks | $F$, per edge | $\nabla F$, blocks | $\nabla F$, per edge |
|---|---|---|---|---|---|---|---|---|
| 100 | 1.02 ms | 0.021 ms | 0.56 ms | 0.0061 ms | 0.12 ms | 0.53 ms | 0.43 ms | 2.89 ms |
| 1000 | 9.69 ms | 0.10 ms | 5.02 ms (0.22 ms with mixture blocks) | 0.044 ms | 1.09 ms | 5.14 ms | 2.86 ms | 28.99 ms |
| 3000 | 29.36 ms | 0.27 ms | 15.25 ms | 0.13 ms | 3.59 ms | 15.89 ms | 8.45 ms | 87.12 ms |

"Sequential" is edge by edge; "both directions" makes the edge to the observed $z$ bidirectional,
so each replica also sends its mixture message back, replica by replica. The E-step on blocks is
about 2.3 times the closed form, $F$ about 4.7 times and $\nabla F$ about 10 times faster than per edge;
the mixture messages cost 50 times the whole E-step, until the mixture blocks below.

## Mixture blocks and EP on blocks (2026-11-03)

A plate of tied switching factors sends its mixture messages to a continuous channel as one
`MixtureBlock` when the inputs are as for its outcome method and every outcome is possible
(`_switch_mixture_block`, `switching.md` §12). A plate of `ExpectationPropagationRule()` nodes is
grouped too: `_group_plan` records the rows of the targets' cavities, and on blocks the group
computes the message block, the cavity block (the combine of those rows, as `excluded_marginal`),
and `ep_block`: a mixture block times a shared-precision Gaussian cavity, projected per
replica and divided, gives one `GaussianBlock` of sites with a precision per replica; other blocks
go column by column through `ep_message`. When any column's update would be skipped, a variable
is pinned, or an input has a negative direction, the group takes the per-edge path, which skips
exactly those. EP groups never take the vector-batched path of belief propagation, which would
send unprojected messages.

`test/plates.jl` ("Mixture blocks"): a plate sending its mixtures back to observed points and one
whose latent variable pools a Gaussian prior with the mixture (the cavity is then a mixture block
times a Gaussian block) give the sequential schedule's messages to $10^{-10}$, with mixture blocks in
both directions; the block product equals the per-column `combine` to $10^{-12}$ for proper and
improper components, in both orders. The EP plate of "Plates of switching factors on message
blocks" now runs on blocks (a site block with per-replica precisions is asserted) and still
matches the sequential schedule to $10^{-10}$ after 30 sweeps.

`bench/mixture_plates.jl`, a latent mixture on EP nodes ($x_i = z_i + \delta$ observed, the mixture on
$z_i$), one sweep of a warm store:

| $N$ | EP edge by edge | EP grouped, on blocks | max $\lvert\Delta\mu\rvert$ |
|---|---|---|---|
| 100 | 4.43 ms | 0.13 ms | $1.1 \cdot 10^{-15}$ |
| 1000 | 44.2 ms | 0.85 ms | $2.2 \cdot 10^{-15}$ |
| 3000 | 137.8 ms | 2.99 ms | $1.8 \cdot 10^{-15}$ |

and the Gaussian-mixture plate's "both directions" sweep at $N = 1000$ went from 5.02 ms to 0.22 ms.

With two layers (the EP sites on $z$ feed a linear factor, $y = z + \delta_1$ latent, $x = y + \delta_2$ observed),
the linear factor receives inputs with a precision per replica. Its block method handles them in
one loop (`_linear_block_each`, L-SPEC-006 §8.4):

| $N$ | edge by edge | grouped, on blocks |
|---|---|---|
| 100 | 6.39 ms | 0.26 ms |
| 1000 | 67.3 ms | 1.66 ms |
| 3000 | 226.1 ms | 5.44 ms |

The first version of that loop was no faster than the per-replica path (2.29 ms at $N = 1000$, the
same with the loop disabled); with buffers and in-place factorisations it is 1.66 ms.

## Mixtures with a precision per component (2026-11-15, I21)

A plate of tied cluster nodes (a `RegimeFactor` per point, `cluster.md` "Block inputs") sends a
continuous channel a mixture whose components are its outcomes. Once the M-step gives the outcomes
different noises or coefficients, each outcome's component has its own precision, the same in every
replica; a `MixtureBlock` holds one precision, so these messages were stacked as a `VectorBlock` of
`MixtureBelief`s. `ComponentMixtureBlock(η, Λs, logw, improper)` holds them: `η` is $d \times K \times n$,
`Λs[k]` and `improper[k]` are component $k$'s in every replica. It has its own `block_distance` (the
largest of the weights' total variation, the precisions' and the means' differences, per column, as
`belief_distance` of two mixtures) and `_uninformative` (false); a point block times either mixture
block is the point (`combine` of a `DiracBelief` with anything). Every other operation takes it
column by column, as it took the vector block. `belief_block` does not build it, so blocks stacked
from beliefs are what they were. Tests: Lenticulum `test/regime_plate.jl`, "ComponentMixtureBlock:
columns, distance and products against the per-belief rules", and the block-input testset of I20,
which now also returns this block (improper components included).

## What it does not do

- A mixture block needs one precision for every component and replica, and every outcome possible
  in every replica (an impossible one is dropped from that replica's mixture, so the replicas
  would differ in $K$); otherwise mixtures are `VectorBlock`s, computed per replica.
- Mixture times mixture ($K^2$ components) is column by column.
- EP sites have a precision per replica; `LinearConstraintFactor`'s block method takes them
  (and points) in one loop, but inputs with flat directions per replica go one by one.
- `MixtureReduction(M)` nodes take the per-edge path: their component counts differ between
  replicas.
- Per-replica precisions are combined and compared column by column on the host. On a device they are
  one array (above), which `LinearConstraintFactor` and differing `GaussianPrior`s produce and consume
  in batch; every other factor takes them one replica at a time.
- `ComponentMixtureBlock` and damping still go through the precisions one by one on a device too.
- Improper Gaussian inputs with flat directions other than all of $\mathbb R^d$ take the per-replica path.
- The AD paths through inference (`adjoint = :implicit`, non-diagonal couplings) replay on stores
  without rows, so they are not batched.
- The validity checks of the free energy (edge directions, tied state) still visit every node;
  at $N = 1000$ they are most of the remaining 1.1 ms.

## Difficulties

1. **A constructor that called itself.** `MessageStore` takes vectors or `EdgeMessages`, and an
   outer method on `AbstractVector` matched `EdgeMessages` too, so it recursed. The struct has an
   inner constructor on `EdgeMessages`, which is more specific.
2. **What cost the time after the first version.** The first block sweep took 0.24 ms at
   $N = 1000$; per group, the costs were small per-replica loops over abstractly typed fields: a
   pin check per member (an empty-pin shortcut), a detach check per member (moved into the plan),
   `repeat` of a short vector (a broadcast into `similar`), and the residual's temporaries. The
   free energy at first sped up 4 times only: a row check called `findfirst` per member
   (quadratic), the plate records are a `Vector{Any}` so the row loops were dynamically typed
   (function barriers), and `scalarisation(f.factor)` was dispatched per node (a typed row sum).
3. **Zygote differentiates through a store built from vectors.** The coupled drivers build
   `MessageStore(tv, tf, iteration)` inside AD (`_functional_infer`), which used to hold the
   vectors directly and now wraps them in `EdgeMessages`. Zygote had no adjoint for the wrapper
   (the LP-011 tests in `gradient_couplings.jl` caught it), and its row detection called
   `sum(...; init)`, which has no rule. The ChainRulesCore extension gives `EdgeMessages(v)` an
   `rrule` that passes the wrapped vector's tangent through, and marks `_energy_rows` and
   `_has_rows` non-differentiable (they are structural, like the other graph queries there).
4. **Batched beliefs typed `Float64`** (found in review, 2026-11-03, `switching.md` §11).
   `FrozenGaussianBeliefs` stored its entropy as a `Float64`, so the scalar free energy on blocks
   could not be differentiated in `ps` by ForwardDiff, though the per-edge path could and the tests
   only differentiated `free_energy_gradient`'s items (built outside AD). The fields are
   parametric now, and `test/plates.jl` differentiates the free energy on blocks.
5. **A loop that was slower than the broadcasts it replaced.** The first `ep_block` took 3.1 ms per
   sweep at $N = 1000$, most of it in the per-replica moment loop; rewriting the loop without
   temporaries made it 4.4 ms. The block returned by `combine_blocks` is not concretely inferred, so
   every access in the loop was dynamic. A function barrier (`_ep_sites`) brought it to 0.85 ms.

## Device arrays (Q7)

Adapt moves points, natural parameters, weights and recursively stored beliefs. Replica indices
and the improper flags remain host data. Block columns and per-edge messages keep the adapted
payload backend.

## Q20 device message paths

Point, categorical and Gaussian-mixture block residuals use device reductions for device-backed messages. The scalar maximum returns to the scheduler on the host.

LP-113 ML-H7. The fast equality check accepted matching NaNs in point blocks. It now uses
ordinary equality, then lets the per-replica Dirac product apply its rounding tolerance and
reject contradictions. `LP-113 ML-H7` covers NaNs, rounded values and contradictory clamps.

LP-113 ML-H1. The mixture–Gaussian overlap now evaluates its Gaussian normalisation in the
overlap's element type, which keeps Float32 tilted weights and EP sites in Float32.

Point–Gaussian and Gaussian–Gaussian products require equal dimensions and replica counts and throw `DimensionMismatch` on a mismatch.

Installing a row block releases the previous per-edge beliefs. Reads take the replica and iteration from the installed block.
