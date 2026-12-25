#implementation

> `DiffusionFactor` with the deterministic implicit solver as its inversion:
> `DiffusionFactor(blocks, pred; prox = ImplicitProx(nodes))`. `invert`, `factor_message` and
> `local_free_energy` work unchanged; `implicit_solution` returns the solver's report and
> `implicit_factor_pullback` the backward pass, per channel.

> Sources: code: `implicit_factor.jl`, `factor.jl`, `implicit.jl`
>
> Theory (CT-ML wiki): [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model)

## 1. How it is wired

- `DiffusionFactor`'s `prox` field may be a `REDDiff` or an `ImplicitProx`. `_run_prox(f, …)`
  dispatches on the **type of the field**, so `invert`, `factor_message` and `local_free_energy`
  in `factor.jl` needed no change beyond that one line.
- The problem is built from the factor exactly as RED-Diff's is: `assemble_state` lays the
  incoming beliefs into the state vector, `precision_vector` reads the polarity, and infinite
  precisions become `Inf` entries (hard clamps) of the solver's precision vector.
- The **prior is the warm start**, as in `ImplicitLayers`' DEQ factor: its point seeds the solver,
  and on a multivalued relation it selects the branch. Whether it also *anchors* the solution is
  the polarity's call: `default_precision(Unobserved()) == 1` is an anchor; precision `0` is a
  pure conditional.
- The `score` summand of the graded energy is the fixed-node quadrature of the weighted
  denoising loss, so the factor's free energy is **deterministic** (RED-Diff's is one
  Monte-Carlo sample).

## 2. The backward pass, per channel

`implicit_factor_pullback(f, polarity, inputs, π, z̄, ps, st)` takes the downstream cotangent
as a `NamedTuple` over channels and returns cotangents for each channel's incoming point
(`inputs`), for the predictor's parameters (`ps`), and for each channel's precision
(`precisions`). A channel has one precision for all its coordinates, so its gradient is the
sum over the block. A hard clamp's precision is infinite and has no gradient (zero is returned).

## 3. Implementation difficulties

1. **Dispatch on a value parameter.** `DiffusionFactor{names,D,P,C}` has a *value* parameter
   (`names`, a tuple of symbols). A method on `DiffusionFactor{<:Any,<:Any,<:Any,<:ImplicitProx}`
   never matches, because `<:Any` constrains to types; written with `where {N,D,P}` it matched
   in `isa` but lost on specificity against the generic method, because the bounds of `D` and
   `P` were dropped. Dispatching on `f.prox` instead sidesteps both.
2. **Include order.** `ImplicitProx` must exist before `DiffusionFactor`'s type bound is
   evaluated, so `analytic.jl` and `implicit.jl` are included before `factor.jl`, and the
   functions that need both live in this separate file.
3. **What is still not fixed.** The diffusion model's own prior is in every message, so a
   message is a posterior, not a likelihood ([[The Diffusion Factor]] §4); §5 divides out
   the anchor, which is the part that can be divided out.

## 4. How it is tested

The test set "DiffusionFactor with the implicit solver as its inversion": branch selection by
the prior, agreement with the bare solver, the message, a deterministic free energy, the
per-channel pullback against finite differences of `invert`, the dimension check, and the error
for a RED-Diff factor.

The test set "answers as beliefs" covers §5: the energy of a closed-form mixture against the
field, `laplace_belief` against `implicit_laplace`, both branches of a circle query as a mixture
whose weights recover a 3:1 reweighting of the data (odds ratio 3.0), and the factor's Gaussian
message, which times the anchor gives the posterior.

## 5. Gaussian messages

`ImplicitProx(nodes; λ, message = :gaussian)` makes the factor return a `GaussianBelief` on the
concatenated unobserved blocks instead of a `DiracBelief`:

| call | returns |
|---|---|
| `invert` | the joint Laplace posterior on all unobserved blocks ([[implicit]] §5) |
| `likelihood_message` | the same joint belief, with the anchors on those blocks divided out |
| `factor_message` | the same, with the target's own anchor divided out |

The solver's query multiplies in an anchor on the target, $\mathcal N(z_0, \rho^{-2})$, from the
incoming belief and the polarity's precision. For a joint target, the anchor is the product
of these diagonal anchors on the concatenated blocks. If the message kept it, the variable would
count its own belief twice: once inside the message, once when it pools the message with
itself. In canonical form the division is a subtraction,

$$\Lambda_{\text{msg}} = \Lambda_{\text{post}} - \operatorname{diag}(\rho^2), \qquad \eta_{\text{msg}} = \eta_{\text{post}} - \rho^2 z_0,$$

exact for the Laplace approximation. Marginalising onto the target commutes with it, because the
anchor is diagonal and sits on the target's own coordinates. The result may be improper, a
likelihood that constrains only some directions, which `GaussianBelief` allows.

What cannot be divided out is the diffusion model's own prior: the message is the model's
*conditional* belief about the target given the inputs, not a likelihood
([[Open Problems in Implicit Diffusion Learning]] T10). Two more conditions:

- covariances are in data units only with `λ = density_lambda(schedule, nodes)`. Since P12
  (2026-11-19) that is the default: `ImplicitProx(nodes)` leaves `λ = nothing`, and the
  `DiffusionFactor` constructor, which knows the predictor's schedule, sets it to
  `density_lambda(schedule, nodes)` for `:gaussian` and `:mixture` messages and to 1 for
  `:point` messages (point answers with soft evidence depend on λ, and those are left as they
  were). A factor built field by field with `λ = nothing` resolves it at each use
  (`_resolve_lambda`), with the same result. An explicit λ is kept; if it is more than a factor 2
  from `density_lambda`, a non-point message warns once (LP-024 finding 14). Test:
  `test/p12_default_lambda.jl` (the default against an explicit `density_lambda`, bit for bit;
  on the Gaussian oracle the message's precision is $\lambda\sum_k w_k\sigma_k^2/(\alpha_k^2V_0+\sigma_k^2)$
  to 1e-8 and $1/V_0$ to 5 %);
- the answer must be converged and stable; otherwise the call throws rather than sending a
  meaningless curvature.

## 6. Cost options

`ImplicitProx(nodes; batched = true, linsolve = KrylovSolve())` passes both options on: the
factor's model evaluates one noise level per network call, and its solve, its backward pass and
its Gaussian message are matrix-free ([[krylov]]). The defaults are the old behaviour.

## 7. Dividing out the anchor, and the prior's cotangent

For `message = :mixture`, dividing the anchor out of each component also changes its normaliser: the
message's log-weight is the posterior's plus $A(\text{message}_k) - A(\text{posterior}_k)$, with $A$ the
Gaussian log-partition, so that multiplying by the anchor gives back the posterior's weights as well
as its components. A component made improper by the division throws; it has no normalised form.

The pullback's `prior` field follows `assemble_state`: only unobserved blocks without an incoming point
read $\pi$. For a joint prior point their cotangents fill the corresponding concatenated
ranges; for a shared-block point they add. When inputs override all of them the prior's
cotangent is zero. "Joint diffusion messages (LP-017)" checks joint ranges and cotangents,
Gaussian covariance and mixture pooling; the single-target calls retain their original path.
The joint analogue is checked by "Joint mixture anchor pooling (LP-017)"; removing the
only confining anchor is rejected by "Joint mixture rejects undefined anchor division
(LP-017)". Tests: "mixture likelihood removes anchor normalization", "prior cotangent follows assemble_state
dependencies" (against finite differences).

Related: [[implicit]], [[factor]], [[The Diffusion Factor]], [[Inference Signatures]]

## LP-113 review fix

The pullback used to return the same reference cotangent in both `inputs` and `prior`
when a prior supplied a missing channel's point. An absent input or a belief without a point
now gets `nothing` in `inputs`, and the point supplier still gets the prior cotangent.
`LP-113 VD-H10` checks the same anchor supplied through each entry, with and without a
pointless belief present.

The inversion promotes precision storage with the assembled reference type and
forms the full cotangent in the promoted solution and channel seed type.

## 8. Evidence from the beliefs

In a graph the polarity gives every observed channel a hard clamp at the mean of its belief, and every
channel without a belief the precision 1 around 0. A sensor on one coordinate of a circle then never
finds the intersections: the free coordinate is pulled to 0. `ImplicitProx(nodes; evidence = :belief)`
reads the precisions from the beliefs instead (F33). The default stays `:polarity`.

| channel | `:polarity` (in a graph) | `:belief` |
|---|---|---|
| no belief | precision 1 around 0 | free |
| Gaussian belief, observed | hard clamp at its mean | its own precision |
| Gaussian belief on the target | precision 1 around its mean | its own precision |
| Gaussian belief, flat in some coordinates | no evidence | free there, its own precision elsewhere |
| `MixtureBelief`, observed | refused | the query runs for each component, see below |
| `DiracBelief`, observed | hard clamp | hard clamp |
| `DiracBelief` on the target | precision 1 around it | starting point only |

- **Messages.** The target's evidence is divided out as in §5. On a curve this often leaves nothing: with $y$
  free, a circle says nothing about $x$ beyond the sensor, to second order. The components of a mixture are then
  improper and their weights undefined. In that case the message is the one of expectation propagation: the
  Gaussian with the mean and covariance of the posterior mixture, divided by the evidence. Pooled with that
  evidence it returns these moments, but the branches of this channel are lost.
- **A mixture as evidence (F47).** With evidence $\sum_kw_kE_k$ the answer is $\sum_kw_kZ_kp_k$, where $p_k$ is the answer
  to $E_k$ alone and $Z_k=\int e^{-U}E_k$ its evidence. So the query runs once for every choice of components, and
  all answers go into one mixture. By Laplace an answer at $z$ has the log mass
  $$\log w_k+\tfrac12\log\det\Lambda_k-U(z)-\tfrac12\lVert z-m_k\rVert^2_{\Lambda_k}+\tfrac12\log\det\Sigma,$$
  with $\Lambda_k$ the precision of $E_k$ and $\Sigma$ the covariance of all free coordinates at the answer. The factors $2\pi$
  cancel, also if some components are points, for which $\Lambda_k$ is absent. This needs `message = :mixture` and a predictor with an energy. The cost
  is the product of the numbers of components over all such channels, and the messages grow, because the
  factor neither merges nor prunes components (a `MixtureReduction` node in the graph does). A mixture on the target is used by `invert`, while a message leaves it out.
- **Refused, with an `ArgumentError`:** an observed belief without a mean (a `SampleBelief`, say) or correlated within
  its channel, since the solver takes one precision per coordinate; an answer that is not stable; an answer
  more than `100spread` wide, because the evidence leaves a direction free. With no evidence at all every point
  of a circle is an answer, and that is no mixture.
- **`:point` and `:gaussian` return one answer,** the one reached from the start, also when there are several.
  Only `:mixture` searches, from `nstarts` random starts of size `spread`; it can miss a branch.
- **Free energy.** `local_free_energy` compares the answer with the polarity's clamps, so it keeps the
  polarity's precisions with either setting. With a mixture on an observed channel it therefore throws.

Test: `test/f47_mixture_evidence.jl` for mixtures: random Gaussian relations with mixtures on two channels against the exact
mixture to 1e-8, relations with three branches, components that are points, and two relations in a row.
Test: `test/f33_belief_evidence.jl` for the rest. Random Gaussian relations in a graph, with free, Gaussian and clamped
variables, agree with the dense joint to 1e-8. Random relations with three branches agree with the exact mixture.
The sensor on a circle finds both intersections, and is refused after its deletion. The pullback agrees with
finite differences, also with respect to the root of a belief's precision.
