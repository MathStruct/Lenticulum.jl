# [Implicit inference](@id vd-implicit)

```@meta
CurrentModule = VariationalDiffusion
```

The implicit learner turns a noise predictor into a **relation**: a fixed set of field nodes
makes RED-Diff's regulariser gradient a deterministic field ``g_\theta``, and a query clamps
some coordinates (`ρ = Inf`), anchors others softly (finite `ρ`) and solves
``g_\theta(z) + \rho^2 \odot (z - z_0) = 0`` on the rest.

```julia
nodes = field_nodes(rng, n)                       # fixed (t, ε, w)
m     = ImplicitDiffusion(pred, nodes; batched = true)
sol, st = implicit_infer(m, z₀, ρ, ps, st)        # a root, with converged / stable flags
b = implicit_pullback(m, sol, z₀, ρ, z̄, ps, st)   # gradients by the adjoint
```

## All answers, and how sure

`implicit_roots` solves from several starts and keeps the distinct stable answers;
`implicit_laplace` and `laplace_belief` give the Laplace covariance at an answer;
`implicit_mixture` combines all answers into a `MixtureBelief` whose weights are Laplace mass
estimates when the model has an energy. Build the model with `λ = density_lambda(schedule,
nodes)` for covariances in data units. `round_trip` checks an answer against the relation:
it frees the clamped coordinates, clamps the rest at the answer and solves back; an answer on the
relation stays, a projection of a query off the relation moves its clamps.
`ridge_residual` checks it from the field at the answer alone: the field's component across the
relation (the eigenvectors of the Jacobian's largest curvatures, as many as the codimension),
divided by those curvatures, is the first-order distance to the ridge in data units. Unlike the
round trip it does not reject an answer where the relation runs parallel to a clamped coordinate.

## Many free coordinates

Every solver step, the Laplace covariance and the adjoint need only the Jacobian block on the
**free** coordinates, and that is all they compute. With `ImplicitDiffusion(pred, nodes;
batched = true)` all nodes of one noise level go through the network in one call. When most of
the state is free (generating an image), pass `linsolve = KrylovSolve()` to `implicit_infer`,
`implicit_pullback`, `laplace_belief`, `implicit_mixture` or `ImplicitProx`. Newton steps and
adjoints use MINRES for an energy model (an `EnergyNetwork` or a closed-form mixture, whose
free block is symmetric) and GMRES otherwise (`KrylovSolve(method = :auto)`). MINRES uses `prior_vjp` for both
solves. GMRES uses `prior_jvp` for Newton and `prior_vjp` for the adjoint. Select
`method = :gmres` to always use GMRES or `method = :minres` to require an eligible
symmetric block. `restart` controls GMRES only. Stability uses Lanczos and the Laplace
covariance is computed only on the coordinates asked for. On a 794-dimensional MLP with 784
free coordinates, `implicit_infer` takes about 1 s; one dense 784 × 784 block takes 33 s.

## Many queries, and classification

`implicit_infer_many(m, Z₀, ρ, ps, st)` solves the columns of `Z₀` as separate queries with
one polarity, and evaluates all of them in each network call: one call per noise level for
the field, one more for the free-coordinate blocks. The answers are those of `implicit_infer`
query by query. `implicit_classify(m, z₀, ρ, ps, st; label, classes)` frees the label
coordinates, starts from every class code and returns a `CategoricalBelief`. The mass of
roots far from every code is reported as `unassigned`, and the Gaussian mixture the belief was
read from is kept. Given a matrix of queries, it solves them all at once. On three classes with
a closed-form model the class probabilities are within 0.04 of the exact posterior.

With a predictor with noise blocks, `ImplicitDiffusion(pred, nodes; levels =
conditional_levels(pred, ρ))` holds the clamped blocks clean at every node, so the field on the
free coordinates is the smoothed conditional score. On the unit circle this moves the answers
from radius 0.978 to 0.993 (field levels up to 0.05). When a query has a single root,
`categorical_answer(…; temperature, cov_scale)` reads class probabilities from the root's position
and covariance, with both fitted on held-out answers by `calibrate_temperature` (on MNIST a
calibration error of 0.009). The solvers' default
tolerance follows the arithmetic precision (`default_tolerance`). For relations with an energy,
`implicit_infer` uses a trust-region method on the query's energy (`method = :auto`;
[nocedal2006numopt](@cite), [steihaug1983cg](@cite)): on the
circle every one of 160 starts converges (against 122 for Newton-or-descent), and on MNIST 19 of
20 modes with 784 free pixels, in about 6 s each, where Newton-or-descent found none.
`implicit_infer_many` uses the same method for many queries at once. `pass_costs`, `root_cost` and
`classifier_cost` predict the time per query of root finding and of the diffusion classifier
([li2023diffclassifier](@cite)) from measured per-column costs; on MNIST the ratio is right within 10%, and with a compact label
code `break_even_classes` gives the number of classes above which root finding is cheaper.

## Off the data

Inference answers every query, also one the data never covered. `coverage_reference(m, data,
ps, st; calibration)` scores held-out points; `coverage(ref, sol)` then ranks an answer by its
distance to the data, the denoiser's reconstruction error and, with an energy, $-\log p_t$,
each as a conformal p-value ([bates2023conformal](@cite)). On the unit circle about 5% of
fresh data points get `p < 0.05`, and the answer to the clamp $x = 1.3$, which converges, gets
0.006.

## How far an answer can be trusted

`query_report(m, z₀, ρ, ps, st; require_unique = false, ...)` answers the query and records a
[`PropertyCheck`](@ref) for each property (`:converged`, `:stable`, `:unique`, `:lowest_energy`,
`:conditioning`, `:round_trip`, `:ridge`, `:coverage`) in `r.checks` with its status (`:verified`,
`:violated`, `:unknown` or `:inapplicable`), method, tolerance, evidence source, assumptions and
reason:

- Without `reference`, `:coverage` stays `:unknown`.
- Without `round_trip_tol` or `ridge_tol`, a finite distance stays `:unknown` (a nonfinite
  distance — no stable reversed root, or non-positive normal curvature — is always `:violated`).
- With `KrylovSolve()`, `:conditioning` and `:ridge` stay `:unknown` because neither
  ``\operatorname{cond}_1 J_{FF}`` nor the full Jacobian is computed.
- Multiple valid roots leave `:unique` as `:inapplicable` by default and violate `:unique` only
  when the caller passes `require_unique = true`.

Read the checks with [`property_checks`](@ref), [`property_check`](@ref),
[`property_status`](@ref), [`all_verified`](@ref), [`has_violations`](@ref) and
[`properties_with_status`](@ref).

**Migrating from `trusted`.** The legacy `r.flags` vector (`:not_converged`, `:unstable`,
`:other_roots`, `:not_lowest`, `:ill_conditioned`, `:round_trip`, `:off_ridge`, `:atypical`) and
`trusted(r) = isempty(r.flags)` remain for backwards compatibility, but can leave `flags` empty
when checks were skipped (provided no other legacy flag fires) and flag `:other_roots` on valid
multivalued queries. Replace `trusted(r)` with `all_verified(r)` (strict: no `:violated` or
`:unknown` checks — note this cannot be `true` without a `reference`, under `KrylovSolve` with
free coordinates, or with unset `round_trip_tol`/`ridge_tol` where they apply),
`all_verified(r, props)` for a chosen property set, or `has_violations(r)` /
`properties_with_status(r, :unknown)` when inspecting gaps.

## Samples, not only modes

The root finders return modes. `implicit_sample(m, z₀, ρ, ps, st; n, steps, resample)` draws
`n` samples of the free coordinates given the hard-clamped ones (`ρ = Inf`) with the reverse
diffusion, replacing the clamped coordinates at every step; `resample > 0` adds RePaint's
harmonisation, which a strongly coupled clamp needs. With noise blocks, `clamp_level = tmin`
holds the clamped blocks clean instead, and `guidance = w` adds classifier-free guidance
([ho2022cfg](@cite)). On MNIST, holding the label clean is what makes label → image samples
depend on the label (85.5% recognised, against 10.5% with replacement).

Two options make the sampler work on a product of relations, whose summed scores are not the
scores of the noised product ([du2023reduce](@cite)). `corrector = :langevin` or `:mala`
adds Markov chain steps at every noise level ([roberts1996mala](@cite)); they fix the shape of
each mode. `smc = true` also weights and resamples the chains, a sequential Monte Carlo sampler
over the noise levels ([delmoral2006smc](@cite), [skreta2025fkc](@cite)); it fixes how the mass
is split between modes, which local moves cannot. Both `:mala` and `smc` need log-densities
(mixtures, kernel estimates, energy networks).

## Differentiating through inference

With ChainRulesCore loaded (Zygote loads it), `implicit_infer` has an `rrule` whose pullback is
`implicit_pullback`: `Zygote.gradient(ps -> loss(first(implicit_infer(m, z₀, ρ, ps, st)).z), ps)`
works without unrolling the solver, and gives gradients for `z₀` and `ρ` too. `implicit_pullback`
refuses non-converged states and unstable roots by default (on the dense path, after any orbit
checks, nonfinite Jacobians and singular folds are diagnosed before stability; `KrylovSolve` checks
`sol.stable` only); pass `allow_unstable = true` to `implicit_pullback` to explicitly differentiate
a regular unstable branch.

**Which derivative?** `implicit_pullback` differentiates one branch of answers. `implicit_gradient(policy, m, loss, at, z₀, ρ, ps, st)` makes the meaning explicit:
`BranchDerivative` (optionally with the answer of lowest energy or loss, and a diagnostic where that selection changes), `UnrolledDerivative` (a truncated descent),
`ExpectationDerivative` (several answers with the Laplace weights, which move too) and `ObservableDerivative` (a loss that is constant on an orbit). Each returns the
`value` it differentiated and throws where its derivative does not exist.

## Products of relations

`ProductRelation(m₁, m₂; weights)` pools relations on the same variables: its field is the
weighted sum, its stable roots are where all relations hold, e.g. the intersections of a
learned circle and a learned line. Every query function and the adjoint accept it.

Relations on different variables compose with pairs `relation => coordinates`, and a
**separator** is a relation with weight ``-1`` on the shared coordinates:
`ProductRelation(mA => [1, 2], mB => [2, 3], mS => [2]; weights = [1, 1, -1])` is
``p_A(x, y)\,p_B(y, z)/p_S(y)``. Without the separator the shared marginal counts twice: on a
chain whose two modes carry 0.8 and 0.2, the Laplace mixture weighs them 0.80 / 0.20 with it and
0.94 / 0.06 without.

Longer chains need a separator on every inner variable. In `examples/chain.jl`, a bit passed
along three to five links (the outer relations share no variable) is answered with every path
of the bit at its exact probability. The adjoint through a chain of three to five curves
matches finite differences of the solve, and the smoothing bias adds up along the chain.

## API

### The relation, the solver and the adjoint

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["implicit.jl"]
```

### Which derivative

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["derivatives.jl"]
```

### Answers on an orbit of a symmetry

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["orbits.jl"]
```

### Answers and uncertainty

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["answers.jl"]
```

### Matrix-free linear algebra

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["krylov.jl"]
```

### Many queries at once

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["many.jl"]
```

### What a query costs

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["cost.jl"]
```

### Coverage

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["coverage.jl"]
```

### The query report

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["report.jl"]
```

### Sampling

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["sampler.jl"]
```

### Products

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["product.jl"]
```
