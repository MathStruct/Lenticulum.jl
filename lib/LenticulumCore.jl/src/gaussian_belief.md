#implementation

> Canonical Gaussian beliefs, their moment accessors and properness checks.

> Sources: code: `gaussian_belief.jl`
>
> Theory: [[Gaussian Belief]] · [[Beliefs]] · [[Belief Algebra]]

Implements: the Gaussian belief type in canonical form, $\mathcal N^{-1}(\eta, \Lambda)$ with
$\Lambda = \Sigma^{-1}$, $\eta = \Lambda\mu$, and its accessors.

## 1. What is in the file

| name | what |
|---|---|
| `GaussianBelief(η, Λ)`, `GaussianBelief(η, Λ, improper)` | the type; `Λ` may be singular (a likelihood message), and `improper = true` says so whatever rounding does to `Λ` |
| `Gaussian(μ, Σ)` | from moments; `Σ` must be positive definite |
| `uninformative(n)` | $\eta = 0$, $\Lambda = 0$: the identity for pooling |
| `isproper`, `belief_mean`, `belief_cov`, `logpartition` | require a proper belief, and say so |
| `dimension` | extends the package's `dimension` |

## 2. Why it is here

It used to live in the top-level `Lenticulum` package, where no `lib/` package could reach it.
So the equilibrium and diffusion factors returned points even where they could compute a
Gaussian, and four notes recorded the same wall ([[The Equilibrium Family]] §5). It moved here,
next to the other five belief types, in October 2026. The split is now:

| layer | Gaussian code |
|---|---|
| `LenticulumCore` (`gaussian_belief.jl`) | the type and its accessors |
| `Mycelium` (`gaussian.jl`) | the message rules: `combine`, densities, entropy, distance, damping, `combine_with_overlap`; mixture reduction (`reduce_mixture`, since P17) |
| `Lenticulum` (`beliefs.jl`) | projections: `moment_match`, and `kl_divergence` |

`Lenticulum` re-exports every name, so user code did not change. The move added the `LinearAlgebra` standard library to the core dependencies.

## 3. A fix that came with the move

`VariationalDiffusion` and `ImplicitLayers` read a prior's point through
`Mycelium.belief_mean`, a function that never existed. The call sat in a `try` block, so every
Gaussian prior was silently treated as having no point. It now calls
`LenticulumCore.belief_mean`, and a Gaussian prior's mean is the anchor and warm start, as
documented. This is tested in VariationalDiffusion's "answers as beliefs" test set.

Related: [[open_model]], [[lib/Mycelium.jl/src/gaussian|gaussian]], [[messages]]


## Device arrays (Q7)

Device diagonal precisions and covariances (since 2026-10-27) use finite positive checks,
elementwise division and reciprocals, and sums of logarithms; the diagonal log-partition uses typed
constants and an elementwise quadratic form, preserving Float32 in values and derivatives. The
covariance reverse rule returns a structural `diag` cotangent: a dense precision cotangent conflicted
with direct diagonal reads in Zygote when the same belief contributed moments and variance terms. The
analytic rules are $\bar\eta=\bar\mu/\lambda$, $\bar\lambda=-\bar\eta\,\mu$ and
$\bar\lambda=-\operatorname{diag}(\bar\Sigma)/\lambda^2$, elementwise. Tests in
`lib/ImplicitLayers.jl/test/device_arrays.jl` compare Gaussian graph expectation derivatives with closed
forms and CPU references. Singular diagonal beliefs still act as likelihoods, and moment and density
requests reject them.

Dense device beliefs use a right-looking Cholesky with broadcasts over slices.
A pivot reduction reads the value needed to report the first nonpositive pivot.
Forward and backward substitution update row slices and trailing blocks. The
inverse solves against an identity on the same backend, and log determinant
reduces the logarithms of the Cholesky pivots. Backend-specific implementations
can specialise the internal Cholesky entry point. Dense Gaussian factorisation
uses no host matrix transfer.

The default tests in `test/device_arrays.jl` compare small random Gaussian
systems and indefinite error paths on JLArrays with scalar indexing disabled.
See `extended_gaussian.md` for the host spectral boundary for rank decisions.
Hardware factorisation and dense-device AD coverage are separate from these
value tests.

## Batch C graph polarity check (2026-10-28)

A Gaussian-consuming device factor exposed an ambiguity between GPUArrays and
LinearAlgebra/SparseArrays when `isuninformative` reduced over the whole device-backed
`Diagonal` wrapper. The GPUArraysCore extension now checks its stored diagonal
and information vector directly. This is equivalent to checking the full diagonal
matrix, and keeps CPU behavior unchanged. `Mycelium/test/graph_adjoint_devices.jl`
checks zero/precision-only/information-only beliefs, then tree/loopy Gaussian
schedule replay with scalar indexing disabled. Earlier terminal-only device
Gaussian fixtures did not exercise this polarity-resolution path.

## Symmetry is checked (2026-10-29, LP-019 item 3)

`Symmetric(M)` reads one triangle, so `Gaussian(μ, [1 0.2; 10 1])` was accepted as
`[1 0.2; 0.2 1]`, and the same matrix as a precision passed `isproper` although its symmetric
part has eigenvalues −4.1 and 6.1. `Gaussian`, the precision factorisation behind the moment
accessors, and `isproper` now check $\max|M - M^\top| \le \sqrt{\varepsilon_{\text{Float32}}}\,\max|M|$
first: rounding-level asymmetry, as left by $A\Lambda A^\top$, passes. `GaussianBelief(η, Λ)`
itself still accepts any square `Λ`, since it may be a likelihood; an asymmetric one is simply
not proper. Tested in `test/lp019.jl`.

After review (2026-10-30): a tolerance of $\sqrt{\varepsilon_{\text{Float32}}}$ still admitted
`[1 0.9999; 1.0002 1]`, whose upper triangle is definite and whose symmetric part is not. The
tolerance is now $\sqrt\varepsilon$ of the element type, and definiteness is checked on, and
factorisations use, the symmetric part $M/2 + M^\top/2$ (`_symmetric_part`; the form
$(M + M^\top)/2$ overflowed for entries near floatmax).

Second review (2026-10-30): the tolerance is again $\sqrt{\varepsilon_{\text{Float32}}}$ for every
element type. With definiteness on the symmetric part it only refuses gross asymmetry, and a
type-dependent tolerance had changed under ForwardDiff duals and rejected LP-002's
finite-difference adjoint perturbations. The symmetric part is $M + (M^\top - M)/2$, exact for
symmetric $M$ (a subnormal diagonal survives) and without overflow.

## Declared improper (2026-11-02)

`isproper` used to be `isposdef` of the symmetric part, and nothing else. A precision of rank
$r < n$ built as $A^\top W A$ is positive definite after rounding often enough. Mycelium's mixture
product decides from `isproper` whether a component is a distribution or a likelihood, and the
two weightings differ by $\tfrac12 \eta^\top \Lambda^{-1} \eta$, which for a rank-deficient $\Lambda$ is rounding noise.
The switching factor had worked around this by pushing the null-space eigenvalues of its
components below zero (`switching.md` §6).

A third field, `improper::Bool`, now carries what the producer knows. With `improper = true`,
`isproper` is `false` and `belief_mean`, `belief_cov`, `logpartition` and the other accessors
refuse the belief, whatever the eigenvalues. The default is `false`, and then nothing changes:
properness is read off `Λ`, so the more than a hundred existing constructions are untouched.

Where the flag survives:

- `Mycelium.combine` keeps it only when the other operand has zero precision. Two improper sites
  can sum to a proper belief (two rank-one measurements of a plane), so a sum with anything
  informative goes back to being read off `Λ`.
- Damping drops it, for the same reason.
- `stop_gradient` (the ForwardDiff extension) keeps it.

The flag is a `Bool` field, not a type parameter, so the type's parameters, the cotangents of
the ChainRules extension and the device dispatch are unchanged. `isproper` is marked
non-differentiable. The tests are in Mycelium's `test/overlap.jl` ("A declared-improper
Gaussian is improper whatever the rounding"): the flag beats a precision that factorises after
rounding, it survives pooling only with zero precision, and the mixture product weights a
declared site as a likelihood, so two sites with one precision differ by the exact log ratio.

What the flag does not do: it cannot make a dense Float64 precision hold a condition number
above $1/\epsilon$. A proper prior weaker than $\epsilon\, \lambda_{\max}$ along a site's null direction (the case
the 2026-11-01 review raised) gives such a precision when the two are pooled, and that fails with or
without the flag.

## Per-message costs (2026-11-12, I18)

Every Gaussian message reads the moments of its input, so the accessors here run several times
per message. Three changes make them cheaper without changing a result:

- `_nearly_symmetric` has a loop method for a dense `Float32` or `Float64` matrix, without the two
  copies of the generic method (72 → 34 ns at dimension 2). It returns false wherever some
  `A[i,j] - A[j,i]` is NaN (a NaN entry, an infinite diagonal entry, equal infinities in mirrored
  places), where the generic method gets NaN from `maximum`. The differences are taken in the
  element type, as `A - A'` takes them.
- `_symmetric_part` is one fused broadcast, `A .+ (A' .- A) ./ 2`: the same operations per element
  as before, so the same bits, with one array instead of three (99 → 64 ns).
- `_mean_cov(b)` gives `(belief_mean(b), belief_cov(b))` from one factorisation of Λ instead of
  two; `_moments` of the relation factors (Lenticulum's `gaussian.jl`) uses it (0.64 → 0.34 μs).
  It is defined for `Array`-backed beliefs only; others, the device ones among them, go to the two
  functions. Reverse mode does not see the fused code: the ChainRules rule calls the rules of the
  two functions (`rrule_via_ad`) and adds their cotangents, so Zygote's gradients are those of
  before. ForwardDiff and Enzyme go through the fused code, the same operations as the two
  functions.

Times from one machine, medians of Chairmarks `@b` (a scratch script, not in the repository).
Tested in `test/i18.jl`: the loop against the generic method on 6 000 generated matrices with
NaN, ±Inf, signed zeros, subnormals and near-threshold asymmetry; the broadcast bit for bit;
`_mean_cov` for equality, its errors, and its Zygote and ForwardDiff gradients against the
two functions. The effect on a sweep is in Mycelium's `passing.md`, "After I18".

## `_spd_inv` (P23, 2026-11-16)

`_spd_inv(M, name)` is `inv(_chol(M, name))`, with `_chol`'s checks and messages, and an rrule in
`LenticulumCoreChainRulesCoreExt`: Zygote has no rule for `inv(::Cholesky)`. The pullback is the
symmetric part of $-P^\top \bar P P^\top$ ($P = M^{-1}$), since `_chol` factors $(M + M^\top)/2$:
only the symmetric part of a tangent of $M$ reaches the result. `Gaussian(μ, Σ)` uses it, and
Lenticulum uses it wherever it inverted a Cholesky factor. The same extension marks `_complement`
(a basis of the complement of an extended Gaussian's hard directions) non-differentiable.
Test: Lenticulum `test/zygote_cavity.jl`, against ForwardDiff with a non-symmetric cotangent.


## Sample moments (GH-21, 2026-11-17)

`belief_mean`/`belief_cov` of a `SampleBelief` were host-Float64 accumulators with in-place `+=`,
so even the mean was not differentiable (a `Float64(::Dual)` MethodError under ForwardDiff, a
mutation error under Zygote) and Float32 samples were widened. They are now pure reductions: the
samples as one matrix (`hcat` for a vector of vectors or scalars), the mean `S * w` and the
covariance `(X .* w') * X'` with `X = S .- m`, with the weights typed by the samples' float type
when unweighted. Both backends differentiate through cat, matmul and broadcast; unweighted
Float32 samples give Float32 moments, integer samples are floated. GPU particle moments were not
validated (the repro was CPU); nothing here infers device support from the `AbstractArray`
signatures. Tests: `test/sample_moments.jl`, "GH-21" — gradients against the closed-form weighted
sums for matrix columns, vectors of vectors and scalars, weighted and unweighted, and the scalar
types.

## Element types (Q4)

Numeric input types are taken from the leaves of parameter tuples and the numerical
fields of beliefs. Uniform sample weights take the scalar type of the samples, including
first-order ForwardDiff duals. Numerical zero buffers retain the input's array family where
there is an anchor. The dense symmetry validation still accumulates its maxima in Float64
to keep the original acceptance test, including at the subnormal limit. The no-input
`uninformative(n)` convenience method still defaults to Float64.

## Device diagonal Gaussian display and normaliser (LP-113)

Device-backed diagonal precisions display their stored diagonal vector. This avoids
scalar indexing from the CPU display path while retaining the diagonal representation.
The device normaliser uses the floating-point log determinant's type for the log of
2π, as the CPU path does. `LP-113 LC-H3` covers display, integer diagonal input and
Float32 output.

## Small CPU Cholesky without LAPACK (Q28, 2026-12-21)

For CPU `Matrix{T}` and `Symmetric{T,<:Matrix{T}}` with `T <: Union{Float32,Float64}`, `_chol`,
`_precision_factor`, `_improper_check` and `_precision_isproper` now dispatch through
`SmallCholesky{T}` (`small_cholesky.jl`, [[small_cholesky]]): plain-Julia Cholesky factorisation,
solves, inverses and log-determinants up to `_SMALL_CHOLESKY_MAX = 24` (delegating to LAPACK in the
same `SmallCholesky{T}` wrapper above 24), with zero-allocation properness checks for $n \le 2$ and
no `try`/`catch` on the float precision path. ForwardDiff duals, `BigFloat`, `Complex`, `Rational`
and device arrays keep their existing paths. See [[small_cholesky]] for the crossover measurements,
conditioning/symmetry guards, AD rules and tests.
