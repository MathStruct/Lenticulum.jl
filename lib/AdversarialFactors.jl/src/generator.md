#implementation

> `NoiseSource` and `GeneratorFactor`: the $z \sim q(z),\ x = G_\theta(z)$ half of a GAN.
> Two small factors that between them fill **two** slots `LenticulumCore` declared and nothing
> ever occupied.

> Sources: code: `generator.jl`, `open_model.jl`
>
> Theory (CT-ML wiki): [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## 1. The first `SampleBelief`

`LenticulumCore.SampleBelief` has existed since the beginning — *"a particle representation of
$\pi \in \mathcal{P}X$. The default fallback whenever no conjugate structure is available,
which is most of the time."* Nothing has ever constructed one. Every factor in the project so
far returns a `DiracBelief` or a `GaussianBelief`.

A generator is what the type was for, and the moment one exists the consequence is immediate:

```julia
combine(SampleBelief(...), SampleBelief(...))   # throws
```

which is `messages.md` §1's recorded main gap, no longer hypothetical. See [[ratio]] §4 for
the route around it.

## 2. The first `pushforward`

`open_model.jl` declares `forward`, `logdensity` and `pushforward`. This file implements the
third, for the first time — `LenticulumCore.pushforward(f::GeneratorFactor, π, ps, st)`.

And it contradicts, in a useful way, the warning attached to the declaration:

> *"This is one of the two expensive operations. Computing $c_*\pi$ is marginalisation, and is
> about as costly as exact inversion."*

True for densities. **False for samples**: pushing a particle set through a deterministic map
is `map`, with no integral anywhere. That asymmetry is the entire appeal of implicit
generative models, and it is worth stating as a rule:

| representation | `pushforward` | `logdensity` |
|---|---|---|
| density / parametric | expensive (marginalisation) | cheap |
| **particles** | **cheap (map)** | **unavailable** |

An implicit generative model is the bottom row. `isexact(::GeneratorModel) == true`, because
transporting particles through a deterministic map introduces no approximation at all — the
approximation was already in the particle set.

## 3. Weights survive a generator

`pushforward` carries a weighted `SampleBelief`'s weights through unchanged. That is not a
convenience: a deterministic map is a bijection on particle *indices*, so importance weights
attach to indices and are untouched. It is what lets a [[ratio]] factor be applied downstream
of a generator, and it is asserted in the test suite.

## 4. Implementation difficulties

### 4.1 One polarity, and it is not a wrapper limitation

`supported_polarities` returns one element. Inverting $G_\theta$ is the GAN-inversion problem;
`factor_message` on the latent channel throws, naming it.

The reason is structural rather than practical: **a generator has no residual.** A
`DEQFactor` has $r(x,z) = z - g(z,x)$ and can solve it for either argument
([[DEQ as a Relation]]); a generator has $x = G(z)$ and there is nothing to solve, only a
function to evaluate. So "implicit generative model" and "implicit learner" name different
things — [[Three Senses of Implicit]].

### 4.2 A generator's energy is zero, and that is the paper's whole point

`energy` returns `0.0`. A function has no residual, so every $(z, G(z))$ pair satisfies it
exactly and there is nothing to charge.

Which means a generator **cannot be trained from its own free-energy contribution**. All the
signal comes from a separate comparison factor — which is exactly Mohamed &
Lakshminarayanan's thesis that implicit models must be learned *by comparison* rather than by
likelihood ([[Implicit Generative Models]] §2). The zero here is not a stub; it is the
statement of the problem.

### 4.3 `GeneratorFactor` does not sample; the keywords are deprecated

`GeneratorFactor` carries no `nsamples` and no `rng`: the particle count is whatever the
incoming belief has, because pushing forward maps over what arrives, and the stream belongs
to the `NoiseSource` that owns the prior cloud. A generator asked to emit with *no* incoming
latent belief cannot fall back to its own prior — it does not know one
([[Everything is a Factor]] says the prior is a separate factor).

Until Q44 the two keywords were accepted and their values *stored* without ever being read.
The fields are removed; both keywords are still accepted with a `Base.depwarn`, and
`nsamples` keeps its positive-value check, so existing constructors do not break.
`test/lp114.jl` checks the deprecation, the removed fields and that a belief of three
particles still transports as three.

### 4.4 `NoiseSource` re-draws on every call

Each `factor_message` draws a fresh particle set from the RNG. On a single sweep that is
correct; under iterated message passing it means **the graph's latent cloud changes every
sweep**, so nothing converges and `belief_distance` between two draws is meaningless.

For the one-shot generative use this is right. For anything iterative the samples must be
frozen at the first draw — which is the common-random-numbers trick, and it is not
implemented.

Related: [[ratio]], [[AdversarialFactors]], [[Implicit Generative Models]],
[[Three Senses of Implicit]], [[GANs as Two Factors]]

## Conditional point games and conformance (2026-10-26)

`GeneratorFactor.free_energy` and `entropy` return scalar zero when `y` is a Dirac
latent observation. `NoiseSource` accepts a fixed Dirac draw as `π` and returns the same
zero pair without drawing again. These match the existing constant-zero pointwise and
local energies. They are conditional point accounting, not differential entropy estimates.
Other arguments throw `ArgumentError`: a particle cloud has no supplied density/entropy.

`test/conformance.jl` uses the shared default lens checker at each factor's sole polarity.
The generator oracle is `x = 3z + 1`; the noise fixture injects a deterministic one-particle
draw, so repeated calls need no RNG reset. Noise inversion still returns `SampleBelief`,
not `DiracBelief`; the test does not relabel that API. Game/graph agreement uses the fixed
Dirac draw. Random-cloud entropy and pooling two empirical clouds remain outside this check.

The NoiseSource point game requires `nsamples=1`; a multi-particle source is rejected
even when a Dirac draw argument is supplied. This prevents silently assigning zero entropy
to a cloud. The unsupported-domain behavior is regression-tested.

## Bounds and exact cases (2026-10-27, LP-009)

[[transport]] adds the exact affine Gaussian law and explicit nonlinear entropy estimates.
This supersedes the earlier blanket statement that distributional game entropy is absent:
with a square nonsingular `AffineGenerator` and a proper Gaussian latent observation, entropy
is the output Gaussian's Lebesgue entropy, including `log|det A|`, and free energy is its
negative. The output prior must be absent/trivial. Pointwise map energy stays zero; the new
unconditional entropy can depend on parameters, so the earlier assertion that no generator
objective can depend on its own game contribution applies only to the conditional point
accounting. Entropy maximisation alone is not a fitted output likelihood.

The default standard-normal NoiseSource has exact unconditional entropy, independent of
`nsamples`; custom sampler laws are unknown. Conditional point games keep their existing
meaning. Graph-local Gaussian/unconditional-source games use the exact new laws; legacy
particle zero contributions are still only forward accounting, not particle differential
entropy. See `../test/transport.jl` for closed-form checks and [[transport]] for limitations.

LP-113 ADV-H2 treats a `TrivialBelief` on a standard-normal `NoiseSource` as an
absent message. The local free energy then includes the unconditional negative
entropy. `test/lp113.jl` compares the result for an empty message tuple, an
explicit `nothing` and a `TrivialBelief`.

## The Neon review's findings, fixed (Q44, LP-114)

**ADV-M1 — a stored RNG is shared state.** Four tasks drawing from one seeded
`Xoshiro` duplicated ~2/3 of the stream's draws (the evidence measured 10 917
distinct of 32 768). `NoiseSource` now carries a `ReentrantLock` taken around each
`dist(rng, dim, nsamples)` call, following LP-111's `REDDiff` pattern: the default
`Random.default_rng()` is task-local and takes no lock; an explicit stored RNG is
serialised, so concurrent tasks lose no draw and duplicate none, at the price of
one interleaved stream. `==`, `isequal` and `hash` leave the lock out, and the
stream compares by identity, as before. `test/lp114.jl` runs 4 tasks × 32 batches
of 256 draws against the serial reference and checks the equality/hash contract.

**ADV-M2 — `factor_message` ignored its target.** The source has the one channel
`f.channel`; a message requested on any other symbol now raises `ArgumentError`
before anything is drawn. The check is tested with a `dist` that fails loudly, so
reaching the draw would raise the wrong exception.

**ADV-M3 — the docstring named the wrong default.** It said `dist = randn`; the
actual default is `_std_normal` (one `dim`-vector per draw, standard normal), which
alone supplies the exact entropy law `dim*(1+log(2π))/2`. The docstring now says
so, and that a custom `dist` has no entropy law, so the unconditional game
quantities throw. Existing behaviour; `test/lp114.jl` pins the closed form and the
refusal for `dist = randn`.

**ADV-M4 — the particle route passed raw samples to vector-only layers, buffered
into `Vector{Any}`, and mutated the buffer.** Each sample is now wrapped with `_vec`
as the Dirac route does, so a scalar sample reaches a vector-only net as a
one-coordinate vector; the traversal is one `accumulate` scan that threads the
Lux state (the same shape `_particle_logits` in [[ratio]] uses, which
`test/lp113.jl` already differentiates under Zygote), mutates nothing, and
infers the particle type (`@inferred` gives
`SampleBelief{Vector{Vector{Float64}},Nothing}` for the evidence's layer). A
recursion over a tuple accumulator is equally type-stable but compiles per
particle count: it did not finish 4000 particles, while the scan takes 0.3 s
including compilation. The outputs are collected into the `Vector` the type
always returned.

**ADV-L1-unused-fields — see §4.3 above.**

Evidence and decisions: `scratch/q44-evidence/ANSWER.md` (ADV-*); every fix is
regression-tested in `test/lp114.jl`.
