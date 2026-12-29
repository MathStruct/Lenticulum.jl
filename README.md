# Lenticulum.jl

[![CI](https://github.com/MathStruct/Lenticulum.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/MathStruct/Lenticulum.jl/actions/workflows/CI.yml?query=branch%3Amaster)
[![Docs](https://github.com/MathStruct/Lenticulum.jl/actions/workflows/Docs.yml/badge.svg?branch=master)](https://mathstruct.org/Lenticulum.jl/api/dev/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.23314723-blue)](https://doi.org/10.5281/zenodo.23314723)

**Learn relations, not functions.** A neural network learns $f_\theta : X \to Y$ and can only be
run one way. Lenticulum learns a *relation* $R_\theta$ on a joint space $Z$ and decides at query
time which coordinates are inputs and which are outputs. The same trained model then answers
"given $x$, what is $y$?", "given $y$, what is $x$?", and "fill in whatever is missing".

> **Status: research prototype.** Julia ≥ 1.12, in the [MathStruct registry](https://github.com/MathStruct/Registry), one main
> author. Much of the code is written with AI agents, and not all of it has been reviewed by a person. What is
> exact is tested against closed forms; what is approximate says so.

## The idea in one picture

Train once on points of a circle. Then ask:

| query | inputs | outputs | answer |
|---|---|---|---|
| $x = 0.6$, what is $y$? | $x$ | $y$ | $y \approx \pm 0.8$ — **two answers**; the starting guess picks one |
| $y = 0.6$, what is $x$? | $y$ | $x$ | $x \approx \pm 0.8$ — same model, other direction |
| $x = 1.05$, just off the circle? | $x$ | $y$ | still an answer ($y \approx 0.07$): a point on the smoothed relation's ridge, not an error |

![Left: the field of a diffusion model of points on a circle, vanishing on the circle. Right: the three queries, answered by one model.](docs/src/assets/readme_circle.png)

*Left:* the field of a diffusion model of points on a circle; it vanishes (dark) on the circle,
and its stable roots are the relation. *Right:* the three queries of the table, answered by that
one model. This is the closed-form model of the [example below](#a-minimal-example);
[tutorial 2](https://mathstruct.org/Lenticulum.jl/api/dev/tutorials/02_train/) trains a small network
and answers the same queries. ([`docs/readme_figure.jl`](docs/readme_figure.jl) draws it.)

A function $x \mapsto y$ gives one answer for each $x$ and cannot be asked the other way round. A relation can have
several answers, and the query chooses the direction.

## Functions and relations compared

The simplest example is algebra. A polynomial $y = p(x)$ is a function; the zero set of a polynomial,
$\{z : r(z) = 0\}$, is a relation (an algebraic variety). Every graph of a polynomial is such a set, but a
circle is one too, and it is not the graph of a function.

| aspect | a function, evaluated | a relation, queried |
|---|---|---|
| **what is learned** | $f_\theta : X \to Y$ | a residual or an energy on the joint space $Z$; its zeros or minima are the relation |
| **direction** | fixed when the model is built | chosen per query, as far as the factor allows it |
| **inference** | evaluate $f_\theta$ | solve: root finding, minimisation or message passing; in closed form for linear-Gaussian factors |
| **answers** | exactly one | none, one or several; a solver finds one per start, and minimising an energy returns an answer even where the relation has none |
| **backward pass** | reverse-mode automatic differentiation | the implicit function theorem: one adjoint linear solve per answer; it fails where two answers meet |
| **what can be approximated** | continuous functions on a compact set | the relation itself, if compact, by the set where one network is small; answers uniformly over the queries only where they vary continuously or are well conditioned ([relations](https://mathstruct.org/Lenticulum.jl/Relation-Learners/Uniform-Approximation-of-Compact-Relations), [diffusion](https://mathstruct.org/Lenticulum.jl/Relation-Learners/Universal-Approximation-for-Implicit-Diffusion-Learners); our own proofs, not peer reviewed) |
| **loss** | $\lVert f_\theta(x) - y\rVert^2$ | $\lVert r_\theta(z)\rVert^2$ on the data is not enough, because $r_\theta = 0$ makes it zero everywhere; a second term must prevent that: a normaliser (the free energy), denoising (diffusion) or contrast with other points |
| **uncertainty** | not included | a belief per variable: exact for linear-Gaussian trees, otherwise approximate |
| **cost of a query** | one evaluation | usually many evaluations and linear solves |
| **wiring** | a directed acyclic graph, evaluated in order | any graph; message passing is exact on trees and approximate on loops |

Until December 2026 this page had a simpler table, polynomials against varieties, which was the project's first intuition.
[The Table Revisited](https://mathstruct.org/Lenticulum.jl/Foundations/The-Table-Revisited) keeps it and says what was wrong with it.

## How it works

1. **A relation is the zero set of a learned residual**, $R_\theta = \{z \in Z : r_\theta(z) = 0\}$.
2. **A query chooses a polarity**: it splits the coordinates of $Z$ into inputs $X$, outputs $Y$
   and latents $U$, with a precision per coordinate (∞ = hard input, 0 = free output, in between =
   soft evidence).
3. **Inference is root-finding** on the residual with the inputs clamped, the way a deep
   equilibrium model is evaluated.
4. **Backpropagation is the implicit function theorem**: one adjoint linear solve gives the
   gradients for the parameters, the inputs and the precisions. Nothing is unrolled.

The library is built around three uses:

| path | what you get | packages |
|---|---|---|
| **A. Gaussian factor graphs** | exact smoothing and state estimation on linear-Gaussian graphs, a parallel Kalman smoother that stays accurate in `Float32`, nonlinear measurements and trajectories by linearisation, the free energy and its gradient (as in [GTSAM](https://gtsam.org/), the project's inspiration, with factors that can be learned) | `LenticulumCore`, `Mycelium`, `Lenticulum` |
| **B. Relation learners** | a diffusion model queried in any direction by root finding, with an adjoint backward pass, Laplace beliefs and conditional sampling; several learned relations combined, to answer where all of them hold | `VariationalDiffusion` |
| **C. Structure and regimes** | switching and regime factors, hierarchical models, expectation maximisation, search over structures, hyperparameters fitted by implicit differentiation | `Lenticulum`, `Mycelium`, `MyceliumLearning` |

Three further packages are off the three paths and get less attention: deep
equilibrium models and neural ODEs (`ImplicitLayers`), exact discrete toric models
(`AlgebraicFactors`) and implicit generative models (`AdversarialFactors`). They are tested
like the others, `ImplicitLayers` only when it or a package it depends on changes
([the refactor note](vault/Project/Refactor%202026-11.md)).

## A minimal example

```julia
using VariationalDiffusion, LuxCore, Random
sched = VPSDE()
θ = range(0, 2π; length = 49)[1:48]
circle = NoisePredictor(GaussianMixtureEps(sched, vcat(cos.(θ)', sin.(θ)'); s = 0.05), sched)
ps, st = LuxCore.setup(Xoshiro(0), circle)            # a diffusion model of the unit circle
m = ImplicitDiffusion(circle, field_nodes(Xoshiro(1), 2; samples = 8))

up, _ = implicit_infer(m, [0.6,  0.5], [Inf, 0.0], ps, st)   # x clamped (∞), y free (0)
dn, _ = implicit_infer(m, [0.6, -0.5], [Inf, 0.0], ps, st)   # same query, other start
up.z[2], dn.z[2]                                              # ≈ (0.77, -0.78): two branches
```

The closed-form circle model is used so the example needs no training. `implicit_pullback`
differentiates the answer, and training a relation through its own inference (a parabola
learned from a circle) is worked through in the vault.

## Where to go next

| you are | start with |
|---|---|
| **who learns by running code** | the [tutorials](https://mathstruct.org/Lenticulum.jl/api/dev/tutorials/01_circle/) (also as Jupyter notebooks): the circle, a trained MLP, a robot arm, ProxDM, symmetry against a physical law, an energy-parametrised diffusion model, a force law from particle trajectories, GTSAM-style localisation, a kernel baseline the network has to beat, intersections of separately trained models, and switching mixtures |
| **from machine learning** | [Implicit Diffusion Learners](https://mathstruct.org/Lenticulum.jl/Relation-Learners/Implicit-Diffusion-Learners) → [Backpropagation through Implicit Inference](https://mathstruct.org/Lenticulum.jl/Relation-Learners/Backpropagation-through-Implicit-Inference) |
| **from statistics / robotics** | the [localisation tutorial](https://mathstruct.org/Lenticulum.jl/api/dev/tutorials/08_localization/) → [The Linear Gaussian Chain](https://mathstruct.org/Lenticulum.jl/Gaussian-Graphs/The-Linear-Gaussian-Chain) → [Bethe Free Energy](https://mathstruct.org/Lenticulum.jl/Gaussian-Graphs/Bethe-Free-Energy) |
| **from category theory** | [Factors are Parameterized Statistical Games](https://mathstruct.org/Lenticulum.jl/Foundations/Factors-are-Parameterized-Statistical-Games), with the background in the [CT-ML wiki](https://mathstruct.org/CategoryTheory-ML-Wiki/) (Track E) |
| **looking for an API** | the [API documentation](https://mathstruct.org/Lenticulum.jl/api/dev/) |

The **theory vault** ([website](https://mathstruct.org/Lenticulum.jl/); also this
repository opened in [Obsidian](https://obsidian.md), starting from `vault/Start Here.md`) holds
the derivations, the papers, the design decisions, the list of what does not work yet and the
[feature backlog](https://mathstruct.org/Lenticulum.jl/Project/Feature-Backlog/Feature-Backlog).
Many of its theorems are also proved in Lean 4 with Mathlib, in [`lean/`](lean);
[this note](https://mathstruct.org/Lenticulum.jl/Design/Formal-Verification-in-Lean) says which. Lean checks the
mathematics, not the Julia code.

**References.** Every work cited in the tutorials, the notes and the vault (almost 300 papers, books
and software packages) is in one BibTeX file, [`docs/src/refs.bib`](docs/src/refs.bib). It is rendered
as the documentation's [References](https://mathstruct.org/Lenticulum.jl/api/dev/references/)
page and the vault's [Bibliography](https://mathstruct.org/Lenticulum.jl/Bibliography),
and it is the reference list of [`CITATION.cff`](CITATION.cff). To cite Lenticulum itself, use
the Zenodo DOI [10.5281/zenodo.23314723](https://doi.org/10.5281/zenodo.23314723).

**A graphical editor.** [Moonkale](https://github.com/MathStruct/Moonkale), a sister project
written in Rust (desktop, web and Android), is a graph-native editor for code and notes. One of
its goals is to edit factor graphs for Lenticulum, Lux.jl, ModelingToolkit.jl and RxInfer.jl as
diagrams that stay diagrams instead of becoming code
([the plan](https://mathstruct.github.io/Moonkale/architecture/Julia-and-Lenticulum)). It is a
prototype; the vault can already be browsed in it as a graph.

## What is in the repository

Six packages under `lib/` make up the three paths. They need **LuxCore**, not Lux, Zygote or Optimisers, so
any Lux model wraps as a factor without pulling them in. Automatic differentiation and Reactant
compilation come in through package extensions, for whichever backend you load.

| package | gives you |
|---|---|
| `ImplicitSolvers` | the **solvers** the others share: roots, linear systems, implicit adjoints |
| `LenticulumCore` | what a **factor** is: channels, polarities, energies; the **belief** types (Gaussian, categorical, mixture, Dirac, sample), convertible to RxInfer's |
| `Mycelium` | **inference**: graphs, messages, schedules, plates, cluster nodes, batches of graphs, Kalman and trajectory smoothers, the free energy |
| `MyceliumLearning` | **learning** on a graph: free-energy gradients, expectation maximisation, the optimiser step, hyperparameters, structure search, losses for learned energies |
| `Lenticulum` | the **factors**: linear-Gaussian, nonlinear, linear constraints, switching and regime factors, likelihoods; their closed-form M-steps |
| `VariationalDiffusion` | **diffusion models** as relations: VP-SDE, implicit inference with an adjoint backward pass, Laplace and mixture answers, products of relations, conditional sampling, RED-Diff, ProxDM |

`lib/` also holds `ImplicitLayers`, `AdversarialFactors` and `AlgebraicFactors`;
`vault/` the theory notes; `lean/` the formal proofs; `docs/` the API
pages and tutorials; `bench/` the benchmarks; `gpu/` the tests on an NVIDIA GPU.

## How it relates to what you know

- **Lux.jl.** Lenticulum builds on LuxCore and can use any Lux model. A Lux layer is a fixed
  forward/backward pair. A Lenticulum factor becomes one only after a query chooses its inputs,
  and its backward pass can be a posterior rather than a gradient.
- **Deep equilibrium models / implicit layers.** Same inference (root-finding) and the same
  backward pass (the implicit function theorem). The difference is that the direction is not
  fixed, and a factor carries an energy with a probabilistic reading.
- **Diffusion-based inverse problems** (RED-Diff, DPS). These are inference methods for one
  direction of the relation. Lenticulum makes the deterministic version differentiable, so the
  relation can be *trained* through its own inference.
- **GTSAM / factor-graph SLAM.** The same graphs and message passing, generalised to learned,
  non-Gaussian factors. Today the exact results are on the linear-Gaussian fragment.
- **Category theory.** A factor is a parameterized statistical game in the sense of AutoBayes,
  and a lens once a polarity is chosen; the CT-ML wiki has the background. You do not need any
  of it to use the code.

## Using it

In the [MathStruct registry](https://github.com/MathStruct/Registry), next to General:

```julia
using Pkg
Pkg.Registry.add(RegistrySpec(url = "https://github.com/MathStruct/Registry.git"))   # once
Pkg.add("Lenticulum")             # paths A and C
Pkg.add("VariationalDiffusion")   # path B
```

The registered versions are a snapshot (the last of 29 December 2026); this page may describe something newer. For the
newest code, use a clone, and add the packages together, because they depend on each other:

```julia
lib = "/path/to/Lenticulum.jl/lib"
Pkg.develop([PackageSpec(path = joinpath(lib, p * ".jl")) for p in
    ("ImplicitSolvers", "LenticulumCore", "Mycelium", "MyceliumLearning", "Lenticulum", "VariationalDiffusion")])
```

Tests, per package:

```sh
julia --project=lib/Lenticulum.jl              -e 'using Pkg; Pkg.test()'
julia --project=lib/VariationalDiffusion.jl    -e 'using Pkg; Pkg.test()'
# ... likewise for the other packages under lib/
```

Lenticulum's suite takes about half an hour; `LENTICULUM_SLOW_TESTS=true` adds its slow tier. The device tests of
Mycelium, MyceliumLearning and ImplicitLayers (on JLArrays, without a GPU) run only with `LENTICULUM_DEVICE_TESTS=true`.
`julia --project=gpu gpu/runtests.jl` runs device tests on CUDA; no CI job has a GPU, `gpu/check.sh` runs them on the newest `master` on a computer of your own.

Documentation, API and vault together:

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl          # the tutorials, then the site, into docs/vault-build/
docs/site/build.sh --serve                 # without running the tutorials, live-previewed (Node ≥ 22.18)
```

## Status and limits

A prototype. What is exact is tested against closed forms: random linear-Gaussian trees
against the dense joint solve, switching chains against enumeration, the diffusion field against
a Gaussian mixture's score. Known limits:

- on a graph with loops message passing may not converge, and its answers are approximate
  ([Loopy Message Passing](https://mathstruct.org/Lenticulum.jl/Gaussian-Graphs/Loopy-Message-Passing));
- by default a mixture message into a Gaussian or constraint factor is collapsed to its moments, so a tree with
  switches is exact only if each switch and what it reaches are in one cluster node;
- the time of a sweep grows linearly with the graph, but compiling a gradient by Zygote through many
  separately parametrised factors is slow (about a minute for 961 of them, `bench/zygote_scaling.jl`);
- the implicit learner recovers the ridge of a smoothed density, not the data's support, and
  every query returns a root, on the relation or not (the calibration benchmark in
  `lib/VariationalDiffusion.jl/examples/calibration.md`);
- point inference returns one branch of a multivalued relation; `implicit_roots` and
  `implicit_mixture` collect several, and `implicit_sample` draws samples: by replacement, which is
  approximate, or with `twisted = true` by weighted particles.

Learned networks are small by design (a factor's joint space has a handful of coordinates); one
is trained, queried and differentiated through its own inference in
`lib/VariationalDiffusion.jl/examples/circle_mlp.jl`, with the AD backend chosen per model
(Zygote, Enzyme, ForwardDiff, Mooncake, or Reactant). The vault's *Related Julia Projects* says
what to use instead when you need only one of the things this combines.

## Contributing

Contributions of every kind are welcome: code, notes, derivations, reviews, and discussion on
the vault's pages. How credit and authorship are handled (community recognition, Zenodo
contributors and creators, CRediT roles) is in
[CONTRIBUTING.md](https://github.com/MathStruct/Lenticulum.jl/blob/master/CONTRIBUTING.md).
