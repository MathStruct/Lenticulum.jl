#model #overview

> Entry point for the first of the three families in [[Implicit Learners]]: the approximator
> is an **algebraic variety**, inference is **root finding**, and the backward pass is the
> **implicit function theorem** (plus, for a narrower job than [[The Table Revisited]] discusses,
> differential algebra).

> Sources: original to this vault (design and analysis; no single paper).
> tests: see the linked derivations and sources. Independent verification remains open under Q62.
>
> Theory (CT-ML wiki): [Conditional Independence](https://mathstruct.org/CategoryTheory-ML-Wiki/Conditional-Independence) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Parametric Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Parametric-Lens) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## The verdict, first

There are three different cost parameters. With $N$ scalar coordinates and degree at most $d$, the dense basis has $m=\binom{N+d}{d}$ entries. A regular square solve for $q$ unknown coordinates has at most $d^q$ isolated complex roots for positive $d$. Across a graph, separator sizes can dominate both local costs.

For complete data, fixed basis and rank, orthonormal rows and squared algebraic distance, [[Fitting is a Nullspace Problem]] gives a global spectral optimum. [[Backpropagation by the Implicit Function Theorem]] derives exact local sensitivities at regular roots. Floating-point root tracking alone does not certify completeness.

Use a small dense model as a reference. For larger systems try [[Regular Branches Under Approximation]] § Sparse supports before ruling out the family.

## The notes

| Question | Derivation |
|---|---|
| Which subsets of data space are represented? | [[Varieties Ideals and Real Nullstellensatz]], [[Universal Approximation by Nash-Tognoli]] |
| What does the basis cost? | [[The Veronese Parametrisation]], [[Symbolic Implicit Learning]] |
| What does the spectral fit optimise? | [[Fitting is a Nullspace Problem]], [[Algebraic versus Geometric Distance]] |
| Which changes of basis leave the model invariant? | [[The Parameter is a Grassmannian]], [[Grassmann Mixing and Plücker Coordinates]] |
| Which roots exist and how are they weighted? | [[Inference as Root Finding]], [[Branches and the Discriminant]], [[Residual Measures and Branch Weights]] |
| Which derivatives survive a change of solver? | [[Backpropagation by the Implicit Function Theorem]], [[Regular Branches Under Approximation]] |
| When can hidden variables be removed? | [[Composition is Elimination]], [[Differential Algebra and DAE Factors]] |
| How can finite tables provide reference answers? | [[Algebraic Statistics Bridge]], [[Toric Models as Factors]] |
| What remains a proposal? | [[The Algebraic Factor as a Statistical Game]], [[Open Problems in Algebraic Implicit Learning]] |

## The one-paragraph summary

A polynomial residual is linear in its coefficients. Orthonormality makes the fitting domain nonconvex even when a spectral solution exists. The Grassmannian removes changes of row basis for the subspace model. Preserve intermediate variables when eliminating them would lose feasible-set information or produce large equations. See [[Composition is Elimination]].

Related: [[L-SPEC-004 Algebraic Factors Toric and Grassmannian]] (what to build first), [[Implicit Learners]], [[Channels and Polarity]], [[Scalar and Multivariate Energy]], [[README]]
