#open-problem

> **Status: open (2026-12-23).** Area: categorical probability and semantics. Related: [[Which Category Does a Learner Belong To]], [[Inversions and Bayesian Lenses]].

> Sources: original to this vault. The linked foundation notes give the background and references.

## Question

Which finite relations can be lifted to statistical games while preserving support, identities, composition and a specified interpretation of the backward query?

## Setting

First work with nonempty finite sets and total relations. Require a stochastic matrix with positive entries exactly on the relation. Specify composition on the chosen class. Then equip each arrow with an inversion on supported observations, pointwise energy and entropy. Fix whether inversions are compared everywhere or only almost surely under each prior.

## What is known

Support preserves composition of finite nonnegative matrices. A functorial support-preserving choice in the reverse direction on **all** total finite relations is impossible. Take a singleton related to every element of a three-element set. Postcomposition with any permutation leaves this relation unchanged. Permutations must lift to their deterministic matrices by their support. Hence the selected distribution is uniform. Follow with a function whose fibres have sizes one and two. Its pushforward is $(1/3,2/3)$, while the composite relation reaches both outputs and by symmetry requires $(1/2,1/2)$. The contradiction already occurs before adding the inversion.

Functions with singleton fibres over their image have deterministic forward kernels, as do all total functions. Backward answers for a many-to-one function still depend on the prior. Zero-mass evidence requires an explicit policy.

## What would count as an answer

Characterise a useful restricted class closed under composition and tensor, or enrich the input with measures and prove the resulting construction preserves the declared observables. For a proposed multiplayer extension specify how contexts and unilateral deviations compose. A match of forward kernels alone is insufficient.

## Why it matters here

A common Julia interface can expose a residual, kernel or relation. The requested conversion may need extra data that no dispatch rule can infer from support alone.

## Leads

[[Backlog G Decisions, Control and Games]] G13 enumerates tiny relations. Try deterministic maps and uniform transitions on regular fibres. Verify closure before using either as a domain of a functor.
